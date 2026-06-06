# pyright: reportMissingTypeStubs=false

"""Safe source scanner for optional code-aware ingestion.

The scanner is manifest-only: it walks a repository path or uploaded archive,
applies code-ingestion safety policy, and emits relative metadata for later
parser tasks. It never imports, executes, chunks, embeds, stores, or exports
repository contents.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import tarfile
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath

from triple_hybrid_rag.code_ingestion_contract import CODE_INGESTION_SUPPORTED_EXTENSIONS
from triple_hybrid_rag.config import RAGConfig, get_settings

WINDOWS_DRIVE_ABSOLUTE_PATTERN = re.compile(r"^[A-Za-z]:[/\\]")
SECRET_CONTENT_PATTERNS = (
    re.compile(rb"SECRET_TOKEN"),
    re.compile(rb"BEGIN (?:RSA |DSA |EC |OPENSSH )?PRIVATE KEY"),
)
BINARY_PROBE_BYTES = 4096

EXTENSION_LANGUAGE_MAP: dict[str, str] = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
}
BUILT_IN_IGNORE_GLOBS: tuple[str, ...] = (
    ".git/**",
    ".hg/**",
    ".svn/**",
    "node_modules/**",
    "dist/**",
    "build/**",
    ".next/**",
    "coverage/**",
    "vendor/**",
    ".venv/**",
    "venv/**",
    "__pycache__/**",
    "*.min.js",
    "*.map",
)
SECRET_GLOBS: tuple[str, ...] = (
    ".env*",
    "*.pem",
    "*.key",
    "id_rsa*",
    "*.p12",
    "credentials.json",
    "secrets.*",
)


@dataclass(frozen=True)
class CodeSourceFile:
    """Public manifest entry for one scanned repository-relative path."""

    path: str
    size_bytes: int
    sha256: str | None
    language: str | None
    parser_eligible: bool
    parse_status: str
    source_root_id: str


@dataclass(frozen=True)
class CodeSourceManifest:
    """Read-only source scanner manifest with no backend-local paths."""

    schema_version: str
    source_root_id: str
    source_kind: str
    files: list[CodeSourceFile]
    total_files: int
    eligible_files: int
    total_size_bytes: int
    skipped_counts: dict[str, int] = field(default_factory=dict)

    def to_public_dict(self) -> dict[str, object]:
        """Return a JSON-safe manifest containing only repo-relative paths."""
        payload = asdict(self)
        payload["files"] = [asdict(file) for file in self.files]
        return payload


def scan_local_code_source(
    source_path: str | Path,
    *,
    source_root_id: str,
    config: RAGConfig | None = None,
) -> CodeSourceManifest:
    """Scan a backend-local repository path under configured allow roots.

    Args:
        source_path: Backend-local file or directory to scan.
        source_root_id: Public stable ID copied into every manifest entry.
        config: Optional settings containing allow roots, caps, and ignores.

    Returns:
        Manifest with relative paths, checksums, languages, and skip statuses.

    Raises:
        ValueError: If path safety, symlink, or configured caps are violated.
    """
    settings = config or get_settings()
    root = Path(source_path).expanduser().resolve(strict=True)
    _ensure_under_allowed_roots(root, settings)
    ignore_globs = _ignore_globs(settings, root if root.is_dir() else root.parent)

    if root.is_file():
        if root.is_symlink():
            raise ValueError("Code source symlink escapes are not allowed")
        files = [
            _entry_from_local_file(
                root,
                root.name,
                source_root_id=source_root_id,
                config=settings,
                ignore_globs=ignore_globs,
            )
        ]
    elif root.is_dir():
        files = _collect_local_entries(root, source_root_id, settings, ignore_globs)
    else:
        raise ValueError("Code source path must be an existing file or directory")

    return _build_manifest(
        source_root_id=source_root_id,
        source_kind="backend_local_path",
        files=files,
        config=settings,
    )


def scan_uploaded_code_archive(
    archive_path: str | Path,
    *,
    source_root_id: str,
    config: RAGConfig | None = None,
) -> CodeSourceManifest:
    """Scan an uploaded zip or tar archive without extracting or executing it.

    Args:
        archive_path: Path to an uploaded .zip, .tar, .tar.gz, or .tgz file.
        source_root_id: Public stable ID copied into every manifest entry.
        config: Optional settings containing caps and ignore globs.

    Returns:
        Manifest with relative paths, checksums, languages, and skip statuses.

    Raises:
        ValueError: If archive member safety or configured caps are violated.
    """
    settings = config or get_settings()
    archive = Path(archive_path).expanduser().resolve(strict=True)
    if not archive.is_file():
        raise ValueError("Uploaded code source archive must be a file")

    suffixes = "".join(archive.suffixes).lower()
    if suffixes.endswith(".zip"):
        ignore_globs = _ignore_globs(settings, extra_globs=_zip_gitignore_globs(archive))
        files = _collect_zip_entries(archive, source_root_id, settings, ignore_globs)
        source_kind = "uploaded_zip_archive"
    elif suffixes.endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz")):
        ignore_globs = _ignore_globs(settings, extra_globs=_tar_gitignore_globs(archive))
        files = _collect_tar_entries(archive, source_root_id, settings, ignore_globs)
        source_kind = "uploaded_tar_archive"
    else:
        raise ValueError("Uploaded code source archive must be zip or tar format")

    return _build_manifest(
        source_root_id=source_root_id,
        source_kind=source_kind,
        files=files,
        config=settings,
    )


def _collect_local_entries(
    root: Path,
    source_root_id: str,
    config: RAGConfig,
    ignore_globs: tuple[str, ...],
) -> list[CodeSourceFile]:
    entries: list[CodeSourceFile] = []
    for current_root, dirnames, filenames in os.walk(root, followlinks=False):
        current_path = Path(current_root)
        retained_dirnames: list[str] = []
        for dirname in dirnames:
            directory_path = current_path / dirname
            relative_dir = _relative_manifest_path(directory_path.relative_to(root))
            if directory_path.is_symlink():
                raise ValueError("Code source symlink escapes are not allowed")
            if _depth(relative_dir) > config.rag_code_max_depth:
                raise ValueError("Code source exceeds the configured maximum depth")
            if _matches_glob(relative_dir, ignore_globs):
                entries.extend(
                    _collect_ignored_local_entries(directory_path, root, source_root_id, config)
                )
                _enforce_file_count(entries, config)
                continue
            retained_dirnames.append(dirname)
        dirnames[:] = retained_dirnames

        for filename in filenames:
            file_path = current_path / filename
            relative_path = _relative_manifest_path(file_path.relative_to(root))
            if file_path.is_symlink():
                raise ValueError("Code source symlink escapes are not allowed")
            if not file_path.is_file():
                entries.append(
                    _skipped_entry(
                        relative_path,
                        file_path.stat().st_size,
                        source_root_id,
                        "skipped_ignored",
                    )
                )
                _enforce_file_count(entries, config)
                continue
            resolved_file = file_path.resolve(strict=True)
            if not resolved_file.is_relative_to(root):
                raise ValueError("Code source file resolves outside the source root")
            entries.append(
                _entry_from_local_file(
                    file_path,
                    relative_path,
                    source_root_id=source_root_id,
                    config=config,
                    ignore_globs=ignore_globs,
                )
            )
            _enforce_file_count(entries, config)
    return sorted(entries, key=lambda item: item.path)


def _collect_ignored_local_entries(
    ignored_root: Path,
    source_root: Path,
    source_root_id: str,
    config: RAGConfig,
) -> list[CodeSourceFile]:
    entries: list[CodeSourceFile] = []
    for current_root, dirnames, filenames in os.walk(ignored_root, followlinks=False):
        current_path = Path(current_root)
        for dirname in dirnames:
            directory_path = current_path / dirname
            if directory_path.is_symlink():
                raise ValueError("Code source symlink escapes are not allowed")
        for filename in filenames:
            file_path = current_path / filename
            relative_path = _relative_manifest_path(file_path.relative_to(source_root))
            if file_path.is_symlink():
                raise ValueError("Code source symlink escapes are not allowed")
            if not file_path.is_file():
                entries.append(
                    _skipped_entry(
                        relative_path,
                        file_path.stat().st_size,
                        source_root_id,
                        "skipped_ignored",
                    )
                )
                _enforce_file_count(entries, config)
                continue
            if _depth(relative_path) > config.rag_code_max_depth:
                raise ValueError("Code source exceeds the configured maximum depth")
            entries.append(
                _skipped_entry(
                    relative_path,
                    file_path.stat().st_size,
                    source_root_id,
                    "skipped_ignored",
                )
            )
            _enforce_file_count(entries, config)
    return entries


def _entry_from_local_file(
    file_path: Path,
    relative_path: str,
    *,
    source_root_id: str,
    config: RAGConfig,
    ignore_globs: tuple[str, ...],
) -> CodeSourceFile:
    size = file_path.stat().st_size
    if not file_path.is_file():
        return _skipped_entry(relative_path, size, source_root_id, "skipped_ignored")
    if _depth(relative_path) > config.rag_code_max_depth:
        raise ValueError("Code source exceeds the configured maximum depth")
    if _matches_glob(relative_path, ignore_globs):
        return _skipped_entry(relative_path, size, source_root_id, "skipped_ignored")
    if _is_secret_path(relative_path):
        return _skipped_entry(relative_path, size, source_root_id, "skipped_secret")
    if size > config.rag_code_max_file_bytes:
        return _skipped_entry(relative_path, size, source_root_id, "skipped_oversize")
    content = file_path.read_bytes()
    return _entry_from_bytes(relative_path, content, source_root_id)


def _collect_zip_entries(
    archive: Path,
    source_root_id: str,
    config: RAGConfig,
    ignore_globs: tuple[str, ...],
) -> list[CodeSourceFile]:
    entries: list[CodeSourceFile] = []
    uncompressed_bytes = 0
    with zipfile.ZipFile(archive) as zip_archive:
        for info in zip_archive.infolist():
            relative_path = _safe_archive_member_path(info.filename)
            if info.is_dir():
                continue
            if _is_zipinfo_symlink(info):
                raise ValueError("Uploaded code archives must not contain symlinks")
            uncompressed_bytes += info.file_size
            _enforce_archive_uncompressed_size(uncompressed_bytes, config)
            if _depth(relative_path) > config.rag_code_max_depth:
                raise ValueError("Code source exceeds the configured maximum depth")
            if _matches_glob(relative_path, ignore_globs):
                entries.append(
                    _skipped_entry(relative_path, info.file_size, source_root_id, "skipped_ignored")
                )
            elif _is_secret_path(relative_path):
                entries.append(
                    _skipped_entry(relative_path, info.file_size, source_root_id, "skipped_secret")
                )
            elif info.file_size > config.rag_code_max_file_bytes:
                entries.append(
                    _skipped_entry(
                        relative_path, info.file_size, source_root_id, "skipped_oversize"
                    )
                )
            else:
                content = zip_archive.read(info)
                if len(content) != info.file_size:
                    raise ValueError("Uploaded code archive member size is inconsistent")
                entries.append(_entry_from_bytes(relative_path, content, source_root_id))
            _enforce_file_count(entries, config)
    return sorted(entries, key=lambda item: item.path)


def _collect_tar_entries(
    archive: Path,
    source_root_id: str,
    config: RAGConfig,
    ignore_globs: tuple[str, ...],
) -> list[CodeSourceFile]:
    entries: list[CodeSourceFile] = []
    uncompressed_bytes = 0
    with tarfile.open(archive) as tar_archive:
        for member in tar_archive.getmembers():
            relative_path = _safe_archive_member_path(member.name)
            if member.isdir():
                continue
            if member.issym() or member.islnk():
                raise ValueError("Uploaded code archives must not contain links")
            if not member.isfile():
                raise ValueError("Uploaded code archives may contain regular files only")
            uncompressed_bytes += member.size
            _enforce_archive_uncompressed_size(uncompressed_bytes, config)
            if _depth(relative_path) > config.rag_code_max_depth:
                raise ValueError("Code source exceeds the configured maximum depth")
            if _matches_glob(relative_path, ignore_globs):
                entries.append(
                    _skipped_entry(relative_path, member.size, source_root_id, "skipped_ignored")
                )
            elif _is_secret_path(relative_path):
                entries.append(
                    _skipped_entry(relative_path, member.size, source_root_id, "skipped_secret")
                )
            elif member.size > config.rag_code_max_file_bytes:
                entries.append(
                    _skipped_entry(relative_path, member.size, source_root_id, "skipped_oversize")
                )
            else:
                extracted = tar_archive.extractfile(member)
                if extracted is None:
                    raise ValueError("Uploaded code archive member could not be read")
                content = extracted.read(config.rag_code_max_file_bytes + 1)
                if len(content) != member.size:
                    raise ValueError("Uploaded code archive member size is inconsistent")
                entries.append(_entry_from_bytes(relative_path, content, source_root_id))
            _enforce_file_count(entries, config)
    return sorted(entries, key=lambda item: item.path)


def _entry_from_bytes(relative_path: str, content: bytes, source_root_id: str) -> CodeSourceFile:
    if _looks_binary(content):
        return _skipped_entry(relative_path, len(content), source_root_id, "skipped_binary")
    if _contains_secret(content):
        return _skipped_entry(relative_path, len(content), source_root_id, "skipped_secret")

    language = _language_for_path(relative_path)
    parser_eligible = language is not None
    return CodeSourceFile(
        path=relative_path,
        size_bytes=len(content),
        sha256=hashlib.sha256(content).hexdigest(),
        language=language,
        parser_eligible=parser_eligible,
        parse_status="degraded" if parser_eligible else "unsupported",
        source_root_id=source_root_id,
    )


def _skipped_entry(
    relative_path: str,
    size: int,
    source_root_id: str,
    parse_status: str,
) -> CodeSourceFile:
    return CodeSourceFile(
        path=relative_path,
        size_bytes=size,
        sha256=None,
        language=_language_for_path(relative_path),
        parser_eligible=False,
        parse_status=parse_status,
        source_root_id=source_root_id,
    )


def _build_manifest(
    *,
    source_root_id: str,
    source_kind: str,
    files: list[CodeSourceFile],
    config: RAGConfig,
) -> CodeSourceManifest:
    _enforce_file_count(files, config)
    total_size = sum(
        file.size_bytes for file in files if file.parse_status not in {"skipped_ignored"}
    )
    if total_size > config.rag_code_max_total_bytes:
        raise ValueError("Code source exceeds the configured total byte limit")
    skipped_counts: dict[str, int] = {}
    for file in files:
        if file.parse_status.startswith("skipped_"):
            skipped_counts[file.parse_status] = skipped_counts.get(file.parse_status, 0) + 1
    return CodeSourceManifest(
        schema_version="code-source-snapshot/v1",
        source_root_id=source_root_id,
        source_kind=source_kind,
        files=files,
        total_files=len(files),
        eligible_files=sum(1 for file in files if file.parser_eligible),
        total_size_bytes=total_size,
        skipped_counts=skipped_counts,
    )


def _ensure_under_allowed_roots(source: Path, config: RAGConfig) -> None:
    allowed_roots = _configured_allowed_roots(config)
    if not allowed_roots:
        raise ValueError("At least one code allowed root must be configured")
    if not any(source == root or source.is_relative_to(root) for root in allowed_roots):
        raise ValueError("Code source path is outside configured allowed roots")


def _configured_allowed_roots(config: RAGConfig) -> list[Path]:
    raw_roots = config.rag_code_allowed_roots.replace(os.pathsep, ",")
    roots: list[Path] = []
    for raw_root in raw_roots.split(","):
        stripped = raw_root.strip()
        if stripped:
            roots.append(Path(stripped).expanduser().resolve(strict=True))
    return roots


def _ignore_globs(
    config: RAGConfig,
    repository_root: Path | None = None,
    *,
    extra_globs: tuple[str, ...] = (),
) -> tuple[str, ...]:
    configured = tuple(
        pattern.strip() for pattern in config.rag_code_ignore_globs.split(",") if pattern.strip()
    )
    gitignore_globs = _local_gitignore_globs(repository_root) if repository_root is not None else ()
    return (*BUILT_IN_IGNORE_GLOBS, *configured, *gitignore_globs, *extra_globs)


def _local_gitignore_globs(repository_root: Path) -> tuple[str, ...]:
    gitignore_path = repository_root / ".gitignore"
    if not gitignore_path.is_file() or gitignore_path.is_symlink():
        return ()
    return _gitignore_globs_from_text(gitignore_path.read_text(encoding="utf-8", errors="replace"))


def _zip_gitignore_globs(archive: Path) -> tuple[str, ...]:
    with zipfile.ZipFile(archive) as zip_archive:
        for info in zip_archive.infolist():
            try:
                relative_path = _safe_archive_member_path(info.filename)
            except ValueError:
                continue
            if (
                relative_path == ".gitignore"
                and not info.is_dir()
                and not _is_zipinfo_symlink(info)
            ):
                return _gitignore_globs_from_text(
                    zip_archive.read(info).decode("utf-8", errors="replace")
                )
    return ()


def _tar_gitignore_globs(archive: Path) -> tuple[str, ...]:
    with tarfile.open(archive) as tar_archive:
        for member in tar_archive.getmembers():
            try:
                relative_path = _safe_archive_member_path(member.name)
            except ValueError:
                continue
            if relative_path == ".gitignore" and member.isfile():
                extracted = tar_archive.extractfile(member)
                if extracted is None:
                    return ()
                return _gitignore_globs_from_text(
                    extracted.read().decode("utf-8", errors="replace")
                )
    return ()


def _gitignore_globs_from_text(text: str) -> tuple[str, ...]:
    patterns: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("!"):
            continue
        normalized = line.lstrip("/").strip()
        if not normalized:
            continue
        if normalized.endswith("/"):
            patterns.append(f"{normalized.rstrip('/')} /**".replace(" ", ""))
        else:
            patterns.append(normalized)
    return tuple(patterns)


def _relative_manifest_path(relative_path: Path) -> str:
    return _stable_relative_path(str(PurePosixPath(*relative_path.parts)))


def _safe_archive_member_path(member_name: str) -> str:
    return _stable_relative_path(member_name)


def _stable_relative_path(raw_path: str) -> str:
    if WINDOWS_DRIVE_ABSOLUTE_PATTERN.match(raw_path) or raw_path.startswith(("//", r"\\")):
        raise ValueError("Code source paths must be repository-relative")
    normalized = raw_path.replace("\\", "/")
    path = PurePosixPath(normalized)
    parts = [part for part in path.parts if part not in {"", "/", "."}]
    if path.is_absolute() or normalized.startswith("/") or ".." in parts:
        raise ValueError("Code source paths must be repository-relative and must not contain '..'")
    if not parts:
        raise ValueError("Code source paths must name a file")
    return str(PurePosixPath(*parts))


def _matches_glob(relative_path: str, patterns: tuple[str, ...]) -> bool:
    path = relative_path.strip("/")
    parts = PurePosixPath(path).parts
    for pattern in patterns:
        normalized = pattern.strip().strip("/")
        if not normalized:
            continue
        if fnmatch.fnmatch(path, normalized) or PurePosixPath(path).match(normalized):
            return True
        if normalized.endswith("/**"):
            directory = normalized[:-3].strip("/")
            if directory in parts or path == directory:
                return True
        if "/" not in normalized and any(fnmatch.fnmatch(part, normalized) for part in parts):
            return True
    return False


def _is_secret_path(relative_path: str) -> bool:
    return _matches_glob(relative_path, SECRET_GLOBS)


def _language_for_path(relative_path: str) -> str | None:
    suffix = PurePosixPath(relative_path).suffix.lower()
    if suffix not in CODE_INGESTION_SUPPORTED_EXTENSIONS:
        return None
    return EXTENSION_LANGUAGE_MAP.get(suffix)


def _looks_binary(content: bytes) -> bool:
    probe = content[:BINARY_PROBE_BYTES]
    if b"\x00" in probe:
        return True
    try:
        _ = probe.decode("utf-8")
    except UnicodeDecodeError:
        return True
    return False


def _contains_secret(content: bytes) -> bool:
    probe = content[: max(len(content), BINARY_PROBE_BYTES)]
    return any(pattern.search(probe) for pattern in SECRET_CONTENT_PATTERNS)


def _depth(relative_path: str) -> int:
    return len(PurePosixPath(relative_path).parts)


def _enforce_file_count(entries: list[CodeSourceFile], config: RAGConfig) -> None:
    if len(entries) > config.rag_code_max_files:
        raise ValueError("Code source exceeds the configured file count limit")


def _enforce_archive_uncompressed_size(total_size: int, config: RAGConfig) -> None:
    if total_size > config.rag_code_max_archive_uncompressed_bytes:
        raise ValueError("Uploaded code archive exceeds the configured uncompressed byte limit")


def _is_zipinfo_symlink(info: zipfile.ZipInfo) -> bool:
    return (info.external_attr >> 16) & 0o170000 == 0o120000

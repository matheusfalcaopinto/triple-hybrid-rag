# pyright: reportMissingTypeStubs=false
"""
Opt-in Obsidian Markdown parser contract.

This module parses Obsidian-flavored Markdown into plain body text plus a stable
`metadata.obsidian` payload. It is intentionally standalone and read-only so the
generic Markdown loader remains unchanged unless callers explicitly choose this
parser boundary.
"""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import NotRequired, TypedDict, cast

from triple_hybrid_rag.config import RAGConfig, get_settings

FRONTMATTER_BOUNDARY = "---"
FENCE_PATTERN = re.compile(r"^\s*(```|~~~)")
HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
INLINE_TAG_PATTERN = re.compile(r"(?<![\w/])#([A-Za-z0-9][A-Za-z0-9_/-]*)")
MARKDOWN_LINK_PATTERN = re.compile(r"(?<!!)(?<!\[)\[([^\]\n]+)\]\(([^)\n]+)\)")
OBSIDIAN_LINK_PATTERN = re.compile(r"(!?)\[\[([^\]\n]+)\]\]")
WINDOWS_DRIVE_ABSOLUTE_PATTERN = re.compile(r"^[A-Za-z]:[/\\]")
DEFAULT_SKIPPED_DIRECTORIES = frozenset({".obsidian", ".trash", ".git"})
NESTED_ARCHIVE_EXTENSIONS = frozenset({".zip", ".tar", ".tgz", ".gz", ".bz2", ".xz", ".7z", ".rar"})

FrontmatterValue = str | list[str]
Frontmatter = dict[str, FrontmatterValue]


class ObsidianLinkOrigin(TypedDict):
    """Location of one parsed Obsidian link in parser-owned source coordinates."""

    schema_version: str
    source_domain: str
    char_start: int | None
    char_end: int | None
    line_start: int
    line_end: int
    raw_text: str
    body_text_length: NotRequired[int]


class ObsidianLink(TypedDict):
    """Internal Obsidian link shape used during parsing."""

    target: str
    alias: str | None
    heading: str | None
    block_id: str | None
    embed: bool
    source: str
    origin: NotRequired[ObsidianLinkOrigin]


class PublicObsidianLink(TypedDict):
    """Public link shape stored in metadata."""

    target: str
    alias: str | None
    heading: str | None
    block_id: str | None
    source: str
    origin: NotRequired[ObsidianLinkOrigin]


class ObsidianHeading(TypedDict):
    """Public heading shape stored in metadata."""

    level: int
    text: str
    slug: str
    line: int


class MarkdownLink(TypedDict):
    """Markdown link shape stored in metadata."""

    text: str
    target: str


class UnresolvedLink(TypedDict):
    """Unresolved note target shape stored in metadata."""

    target: str
    normalized_target: str


@dataclass(frozen=True)
class ObsidianParseRequest:
    """Input contract for the Obsidian parser."""

    text: str
    vault_id: str
    vault_name: str
    note_path: str | Path
    import_run_id: str | None = None
    source_kind: str = "obsidian_note"
    known_note_paths: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ObsidianParsedNote:
    """Parsed note body plus metadata payload."""

    body_text: str
    metadata: dict[str, object]


@dataclass(frozen=True)
class ObsidianSnapshotFile:
    """Public manifest entry for a vault-relative snapshot file."""

    path: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class ObsidianVaultSnapshotManifest:
    """Read-only Obsidian vault source manifest shared by all acquisition modes."""

    schema_version: str
    vault_id: str
    vault_name: str
    source_kind: str
    snapshot_id: str
    files: list[ObsidianSnapshotFile]
    total_files: int
    total_size_bytes: int
    skipped_directories: list[str] = field(default_factory=list)

    def to_public_dict(self) -> dict[str, object]:
        """Return a JSON-safe manifest containing only vault-relative file paths."""
        payload = asdict(self)
        payload["files"] = [asdict(file) for file in self.files]
        return payload


def parse_obsidian_note(request: ObsidianParseRequest) -> ObsidianParsedNote:
    """Parse an Obsidian Markdown note without touching the filesystem.

    Args:
        request: Parser input containing note text and caller-supplied vault context.

    Returns:
        Body text with YAML frontmatter removed and `metadata.obsidian` populated.
    """
    note_path = _stable_note_path(request.note_path)
    note_title = PurePosixPath(note_path).stem
    body_text, frontmatter, frontmatter_errors, frontmatter_text = _split_frontmatter(request.text)
    searchable_body = _strip_fenced_code_blocks(body_text)

    headings = _extract_headings(searchable_body)
    links = _extract_obsidian_links(searchable_body, frontmatter_text)
    wikilinks = [link for link in links if not link["embed"]]
    embeds = [link for link in links if link["embed"]]
    markdown_links = _extract_markdown_links(searchable_body)
    tags = _stable_strings(
        [*_frontmatter_tags(frontmatter), *_extract_inline_tags(searchable_body)]
    )
    aliases = _stable_strings(_frontmatter_aliases(frontmatter))
    unresolved_links = _find_unresolved_links(wikilinks, request.known_note_paths, note_path)

    obsidian_metadata: dict[str, object] = {
        "vault_id": request.vault_id,
        "vault_name": request.vault_name,
        "note_path": note_path,
        "note_title": note_title,
        "frontmatter": frontmatter,
        "frontmatter_errors": frontmatter_errors,
        "tags": tags,
        "aliases": aliases,
        "headings": headings,
        "wikilinks": [_public_link(link) for link in wikilinks],
        "embeds": [_public_link(link) for link in embeds],
        "unresolved_links": unresolved_links,
        "source_kind": request.source_kind,
        "source_hash": hashlib.sha256(request.text.encode("utf-8")).hexdigest(),
        "import_run_id": request.import_run_id,
    }
    if markdown_links:
        obsidian_metadata["markdown_links"] = markdown_links

    return ObsidianParsedNote(body_text=body_text, metadata={"obsidian": obsidian_metadata})


def acquire_local_obsidian_vault_snapshot(
    vault_path: str | Path,
    *,
    vault_id: str,
    vault_name: str,
    config: RAGConfig | None = None,
) -> ObsidianVaultSnapshotManifest:
    """Create a read-only manifest for a backend-local Obsidian vault path.

    Args:
        vault_path: Backend-local vault directory to inspect.
        vault_id: Public vault identifier for downstream sync.
        vault_name: Public display name for downstream sync.
        config: Optional settings containing allowed roots and limits.

    Returns:
        Public manifest with vault-relative file paths only.

    Raises:
        ValueError: If the vault path or any discovered file violates safety policy.
    """
    settings = config or get_settings()
    vault = Path(vault_path).expanduser().resolve(strict=True)
    if not vault.is_dir():
        raise ValueError("Obsidian vault path must be an existing directory")
    _ensure_vault_under_allowed_roots(vault, settings)

    skipped_directories: set[str] = set()
    files = _collect_local_snapshot_files(vault, settings, skipped_directories)
    return _build_manifest(
        vault_id=vault_id,
        vault_name=vault_name,
        source_kind="backend_local_path",
        files=files,
        skipped_directories=skipped_directories,
    )


def acquire_uploaded_obsidian_snapshot(
    snapshot_path: str | Path,
    *,
    vault_id: str,
    vault_name: str,
    config: RAGConfig | None = None,
) -> ObsidianVaultSnapshotManifest:
    """Create a safe manifest for an uploaded zip archive or folder snapshot.

    Args:
        snapshot_path: Path to an upload staging directory or zip archive.
        vault_id: Public vault identifier for downstream sync.
        vault_name: Public display name for downstream sync.
        config: Optional settings containing size and file limits.

    Returns:
        Public manifest with vault-relative file paths only.

    Raises:
        ValueError: If upload contents violate snapshot safety policy.
    """
    settings = config or get_settings()
    snapshot = Path(snapshot_path).expanduser().resolve(strict=True)
    skipped_directories: set[str] = set()
    if snapshot.is_dir():
        files = _collect_local_snapshot_files(snapshot, settings, skipped_directories)
        source_kind = "uploaded_folder_snapshot"
    elif snapshot.is_file() and snapshot.suffix.lower() == ".zip":
        files = _collect_zip_snapshot_files(snapshot, settings, skipped_directories)
        source_kind = "uploaded_zip_snapshot"
    else:
        raise ValueError("Uploaded Obsidian snapshot must be a directory or .zip archive")

    return _build_manifest(
        vault_id=vault_id,
        vault_name=vault_name,
        source_kind=source_kind,
        files=files,
        skipped_directories=skipped_directories,
    )


def _stable_note_path(note_path: str | Path) -> str:
    original_path = str(note_path)
    if WINDOWS_DRIVE_ABSOLUTE_PATTERN.match(original_path) or original_path.startswith(
        ("//", r"\\")
    ):
        raise ValueError("Obsidian note_path must be vault-relative")

    raw_path = original_path.replace("\\", "/")
    parts = [part for part in PurePosixPath(raw_path).parts if part not in {"", "/", "."}]
    if ".." in parts:
        raise ValueError("Obsidian note_path must be vault-relative and must not contain '..'")
    if Path(raw_path).is_absolute() or raw_path.startswith("/"):
        raise ValueError("Obsidian note_path must be vault-relative")
    return str(PurePosixPath(*parts)) if parts else PurePosixPath(raw_path).name


def _ensure_vault_under_allowed_roots(vault: Path, config: RAGConfig) -> None:
    allowed_roots = _configured_allowed_roots(config)
    if not allowed_roots:
        raise ValueError("At least one Obsidian allowed root must be configured")
    if not any(vault == root or vault.is_relative_to(root) for root in allowed_roots):
        raise ValueError("Obsidian vault path is outside configured allowed roots")


def _configured_allowed_roots(config: RAGConfig) -> list[Path]:
    raw_roots = config.rag_obsidian_allowed_roots.replace(os.pathsep, ",")
    roots: list[Path] = []
    for raw_root in raw_roots.split(","):
        stripped = raw_root.strip()
        if stripped:
            roots.append(Path(stripped).expanduser().resolve(strict=True))
    return roots


def _collect_local_snapshot_files(
    root: Path,
    config: RAGConfig,
    skipped_directories: set[str],
) -> list[ObsidianSnapshotFile]:
    entries: list[ObsidianSnapshotFile] = []
    supported_extensions = _supported_extensions(config)

    for current_root, dirnames, filenames in os.walk(root, followlinks=False):
        current_path = Path(current_root)
        retained_dirnames: list[str] = []
        for dirname in dirnames:
            directory_path = current_path / dirname
            relative_dir = _relative_manifest_path(directory_path.relative_to(root))
            if _is_skipped_directory_path(relative_dir):
                skipped_directories.add(relative_dir)
                continue
            if directory_path.is_symlink():
                raise ValueError("Obsidian vault symlink escapes are not allowed")
            retained_dirnames.append(dirname)
        dirnames[:] = retained_dirnames

        for filename in filenames:
            file_path = current_path / filename
            relative_path = _relative_manifest_path(file_path.relative_to(root))
            if _is_skipped_directory_path(relative_path):
                skipped_directories.add(_hidden_directory_prefix(relative_path))
                continue
            if file_path.is_symlink():
                raise ValueError("Obsidian vault symlink escapes are not allowed")
            resolved_file = file_path.resolve(strict=True)
            if not (resolved_file == root or resolved_file.is_relative_to(root)):
                raise ValueError("Obsidian vault file resolves outside the vault")
            entries.append(
                _snapshot_entry_from_bytes(
                    relative_path,
                    _read_limited_file(file_path, relative_path, config, supported_extensions),
                )
            )
            _enforce_collection_limits(entries, config)

    return sorted(entries, key=lambda item: item.path)


def _collect_zip_snapshot_files(
    archive: Path,
    config: RAGConfig,
    skipped_directories: set[str],
) -> list[ObsidianSnapshotFile]:
    if archive.stat().st_size > config.rag_obsidian_max_archive_bytes:
        raise ValueError("Uploaded Obsidian archive exceeds the configured size limit")
    supported_extensions = _supported_extensions(config)
    entries: list[ObsidianSnapshotFile] = []

    with tempfile.TemporaryDirectory(prefix="obsidian-snapshot-") as sandbox:
        sandbox_root = Path(sandbox).resolve(strict=True)
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                relative_path = _safe_archive_member_path(info.filename)
                if info.is_dir():
                    if _is_skipped_directory_path(relative_path):
                        skipped_directories.add(relative_path)
                    continue
                if _is_zipinfo_symlink(info):
                    raise ValueError("Uploaded Obsidian snapshots must not contain symlinks")
                if _is_skipped_directory_path(relative_path):
                    skipped_directories.add(_hidden_directory_prefix(relative_path))
                    continue
                _validate_snapshot_extension(relative_path, supported_extensions)
                if info.file_size > config.rag_obsidian_max_file_bytes:
                    raise ValueError("Obsidian snapshot file exceeds the configured size limit")
                target = (sandbox_root / relative_path).resolve()
                if not (target == sandbox_root or target.is_relative_to(sandbox_root)):
                    raise ValueError("Uploaded Obsidian archive contains an unsafe path")
                contents = zf.read(info)
                if len(contents) != info.file_size:
                    raise ValueError("Uploaded Obsidian archive member size is inconsistent")
                entries.append(_snapshot_entry_from_bytes(relative_path, contents))
                _enforce_collection_limits(entries, config)

    return sorted(entries, key=lambda item: item.path)


def _safe_archive_member_path(member_name: str) -> str:
    return _stable_note_path(member_name)


def _read_limited_file(
    file_path: Path,
    relative_path: str,
    config: RAGConfig,
    supported_extensions: set[str],
) -> bytes:
    _validate_snapshot_extension(relative_path, supported_extensions)
    size = file_path.stat().st_size
    if size > config.rag_obsidian_max_file_bytes:
        raise ValueError("Obsidian snapshot file exceeds the configured size limit")
    return file_path.read_bytes()


def _snapshot_entry_from_bytes(relative_path: str, contents: bytes) -> ObsidianSnapshotFile:
    return ObsidianSnapshotFile(
        path=relative_path,
        size_bytes=len(contents),
        sha256=hashlib.sha256(contents).hexdigest(),
    )


def _build_manifest(
    *,
    vault_id: str,
    vault_name: str,
    source_kind: str,
    files: list[ObsidianSnapshotFile],
    skipped_directories: set[str],
) -> ObsidianVaultSnapshotManifest:
    snapshot_material = "\n".join(f"{file.path}:{file.sha256}" for file in files)
    return ObsidianVaultSnapshotManifest(
        schema_version="obsidian-vault-snapshot/v1",
        vault_id=vault_id,
        vault_name=vault_name,
        source_kind=source_kind,
        snapshot_id=hashlib.sha256(snapshot_material.encode("utf-8")).hexdigest(),
        files=files,
        total_files=len(files),
        total_size_bytes=sum(file.size_bytes for file in files),
        skipped_directories=sorted(skipped_directories),
    )


def _relative_manifest_path(relative_path: Path) -> str:
    return _stable_note_path(str(PurePosixPath(*relative_path.parts)))


def _supported_extensions(config: RAGConfig) -> set[str]:
    return {
        extension if extension.startswith(".") else f".{extension}"
        for extension in (
            part.strip().lower() for part in config.rag_obsidian_supported_extensions.split(",")
        )
        if extension
    }


def _validate_snapshot_extension(relative_path: str, supported_extensions: set[str]) -> None:
    suffix = PurePosixPath(relative_path).suffix.lower()
    if suffix in NESTED_ARCHIVE_EXTENSIONS:
        raise ValueError("Nested archives are not allowed in Obsidian snapshots")
    if suffix not in supported_extensions:
        raise ValueError(f"Unsupported Obsidian snapshot extension: {suffix or '<none>'}")


def _enforce_collection_limits(entries: list[ObsidianSnapshotFile], config: RAGConfig) -> None:
    if len(entries) > config.rag_obsidian_max_files:
        raise ValueError("Obsidian snapshot exceeds the configured file count limit")
    total_size = sum(entry.size_bytes for entry in entries)
    if total_size > config.rag_obsidian_max_expanded_bytes:
        raise ValueError("Obsidian snapshot exceeds the configured expanded size limit")


def _is_skipped_directory_path(relative_path: str) -> bool:
    parts = PurePosixPath(relative_path).parts
    return any(part in DEFAULT_SKIPPED_DIRECTORIES for part in parts[:-1]) or any(
        part in DEFAULT_SKIPPED_DIRECTORIES for part in parts if relative_path.endswith(part)
    )


def _hidden_directory_prefix(relative_path: str) -> str:
    for part in PurePosixPath(relative_path).parts:
        if part in DEFAULT_SKIPPED_DIRECTORIES:
            return part
    return relative_path


def _is_zipinfo_symlink(info: zipfile.ZipInfo) -> bool:
    return (info.external_attr >> 16) & 0o170000 == 0o120000


def _split_frontmatter(text: str) -> tuple[str, Frontmatter, list[str], str]:
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != FRONTMATTER_BOUNDARY:
        return text, {}, [], ""

    for index in range(1, len(lines)):
        if lines[index].strip() == FRONTMATTER_BOUNDARY:
            frontmatter_text = "".join(lines[1:index])
            body_text = "".join(lines[index + 1 :])
            frontmatter, errors = _parse_frontmatter(frontmatter_text)
            return body_text, frontmatter, errors, frontmatter_text

    return text, {}, ["frontmatter closing boundary not found"], "".join(lines[1:])


def _parse_frontmatter(text: str) -> tuple[Frontmatter, list[str]]:
    frontmatter: Frontmatter = {}
    errors: list[str] = []
    current_key: str | None = None

    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if raw_line.startswith((" ", "\t")) and stripped.startswith("- "):
            if current_key is None:
                errors.append(f"line {line_number}: list item without key")
                continue
            existing_value = frontmatter.get(current_key)
            if existing_value is None:
                list_value: list[str] = []
                frontmatter[current_key] = list_value
            elif isinstance(existing_value, list):
                list_value = existing_value
            else:
                errors.append(f"line {line_number}: mixed scalar and list values for {current_key}")
                continue
            list_value.append(_parse_scalar(stripped[2:].strip()))
            continue
        if ":" not in raw_line:
            errors.append(f"line {line_number}: expected key: value")
            current_key = None
            continue

        key, raw_value = raw_line.split(":", 1)
        key = key.strip()
        if not key:
            errors.append(f"line {line_number}: empty key")
            current_key = None
            continue
        value = raw_value.strip()
        current_key = key
        frontmatter[key] = [] if value == "" else _parse_value(value)

    if errors:
        return {}, errors
    return frontmatter, []


def _parse_value(value: str) -> FrontmatterValue:
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(item.strip()) for item in _split_inline_list(inner)]
    return _parse_scalar(value)


def _split_inline_list(value: str) -> list[str]:
    items: list[str] = []
    current: list[str] = []
    quote: str | None = None
    for char in value:
        if char in {'"', "'"}:
            quote = None if quote == char else char if quote is None else quote
        if char == "," and quote is None:
            items.append("".join(current))
            current = []
            continue
        current.append(char)
    items.append("".join(current))
    return items


def _parse_scalar(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        return value[1:-1]
    return value


def _strip_fenced_code_blocks(text: str) -> str:
    output: list[str] = []
    in_fence = False
    fence_marker = ""
    for line in text.splitlines(keepends=True):
        match = FENCE_PATTERN.match(line)
        if match:
            marker = match.group(1)
            if not in_fence:
                in_fence = True
                fence_marker = marker
            elif marker == fence_marker:
                in_fence = False
                fence_marker = ""
            output.append(_mask_line_preserving_newlines(line))
            continue
        output.append(_mask_line_preserving_newlines(line) if in_fence else line)
    return "".join(output)


def _mask_line_preserving_newlines(line: str) -> str:
    return "".join("\n" if char == "\n" else " " for char in line)


def _quoted_frontmatter_link_segments(text: str) -> list[tuple[str, int]]:
    segments: list[tuple[str, int]] = []
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        _, separator, value = raw_line.partition(":")
        value = value.strip()
        if separator and len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            segments.append((value[1:-1], line_number))
    return segments


def _extract_headings(text: str) -> list[ObsidianHeading]:
    headings: list[ObsidianHeading] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        match = HEADING_PATTERN.match(line)
        if not match:
            continue
        text_value = match.group(2).strip()
        headings.append(
            {
                "level": len(match.group(1)),
                "text": text_value,
                "slug": _slugify_heading(text_value),
                "line": line_number,
            }
        )
    return headings


def _extract_obsidian_links(body_text: str, frontmatter_text: str) -> list[ObsidianLink]:
    parsed_links: list[ObsidianLink] = []
    for match in OBSIDIAN_LINK_PATTERN.finditer(body_text):
        parsed_links.append(
            _parse_obsidian_link(
                match.group(2),
                embed=match.group(1) == "!",
                source="body",
                origin=_link_origin(
                    source_domain="body",
                    char_start=match.start(),
                    char_end=match.end(),
                    line_start=_line_number_for_offset(body_text, match.start()),
                    line_end=_line_number_for_offset(body_text, match.end()),
                    raw_text=match.group(0),
                    body_text_length=len(body_text),
                ),
            )
        )
    for text, line_number in _quoted_frontmatter_link_segments(frontmatter_text):
        for match in OBSIDIAN_LINK_PATTERN.finditer(text):
            parsed_links.append(
                _parse_obsidian_link(
                    match.group(2),
                    embed=match.group(1) == "!",
                    source="frontmatter",
                    origin=_link_origin(
                        source_domain="frontmatter",
                        char_start=None,
                        char_end=None,
                        line_start=line_number,
                        line_end=line_number,
                        raw_text=match.group(0),
                    ),
                )
            )
    return sorted(
        parsed_links,
        key=lambda link: (
            link["target"].lower(),
            (link["heading"] or "").lower(),
            (link["block_id"] or "").lower(),
            (link["alias"] or "").lower(),
            link["source"],
            link["embed"],
            _origin_sort_key(link.get("origin")),
        ),
    )


def _line_number_for_offset(text: str, offset: int) -> int:
    return text.count("\n", 0, max(offset, 0)) + 1


def _origin_sort_key(origin: object) -> tuple[int, int, str]:
    if not isinstance(origin, dict):
        return (-1, -1, "")
    char_start = origin.get("char_start")
    line_start = origin.get("line_start")
    return (
        int(char_start) if isinstance(char_start, int) else -1,
        int(line_start) if isinstance(line_start, int) else -1,
        str(origin.get("raw_text") or ""),
    )


def _link_origin(
    *,
    source_domain: str,
    char_start: int | None,
    char_end: int | None,
    line_start: int,
    line_end: int,
    raw_text: str,
    body_text_length: int | None = None,
) -> ObsidianLinkOrigin:
    origin: ObsidianLinkOrigin = {
        "schema_version": "obsidian-link-origin/v1",
        "source_domain": source_domain,
        "char_start": char_start,
        "char_end": char_end,
        "line_start": line_start,
        "line_end": line_end,
        "raw_text": raw_text,
    }
    if body_text_length is not None:
        origin["body_text_length"] = body_text_length
    return origin


def _parse_obsidian_link(
    raw_value: str,
    *,
    embed: bool,
    source: str,
    origin: ObsidianLinkOrigin | None = None,
) -> ObsidianLink:
    target_part, alias = _split_once(raw_value.strip(), "|")
    target = target_part.strip()
    heading = None
    block_id = None
    if "#" in target:
        target, heading = _split_once(target, "#")
        heading = heading.strip() if heading is not None else None
        heading = heading or None
    if "^" in target:
        target, block_id = _split_once(target, "^")
        block_id = block_id.strip() if block_id is not None else None
        block_id = block_id or None
    link: ObsidianLink = {
        "target": target.strip(),
        "alias": alias.strip() if alias else None,
        "heading": heading,
        "block_id": block_id,
        "embed": embed,
        "source": source,
    }
    if origin is not None:
        link["origin"] = origin
    return link


def _split_once(value: str, separator: str) -> tuple[str, str | None]:
    if separator not in value:
        return value, None
    left, right = value.split(separator, 1)
    return left, right


def _extract_markdown_links(text: str) -> list[MarkdownLink]:
    links: list[MarkdownLink] = [
        {"text": match.group(1).strip(), "target": match.group(2).strip()}
        for match in MARKDOWN_LINK_PATTERN.finditer(text)
    ]
    return sorted(
        {(_link["text"], _link["target"]): _link for _link in links}.values(),
        key=lambda link: (link["target"].lower(), link["text"].lower()),
    )


def _extract_inline_tags(text: str) -> list[str]:
    return [match.group(1).strip("/") for match in INLINE_TAG_PATTERN.finditer(text)]


def _frontmatter_tags(frontmatter: Frontmatter) -> list[str]:
    values = _as_list(frontmatter.get("tags", []))
    return [str(value).removeprefix("#").strip("/") for value in values if str(value).strip()]


def _frontmatter_aliases(frontmatter: Frontmatter) -> list[str]:
    values = [
        *_as_list(frontmatter.get("aliases", [])),
        *_as_list(frontmatter.get("alias", [])),
    ]
    return [str(value).strip() for value in values if str(value).strip()]


def _as_list(value: object) -> list[object]:
    if value is None:
        return []
    if isinstance(value, list):
        return cast(list[object], value)
    return [value]


def _find_unresolved_links(
    wikilinks: list[ObsidianLink], known_note_paths: list[str], current_note_path: str
) -> list[UnresolvedLink]:
    known_targets = _known_note_targets(known_note_paths, current_note_path)
    unresolved: list[UnresolvedLink] = []
    seen: set[str] = set()
    for link in wikilinks:
        target = link["target"]
        if _looks_like_attachment(target) or _normalize_link_target(target) in known_targets:
            continue
        normalized = _normalize_link_target(target)
        if normalized in seen:
            continue
        seen.add(normalized)
        unresolved.append({"target": target, "normalized_target": normalized})
    return sorted(unresolved, key=lambda item: item["normalized_target"].lower())


def _known_note_targets(known_note_paths: list[str], current_note_path: str) -> set[str]:
    targets = {
        _normalize_link_target(current_note_path),
        _normalize_link_target(PurePosixPath(current_note_path).stem),
    }
    for path_value in known_note_paths:
        stable_path = _stable_note_path(path_value)
        posix = PurePosixPath(stable_path)
        targets.add(_normalize_link_target(stable_path))
        targets.add(_normalize_link_target(posix.with_suffix("").as_posix()))
        targets.add(_normalize_link_target(posix.stem))
    return targets


def _normalize_link_target(target: str) -> str:
    return str(PurePosixPath(target.replace("\\", "/")).with_suffix(""))


def _looks_like_attachment(target: str) -> bool:
    return PurePosixPath(target).suffix.lower() in {
        ".avif",
        ".gif",
        ".jpeg",
        ".jpg",
        ".pdf",
        ".png",
        ".svg",
        ".webp",
    }


def _public_link(link: ObsidianLink) -> PublicObsidianLink:
    public: PublicObsidianLink = {
        "target": link["target"],
        "alias": link["alias"],
        "heading": link["heading"],
        "block_id": link["block_id"],
        "source": link["source"],
    }
    if "origin" in link:
        public["origin"] = link["origin"]
    return public


def _stable_strings(values: list[str]) -> list[str]:
    cleaned = {value.strip() for value in values if value.strip()}
    return sorted(cleaned, key=str.casefold)


def _slugify_heading(value: str) -> str:
    slug = re.sub(r"[^a-z0-9\s-]", "", value.lower())
    return re.sub(r"[\s-]+", "-", slug).strip("-")

# pyright: reportMissingImports=false, reportMissingTypeStubs=false, reportPrivateUsage=false, reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownParameterType=false, reportUnknownVariableType=false

from __future__ import annotations

import io
import os
import stat
import tarfile
import zipfile
from pathlib import Path
from typing import cast

import pytest

from triple_hybrid_rag.code_source_scanner import (
    CodeSourceManifest,
    scan_local_code_source,
    scan_uploaded_code_archive,
)
from triple_hybrid_rag.config import RAGConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CODEBASE = PROJECT_ROOT / "tests" / "fixtures" / "codebase_sample"


def _config(root: Path, **overrides: object) -> RAGConfig:
    values: dict[str, object] = {
        "rag_code_allowed_roots": str(root),
        "rag_code_max_files": 100,
        "rag_code_max_file_bytes": 1024,
        "rag_code_max_total_bytes": 16 * 1024,
        "rag_code_max_archive_uncompressed_bytes": 16 * 1024,
        "rag_code_max_depth": 8,
        "rag_code_ignore_globs": ".git/**,node_modules/**,dist/**,build/**,.venv/**,venv/**,__pycache__/**",
    }
    values.update(overrides)
    return RAGConfig(**values)


def _file_by_path(manifest: CodeSourceManifest, path: str) -> dict[str, object]:
    public = cast(list[dict[str, object]], manifest.to_public_dict()["files"])
    return next(file for file in public if file["path"] == path)


def _write_zip(path: Path, files: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name, contents in files.items():
            archive.writestr(name, contents)
    return path


def _write_tar(path: Path, files: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w") as archive:
        for name, contents in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(contents)
            archive.addfile(info, io.BytesIO(contents))
    return path


def test_local_scan_returns_repo_relative_manifest_with_languages() -> None:
    manifest = scan_local_code_source(
        SAMPLE_CODEBASE,
        source_root_id="sample-repo",
        config=_config(SAMPLE_CODEBASE.parent),
    )
    public = manifest.to_public_dict()
    files = cast(list[dict[str, object]], public["files"])
    paths = [file["path"] for file in files]

    assert public["schema_version"] == "code-source-snapshot/v1"
    assert public["source_kind"] == "backend_local_path"
    assert str(SAMPLE_CODEBASE) not in str(public)
    assert "src/app.py" in paths
    assert "web/app.ts" in paths
    assert "web/util.js" in paths
    assert _file_by_path(manifest, "src/app.py")["language"] == "python"
    assert _file_by_path(manifest, "web/app.ts")["language"] == "typescript"
    assert _file_by_path(manifest, "web/util.js")["language"] == "javascript"
    assert _file_by_path(manifest, "README.md")["parse_status"] == "unsupported"
    assert all(file["source_root_id"] == "sample-repo" for file in files)
    assert all(not str(file["path"]).startswith("/") for file in files)


def test_ignored_generated_vendor_and_unsupported_files_are_not_parser_eligible() -> None:
    manifest = scan_local_code_source(
        SAMPLE_CODEBASE,
        source_root_id="sample-repo",
        config=_config(SAMPLE_CODEBASE.parent),
    )

    assert _file_by_path(manifest, "node_modules/pkg/index.js")["parse_status"] == "skipped_ignored"
    assert _file_by_path(manifest, "vendor/lib.js")["parse_status"] == "skipped_ignored"
    assert _file_by_path(manifest, "dist/bundle.min.js")["parse_status"] == "skipped_ignored"
    assert _file_by_path(manifest, "build/app.map")["parse_status"] == "skipped_ignored"
    assert _file_by_path(manifest, "README.md")["parser_eligible"] is False


def test_root_gitignore_patterns_are_honored_without_parser_eligibility() -> None:
    manifest = scan_local_code_source(
        SAMPLE_CODEBASE,
        source_root_id="sample-repo",
        config=_config(SAMPLE_CODEBASE.parent),
    )

    assert _file_by_path(manifest, "ignored_dir/hidden.py")["parse_status"] == "skipped_ignored"
    assert _file_by_path(manifest, "ignored_dir/reinclude.py")["parse_status"] == "skipped_ignored"
    generated = _file_by_path(manifest, "web/generated.generated.ts")
    assert generated["parse_status"] == "skipped_ignored"
    assert generated["parser_eligible"] is False


def test_secret_files_are_skipped_and_not_embedded() -> None:
    manifest = scan_local_code_source(
        SAMPLE_CODEBASE,
        source_root_id="sample-repo",
        config=_config(SAMPLE_CODEBASE.parent),
    )
    public = manifest.to_public_dict()
    payload = str(public)

    assert _file_by_path(manifest, ".env.local")["parse_status"] == "skipped_secret"
    assert _file_by_path(manifest, "keys/dev.pem")["parse_status"] == "skipped_secret"
    assert _file_by_path(manifest, "credentials.json")["parse_status"] == "skipped_secret"
    assert "fixture-token-must-not-leak" not in payload
    assert "fixture-private-key-must-not-leak" not in payload
    assert "fixture-credential-must-not-leak" not in payload
    assert "chunks" not in public
    assert "nodes" not in public
    assert "embeddings" not in public


def test_secret_content_markers_are_skipped_without_content_output(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _ = (repo / "safe.py").write_text("print('safe')\n", encoding="utf-8")
    _ = (repo / "leaky.py").write_text("SECRET_TOKEN = 'do-not-embed'\n", encoding="utf-8")

    manifest = scan_local_code_source(repo, source_root_id="repo", config=_config(tmp_path))

    assert _file_by_path(manifest, "safe.py")["parser_eligible"] is True
    assert _file_by_path(manifest, "leaky.py")["parse_status"] == "skipped_secret"
    assert "do-not-embed" not in str(manifest.to_public_dict())


def test_local_path_requires_allowed_root_and_rejects_symlink_escape(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    _ = (outside / "file.py").write_text("print('outside')\n", encoding="utf-8")

    with pytest.raises(ValueError, match="outside configured allowed roots"):
        _ = scan_local_code_source(outside, source_root_id="repo", config=_config(allowed))

    repo = allowed / "repo"
    repo.mkdir()
    (repo / "linked.py").symlink_to(outside / "file.py")
    with pytest.raises(ValueError, match="symlink"):
        _ = scan_local_code_source(repo, source_root_id="repo", config=_config(allowed))


def test_local_non_regular_files_are_not_read_as_source(tmp_path: Path) -> None:
    if not hasattr(os, "mkfifo"):
        pytest.skip("FIFO creation is not available on this platform")
    repo = tmp_path / "repo"
    repo.mkdir()
    fifo_path = repo / "unsafe.py"
    os.mkfifo(fifo_path)

    manifest = scan_local_code_source(repo, source_root_id="repo", config=_config(tmp_path))

    entry = _file_by_path(manifest, "unsafe.py")
    assert entry["parse_status"] == "skipped_ignored"
    assert entry["parser_eligible"] is False


def test_binary_oversize_file_count_total_bytes_and_depth_caps(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _ = (repo / "binary.py").write_bytes(b"\x00\x01\x02")
    _ = (repo / "large.py").write_text("x" * 20, encoding="utf-8")
    _ = (repo / "a.py").write_text("a = 1\n", encoding="utf-8")
    _ = (repo / "b.py").write_text("b = 2\n", encoding="utf-8")

    manifest = scan_local_code_source(
        repo,
        source_root_id="repo",
        config=_config(tmp_path, rag_code_max_file_bytes=10),
    )
    assert _file_by_path(manifest, "binary.py")["parse_status"] == "skipped_binary"
    assert _file_by_path(manifest, "large.py")["parse_status"] == "skipped_oversize"

    with pytest.raises(ValueError, match="file count"):
        _ = scan_local_code_source(
            repo, source_root_id="repo", config=_config(tmp_path, rag_code_max_files=2)
        )

    with pytest.raises(ValueError, match="total byte"):
        _ = scan_local_code_source(
            repo,
            source_root_id="repo",
            config=_config(tmp_path, rag_code_max_total_bytes=5),
        )

    deep = repo / "one" / "two" / "three"
    deep.mkdir(parents=True)
    _ = (deep / "deep.py").write_text("deep = True\n", encoding="utf-8")
    with pytest.raises(ValueError, match="maximum depth"):
        _ = scan_local_code_source(
            repo, source_root_id="repo", config=_config(tmp_path, rag_code_max_depth=3)
        )


def test_uploaded_zip_and_tar_archives_return_safe_manifest(tmp_path: Path) -> None:
    zip_path = _write_zip(
        tmp_path / "repo.zip",
        {
            "src/app.py": b"print('zip')\n",
            ".gitignore": b"ignored_dir/\n*.generated.ts\n",
            ".env": b"SECRET_TOKEN=zip-secret",
            "ignored_dir/hidden.py": b"print('ignored')\n",
            "web/generated.generated.ts": b"export const ignored = true;",
            "node_modules/pkg/index.js": b"export const ignored = true;",
        },
    )
    tar_path = _write_tar(
        tmp_path / "repo.tar",
        {
            "src/app.py": b"print('tar')\n",
            "web/app.ts": b"export const value: string = 'tar';",
        },
    )

    zip_manifest = scan_uploaded_code_archive(
        zip_path, source_root_id="zip-repo", config=_config(tmp_path)
    )
    tar_manifest = scan_uploaded_code_archive(
        tar_path, source_root_id="tar-repo", config=_config(tmp_path)
    )

    assert zip_manifest.source_kind == "uploaded_zip_archive"
    assert tar_manifest.source_kind == "uploaded_tar_archive"
    assert _file_by_path(zip_manifest, "src/app.py")["parser_eligible"] is True
    assert _file_by_path(zip_manifest, ".env")["parse_status"] == "skipped_secret"
    assert _file_by_path(zip_manifest, "ignored_dir/hidden.py")["parse_status"] == "skipped_ignored"
    assert (
        _file_by_path(zip_manifest, "web/generated.generated.ts")["parse_status"]
        == "skipped_ignored"
    )
    assert (
        _file_by_path(zip_manifest, "node_modules/pkg/index.js")["parse_status"]
        == "skipped_ignored"
    )
    assert "zip-secret" not in str(zip_manifest.to_public_dict())
    assert _file_by_path(tar_manifest, "web/app.ts")["language"] == "typescript"


@pytest.mark.parametrize(
    "member", ["../escape.py", "/absolute.py", "C:/repo/app.py", r"C:\repo\app.py"]
)
def test_zip_slip_and_tar_slip_are_rejected(tmp_path: Path, member: str) -> None:
    zip_path = _write_zip(tmp_path / "unsafe.zip", {member: b"bad"})
    tar_path = _write_tar(tmp_path / "unsafe.tar", {member: b"bad"})

    with pytest.raises(ValueError, match="repository-relative"):
        _ = scan_uploaded_code_archive(zip_path, source_root_id="repo", config=_config(tmp_path))
    with pytest.raises(ValueError, match="repository-relative"):
        _ = scan_uploaded_code_archive(tar_path, source_root_id="repo", config=_config(tmp_path))


def test_archive_rejects_links_and_uncompressed_size_cap(tmp_path: Path) -> None:
    zip_info = zipfile.ZipInfo("linked.py")
    zip_info.external_attr = (stat.S_IFLNK | 0o777) << 16
    zip_path = tmp_path / "link.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(zip_info, "target.py")

    tar_path = tmp_path / "large.tar"
    _ = _write_tar(tar_path, {"large.py": b"x" * 20})

    with pytest.raises(ValueError, match="symlinks"):
        _ = scan_uploaded_code_archive(zip_path, source_root_id="repo", config=_config(tmp_path))
    with pytest.raises(ValueError, match="uncompressed byte"):
        _ = scan_uploaded_code_archive(
            tar_path,
            source_root_id="repo",
            config=_config(tmp_path, rag_code_max_archive_uncompressed_bytes=10),
        )

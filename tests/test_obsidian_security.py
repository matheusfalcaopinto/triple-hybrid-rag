# pyright: reportMissingTypeStubs=false
from __future__ import annotations

import stat
import zipfile
from pathlib import Path
from typing import cast

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.ingestion.obsidian import (
    acquire_local_obsidian_vault_snapshot,
    acquire_uploaded_obsidian_snapshot,
)


def _config(root: Path, **overrides: object) -> RAGConfig:
    values: dict[str, object] = {
        "rag_obsidian_allowed_roots": str(root),
        "rag_obsidian_max_archive_bytes": 1024 * 1024,
        "rag_obsidian_max_expanded_bytes": 1024 * 1024,
        "rag_obsidian_max_files": 100,
        "rag_obsidian_max_file_bytes": 1024,
    }
    values.update(overrides)
    return RAGConfig(**values)


def _write_zip(path: Path, files: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name, contents in files.items():
            archive.writestr(name, contents)
    return path


def _write_symlink_zip(path: Path) -> Path:
    info = zipfile.ZipInfo("linked.md")
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(info, "target.md")
    return path


def test_local_path_under_allowed_root_returns_public_manifest(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    vault.mkdir()
    _ = (vault / "Projects").mkdir()
    _ = (vault / "Projects" / "Alpha.md").write_text("# Alpha", encoding="utf-8")
    _ = (vault / "asset.png").write_bytes(b"image")

    manifest = acquire_local_obsidian_vault_snapshot(
        vault,
        vault_id="vault-1",
        vault_name="Vault",
        config=_config(tmp_path),
    )

    public = manifest.to_public_dict()
    files = cast(list[dict[str, object]], public["files"])
    assert public["schema_version"] == "obsidian-vault-snapshot/v1"
    assert public["source_kind"] == "backend_local_path"
    assert public["total_files"] == 2
    assert [entry["path"] for entry in files] == ["Projects/Alpha.md", "asset.png"]
    assert str(tmp_path) not in str(public)


def test_local_path_outside_allowed_roots_is_rejected(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    _ = (outside / "note.md").write_text("secret", encoding="utf-8")

    with pytest.raises(ValueError, match="outside configured allowed roots"):
        _ = acquire_local_obsidian_vault_snapshot(
            outside,
            vault_id="vault-1",
            vault_name="Vault",
            config=_config(allowed),
        )


def test_local_path_symlink_escape_is_rejected(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    external = tmp_path / "external.md"
    vault.mkdir()
    _ = external.write_text("external", encoding="utf-8")
    (vault / "linked.md").symlink_to(external)

    with pytest.raises(ValueError, match="symlink"):
        _ = acquire_local_obsidian_vault_snapshot(
            vault,
            vault_id="vault-1",
            vault_name="Vault",
            config=_config(tmp_path),
        )


def test_local_snapshot_skips_obsidian_trash_and_git_directories(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    vault.mkdir()
    for dirname in (".obsidian", ".trash", ".git"):
        directory = vault / dirname
        directory.mkdir()
        _ = (directory / "hidden.md").write_text("hidden", encoding="utf-8")
    _ = (vault / "visible.md").write_text("visible", encoding="utf-8")

    manifest = acquire_local_obsidian_vault_snapshot(
        vault,
        vault_id="vault-1",
        vault_name="Vault",
        config=_config(tmp_path),
    )

    assert [entry.path for entry in manifest.files] == ["visible.md"]
    assert manifest.skipped_directories == [".git", ".obsidian", ".trash"]


def test_uploaded_zip_snapshot_returns_common_manifest(tmp_path: Path) -> None:
    archive = _write_zip(tmp_path / "vault.zip", {"A.md": b"# A", "Folder/B.md": b"# B"})

    manifest = acquire_uploaded_obsidian_snapshot(
        archive,
        vault_id="vault-1",
        vault_name="Vault",
        config=_config(tmp_path),
    )

    public = manifest.to_public_dict()
    files = cast(list[dict[str, object]], public["files"])
    assert public["source_kind"] == "uploaded_zip_snapshot"
    assert [entry["path"] for entry in files] == ["A.md", "Folder/B.md"]
    assert str(tmp_path) not in str(public)


def test_uploaded_folder_snapshot_returns_common_manifest(tmp_path: Path) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    _ = (snapshot / "A.md").write_text("# A", encoding="utf-8")

    manifest = acquire_uploaded_obsidian_snapshot(
        snapshot,
        vault_id="vault-1",
        vault_name="Vault",
        config=_config(tmp_path),
    )

    assert manifest.source_kind == "uploaded_folder_snapshot"
    assert [entry.path for entry in manifest.files] == ["A.md"]


@pytest.mark.parametrize(
    "member",
    ["../escape.md", "/absolute.md", "C:/Users/name/vault.md", r"C:\Users\name\vault.md"],
)
def test_unsafe_zip_member_paths_are_rejected(tmp_path: Path, member: str) -> None:
    archive = _write_zip(tmp_path / "vault.zip", {member: b"bad"})

    with pytest.raises(ValueError, match="vault-relative|unsafe path"):
        _ = acquire_uploaded_obsidian_snapshot(
            archive,
            vault_id="vault-1",
            vault_name="Vault",
            config=_config(tmp_path),
        )


def test_zip_slip_snapshot_is_rejected(tmp_path: Path) -> None:
    archive = _write_zip(tmp_path / "vault.zip", {"notes/../../escape.md": b"bad"})

    with pytest.raises(ValueError, match="vault-relative"):
        _ = acquire_uploaded_obsidian_snapshot(
            archive,
            vault_id="vault-1",
            vault_name="Vault",
            config=_config(tmp_path),
        )


def test_zip_symlink_snapshot_is_rejected(tmp_path: Path) -> None:
    archive = _write_symlink_zip(tmp_path / "vault.zip")

    with pytest.raises(ValueError, match="symlinks"):
        _ = acquire_uploaded_obsidian_snapshot(
            archive,
            vault_id="vault-1",
            vault_name="Vault",
            config=_config(tmp_path),
        )


@pytest.mark.parametrize(
    ("member", "message"),
    [
        ("nested.zip", "Nested archives"),
        ("script.exe", "Unsupported Obsidian snapshot extension"),
    ],
)
def test_upload_rejects_nested_archives_and_unsupported_extensions(
    tmp_path: Path,
    member: str,
    message: str,
) -> None:
    archive = _write_zip(tmp_path / "vault.zip", {member: b"bad"})

    with pytest.raises(ValueError, match=message):
        _ = acquire_uploaded_obsidian_snapshot(
            archive,
            vault_id="vault-1",
            vault_name="Vault",
            config=_config(tmp_path),
        )


def test_upload_rejects_oversize_archive(tmp_path: Path) -> None:
    archive = _write_zip(tmp_path / "vault.zip", {"A.md": b"# A"})

    with pytest.raises(ValueError, match="archive exceeds"):
        _ = acquire_uploaded_obsidian_snapshot(
            archive,
            vault_id="vault-1",
            vault_name="Vault",
            config=_config(tmp_path, rag_obsidian_max_archive_bytes=1),
        )


def test_upload_rejects_excessive_expanded_size(tmp_path: Path) -> None:
    archive = _write_zip(tmp_path / "vault.zip", {"A.md": b"123", "B.md": b"456"})

    with pytest.raises(ValueError, match="expanded size"):
        _ = acquire_uploaded_obsidian_snapshot(
            archive,
            vault_id="vault-1",
            vault_name="Vault",
            config=_config(tmp_path, rag_obsidian_max_expanded_bytes=5),
        )


def test_upload_rejects_excessive_file_count(tmp_path: Path) -> None:
    archive = _write_zip(tmp_path / "vault.zip", {"A.md": b"1", "B.md": b"2"})

    with pytest.raises(ValueError, match="file count"):
        _ = acquire_uploaded_obsidian_snapshot(
            archive,
            vault_id="vault-1",
            vault_name="Vault",
            config=_config(tmp_path, rag_obsidian_max_files=1),
        )


def test_upload_rejects_oversize_individual_file(tmp_path: Path) -> None:
    archive = _write_zip(tmp_path / "vault.zip", {"A.md": b"123456"})

    with pytest.raises(ValueError, match="file exceeds"):
        _ = acquire_uploaded_obsidian_snapshot(
            archive,
            vault_id="vault-1",
            vault_name="Vault",
            config=_config(tmp_path, rag_obsidian_max_file_bytes=5),
        )

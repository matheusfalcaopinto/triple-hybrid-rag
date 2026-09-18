"""Public vault commands preserve tenant/source identity and existing local data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from triple_hybrid_rag.cli import _build_parser
from triple_hybrid_rag.cli_vault import (
    run_answer_export,
    run_vault_export,
    run_vault_governance,
    run_vault_lint,
)
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.export.vault_export import VaultExporter
from triple_hybrid_rag.export.wiki import (
    WikiChunkSnapshot,
    WikiDocumentSnapshot,
    WikiExportSnapshot,
    build_wiki_export_bundle,
)
from triple_hybrid_rag.types import Document


def config_for_test(**kwargs: Any) -> RAGConfig:
    settings: dict[str, Any] = {"_env_file": None, **kwargs}
    return RAGConfig(**settings)


class SnapshotRepository:
    def __init__(self, tenant: str = "tenant-a") -> None:
        self.tenant = tenant

    async def load_snapshot(self, tenant_id: str, collection: str | None) -> WikiExportSnapshot:
        assert tenant_id == "tenant-a"
        return WikiExportSnapshot(
            tenant_id=self.tenant,
            documents=(
                WikiDocumentSnapshot(
                    document_id="public-document-id",
                    tenant_id=self.tenant,
                    title="Aurora",
                    source_checksum="sha256",
                    source_ids=("source-1", "source-2"),
                    source_uris=("https://example.invalid/origin", "obsidian://notes/aurora"),
                    occurrence_ids=("occ-1", "occ-2"),
                    evidence_ids=("evidence-1",),
                ),
            ),
            chunks=tuple(
                WikiChunkSnapshot(
                    chunk_id="shared-chunk",
                    tenant_id=self.tenant,
                    document_id="public-document-id",
                    text="Persisted fact 2048",
                    index_in_document=index,
                    occurrence_id=f"occ-{index + 1}",
                )
                for index in range(2)
            ),
        )


@pytest.mark.asyncio
async def test_export_cli_preserves_sources_occurrences_and_repeated_content(
    tmp_path: Path,
) -> None:
    args = _build_parser().parse_args(
        ["export", "vault", "--tenant", "tenant-a", "--output", str(tmp_path)]
    )
    config = config_for_test(rag_vault_export_enabled=True)
    result = await run_vault_export(args, config, repository=SnapshotRepository())
    assert result["file_count"] == 1
    note = tmp_path / "tenant-a" / "aurora.md"
    content = note.read_text()
    assert content.count("Persisted fact 2048") == 2
    bundle = build_wiki_export_bundle(await SnapshotRepository().load_snapshot("tenant-a", None))
    wiki_note = next(
        item.content.decode() for item in bundle.files if item.path.startswith("documents/")
    )
    assert "https://example.invalid/origin" in wiki_note
    for identifier in (
        "public-document-id",
        "occ-1",
        "occ-2",
        "source-1",
        "source-2",
        "https://example.invalid/origin",
    ):
        assert identifier in content
    note.write_text(content + "\nPersonal note to preserve.\n")
    await run_vault_export(args, config, repository=SnapshotRepository())
    repeated = note.read_text()
    assert repeated.count("Persisted fact 2048") == 2
    assert repeated.count("Personal note to preserve.") == 1
    with pytest.raises(ValueError, match="different tenant"):
        await run_vault_export(args, config, repository=SnapshotRepository("tenant-b"))


@pytest.mark.asyncio
async def test_export_refuses_symlinks_and_disabled_flag(tmp_path: Path) -> None:
    config = config_for_test(rag_vault_export_enabled=True)
    args = _build_parser().parse_args(
        ["export", "vault", "--tenant", "tenant-a", "--output", str(tmp_path)]
    )
    with pytest.raises(ValueError, match="disabled"):
        await run_vault_export(args, config_for_test(rag_vault_export_enabled=False))
    outside = tmp_path / "outside"
    outside.mkdir()
    (tmp_path / "tenant-a").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symbolic links"):
        await run_vault_export(args, config, repository=SnapshotRepository())
    assert not list(outside.iterdir())
    with pytest.raises(ValueError, match="traverse"):
        await VaultExporter(config).export_vault([Document(tenant_id="../outside")], tmp_path)


@pytest.mark.asyncio
async def test_answer_cli_preserves_first_answer_and_requires_sources(tmp_path: Path) -> None:
    answer = tmp_path / "answer.txt"
    answer.write_text("The verified fact is 2048.")
    args = _build_parser().parse_args(
        [
            "export",
            "answer",
            "--tenant",
            "tenant-a",
            "--query",
            "What is Aurora?",
            "--answer-file",
            str(answer),
            "--source",
            "occ-1",
            "--output",
            str(tmp_path / "vault"),
        ]
    )
    config = config_for_test(rag_vault_answer_filing_enabled=True)
    result = await run_answer_export(args, config)
    note = Path(result["output"])
    original = note.read_bytes()
    assert "tenant-a/answers" in str(note)
    assert b"occ-1" in original
    answer.write_text("A changed answer must not overwrite the first.")
    with pytest.raises(FileExistsError):
        await run_answer_export(args, config)
    assert note.read_bytes() == original
    args.sources = [" "]
    with pytest.raises(ValueError, match="source references"):
        await run_answer_export(args, config)


def test_vault_lint_cli_reports_issues_and_invalid_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = _build_parser().parse_args(["vault-lint", "--path", str(tmp_path), "--json"])
    config = config_for_test(rag_vault_lint_enabled=True)
    (tmp_path / "note.md").write_text("---\ntitle: Aurora\n---\n[[missing]]\n")
    assert run_vault_lint(args, config) == 1
    assert json.loads(capsys.readouterr().out)["issues"][0]["type"] == "broken_link"
    (tmp_path / "note.md").write_text("---\ntitle: Aurora\n---\nClean.\n")
    assert run_vault_lint(args, config) == 0
    args.path = str(tmp_path / "absent")
    with pytest.raises(ValueError, match="existing directory"):
        run_vault_lint(args, config)


@pytest.mark.asyncio
async def test_vault_governance_cli_materializes_agent_schema(tmp_path: Path) -> None:
    args = _build_parser().parse_args(
        ["vault-governance", "--tenant", "tenant-a", "--output", str(tmp_path), "--materialize"]
    )
    config = config_for_test(rag_vault_governance_enabled=True)

    result = await run_vault_governance(args, config)

    assert result["enabled"] is True
    assert result["materialized"]["written"] is True
    assert result["report"]["passed"] is True
    assert (tmp_path / "tenant-a" / "AGENT_SCHEMA.md").exists()

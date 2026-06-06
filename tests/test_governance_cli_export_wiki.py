# pyright: reportMissingImports=false

"""Governance CLI export-wiki wrapper tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from triple_hybrid_rag import cli
from triple_hybrid_rag.export import WikiExportBundle
from triple_hybrid_rag.export.wiki import (
    WikiDocumentSnapshot,
    WikiExportSnapshot,
    build_wiki_export_bundle,
)


def _snapshot() -> WikiExportSnapshot:
    return WikiExportSnapshot(
        tenant_id="tenant-a",
        collection="docs",
        documents=(
            WikiDocumentSnapshot(
                document_id="doc-1",
                tenant_id="tenant-a",
                title="Governance CLI Source",
                source_checksum="sha256:document",
                collection="docs",
            ),
        ),
    )


def _bundle() -> WikiExportBundle:
    return build_wiki_export_bundle(_snapshot(), generated_at="2026-05-07T00:00:00+00:00")


def test_export_wiki_parser_accepts_governance_format_and_output_only_there() -> None:
    parser = cli._build_parser()

    args = parser.parse_args(
        [
            "export-wiki",
            "--tenant",
            "tenant-a",
            "--collection",
            "docs",
            "--format",
            "zip",
            "--output",
            "wiki.zip",
        ]
    )

    assert args.command == "export-wiki"
    assert args.format == "zip"
    assert args.output == "wiki.zip"

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["doctor", "--format", "zip"])
    assert exc_info.value.code == 2


def test_export_wiki_stdout_default_creates_no_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    expected = _bundle()
    calls: list[tuple[str, str | None]] = []

    class FakeWikiExportService:
        async def export(
            self, *, tenant_id: str, collection: str | None = None
        ) -> WikiExportBundle:
            calls.append((tenant_id, collection))
            return expected

    import triple_hybrid_rag.export as export_module

    monkeypatch.setattr(export_module, "WikiExportService", FakeWikiExportService)
    monkeypatch.chdir(tmp_path)
    args = cli._build_parser().parse_args(
        ["export-wiki", "--tenant", "tenant-a", "--collection", "docs", "--json"]
    )

    with pytest.raises(SystemExit) as exc_info:
        cli._run_governance(args)

    payload = json.loads(capsys.readouterr().out)
    assert exc_info.value.code == 0
    assert calls == [("tenant-a", "docs")]
    assert payload["command"] == "export-wiki"
    assert payload["status"] == "pass"
    assert payload["summary"]["content_hash"] == expected.content_hash
    assert payload["summary"]["output_written"] is False
    assert payload["metadata"]["feature_d_service_wrapper"] is True
    assert payload["metadata"]["read_only"] is True
    assert list(tmp_path.iterdir()) == []


def test_export_wiki_refuses_existing_output_without_overwrite(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    existing_output = tmp_path / "wiki-output"
    existing_output.mkdir()
    marker = existing_output / "keep.txt"
    marker.write_text("do not overwrite", encoding="utf-8")

    class UnexpectedWikiExportService:
        async def export(
            self, *, tenant_id: str, collection: str | None = None
        ) -> WikiExportBundle:
            raise AssertionError("existing output path should be refused before export")

    import triple_hybrid_rag.export as export_module

    monkeypatch.setattr(export_module, "WikiExportService", UnexpectedWikiExportService)
    args = cli._build_parser().parse_args(
        [
            "export-wiki",
            "--tenant",
            "tenant-a",
            "--json",
            "--output",
            str(existing_output),
        ]
    )

    with pytest.raises(SystemExit) as exc_info:
        cli._run_governance(args)

    payload = json.loads(capsys.readouterr().out)
    assert exc_info.value.code == 2
    assert payload["status"] == "invalid"
    assert payload["summary"]["output_written"] is False
    assert payload["metadata"]["output_written"] is False
    assert marker.read_text(encoding="utf-8") == "do not overwrite"
    assert sorted(path.name for path in existing_output.iterdir()) == ["keep.txt"]


def test_export_wiki_explicit_output_writes_service_bundle(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    expected = _bundle()
    output_path = tmp_path / "wiki-json"

    class FakeWikiExportService:
        async def export(
            self, *, tenant_id: str, collection: str | None = None
        ) -> WikiExportBundle:
            return expected

    import triple_hybrid_rag.export as export_module

    monkeypatch.setattr(export_module, "WikiExportService", FakeWikiExportService)
    args = cli._build_parser().parse_args(
        [
            "export-wiki",
            "--tenant",
            "tenant-a",
            "--collection",
            "docs",
            "--json",
            "--format",
            "json",
            "--output",
            str(output_path),
        ]
    )

    with pytest.raises(SystemExit) as exc_info:
        cli._run_governance(args)

    payload = json.loads(capsys.readouterr().out)
    assert exc_info.value.code == 0
    assert payload["summary"]["output_written"] is True
    assert (output_path / "manifest.json").read_bytes() == expected.logical_files["manifest.json"]
    assert (output_path / "index.md").read_bytes() == expected.logical_files["index.md"]


def test_export_wiki_dependency_unavailable_maps_to_exit_3(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class UnavailableWikiExportService:
        async def export(
            self, *, tenant_id: str, collection: str | None = None
        ) -> WikiExportBundle:
            raise OSError("database unavailable")

    import triple_hybrid_rag.export as export_module

    monkeypatch.setattr(export_module, "WikiExportService", UnavailableWikiExportService)
    args = cli._build_parser().parse_args(["export-wiki", "--tenant", "tenant-a", "--json"])

    with pytest.raises(SystemExit) as exc_info:
        cli._run_governance(args)

    payload = json.loads(capsys.readouterr().out)
    assert exc_info.value.code == 3
    assert payload["status"] == "unavailable"

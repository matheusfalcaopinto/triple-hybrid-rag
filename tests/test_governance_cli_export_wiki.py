# pyright: reportMissingImports=false

"""Governance CLI export-wiki wrapper tests."""

from __future__ import annotations

import builtins
import json
from pathlib import Path

import pytest

from triple_hybrid_rag import cli
from triple_hybrid_rag.export import WikiExportBundle
from triple_hybrid_rag.export.wiki import (
    WikiDocumentSnapshot,
    WikiExportSnapshot,
    WikiLogicalFile,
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
    assert payload["summary"]["file_count"] == len(expected.files)
    assert payload["summary"]["logical_paths"] == [file.path for file in expected.files]
    assert payload["summary"]["written_file_count"] == 0
    assert payload["summary"]["written_paths"] == []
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


@pytest.mark.parametrize(
    ("export_format", "expected_written_paths"),
    [
        ("markdown", ["documents/doc-1-governance-cli-source.md", "index.md", "manifest.json"]),
        (
            "json",
            [
                "documents/doc-1-governance-cli-source.md",
                "index.md",
                "manifest.json",
                "reports/evals/eval-gate-summary.json",
                "reports/raw-snapshot.json",
            ],
        ),
    ],
)
def test_export_wiki_explicit_output_reports_written_paths_for_directory_formats(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    export_format: str,
    expected_written_paths: list[str],
) -> None:
    expected = WikiExportBundle(
        tenant_id="tenant-a",
        collection="docs",
        generated_at="2026-05-07T00:00:00+00:00",
        files=(
            *_bundle().files,
            WikiLogicalFile(
                path="reports/raw-snapshot.json",
                media_type="application/json; charset=utf-8",
                content=b"{}\n",
                content_role="diagnostic",
            ),
        ),
        content_hash="sha256:test-content",
        manifest_hash="sha256:test-manifest",
    )
    output_path = tmp_path / f"wiki-{export_format}"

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
            export_format,
            "--output",
            str(output_path),
        ]
    )

    with pytest.raises(SystemExit) as exc_info:
        cli._run_governance(args)

    payload = json.loads(capsys.readouterr().out)
    assert exc_info.value.code == 0
    assert payload["summary"]["output_written"] is True
    assert payload["summary"]["file_count"] == len(expected.files)
    assert payload["summary"]["logical_paths"] == [file.path for file in expected.files]
    assert payload["summary"]["written_file_count"] == len(expected_written_paths)
    assert payload["summary"]["written_paths"] == expected_written_paths
    assert (output_path / "manifest.json").read_bytes() == expected.logical_files["manifest.json"]
    assert (output_path / "index.md").read_bytes() == expected.logical_files["index.md"]
    assert (output_path / "reports" / "raw-snapshot.json").exists() is (export_format == "json")


def test_export_wiki_lazy_helper_import_failure_maps_to_exit_3(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    real_import = builtins.__import__

    def guarded_import(
        name: str,
        globals: dict[str, object] | None = None,
        locals: dict[str, object] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> object:
        if name == "triple_hybrid_rag.export.wiki" and "exported_file_paths" in fromlist:
            raise ModuleNotFoundError("missing wiki export helper")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    args = cli._build_parser().parse_args(["export-wiki", "--tenant", "tenant-a", "--json"])

    with pytest.raises(SystemExit) as exc_info:
        cli._run_governance(args)

    payload = json.loads(capsys.readouterr().out)
    assert exc_info.value.code == 3
    assert payload["status"] == "unavailable"
    assert payload["summary"]["output_written"] is False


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


def test_export_wiki_zip_reports_archive_entries(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    expected = _bundle()
    output_path = tmp_path / "wiki.zip"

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
            "--json",
            "--format",
            "zip",
            "--output",
            str(output_path),
        ]
    )

    with pytest.raises(SystemExit) as exc_info:
        cli._run_governance(args)

    payload = json.loads(capsys.readouterr().out)
    assert exc_info.value.code == 0
    assert payload["summary"]["written_file_count"] == len(expected.files)
    assert payload["summary"]["written_paths"] == [file.path for file in expected.files]


def test_wiki_export_bundle_rejects_invalid_serialization_format(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unsupported wiki export format"):
        _bundle().write_to_directory(tmp_path / "out", format="html")  # type: ignore[arg-type]

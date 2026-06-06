# pyright: reportMissingImports=false

import argparse
import json
from pathlib import Path

import pytest

from triple_hybrid_rag.export import WikiExportBundle, WikiExportService
from triple_hybrid_rag.export.wiki import (
    AsyncPGWikiExportSnapshotRepository,
    WikiDocumentSnapshot,
    WikiExportSnapshot,
    WikiExportSnapshotRepository,
    build_wiki_export_bundle,
)


class _Repository:
    def __init__(self, snapshot: WikiExportSnapshot) -> None:
        self.snapshot = snapshot
        self.calls: list[tuple[str, str | None]] = []

    async def load_snapshot(self, tenant_id: str, collection: str | None) -> WikiExportSnapshot:
        self.calls.append((tenant_id, collection))
        return self.snapshot


class _TransactionRecorder:
    def __init__(self, connection: "_FakeConnection") -> None:
        self.connection = connection

    async def __aenter__(self) -> None:
        self.connection.transaction_entered = True

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.connection.transaction_exited = True


class _FakeConnection:
    def __init__(self) -> None:
        self.transaction_kwargs: dict[str, object] | None = None
        self.transaction_entered = False
        self.transaction_exited = False
        self.closed = False

    def transaction(self, **kwargs: object) -> _TransactionRecorder:
        self.transaction_kwargs = kwargs
        return _TransactionRecorder(self)

    async def fetch(self, query: str, *args: object) -> list[dict[str, object]]:
        assert self.transaction_entered is True
        return []

    async def close(self) -> None:
        self.closed = True


def _snapshot() -> WikiExportSnapshot:
    return WikiExportSnapshot(
        tenant_id="tenant-a",
        collection="docs",
        documents=(
            WikiDocumentSnapshot(
                document_id="doc-1",
                tenant_id="tenant-a",
                title="CLI Source",
                source_checksum="sha256:doc",
                collection="docs",
            ),
        ),
    )


@pytest.mark.asyncio
async def test_wiki_export_service_uses_repository_and_builds_logical_files() -> None:
    repository = _Repository(_snapshot())
    service = WikiExportService(repository=repository)

    bundle = await service.export(
        tenant_id="tenant-a",
        collection="docs",
        generated_at="2026-05-06T00:00:00Z",
    )

    assert repository.calls == [("tenant-a", "docs")]
    assert bundle.content_hash.startswith("sha256:")
    assert "manifest.json" in bundle.logical_files
    assert "index.md" in bundle.logical_files
    assert "documents/doc-1-cli-source.md" in bundle.logical_files
    manifest = json.loads(bundle.logical_files["manifest.json"])
    assert manifest["metadata"]["generated_from_persisted_state_only"] is True
    assert manifest["metadata"]["summary_generation_policy"] == "never_generate_during_export"


@pytest.mark.asyncio
async def test_asyncpg_repository_reads_inside_readonly_repeatable_read_transaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import triple_hybrid_rag.export.wiki as wiki_module

    connection = _FakeConnection()

    async def fake_connect(database_url: str) -> _FakeConnection:
        assert database_url == "postgresql://example/wiki"
        return connection

    monkeypatch.setattr(wiki_module.asyncpg, "connect", fake_connect)
    repository = AsyncPGWikiExportSnapshotRepository()
    repository.config.database_url = "postgresql://example/wiki"

    snapshot = await repository.load_snapshot("tenant-a", "docs")

    assert snapshot.tenant_id == "tenant-a"
    assert snapshot.collection == "docs"
    assert connection.transaction_kwargs == {"isolation": "repeatable_read", "readonly": True}
    assert connection.transaction_entered is True
    assert connection.transaction_exited is True
    assert connection.closed is True


def test_cli_parser_accepts_export_wiki_command() -> None:
    from triple_hybrid_rag.cli import _build_parser

    parser = _build_parser()
    args = parser.parse_args(
        [
            "export",
            "wiki",
            "--tenant",
            "tenant-a",
            "--collection",
            "docs",
            "--output",
            "bundle.zip",
            "--format",
            "zip",
        ]
    )

    assert args.command == "export"
    assert args.export_command == "wiki"
    assert args.tenant == "tenant-a"
    assert args.collection == "docs"
    assert args.output == "bundle.zip"
    assert args.format == "zip"


@pytest.mark.asyncio
async def test_cli_export_wiki_uses_same_service(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    expected = build_wiki_export_bundle(_snapshot(), generated_at="2026-05-06T00:00:00Z")
    calls: list[tuple[str, str | None]] = []

    class FakeWikiExportService:
        async def export(
            self, *, tenant_id: str, collection: str | None = None
        ) -> WikiExportBundle:
            calls.append((tenant_id, collection))
            return expected

    import triple_hybrid_rag.export as export_module
    from triple_hybrid_rag import cli

    monkeypatch.setattr(export_module, "WikiExportService", FakeWikiExportService)
    args = argparse.Namespace(
        tenant="tenant-a",
        collection="docs",
        output=str(tmp_path / "out"),
        format="json",
    )

    await cli._run_export_wiki(args)
    output = json.loads(capsys.readouterr().out)

    assert calls == [("tenant-a", "docs")]
    assert output["content_hash"] == expected.content_hash
    assert (tmp_path / "out" / "manifest.json").read_bytes() == expected.logical_files[
        "manifest.json"
    ]
    assert (tmp_path / "out" / "index.md").read_bytes() == expected.logical_files["index.md"]


def test_public_export_contracts_are_available() -> None:
    assert WikiExportService is not None
    assert WikiExportSnapshotRepository is not None

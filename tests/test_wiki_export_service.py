# pyright: reportMissingImports=false

import argparse
import json
import zipfile
from collections.abc import Sequence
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
    def __init__(self, fetch_results: Sequence[list[dict[str, object]]] | None = None) -> None:
        self.transaction_kwargs: dict[str, object] | None = None
        self.transaction_entered = False
        self.transaction_exited = False
        self.closed = False
        self.fetch_results = list(fetch_results or [])
        self.fetch_queries: list[str] = []

    def transaction(self, **kwargs: object) -> _TransactionRecorder:
        self.transaction_kwargs = kwargs
        return _TransactionRecorder(self)

    async def execute(self, query: str, *args: object) -> None:
        assert self.transaction_entered
        assert "set_config('app.tenant_id'" in query
        assert args == ("tenant-a", True)

    async def fetchval(self, query: str, *args: object) -> bool:
        assert self.transaction_entered
        assert "rolbypassrls" in query
        return False

    async def fetch(self, query: str, *args: object) -> list[dict[str, object]]:
        assert self.transaction_entered is True
        self.fetch_queries.append(query)
        if self.fetch_results:
            return self.fetch_results.pop(0)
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


@pytest.mark.asyncio
async def test_asyncpg_repository_exports_relation_provenance_from_tenant_scoped_links(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import triple_hybrid_rag.export.wiki as wiki_module

    relation_metadata = {
        "candidate_fact_id": "fact-1",
        "candidate_fact_ids": ["fact-unbacked"],
        "claim_ids": ["claim-1"],
        "evidence_ids": ["ev-metadata-unbacked"],
        "occurrence_id": "occ-metadata-unbacked",
        "chunk_id": "chunk-metadata",
    }
    connection = _FakeConnection(
        [
            [
                {
                    "document_id": "doc-1",
                    "tenant_id": "tenant-a",
                    "title": "Source",
                    "file_name": "source.md",
                    "hash_sha256": "sha256:doc",
                    "collection": "docs",
                    "source_ids": [],
                    "source_uris": [],
                }
            ],
            [],
            [],
            [],
            [],
            [
                {
                    "entity_id": "entity-a",
                    "tenant_id": "tenant-a",
                    "entity_type": "concept",
                    "canonical_name": "Entity A",
                    "document_ids": ["doc-1"],
                },
                {
                    "entity_id": "entity-b",
                    "tenant_id": "tenant-a",
                    "entity_type": "concept",
                    "canonical_name": "Entity B",
                    "document_ids": ["doc-1"],
                },
            ],
            [
                {
                    "relation_id": "rel-1",
                    "tenant_id": "tenant-a",
                    "relation_type": "supports",
                    "subject_entity_id": "entity-a",
                    "object_entity_id": "entity-b",
                    "confidence": 0.75,
                    "document_id": "doc-1",
                    "source_parent_id": "chunk-row",
                    "metadata": relation_metadata,
                    "relation_evidence_ids": ["ev-relation"],
                    "relation_occurrence_ids": ["occ-relation"],
                    "resolved_candidate_fact_ids": ["fact-1"],
                    "candidate_evidence_ids": ["ev-candidate"],
                    "candidate_occurrence_ids": ["occ-candidate"],
                }
            ],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        ]
    )

    async def fake_connect(database_url: str) -> _FakeConnection:
        assert database_url == "postgresql://example/wiki"
        return connection

    monkeypatch.setattr(wiki_module.asyncpg, "connect", fake_connect)
    repository = AsyncPGWikiExportSnapshotRepository()
    repository.config.database_url = "postgresql://example/wiki"

    snapshot = await repository.load_snapshot("tenant-a", "docs")

    assert len(snapshot.relations) == 1
    relation = snapshot.relations[0]
    assert relation.document_id == "doc-1"
    assert relation.source_parent_id == "chunk-row"
    assert relation.chunk_id == "chunk-metadata"
    assert relation.candidate_fact_ids == ("fact-1",)
    assert relation.claim_ids == ("claim-1",)
    assert relation.evidence_ids == ("ev-candidate", "ev-relation")
    assert relation.occurrence_ids == ("occ-candidate", "occ-relation")
    assert relation.provenance_status == "linked"
    bundle = build_wiki_export_bundle(snapshot, generated_at="2026-05-06T00:00:00Z")
    relation_path = next(path for path in bundle.logical_files if path.startswith("relations/"))
    relation_markdown = bundle.logical_files[relation_path].decode("utf-8")
    assert "occ-candidate" in relation_markdown
    assert "occ-relation" in relation_markdown
    assert "occ-metadata-unbacked" not in relation_markdown
    assert "ev-metadata-unbacked" not in relation_markdown
    assert '"provenance_status":"linked"' in relation_markdown
    neighborhood = json.loads(bundle.logical_files["graph/neighborhoods/entity-a.json"])
    assert neighborhood["relations"][0]["candidate_fact_ids"] == ["fact-1"]
    assert neighborhood["relations"][0]["occurrence_ids"] == ["occ-candidate", "occ-relation"]
    relation_query = next(
        query for query in connection.fetch_queries if "FROM rag_relations r" in query
    )
    assert "LEFT JOIN rag_evidence_links rel" in relation_query
    assert "rel.tenant_id = r.tenant_id" in relation_query
    assert "rel.document_id::text = ANY($2::text[])" in relation_query
    assert "LEFT JOIN rag_candidate_facts cf" in relation_query
    assert "cf.promoted_relation_id = r.id" in relation_query
    assert "cfel.evidence_id = ANY(cf.evidence_ids)" in relation_query
    assert "cfel.owner_type = 'candidate_fact'" not in relation_query
    assert "cfel.owner_public_id = cf.fact_id::text" in relation_query


@pytest.mark.asyncio
async def test_asyncpg_repository_rejects_ambiguous_relation_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import triple_hybrid_rag.export.wiki as wiki_module

    connection = _FakeConnection(
        [
            [
                {
                    "document_id": "doc-1",
                    "tenant_id": "tenant-a",
                    "title": "Source",
                    "file_name": "source.md",
                    "hash_sha256": "sha256:doc",
                    "collection": "docs",
                    "source_ids": [],
                    "source_uris": [],
                }
            ],
            [],
            [],
            [],
            [],
            [],
            [
                {
                    "relation_id": "rel-1",
                    "tenant_id": "tenant-a",
                    "relation_type": "supports",
                    "subject_entity_id": "entity-a",
                    "object_entity_id": "entity-b",
                    "confidence": 0.75,
                    "document_id": "doc-1",
                    "source_parent_id": "chunk-row",
                    "metadata": {"document_id": "doc-other"},
                    "relation_evidence_ids": [],
                    "relation_occurrence_ids": [],
                    "resolved_candidate_fact_ids": [],
                    "candidate_evidence_ids": [],
                    "candidate_occurrence_ids": [],
                }
            ],
        ]
    )

    async def fake_connect(database_url: str) -> _FakeConnection:
        assert database_url == "postgresql://example/wiki"
        return connection

    monkeypatch.setattr(wiki_module.asyncpg, "connect", fake_connect)
    repository = AsyncPGWikiExportSnapshotRepository()
    repository.config.database_url = "postgresql://example/wiki"

    with pytest.raises(ValueError, match="ambiguous relation provenance"):
        await repository.load_snapshot("tenant-a", "docs")


@pytest.mark.asyncio
async def test_asyncpg_repository_resolves_promoted_candidate_evidence_without_candidate_owner_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import triple_hybrid_rag.export.wiki as wiki_module

    connection = _FakeConnection(
        [
            [
                {
                    "document_id": "doc-1",
                    "tenant_id": "tenant-a",
                    "title": "Source",
                    "file_name": "source.md",
                    "hash_sha256": "sha256:doc",
                    "collection": "docs",
                    "source_ids": [],
                    "source_uris": [],
                }
            ],
            [],
            [],
            [],
            [],
            [],
            [
                {
                    "relation_id": "rel-1",
                    "tenant_id": "tenant-a",
                    "relation_type": "supports",
                    "subject_entity_id": "entity-a",
                    "object_entity_id": "entity-b",
                    "confidence": 0.75,
                    "document_id": "doc-1",
                    "source_parent_id": "chunk-row",
                    "metadata": {"candidate_fact_id": "fact-unbacked"},
                    "relation_evidence_ids": [],
                    "relation_occurrence_ids": [],
                    "resolved_candidate_fact_ids": ["fact-backed"],
                    "candidate_evidence_ids": ["ev-backed"],
                    "candidate_occurrence_ids": ["occ-backed"],
                }
            ],
        ]
    )

    async def fake_connect(database_url: str) -> _FakeConnection:
        assert database_url == "postgresql://example/wiki"
        return connection

    monkeypatch.setattr(wiki_module.asyncpg, "connect", fake_connect)
    repository = AsyncPGWikiExportSnapshotRepository()
    repository.config.database_url = "postgresql://example/wiki"

    snapshot = await repository.load_snapshot("tenant-a", "docs")

    relation = snapshot.relations[0]
    assert relation.candidate_fact_ids == ("fact-backed",)
    assert relation.evidence_ids == ("ev-backed",)
    assert relation.occurrence_ids == ("occ-backed",)
    assert relation.provenance_status == "linked"
    relation_query = next(
        query for query in connection.fetch_queries if "FROM rag_relations r" in query
    )
    assert "cfel.evidence_id = ANY(cf.evidence_ids)" in relation_query
    assert "cfel.owner_type = 'candidate_fact'" not in relation_query


@pytest.mark.asyncio
async def test_asyncpg_repository_keeps_unbacked_relation_metadata_as_metadata_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import triple_hybrid_rag.export.wiki as wiki_module

    connection = _FakeConnection(
        [
            [
                {
                    "document_id": "doc-1",
                    "tenant_id": "tenant-a",
                    "title": "Source",
                    "file_name": "source.md",
                    "hash_sha256": "sha256:doc",
                    "collection": "docs",
                    "source_ids": [],
                    "source_uris": [],
                }
            ],
            [],
            [],
            [],
            [],
            [],
            [
                {
                    "relation_id": "rel-1",
                    "tenant_id": "tenant-a",
                    "relation_type": "supports",
                    "subject_entity_id": "entity-a",
                    "object_entity_id": "entity-b",
                    "confidence": 0.75,
                    "document_id": "doc-1",
                    "source_parent_id": "chunk-row",
                    "metadata": {
                        "candidate_fact_id": "fact-unbacked",
                        "evidence_ids": ["ev-unbacked"],
                        "occurrence_id": "occ-unbacked",
                    },
                    "relation_evidence_ids": [],
                    "relation_occurrence_ids": [],
                    "resolved_candidate_fact_ids": [],
                    "candidate_evidence_ids": [],
                    "candidate_occurrence_ids": [],
                }
            ],
        ]
    )

    async def fake_connect(database_url: str) -> _FakeConnection:
        assert database_url == "postgresql://example/wiki"
        return connection

    monkeypatch.setattr(wiki_module.asyncpg, "connect", fake_connect)
    repository = AsyncPGWikiExportSnapshotRepository()
    repository.config.database_url = "postgresql://example/wiki"

    snapshot = await repository.load_snapshot("tenant-a", "docs")

    relation = snapshot.relations[0]
    assert relation.document_id == "doc-1"
    assert relation.source_parent_id == "chunk-row"
    assert relation.candidate_fact_ids == ()
    assert relation.evidence_ids == ()
    assert relation.occurrence_ids == ()
    assert relation.provenance_status == "metadata_only"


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
@pytest.mark.parametrize("export_format", ["json", "zip"])
async def test_cli_export_wiki_uses_same_service(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    export_format: str,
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
        format=export_format,
    )

    await cli._run_export_wiki(args)
    output = json.loads(capsys.readouterr().out)

    assert calls == [("tenant-a", "docs")]
    assert output["content_hash"] == expected.content_hash
    if export_format == "zip":
        assert zipfile.is_zipfile(tmp_path / "out")
        with zipfile.ZipFile(tmp_path / "out") as archive:
            assert archive.read("manifest.json") == expected.logical_files["manifest.json"]
        return
    assert (tmp_path / "out" / "manifest.json").read_bytes() == expected.logical_files[
        "manifest.json"
    ]
    assert (tmp_path / "out" / "index.md").read_bytes() == expected.logical_files["index.md"]


def test_public_export_contracts_are_available() -> None:
    assert WikiExportService is not None
    assert WikiExportSnapshotRepository is not None

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.contracts import (
    ArtifactKind,
    ChunkArtifact,
    ChunkFamily,
    Citation,
    Claim,
    ClaimReviewStatus,
    DocumentReceipt,
    EmbeddingArtifact,
    EvidenceLink,
    PageArtifact,
    PageRange,
    QueryTrace,
    QueryTraceStep,
    SpanOffsets,
    TraceStepStatus,
)
from triple_hybrid_rag.graph.cascade_reeval import (
    AuditCascadeReevaluationRepository,
    CascadeReevalConfig,
    CascadeReevaluationService,
    FactDependency,
)
from triple_hybrid_rag.graph.event_sourcing import (
    AuditEventGraphEventStore,
    GraphEventType,
    graph_fact_event,
)
from triple_hybrid_rag.graph.investigation_queue import (
    AsyncAuditInvestigationQueue,
    InvestigationQueueConfig,
    InvestigationQueueStatus,
    InvestigationTopic,
)
from triple_hybrid_rag.graph.puppygraph import PostgresCanonicalGraphWriter, PuppyGraphClient
from triple_hybrid_rag.ingestion.feed_coordinator import AuditFeedStateRepository, _stable_key
from triple_hybrid_rag.ingestion.ingest import Ingestor
from triple_hybrid_rag.provenance import (
    AsyncDBProvenanceRepository,
    AuditEvent,
    CandidateFact,
    ProvenanceRepository,
)
from triple_hybrid_rag.tenant import TenantScopedPool
from triple_hybrid_rag.types import (
    ChildChunk,
    Entity,
    EntityType,
    Modality,
    ParentChunk,
    Relation,
    RelationType,
)

pytestmark = pytest.mark.skipif(
    not os.getenv("THR_COMPLETION_DATABASE_URL"),
    reason="set THR_COMPLETION_DATABASE_URL to run live PostgreSQL provenance checks",
)

CREATED_AT = datetime(2026, 9, 7, 12, 0, 0, tzinfo=UTC)
VECTOR_DIMENSIONS = 1024


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy_identity", [False, True])
async def test_live_canonical_service_persists_receipts_occurrences_and_vault_sources(
    tmp_path: Path,
    legacy_identity: bool,
) -> None:
    from triple_hybrid_rag.cli import _build_parser
    from triple_hybrid_rag.cli_vault import run_vault_export
    from triple_hybrid_rag.ingestion.service import (
        CanonicalIngestionService,
        IngestionServiceRequest,
    )
    from triple_hybrid_rag.types import SourceKind, resolve_identity

    tenant = _unique_tenant("canonical-durable")
    dsn = os.environ["THR_COMPLETION_DATABASE_URL"]
    config = _config(dsn)
    config.rag_entity_extraction_enabled = False
    config.rag_vault_export_enabled = True
    sources = [tmp_path / "first.txt", tmp_path / "second.txt"]
    content = "repeated child content for provenance\nrepeated child content for provenance"
    for source in sources:
        source.write_text(content)
    expected = str(
        resolve_identity(
            sources[0],
            sha256_content_hash=hashlib.sha256(content.encode()).hexdigest(),
            tenant_id=tenant,
            source_kind=SourceKind.FILE,
        ).document_id
    )
    jobs = []
    if legacy_identity:
        expected = str(uuid4())
        raw = await _raw_pool()
        try:
            async with TenantScopedPool(raw, tenant).acquire() as connection:
                await connection.execute(
                    "INSERT INTO rag_documents(id, tenant_id, hash_sha256, file_name) VALUES($1::uuid, $2, $3, 'legacy.txt')",
                    expected,
                    tenant,
                    hashlib.sha256(content.encode()).hexdigest(),
                )
        finally:
            await raw.close()
    for index, source in enumerate(sources):
        service = CanonicalIngestionService(tenant_id=tenant, config=config)
        ingestor = cast(Any, service.strategy).ingestor
        ingestor.chunker = FixedChunker()
        ingestor.embedder = CountingEmbedder()
        try:
            result = await service.ingest_file(
                IngestionServiceRequest(
                    file_path=source, tenant_id=tenant, collection=f"collection-{index}"
                )
            )
            assert result.success, result.error
            assert result.receipt is not None and result.receipt.document_id == expected
            assert result.receipt.status == "completed"
            assert len(result.chunk_ids) == 2
            jobs.append(result.job_id)
            replay = await service.ingest_file(
                IngestionServiceRequest(
                    file_path=source,
                    tenant_id=tenant,
                    collection=f"collection-{index}",
                    job_id=result.job_id,
                )
            )
            assert replay.success and replay.chunk_ids == result.chunk_ids
        finally:
            await service.close()
    raw = await _raw_pool()
    try:
        scoped = TenantScopedPool(raw, tenant)
        async with scoped.acquire() as connection:
            assert await connection.fetchval("SELECT count(*) FROM rag_documents") == 1
            assert await connection.fetchval("SELECT count(*) FROM rag_chunk_occurrences") == 2
            assert await connection.fetchval("SELECT count(*) FROM rag_document_sources") == 2
            assert await connection.fetchval("SELECT count(*) FROM rag_document_collections") == 2
            assert (
                await connection.fetchval(
                    "SELECT count(*) FROM rag_evidence_links WHERE occurrence_id IS NOT NULL"
                )
                == 2
            )
            assert (
                await connection.fetchval(
                    "SELECT count(*) FROM rag_workflow_jobs WHERE status='completed'"
                )
                == 2
            )
        repository = AsyncDBProvenanceRepository(scoped)
        receipt = await repository.get_document_receipt(tenant, expected)
        assert receipt is not None and receipt.status == "completed"
        args = _build_parser().parse_args(
            ["export", "vault", "--tenant", tenant, "--output", str(tmp_path / "vault")]
        )
        exported = await run_vault_export(args, config)
        assert exported["file_count"] == 1
        note = next((tmp_path / "vault" / tenant).glob("*.md")).read_text()
        assert all(str(source) in note for source in sources)
        assert note.count("repeated child content for provenance") == 2
    finally:
        await raw.close()


class FixedChunker:
    def __init__(self, *, modality: Modality = Modality.TEXT) -> None:
        self.modality = modality

    def split_document(
        self, *, text: str, document_id: object, tenant_id: str
    ) -> tuple[list[ParentChunk], list[ChildChunk]]:
        parent = ParentChunk(
            tenant_id=tenant_id,
            text=text,
            token_count=len(text.split()),
            page_start=1,
            page_end=1,
            section_heading="live provenance",
        )
        child_text = "repeated child content for provenance"
        return [parent], [
            ChildChunk(
                parent_id=parent.id,
                tenant_id=tenant_id,
                text=child_text,
                token_count=5,
                start_char_offset=0,
                end_char_offset=len(child_text),
                page=1,
                modality=self.modality,
            ),
            ChildChunk(
                parent_id=parent.id,
                tenant_id=tenant_id,
                index_in_parent=1,
                text=child_text,
                token_count=5,
                start_char_offset=len(child_text) + 1,
                end_char_offset=(2 * len(child_text)) + 1,
                page=1,
                modality=self.modality,
            ),
        ]


class CountingEmbedder:
    def __init__(
        self,
        *,
        provider: str = "fake-provider",
        model: str = "fake-model",
        model_revision: str = "rev-1",
        dimensions: int = VECTOR_DIMENSIONS,
    ) -> None:
        self.provider = provider
        self.model = model
        self.model_revision = model_revision
        self.storage_dimensions = dimensions
        self.calls: list[list[str]] = []

    async def embed_texts(
        self, texts: list[str], *, raise_on_error: bool = True
    ) -> list[list[float]]:
        del raise_on_error
        self.calls.append(list(texts))
        return [
            [0.001 * ((index % 7) + 1) for index in range(self.storage_dimensions)] for _ in texts
        ]

    @property
    def embedded_count(self) -> int:
        return sum(len(batch) for batch in self.calls)


async def _raw_pool() -> Any:
    asyncpg_module = pytest.importorskip("asyncpg")
    dsn = os.environ["THR_COMPLETION_DATABASE_URL"]
    return await asyncpg_module.create_pool(dsn, min_size=1, max_size=2)


@pytest.mark.asyncio
async def test_live_pg_embedding_search_requires_full_identity_and_excludes_adjacent_spaces() -> (
    None
):
    raw = await _raw_pool()
    tenant_id = _unique_tenant("embed-search-identity")
    repository = AsyncDBProvenanceRepository(TenantScopedPool(raw, tenant_id))
    base = EmbeddingArtifact(
        embedding_id=f"embedding-{uuid4().hex}",
        owner_type=ArtifactKind.CHUNK,
        owner_id=f"chunk-{uuid4().hex}",
        tenant_id=tenant_id,
        document_id=f"doc-{uuid4().hex}",
        chunk_id=f"chunk-{uuid4().hex}",
        model_id="shared-model",
        dimensions=3,
        normalized=True,
        provider="provider-a",
        version="rev-1",
        created_at=CREATED_AT,
        vector=[1.0, 0.0, 0.0],
        metadata={"modality": "text", "content_hash": f"hash-{uuid4().hex}"},
    )
    changed_provider = replace(
        base,
        embedding_id=f"embedding-{uuid4().hex}",
        owner_id=f"chunk-{uuid4().hex}",
        chunk_id=f"chunk-{uuid4().hex}",
        provider="provider-b",
        vector=[0.0, 1.0, 0.0],
        metadata={"modality": "text", "content_hash": f"hash-{uuid4().hex}"},
    )
    changed_revision = replace(
        base,
        embedding_id=f"embedding-{uuid4().hex}",
        owner_id=f"chunk-{uuid4().hex}",
        chunk_id=f"chunk-{uuid4().hex}",
        version="rev-2",
        vector=[0.0, 0.0, 1.0],
        metadata={"modality": "text", "content_hash": f"hash-{uuid4().hex}"},
    )
    changed_modality = replace(
        base,
        embedding_id=f"embedding-{uuid4().hex}",
        owner_id=f"chunk-{uuid4().hex}",
        chunk_id=f"chunk-{uuid4().hex}",
        vector=[0.5, 0.5, 0.0],
        metadata={"modality": "image", "content_hash": f"hash-{uuid4().hex}"},
    )

    try:
        await repository.upsert_embeddings(
            [base, changed_provider, changed_revision, changed_modality]
        )

        with pytest.raises(ValueError, match="provider, model_revision and modality"):
            await repository.search_embeddings(
                [1.0, 0.0, 0.0],
                tenant_id=tenant_id,
                model_id="shared-model",
                dimensions=3,
                top_k=10,
            )

        matches = await repository.search_embeddings(
            [1.0, 0.0, 0.0],
            tenant_id=tenant_id,
            model_id="shared-model",
            dimensions=3,
            top_k=10,
            provider="provider-a",
            model_revision="rev-1",
            modality="text",
        )
        provider_b_matches = await repository.search_embeddings(
            [0.0, 1.0, 0.0],
            tenant_id=tenant_id,
            model_id="shared-model",
            dimensions=3,
            top_k=10,
            provider="provider-b",
            model_revision="rev-1",
            modality="text",
        )

        assert [match.embedding.embedding_id for match in matches] == [base.embedding_id]
        assert [match.embedding.embedding_id for match in provider_b_matches] == [
            changed_provider.embedding_id
        ]
    finally:
        async with TenantScopedPool(raw, tenant_id).acquire() as conn:
            await conn.execute(
                "DELETE FROM rag_embedding_artifacts WHERE tenant_id = $1", tenant_id
            )
        await raw.close()


def _config(dsn: str) -> RAGConfig:
    return RAGConfig.model_validate(
        {
            "database_url": dsn,
            "rag_embed_provider": "fake-provider",
            "rag_embed_model": "fake-model",
            "rag_embed_dim_store": VECTOR_DIMENSIONS,
            "rag_db_batch_size": 16,
            "rag_ingest_embed_retry_attempts": 1,
            "rag_ingest_db_retry_attempts": 1,
        }
    )


class FailingPool:
    def acquire(self) -> Any:
        raise RuntimeError("durable store unavailable")


async def test_live_injected_raw_pool_rolls_back_late_ingestion_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tenant = _unique_tenant("atomic-ingest")
    raw = await _raw_pool()
    ingestor = Ingestor(
        tenant_id=tenant,
        config=_config(os.environ["THR_COMPLETION_DATABASE_URL"]),
        chunker=cast(Any, FixedChunker()),
        embedder=cast(Any, CountingEmbedder()),
        pool=raw,
    )
    persist_artifacts = ingestor._persist_embedding_artifacts

    async def fail_after_writes(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("injected late embedding artifact failure")

    try:
        monkeypatch.setattr(ingestor, "_persist_embedding_artifacts", fail_after_writes)
        failed = await ingestor.ingest_text(
            "document text with repeated child content for provenance",
            title="Atomic provenance",
            source_document="atomic://source",
            category="atomic-collection",
        )
        assert not failed.success
        assert "injected late embedding artifact failure" in str(failed.error)
        async with TenantScopedPool(raw, tenant).acquire() as connection:
            for table in (
                "rag_documents",
                "rag_document_sources",
                "rag_document_collections",
                "rag_parent_chunks",
                "rag_child_chunks",
                "rag_chunk_occurrences",
            ):
                assert await connection.fetchval(f"SELECT count(*) FROM {table}") == 0
        async with raw.acquire() as connection:
            assert await connection.fetchval("SELECT count(*) FROM rag_documents") == 0
        monkeypatch.setattr(ingestor, "_persist_embedding_artifacts", persist_artifacts)
        retried = await ingestor.ingest_text(
            "document text with repeated child content for provenance",
            title="Atomic provenance",
            source_document="atomic://source",
            category="atomic-collection",
        )
        assert retried.success, retried.error
        async with TenantScopedPool(raw, tenant).acquire() as connection:
            assert await connection.fetchval("SELECT count(*) FROM rag_documents") == 1
            assert await connection.fetchval("SELECT count(*) FROM rag_chunk_occurrences") == 2
    finally:
        await ingestor.close()
        await raw.close()


class FailingAfterAppendGraphEventStore:
    def __init__(self, pool: Any) -> None:
        self.pool = pool

    def bind_connection(self, connection: Any) -> FailingAfterAppendGraphEventStore:
        return type(self)(connection)

    async def append_event(self, event: Any) -> object | None:
        await AuditEventGraphEventStore(self.pool).append_event(event)
        raise RuntimeError("injected graph audit failure")


class NoBoltMutationSession:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def run(self, query: object, parameters: dict[str, Any] | None = None) -> None:
        self.calls.append((str(query), dict(parameters or {})))
        raise AssertionError("PuppyGraph mutation should not use Bolt")

    async def __aenter__(self) -> NoBoltMutationSession:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


def _unique_tenant(prefix: str) -> str:
    return f"{prefix}-{uuid4().hex[:12]}"


async def _ingest(
    pool: Any,
    *,
    tenant_id: str,
    source: str,
    collection: str,
    embedder: CountingEmbedder,
    modality: Modality = Modality.TEXT,
) -> tuple[Ingestor, str]:
    config = _config(os.environ["THR_COMPLETION_DATABASE_URL"])
    ingestor = Ingestor(
        tenant_id=tenant_id,
        category=collection,
        chunker=cast(Any, FixedChunker(modality=modality)),
        embedder=cast(Any, embedder),
        config=config,
        pool=TenantScopedPool(pool, tenant_id),
    )
    result = await ingestor.ingest_text(
        "document text with repeated child content for provenance",
        title="Live provenance",
        category=collection,
        source_document=source,
    )
    assert result.success, result.error
    return ingestor, str(result.metadata["document_id"])


def _claim(tenant_id: str, document_id: str, chunk_id: str, evidence_id: str) -> Claim:
    return Claim(
        claim_id=f"claim-public-{uuid4().hex[:12]}",
        tenant_id=tenant_id,
        claim_text="The live provenance fact is supported.",
        normalized_claim_text="the live provenance fact is supported.",
        source_document_id=document_id,
        source_chunk_id=chunk_id,
        source_span_id="span-live-1",
        evidence_ids=[evidence_id],
        source_checksum="checksum-live",
        extractor_id="live-test-extractor",
        extractor_version="v1",
        compiler_model="fake-compiler",
        model_id="fake-model",
        provider="fake-provider",
        provider_version="rev-1",
        extraction_strategy="live-test",
        confidence=0.91,
        review_status=ClaimReviewStatus.PENDING_REVIEW,
        created_at=CREATED_AT,
        updated_at=CREATED_AT,
    )


@pytest.mark.asyncio
async def test_live_pg_feed_audit_state_survives_restart_and_idempotent_retry() -> None:
    raw = await _raw_pool()
    try:
        tenant_id = _unique_tenant("live-feed")
        source_key = _stable_key("https://example.com/rss")
        item_key = _stable_key("synthetic-feed-item")
        first = AuditFeedStateRepository(raw)

        await first.record_seen_item(
            tenant_id=tenant_id,
            source="rss",
            source_key=source_key,
            item_key=item_key,
            metadata={"source_url": "https://example.com/rss", "attempt": 1},
        )
        await first.set_cursor(
            tenant_id=tenant_id,
            source="rss",
            source_key=source_key,
            cursor="cursor-1",
            metadata={"source_url": "https://example.com/rss", "attempt": 1},
        )
        await first.record_failure(
            tenant_id=tenant_id,
            source="rss",
            source_key=source_key,
            error="synthetic timeout",
            metadata={"attempt": 2},
        )

        restarted = AuditFeedStateRepository(raw)
        assert await restarted.has_seen_item(
            tenant_id=tenant_id, source="rss", source_key=source_key, item_key=item_key
        )
        assert (
            await restarted.get_cursor(tenant_id=tenant_id, source="rss", source_key=source_key)
            == "cursor-1"
        )

        await restarted.record_seen_item(
            tenant_id=tenant_id,
            source="rss",
            source_key=source_key,
            item_key=item_key,
            metadata={"source_url": "https://example.com/rss", "attempt": 3},
        )

        async with TenantScopedPool(raw, tenant_id).acquire() as conn:
            item_events = await conn.fetchval(
                """
                SELECT COUNT(*) FROM rag_audit_events
                WHERE tenant_id = $1 AND action = 'feed.item_seen'
                  AND resource_type = 'feed' AND resource_id = $2
                """,
                tenant_id,
                f"rss:{source_key}",
            )
            cursor = await conn.fetchval(
                """
                SELECT metadata->>'cursor' FROM rag_audit_events
                WHERE tenant_id = $1 AND action = 'feed.cursor'
                  AND resource_type = 'feed' AND resource_id = $2
                """,
                tenant_id,
                f"rss:{source_key}",
            )
            error_events = await conn.fetchval(
                """
                SELECT COUNT(*) FROM rag_audit_events
                WHERE tenant_id = $1 AND action = 'feed.error'
                  AND resource_type = 'feed' AND resource_id = $2
                """,
                tenant_id,
                f"rss:{source_key}",
            )

        assert item_events == 1
        assert cursor == "cursor-1"
        assert error_events == 1
    finally:
        await raw.close()


@pytest.mark.asyncio
async def test_live_pg_ingestion_sources_occurrences_repository_restart_and_public_claim_mapping() -> (
    None
):
    raw = await _raw_pool()
    try:
        tenant_a = _unique_tenant("live-prov-a")
        tenant_b = _unique_tenant("live-prov-b")
        embedder_a = CountingEmbedder()
        _, document_id_a = await _ingest(
            raw,
            tenant_id=tenant_a,
            source="inline-source-a",
            collection="collection-a",
            embedder=embedder_a,
        )
        _, repeated_document_id_a = await _ingest(
            raw,
            tenant_id=tenant_a,
            source="inline-source-b",
            collection="collection-b",
            embedder=embedder_a,
        )
        _, document_id_b = await _ingest(
            raw,
            tenant_id=tenant_b,
            source="inline-source-a",
            collection="collection-a",
            embedder=CountingEmbedder(),
        )

        scoped_a = TenantScopedPool(raw, tenant_a)
        async with scoped_a.acquire() as conn:
            source_count = await conn.fetchval(
                "SELECT COUNT(*) FROM rag_document_sources WHERE tenant_id = $1 AND document_id = $2::uuid",
                tenant_a,
                document_id_a,
            )
            collection_count = await conn.fetchval(
                "SELECT COUNT(*) FROM rag_document_collections WHERE tenant_id = $1 AND document_id = $2::uuid",
                tenant_a,
                document_id_a,
            )
            child_count = await conn.fetchval(
                "SELECT COUNT(*) FROM rag_child_chunks WHERE tenant_id = $1 AND document_id = $2::uuid",
                tenant_a,
                document_id_a,
            )
            occurrence_rows = await conn.fetch(
                """
                SELECT id::text AS occurrence_id, chunk_id::text AS chunk_id, metadata
                FROM rag_chunk_occurrences
                WHERE tenant_id = $1 AND document_id = $2::uuid
                ORDER BY index_in_document
                """,
                tenant_a,
                document_id_a,
            )
            source_rows = await conn.fetch(
                """
                SELECT source_id, canonical_source
                FROM rag_document_sources
                WHERE tenant_id = $1 AND document_id = $2::uuid
                ORDER BY canonical_source
                """,
                tenant_a,
                document_id_a,
            )
            artifact_count = await conn.fetchval(
                "SELECT COUNT(*) FROM rag_embedding_artifacts WHERE tenant_id = $1",
                tenant_a,
            )

        assert repeated_document_id_a == document_id_a
        assert document_id_b != document_id_a
        assert source_count == 2
        assert collection_count == 2
        assert child_count == 1
        assert len(occurrence_rows) == 2
        assert occurrence_rows[0]["chunk_id"] == occurrence_rows[1]["chunk_id"]
        sources_by_canonical = {row["canonical_source"]: row["source_id"] for row in source_rows}
        source_a = sources_by_canonical["inline-source-a"]
        source_b = sources_by_canonical["inline-source-b"]
        for occurrence_row in occurrence_rows:
            metadata = occurrence_row["metadata"]
            if isinstance(metadata, str):
                metadata = json.loads(metadata)
            assert metadata["source_id"] == source_a
            assert set(metadata["source_ids"]) == {source_a, source_b}
        assert artifact_count == 1
        assert embedder_a.embedded_count == 2

        occurrence_id = occurrence_rows[0]["occurrence_id"]
        chunk_id = occurrence_rows[0]["chunk_id"]
        evidence_id = f"evidence-live-{uuid4().hex[:12]}"
        fact_id = str(uuid4())
        citation_id = f"citation-live-{uuid4().hex[:12]}"
        trace_id = f"trace-live-{uuid4().hex[:12]}"
        audit_id = f"audit-live-{uuid4().hex[:12]}"
        repository = AsyncDBProvenanceRepository(scoped_a)
        receipt = DocumentReceipt(
            document_id=document_id_a,
            tenant_id=tenant_a,
            source_uri="inline-source-a",
            checksum=hashlib.sha256(
                b"document text with repeated child content for provenance"
            ).hexdigest(),
            mime_type="text/plain",
            language="en",
            version="v1",
            status="completed",
            access_policy_id="policy-live",
            created_at=CREATED_AT,
        )
        page = PageArtifact(
            artifact_id=f"page-live-{uuid4().hex[:12]}",
            tenant_id=tenant_a,
            document_id=document_id_a,
            page_number=1,
            parser="live-parser",
            ocr_engine="none",
            layout_json={"blocks": []},
            created_at=CREATED_AT,
        )
        chunk = ChunkArtifact(
            chunk_id=chunk_id,
            tenant_id=tenant_a,
            document_id=document_id_a,
            page_range=PageRange(1, 1),
            heading_path=["live"],
            family=ChunkFamily.CHILD,
            text="repeated child content for provenance",
            span_offsets=SpanOffsets(page_start=1, page_end=1, char_start=0, char_end=38),
            token_count=5,
            content_hash=hashlib.sha256(b"repeated child content for provenance").hexdigest(),
            metadata={"occurrence_id": occurrence_id},
        )
        evidence = EvidenceLink(
            evidence_id=evidence_id,
            tenant_id=tenant_a,
            owner_type=ArtifactKind.RELATION,
            owner_id=fact_id,
            document_id=document_id_a,
            chunk_id=chunk_id,
            occurrence_id=occurrence_id,
            span_offsets=SpanOffsets(page_start=1, page_end=1, char_start=0, char_end=38),
            weight=0.93,
            extractor_id="live-test-extractor",
            model_id="fake-model",
            provider="fake-provider",
            provider_version="rev-1",
            citation_label="[live-1]",
            created_at=CREATED_AT,
        )
        fact = CandidateFact(
            fact_id=fact_id,
            tenant_id=tenant_a,
            document_id=document_id_a,
            owner_id=fact_id,
            fact_text="The live provenance fact is supported.",
            extractor_id="live-test-extractor",
            confidence=0.91,
            subject="live fact",
            predicate="is",
            object_value="supported",
            occurrence_id=occurrence_id,
            evidence_links=[evidence],
            created_at=CREATED_AT,
        )
        citation = Citation(
            citation_id=citation_id,
            tenant_id=tenant_a,
            label="[live-1]",
            evidence_links=[evidence],
            document_id=document_id_a,
            chunk_id=chunk_id,
            occurrence_id=occurrence_id,
            page_range=PageRange(1, 1),
            quoted_text="repeated child content for provenance",
            title="Live provenance",
            source_uri="inline-source-a",
            created_at=CREATED_AT,
            metadata={"trace_id": trace_id},
        )
        trace = QueryTrace(
            trace_id=trace_id,
            tenant_id=tenant_a,
            query="live provenance?",
            steps=[
                QueryTraceStep(
                    step_id="retrieve", name="retrieve", status=TraceStepStatus.COMPLETED
                )
            ],
            citations=[citation],
            created_at=CREATED_AT,
            metadata={"collection": "collection-a", "top_k": 1},
        )
        audit = AuditEvent(
            event_id=audit_id,
            tenant_id=tenant_a,
            actor="system:test",
            action="live_provenance.write",
            resource_type=ArtifactKind.ANSWER,
            resource_id=trace_id,
            outcome="allow",
            created_at=CREATED_AT,
            metadata={"test": "live"},
        )

        await repository.put_document_receipt(receipt)
        await repository.put_page_artifact(page)
        await repository.put_chunk_artifact(chunk)
        await repository.put_evidence_link(evidence)
        await repository.put_candidate_fact(fact)
        await repository.put_answer_citation(citation)
        await repository.record_query_trace(trace)
        await repository.put_audit_event(audit)
        claim = replace(
            _claim(tenant_a, document_id_a, chunk_id, evidence_id),
            occurrence_id=occurrence_id,
        )
        await repository.put_claim(claim)
        link = await repository.link_claim_to_owner(
            tenant_id=tenant_a,
            claim_id=claim.claim_id,
            owner_type="candidate_fact",
            owner_id=fact_id,
        )

        # The dashboard must resolve public claim links through the same native
        # tables, without relying on metadata that happens to repeat claim IDs.
        from triple_hybrid_rag.dashboard_server import _load_dashboard_module

        dashboard = _load_dashboard_module()
        written_claim = await dashboard.v1_put_claim(claim.claim_id, claim.to_dict(), tenant_a, raw)
        assert written_claim["claim"]["occurrence_id"] == occurrence_id
        dashboard_link = await dashboard.v1_link_claim(
            claim.claim_id,
            {"owner_type": "candidate_fact", "owner_id": fact_id},
            tenant_a,
            raw,
        )
        assert dashboard_link["claim_link"]["claim_id"] == claim.claim_id
        attached: list[dict[str, Any]] = [{"fact_id": fact_id, "claim_ids": []}]
        async with scoped_a.acquire() as conn:
            await dashboard._attach_claim_context(conn, tenant_a, attached)
        assert attached[0]["claim_ids"] == [claim.claim_id]
        assert attached[0]["claims"][0]["occurrence_id"] == occurrence_id
        assert attached[0]["claims"][0]["evidence"][0]["occurrence_id"] == occurrence_id

        restarted = AsyncDBProvenanceRepository(scoped_a)
        restored_claim = await restarted.get_claim(tenant_a, claim.claim_id)
        assert restored_claim is not None
        assert restored_claim.occurrence_id == occurrence_id
        restored_receipt = await restarted.get_document_receipt(tenant_a, document_id_a)
        restored_page = await restarted.get_page_artifact(tenant_a, page.artifact_id)
        restored_chunk = await restarted.get_chunk_artifact(tenant_a, chunk_id)
        restored_fact = await restarted.get_candidate_fact(tenant_a, fact_id)
        restored_citation = await restarted.get_answer_citation(tenant_a, citation_id)
        restored_trace = await restarted.get_query_trace(tenant_a, trace_id)
        restored_audit = await restarted.get_audit_event(tenant_a, audit_id)
        assert restored_receipt is not None
        assert restored_receipt.status == "completed"
        assert restored_page is not None
        assert restored_page.artifact_id == page.artifact_id
        assert restored_chunk is not None
        assert restored_chunk.metadata["occurrence_id"] == occurrence_id
        assert restored_fact is not None
        assert restored_fact.occurrence_id == occurrence_id
        assert [item.evidence_id for item in restored_fact.evidence_links] == [evidence_id]
        assert restored_citation is not None
        assert restored_citation.occurrence_id == occurrence_id
        assert restored_trace is not None
        assert restored_trace.citations[0].occurrence_id == occurrence_id
        assert restored_audit is not None
        assert restored_audit.metadata["test"] == "live"
        assert [
            item.claim_id
            for item in await restarted.claims_for_owner(
                tenant_id=tenant_a, owner_type="candidate_fact", owner_id=fact_id
            )
        ] == [claim.claim_id]

        async with scoped_a.acquire() as conn:
            link_row = await conn.fetchrow(
                """
                SELECT claim_id::text AS claim_id, public_claim_id, owner_id
                FROM rag_claim_links
                WHERE tenant_id = $1 AND link_id = $2
                """,
                tenant_a,
                link.link_id,
            )
        assert link_row is not None
        assert link_row["public_claim_id"] == claim.claim_id
        assert link_row["claim_id"] is not None
        async with scoped_a.acquire() as conn:
            assert link_row["claim_id"] == await conn.fetchval(
                "SELECT id::text FROM rag_claims WHERE tenant_id = $1 AND claim_id = $2",
                tenant_a,
                claim.claim_id,
            )
        assert link_row["owner_id"] == fact_id

        restarted_b = AsyncDBProvenanceRepository(TenantScopedPool(raw, tenant_b))
        assert await restarted_b.get_candidate_fact(tenant_b, fact_id) is None
        assert await restarted_b.get_claim(tenant_b, claim.claim_id) is None
        with pytest.raises(ValueError, match="occurrence does not match"):
            await restarted_b.put_claim(replace(claim, tenant_id=tenant_b))
    finally:
        await raw.close()


@pytest.mark.asyncio
async def test_live_pg_ingestor_reuses_embeddings_only_for_exact_nonblank_fingerprint() -> None:
    raw = await _raw_pool()
    try:
        tenant_id = _unique_tenant("live-embed")
        first = CountingEmbedder(model_revision="rev-1")
        _, document_id = await _ingest(
            raw,
            tenant_id=tenant_id,
            source="embedding-source-a",
            collection="collection-a",
            embedder=first,
        )
        assert first.embedded_count == 2

        exact = CountingEmbedder(model_revision="rev-1")
        _, repeated_document_id = await _ingest(
            raw,
            tenant_id=tenant_id,
            source="embedding-source-b",
            collection="collection-b",
            embedder=exact,
        )
        assert repeated_document_id == document_id
        assert exact.embedded_count == 0

        changed_provider = CountingEmbedder(provider="other-provider", model_revision="rev-1")
        await _ingest(
            raw,
            tenant_id=tenant_id,
            source="embedding-source-c",
            collection="collection-c",
            embedder=changed_provider,
        )
        assert changed_provider.embedded_count == 2

        changed_revision = CountingEmbedder(model_revision="rev-2")
        await _ingest(
            raw,
            tenant_id=tenant_id,
            source="embedding-source-d",
            collection="collection-d",
            embedder=changed_revision,
        )
        assert changed_revision.embedded_count == 2

        image_modality = CountingEmbedder(model_revision="rev-1")
        await _ingest(
            raw,
            tenant_id=tenant_id,
            source="embedding-source-e",
            collection="collection-e",
            embedder=image_modality,
            modality=Modality.IMAGE,
        )
        assert image_modality.embedded_count == 2

        blank_revision = CountingEmbedder(model_revision="")
        await _ingest(
            raw,
            tenant_id=tenant_id,
            source="embedding-source-f",
            collection="collection-f",
            embedder=blank_revision,
        )
        assert blank_revision.embedded_count == 2

        async with TenantScopedPool(raw, tenant_id).acquire() as conn:
            blank_rows = await conn.fetchval(
                """
                SELECT COUNT(*) FROM rag_embedding_artifacts
                WHERE tenant_id = $1 AND model_revision = ''
                """,
                tenant_id,
            )
            revisions = await conn.fetch(
                """
                SELECT provider, model_revision, dimensions, modality, COUNT(*) AS count
                FROM rag_embedding_artifacts
                WHERE tenant_id = $1
                GROUP BY provider, model_revision, dimensions, modality
                """,
                tenant_id,
            )

        assert blank_rows == 0
        fingerprints = {
            (row["provider"], row["model_revision"], row["dimensions"], row["modality"])
            for row in revisions
        }
        assert ("fake-provider", "rev-1", VECTOR_DIMENSIONS, "text") in fingerprints
        assert ("other-provider", "rev-1", VECTOR_DIMENSIONS, "text") in fingerprints
        assert ("fake-provider", "rev-2", VECTOR_DIMENSIONS, "text") in fingerprints
        assert ("fake-provider", "rev-1", VECTOR_DIMENSIONS, "image") in fingerprints
    finally:
        await raw.close()


@pytest.mark.asyncio
async def test_live_pg_receipt_reuses_legacy_document_identity_and_caches_after_commit() -> None:
    raw = await _raw_pool()
    try:
        tenant_id = _unique_tenant("live-receipt")
        checksum = "sha256:" + hashlib.sha256(b"legacy same content").hexdigest()
        legacy_document_id = str(uuid4())
        incoming_document_id = str(uuid4())
        async with TenantScopedPool(raw, tenant_id).acquire() as conn:
            await conn.execute(
                """
                INSERT INTO rag_documents (
                    id, tenant_id, hash_sha256, file_name, file_path, mime_type,
                    collection, title, ingestion_status, metadata
                ) VALUES ($1::uuid, $2, $3, $4, $5, $6, $7, $8, 'completed', '{}'::jsonb)
                """,
                legacy_document_id,
                tenant_id,
                checksum,
                "legacy.txt",
                "legacy-source",
                "text/plain",
                "legacy",
                "Legacy",
            )

        repository = AsyncDBProvenanceRepository(TenantScopedPool(raw, tenant_id))
        receipt = DocumentReceipt(
            document_id=incoming_document_id,
            tenant_id=tenant_id,
            source_uri="legacy-second-source",
            checksum=checksum,
            mime_type="text/plain",
            language="en",
            version="v1",
            status="completed",
            access_policy_id="policy-live",
            created_at=CREATED_AT,
            metadata={"collection": "legacy-second", "source_id": "receipt-second-source"},
        )

        await repository.put_document_receipt(receipt)

        restored = await repository.get_document_receipt(tenant_id, legacy_document_id)
        unexpected = await ProvenanceRepository.get_document_receipt(
            repository, tenant_id, incoming_document_id
        )
        async with TenantScopedPool(raw, tenant_id).acquire() as conn:
            receipt_document_id = await conn.fetchval(
                """
                SELECT document_id::text FROM rag_document_receipts
                WHERE tenant_id = $1 AND checksum = $2
                """,
                tenant_id,
                checksum,
            )
            source_count = await conn.fetchval(
                """
                SELECT COUNT(*) FROM rag_document_sources
                WHERE tenant_id = $1 AND document_id = $2::uuid
                """,
                tenant_id,
                legacy_document_id,
            )
            collections = await conn.fetch(
                "SELECT collection FROM rag_document_collections WHERE tenant_id=$1 AND document_id=$2::uuid",
                tenant_id,
                legacy_document_id,
            )

        assert restored is not None
        assert restored.document_id == legacy_document_id
        assert receipt_document_id == legacy_document_id
        assert source_count == 1
        assert "legacy-second" in {row["collection"] for row in collections}
        assert unexpected is None

        mismatched = replace(
            receipt,
            document_id=legacy_document_id,
            checksum="sha256:" + hashlib.sha256(b"different content").hexdigest(),
            source_uri="must-not-be-associated",
            metadata={"collection": "must-not-be-added"},
        )
        with pytest.raises(ValueError, match="document.*checksum"):
            await repository.put_document_receipt(mismatched)
        async with TenantScopedPool(raw, tenant_id).acquire() as conn:
            assert (
                await conn.fetchval(
                    "SELECT count(*) FROM rag_document_sources WHERE tenant_id=$1 AND canonical_source=$2",
                    tenant_id,
                    mismatched.source_uri,
                )
                == 0
            )
            assert (
                await conn.fetchval(
                    "SELECT count(*) FROM rag_document_receipts WHERE tenant_id=$1 AND checksum=$2",
                    tenant_id,
                    mismatched.checksum,
                )
                == 0
            )
            assert (
                await conn.fetchval(
                    "SELECT count(*) FROM rag_document_collections WHERE tenant_id=$1 AND collection=$2",
                    tenant_id,
                    "must-not-be-added",
                )
                == 0
            )

        failing = AsyncDBProvenanceRepository(FailingPool())
        failed_receipt = replace(receipt, document_id=str(uuid4()))
        with pytest.raises(RuntimeError, match="durable store unavailable"):
            await failing.put_document_receipt(failed_receipt)
        cached_after_failure = await ProvenanceRepository.get_document_receipt(
            failing, tenant_id, failed_receipt.document_id
        )
        assert cached_after_failure is None
    finally:
        await raw.close()


@pytest.mark.asyncio
async def test_live_pg_puppygraph_mutations_write_canonical_postgres_without_bolt() -> None:
    raw = await _raw_pool()
    try:
        tenant_id = _unique_tenant("live-puppy")
        subject_id = uuid4()
        object_id = uuid4()
        relation_id = uuid4()
        session = NoBoltMutationSession()
        client = PuppyGraphClient(
            config=RAGConfig.model_validate({"rag_graph_enabled": True}),
            session_factory=lambda: session,
            canonical_writer=PostgresCanonicalGraphWriter(raw),
        )

        subject = Entity(
            id=subject_id,
            tenant_id=tenant_id,
            entity_type=EntityType.CONCEPT,
            name="Live subject",
            canonical_name="live subject",
        )
        object_entity = Entity(
            id=object_id,
            tenant_id=tenant_id,
            entity_type=EntityType.CONCEPT,
            name="Live object",
            canonical_name="live object",
        )
        relation = Relation(
            id=relation_id,
            tenant_id=tenant_id,
            relation_type=RelationType.REFERENCES,
            subject_entity_id=subject_id,
            object_entity_id=object_id,
            confidence=0.82,
            metadata={
                "source": "live-puppygraph-synthetic",
                "chunk_id": "synthetic-chunk",
                "evidence_ids": ["synthetic-evidence"],
                "keep_both": True,
                "graph_topic_id": "live-puppygraph-topic",
                "investigation_topic": "Live PuppyGraph disputed relation",
            },
        )

        await client.create_entity(subject)
        await client.create_entity(object_entity)
        created = await client.create_relation(relation)

        async with TenantScopedPool(raw, tenant_id).acquire() as conn:
            relation_row = await conn.fetchrow(
                """
                SELECT relation_type, subject_entity_id::text, object_entity_id::text,
                       confidence, metadata
                FROM rag_relations
                WHERE tenant_id = $1 AND id = $2::uuid
                """,
                tenant_id,
                str(relation_id),
            )

        assert created is not None
        assert relation_row is not None
        assert relation_row["relation_type"] == RelationType.REFERENCES.value
        metadata = relation_row["metadata"]
        if isinstance(metadata, str):
            metadata = json.loads(metadata)
        assert relation_row["subject_entity_id"] == str(subject_id)
        assert relation_row["object_entity_id"] == str(object_id)
        assert metadata["keep_both"] is True
        assert metadata["evidence_ids"] == ["synthetic-evidence"]
        restarted_events = await AuditEventGraphEventStore(raw).events_for_topic(
            tenant_id, "live-puppygraph-topic"
        )
        assert [event.event_type for event in restarted_events] == [
            GraphEventType.FACT_ADDED,
            GraphEventType.CONTESTED,
        ]
        assert {event.fact_id for event in restarted_events} == {str(relation_id)}
        assert restarted_events[0].metadata["evidence_ids"] == ["synthetic-evidence"]
        assert restarted_events[1].metadata["keep_both"] is True
        state = await AsyncAuditInvestigationQueue(raw).state(tenant_id=tenant_id)
        assert state.pending_count == 1
        assert state.items[0].topic == "Live PuppyGraph disputed relation"
        assert state.items[0].metadata["relation_id"] == str(relation_id)
        assert session.calls == []
    finally:
        await raw.close()


@pytest.mark.asyncio
async def test_live_pg_canonical_relation_audit_hooks_rollback_and_retry_idempotently() -> None:
    raw = await _raw_pool()
    try:
        tenant_id = _unique_tenant("live-graph-atomic")
        relation = Relation(
            id=uuid4(),
            tenant_id=tenant_id,
            relation_type=RelationType.REFERENCES,
            subject_entity_id=uuid4(),
            object_entity_id=uuid4(),
            confidence=0.82,
            created_at=CREATED_AT,
            metadata={
                "source": "live-puppygraph-synthetic",
                "chunk_id": "synthetic-chunk",
                "graph_topic_id": "live-graph-atomic-topic",
            },
        )
        failing_writer = PostgresCanonicalGraphWriter(
            raw,
            event_store=FailingAfterAppendGraphEventStore(raw),
            cascade_repository=None,
            investigation_queue=None,
        )

        with pytest.raises(RuntimeError, match="injected graph audit failure"):
            await failing_writer.create_relation(relation)

        async with TenantScopedPool(raw, tenant_id).acquire() as conn:
            relation_count_after_failure = await conn.fetchval(
                """
                SELECT COUNT(*) FROM rag_relations
                WHERE tenant_id = $1 AND id = $2::uuid
                """,
                tenant_id,
                str(relation.id),
            )
            event_count_after_failure = await conn.fetchval(
                """
                SELECT COUNT(*) FROM rag_audit_events
                WHERE tenant_id = $1
                  AND action = $2
                  AND metadata->'graph_event'->>'fact_id' = $3
                """,
                tenant_id,
                AuditEventGraphEventStore.action,
                str(relation.id),
            )

        assert relation_count_after_failure == 0
        assert event_count_after_failure == 0

        writer = PostgresCanonicalGraphWriter(
            raw, cascade_repository=None, investigation_queue=None
        )
        first = await writer.create_relation(relation)
        second = await writer.create_relation(relation)

        async with TenantScopedPool(raw, tenant_id).acquire() as conn:
            relation_count_after_retry = await conn.fetchval(
                """
                SELECT COUNT(*) FROM rag_relations
                WHERE tenant_id = $1 AND id = $2::uuid
                """,
                tenant_id,
                str(relation.id),
            )
            event_count_after_retry = await conn.fetchval(
                """
                SELECT COUNT(*) FROM rag_audit_events
                WHERE tenant_id = $1
                  AND action = $2
                  AND metadata->'graph_event'->>'fact_id' = $3
                """,
                tenant_id,
                AuditEventGraphEventStore.action,
                str(relation.id),
            )

        assert first is not None
        assert second is not None
        assert relation_count_after_retry == 1
        assert event_count_after_retry == 1
        restarted_events = await AuditEventGraphEventStore(raw).events_for_topic(
            tenant_id, "live-graph-atomic-topic"
        )
        assert [event.event_type for event in restarted_events] == [GraphEventType.FACT_ADDED]
    finally:
        await raw.close()


@pytest.mark.asyncio
async def test_live_pg_canonical_relation_update_and_delete_emit_lifecycle_events() -> None:
    raw = await _raw_pool()
    try:
        tenant_id = _unique_tenant("live-graph-lifecycle")
        relation = Relation(
            id=uuid4(),
            tenant_id=tenant_id,
            relation_type=RelationType.REFERENCES,
            subject_entity_id=uuid4(),
            object_entity_id=uuid4(),
            confidence=0.82,
            created_at=CREATED_AT,
            metadata={
                "source": "live-puppygraph-synthetic",
                "chunk_id": "synthetic-chunk",
                "graph_topic_id": "live-graph-lifecycle-topic",
            },
        )
        writer = PostgresCanonicalGraphWriter(
            raw, cascade_repository=None, investigation_queue=None
        )

        created = await writer.create_relation(relation)
        updated = await writer.update_relation(
            relation.id,
            tenant_id,
            {
                "confidence": 0.51,
                "metadata": {
                    "superseded_by_fact_id": "replacement-fact",
                    "graph_lifecycle_updated_at": "2026-09-07T12:00:01+00:00",
                },
            },
        )
        deleted = await writer.delete_relation(relation.id, tenant_id)

        async with TenantScopedPool(raw, tenant_id).acquire() as conn:
            relation_count_after_delete = await conn.fetchval(
                """
                SELECT COUNT(*) FROM rag_relations
                WHERE tenant_id = $1 AND id = $2::uuid
                """,
                tenant_id,
                str(relation.id),
            )

        assert created is not None
        assert updated is not None
        assert updated.confidence == pytest.approx(0.51)
        assert deleted is True
        assert relation_count_after_delete == 0
        restarted_events = await AuditEventGraphEventStore(raw).events_for_topic(
            tenant_id, "live-graph-lifecycle-topic"
        )
        assert [event.event_type for event in restarted_events] == [
            GraphEventType.FACT_ADDED,
            GraphEventType.OVERRIDDEN,
            GraphEventType.EXPIRED,
        ]
        assert restarted_events[1].payload["superseded_by_fact_id"] == "replacement-fact"
        assert restarted_events[1].metadata["operation"] == "update"
        assert restarted_events[2].metadata["operation"] == "delete"
    finally:
        await raw.close()


@pytest.mark.asyncio
async def test_live_pg_graph_events_replay_after_repository_restart() -> None:
    raw = await _raw_pool()
    try:
        tenant_id = _unique_tenant("live-graph-event")
        topic_id = "topic-market"
        event_store = AuditEventGraphEventStore(raw)
        added = graph_fact_event(
            tenant_id=tenant_id,
            topic_id=topic_id,
            fact_id="fact-acme",
            event_type=GraphEventType.FACT_ADDED,
            occurred_at=CREATED_AT,
            actor="test",
            source_id="source-1",
            confidence=0.8,
            payload={"subject": "Acme", "predicate": "owns", "object_value": "Atlas"},
            metadata={"evidence_ids": ["ev-1"]},
            sequence=1,
        )
        contested = graph_fact_event(
            tenant_id=tenant_id,
            topic_id=topic_id,
            fact_id="fact-acme",
            event_type=GraphEventType.CONTESTED,
            occurred_at=CREATED_AT.replace(minute=1),
            actor="reviewer",
            source_id="source-2",
            confidence=0.55,
            metadata={"keep_both": True, "reason": "conflicting evidence"},
            sequence=2,
        )

        await event_store.append_event(added)
        await event_store.append_event(contested)

        restarted = AuditEventGraphEventStore(raw)
        projections = await restarted.replay_events(tenant_id=tenant_id, topic_id=topic_id)

        assert len(projections) == 1
        assert projections[0].fact_id == "fact-acme"
        assert projections[0].state.value == "contested"
        assert projections[0].metadata["keep_both"] is True
        assert projections[0].source_ids == ("source-1", "source-2")
    finally:
        await raw.close()


@pytest.mark.asyncio
async def test_live_pg_cascade_records_are_durable_by_trigger() -> None:
    raw = await _raw_pool()
    try:
        tenant_id = _unique_tenant("live-cascade")
        service = CascadeReevaluationService(config=CascadeReevalConfig(max_depth=2))
        service.add_dependency(
            FactDependency(
                tenant_id=tenant_id,
                upstream_fact_id="root",
                downstream_fact_id="child",
                dependency_type="derived_from",
                confidence=0.9,
                created_at=CREATED_AT,
                metadata={"source": "live-test"},
            )
        )
        records = service.reevaluate_from_fact_update(
            tenant_id=tenant_id,
            fact_id="root",
            event_id="event-root-updated",
            occurred_at=CREATED_AT,
            base_confidence=0.8,
        )
        repository = AuditCascadeReevaluationRepository(raw)
        await repository.put_records(records)

        restarted = AuditCascadeReevaluationRepository(raw)
        restored = await restarted.records_for_trigger(
            tenant_id=tenant_id, trigger_event_id="event-root-updated"
        )

        assert len(restored) == 1
        assert restored[0].record_id == records[0].record_id
        assert restored[0].fact_id == "child"
        assert restored[0].dependency_path == ("root", "child")
        assert restored[0].reevaluation_confidence == pytest.approx(0.8 * 0.9 * 0.85)
    finally:
        await raw.close()


@pytest.mark.asyncio
async def test_live_pg_investigation_queue_dedup_and_lease_survive_restart() -> None:
    raw = await _raw_pool()
    try:
        tenant_id = _unique_tenant("live-investigation")
        config = InvestigationQueueConfig(cooldown_window=timedelta(hours=2))
        queue = AsyncAuditInvestigationQueue(raw, config=config)
        topic = InvestigationTopic(
            tenant_id=tenant_id,
            topic="Acme HQ Location",
            contradiction_count=2,
            source_credibility_gap=0.5,
            metadata={"finding_ids": ["finding-1", "finding-2"]},
        )

        first = await queue.enqueue_topic(topic, now=CREATED_AT)
        restarted = AsyncAuditInvestigationQueue(raw, config=config)
        duplicate = await restarted.enqueue_topic(topic, now=CREATED_AT.replace(minute=30))
        leased = await restarted.pop_next(
            tenant_id=tenant_id, now=CREATED_AT.replace(minute=31), lease_owner="live-test"
        )

        restarted_again = AsyncAuditInvestigationQueue(raw, config=config)
        state = await restarted_again.state(tenant_id=tenant_id)

        assert first.accepted is True
        assert duplicate.accepted is False
        assert duplicate.reason == "cooldown_duplicate"
        assert leased.item is not None
        assert leased.item.status is InvestigationQueueStatus.LEASED
        assert leased.dispatch is not None
        assert leased.dispatch.metadata["lease_owner"] == "live-test"
        assert state.pending_count == 0
        assert state.leased_count == 1
        assert state.items[0].lease_count == 1
    finally:
        await raw.close()

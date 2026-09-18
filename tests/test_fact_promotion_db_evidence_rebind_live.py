"""Live PostgreSQL proof that evidence_id rebinding rejects source collisions atomically."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from urllib.parse import urlparse
from uuid import uuid4

import asyncpg
import pytest

from triple_hybrid_rag.contracts import ArtifactKind, EvidenceLink, SpanOffsets
from triple_hybrid_rag.graph.fact_promotion import CandidateFactRecord
from triple_hybrid_rag.graph.fact_promotion_db import AsyncPostgresGraphFactStore
from triple_hybrid_rag.tenant import TenantScopedPool

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]


def _dsn_location(dsn: str) -> tuple[str, int | None, str]:
    parsed = urlparse(dsn)
    return (parsed.hostname or "", parsed.port, parsed.path.lstrip("/"))


@asynccontextmanager
async def _live_pools() -> AsyncIterator[tuple[asyncpg.Pool, asyncpg.Pool]]:
    runtime_dsn = os.getenv("THR_FACT_STORE_LIVE_DSN", "").strip()
    provision_dsn = os.getenv("THR_FACT_STORE_LIVE_PROVISION_DSN", "").strip()
    if not runtime_dsn or not provision_dsn:
        pytest.skip("live fact-store evidence proof requires configured PostgreSQL DSNs")
    expected_db = os.getenv("THR_FACT_STORE_LIVE_EXPECTED_DB", "thr_completion_graph_queue_upgrade")
    expected_location = (_dsn_location(runtime_dsn)[0], _dsn_location(runtime_dsn)[1], expected_db)
    if (
        _dsn_location(runtime_dsn) != expected_location
        or _dsn_location(provision_dsn) != expected_location
    ):
        pytest.skip("live fact-store evidence proof requires the expected isolated database")
    runtime_pool = await asyncpg.create_pool(runtime_dsn, min_size=1, max_size=2)
    provision_pool = await asyncpg.create_pool(provision_dsn, min_size=1, max_size=1)
    try:
        yield runtime_pool, provision_pool
    finally:
        await runtime_pool.close()
        await provision_pool.close()


async def _provision_source(
    runtime_pool: asyncpg.Pool, provision_pool: asyncpg.Pool, tenant_id: str
) -> tuple[str, str, str]:
    document_id = str(uuid4())
    parent_id = str(uuid4())
    chunk_id = str(uuid4())
    occurrence_id = str(uuid4())
    await provision_pool.execute(
        """
        INSERT INTO rag_tenants(id, display_name, config, is_active)
        VALUES ($1, $2, '{}'::jsonb, true)
        ON CONFLICT (id) DO UPDATE SET display_name = EXCLUDED.display_name, is_active = true
        """,
        tenant_id,
        f"Synthetic {tenant_id}",
    )
    scoped = TenantScopedPool(runtime_pool, tenant_id)
    await scoped.execute(
        """
        INSERT INTO rag_documents(
            id, tenant_id, hash_sha256, file_name, file_path, mime_type,
            collection, ingestion_status
        ) VALUES ($1::uuid, $2, $3, $4, $5, 'text/plain', 'evidence-rebind-live', 'completed')
        """,
        document_id,
        tenant_id,
        uuid4().hex,
        f"{document_id}.txt",
        f"/synthetic/{document_id}.txt",
    )
    await scoped.execute(
        """
        INSERT INTO rag_parent_chunks(id, document_id, tenant_id, index_in_document, text, token_count)
        VALUES ($1::uuid, $2::uuid, $3, 0, $4, 4)
        """,
        parent_id,
        document_id,
        tenant_id,
        f"parent {document_id}",
    )
    await scoped.execute(
        """
        INSERT INTO rag_child_chunks(
            id, parent_id, document_id, tenant_id, index_in_parent, text, token_count,
            start_char_offset, end_char_offset, content_hash
        ) VALUES ($1::uuid, $2::uuid, $3::uuid, $4, 0, $5, 4, 0, 20, $6)
        """,
        chunk_id,
        parent_id,
        document_id,
        tenant_id,
        f"child {document_id}",
        uuid4().hex,
    )
    await scoped.execute(
        """
        INSERT INTO rag_chunk_occurrences(
            id, tenant_id, occurrence_key, document_id, parent_id, chunk_id,
            index_in_document, index_in_parent, chunker_version,
            start_char_offset, end_char_offset, metadata
        ) VALUES ($1::uuid, $2, $3, $4::uuid, $5::uuid, $6::uuid, 0, 0, 'evidence-rebind-live', 0, 20, $7::jsonb)
        """,
        occurrence_id,
        tenant_id,
        f"occurrence:{occurrence_id}",
        document_id,
        parent_id,
        chunk_id,
        '{"synthetic": true}',
    )
    return document_id, chunk_id, occurrence_id


async def _cleanup(
    runtime_pool: asyncpg.Pool, provision_pool: asyncpg.Pool, tenant_id: str
) -> None:
    scoped = TenantScopedPool(runtime_pool, tenant_id)
    for table in (
        "rag_evidence_links",
        "rag_candidate_facts",
        "rag_chunk_occurrences",
        "rag_child_chunks",
        "rag_parent_chunks",
        "rag_documents",
        "rag_corpus_revisions",
    ):
        await scoped.execute(f"DELETE FROM {table} WHERE tenant_id = $1", tenant_id)
    await provision_pool.execute("DELETE FROM rag_tenants WHERE id = $1", tenant_id)


def _evidence(
    *,
    tenant_id: str,
    document_id: str,
    chunk_id: str,
    occurrence_id: str,
    evidence_id: str,
) -> EvidenceLink:
    return EvidenceLink(
        evidence_id=evidence_id,
        tenant_id=tenant_id,
        owner_type=ArtifactKind.RELATION,
        owner_id=f"owner-{evidence_id}",
        document_id=document_id,
        chunk_id=chunk_id,
        occurrence_id=occurrence_id,
        span_offsets=SpanOffsets(page_start=1, page_end=1, char_start=0, char_end=5),
        weight=0.8,
        extractor_id="evidence-rebind-live",
        model_id="synthetic-model",
        provider="synthetic-provider",
        provider_version="v1",
        citation_label="[synthetic]",
        created_at=datetime(2026, 9, 12, 12, 0, tzinfo=UTC),
    )


def _candidate(
    *,
    tenant_id: str,
    document_id: str,
    chunk_id: str,
    occurrence_id: str,
    fact_id: str,
    evidence_links: list[EvidenceLink],
) -> CandidateFactRecord:
    return CandidateFactRecord(
        fact_id=fact_id,
        tenant_id=tenant_id,
        document_id=document_id,
        chunk_id=chunk_id,
        subject="Acme",
        predicate="RELATED_TO",
        object_value="Atlas",
        confidence=0.8,
        evidence_links=evidence_links,
        extractor_id="evidence-rebind-live",
        extractor_version="v1",
        model_id="synthetic-model",
        provider="synthetic-provider",
        provider_version="v1",
        occurrence_id=occurrence_id,
        created_at=datetime(2026, 9, 12, 12, 0, tzinfo=UTC),
    )


@pytest.mark.asyncio
async def test_live_conflicting_evidence_id_rebind_rolls_back_prior_candidate_writes() -> None:
    async with _live_pools() as (runtime_pool, provision_pool):
        tenant_id = "id46_evidence_rebind_" + uuid4().hex
        try:
            doc_a, chunk_a, occurrence_a = await _provision_source(
                runtime_pool, provision_pool, tenant_id
            )
            doc_b, chunk_b, occurrence_b = await _provision_source(
                runtime_pool, provision_pool, tenant_id
            )
            store = AsyncPostgresGraphFactStore(TenantScopedPool(runtime_pool, tenant_id))
            shared_evidence_id = "zz-shared-" + uuid4().hex
            first = _candidate(
                tenant_id=tenant_id,
                document_id=doc_a,
                chunk_id=chunk_a,
                occurrence_id=occurrence_a,
                fact_id=str(uuid4()),
                evidence_links=[
                    _evidence(
                        tenant_id=tenant_id,
                        document_id=doc_a,
                        chunk_id=chunk_a,
                        occurrence_id=occurrence_a,
                        evidence_id=shared_evidence_id,
                    )
                ],
            )
            await store.put_candidate(first)

            unique_before_conflict = "aa-unique-" + uuid4().hex
            second_fact_id = str(uuid4())
            second = _candidate(
                tenant_id=tenant_id,
                document_id=doc_b,
                chunk_id=chunk_b,
                occurrence_id=occurrence_b,
                fact_id=second_fact_id,
                evidence_links=[
                    _evidence(
                        tenant_id=tenant_id,
                        document_id=doc_b,
                        chunk_id=chunk_b,
                        occurrence_id=occurrence_b,
                        evidence_id=unique_before_conflict,
                    ),
                    _evidence(
                        tenant_id=tenant_id,
                        document_id=doc_b,
                        chunk_id=chunk_b,
                        occurrence_id=occurrence_b,
                        evidence_id=shared_evidence_id,
                    ),
                ],
            )

            with pytest.raises(ValueError, match="conflicts with existing document_id"):
                await store.put_candidate(second)

            scoped = TenantScopedPool(runtime_pool, tenant_id)
            shared = await scoped.fetchrow(
                """
                SELECT document_id::text AS document_id, chunk_id::text AS chunk_id,
                       owner_public_id, occurrence_id::text AS occurrence_id
                FROM rag_evidence_links
                WHERE tenant_id = $1 AND evidence_id = $2
                """,
                tenant_id,
                shared_evidence_id,
            )
            assert dict(shared) == {
                "document_id": doc_a,
                "chunk_id": chunk_a,
                "owner_public_id": f"owner-{shared_evidence_id}",
                "occurrence_id": occurrence_a,
            }
            assert (
                await scoped.fetchval(
                    """
                    SELECT count(*) FROM rag_evidence_links
                    WHERE tenant_id = $1 AND evidence_id = $2
                    """,
                    tenant_id,
                    unique_before_conflict,
                )
                == 0
            )
            assert (
                await scoped.fetchval(
                    """
                    SELECT count(*) FROM rag_candidate_facts
                    WHERE tenant_id = $1 AND fact_id = $2::uuid
                    """,
                    tenant_id,
                    second_fact_id,
                )
                == 0
            )
        finally:
            await _cleanup(runtime_pool, provision_pool, tenant_id)


async def _provision_tenant(provision_pool: asyncpg.Pool, tenant_id: str) -> None:
    await provision_pool.execute(
        """
        INSERT INTO rag_tenants(id, display_name, config, is_active)
        VALUES ($1, $2, '{}'::jsonb, true)
        ON CONFLICT (id) DO UPDATE SET display_name = EXCLUDED.display_name, is_active = true
        """,
        tenant_id,
        f"Synthetic {tenant_id}",
    )


def _textual_candidate(
    *,
    tenant_id: str,
    fact_id: str,
    evidence_id: str,
    document_id: str,
    chunk_id: str,
) -> CandidateFactRecord:
    evidence = EvidenceLink(
        evidence_id=evidence_id,
        tenant_id=tenant_id,
        owner_type=ArtifactKind.RELATION,
        owner_id=f"owner-{evidence_id}",
        document_id=document_id,
        chunk_id=chunk_id,
        occurrence_id=None,
        span_offsets=SpanOffsets(page_start=1, page_end=1, char_start=0, char_end=5),
        weight=0.8,
        extractor_id="evidence-rebind-live",
        model_id="synthetic-model",
        provider="synthetic-provider",
        provider_version="v1",
        citation_label="[synthetic]",
        created_at=datetime(2026, 9, 12, 12, 0, tzinfo=UTC),
    )
    return CandidateFactRecord(
        fact_id=fact_id,
        tenant_id=tenant_id,
        document_id=document_id,
        chunk_id=chunk_id,
        subject="Acme",
        predicate="RELATED_TO",
        object_value="Atlas",
        confidence=0.8,
        evidence_links=[evidence],
        extractor_id="evidence-rebind-live",
        extractor_version="v1",
        model_id="synthetic-model",
        provider="synthetic-provider",
        provider_version="v1",
        occurrence_id=None,
        created_at=datetime(2026, 9, 12, 12, 0, tzinfo=UTC),
    )


@pytest.mark.asyncio
async def test_live_textual_legacy_evidence_id_rebind_is_rejected_without_physical_ids() -> None:
    async with _live_pools() as (runtime_pool, provision_pool):
        tenant_id = "id46_textual_rebind_" + uuid4().hex
        try:
            await _provision_tenant(provision_pool, tenant_id)
            store = AsyncPostgresGraphFactStore(TenantScopedPool(runtime_pool, tenant_id))
            shared_evidence_id = "text-shared-" + uuid4().hex
            first = _textual_candidate(
                tenant_id=tenant_id,
                fact_id=str(uuid4()),
                evidence_id=shared_evidence_id,
                document_id="legacy-doc-a",
                chunk_id="legacy-chunk-a",
            )
            await store.put_candidate(first)

            second = _textual_candidate(
                tenant_id=tenant_id,
                fact_id=str(uuid4()),
                evidence_id=shared_evidence_id,
                document_id="legacy-doc-b",
                chunk_id="legacy-chunk-b",
            )
            with pytest.raises(ValueError, match="conflicts with existing document_id"):
                await store.put_candidate(second)

            scoped = TenantScopedPool(runtime_pool, tenant_id)
            row = await scoped.fetchrow(
                """
                SELECT document_id, chunk_id, metadata
                FROM rag_evidence_links
                WHERE tenant_id = $1 AND evidence_id = $2
                """,
                tenant_id,
                shared_evidence_id,
            )
            metadata = row["metadata"]
            if isinstance(metadata, str):
                metadata = json.loads(metadata)
            assert row["document_id"] is None
            assert row["chunk_id"] is None
            assert metadata["evidence_link"]["document_id"] == "legacy-doc-a"
            assert metadata["evidence_link"]["chunk_id"] == "legacy-chunk-a"
        finally:
            await _cleanup(runtime_pool, provision_pool, tenant_id)


@pytest.mark.asyncio
async def test_live_concurrent_duplicate_evidence_id_allows_one_source_identity() -> None:
    async with _live_pools() as (runtime_pool, provision_pool):
        tenant_id = "id46_concurrent_rebind_" + uuid4().hex
        try:
            doc_a, chunk_a, occurrence_a = await _provision_source(
                runtime_pool, provision_pool, tenant_id
            )
            doc_b, chunk_b, occurrence_b = await _provision_source(
                runtime_pool, provision_pool, tenant_id
            )
            store = AsyncPostgresGraphFactStore(TenantScopedPool(runtime_pool, tenant_id))
            shared_evidence_id = "concurrent-shared-" + uuid4().hex
            candidate_a = _candidate(
                tenant_id=tenant_id,
                document_id=doc_a,
                chunk_id=chunk_a,
                occurrence_id=occurrence_a,
                fact_id=str(uuid4()),
                evidence_links=[
                    _evidence(
                        tenant_id=tenant_id,
                        document_id=doc_a,
                        chunk_id=chunk_a,
                        occurrence_id=occurrence_a,
                        evidence_id=shared_evidence_id,
                    )
                ],
            )
            candidate_b = _candidate(
                tenant_id=tenant_id,
                document_id=doc_b,
                chunk_id=chunk_b,
                occurrence_id=occurrence_b,
                fact_id=str(uuid4()),
                evidence_links=[
                    _evidence(
                        tenant_id=tenant_id,
                        document_id=doc_b,
                        chunk_id=chunk_b,
                        occurrence_id=occurrence_b,
                        evidence_id=shared_evidence_id,
                    )
                ],
            )

            results = await asyncio.gather(
                store.put_candidate(candidate_a),
                store.put_candidate(candidate_b),
                return_exceptions=True,
            )

            assert sum(isinstance(result, CandidateFactRecord) for result in results) == 1
            errors = [result for result in results if isinstance(result, ValueError)]
            assert len(errors) == 1
            assert "conflicts with existing document_id" in str(errors[0])
            winner = next(result for result in results if isinstance(result, CandidateFactRecord))
            scoped = TenantScopedPool(runtime_pool, tenant_id)
            row = await scoped.fetchrow(
                """
                SELECT document_id::text AS document_id, chunk_id::text AS chunk_id,
                       occurrence_id::text AS occurrence_id, metadata
                FROM rag_evidence_links
                WHERE tenant_id = $1 AND evidence_id = $2
                """,
                tenant_id,
                shared_evidence_id,
            )
            metadata = row["metadata"]
            if isinstance(metadata, str):
                metadata = json.loads(metadata)
            assert row["document_id"] == winner.document_id
            assert row["chunk_id"] == winner.chunk_id
            assert row["occurrence_id"] == winner.occurrence_id
            assert metadata["evidence_link"]["document_id"] == winner.document_id
            assert (
                await scoped.fetchval(
                    "SELECT count(*) FROM rag_candidate_facts WHERE tenant_id = $1",
                    tenant_id,
                )
                == 1
            )
        finally:
            await _cleanup(runtime_pool, provision_pool, tenant_id)

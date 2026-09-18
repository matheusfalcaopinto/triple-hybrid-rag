"""Live PostgreSQL proof that failed public readback rolls back candidate writes."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from urllib.parse import urlparse
from uuid import UUID, uuid4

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
        pytest.skip("live fact-store rollback proof requires configured PostgreSQL DSNs")
    expected_db = os.getenv("THR_FACT_STORE_LIVE_EXPECTED_DB", "thr_completion_graph_queue_upgrade")
    expected_location = (_dsn_location(runtime_dsn)[0], _dsn_location(runtime_dsn)[1], expected_db)
    if (
        _dsn_location(runtime_dsn) != expected_location
        or _dsn_location(provision_dsn) != expected_location
    ):
        pytest.skip("live fact-store rollback proof requires the expected isolated database")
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
        ) VALUES ($1::uuid, $2, $3, $4, $5, 'text/plain', 'readback-live', 'completed')
        """,
        document_id,
        tenant_id,
        uuid4().hex,
        f"{tenant_id}.txt",
        f"/synthetic/{tenant_id}.txt",
    )
    await scoped.execute(
        """
        INSERT INTO rag_parent_chunks(id, document_id, tenant_id, index_in_document, text, token_count)
        VALUES ($1::uuid, $2::uuid, $3, 0, $4, 4)
        """,
        parent_id,
        document_id,
        tenant_id,
        f"parent {tenant_id}",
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
        f"child {tenant_id}",
        uuid4().hex,
    )
    await scoped.execute(
        """
        INSERT INTO rag_chunk_occurrences(
            id, tenant_id, occurrence_key, document_id, parent_id, chunk_id,
            index_in_document, index_in_parent, chunker_version,
            start_char_offset, end_char_offset, metadata
        ) VALUES ($1::uuid, $2, $3, $4::uuid, $5::uuid, $6::uuid, 0, 0, 'readback-live', 0, 20, $7::jsonb)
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


def _candidate(
    *,
    tenant_id: str,
    document_id: str,
    chunk_id: str,
    occurrence_id: str,
    fact_id: str,
    evidence_id: str,
) -> CandidateFactRecord:
    evidence = EvidenceLink(
        evidence_id=evidence_id,
        tenant_id=tenant_id,
        owner_type=ArtifactKind.RELATION,
        owner_id=f"owner-{evidence_id}",
        document_id=document_id,
        chunk_id=chunk_id,
        occurrence_id=occurrence_id,
        span_offsets=SpanOffsets(page_start=1, page_end=1, char_start=0, char_end=5),
        weight=0.8,
        extractor_id="readback-live",
        model_id="synthetic-model",
        provider="synthetic-provider",
        provider_version="v1",
        citation_label="[synthetic]",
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
        extractor_id="readback-live",
        extractor_version="v1",
        model_id="synthetic-model",
        provider="synthetic-provider",
        provider_version="v1",
        occurrence_id=occurrence_id,
        created_at=datetime(2026, 9, 12, 12, 0, tzinfo=UTC),
        metadata={"owner_id": f"owner-{evidence_id}"},
    )


class _MissingReadbackStore(AsyncPostgresGraphFactStore):
    async def _fetch_candidate_by_id_on_connection(self, *_args: object, **_kwargs: object) -> None:
        return None


class _MalformedReadbackStore(AsyncPostgresGraphFactStore):
    async def _fetch_candidate_by_id_on_connection(
        self, *_args: object, **_kwargs: object
    ) -> dict[str, UUID]:
        return {"fact_id": UUID(str(_kwargs["fact_uuid"]))}


async def _row_counts(pool: asyncpg.Pool, tenant_id: str) -> tuple[int, int]:
    scoped = TenantScopedPool(pool, tenant_id)
    candidate_count = await scoped.fetchval(
        "SELECT count(*) FROM rag_candidate_facts WHERE tenant_id = $1",
        tenant_id,
    )
    evidence_count = await scoped.fetchval(
        "SELECT count(*) FROM rag_evidence_links WHERE tenant_id = $1",
        tenant_id,
    )
    return int(candidate_count or 0), int(evidence_count or 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("store_cls", "method_name", "expected_error"),
    [
        (_MissingReadbackStore, "put_candidate", RuntimeError),
        (_MalformedReadbackStore, "save_candidate", KeyError),
    ],
)
async def test_live_public_candidate_readback_error_rolls_back_candidate_and_evidence(
    store_cls: type[AsyncPostgresGraphFactStore],
    method_name: str,
    expected_error: type[Exception],
) -> None:
    async with _live_pools() as (runtime_pool, provision_pool):
        tenant_id = "id46_readback_rollback_" + uuid4().hex
        try:
            document_id, chunk_id, occurrence_id = await _provision_source(
                runtime_pool, provision_pool, tenant_id
            )
            store = store_cls(TenantScopedPool(runtime_pool, tenant_id))
            fact_id = str(uuid4())
            candidate = _candidate(
                tenant_id=tenant_id,
                document_id=document_id,
                chunk_id=chunk_id,
                occurrence_id=occurrence_id,
                fact_id=fact_id,
                evidence_id="evidence-" + uuid4().hex,
            )

            with pytest.raises(expected_error):
                await getattr(store, method_name)(candidate)

            assert await _row_counts(runtime_pool, tenant_id) == (0, 0)
        finally:
            await _cleanup(runtime_pool, provision_pool, tenant_id)

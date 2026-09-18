from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta, timezone
from typing import Any
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import pytest

from triple_hybrid_rag.contracts import ArtifactKind, EvidenceLink, SpanOffsets
from triple_hybrid_rag.graph.fact_promotion import (
    CandidateFactRecord,
    CandidateFactStatus,
    ReviewAuditRecord,
)
from triple_hybrid_rag.graph.fact_promotion_db import AsyncPostgresGraphFactStore
from triple_hybrid_rag.tenant import ConnectionBoundPool, TenantScopedPool

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]

CLEANUP_TABLES = [
    "public.rag_answer_citations",
    "public.rag_claim_links",
    "public.rag_claim_chains",
    "public.rag_candidate_facts",
    "public.rag_claims",
    "public.rag_entity_mentions",
    "public.rag_relations",
    "public.rag_entities",
    "public.rag_evidence_links",
    "public.rag_embedding_artifacts",
    "public.rag_chunk_artifacts",
    "public.rag_page_artifacts",
    "public.rag_chunk_occurrences",
    "public.rag_child_chunks",
    "public.rag_parent_chunks",
    "public.rag_document_receipts",
    "public.rag_document_collections",
    "public.rag_document_sources",
    "public.rag_documents",
    "public.rag_query_traces",
    "public.rag_audit_events",
    "public.rag_runtime_config_overrides",
    "public.rag_provider_readiness_snapshots",
    "public.rag_llm_provider_profiles",
    "public.rag_eval_gates",
    "public.rag_eval_runs",
    "public.rag_workflow_jobs",
    "public.rag_session_state",
    "public.rag_dashboard_feedback",
    "public.rag_ontology_suggestions",
    "public.rag_temporal_memory",
    "public.rag_corpus_revisions",
    "public.rag_code_edges",
    "public.rag_code_symbols",
    "public.rag_code_modules",
    "public.rag_code_files",
    "public.rag_analytics_runs",
    "public.rag_rate_limit_buckets",
    "public.graph_write_queue",
    "thr_langgraph.checkpoint_writes",
    "thr_langgraph.checkpoint_blobs",
    "thr_langgraph.checkpoints",
]


class _RollbackProofCompleteError(Exception):
    pass


def _live_dsn() -> str:
    if os.getenv("THR_RUN_LIVE_REVIEW_QUEUE") != "1":
        pytest.skip("set THR_RUN_LIVE_REVIEW_QUEUE=1 to run live graph timestamp tests")
    dsn = os.getenv("THR_COMPLETION_DATABASE_URL")
    if not dsn:
        pytest.skip("set THR_COMPLETION_DATABASE_URL to the synthetic 55439 database")
    parts = urlsplit(dsn)
    if (
        parts.hostname != "127.0.0.1"
        or parts.port != 55439
        or parts.path.lstrip("/") != "thr_completion"
    ):
        pytest.skip(
            "graph timestamp live test only runs against synthetic 127.0.0.1:55439/thr_completion"
        )
    if parts.query or parts.fragment:
        pytest.skip("graph timestamp live test refuses DSN query/fragment")
    return dsn


def _assert_tenant(tenant_id: str) -> None:
    assert tenant_id.startswith("candidate-utc-r23-")
    UUID(tenant_id.removeprefix("candidate-utc-r23-"))


@asynccontextmanager
async def _pool_with_timezone(dsn: str, timezone_name: str) -> AsyncIterator[Any]:
    import asyncpg

    pool = await asyncpg.create_pool(
        dsn,
        min_size=1,
        max_size=1,
        command_timeout=10,
        server_settings={"timezone": timezone_name},
    )
    try:
        async with pool.acquire() as conn:
            unsafe = await conn.fetchval(
                """
                SELECT rolsuper OR rolbypassrls OR rolcreatedb OR rolcreaterole OR rolreplication
                FROM pg_roles WHERE rolname = current_user
                """
            )
            assert unsafe is False
            assert await conn.fetchval("SHOW timezone") == timezone_name
        yield pool
    finally:
        await pool.close()


async def _tenant_table_counts(pool: Any, tenant_id: str) -> dict[str, int]:
    _assert_tenant(tenant_id)
    scoped = TenantScopedPool(pool, tenant_id)
    counts: dict[str, int] = {}
    async with scoped.acquire() as conn:
        for table in CLEANUP_TABLES:
            counts[table] = int(
                await conn.fetchval(
                    f"SELECT count(*)::int FROM {table} WHERE tenant_id = $1", tenant_id
                )
            )
    return counts


def _evidence(tenant_id: str, label: str, created_at: datetime) -> EvidenceLink:
    return EvidenceLink(
        evidence_id=f"evidence-{label}-{uuid4().hex}",
        tenant_id=tenant_id,
        owner_type=ArtifactKind.RELATION,
        owner_id=f"owner-{label}-{uuid4().hex}",
        document_id=f"legacy-doc-public-id-{label}",
        chunk_id=f"legacy-chunk-public-id-{label}",
        span_offsets=SpanOffsets(page_start=1, page_end=1, char_start=0, char_end=12),
        weight=0.9,
        extractor_id="entity-relation-extractor",
        model_id="local-test-model",
        provider="local-test",
        provider_version="v1",
        citation_label=f"[utc-live-{label}]",
        created_at=created_at,
        metadata={"quote": f"UTC live proof {label}", "graph_fact_promotion": True},
    )


def _candidate(
    tenant_id: str,
    label: str,
    *,
    created_at: datetime,
    evidence_created_at: datetime,
) -> CandidateFactRecord:
    return CandidateFactRecord(
        fact_id=str(uuid4()),
        tenant_id=tenant_id,
        document_id=f"legacy-doc-public-id-{label}",
        chunk_id=f"legacy-chunk-public-id-{label}",
        subject=f"Acme UTC {label}",
        predicate="RELATED_TO",
        object_value=f"Atlas UTC {label}",
        confidence=0.91,
        evidence_links=[_evidence(tenant_id, label, evidence_created_at)],
        extractor_id="entity-relation-extractor",
        extractor_version="candidate-fact-v1",
        model_id="local-test-model",
        provider="local-test",
        provider_version="v1",
        created_at=created_at,
        status=CandidateFactStatus.REVIEW_REQUIRED,
        review_required=True,
        metadata={"owner_id": f"utc-live-owner-{label}"},
    )


async def _append_audit(
    store: AsyncPostgresGraphFactStore,
    candidate: CandidateFactRecord,
    *,
    created_at: datetime,
) -> None:
    await store.append_review_audit(
        ReviewAuditRecord(
            tenant_id=candidate.tenant_id,
            fact_id=candidate.fact_id,
            action="review",
            from_status=CandidateFactStatus.REVIEW_REQUIRED,
            to_status=CandidateFactStatus.APPROVED,
            actor="local-test",
            reason="utc native proof",
            explanation="",
            created_at=created_at,
        )
    )


async def _fetch_timestamp_row(conn: Any, tenant_id: str, fact_id: str) -> Any:
    return await conn.fetchrow(
        """
        SELECT cf.created_at AS candidate_created_at,
               cf.updated_at AS candidate_updated_at,
               cf.deleted_at AS candidate_deleted_at,
               el.created_at AS evidence_created_at,
               ae.created_at AS audit_created_at
        FROM rag_candidate_facts cf
        JOIN rag_evidence_links el ON el.tenant_id = cf.tenant_id AND el.evidence_id = ANY(cf.evidence_ids)
        JOIN rag_audit_events ae ON ae.tenant_id = cf.tenant_id AND ae.resource_id = cf.fact_id::text
        WHERE cf.tenant_id = $1 AND cf.fact_id = $2::uuid
        """,
        tenant_id,
        fact_id,
    )


@pytest.mark.parametrize("session_timezone", ["UTC", "America/Sao_Paulo"])
@pytest.mark.asyncio
async def test_fact_promotion_native_persists_timestamptz_without_session_timezone_shift(
    session_timezone: str,
) -> None:
    dsn = _live_dsn()
    tenant_id = f"candidate-utc-r23-{uuid4()}"
    _assert_tenant(tenant_id)
    tenant_b = f"candidate-utc-r23-{uuid4()}"

    naive_candidate = datetime(2026, 9, 15, 9, 24, 7, 90839)
    aware_candidate = datetime(2026, 9, 15, 6, 24, 7, 90839, tzinfo=timezone(timedelta(hours=-3)))
    naive_evidence = datetime(2026, 4, 29, 12, 0, 0)
    aware_evidence = datetime(2026, 4, 29, 9, 0, 0, tzinfo=timezone(timedelta(hours=-3)))
    naive_audit = datetime(2026, 9, 15, 9, 34, 41, 96732)
    aware_audit = datetime(2026, 9, 15, 6, 34, 41, 96732, tzinfo=timezone(timedelta(hours=-3)))

    async with _pool_with_timezone(dsn, session_timezone) as pool:
        for namespace in (tenant_id, tenant_b):
            assert all(
                count == 0 for count in (await _tenant_table_counts(pool, namespace)).values()
            )
        try:
            async with pool.acquire() as conn:
                try:
                    async with conn.transaction():
                        store = AsyncPostgresGraphFactStore(ConnectionBoundPool(conn))
                        transaction_timestamp = await conn.fetchval("SELECT CURRENT_TIMESTAMP")
                        candidate_naive = await store.put_candidate(
                            _candidate(
                                tenant_id,
                                "naive",
                                created_at=naive_candidate,
                                evidence_created_at=aware_evidence,
                            )
                        )
                        candidate_aware = await store.put_candidate(
                            _candidate(
                                tenant_id,
                                "aware",
                                created_at=aware_candidate,
                                evidence_created_at=naive_evidence,
                            )
                        )
                        await _append_audit(store, candidate_naive, created_at=naive_audit)
                        await _append_audit(store, candidate_aware, created_at=aware_audit)

                        await conn.execute(
                            "SELECT set_config('app.tenant_id', $1, true)", tenant_id
                        )
                        row_naive = await _fetch_timestamp_row(
                            conn, tenant_id, candidate_naive.fact_id
                        )
                        row_aware = await _fetch_timestamp_row(
                            conn, tenant_id, candidate_aware.fact_id
                        )
                        assert row_naive is not None
                        assert row_aware is not None

                        assert row_naive["candidate_created_at"] == naive_candidate.replace(
                            tzinfo=UTC
                        )
                        assert row_naive["evidence_created_at"] == datetime(
                            2026, 4, 29, 12, 0, 0, tzinfo=UTC
                        )
                        assert row_naive["audit_created_at"] == naive_audit.replace(tzinfo=UTC)
                        assert row_naive["candidate_updated_at"] == transaction_timestamp
                        assert row_naive["candidate_deleted_at"] is None

                        assert row_aware["candidate_created_at"] == aware_candidate.astimezone(UTC)
                        assert row_aware["evidence_created_at"] == naive_evidence.replace(
                            tzinfo=UTC
                        )
                        assert row_aware["audit_created_at"] == aware_audit.astimezone(UTC)
                        assert row_aware["candidate_updated_at"] == transaction_timestamp
                        assert row_aware["candidate_deleted_at"] is None

                        reader_a = AsyncPostgresGraphFactStore(
                            TenantScopedPool(ConnectionBoundPool(conn), tenant_id)
                        )
                        reader_b = AsyncPostgresGraphFactStore(
                            TenantScopedPool(ConnectionBoundPool(conn), tenant_b)
                        )
                        active = await reader_a.get_candidate(candidate_naive.fact_id)
                        assert active is not None and active.fact_id == candidate_naive.fact_id
                        assert {
                            fact.fact_id for fact in await reader_a.review_queue(tenant_id)
                        } == {candidate_naive.fact_id, candidate_aware.fact_id}
                        assert await reader_b.get_candidate(candidate_naive.fact_id) is None
                        assert await reader_b.review_queue(tenant_b) == []
                        with pytest.raises(PermissionError, match="requires a tenant context"):
                            await store.get_candidate(candidate_naive.fact_id)

                        candidate_naive.status = CandidateFactStatus.DELETED
                        deleted = await reader_a.save_candidate(candidate_naive)
                        assert deleted.fact_id == candidate_naive.fact_id
                        assert deleted.status is CandidateFactStatus.DELETED
                        assert await reader_a.get_candidate(candidate_naive.fact_id) is None
                        assert {
                            fact.fact_id for fact in await reader_a.review_queue(tenant_id)
                        } == {candidate_aware.fact_id}
                        repeated = await reader_a.save_candidate(deleted)
                        assert repeated.status is CandidateFactStatus.DELETED
                        await conn.execute(
                            "SELECT set_config('app.tenant_id', $1, true)", tenant_id
                        )
                        row_deleted = await _fetch_timestamp_row(
                            conn, tenant_id, candidate_naive.fact_id
                        )
                        assert row_deleted is not None
                        assert row_deleted["candidate_deleted_at"] == transaction_timestamp

                        raise _RollbackProofCompleteError
                except _RollbackProofCompleteError:
                    pass
        finally:
            for namespace in (tenant_id, tenant_b):
                assert all(
                    count == 0 for count in (await _tenant_table_counts(pool, namespace)).values()
                )
            async with pool.acquire() as conn:
                assert (
                    await conn.fetchval("SELECT nullif(current_setting('app.tenant_id', true), '')")
                    is None
                )
                assert (
                    await conn.fetchval(
                        "SELECT count(*) FROM rag_candidate_facts WHERE tenant_id = ANY($1::text[])",
                        [tenant_id, tenant_b],
                    )
                    == 0
                )

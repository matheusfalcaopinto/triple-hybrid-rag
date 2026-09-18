"""Live PostgreSQL regressions for workflow-job TIMESTAMPTZ boundaries.

Opt-in only. These tests require the synthetic local completion database and use
UTC plus America/Sao_Paulo sessions to catch `TIMEZONE('utc', NOW())` being
interpreted as local wall-clock text before assignment/comparison against
TIMESTAMPTZ workflow-job columns.
"""

from __future__ import annotations

import os
from datetime import timedelta
from typing import Any
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import pytest

from triple_hybrid_rag.tenant import TenantScopedPool
from triple_hybrid_rag.workflows import (
    WORKFLOW_STATUS_RUNNING,
    AsyncDBWorkflowJobStore,
    WorkflowJobState,
)

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]

_RUN_ENV = "THR_RUN_WORKFLOW_TIMESTAMP_LIVE"
_DSN_ENV = "THR_COMPLETION_DATABASE_URL"
_EXPECTED_DATABASE = "thr_completion"
_EXPECTED_HOST = "127.0.0.1"
_EXPECTED_PORT = 55439
_TENANT_PREFIX = "workflow-ts-r27-"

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


def _live_dsn() -> str:
    if os.getenv(_RUN_ENV) != "1":
        pytest.skip(f"set {_RUN_ENV}=1 to run live workflow timestamp tests")
    dsn = os.getenv(_DSN_ENV, "").strip()
    if not dsn:
        pytest.skip(f"set {_DSN_ENV} to the synthetic 127.0.0.1:55439/thr_completion DSN")
    parts = urlsplit(dsn)
    if (
        parts.scheme not in {"postgres", "postgresql"}
        or parts.hostname != _EXPECTED_HOST
        or parts.port != _EXPECTED_PORT
        or parts.path.lstrip("/") != _EXPECTED_DATABASE
        or parts.query
        or parts.fragment
    ):
        pytest.skip(
            "workflow timestamp live tests only run against "
            "postgresql://127.0.0.1:55439/thr_completion without query or fragment"
        )
    return dsn


def _tenant_id(label: str) -> str:
    return f"{_TENANT_PREFIX}{label}-{uuid4()}"


def _assert_owned_tenant(tenant_id: str) -> None:
    assert tenant_id.startswith(_TENANT_PREFIX)
    label_and_uuid = tenant_id.removeprefix(_TENANT_PREFIX)
    label, uuid_suffix = label_and_uuid.split("-", 1)
    assert label in {"save", "lease"}
    UUID(uuid_suffix)


async def _open_pool_with_timezone(dsn: str, timezone_name: str) -> Any:
    import asyncpg

    pool = await asyncpg.create_pool(
        dsn,
        min_size=1,
        max_size=2,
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
            assert await conn.fetchval("SELECT current_database()") == _EXPECTED_DATABASE
    except BaseException:
        await pool.close()
        raise
    return pool


async def _assert_context_reset(pool: Any) -> None:
    async with pool.acquire() as conn:
        value = await conn.fetchval("SELECT current_setting('app.tenant_id', true)")
        assert value in {None, ""}


async def _tenant_table_counts(pool: Any, tenant_id: str) -> dict[str, int]:
    _assert_owned_tenant(tenant_id)
    scoped = TenantScopedPool(pool, tenant_id)
    counts: dict[str, int] = {}
    async with scoped.acquire() as conn:
        for table in CLEANUP_TABLES:
            counts[table] = int(
                await conn.fetchval(
                    f"SELECT count(*)::int FROM {table} WHERE tenant_id = $1", tenant_id
                )
            )
    await _assert_context_reset(pool)
    assert len(counts) == len(CLEANUP_TABLES)
    return counts


async def _assert_empty_namespace(pool: Any, tenant_id: str) -> None:
    counts = await _tenant_table_counts(pool, tenant_id)
    nonzero = {table: count for table, count in counts.items() if count}
    assert nonzero == {}


async def _cleanup_owned_namespace(pool: Any, tenant_id: str) -> dict[str, int]:
    _assert_owned_tenant(tenant_id)
    scoped = TenantScopedPool(pool, tenant_id)
    async with scoped.acquire() as conn:
        for table in CLEANUP_TABLES:
            await conn.execute(f"DELETE FROM {table} WHERE tenant_id = $1", tenant_id)
    await _assert_context_reset(pool)
    return await _tenant_table_counts(pool, tenant_id)


def _state(*, tenant_id: str, job_id: str) -> WorkflowJobState:
    return WorkflowJobState(
        job_id=job_id,
        tenant_id=tenant_id,
        workflow_name="timestamp_boundary_probe",
        status=WORKFLOW_STATUS_RUNNING,
        payload={"probe": "workflow-timestamp"},
        metadata={"probe": "r27"},
        max_attempts=1,
    )


async def _workflow_row(scoped: TenantScopedPool, *, tenant_id: str, job_id: str) -> Any:
    row = await scoped.fetchrow(
        """
        SELECT lease_owner, lease_expires_at, last_heartbeat_at,
               updated_at, checkpoint_version, CURRENT_TIMESTAMP AS statement_now
        FROM rag_workflow_jobs
        WHERE tenant_id = $1 AND job_id = $2
        """,
        tenant_id,
        job_id,
    )
    await _assert_context_reset(scoped.raw_pool)
    assert row is not None
    return row


def _clock_delta_seconds(row: Any, column: str) -> float:
    value = row[column]
    statement_now = row["statement_now"]
    assert value is not None
    assert value.tzinfo is not None
    assert statement_now.tzinfo is not None
    return float(abs((value - statement_now).total_seconds()))


def _lease_remaining_seconds(row: Any) -> float:
    lease_expires_at = row["lease_expires_at"]
    statement_now = row["statement_now"]
    assert lease_expires_at is not None
    assert lease_expires_at.tzinfo is not None
    assert statement_now.tzinfo is not None
    return float((lease_expires_at - statement_now).total_seconds())


@pytest.mark.asyncio
async def test_workflow_job_updated_at_uses_current_instant_in_non_utc_session() -> None:
    dsn = _live_dsn()
    tenant_id = _tenant_id("save")
    job_id = "save-" + uuid4().hex
    pool: Any | None = None
    cleanup_error: BaseException | None = None
    empty_preflight_confirmed = False
    try:
        pool = await _open_pool_with_timezone(dsn, "America/Sao_Paulo")
        await _assert_empty_namespace(pool, tenant_id)
        empty_preflight_confirmed = True
        scoped = TenantScopedPool(pool, tenant_id)
        store = AsyncDBWorkflowJobStore(scoped)
        state = _state(tenant_id=tenant_id, job_id=job_id)
        initial_checkpoint = state.checkpoint_version

        await store.save(state)

        row = await _workflow_row(scoped, tenant_id=tenant_id, job_id=job_id)
        assert _clock_delta_seconds(row, "updated_at") < 5
        assert row["checkpoint_version"] == initial_checkpoint
    finally:
        if pool is not None:
            try:
                if empty_preflight_confirmed:
                    assert all(
                        count == 0
                        for count in (await _cleanup_owned_namespace(pool, tenant_id)).values()
                    )
            except (
                BaseException
            ) as exc:  # pragma: no cover - preserves cleanup evidence on live failures.
                cleanup_error = exc
            finally:
                await pool.close()
        if cleanup_error is not None:
            raise cleanup_error


@pytest.mark.asyncio
async def test_workflow_job_lease_checks_do_not_shift_across_session_timezones() -> None:
    dsn = _live_dsn()
    tenant_id = _tenant_id("lease")
    job_id = "lease-" + uuid4().hex
    utc_pool: Any | None = None
    sao_paulo_pool: Any | None = None
    cleanup_errors: list[BaseException] = []
    empty_preflight_confirmed = False
    try:
        utc_pool = await _open_pool_with_timezone(dsn, "UTC")
        sao_paulo_pool = await _open_pool_with_timezone(dsn, "America/Sao_Paulo")
        await _assert_empty_namespace(utc_pool, tenant_id)
        await _assert_empty_namespace(sao_paulo_pool, tenant_id)
        empty_preflight_confirmed = True
        utc_scoped = TenantScopedPool(utc_pool, tenant_id)
        sao_paulo_scoped = TenantScopedPool(sao_paulo_pool, tenant_id)
        utc_store = AsyncDBWorkflowJobStore(utc_scoped)
        sao_paulo_store = AsyncDBWorkflowJobStore(sao_paulo_scoped)

        state = _state(tenant_id=tenant_id, job_id=job_id)
        initial_checkpoint = state.checkpoint_version
        await utc_store.save(state)
        saved_row = await _workflow_row(utc_scoped, tenant_id=tenant_id, job_id=job_id)
        assert saved_row["checkpoint_version"] == initial_checkpoint

        claimed = await utc_store.claim_lease(
            state,
            lease_owner="owner-utc",
            lease_ttl=timedelta(seconds=60),
        )
        assert claimed is not None
        claimed_row = await _workflow_row(utc_scoped, tenant_id=tenant_id, job_id=job_id)
        assert claimed_row["lease_owner"] == "owner-utc"
        assert claimed_row["checkpoint_version"] == initial_checkpoint + 1
        assert _clock_delta_seconds(claimed_row, "last_heartbeat_at") < 5
        assert _clock_delta_seconds(claimed_row, "updated_at") < 5
        assert 45 <= _lease_remaining_seconds(claimed_row) <= 65

        stolen = await sao_paulo_store.claim_lease(
            claimed,
            lease_owner="owner-sao-paulo",
            lease_ttl=timedelta(seconds=60),
        )
        assert stolen is None
        after_steal_attempt = await _workflow_row(utc_scoped, tenant_id=tenant_id, job_id=job_id)
        assert after_steal_attempt["lease_owner"] == "owner-utc"
        assert after_steal_attempt["checkpoint_version"] == initial_checkpoint + 1

        stale_overwrite = _state(tenant_id=tenant_id, job_id=job_id)
        stale_overwrite.metadata = {"probe": "stale-save-overwrite"}
        with pytest.raises(RuntimeError, match="lease was lost"):
            await sao_paulo_store.save(stale_overwrite)
        after_stale_save = await _workflow_row(utc_scoped, tenant_id=tenant_id, job_id=job_id)
        assert after_stale_save["lease_owner"] == "owner-utc"
        assert after_stale_save["checkpoint_version"] == initial_checkpoint + 1

        renewed = await sao_paulo_store.renew_lease(
            claimed,
            lease_owner="owner-utc",
            lease_ttl=timedelta(seconds=60),
        )
        assert renewed.lease_owner == "owner-utc"
        renewed_row = await _workflow_row(sao_paulo_scoped, tenant_id=tenant_id, job_id=job_id)
        assert renewed_row["lease_owner"] == "owner-utc"
        assert renewed_row["checkpoint_version"] == initial_checkpoint + 2
        assert _clock_delta_seconds(renewed_row, "last_heartbeat_at") < 5
        assert _clock_delta_seconds(renewed_row, "updated_at") < 5
        assert 45 <= _lease_remaining_seconds(renewed_row) <= 65

        released = await sao_paulo_store.release_lease(renewed, lease_owner="owner-utc")
        assert released.lease_owner is None
        assert released.lease_expires_at is None
        released_row = await _workflow_row(sao_paulo_scoped, tenant_id=tenant_id, job_id=job_id)
        assert released_row["lease_owner"] is None
        assert released_row["lease_expires_at"] is None
        assert released_row["checkpoint_version"] == initial_checkpoint + 3
        assert _clock_delta_seconds(released_row, "last_heartbeat_at") < 5
        assert _clock_delta_seconds(released_row, "updated_at") < 5

        await utc_scoped.execute(
            """
            UPDATE rag_workflow_jobs
            SET lease_owner = 'expired-owner',
                lease_expires_at = CURRENT_TIMESTAMP - INTERVAL '1 second',
                last_heartbeat_at = CURRENT_TIMESTAMP - INTERVAL '1 second',
                updated_at = CURRENT_TIMESTAMP - INTERVAL '1 second'
            WHERE tenant_id = $1 AND job_id = $2
            """,
            tenant_id,
            job_id,
        )
        await _assert_context_reset(utc_pool)
        expired = await sao_paulo_store.claim_lease(
            state,
            lease_owner="owner-sao-paulo",
            lease_ttl=timedelta(seconds=60),
        )
        assert expired is not None
        expired_row = await _workflow_row(sao_paulo_scoped, tenant_id=tenant_id, job_id=job_id)
        assert expired_row["lease_owner"] == "owner-sao-paulo"
        assert expired_row["checkpoint_version"] == initial_checkpoint + 4
        assert _clock_delta_seconds(expired_row, "last_heartbeat_at") < 5
        assert 45 <= _lease_remaining_seconds(expired_row) <= 65
    finally:
        for pool in (utc_pool, sao_paulo_pool):
            if pool is None:
                continue
            try:
                if not empty_preflight_confirmed:
                    continue
                counts = await _cleanup_owned_namespace(pool, tenant_id)
                assert all(count == 0 for count in counts.values())
            except (
                BaseException
            ) as exc:  # pragma: no cover - preserves cleanup evidence on live failures.
                cleanup_errors.append(exc)
            finally:
                await pool.close()
        if cleanup_errors:
            raise cleanup_errors[0]

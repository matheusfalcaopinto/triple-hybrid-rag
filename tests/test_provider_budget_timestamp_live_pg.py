from __future__ import annotations

import json
import os
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlsplit

import pytest
from starlette.requests import Request

from triple_hybrid_rag.agents.session_budget import SessionBudgetService
from triple_hybrid_rag.config import RAGConfig

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]

_CLEANUP_TABLES = (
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
)


def _live_dsn() -> str:
    if os.getenv("THR_PROVIDER_BUDGET_TIMESTAMP_LIVE") != "1":
        pytest.skip("set THR_PROVIDER_BUDGET_TIMESTAMP_LIVE=1 to run live timestamp proof")
    dsn = os.getenv("THR_PROVIDER_BUDGET_TIMESTAMP_DSN")
    if not dsn:
        pytest.skip("set THR_PROVIDER_BUDGET_TIMESTAMP_DSN to synthetic PostgreSQL")
    parts = urlsplit(dsn)
    if parts.scheme not in {"postgresql", "postgres"}:
        pytest.fail("timestamp proof only accepts postgresql/postgres DSNs")
    if parts.hostname != "127.0.0.1" or parts.port != 55439:
        pytest.fail("timestamp proof only runs against 127.0.0.1:55439")
    if parts.path.lstrip("/") != "thr_completion":
        pytest.fail("timestamp proof only runs against database thr_completion")
    if parts.query or parts.fragment:
        pytest.fail("timestamp proof refuses DSN query/fragment")
    return dsn


def _assert_owned_tenant(tenant_id: str) -> None:
    assert tenant_id.startswith("provider-budget-ts-r31-")
    uuid.UUID(tenant_id.removeprefix("provider-budget-ts-r31-"))


async def _assert_limited_role(conn: Any) -> None:
    unsafe = await conn.fetchval(
        """
        SELECT rolsuper OR rolbypassrls OR rolcreatedb OR rolcreaterole OR rolreplication
        FROM pg_roles WHERE rolname = current_user
        """
    )
    assert unsafe is False


async def _assert_cleanup_tables_have_tenant_id(conn: Any) -> None:
    assert len(_CLEANUP_TABLES) == 42
    missing = []
    for table in _CLEANUP_TABLES:
        schema, name = table.split(".", 1)
        exists = await conn.fetchval(
            """
            SELECT EXISTS (
                SELECT 1
                FROM information_schema.columns
                WHERE table_schema = $1 AND table_name = $2 AND column_name = 'tenant_id'
            )
            """,
            schema,
            name,
        )
        if exists is not True:
            missing.append(table)
    assert not missing, f"cleanup tables missing tenant_id: {missing!r}"


async def _tenant_counts(conn: Any, tenant_id: str) -> dict[str, int]:
    _assert_owned_tenant(tenant_id)
    counts: dict[str, int] = {}
    async with conn.transaction():
        await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
        for table in _CLEANUP_TABLES:
            counts[table] = int(
                await conn.fetchval(
                    f"SELECT count(*)::int FROM {table} WHERE tenant_id = $1", tenant_id
                )
            )
    return counts


async def _assert_all42_zero(conn: Any, tenant_id: str) -> None:
    nonzero = {
        table: count for table, count in (await _tenant_counts(conn, tenant_id)).items() if count
    }
    assert not nonzero, f"expected zero owned tenant rows: {nonzero!r}"


async def _cleanup_tenant(conn: Any, tenant_id: str) -> None:
    _assert_owned_tenant(tenant_id)
    async with conn.transaction():
        await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
        for table in _CLEANUP_TABLES:
            await conn.execute(f"DELETE FROM {table} WHERE tenant_id = $1", tenant_id)


def _blank_request() -> Request:
    return Request(
        {"type": "http", "method": "DELETE", "path": "/v1/llm-profiles/x", "headers": []}
    )


def _budget_config() -> RAGConfig:
    return RAGConfig(
        _env_file=None,  # type: ignore[call-arg]
        rag_budget_enforcer_enabled=True,
        rag_budget_max_tokens_per_session=100,
        rag_budget_max_cost_per_session=None,
    )


def _assert_near_current(row_time: datetime, before: datetime, after: datetime) -> None:
    assert row_time.tzinfo is not None
    instant = row_time.astimezone(UTC)
    assert before - timedelta(seconds=2) <= instant <= after + timedelta(seconds=2)


@pytest.mark.parametrize("session_timezone", ["UTC", "America/Sao_Paulo"])
@pytest.mark.asyncio
async def test_provider_profile_delete_uses_current_instant_for_timestamptz(
    monkeypatch: pytest.MonkeyPatch, session_timezone: str
) -> None:
    dsn = _live_dsn()
    import asyncpg

    from dashboard.backend import main

    tenant_a = f"provider-budget-ts-r31-{uuid.uuid4()}"
    tenant_b = f"provider-budget-ts-r31-{uuid.uuid4()}"
    profile_id = uuid.uuid4()
    owned = False
    pool = await asyncpg.create_pool(
        dsn,
        min_size=1,
        max_size=2,
        command_timeout=10,
        server_settings={"timezone": session_timezone},
    )
    try:
        async with pool.acquire() as conn:
            await _assert_limited_role(conn)
            assert await conn.fetchval("SHOW timezone") == session_timezone
            await _assert_cleanup_tables_have_tenant_id(conn)
            await _assert_all42_zero(conn, tenant_a)
            await _assert_all42_zero(conn, tenant_b)
            owned = True
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_a)
                await conn.execute(
                    """
                    INSERT INTO rag_llm_provider_profiles (
                        id, tenant_id, provider_type, provider_kind, display_name,
                        base_url, model, config, has_api_key, is_active,
                        readiness_status, source, source_fingerprint
                    ) VALUES ($1, $2, 'ollama', 'llm', 'R31 profile',
                              'http://127.0.0.1:11435', 'qwen2.5:1.5b', '{}'::jsonb,
                              false, true, 'not_ready', 'r31-test', 'r31')
                    """,
                    profile_id,
                    tenant_a,
                )

        async def fake_authorized_route_tenant(_request: Request, *, pool: Any = None) -> str:
            return tenant_a

        async def fake_require_admin_or_owner_role(_request: Request, _db_pool: Any) -> None:
            return None

        monkeypatch.setattr(main, "_authorized_route_tenant", fake_authorized_route_tenant)
        monkeypatch.setattr(main, "_require_admin_or_owner_role", fake_require_admin_or_owner_role)

        before = datetime.now(UTC)
        result = await main.delete_llm_profile(str(profile_id), _blank_request(), pool)
        after = datetime.now(UTC)
        assert getattr(result, "status_code", None) is None
        assert result["deleted"] is True

        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_a)
                row = await conn.fetchrow(
                    """
                    SELECT deleted_at, updated_at, is_active
                    FROM rag_llm_provider_profiles
                    WHERE tenant_id = $1 AND id = $2
                    """,
                    tenant_a,
                    profile_id,
                )
                assert row is not None
                assert row["is_active"] is False
                _assert_near_current(row["deleted_at"], before, after)
                _assert_near_current(row["updated_at"], before, after)

                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_b)
                assert (
                    await conn.fetchval(
                        "SELECT count(*)::int FROM rag_llm_provider_profiles WHERE tenant_id = $1",
                        tenant_a,
                    )
                    == 0
                )
                await conn.execute("SELECT set_config('app.tenant_id', '', true)")
                assert (
                    await conn.fetchval(
                        "SELECT count(*)::int FROM rag_llm_provider_profiles WHERE tenant_id = $1",
                        tenant_a,
                    )
                    == 0
                )
    finally:
        try:
            if owned:
                async with pool.acquire() as conn:
                    await _cleanup_tenant(conn, tenant_a)
                    await _cleanup_tenant(conn, tenant_b)
                    await _assert_all42_zero(conn, tenant_a)
                    await _assert_all42_zero(conn, tenant_b)
        finally:
            await pool.close()


@pytest.mark.parametrize("session_timezone", ["UTC", "America/Sao_Paulo"])
@pytest.mark.asyncio
async def test_session_budget_writes_current_instant_for_session_state_updated_at(
    session_timezone: str,
) -> None:
    dsn = _live_dsn()
    import asyncpg

    tenant_a = f"provider-budget-ts-r31-{uuid.uuid4()}"
    tenant_b = f"provider-budget-ts-r31-{uuid.uuid4()}"
    session_id = f"session-{uuid.uuid4()}"
    subject_id = f"subject-{uuid.uuid4()}"
    owned = False
    pool = await asyncpg.create_pool(
        dsn,
        min_size=1,
        max_size=2,
        command_timeout=10,
        server_settings={"timezone": session_timezone},
    )
    try:
        async with pool.acquire() as conn:
            await _assert_limited_role(conn)
            assert await conn.fetchval("SHOW timezone") == session_timezone
            await _assert_cleanup_tables_have_tenant_id(conn)
            await _assert_all42_zero(conn, tenant_a)
            await _assert_all42_zero(conn, tenant_b)
            owned = True
            auth_expires_at = datetime.now(UTC) + timedelta(minutes=20)
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_a)
                await conn.execute("SELECT set_config('app.auth_session_id', $1, true)", session_id)
                await conn.execute(
                    """
                    INSERT INTO rag_session_state (
                        session_id, tenant_id, subject_id, state, metadata, expires_at
                    ) VALUES ($1, $2, $3, '{}'::jsonb, '{}'::jsonb, $4)
                    """,
                    session_id,
                    tenant_a,
                    subject_id,
                    auth_expires_at,
                )

        service = SessionBudgetService(pool, _budget_config())
        before_reserve = datetime.now(UTC)
        reservation = await service.reserve(
            session_id=session_id,
            tenant_id=tenant_a,
            subject_id=subject_id,
            reservation_id=f"reservation-{uuid.uuid4()}",
            model="r31-test-model",
            max_tokens=10,
        )
        assert reservation.acquired is True
        assert reservation.status == "pending"

        before_finalize = datetime.now(UTC)
        finalized = await service.finalize(
            session_id=session_id,
            tenant_id=tenant_a,
            subject_id=subject_id,
            reservation_id=reservation.reservation_id,
            actual_tokens=4,
        )
        after_finalize = datetime.now(UTC)
        assert finalized.status == "finalized"

        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_a)
                row = await conn.fetchrow(
                    """
                    SELECT metadata, expires_at, updated_at
                    FROM rag_session_state
                    WHERE tenant_id = $1 AND session_id = $2 AND subject_id = $3
                    """,
                    tenant_a,
                    session_id,
                    subject_id,
                )
                assert row is not None
                metadata = row["metadata"]
                if isinstance(metadata, str):
                    metadata = json.loads(metadata)
                assert metadata["agent_budget"]["used_tokens"] == 4
                assert metadata["agent_budget"]["reserved_tokens"] == 0
                assert row["expires_at"] == auth_expires_at
                _assert_near_current(row["updated_at"], before_finalize, after_finalize)
                assert row["updated_at"].astimezone(UTC) >= before_reserve - timedelta(seconds=2)

                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_b)
                assert (
                    await conn.fetchval(
                        "SELECT count(*)::int FROM rag_session_state WHERE tenant_id = $1",
                        tenant_a,
                    )
                    == 0
                )
                await conn.execute("SELECT set_config('app.tenant_id', '', true)")
                assert (
                    await conn.fetchval(
                        "SELECT count(*)::int FROM rag_session_state WHERE tenant_id = $1",
                        tenant_a,
                    )
                    == 0
                )

        before_reset = datetime.now(UTC)
        reset = await service.reset_admin(
            session_id=session_id,
            tenant_id=tenant_a,
            subject_id=subject_id,
            actor="r31-test-admin",
            reason="timestamp proof",
        )
        after_reset = datetime.now(UTC)
        assert reset.used_tokens == 0
        assert reset.reserved_tokens == 0

        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_a)
                row = await conn.fetchrow(
                    """
                    SELECT metadata, expires_at, updated_at
                    FROM rag_session_state
                    WHERE tenant_id = $1 AND session_id = $2 AND subject_id = $3
                    """,
                    tenant_a,
                    session_id,
                    subject_id,
                )
                assert row is not None
                metadata = row["metadata"]
                if isinstance(metadata, str):
                    metadata = json.loads(metadata)
                assert "agent_budget" not in metadata
                assert row["expires_at"] == auth_expires_at
                _assert_near_current(row["updated_at"], before_reset, after_reset)
    finally:
        try:
            if owned:
                async with pool.acquire() as conn:
                    await _cleanup_tenant(conn, tenant_a)
                    await _cleanup_tenant(conn, tenant_b)
                    await _assert_all42_zero(conn, tenant_a)
                    await _assert_all42_zero(conn, tenant_b)
        finally:
            await pool.close()

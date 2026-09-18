"""Live PostgreSQL regression for dashboard auth-session tenant selection timestamps.

Opt-in only. This exercises the real auth middleware dependencies through a
minimal FastAPI route while the runtime pool connection runs in both UTC and
America/Sao_Paulo.  It catches assigning ``timezone('utc', now())`` into the
``rag_session_state.updated_at`` TIMESTAMPTZ column, which shifts the stored
instant when the session timezone is not UTC.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import asyncpg
import httpx
import pytest
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from httpx import ASGITransport

from dashboard.backend import auth_middleware
from triple_hybrid_rag.auth.hashing import hash_password
from triple_hybrid_rag.auth.models import AuthSession
from triple_hybrid_rag.tenant import TenantScopedPool

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]

_RUN_ENV = "THR_RUN_AUTH_SESSION_TIMESTAMP_LIVE"
_RUNTIME_DSN_ENV = "THR_AUTH_SESSION_TIMESTAMP_RUNTIME_DATABASE_URL"
_IDENTITY_DSN_ENV = "THR_AUTH_SESSION_TIMESTAMP_IDENTITY_DATABASE_URL"
_EXPECTED_DATABASE = "thr_completion"
_EXPECTED_HOST = "127.0.0.1"
_EXPECTED_PORT = 55439
_TENANT_PREFIX = "auth-session-ts-r32d-"
_GET_CURRENT_USER_DEPENDENCY = Depends(auth_middleware.get_current_user)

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


def _guarded_dsn(env_name: str) -> str:
    if os.getenv(_RUN_ENV) != "1":
        pytest.skip(f"set {_RUN_ENV}=1 to run live auth-session timestamp tests")
    dsn = os.getenv(env_name, "").strip()
    if not dsn:
        pytest.skip(f"set {env_name} to the synthetic 127.0.0.1:55439/thr_completion DSN")
    try:
        parts = urlsplit(dsn)
        port = parts.port
    except ValueError as exc:
        pytest.fail(f"{env_name} malformed DSN: {exc}")
    if parts.scheme not in {"postgres", "postgresql"}:
        pytest.fail(f"{env_name} must use the postgresql/postgres scheme")
    if parts.hostname != _EXPECTED_HOST or port != _EXPECTED_PORT:
        pytest.fail(f"{env_name} must target {_EXPECTED_HOST}:{_EXPECTED_PORT}")
    if parts.path.lstrip("/") != _EXPECTED_DATABASE:
        pytest.fail(f"{env_name} must target database {_EXPECTED_DATABASE}")
    if parts.query or parts.fragment:
        pytest.fail(f"{env_name} must not contain query or fragment components")
    return dsn


def _tenant_id(label: str, run_id: str) -> str:
    return f"{_TENANT_PREFIX}{label}-{run_id}"


def _assert_owned_tenant(tenant_id: str) -> None:
    assert tenant_id.startswith(_TENANT_PREFIX)
    label, uuid_suffix = tenant_id.removeprefix(_TENANT_PREFIX).split("-", 1)
    assert label in {"physical", "selected", "foreign"}
    UUID(uuid_suffix)


async def _assert_limited_role(conn: Any) -> None:
    unsafe = await conn.fetchval(
        """
        SELECT rolsuper OR rolbypassrls OR rolcreatedb OR rolcreaterole OR rolreplication
        FROM pg_roles WHERE rolname = current_user
        """
    )
    assert unsafe is False
    assert await conn.fetchval("SELECT current_database()") == _EXPECTED_DATABASE


async def _open_pool_with_timezone(dsn: str, timezone_name: str) -> asyncpg.Pool:
    pool = await asyncpg.create_pool(
        dsn,
        min_size=1,
        max_size=4,
        command_timeout=10,
        server_settings={"timezone": timezone_name},
    )
    try:
        async with pool.acquire() as conn:
            await _assert_limited_role(conn)
            assert await conn.fetchval("SHOW timezone") == timezone_name
    except BaseException:
        await pool.close()
        raise
    return pool


async def _assert_context_reset(pool: asyncpg.Pool) -> None:
    async with pool.acquire() as conn:
        value = await conn.fetchval("SELECT current_setting('app.tenant_id', true)")
        assert value in {None, ""}
        auth_value = await conn.fetchval("SELECT current_setting('app.auth_session_id', true)")
        assert auth_value in {None, ""}


async def _tenant_table_counts(pool: asyncpg.Pool, tenant_id: str) -> dict[str, int]:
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


async def _assert_empty_namespace(pool: asyncpg.Pool, tenant_id: str) -> None:
    counts = await _tenant_table_counts(pool, tenant_id)
    assert {table: count for table, count in counts.items() if count} == {}


async def _assert_session_absent(pool: asyncpg.Pool, *, tenant_id: str, session_id: str) -> None:
    _assert_owned_tenant(tenant_id)
    scoped = TenantScopedPool(pool, tenant_id)
    async with scoped.acquire() as conn:
        count = await conn.fetchval(
            "SELECT count(*)::int FROM rag_session_state WHERE tenant_id=$1 AND session_id=$2",
            tenant_id,
            session_id,
        )
    await _assert_context_reset(pool)
    assert count == 0


async def _cleanup_owned_namespace(pool: asyncpg.Pool, tenant_id: str) -> dict[str, int]:
    _assert_owned_tenant(tenant_id)
    scoped = TenantScopedPool(pool, tenant_id)
    async with scoped.acquire() as conn:
        for table in CLEANUP_TABLES:
            await conn.execute(f"DELETE FROM {table} WHERE tenant_id = $1", tenant_id)
    await _assert_context_reset(pool)
    return await _tenant_table_counts(pool, tenant_id)


async def _identity_counts(
    identity_dsn: str, *, user_id: str, tenants: list[str]
) -> dict[str, int]:
    for tenant_id in tenants:
        _assert_owned_tenant(tenant_id)
    conn = await asyncpg.connect(identity_dsn)
    try:
        await _assert_limited_role(conn)
        row = await conn.fetchrow(
            """
            SELECT
              (SELECT count(*)::int FROM rag_user_tenant_memberships WHERE user_id=$1::uuid) AS memberships_by_user,
              (SELECT count(*)::int FROM rag_user_tenant_memberships WHERE tenant_id=ANY($2::text[])) AS memberships_by_tenant,
              (SELECT count(*)::int FROM rag_tenants WHERE id=ANY($2::text[])) AS tenants,
              (SELECT count(*)::int FROM rag_users WHERE id=$1::uuid) AS users
            """,
            user_id,
            tenants,
        )
        assert row is not None
        return dict(row)
    finally:
        await conn.close()


async def _assert_identity_namespace_empty(
    identity_dsn: str, *, user_id: str, tenants: list[str]
) -> None:
    counts = await _identity_counts(identity_dsn, user_id=user_id, tenants=tenants)
    assert counts == {
        "memberships_by_user": 0,
        "memberships_by_tenant": 0,
        "tenants": 0,
        "users": 0,
    }


async def _cleanup_identity(identity_dsn: str, *, user_id: str, tenants: list[str]) -> None:
    for tenant_id in tenants:
        _assert_owned_tenant(tenant_id)
    conn = await asyncpg.connect(identity_dsn)
    try:
        await _assert_limited_role(conn)
        await conn.execute(
            "DELETE FROM rag_user_tenant_memberships WHERE user_id=$1::uuid OR tenant_id=ANY($2::text[])",
            user_id,
            tenants,
        )
        await conn.execute("DELETE FROM rag_tenants WHERE id=ANY($1::text[])", tenants)
        await conn.execute("DELETE FROM rag_users WHERE id=$1::uuid", user_id)
    finally:
        await conn.close()
    remaining = await _identity_counts(identity_dsn, user_id=user_id, tenants=tenants)
    assert remaining == {
        "memberships_by_user": 0,
        "memberships_by_tenant": 0,
        "tenants": 0,
        "users": 0,
    }


async def _seed_identity_and_session(
    identity_dsn: str,
    runtime_pool: asyncpg.Pool,
    *,
    user_id: str,
    session_id: str,
    physical_tenant: str,
    selected_tenant: str,
    foreign_tenant: str,
) -> None:
    identity = await asyncpg.connect(identity_dsn)
    try:
        await _assert_limited_role(identity)
        await identity.execute(
            "INSERT INTO rag_users(id,email,password_hash,display_name,is_admin) VALUES($1::uuid,$2,$3,$4,false)",
            user_id,
            f"auth-session-ts-{user_id}@example.invalid",
            hash_password("auth-session-timestamp-test-password"),
            "Synthetic auth-session timestamp probe",
        )
        for tenant_id in (physical_tenant, selected_tenant, foreign_tenant):
            await identity.execute(
                "INSERT INTO rag_tenants(id,display_name,config,is_active,created_by_user_id) VALUES($1,$2,'{}'::jsonb,true,$3::uuid)",
                tenant_id,
                f"Synthetic {tenant_id}",
                user_id,
            )
        for tenant_id in (physical_tenant, selected_tenant):
            await identity.execute(
                "INSERT INTO rag_user_tenant_memberships(user_id,tenant_id,role) VALUES($1::uuid,$2,'member')",
                user_id,
                tenant_id,
            )
    finally:
        await identity.close()

    scoped = TenantScopedPool(runtime_pool, physical_tenant)
    async with scoped.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO rag_session_state(
                session_id, tenant_id, user_id, subject_id, state, metadata, expires_at
            ) VALUES($1,$2,$3::uuid,$3,'{"current_tenant":"placeholder"}'::jsonb,'{}'::jsonb,$4)
            """,
            session_id,
            physical_tenant,
            user_id,
            datetime.now(UTC) + timedelta(hours=1),
        )
    await _assert_context_reset(runtime_pool)


async def _session_row(pool: asyncpg.Pool, *, tenant_id: str, session_id: str, user_id: str) -> Any:
    scoped = TenantScopedPool(pool, tenant_id)
    async with scoped.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT session_id, tenant_id, user_id, state, updated_at, CURRENT_TIMESTAMP AS statement_now
            FROM rag_session_state
            WHERE tenant_id=$1 AND session_id=$2 AND user_id=$3::uuid
            """,
            tenant_id,
            session_id,
            user_id,
        )
    await _assert_context_reset(pool)
    assert row is not None
    return row


def _clock_delta_seconds(row: Any, column: str) -> float:
    value = row[column]
    statement_now = row["statement_now"]
    assert value is not None
    assert value.tzinfo is not None
    assert statement_now.tzinfo is not None
    return float(abs((value - statement_now).total_seconds()))


@asynccontextmanager
async def _patched_auth_pool(pool: asyncpg.Pool) -> AsyncIterator[None]:
    previous = auth_middleware._pool  # type: ignore[attr-defined]
    auth_middleware.set_pool(pool)
    try:
        yield
    finally:
        auth_middleware.set_pool(previous)
        await _assert_context_reset(pool)


def _app() -> FastAPI:
    app = FastAPI()

    @app.patch("/session/current")
    async def select_session_tenant(
        request: Request,
        tenant_id: str = Header(alias="X-Tenant-ID"),
        user: AuthSession = _GET_CURRENT_USER_DEPENDENCY,
    ) -> dict[str, Any]:
        session = await auth_middleware.current_dashboard_session(user, selected_tenant=tenant_id)
        if session is None:
            raise HTTPException(status_code=404, detail="session not found")
        return {
            "session_id": session.session_id,
            "tenant_id": session.tenant_id,
            "subject_id": session.subject_id,
            "state": session.state,
        }

    return app


async def _select_tenant_via_http(
    pool: asyncpg.Pool,
    *,
    session_id: str,
    tenant_id: str,
) -> httpx.Response:
    async with _patched_auth_pool(pool):
        transport = ASGITransport(app=_app())
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.patch(
                "/session/current",
                headers={"X-Tenant-ID": tenant_id},
                cookies={"thr_session_id": session_id},
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("timezone_name", ["UTC", "America/Sao_Paulo"])
async def test_auth_session_tenant_selection_updated_at_uses_current_instant(
    timezone_name: str,
) -> None:
    runtime_dsn = _guarded_dsn(_RUNTIME_DSN_ENV)
    identity_dsn = _guarded_dsn(_IDENTITY_DSN_ENV)
    run_id = str(uuid4())
    user_id = str(uuid4())
    session_id = f"auth-session-ts-r32d-{run_id}"
    physical_tenant = _tenant_id("physical", run_id)
    selected_tenant = _tenant_id("selected", run_id)
    foreign_tenant = _tenant_id("foreign", run_id)
    tenants = [physical_tenant, selected_tenant, foreign_tenant]
    pool: asyncpg.Pool | None = None
    cleanup_errors: list[BaseException] = []
    empty_preflight_confirmed = False
    identity_owned = False
    try:
        pool = await _open_pool_with_timezone(runtime_dsn, timezone_name)
        for tenant_id in tenants:
            await _assert_empty_namespace(pool, tenant_id)
        await _assert_session_absent(pool, tenant_id=physical_tenant, session_id=session_id)
        empty_preflight_confirmed = True
        await _assert_identity_namespace_empty(identity_dsn, user_id=user_id, tenants=tenants)
        identity_owned = True
        await _seed_identity_and_session(
            identity_dsn,
            pool,
            user_id=user_id,
            session_id=session_id,
            physical_tenant=physical_tenant,
            selected_tenant=selected_tenant,
            foreign_tenant=foreign_tenant,
        )

        before = await _session_row(
            pool, tenant_id=physical_tenant, session_id=session_id, user_id=user_id
        )
        accepted = await _select_tenant_via_http(
            pool, session_id=session_id, tenant_id=selected_tenant
        )

        assert accepted.status_code == 200
        body = accepted.json()
        assert body["tenant_id"] == physical_tenant
        assert body["subject_id"] == user_id
        assert body["state"]["current_tenant"] == selected_tenant
        after = await _session_row(
            pool, tenant_id=physical_tenant, session_id=session_id, user_id=user_id
        )
        assert after["updated_at"] >= before["updated_at"]
        assert _clock_delta_seconds(after, "updated_at") < 5

        denied = await _select_tenant_via_http(
            pool, session_id=session_id, tenant_id=foreign_tenant
        )
        assert denied.status_code == 403
        denied_after = await _session_row(
            pool, tenant_id=physical_tenant, session_id=session_id, user_id=user_id
        )
        assert denied_after["state"] == after["state"]
        assert denied_after["updated_at"] == after["updated_at"]

        scoped_b = TenantScopedPool(pool, selected_tenant)
        async with scoped_b.acquire() as conn:
            leaked = await conn.fetchval(
                "SELECT count(*)::int FROM rag_session_state WHERE tenant_id=$1 AND session_id=$2",
                physical_tenant,
                session_id,
            )
        assert leaked == 0
        await _assert_context_reset(pool)
    finally:
        if pool is not None:
            try:
                if empty_preflight_confirmed:
                    for tenant_id in tenants:
                        assert all(
                            count == 0
                            for count in (await _cleanup_owned_namespace(pool, tenant_id)).values()
                        )
            except BaseException as exc:  # pragma: no cover - preserves cleanup evidence.
                cleanup_errors.append(exc)
            finally:
                await pool.close()
        if identity_owned:
            try:
                await _cleanup_identity(identity_dsn, user_id=user_id, tenants=tenants)
            except BaseException as exc:  # pragma: no cover - preserves cleanup evidence.
                cleanup_errors.append(exc)
        if cleanup_errors:
            raise cleanup_errors[0]

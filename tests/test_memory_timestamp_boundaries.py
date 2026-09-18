from __future__ import annotations

import os
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta, timezone
from typing import Any
from urllib.parse import urlsplit

import pytest

from triple_hybrid_rag.contracts import MemoryRecord, MemoryScope, MemoryStatus
from triple_hybrid_rag.memory import PostgresMemoryStore


class RecordingConnection:
    def __init__(self) -> None:
        self.execute_calls: list[tuple[str, tuple[Any, ...]]] = []

    async def execute(self, sql: str, *args: Any) -> str:
        self.execute_calls.append((sql, args))
        if sql.lstrip().upper().startswith("INSERT"):
            return "INSERT 0 1"
        return "UPDATE 1"


class RecordingPool:
    def __init__(self) -> None:
        self.connection = RecordingConnection()

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[RecordingConnection]:
        yield self.connection


def _memory(
    *,
    memory_id: str = "mem-ts",
    tenant_id: str = "tenant-ts",
    subject_id: str = "subject-ts",
    created_at: datetime,
    updated_at: datetime,
    expires_at: datetime | None = None,
    deleted_at: datetime | None = None,
    status: MemoryStatus = MemoryStatus.ACTIVE,
) -> MemoryRecord:
    return MemoryRecord(
        memory_id=memory_id,
        tenant_id=tenant_id,
        subject_id=subject_id,
        scope=MemoryScope.USER,
        status=status,
        text=f"timestamp boundary {memory_id}",
        fact_key="timestamp.boundary",
        fact_value=memory_id,
        created_at=created_at,
        updated_at=updated_at,
        expires_at=expires_at,
        deleted_at=deleted_at,
    )


@pytest.mark.asyncio
async def test_postgres_memory_put_binds_naive_utc_and_aware_instants_as_utc_timestamptz() -> None:
    pool = RecordingPool()
    store = PostgresMemoryStore(pool)
    naive_created = datetime(2026, 9, 15, 9, 24, 7, 90839)
    aware_updated = datetime(2026, 9, 15, 6, 25, 7, 90839, tzinfo=timezone(timedelta(hours=-3)))
    aware_expires = datetime(2026, 9, 16, 6, 26, 7, 90839, tzinfo=timezone(timedelta(hours=-3)))
    naive_deleted = datetime(2026, 9, 17, 9, 27, 7, 90839)

    await store.put_memory(
        _memory(
            created_at=naive_created,
            updated_at=aware_updated,
            expires_at=aware_expires,
            deleted_at=naive_deleted,
        )
    )

    sql, args = pool.connection.execute_calls[0]
    assert "rag_temporal_memory" in sql
    assert args[17] == naive_created.replace(tzinfo=UTC)
    assert args[18] == aware_updated.astimezone(UTC)
    assert args[19] == aware_expires.astimezone(UTC)
    assert args[20] == naive_deleted.replace(tzinfo=UTC)
    assert all(value.tzinfo is UTC for value in args[17:21])


@pytest.mark.asyncio
async def test_postgres_memory_delete_before_uses_timestamptz_and_normalizes_boundary() -> None:
    pool = RecordingPool()
    store = PostgresMemoryStore(pool)
    before = datetime(2026, 9, 15, 6, 24, 7, tzinfo=timezone(timedelta(hours=-3)))

    deleted = await store.delete_memory(
        tenant_id="tenant-ts",
        subject_id="subject-ts",
        scopes=[MemoryScope.USER],
        before=before,
    )

    assert deleted == 1
    sql, args = pool.connection.execute_calls[0]
    assert "$5::timestamptz" in sql
    assert "$5::timestamp IS NULL" not in sql
    assert args[4] == before.astimezone(UTC)
    assert args[4].tzinfo is UTC


@pytest.mark.asyncio
async def test_postgres_memory_retention_binds_explicit_and_default_cutoffs_as_utc_timestamptz() -> (
    None
):
    explicit_pool = RecordingPool()
    explicit_store = PostgresMemoryStore(explicit_pool)
    cutoff = datetime(2026, 9, 15, 6, 34, 41, 96732, tzinfo=timezone(timedelta(hours=-3)))

    expired = await explicit_store.apply_retention(
        tenant_id="tenant-ts", subject_id="subject-ts", now=cutoff
    )

    assert expired == 1
    _sql, args = explicit_pool.connection.execute_calls[0]
    assert args[2] == cutoff.astimezone(UTC)
    assert args[2].tzinfo is UTC

    default_pool = RecordingPool()
    default_store = PostgresMemoryStore(default_pool)
    await default_store.apply_retention(tenant_id="tenant-ts", subject_id="subject-ts")
    _sql, default_args = default_pool.connection.execute_calls[0]
    assert isinstance(default_args[2], datetime)
    assert default_args[2].tzinfo is UTC


_RECOVERY_CONTENT_CLEANUP_TABLES = (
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
    if os.getenv("THR_MEMORY_TIMESTAMP_LIVE") != "1":
        pytest.skip("set THR_MEMORY_TIMESTAMP_LIVE=1 to run live memory timestamp proof")
    dsn = os.getenv("THR_MEMORY_TIMESTAMP_LIVE_DSN")
    if not dsn:
        pytest.skip("set THR_MEMORY_TIMESTAMP_LIVE_DSN to synthetic PostgreSQL")
    parts = urlsplit(dsn)
    if parts.scheme not in {"postgresql", "postgres"}:
        pytest.fail("memory timestamp live test only accepts postgresql/postgres DSNs")
    if parts.hostname != "127.0.0.1" or parts.port != 55439:
        pytest.fail("memory timestamp live test only runs against 127.0.0.1:55439")
    if parts.path.lstrip("/") != "thr_completion":
        pytest.fail("memory timestamp live test only runs against database thr_completion")
    if parts.query or parts.fragment:
        pytest.fail("memory timestamp live test refuses DSN query/fragment")
    return dsn


def _assert_owned_tenant(tenant_id: str) -> None:
    assert tenant_id.startswith("memory-timestamp-r30-")
    uuid.UUID(tenant_id.removeprefix("memory-timestamp-r30-"))


async def _assert_limited_role(conn: Any) -> None:
    unsafe = await conn.fetchval(
        """
        SELECT rolsuper OR rolbypassrls OR rolcreatedb OR rolcreaterole OR rolreplication
        FROM pg_roles WHERE rolname = current_user
        """
    )
    assert unsafe is False


async def _tenant_counts(conn: Any, tenant_id: str) -> dict[str, int]:
    _assert_owned_tenant(tenant_id)
    assert len(_RECOVERY_CONTENT_CLEANUP_TABLES) == 42
    counts: dict[str, int] = {}
    async with conn.transaction():
        await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
        for table in _RECOVERY_CONTENT_CLEANUP_TABLES:
            counts[table] = int(
                await conn.fetchval(
                    f"SELECT count(*)::int FROM {table} WHERE tenant_id = $1", tenant_id
                )
            )
    return counts


async def _cleanup_tenant(conn: Any, tenant_id: str) -> None:
    _assert_owned_tenant(tenant_id)
    assert len(_RECOVERY_CONTENT_CLEANUP_TABLES) == 42
    async with conn.transaction():
        await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
        for table in _RECOVERY_CONTENT_CLEANUP_TABLES:
            await conn.execute(f"DELETE FROM {table} WHERE tenant_id = $1", tenant_id)


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.parametrize("session_timezone", ["UTC", "America/Sao_Paulo"])
@pytest.mark.asyncio
async def test_memory_postgres_live_persists_timestamps_without_session_timezone_shift(
    session_timezone: str,
) -> None:
    dsn = _live_dsn()
    import asyncpg

    tenant_a = f"memory-timestamp-r30-{uuid.uuid4()}"
    tenant_b = f"memory-timestamp-r30-{uuid.uuid4()}"
    owned = False
    pool = await asyncpg.create_pool(
        dsn,
        min_size=1,
        max_size=1,
        command_timeout=10,
        server_settings={"timezone": session_timezone},
    )
    try:
        async with pool.acquire() as conn:
            await _assert_limited_role(conn)
            assert await conn.fetchval("SHOW timezone") == session_timezone
            assert all(count == 0 for count in (await _tenant_counts(conn, tenant_a)).values())
            assert all(count == 0 for count in (await _tenant_counts(conn, tenant_b)).values())
            owned = True

        naive_created = datetime(2026, 9, 15, 9, 24, 7, 90839)
        aware_updated = datetime(2026, 9, 15, 6, 25, 7, 90839, tzinfo=timezone(timedelta(hours=-3)))
        aware_expires = datetime(2026, 9, 15, 6, 30, 7, 90839, tzinfo=timezone(timedelta(hours=-3)))
        naive_deleted = datetime(2026, 9, 15, 9, 31, 7, 90839)
        aware_before = datetime(2026, 9, 15, 6, 26, 7, 90839, tzinfo=timezone(timedelta(hours=-3)))
        naive_retention_now = datetime(2026, 9, 15, 9, 34, 41, 96732)

        async with pool.acquire() as conn:
            tx = conn.transaction()
            await tx.start()
            try:
                from triple_hybrid_rag.tenant import ConnectionBoundPool

                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_a)
                store = PostgresMemoryStore(ConnectionBoundPool(conn))
                inserted = await store.put_memory(
                    _memory(
                        memory_id="r30-live-memory",
                        tenant_id=tenant_a,
                        subject_id="subject-a",
                        created_at=naive_created,
                        updated_at=aware_updated,
                        expires_at=aware_expires,
                        deleted_at=naive_deleted,
                        status=MemoryStatus.DELETED,
                    )
                )
                assert inserted.created_at == naive_created
                row = await conn.fetchrow(
                    """
                    SELECT created_at, updated_at, expires_at, deleted_at
                    FROM rag_temporal_memory
                    WHERE tenant_id = $1 AND memory_id = $2
                    """,
                    tenant_a,
                    "r30-live-memory",
                )
                assert row is not None
                assert row["created_at"] == naive_created.replace(tzinfo=UTC)
                assert row["updated_at"] == aware_updated.astimezone(UTC)
                assert row["expires_at"] == aware_expires.astimezone(UTC)
                assert row["deleted_at"] == naive_deleted.replace(tzinfo=UTC)

                before_old_created = datetime(2026, 9, 15, 9, 20, 7, 90839)
                before_new_created = datetime(2026, 9, 15, 9, 40, 7, 90839)
                for memory_id, created_at in (
                    ("r30-before-old", before_old_created),
                    ("r30-before-new", before_new_created),
                ):
                    await store.put_memory(
                        _memory(
                            memory_id=memory_id,
                            tenant_id=tenant_a,
                            subject_id="subject-a",
                            created_at=created_at,
                            updated_at=created_at,
                        )
                    )
                deleted = await store.delete_memory(
                    tenant_id=tenant_a,
                    subject_id="subject-a",
                    memory_ids=["r30-before-old", "r30-before-new"],
                    before=aware_before,
                )
                assert deleted == 1
                before_rows = await conn.fetch(
                    """
                    SELECT memory_id, status, created_at, deleted_at
                    FROM rag_temporal_memory
                    WHERE tenant_id = $1 AND memory_id = ANY($2::text[])
                    ORDER BY memory_id
                    """,
                    tenant_a,
                    ["r30-before-old", "r30-before-new"],
                )
                by_id = {row["memory_id"]: row for row in before_rows}
                assert by_id["r30-before-old"]["status"] == "deleted"
                assert by_id["r30-before-old"]["created_at"] == before_old_created.replace(
                    tzinfo=UTC
                )
                assert by_id["r30-before-old"]["deleted_at"] is not None
                assert by_id["r30-before-new"]["status"] == "active"
                assert by_id["r30-before-new"]["created_at"] == before_new_created.replace(
                    tzinfo=UTC
                )
                assert by_id["r30-before-new"]["deleted_at"] is None

                future_expires = datetime(2026, 9, 15, 9, 45, 7, 90839)
                for memory_id, expires_at in (
                    ("r30-retention-expired", aware_expires),
                    ("r30-retention-future", future_expires),
                ):
                    await store.put_memory(
                        _memory(
                            memory_id=memory_id,
                            tenant_id=tenant_a,
                            subject_id="subject-a",
                            created_at=naive_created,
                            updated_at=naive_created,
                            expires_at=expires_at,
                        )
                    )
                expired = await store.apply_retention(
                    tenant_id=tenant_a, subject_id="subject-a", now=naive_retention_now
                )
                assert expired == 1
                retention_rows = await conn.fetch(
                    """
                    SELECT memory_id, status, expires_at, deleted_at, updated_at
                    FROM rag_temporal_memory
                    WHERE tenant_id = $1 AND memory_id = ANY($2::text[])
                    ORDER BY memory_id
                    """,
                    tenant_a,
                    ["r30-retention-expired", "r30-retention-future"],
                )
                retention_by_id = {row["memory_id"]: row for row in retention_rows}
                assert retention_by_id["r30-retention-expired"]["status"] == "expired"
                assert retention_by_id["r30-retention-expired"][
                    "expires_at"
                ] == aware_expires.astimezone(UTC)
                assert retention_by_id["r30-retention-expired"][
                    "deleted_at"
                ] == naive_retention_now.replace(tzinfo=UTC)
                assert retention_by_id["r30-retention-expired"][
                    "updated_at"
                ] == naive_retention_now.replace(tzinfo=UTC)
                assert retention_by_id["r30-retention-future"]["status"] == "active"
                assert retention_by_id["r30-retention-future"][
                    "expires_at"
                ] == future_expires.replace(tzinfo=UTC)
                assert retention_by_id["r30-retention-future"]["deleted_at"] is None

                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_b)
                assert (
                    await conn.fetchval(
                        "SELECT count(*)::int FROM rag_temporal_memory WHERE tenant_id = $1",
                        tenant_a,
                    )
                    == 0
                )
                await conn.execute("SELECT set_config('app.tenant_id', '', true)")
                assert (
                    await conn.fetchval(
                        "SELECT count(*)::int FROM rag_temporal_memory WHERE tenant_id = $1",
                        tenant_a,
                    )
                    == 0
                )
            finally:
                await tx.rollback()
    finally:
        try:
            if owned:
                async with pool.acquire() as conn:
                    await _cleanup_tenant(conn, tenant_a)
                    await _cleanup_tenant(conn, tenant_b)
                    assert all(
                        count == 0 for count in (await _tenant_counts(conn, tenant_a)).values()
                    )
                    assert all(
                        count == 0 for count in (await _tenant_counts(conn, tenant_b)).values()
                    )
        finally:
            await pool.close()

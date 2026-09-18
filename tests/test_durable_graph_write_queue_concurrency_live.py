"""Opt-in live PostgreSQL concurrency regression for the durable graph write queue.

Requires THR_GRAPH_WRITE_QUEUE_LIVE_DSN and
THR_GRAPH_WRITE_QUEUE_LIVE_PROVISION_DSN to point at the same isolated,
migrated ``thr_completion_graph_queue_*`` database. The test uses only unique
synthetic tenants and cleans up its own fixtures.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

import asyncpg
import pytest

from triple_hybrid_rag.graph.durable_queue import PostgresGraphWriteQueue
from triple_hybrid_rag.graph.write_queue import GraphWriteOperation, GraphWriteQueueError

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker, pytest.mark.asyncio]

_RUNTIME_DSN_ENV = "THR_GRAPH_WRITE_QUEUE_LIVE_DSN"
_PROVISION_DSN_ENV = "THR_GRAPH_WRITE_QUEUE_LIVE_PROVISION_DSN"


class LiveEnv(tuple[str, str, str]):
    __slots__ = ()

    @property
    def runtime_dsn(self) -> str:
        return self[0]

    @property
    def provision_dsn(self) -> str:
        return self[1]

    @property
    def database_name(self) -> str:
        return self[2]


def _live_env() -> LiveEnv:
    runtime_dsn = os.getenv(_RUNTIME_DSN_ENV, "").strip()
    provision_dsn = os.getenv(_PROVISION_DSN_ENV, "").strip()
    if not runtime_dsn:
        pytest.skip(f"{_RUNTIME_DSN_ENV} must point at an isolated migrated runtime database")
    if not provision_dsn:
        pytest.skip(f"{_PROVISION_DSN_ENV} must provision exact synthetic fixtures")
    runtime_db = urlsplit(runtime_dsn).path.removeprefix("/")
    provision_db = urlsplit(provision_dsn).path.removeprefix("/")
    if not runtime_db or runtime_db != provision_db:
        pytest.skip("runtime and provisioning DSNs must target the same isolated test database")
    if not runtime_db.startswith("thr_completion_graph_queue_"):
        pytest.skip("graph write queue live test only runs against synthetic queue databases")
    return LiveEnv((runtime_dsn, provision_dsn, runtime_db))


def _application_name(tenant_id: str) -> str:
    return f"thr-queue-concurrency-{tenant_id[-24:]}"


async def _runtime_pool(
    env: LiveEnv, *, min_size: int = 1, max_size: int = 6, application_name: str
) -> asyncpg.Pool:
    return await asyncpg.create_pool(
        env.runtime_dsn,
        min_size=min_size,
        max_size=max_size,
        server_settings={"application_name": application_name},
    )


async def _provision_conn(env: LiveEnv) -> asyncpg.Connection:
    return await asyncpg.connect(env.provision_dsn)


async def _cleanup_runtime(pool: asyncpg.Pool, tenant_id: str) -> None:
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
            await conn.execute("DELETE FROM graph_write_queue WHERE tenant_id = $1", tenant_id)
            await conn.execute("DELETE FROM rag_audit_events WHERE tenant_id = $1", tenant_id)
            await conn.execute("DELETE FROM rag_relations WHERE tenant_id = $1", tenant_id)
            await conn.execute("DELETE FROM rag_entities WHERE tenant_id = $1", tenant_id)
            await conn.execute("DELETE FROM rag_corpus_revisions WHERE tenant_id = $1", tenant_id)


async def _cleanup_all(env: LiveEnv, pool: asyncpg.Pool, tenant_id: str) -> None:
    await _cleanup_runtime(pool, tenant_id)
    conn = await _provision_conn(env)
    try:
        await conn.execute("DELETE FROM rag_tenants WHERE id = $1", tenant_id)
    finally:
        await conn.close()


async def _provision_tenant(env: LiveEnv, pool: asyncpg.Pool, tenant_id: str) -> None:
    conn = await _provision_conn(env)
    try:
        await conn.execute("DELETE FROM rag_tenants WHERE id = $1", tenant_id)
        await conn.execute(
            """
            INSERT INTO rag_tenants (id, display_name, config, is_active)
            VALUES ($1, $2, '{}'::jsonb, true)
            """,
            tenant_id,
            f"Synthetic graph queue concurrency {tenant_id}",
        )
    finally:
        await conn.close()
    await _cleanup_runtime(pool, tenant_id)


def _operation(tenant_id: str, operation_id: str, *, entity_id: str) -> GraphWriteOperation:
    return GraphWriteOperation(
        tenant_id=tenant_id,
        topic_id="live:queue-concurrency",
        entity_id=entity_id,
        operation_type="synthetic_fifo_regression.v1",
        payload={"operation_id": operation_id},
        metadata={
            "source": "test_durable_graph_write_queue_concurrency_live",
            "synthetic_guard_fixture": True,
            "acceptance_publication": False,
        },
        operation_id=operation_id,
        created_at=datetime.now(UTC),
    )


class _HoldAfterInsertConnection:
    def __init__(
        self, conn: asyncpg.Connection, insert_seen: asyncio.Event, release_commit: asyncio.Event
    ) -> None:
        self._conn = conn
        self._insert_seen = insert_seen
        self._release_commit = release_commit

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)

    def transaction(self, *args: Any, **kwargs: Any) -> Any:
        return _HoldTransaction(self._conn.transaction(*args, **kwargs), self._release_commit)

    async def fetchrow(self, query: str, *args: Any, **kwargs: Any) -> Any:
        row = await self._conn.fetchrow(query, *args, **kwargs)
        if "INSERT INTO graph_write_queue" in query:
            self._insert_seen.set()
        return row


class _HoldTransaction:
    def __init__(self, tx: Any, release_commit: asyncio.Event) -> None:
        self._tx = tx
        self._release_commit = release_commit

    async def __aenter__(self) -> Any:
        return await self._tx.__aenter__()

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        if exc_type is None:
            await self._release_commit.wait()
        return await self._tx.__aexit__(exc_type, exc, tb)


class _OneHeldAcquire:
    def __init__(
        self, acquire_cm: Any, insert_seen: asyncio.Event, release_commit: asyncio.Event
    ) -> None:
        self._acquire_cm = acquire_cm
        self._insert_seen = insert_seen
        self._release_commit = release_commit
        self._conn: asyncpg.Connection | None = None

    async def __aenter__(self) -> _HoldAfterInsertConnection:
        self._conn = await self._acquire_cm.__aenter__()
        return _HoldAfterInsertConnection(self._conn, self._insert_seen, self._release_commit)

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        return await self._acquire_cm.__aexit__(exc_type, exc, tb)


class _OneHeldPool:
    def __init__(
        self, raw_pool: asyncpg.Pool, insert_seen: asyncio.Event, release_commit: asyncio.Event
    ) -> None:
        self._raw_pool = raw_pool
        self._insert_seen = insert_seen
        self._release_commit = release_commit
        self._used = False

    @asynccontextmanager
    async def acquire(self, **kwargs: Any) -> AsyncIterator[_HoldAfterInsertConnection | Any]:
        cm = self._raw_pool.acquire(**kwargs)
        if self._used:
            async with cm as conn:
                yield conn
            return
        self._used = True
        async with _OneHeldAcquire(cm, self._insert_seen, self._release_commit) as conn:
            yield conn


class _CountingHandler:
    def __init__(self) -> None:
        self.effects: list[str] = []

    async def __call__(
        self, operation: GraphWriteOperation, conn: asyncpg.Connection
    ) -> dict[str, str]:
        self.effects.append(operation.operation_id)
        await conn.execute(
            """
            INSERT INTO rag_audit_events(tenant_id, event_type, target_table, actor, payload)
            VALUES ($1, 'graph_write_queue_concurrency.effect', 'graph_write_queue',
                    'graph-write-queue-concurrency-test', $2::jsonb)
            """,
            operation.tenant_id,
            json.dumps({"operation_id": operation.operation_id}, sort_keys=True),
        )
        return {"operation_id": operation.operation_id}


async def _rows(pool: asyncpg.Pool, tenant_id: str) -> list[dict[str, Any]]:
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
            rows = await conn.fetch(
                """
                SELECT operation_id, sequence_id, status, owner_id, attempts, result
                FROM graph_write_queue
                WHERE tenant_id = $1
                ORDER BY sequence_id
                """,
                tenant_id,
            )
    return [dict(row) for row in rows]


async def _audit_effects(pool: asyncpg.Pool, tenant_id: str) -> list[str]:
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
            rows = await conn.fetch(
                """
                SELECT payload->>'operation_id' AS operation_id
                FROM rag_audit_events
                WHERE tenant_id = $1
                  AND event_type = 'graph_write_queue_concurrency.effect'
                ORDER BY created_at, id
                """,
                tenant_id,
            )
    return [str(row["operation_id"]) for row in rows]


async def _waiting_on_advisory_lock(pool: asyncpg.Pool, application_name: str) -> bool:
    async with pool.acquire() as conn:
        waiting = await conn.fetchval(
            """
            SELECT EXISTS (
                SELECT 1
                FROM pg_stat_activity
                WHERE application_name = $1
                  AND wait_event_type = 'Lock'
                  AND lower(coalesce(wait_event, '')) LIKE '%advisory%'
                  AND query LIKE '%pg_advisory_xact_lock%'
            )
            """,
            application_name,
        )
    return bool(waiting)


async def _eventually_waiting_on_advisory_lock(pool: asyncpg.Pool, application_name: str) -> bool:
    for _ in range(20):
        if await _waiting_on_advisory_lock(pool, application_name):
            return True
        await asyncio.sleep(0.025)
    return False


async def _cancel_task(task: asyncio.Task[Any]) -> None:
    if task.done():
        return
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_live_postgres_enqueue_serializes_same_scope_before_commit_and_preserves_fifo() -> (
    None
):
    env = _live_env()
    tenant_id = f"graph-queue-concurrency-{uuid4().hex}"
    app_name = _application_name(tenant_id)
    pool = await _runtime_pool(env, min_size=1, max_size=6, application_name=app_name)
    task_a: asyncio.Task[Any] | None = None
    task_b: asyncio.Task[Any] | None = None
    release_commit = asyncio.Event()
    try:
        await _provision_tenant(env, pool, tenant_id)
        insert_seen = asyncio.Event()
        held_queue = PostgresGraphWriteQueue(
            _OneHeldPool(pool, insert_seen, release_commit),
            lease_seconds=5,
            poll_interval_seconds=0.01,
        )
        queue = PostgresGraphWriteQueue(pool, lease_seconds=5, poll_interval_seconds=0.01)
        task_a = asyncio.create_task(
            held_queue.enqueue(_operation(tenant_id, "fifo-a-lower-held", entity_id="same-entity"))
        )
        await asyncio.wait_for(insert_seen.wait(), timeout=5)

        task_b = asyncio.create_task(
            queue.enqueue(_operation(tenant_id, "fifo-b-waits", entity_id="same-entity"))
        )
        await asyncio.sleep(0.25)
        assert not task_b.done(), "same-scope B enqueue must wait until A commits"
        assert await _eventually_waiting_on_advisory_lock(pool, app_name)

        entry_c = await asyncio.wait_for(
            queue.enqueue(_operation(tenant_id, "fifo-c-unrelated", entity_id="other-entity")),
            timeout=5,
        )
        assert entry_c.operation.operation_id == "fifo-c-unrelated"
        assert not task_b.done(), "unrelated C must not unblock same-scope B"

        release_commit.set()
        entry_a, entry_b = await asyncio.wait_for(asyncio.gather(task_a, task_b), timeout=5)
        assert entry_a.operation.operation_id == "fifo-a-lower-held"
        assert entry_b.operation.operation_id == "fifo-b-waits"

        claim_b_blocked = await asyncio.wait_for(
            queue.claim(tenant_id, owner_id="fifo-b-before-a", operation_id="fifo-b-waits"),
            timeout=5,
        )
        assert claim_b_blocked is None

        handler = _CountingHandler()
        claim_a = await asyncio.wait_for(
            queue.claim(tenant_id, owner_id="fifo-a-worker", operation_id="fifo-a-lower-held"),
            timeout=5,
        )
        assert claim_a is not None
        result_a = await asyncio.wait_for(queue.apply(claim_a, handler), timeout=5)

        claim_b = await asyncio.wait_for(
            queue.claim(tenant_id, owner_id="fifo-b-worker", operation_id="fifo-b-waits"),
            timeout=5,
        )
        assert claim_b is not None
        result_b = await asyncio.wait_for(queue.apply(claim_b, handler), timeout=5)

        rows = await _rows(pool, tenant_id)
        sequence_ids = {row["operation_id"]: row["sequence_id"] for row in rows}
        assert sequence_ids["fifo-a-lower-held"] < sequence_ids["fifo-b-waits"]
        assert handler.effects == ["fifo-a-lower-held", "fifo-b-waits"]
        assert await _audit_effects(pool, tenant_id) == ["fifo-a-lower-held", "fifo-b-waits"]
        assert result_a.accepted is True
        assert result_b.accepted is True
        assert result_a.entry.status.value == "completed"
        assert result_b.entry.status.value == "completed"
    finally:
        release_commit.set()
        tasks = [task for task in (task_a, task_b) if task is not None]
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        try:
            await _cleanup_all(env, pool, tenant_id)
        finally:
            await pool.close()


async def test_live_postgres_same_id_replay_conflict_and_maxpool1_fifo() -> None:
    env = _live_env()
    tenant_id = f"graph-queue-concurrency-{uuid4().hex}"
    pool = await _runtime_pool(
        env, min_size=1, max_size=1, application_name=_application_name(tenant_id)
    )
    try:
        await _provision_tenant(env, pool, tenant_id)
        queue = PostgresGraphWriteQueue(pool, lease_seconds=5, poll_interval_seconds=0.01)

        first = await asyncio.wait_for(
            queue.enqueue(_operation(tenant_id, "same-id-replay", entity_id="same-id")),
            timeout=5,
        )
        replay = await asyncio.wait_for(
            queue.enqueue(_operation(tenant_id, "same-id-replay", entity_id="same-id")),
            timeout=5,
        )
        assert replay.operation.operation_id == first.operation.operation_id
        assert replay.created_at == first.created_at

        with pytest.raises(GraphWriteQueueError, match="payload conflict"):
            await asyncio.wait_for(
                queue.enqueue(
                    GraphWriteOperation(
                        tenant_id=tenant_id,
                        topic_id="live:queue-concurrency",
                        entity_id="same-id",
                        operation_type="synthetic_fifo_regression.v1",
                        payload={"operation_id": "same-id-replay", "changed": True},
                        metadata={
                            "source": "test_durable_graph_write_queue_concurrency_live",
                            "synthetic_guard_fixture": True,
                            "acceptance_publication": False,
                        },
                        operation_id="same-id-replay",
                        created_at=datetime.now(UTC),
                    )
                ),
                timeout=5,
            )

        await asyncio.wait_for(
            queue.enqueue(_operation(tenant_id, "maxpool1-a", entity_id="maxpool1")),
            timeout=5,
        )
        await asyncio.wait_for(
            queue.enqueue(_operation(tenant_id, "maxpool1-b", entity_id="maxpool1")),
            timeout=5,
        )
        handler = _CountingHandler()
        claim_a = await asyncio.wait_for(
            queue.claim(tenant_id, owner_id="maxpool1-a-worker", operation_id="maxpool1-a"),
            timeout=5,
        )
        assert claim_a is not None
        await asyncio.wait_for(queue.apply(claim_a, handler), timeout=5)
        claim_b = await asyncio.wait_for(
            queue.claim(tenant_id, owner_id="maxpool1-b-worker", operation_id="maxpool1-b"),
            timeout=5,
        )
        assert claim_b is not None
        await asyncio.wait_for(queue.apply(claim_b, handler), timeout=5)

        assert handler.effects == ["maxpool1-a", "maxpool1-b"]
        assert await _audit_effects(pool, tenant_id) == ["maxpool1-a", "maxpool1-b"]
        rows = await _rows(pool, tenant_id)
        sequence_ids = {row["operation_id"]: row["sequence_id"] for row in rows}
        assert sequence_ids["maxpool1-a"] < sequence_ids["maxpool1-b"]
    finally:
        try:
            await _cleanup_all(env, pool, tenant_id)
        finally:
            await pool.close()

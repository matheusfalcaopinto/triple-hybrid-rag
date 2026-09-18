"""Live PostgreSQL regressions for serialized relation deletes."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Any, cast
from urllib.parse import urlparse
from uuid import UUID, uuid4

import asyncpg
import pytest
from test_writer_orphan_evidence_live import _cleanup
from test_writer_update_metadata_merge_live import (
    _create_relation_with_evidence,
    _make_evidence,
    _metadata_update,
)

from triple_hybrid_rag.contracts import EvidenceLink
from triple_hybrid_rag.graph.puppygraph import PostgresCanonicalGraphWriter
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
        pytest.skip("delete race proof requires configured PostgreSQL DSNs")
    expected_db = os.getenv("THR_FACT_STORE_LIVE_EXPECTED_DB", "").strip()
    if not expected_db:
        pytest.fail("THR_FACT_STORE_LIVE_EXPECTED_DB is required for configured live tests")
    if _dsn_location(runtime_dsn)[0] not in {"localhost", "127.0.0.1", "::1"}:
        pytest.fail("Live proof requires loopback PostgreSQL")
    expected_location = (_dsn_location(runtime_dsn)[0], _dsn_location(runtime_dsn)[1], expected_db)
    if (
        _dsn_location(runtime_dsn) != expected_location
        or _dsn_location(provision_dsn) != expected_location
    ):
        pytest.fail("Live DSNs must target the explicit isolated database")
    runtime_pool = await asyncpg.create_pool(runtime_dsn, min_size=1, max_size=8)
    provision_pool = await asyncpg.create_pool(provision_dsn, min_size=1, max_size=1)
    try:
        yield runtime_pool, provision_pool
    finally:
        await runtime_pool.close()
        await provision_pool.close()


def _metadata_dict(metadata_value: object) -> dict[str, Any]:
    if isinstance(metadata_value, str):
        decoded = json.loads(metadata_value)
        assert isinstance(decoded, dict)
        return decoded
    return dict(cast(Mapping[str, Any], metadata_value))


def _evidence_ids_from_audit_metadata(metadata_value: object) -> list[str]:
    metadata = _metadata_dict(metadata_value)
    graph_event = metadata.get("graph_event")
    assert isinstance(graph_event, Mapping)
    event_metadata = graph_event.get("metadata")
    assert isinstance(event_metadata, Mapping)
    return [str(item) for item in event_metadata.get("evidence_ids") or []]


async def _expired_events(
    runtime_pool: asyncpg.Pool, tenant_id: str, relation_id: UUID
) -> list[Any]:
    return list(
        await TenantScopedPool(runtime_pool, tenant_id).fetch(
            """
            SELECT metadata
            FROM rag_audit_events
            WHERE tenant_id = $1
              AND action = 'graph.fact_event.appended'
              AND resource_id = $2
              AND metadata->'graph_event'->>'event_type' = 'EXPIRED'
            ORDER BY created_at ASC, event_id ASC
            """,
            tenant_id,
            str(relation_id),
        )
    )


class _PauseAfterDeleteReadConn:
    def __init__(self, conn: Any, after_read: asyncio.Event, release_delete: asyncio.Event) -> None:
        self._conn = conn
        self._after_read = after_read
        self._release_delete = release_delete
        self.paused = False

    def transaction(self, *args: Any, **kwargs: Any) -> Any:
        return self._conn.transaction(*args, **kwargs)

    async def execute(self, query: str, *args: Any, **kwargs: Any) -> Any:
        return await self._conn.execute(query, *args, **kwargs)

    async def fetchrow(self, query: str, *args: Any, **kwargs: Any) -> Any:
        row = await self._conn.fetchrow(query, *args, **kwargs)
        if not self.paused and "SELECT id, tenant_id" in query and "FROM rag_relations" in query:
            self.paused = True
            self._after_read.set()
            await self._release_delete.wait()
        return row

    async def fetchval(self, query: str, *args: Any, **kwargs: Any) -> Any:
        return await self._conn.fetchval(query, *args, **kwargs)

    async def fetch(self, query: str, *args: Any, **kwargs: Any) -> Any:
        return await self._conn.fetch(query, *args, **kwargs)


class _PauseAfterDeleteReadPool:
    def __init__(
        self, pool: asyncpg.Pool, after_read: asyncio.Event, release_delete: asyncio.Event
    ) -> None:
        self._pool = pool
        self._after_read = after_read
        self._release_delete = release_delete

    @asynccontextmanager
    async def acquire(self, **kwargs: Any) -> AsyncIterator[_PauseAfterDeleteReadConn]:
        async with self._pool.acquire(**kwargs) as conn:
            yield _PauseAfterDeleteReadConn(conn, self._after_read, self._release_delete)


async def _update_with_evidence(
    writer: PostgresCanonicalGraphWriter,
    relation_id: UUID,
    tenant_id: str,
    evidence: EvidenceLink,
) -> object | None:
    return await writer.update_relation(
        relation_id, tenant_id, {"metadata": _metadata_update(evidence)}
    )


@pytest.mark.asyncio
async def test_delete_relation_blocks_update_until_delete_commits_and_records_snapshot() -> None:
    async with _live_pools() as (runtime_pool, provision_pool):
        tenant_id = "delete_update_race_" + uuid4().hex
        try:
            relation_id = uuid4()
            old = await _make_evidence(
                runtime_pool, provision_pool, tenant_id, relation_id, "delete-old"
            )
            new = await _make_evidence(
                runtime_pool, provision_pool, tenant_id, relation_id, "delete-new"
            )
            await _create_relation_with_evidence(
                runtime_pool, provision_pool, tenant_id, relation_id, old
            )
            after_read = asyncio.Event()
            release_delete = asyncio.Event()
            delete_writer = PostgresCanonicalGraphWriter(
                TenantScopedPool(
                    _PauseAfterDeleteReadPool(runtime_pool, after_read, release_delete), tenant_id
                )
            )
            update_writer = PostgresCanonicalGraphWriter(TenantScopedPool(runtime_pool, tenant_id))

            delete_task = asyncio.create_task(delete_writer.delete_relation(relation_id, tenant_id))
            update_task: asyncio.Task[object | None] | None = None
            try:
                await asyncio.wait_for(after_read.wait(), timeout=5)
                update_task = asyncio.create_task(
                    _update_with_evidence(update_writer, relation_id, tenant_id, new)
                )
                await asyncio.sleep(0.2)
                assert not update_task.done()
                release_delete.set()

                assert await asyncio.wait_for(delete_task, timeout=5) is True
                assert await asyncio.wait_for(update_task, timeout=5) is None
                events = await _expired_events(runtime_pool, tenant_id, relation_id)
                assert len(events) == 1
                assert _evidence_ids_from_audit_metadata(events[0]["metadata"]) == ["delete-old"]
            finally:
                release_delete.set()
                pending: list[asyncio.Task[Any]] = [delete_task]
                if update_task is not None:
                    pending.append(update_task)
                await asyncio.gather(*pending, return_exceptions=True)
        finally:
            await _cleanup(provision_pool, tenant_id)


@pytest.mark.asyncio
async def test_two_concurrent_delete_relation_calls_emit_one_expired_event() -> None:
    async with _live_pools() as (runtime_pool, provision_pool):
        tenant_id = "delete_delete_race_" + uuid4().hex
        try:
            relation_id = uuid4()
            old = await _make_evidence(
                runtime_pool, provision_pool, tenant_id, relation_id, "delete-delete-old"
            )
            await _create_relation_with_evidence(
                runtime_pool, provision_pool, tenant_id, relation_id, old
            )
            after_read = asyncio.Event()
            release_delete = asyncio.Event()
            first_writer = PostgresCanonicalGraphWriter(
                TenantScopedPool(
                    _PauseAfterDeleteReadPool(runtime_pool, after_read, release_delete), tenant_id
                )
            )
            second_writer = PostgresCanonicalGraphWriter(TenantScopedPool(runtime_pool, tenant_id))

            first_delete = asyncio.create_task(first_writer.delete_relation(relation_id, tenant_id))
            second_delete: asyncio.Task[bool] | None = None
            try:
                await asyncio.wait_for(after_read.wait(), timeout=5)
                second_delete = asyncio.create_task(
                    second_writer.delete_relation(relation_id, tenant_id)
                )
                await asyncio.sleep(0.2)
                assert not second_delete.done()
                release_delete.set()

                assert await asyncio.wait_for(first_delete, timeout=5) is True
                assert await asyncio.wait_for(second_delete, timeout=5) is False
                events = await _expired_events(runtime_pool, tenant_id, relation_id)
                assert len(events) == 1
                assert _evidence_ids_from_audit_metadata(events[0]["metadata"]) == [
                    "delete-delete-old"
                ]
            finally:
                release_delete.set()
                pending: list[asyncio.Task[Any]] = [first_delete]
                if second_delete is not None:
                    pending.append(second_delete)
                await asyncio.gather(*pending, return_exceptions=True)
        finally:
            await _cleanup(provision_pool, tenant_id)

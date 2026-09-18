from __future__ import annotations

import asyncio
import os
import re
from dataclasses import replace
from datetime import datetime
from urllib.parse import urlparse
from uuid import uuid4

import pytest

asyncpg = pytest.importorskip("asyncpg")

from triple_hybrid_rag.graph.event_sourcing import (  # noqa: E402
    AuditEventGraphEventStore,
    GraphEventType,
    graph_fact_event,
)
from triple_hybrid_rag.tenant import TenantScopedPool  # noqa: E402

NOW = datetime(2026, 5, 15, 12, 0, 0)
RUN_ENV = "THR_GRAPH_EVENT_APPEND_GUARD_RUN_LIVE"
DSN_ENV = "THR_GRAPH_EVENT_APPEND_GUARD_PG_DSN"
EXPECTED_DB_ENV = "THR_GRAPH_EVENT_APPEND_GUARD_EXPECTED_DATABASE"
ACTION = AuditEventGraphEventStore.action


def _dsn() -> str:
    if os.environ.get(RUN_ENV) != "1":
        pytest.skip(f"set {RUN_ENV}=1 for opt-in PostgreSQL graph event append guard test")
    dsn = os.environ.get(DSN_ENV)
    expected_db = os.environ.get(EXPECTED_DB_ENV)
    if not dsn or not expected_db:
        raise AssertionError(f"{RUN_ENV}=1 requires {DSN_ENV} and {EXPECTED_DB_ENV}")
    parsed = urlparse(dsn)
    if parsed.scheme not in {"postgres", "postgresql"}:
        raise AssertionError("graph event append guard test DSN must be PostgreSQL")
    if parsed.hostname != "127.0.0.1" or parsed.port != 55439:
        raise AssertionError("graph event append guard test DSN must target 127.0.0.1:55439")
    if parsed.query or parsed.fragment:
        raise AssertionError(
            "graph event append guard test DSN must not contain query or fragment routing overrides"
        )
    if parsed.path.lstrip("/") != expected_db:
        raise AssertionError(
            "graph event append guard test DSN database must match expected opt-in database"
        )
    return dsn


def _event(*, tenant_id: str, topic_id: str, fact_id: str, sequence: int = 1):
    return graph_fact_event(
        tenant_id=tenant_id,
        topic_id=topic_id,
        fact_id=fact_id,
        event_type=GraphEventType.FACT_ADDED,
        occurred_at=NOW,
        actor="test",
        source_id="source-a",
        confidence=0.8,
        payload={"subject": "Acme", "predicate": "owns", "object_value": "Atlas"},
        metadata={"evidence_ids": ["ev-1"]},
        sequence=sequence,
    )


async def _count_events(raw: object, *, tenant_id: str, event_ids: list[str]) -> int:
    async with TenantScopedPool(raw, tenant_id).acquire() as conn:
        return int(
            await conn.fetchval(
                """
                SELECT count(*)
                FROM rag_audit_events
                WHERE tenant_id = $1
                  AND action = $2
                  AND event_id = ANY($3::text[])
                """,
                tenant_id,
                ACTION,
                event_ids,
            )
            or 0
        )


async def _cleanup_events(raw: object, *, tenant_id: str, event_ids: list[str]) -> None:
    async with TenantScopedPool(raw, tenant_id).acquire() as conn:
        before = int(
            await conn.fetchval(
                """
                SELECT count(*)
                FROM rag_audit_events
                WHERE tenant_id = $1
                  AND action = $2
                  AND event_id = ANY($3::text[])
                """,
                tenant_id,
                ACTION,
                event_ids,
            )
            or 0
        )
        if before > len(set(event_ids)):
            raise AssertionError(
                f"unexpected duplicate graph audit rows for cleanup tenant {tenant_id}"
            )
        status = await conn.execute(
            """
            DELETE FROM rag_audit_events
            WHERE tenant_id = $1
              AND action = $2
              AND event_id = ANY($3::text[])
            """,
            tenant_id,
            ACTION,
            event_ids,
        )
        match = re.fullmatch(r"DELETE (\d+)", str(status))
        deleted = int(match.group(1)) if match else 0
        if deleted != before:
            raise AssertionError(
                f"graph audit cleanup deleted {deleted} rows after counting {before}"
            )
        after = int(
            await conn.fetchval(
                """
                SELECT count(*)
                FROM rag_audit_events
                WHERE tenant_id = $1
                  AND action = $2
                  AND event_id = ANY($3::text[])
                """,
                tenant_id,
                ACTION,
                event_ids,
            )
            or 0
        )
        if after != 0:
            raise AssertionError(f"graph audit cleanup left {after} rows for tenant {tenant_id}")


@pytest.mark.asyncio
async def test_live_pg_graph_event_append_guard_concurrency_and_tenant_scope() -> None:
    raw = await asyncio.wait_for(
        asyncpg.create_pool(_dsn(), min_size=1, max_size=8, command_timeout=5, timeout=5),
        timeout=10,
    )
    tenant_a = f"graph-event-guard-a-{uuid4()}"
    tenant_b = f"graph-event-guard-b-{uuid4()}"
    topic_id = f"topic-{uuid4()}"
    fact_id = f"fact-{uuid4()}"
    event_a = _event(tenant_id=tenant_a, topic_id=topic_id, fact_id=fact_id)
    divergent = replace(
        event_a,
        confidence=0.2,
        payload={"subject": "Acme", "predicate": "owns", "object_value": "South"},
    )
    event_b = replace(event_a, tenant_id=tenant_b)
    try:
        store = AuditEventGraphEventStore(raw)
        outcomes = await asyncio.wait_for(
            asyncio.gather(
                store.append_event(event_a),
                store.append_event(divergent),
                return_exceptions=True,
            ),
            timeout=15,
        )
        successes = [item for item in outcomes if not isinstance(item, BaseException)]
        failures = [item for item in outcomes if isinstance(item, BaseException)]
        assert len(successes) == 1
        assert len(failures) == 1
        assert isinstance(failures[0], ValueError)
        assert "different payload" in str(failures[0])

        tenant_a_events = await asyncio.wait_for(
            store.events_for_topic(tenant_a, topic_id), timeout=10
        )
        assert len(tenant_a_events) == 1
        stored = tenant_a_events[0]
        winner = event_a if stored.payload["object_value"] == "Atlas" else divergent
        assert stored.event_id == event_a.event_id
        assert stored.confidence == winner.confidence
        assert stored.payload == winner.payload

        replay = await asyncio.wait_for(store.append_event(winner), timeout=10)
        assert replay is not None
        assert await _count_events(raw, tenant_id=tenant_a, event_ids=[event_a.event_id]) == 1

        await asyncio.wait_for(store.append_event(event_b), timeout=10)
        tenant_b_events = await asyncio.wait_for(
            store.events_for_topic(tenant_b, topic_id), timeout=10
        )
        assert [event.event_id for event in tenant_b_events] == [event_b.event_id]
        assert await _count_events(raw, tenant_id=tenant_b, event_ids=[event_b.event_id]) == 1
    finally:
        await asyncio.wait_for(
            _cleanup_events(raw, tenant_id=tenant_a, event_ids=[event_a.event_id]),
            timeout=10,
        )
        await asyncio.wait_for(
            _cleanup_events(raw, tenant_id=tenant_b, event_ids=[event_b.event_id]),
            timeout=10,
        )
        await asyncio.wait_for(raw.close(), timeout=10)

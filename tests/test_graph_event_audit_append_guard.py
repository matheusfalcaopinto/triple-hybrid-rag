from __future__ import annotations

import json
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import datetime
from typing import Any

import pytest

from triple_hybrid_rag.graph.event_sourcing import (
    AuditEventGraphEventStore,
    GraphEventType,
    graph_fact_event,
)

NOW = datetime(2026, 5, 15, 12, 0, 0)


class _RecordLike:
    def __init__(self, values: dict[str, Any]) -> None:
        self._values = values

    def __iter__(self) -> Any:
        return iter(self._values.items())

    def __getitem__(self, key: str) -> Any:
        return self._values[key]


class _FakeAuditConn:
    def __init__(self, *, record_like_existing: bool = False) -> None:
        self.rows: dict[tuple[str, str], dict[str, Any]] = {}
        self.insert_attempts = 0
        self.locked_existing_rows = 0
        self.record_like_existing = record_like_existing

    @asynccontextmanager
    async def transaction(self):
        yield

    async def fetchrow(self, query: str, *args: Any) -> Any:
        normalized = " ".join(query.split()).lower()
        if normalized.startswith("insert into rag_audit_events"):
            self.insert_attempts += 1
            key = (str(args[1]), str(args[0]))
            if key in self.rows:
                return None
            row = {
                "event_id": args[0],
                "tenant_id": args[1],
                "actor": args[2],
                "action": args[3],
                "resource_type": args[4],
                "resource_id": args[5],
                "outcome": args[6],
                "metadata": json.loads(args[7]),
                "created_at": args[8],
            }
            self.rows[key] = row
            return {"metadata": row["metadata"]}
        if "from rag_audit_events" in normalized and "for update" in normalized:
            self.locked_existing_rows += 1
            row = self.rows.get((str(args[0]), str(args[1])))
            if row is None:
                return None
            values = dict(row)
            return _RecordLike(values) if self.record_like_existing else values
        raise AssertionError(f"unexpected fetchrow SQL: {query}")

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        normalized = " ".join(query.split()).lower()
        if "from rag_audit_events" not in normalized:
            raise AssertionError(f"unexpected fetch SQL: {query}")
        tenant_id, action, topic_id = str(args[0]), str(args[1]), str(args[2])
        rows: list[dict[str, Any]] = []
        for row in self.rows.values():
            metadata = row["metadata"]
            graph_event = metadata.get("graph_event", {})
            if (
                row["tenant_id"] == tenant_id
                and row["action"] == action
                and graph_event.get("topic_id") == topic_id
            ):
                rows.append({"metadata": metadata})
        return rows


def _added_event(**overrides: Any):
    values = {
        "tenant_id": "tenant-a",
        "topic_id": "topic-market",
        "fact_id": "fact-acme",
        "event_type": GraphEventType.FACT_ADDED,
        "occurred_at": NOW,
        "actor": "extractor",
        "source_id": "source-a",
        "confidence": 0.8,
        "payload": {"subject": "Acme", "predicate": "owns", "object_value": "Atlas"},
        "metadata": {"evidence_ids": ["ev-1"]},
        "sequence": 1,
    }
    values.update(overrides)
    return graph_fact_event(**values)


@pytest.mark.asyncio
async def test_audit_event_graph_store_replays_identical_duplicate_without_new_row() -> None:
    conn = _FakeAuditConn()
    store = AuditEventGraphEventStore(conn)
    event = _added_event()

    first = await store.append_event(event)
    second = await store.append_event(event)

    assert first is not None
    assert second is not None
    assert conn.insert_attempts == 2
    assert conn.locked_existing_rows == 1
    assert len(conn.rows) == 1
    events = await store.events_for_topic("tenant-a", "topic-market")
    assert [stored.event_id for stored in events] == [event.event_id]
    assert events[0].payload["object_value"] == "Atlas"


@pytest.mark.asyncio
async def test_audit_event_graph_store_accepts_record_like_identical_duplicate() -> None:
    conn = _FakeAuditConn(record_like_existing=True)
    store = AuditEventGraphEventStore(conn)
    event = _added_event()

    await store.append_event(event)
    replay = await store.append_event(event)

    assert replay is not None
    assert conn.locked_existing_rows == 1
    events = await store.events_for_topic("tenant-a", "topic-market")
    assert [stored.event_id for stored in events] == [event.event_id]


@pytest.mark.asyncio
async def test_audit_event_graph_store_treats_boolean_metadata_as_distinct_from_integer() -> None:
    conn = _FakeAuditConn()
    store = AuditEventGraphEventStore(conn)
    event = _added_event(metadata={"accepted": True})
    divergent = replace(event, metadata={"accepted": 1})

    await store.append_event(event)
    with pytest.raises(ValueError, match="graph event already appended with different payload"):
        await store.append_event(divergent)

    events = await store.events_for_topic("tenant-a", "topic-market")
    assert events[0].metadata == {"accepted": True}


@pytest.mark.asyncio
async def test_audit_event_graph_store_rejects_divergent_duplicate_without_overwrite() -> None:
    conn = _FakeAuditConn()
    store = AuditEventGraphEventStore(conn)
    event = _added_event()
    divergent = replace(
        event,
        confidence=0.2,
        payload={"subject": "Acme", "predicate": "owns", "object_value": "South"},
    )

    await store.append_event(event)
    with pytest.raises(ValueError, match="graph event already appended with different payload"):
        await store.append_event(divergent)

    assert conn.insert_attempts == 2
    assert conn.locked_existing_rows == 1
    assert len(conn.rows) == 1
    events = await store.events_for_topic("tenant-a", "topic-market")
    assert [stored.event_id for stored in events] == [event.event_id]
    assert events[0].confidence == 0.8
    assert events[0].payload["object_value"] == "Atlas"

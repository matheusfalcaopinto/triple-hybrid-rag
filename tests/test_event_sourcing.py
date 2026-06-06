from __future__ import annotations

import importlib.util
import sys
from datetime import datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "database" / "schema.sql"
NOW = datetime(2026, 5, 15, 12, 0, 0)


def _load_event_sourcing_module() -> ModuleType:
    module_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "triple_hybrid_rag"
        / "graph"
        / "event_sourcing.py"
    )
    spec = importlib.util.spec_from_file_location(
        "triple_hybrid_rag.graph.event_sourcing", module_path
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_graph_module(module_name: str, filename: str) -> ModuleType:
    module_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "triple_hybrid_rag"
        / "graph"
        / filename
    )
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


event_sourcing = _load_event_sourcing_module()
GraphEventType = cast(Any, event_sourcing).GraphEventType
GraphFactEvent = cast(Any, event_sourcing).GraphFactEvent
GraphFactState = cast(Any, event_sourcing).GraphFactState
InMemoryEventSourcedGraph = cast(Any, event_sourcing).InMemoryEventSourcedGraph
graph_fact_event = cast(Any, event_sourcing).graph_fact_event
replay_events = cast(Any, event_sourcing).replay_events

def test_fact_added_event_projects_queryable_graph_fact() -> None:
    store = InMemoryEventSourcedGraph()

    projection = store.append_event(_event(GraphEventType.FACT_ADDED))

    assert projection is not None
    assert projection.tenant_id == "tenant-a"
    assert projection.topic_id == "topic-market"
    assert projection.fact_id == "fact-acme"
    assert projection.subject == "Acme Corp"
    assert projection.predicate == "OWNS"
    assert projection.object_value == "Project Atlas"
    assert projection.state == GraphFactState.ACTIVE
    assert projection.is_query_visible is True
    assert projection.graph_query_metadata["last_event_id"] == projection.last_event_id


def test_all_required_event_types_have_deterministic_lifecycle_projection() -> None:
    store = InMemoryEventSourcedGraph()
    store.append_event(_event(GraphEventType.FACT_ADDED, sequence=1, confidence=0.81))
    contested = store.append_event(_event(GraphEventType.CONTESTED, sequence=2, confidence=0.52))
    pinned = store.append_event(_event(GraphEventType.PINNED, sequence=3, confidence=0.95))
    overridden = store.append_event(
        _event(
            GraphEventType.OVERRIDDEN,
            sequence=4,
            confidence=0.2,
            payload={"superseded_by_fact_id": "fact-new"},
        )
    )
    expired = store.append_event(_event(GraphEventType.EXPIRED, sequence=5, confidence=0.0))

    assert contested is not None
    assert contested.state == GraphFactState.CONTESTED
    assert pinned is not None
    assert pinned.state == GraphFactState.PINNED
    assert pinned.pinned is True
    assert overridden is not None
    assert overridden.state == GraphFactState.OVERRIDDEN
    assert overridden.superseded_by_fact_id == "fact-new"
    assert expired is not None
    assert expired.state == GraphFactState.EXPIRED
    assert expired.expired_at == NOW + timedelta(minutes=5)
    assert expired.pinned is True
    assert [event.event_type.value for event in store.events] == [
        "FACT_ADDED",
        "CONTESTED",
        "PINNED",
        "OVERRIDDEN",
        "EXPIRED",
    ]


def test_replay_events_is_deterministic_independent_of_input_order() -> None:
    events = [
        _event(GraphEventType.EXPIRED, sequence=4, confidence=0.0),
        _event(GraphEventType.FACT_ADDED, sequence=1, confidence=0.8),
        _event(GraphEventType.PINNED, sequence=3, confidence=0.9),
        _event(GraphEventType.CONTESTED, sequence=2, confidence=0.5),
    ]

    ordered = replay_events(events, topic_id="topic-market", tenant_id="tenant-a")
    shuffled = replay_events(reversed(events), topic_id="topic-market", tenant_id="tenant-a")

    assert ordered == shuffled
    assert len(ordered) == 1
    assert ordered[0].state == GraphFactState.EXPIRED
    assert ordered[0].last_event_at == NOW + timedelta(minutes=4)
    assert ordered[0].source_ids == ("source-a",)


def test_append_only_log_preserves_events_and_rejects_duplicate_event_ids() -> None:
    store = InMemoryEventSourcedGraph()
    event = _event(GraphEventType.FACT_ADDED)

    store.append_event(event)

    with pytest.raises(ValueError, match="already appended"):
        store.append_event(event)

    assert store.events == (event,)
    assert not hasattr(store, "delete_event")
    assert not hasattr(store, "delete_fact")


def test_materialized_projection_api_tracks_visible_graph_query_state() -> None:
    store = InMemoryEventSourcedGraph()
    store.append_event(_event(GraphEventType.FACT_ADDED, fact_id="fact-visible", sequence=1))
    store.append_event(_event(GraphEventType.PINNED, fact_id="fact-visible", sequence=2))
    store.append_event(_event(GraphEventType.FACT_ADDED, fact_id="fact-expired", sequence=1))
    store.append_event(_event(GraphEventType.EXPIRED, fact_id="fact-expired", sequence=2, confidence=0.0))

    all_projections = store.projections_for_topic(tenant_id="tenant-a", topic_id="topic-market")
    visible_projections = store.projections_for_topic(
        tenant_id="tenant-a", topic_id="topic-market", visible_only=True
    )

    assert [projection.fact_id for projection in all_projections] == [
        "fact-expired",
        "fact-visible",
    ]
    assert [projection.fact_id for projection in visible_projections] == ["fact-visible"]
    assert visible_projections[0].graph_query_metadata["state"] == "pinned"


def test_in_memory_projection_keyword_search_is_visible_state_only() -> None:
    store = InMemoryEventSourcedGraph()
    store.append_event(
        _event(
            GraphEventType.FACT_ADDED,
            fact_id="fact-visible",
            sequence=1,
            payload=_fact_payload(subject="Visible Co", predicate="BUILDS", object_value="Atlas Rover"),
        )
    )
    store.append_event(
        _event(
            GraphEventType.FACT_ADDED,
            fact_id="fact-expired",
            sequence=1,
            payload=_fact_payload(subject="Expired Co", predicate="BUILDS", object_value="Ghost Rover"),
        )
    )
    store.append_event(_event(GraphEventType.EXPIRED, fact_id="fact-expired", sequence=2))

    visible = store.search_projections(
        ["rover"], tenant_id="tenant-a", topic_id="topic-market"
    )
    expired = store.search_projections(
        ["ghost"], tenant_id="tenant-a", topic_id="topic-market"
    )

    assert [projection.fact_id for projection in visible] == ["fact-visible"]
    assert expired == ()


@pytest.mark.asyncio
async def test_sql_graph_fallback_finds_visible_event_sourced_projection() -> None:
    sql_fallback = _load_graph_module(
        "triple_hybrid_rag.graph.sql_fallback", "sql_fallback.py"
    )
    sql_graph_fallback = cast(Any, sql_fallback).SQLGraphFallback
    store = InMemoryEventSourcedGraph()
    visible_event = _event(
        GraphEventType.FACT_ADDED,
        fact_id="fact-visible",
        sequence=1,
        payload=_fact_payload(subject="Acme Corp", predicate="OWNS", object_value="Project Atlas"),
    )
    expired_event = _event(
        GraphEventType.FACT_ADDED,
        fact_id="fact-expired",
        sequence=1,
        payload=_fact_payload(subject="Retired Corp", predicate="OWNS", object_value="Ghost Atlas"),
    )
    store.append_event(visible_event)
    store.append_event(expired_event)
    store.append_event(_event(GraphEventType.EXPIRED, fact_id="fact-expired", sequence=2))
    fallback = sql_graph_fallback(_FailingPool(), event_projection_provider=store)

    results = await fallback.find_related_chunks(
        ["Atlas"], tenant_id="tenant-a", topic_id="topic-market", limit=10
    )
    expired_results = await fallback.find_related_chunks(
        ["Ghost"], tenant_id="tenant-a", topic_id="topic-market", limit=10
    )

    assert [result.metadata["fact_id"] for result in results] == ["fact-visible"]
    assert results[0].text == "Acme Corp OWNS Project Atlas"
    assert results[0].metadata["tenant_id"] == "tenant-a"
    assert results[0].metadata["topic_id"] == "topic-market"
    assert results[0].metadata["state"] == "active"
    assert results[0].metadata["last_event_id"] == visible_event.event_id
    assert results[0].metadata["provider"] == "event-sourced-graph"
    assert expired_results == []


@pytest.mark.asyncio
async def test_sql_graph_store_adapter_preserves_event_projection_tenant_topic_scope() -> None:
    backends = _load_graph_module("triple_hybrid_rag.graph.backends", "backends.py")
    sql_graph_store_adapter = cast(Any, backends).SQLGraphStoreAdapter
    store = InMemoryEventSourcedGraph()
    store.append_event(
        _event(
            GraphEventType.FACT_ADDED,
            fact_id="tenant-a-topic-market",
            sequence=1,
            payload=_fact_payload(subject="Boundary Co", predicate="FUNDS", object_value="Scoped Atlas"),
        )
    )
    store.append_event(
        _event(
            GraphEventType.FACT_ADDED,
            tenant_id="tenant-b",
            fact_id="tenant-b-topic-market",
            sequence=1,
            payload=_fact_payload(subject="Boundary Co", predicate="FUNDS", object_value="Other Tenant"),
        )
    )
    store.append_event(
        _event(
            GraphEventType.FACT_ADDED,
            topic_id="topic-other",
            fact_id="tenant-a-topic-other",
            sequence=1,
            payload=_fact_payload(subject="Boundary Co", predicate="FUNDS", object_value="Other Topic"),
        )
    )
    adapter = sql_graph_store_adapter(_FailingPool(), event_projection_provider=store)

    results = await adapter.search_graph(
        "Boundary", tenant_id="tenant-a", top_k=10, filters={"topic_id": "topic-market"}
    )

    assert [result.metadata["fact_id"] for result in results] == ["tenant-a-topic-market"]
    assert results[0].metadata["tenant_id"] == "tenant-a"
    assert results[0].metadata["topic_id"] == "topic-market"
    assert results[0].metadata["source"] == "graph_fact_projection"


def test_topic_and_tenant_scoped_replay_does_not_cross_boundaries() -> None:
    events = [
        _event(GraphEventType.FACT_ADDED, fact_id="tenant-a-fact"),
        _event(GraphEventType.FACT_ADDED, tenant_id="tenant-b", fact_id="tenant-b-fact"),
        _event(GraphEventType.FACT_ADDED, topic_id="topic-other", fact_id="other-topic-fact"),
    ]

    tenant_a_projection = replay_events(events, topic_id="topic-market", tenant_id="tenant-a")
    all_tenant_projection = replay_events(events, topic_id="topic-market")

    assert [projection.fact_id for projection in tenant_a_projection] == ["tenant-a-fact"]
    assert [projection.fact_id for projection in all_tenant_projection] == [
        "tenant-a-fact",
        "tenant-b-fact",
    ]


def test_event_payload_validation_rejects_invalid_lifecycle_events() -> None:
    with pytest.raises(ValueError, match=r"payload\['subject'\]"):
        graph_fact_event(
            tenant_id="tenant-a",
            topic_id="topic-market",
            fact_id="fact-bad",
            event_type=GraphEventType.FACT_ADDED,
            occurred_at=NOW,
            actor="extractor",
            source_id="source-a",
            confidence=0.7,
            payload={"predicate": "OWNS", "object_value": "Project Atlas"},
        )
    with pytest.raises(ValueError, match="superseded_by_fact_id"):
        _event(GraphEventType.OVERRIDDEN, payload={})
    with pytest.raises(ValueError, match="confidence"):
        _event(GraphEventType.CONTESTED, confidence=1.2)


def test_event_sourcing_module_requires_no_external_infrastructure() -> None:
    for module_name in ("asyncpg", "redis", "openai"):
        sys.modules.pop(module_name, None)
    loaded_module = _load_event_sourcing_module()

    assert loaded_module.__name__ == "triple_hybrid_rag.graph.event_sourcing"
    assert "asyncpg" not in sys.modules
    assert "redis" not in sys.modules
    assert "openai" not in sys.modules


def test_schema_adds_append_only_events_and_projection_tables() -> None:
    schema = SCHEMA_PATH.read_text(encoding="utf-8")

    assert "CREATE TABLE IF NOT EXISTS graph_events" in schema
    assert "CREATE TABLE IF NOT EXISTS graph_fact_projection" in schema
    for event_type in ("FACT_ADDED", "CONTESTED", "OVERRIDDEN", "EXPIRED", "PINNED"):
        assert event_type in schema
    assert "CREATE INDEX IF NOT EXISTS graph_events_topic_replay_idx" in schema
    assert "CREATE INDEX IF NOT EXISTS graph_fact_projection_topic_state_idx" in schema
    assert "PRIMARY KEY (tenant_id, topic_id, fact_id)" in schema
    assert "DELETE FROM graph_events" not in schema
    assert schema.index("CREATE TABLE IF NOT EXISTS graph_events") < schema.index(
        "CREATE TABLE IF NOT EXISTS graph_fact_projection"
    )


def _event(
    event_type: Any,
    *,
    tenant_id: str = "tenant-a",
    topic_id: str = "topic-market",
    fact_id: str = "fact-acme",
    sequence: int = 1,
    confidence: float = 0.8,
    payload: dict[str, object] | None = None,
) -> Any:
    resolved_payload = payload
    if resolved_payload is None and event_type == GraphEventType.FACT_ADDED:
        resolved_payload = {
            "subject": "Acme Corp",
            "predicate": "OWNS",
            "object_value": "Project Atlas",
            "t_valid": NOW - timedelta(days=1),
            "t_learned": NOW,
        }
    if resolved_payload is None and event_type == GraphEventType.OVERRIDDEN:
        resolved_payload = {"superseded_by_fact_id": "fact-successor"}
    return GraphFactEvent(
        tenant_id=tenant_id,
        topic_id=topic_id,
        fact_id=fact_id,
        event_type=event_type,
        occurred_at=NOW + timedelta(minutes=sequence),
        actor="extractor",
        source_id="source-a",
        confidence=confidence,
        payload=resolved_payload or {},
        metadata={"reason": event_type.value.lower()},
        sequence=sequence,
    )


def _fact_payload(
    *,
    subject: str,
    predicate: str,
    object_value: str,
) -> dict[str, object]:
    return {
        "subject": subject,
        "predicate": predicate,
        "object_value": object_value,
        "t_valid": NOW - timedelta(days=1),
        "t_learned": NOW,
    }


class _FailingPool:
    def acquire(self) -> Any:
        raise AssertionError("event-sourced projection tests must not acquire PostgreSQL")

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "database" / "schema.sql"
NOW = datetime(2026, 5, 15, 12, 0, 0)


def _load_investigation_queue_module() -> ModuleType:
    module_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "triple_hybrid_rag"
        / "graph"
        / "investigation_queue.py"
    )
    spec = importlib.util.spec_from_file_location(
        "triple_hybrid_rag.graph.investigation_queue", module_path
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


investigation_queue = _load_investigation_queue_module()
InMemoryInvestigationQueue = cast(Any, investigation_queue).InMemoryInvestigationQueue
InvestigationQueueConfig = cast(Any, investigation_queue).InvestigationQueueConfig
InvestigationQueueStatus = cast(Any, investigation_queue).InvestigationQueueStatus
InvestigationTopic = cast(Any, investigation_queue).InvestigationTopic
normalize_topic_key = cast(Any, investigation_queue).normalize_topic_key
priority_score = cast(Any, investigation_queue).priority_score


@dataclass(frozen=True)
class FakeFact:
    tenant_id: str
    fact_id: str
    subject: str
    predicate: str
    object_value: str
    confidence: float


@dataclass(frozen=True)
class FakeFinding:
    finding_id: str
    tenant_id: str
    candidate_fact: FakeFact
    conflicting_fact: FakeFact | None = None
    score: float = 0.5
    metadata: dict[str, object] = field(default_factory=dict)


def test_enqueue_persists_follow_up_topic_with_sql_shaped_record() -> None:
    queue = InMemoryInvestigationQueue()

    result = queue.enqueue_topic(
        InvestigationTopic(
            tenant_id="tenant-a",
            topic="Acme HQ Location",
            contradiction_count=3,
            source_credibility_gap=0.25,
            metadata={"source": "contradiction_detection"},
        ),
        now=NOW,
    )

    assert result.accepted is True
    assert result.item is not None
    assert result.item.tenant_id == "tenant-a"
    assert result.item.topic_key == "acme_hq_location"
    assert result.item.priority_score == 0.75
    assert result.item.status == InvestigationQueueStatus.PENDING
    assert result.item.to_record()["metadata"] == {"source": "contradiction_detection"}
    assert queue.state().pending_count == 1


def test_cooldown_dedup_suppresses_same_tenant_topic_inside_window() -> None:
    queue = InMemoryInvestigationQueue(
        config=InvestigationQueueConfig(cooldown_window=timedelta(hours=2))
    )
    topic = InvestigationTopic(
        tenant_id="tenant-a",
        topic="Acme HQ Location",
        contradiction_count=1,
        source_credibility_gap=0.4,
    )
    first = queue.enqueue_topic(topic, now=NOW)

    duplicate = queue.enqueue_topic(
        InvestigationTopic(
            tenant_id="tenant-a",
            topic=" acme   hq location ",
            contradiction_count=5,
            source_credibility_gap=0.9,
        ),
        now=NOW + timedelta(minutes=30),
    )

    assert first.accepted is True
    assert duplicate.accepted is False
    assert duplicate.reason == "cooldown_duplicate"
    assert duplicate.suppressed_by == first.item
    assert queue.state().pending_count == 1


def test_requeue_is_accepted_after_cooldown_window() -> None:
    queue = InMemoryInvestigationQueue(
        config=InvestigationQueueConfig(cooldown_window=timedelta(hours=1))
    )
    topic = InvestigationTopic(
        tenant_id="tenant-a",
        topic="Acme HQ Location",
        contradiction_count=1,
        source_credibility_gap=0.4,
    )

    first = queue.enqueue_topic(topic, now=NOW)
    second = queue.enqueue_topic(topic, now=NOW + timedelta(hours=2))

    assert first.accepted is True
    assert second.accepted is True
    assert queue.state().pending_count == 2


def test_tenant_isolation_allows_same_topic_for_different_tenants() -> None:
    queue = InMemoryInvestigationQueue()

    tenant_a = queue.enqueue_topic(
        InvestigationTopic("tenant-a", "Shared Topic", 1, 0.3), now=NOW
    )
    tenant_b = queue.enqueue_topic(
        InvestigationTopic("tenant-b", "Shared Topic", 1, 0.3), now=NOW + timedelta(minutes=1)
    )

    assert tenant_a.accepted is True
    assert tenant_b.accepted is True
    assert queue.state().pending_count == 2
    assert {item.tenant_id for item in queue.state().items} == {"tenant-a", "tenant-b"}


def test_priority_scoring_and_stable_queue_ordering() -> None:
    queue = InMemoryInvestigationQueue()
    queue.enqueue_topic(InvestigationTopic("tenant-a", "Older Tie", 2, 0.5), now=NOW)
    queue.enqueue_topic(
        InvestigationTopic("tenant-a", "Highest Priority", 3, 0.6),
        now=NOW + timedelta(minutes=1),
    )
    queue.enqueue_topic(
        InvestigationTopic("tenant-a", "Later Tie", 4, 0.25),
        now=NOW + timedelta(minutes=2),
    )

    first = queue.pop_next(tenant_id="tenant-a", now=NOW + timedelta(minutes=3))
    second = queue.pop_next(tenant_id="tenant-a", now=NOW + timedelta(minutes=4))
    third = queue.pop_next(tenant_id="tenant-a", now=NOW + timedelta(minutes=5))

    assert priority_score(3, 0.6) == 1.7999999999999998
    assert first.item is not None
    assert first.item.topic == "Highest Priority"
    assert second.item is not None
    assert second.item.topic == "Older Tie"
    assert third.item is not None
    assert third.item.topic == "Later Tie"


def test_pop_next_leases_item_and_returns_dispatch_metadata_without_agents() -> None:
    queue = InMemoryInvestigationQueue(
        config=InvestigationQueueConfig(
            lease_duration=timedelta(minutes=10), agent_kind="review_agent"
        )
    )
    queue.enqueue_topic(InvestigationTopic("tenant-a", "Acme HQ", 2, 0.5), now=NOW)

    result = queue.pop_next(tenant_id="tenant-a", now=NOW + timedelta(minutes=1), lease_owner="test")

    assert result.has_item is True
    assert result.item is not None
    assert result.dispatch is not None
    assert result.item.status == InvestigationQueueStatus.LEASED
    assert result.item.leased_until == NOW + timedelta(minutes=11)
    assert result.dispatch.agent_kind == "review_agent"
    assert result.dispatch.queue_item_id == result.item.item_id
    assert result.dispatch.metadata == {"lease_owner": "test", "queue_status": "leased"}
    assert result.dispatch.to_record()["leased_until"] == "2026-05-15T12:11:00"


def test_empty_and_disabled_queue_behavior_is_deterministic() -> None:
    empty = InMemoryInvestigationQueue()
    disabled = InMemoryInvestigationQueue(config=InvestigationQueueConfig(enabled=False))

    empty_result = empty.pop_next(tenant_id="tenant-a", now=NOW)
    disabled_enqueue = disabled.enqueue_topic(
        InvestigationTopic("tenant-a", "Topic", 1, 0.1), now=NOW
    )
    disabled_pop = disabled.pop_next(tenant_id="tenant-a", now=NOW)

    assert empty_result.has_item is False
    assert empty_result.reason == "empty"
    assert disabled_enqueue.accepted is False
    assert disabled_enqueue.reason == "queue_disabled"
    assert disabled_pop.reason == "queue_disabled"
    assert disabled.state().enabled is False


def test_enqueue_from_contradictions_aggregates_metadata_shape() -> None:
    queue = InMemoryInvestigationQueue()
    candidate_a = FakeFact("tenant-a", "candidate-1", "Acme", "located_in", "Paris", 0.9)
    conflict_a = FakeFact("tenant-a", "fact-1", "Acme", "located_in", "Berlin", 0.3)
    candidate_b = FakeFact("tenant-a", "candidate-2", "Acme", "located_in", "Rome", 0.8)
    conflict_b = FakeFact("tenant-a", "fact-2", "Acme", "located_in", "Madrid", 0.4)

    results = queue.enqueue_from_contradictions(
        [
            FakeFinding("finding-2", "tenant-a", candidate_b, conflict_b, metadata={}),
            FakeFinding(
                "finding-1",
                "tenant-a",
                candidate_a,
                conflict_a,
                metadata={"source_credibility_gap": 0.7},
            ),
        ],
        now=NOW,
    )

    assert len(results) == 1
    assert results[0].accepted is True
    assert results[0].item is not None
    assert results[0].item.topic == "Acme located_in"
    assert results[0].item.contradiction_count == 2
    assert results[0].item.source_credibility_gap == 0.7
    assert results[0].item.priority_score == 1.4
    assert results[0].item.metadata == {"finding_ids": ("finding-2", "finding-1")}


def test_investigation_queue_schema_is_additive_and_tenant_aware() -> None:
    schema = SCHEMA_PATH.read_text(encoding="utf-8")

    assert "CREATE TABLE IF NOT EXISTS investigation_queue" in schema
    assert "tenant_id TEXT NOT NULL" in schema
    assert "topic_key TEXT NOT NULL" in schema
    assert "priority_score REAL NOT NULL" in schema
    assert "CREATE INDEX IF NOT EXISTS investigation_queue_dispatch_idx" in schema
    assert "CREATE INDEX IF NOT EXISTS investigation_queue_cooldown_idx" in schema


def test_cli_investigate_next_is_safe_and_deterministic(capsys: pytest.CaptureFixture[str]) -> None:
    from triple_hybrid_rag import cli

    original_argv = sys.argv
    sys.argv = ["thr", "investigate", "--next", "--tenant", "tenant-a", "--json"]
    try:
        cli.main()
    finally:
        sys.argv = original_argv

    payload = json.loads(capsys.readouterr().out)

    assert payload == {
        "command": "investigate --next",
        "dispatch": None,
        "external_services_used": False,
        "item": None,
        "reason": "empty",
        "status": "empty",
        "tenant_id": "tenant-a",
    }


def test_topic_normalization_is_stable_for_cooldown_keys() -> None:
    assert normalize_topic_key(" Acme HQ: Location! ") == "acme_hq_location"
    assert normalize_topic_key("!!!") == "topic"

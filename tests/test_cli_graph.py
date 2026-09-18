from __future__ import annotations

import argparse
from datetime import UTC, datetime
from typing import Any

import pytest

from triple_hybrid_rag.cli_graph import (
    graph_queue_status_payload,
    graph_validate_granger_payload,
    register_graph_commands,
)


class _Tx:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class _Acquire:
    def __init__(self, connection: _FakeConnection) -> None:
        self.connection = connection

    async def __aenter__(self) -> _FakeConnection:
        return self.connection

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class _FakeConnection:
    def __init__(
        self, rows_by_tenant: dict[str, list[dict[str, Any]]], *, fail: Exception | None = None
    ):
        self.rows_by_tenant = rows_by_tenant
        self.fail = fail
        self.fetch_calls: list[tuple[str, tuple[Any, ...]]] = []
        self.execute_calls: list[tuple[str, tuple[Any, ...]]] = []

    def transaction(self) -> _Tx:
        return _Tx()

    async def execute(self, query: str, *args: Any) -> str:
        self.execute_calls.append((query, args))
        return "SELECT 1"

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        self.fetch_calls.append((query, args))
        if "FROM rag_runtime_config_overrides" in query:
            return []
        if self.fail is not None:
            raise self.fail
        tenant_id = str(args[0])
        return list(self.rows_by_tenant.get(tenant_id, []))


class _FakePool:
    def __init__(self, connection: _FakeConnection):
        self.connection = connection

    def acquire(self) -> _Acquire:
        return _Acquire(self.connection)


def _args(command: str, **overrides: Any) -> argparse.Namespace:
    values = {
        "command": command,
        "tenant": "tenant-a",
        "topic": "topic-a",
        "limit": 100,
        "json": True,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def test_register_graph_commands_preserves_existing_tenant_topic_json_options() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    register_graph_commands(subparsers)

    queue_args = parser.parse_args(["graph-queue-status", "--tenant", "tenant-a", "--json"])
    granger_args = parser.parse_args(
        ["graph-validate-granger", "--tenant", "tenant-b", "--topic", "macro", "--json"]
    )
    assert queue_args.command == "graph-queue-status"
    assert queue_args.tenant == "tenant-a"
    assert queue_args.json is True
    assert granger_args.command == "graph-validate-granger"
    assert granger_args.tenant == "tenant-b"
    assert granger_args.topic == "macro"
    assert granger_args.json is True


@pytest.mark.asyncio
async def test_graph_queue_status_reads_tenant_scoped_audit_events_after_restart() -> None:
    created_at = datetime(2026, 9, 8, 10, 0, tzinfo=UTC)
    connection = _FakeConnection(
        {
            "tenant-a": [
                {
                    "event_id": "event-a",
                    "action": "graph.write_queue.operation",
                    "created_at": created_at,
                    "metadata": {
                        "graph_write_queue": {
                            "operation_id": "op-a",
                            "tenant_id": "tenant-a",
                            "topic_id": "topic-a",
                            "entity_id": "entity-a",
                            "operation_type": "upsert_relation",
                            "status": "pending",
                            "attempts": 0,
                            "created_at": created_at.isoformat(),
                            "updated_at": created_at.isoformat(),
                        }
                    },
                }
            ],
            "tenant-b": [
                {
                    "event_id": "event-b",
                    "action": "graph.write_queue.operation",
                    "created_at": created_at,
                    "metadata": {
                        "graph_write_queue": {
                            "operation_id": "op-b",
                            "tenant_id": "tenant-b",
                            "topic_id": "topic-a",
                            "entity_id": "entity-b",
                            "operation_type": "upsert_relation",
                            "status": "failed",
                            "attempts": 1,
                            "error": "boom",
                        }
                    },
                }
            ],
        }
    )

    payload = await graph_queue_status_payload(
        _args("graph-queue-status", tenant="tenant-a"), pool=_FakePool(connection)
    )

    assert payload["status"] == "active"
    assert payload["tenant_id"] == "tenant-a"
    assert payload["queue"]["pending_count"] == 1
    assert payload["queue"]["failed_count"] == 0
    assert payload["queue"]["entries"][0]["operation_id"] == "op-a"
    assert payload["queue"]["entries"][0]["tenant_id"] == "tenant-a"
    assert connection.execute_calls == [
        ("SELECT set_config('app.tenant_id', $1, $2)", ("tenant-a", True)),
        ("SELECT set_config('app.tenant_id', $1, $2)", ("tenant-a", True)),
    ]
    audit_fetch = connection.fetch_calls[-1]
    assert audit_fetch[1][0] == "tenant-a"
    assert audit_fetch[1][-1] == 101
    assert payload["queue"]["count_scope"] == "latest_distinct_operations"
    assert payload["queue"]["limit"] == 100
    assert payload["queue"]["truncated"] is False


@pytest.mark.asyncio
async def test_graph_queue_status_coalesces_latest_operation_transition() -> None:
    pending_at = datetime(2026, 9, 8, 10, 0, tzinfo=UTC)
    completed_at = datetime(2026, 9, 8, 10, 5, tzinfo=UTC)
    connection = _FakeConnection(
        {
            "tenant-a": [
                {
                    "event_id": "completed-event",
                    "action": "graph.write_queue.operation",
                    "created_at": completed_at,
                    "metadata": {
                        "graph_write_queue": {
                            "operation_id": "op-transition",
                            "tenant_id": "tenant-a",
                            "topic_id": "topic-a",
                            "entity_id": "entity-a",
                            "operation_type": "upsert_relation",
                            "status": "completed",
                            "attempts": 1,
                            "created_at": pending_at.isoformat(),
                            "updated_at": completed_at.isoformat(),
                            "completed_at": completed_at.isoformat(),
                        }
                    },
                },
                {
                    "event_id": "pending-event",
                    "action": "graph.write_queue.operation",
                    "created_at": pending_at,
                    "metadata": {
                        "graph_write_queue": {
                            "operation_id": "op-transition",
                            "tenant_id": "tenant-a",
                            "topic_id": "topic-a",
                            "entity_id": "entity-a",
                            "operation_type": "upsert_relation",
                            "status": "pending",
                            "attempts": 0,
                            "created_at": pending_at.isoformat(),
                            "updated_at": pending_at.isoformat(),
                        }
                    },
                },
            ]
        }
    )

    payload = await graph_queue_status_payload(
        _args("graph-queue-status", tenant="tenant-a"), pool=_FakePool(connection)
    )

    assert payload["status"] == "completed"
    assert payload["queue"]["pending_count"] == 0
    assert payload["queue"]["completed_count"] == 1
    assert payload["queue"]["total_count"] == 1
    assert payload["queue"]["entries"][0]["operation_id"] == "op-transition"
    assert payload["queue"]["entries"][0]["status"] == "completed"


@pytest.mark.asyncio
async def test_graph_queue_status_missing_audit_schema_is_explicit_error() -> None:
    connection = _FakeConnection({}, fail=RuntimeError("relation rag_audit_events does not exist"))

    payload = await graph_queue_status_payload(
        _args("graph-queue-status", tenant="tenant-a"), pool=_FakePool(connection)
    )

    assert payload["status"] == "error"
    assert payload["error"]["type"] == "RuntimeError"
    assert "rag_audit_events" in payload["error"]["message"]
    assert connection.fetch_calls[-1][1][0] == "tenant-a"


@pytest.mark.asyncio
async def test_graph_validate_granger_loads_real_relation_metadata_and_calls_validator() -> None:
    row = {
        "id": "edge-1",
        "tenant_id": "tenant-a",
        "relation_type": "causes",
        "subject_entity_id": "source-entity",
        "object_entity_id": "target-entity",
        "confidence": 0.9,
        "source_name": "Source Entity",
        "target_name": "Target Entity",
        "metadata": {
            "topic_id": "topic-a",
            "source_series": [1, 2, 3, 4, 5, 6],
            "target_series": [1, 1.5, 2.5, 3.5, 5, 6],
        },
    }
    connection = _FakeConnection({"tenant-a": [row], "tenant-b": []})

    payload = await graph_validate_granger_payload(
        _args("graph-validate-granger", tenant="tenant-a", topic="topic-a"),
        pool=_FakePool(connection),
        tester=lambda _source, _target, _lag: 0.04,
    )

    assert payload["status"] == "pass"
    assert payload["edge_count"] == 1
    assert payload["series_count"] == 2
    assert payload["validated_count"] == 1
    assert payload["results"][0]["status"] == "validated"
    assert payload["results"][0]["granger_p_value"] == pytest.approx(0.04)
    assert connection.execute_calls == [
        ("SELECT set_config('app.tenant_id', $1, $2)", ("tenant-a", True))
    ]
    assert connection.fetch_calls[0][1][:2] == ("tenant-a", "topic-a")


@pytest.mark.asyncio
async def test_graph_validate_granger_missing_series_is_insufficient_data_not_pass() -> None:
    row = {
        "id": "edge-1",
        "tenant_id": "tenant-a",
        "relation_type": "causes",
        "subject_entity_id": "source-entity",
        "object_entity_id": "target-entity",
        "confidence": 0.9,
        "source_name": "Source Entity",
        "target_name": "Target Entity",
        "metadata": {"topic_id": "topic-a"},
    }
    connection = _FakeConnection({"tenant-a": [row]})

    payload = await graph_validate_granger_payload(
        _args("graph-validate-granger", tenant="tenant-a", topic="topic-a"),
        pool=_FakePool(connection),
        tester=lambda _source, _target, _lag: 0.01,
    )

    assert payload["status"] == "insufficient_data"
    assert payload["edge_count"] == 1
    assert payload["series_count"] == 0
    assert payload["results"][0]["status"] == "insufficient_data"
    assert payload["results"][0]["reason"] == "source or target time series is missing"


class _FakeGraphStore:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    async def list_nodes(self, *, tenant_id: str, limit: int, filters: dict[str, Any]) -> list[Any]:
        self.calls.append({"tenant_id": tenant_id, "limit": limit, "filters": filters})
        return []

    async def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_graph_provider_status_uses_tenant_scoped_provider_factory() -> None:
    from triple_hybrid_rag.cli_graph import graph_provider_status_payload

    store = _FakeGraphStore()
    calls: list[dict[str, Any]] = []

    async def factory(provider: str, **kwargs: Any) -> _FakeGraphStore:
        calls.append({"provider": provider, **kwargs})
        return store

    payload = await graph_provider_status_payload(
        _args("graph-provider-status", provider="networkx", tenant="tenant-a", limit=3),
        provider_factory=factory,
    )

    assert payload["status"] == "ready"
    assert payload["provider"] == "networkx"
    assert payload["external_services_used"] is False
    assert calls[0]["provider"] == "networkx"
    assert calls[0]["tenant_id"] == "tenant-a"
    assert store.calls == [{"tenant_id": "tenant-a", "limit": 3, "filters": {}}]
    assert store.closed is True


def test_register_graph_commands_exposes_new_graph_capability_commands() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    register_graph_commands(subparsers)

    provider = parser.parse_args(
        ["graph-provider-status", "--tenant", "tenant-a", "--provider", "neo4j", "--json"]
    )
    url_health = parser.parse_args(
        [
            "graph-provenance-url-health",
            "--tenant",
            "tenant-a",
            "--url",
            "https://example.test/source",
            "--allow-host",
            "example.test",
            "--json",
        ]
    )
    cascade = parser.parse_args(
        [
            "graph-cascade-reevaluate",
            "--tenant",
            "tenant-a",
            "--fact-id",
            "fact-a",
            "--event-id",
            "event-a",
            "--dependency",
            "fact-a:fact-b:supports:0.9",
        ]
    )
    decay = parser.parse_args(
        [
            "graph-temporal-decay",
            "--confidence",
            "0.8",
            "--information-type",
            "policy",
            "--fact-timestamp",
            "2026-09-01T00:00:00+00:00",
            "--reference-timestamp",
            "2026-09-08T00:00:00+00:00",
        ]
    )
    event = parser.parse_args(
        [
            "graph-event-append",
            "--tenant",
            "tenant-a",
            "--topic",
            "topic-a",
            "--fact-id",
            "fact-a",
            "--event-type",
            "FACT_ADDED",
            "--occurred-at",
            "2026-09-08T00:00:00+00:00",
            "--actor",
            "operator",
            "--source-id",
            "source-a",
            "--confidence",
            "0.7",
            "--payload-json",
            '{"subject":"A","predicate":"relates_to","object_value":"B"}',
        ]
    )

    assert provider.command == "graph-provider-status"
    assert provider.provider == "neo4j"
    assert url_health.command == "graph-provenance-url-health"
    assert url_health.allow_host == ["example.test"]
    assert cascade.command == "graph-cascade-reevaluate"
    assert cascade.dependency == ["fact-a:fact-b:supports:0.9"]
    assert decay.command == "graph-temporal-decay"
    assert event.command == "graph-event-append"


def test_graph_provenance_url_health_validates_without_network() -> None:
    from triple_hybrid_rag.cli_graph import graph_provenance_url_health_payload

    payload = graph_provenance_url_health_payload(
        _args(
            "graph-provenance-url-health",
            tenant="tenant-a",
            url=["https://example.test/source", "file:///etc/passwd"],
            allow_host=["example.test"],
        )
    )

    assert payload["external_services_used"] is False
    assert payload["status"] == "failed"
    assert payload["checked_count"] == 2
    assert payload["invalid_count"] == 1
    assert payload["reachable"] is None
    assert payload["reachability_status"] == "not_checked"
    assert payload["results"][0]["valid"] is True
    assert payload["results"][0]["reachable"] is None
    assert payload["results"][0]["reachability_status"] == "not_checked"
    assert payload["results"][1]["valid"] is False
    assert "scheme must be http or https" in payload["results"][1]["reasons"]


@pytest.mark.asyncio
async def test_graph_cascade_reevaluate_runs_real_engine_without_persistence() -> None:
    from triple_hybrid_rag.cli_graph import graph_cascade_reevaluate_payload

    payload = await graph_cascade_reevaluate_payload(
        _args(
            "graph-cascade-reevaluate",
            tenant="tenant-a",
            fact_id="fact-a",
            event_id="event-a",
            trigger="fact_updated",
            confidence=0.8,
            dependency=["fact-a:fact-b:supports:0.5", "fact-b:fact-c:depends_on:0.5"],
            max_depth=3,
            min_dependency_confidence=0.0,
            persist=False,
        )
    )

    assert payload["status"] == "pass"
    assert payload["persisted"] is False
    assert payload["record_count"] == 2
    assert [record["fact_id"] for record in payload["records"]] == ["fact-b", "fact-c"]
    assert payload["records"][0]["tenant_id"] == "tenant-a"


def test_graph_temporal_decay_applies_real_decay_policy() -> None:
    from triple_hybrid_rag.cli_graph import graph_temporal_decay_payload

    payload = graph_temporal_decay_payload(
        _args(
            "graph-temporal-decay",
            confidence=0.8,
            information_type="market_data",
            fact_timestamp="2026-09-07T00:00:00+00:00",
            reference_timestamp="2026-09-08T00:00:00+00:00",
            disabled=False,
        )
    )

    assert payload["status"] == "pass"
    assert payload["decay_factor"] == pytest.approx(0.5)
    assert payload["decayed_confidence"] == pytest.approx(0.4)


@pytest.mark.asyncio
async def test_graph_event_append_runs_in_memory_event_sourced_graph() -> None:
    from triple_hybrid_rag.cli_graph import graph_event_append_payload

    payload = await graph_event_append_payload(
        _args(
            "graph-event-append",
            tenant="tenant-a",
            topic="topic-a",
            fact_id="fact-a",
            event_type="FACT_ADDED",
            occurred_at="2026-09-08T00:00:00+00:00",
            actor="operator",
            source_id="source-a",
            confidence=0.7,
            payload_json='{"subject":"A","predicate":"relates_to","object_value":"B"}',
            metadata_json='{"review":"manual"}',
            sequence=0,
            persist=False,
        )
    )

    assert payload["status"] == "pass"
    assert payload["persisted"] is False
    assert payload["event"]["tenant_id"] == "tenant-a"
    assert payload["projection"]["fact_id"] == "fact-a"
    assert payload["projection"]["state"] == "active"

from __future__ import annotations

import asyncio
import importlib.util
import sys
from datetime import datetime
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "database" / "schema.sql"
NOW = datetime(2026, 5, 15, 12, 0, 0)


def _load_write_queue_module() -> ModuleType:
    module_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "triple_hybrid_rag"
        / "graph"
        / "write_queue.py"
    )
    spec = importlib.util.spec_from_file_location(
        "triple_hybrid_rag.graph.write_queue", module_path
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


write_queue = _load_write_queue_module()
GraphWriteOperation = cast(Any, write_queue).GraphWriteOperation
GraphWriteQueueError = cast(Any, write_queue).GraphWriteQueueError
GraphWriteStatus = cast(Any, write_queue).GraphWriteStatus
InMemoryGraphWriteQueue = cast(Any, write_queue).InMemoryGraphWriteQueue


def _operation(
    entity_id: str,
    *,
    topic_id: str = "topic-a",
    operation_type: str = "upsert_entity",
    created_at: datetime = NOW,
) -> Any:
    return GraphWriteOperation(
        tenant_id="tenant-a",
        topic_id=topic_id,
        entity_id=entity_id,
        operation_type=operation_type,
        payload={"entity_id": entity_id},
        metadata={"source": "unit-test"},
        created_at=created_at,
    )


def test_mutation_operations_are_sql_shaped_and_tenant_scoped() -> None:
    operation = _operation("entity-1")

    record = operation.to_record()

    assert record["tenant_id"] == "tenant-a"
    assert record["topic_id"] == "topic-a"
    assert record["entity_id"] == "entity-1"
    assert record["scope_key"] == "tenant-a:topic-a:entity-1"
    assert record["operation_type"] == "upsert_entity"
    assert record["payload"] == {"entity_id": "entity-1"}
    assert operation.operation_id


@pytest.mark.asyncio
async def test_serialized_per_entity_same_scope_mutations_do_not_overlap() -> None:
    queue = InMemoryGraphWriteQueue()
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    overlap_detected = False
    running = 0

    async def handler(operation: Any) -> str:
        nonlocal overlap_detected, running
        running += 1
        if running > 1:
            overlap_detected = True
        if operation.payload["seq"] == 1:
            first_started.set()
            await release_first.wait()
        running -= 1
        return str(operation.payload["seq"])

    first = GraphWriteOperation(
        tenant_id="tenant-a",
        topic_id="topic-a",
        entity_id="entity-1",
        operation_type="update_fact",
        payload={"seq": 1},
        created_at=NOW,
    )
    second = GraphWriteOperation(
        tenant_id="tenant-a",
        topic_id="topic-a",
        entity_id="entity-1",
        operation_type="update_fact",
        payload={"seq": 2},
        created_at=NOW.replace(second=1),
    )

    first_task = asyncio.create_task(queue.execute(first, handler))
    await first_started.wait()
    second_task = asyncio.create_task(queue.execute(second, handler))
    await asyncio.sleep(0)

    state = queue.status()
    assert state.running_count == 1
    assert state.pending_count == 1
    assert state.active_scopes == ("tenant-a:topic-a:entity-1",)
    assert overlap_detected is False

    release_first.set()
    results = await asyncio.gather(first_task, second_task)

    assert [result.result for result in results] == ["1", "2"]
    assert overlap_detected is False
    assert queue.status().completed_count == 2


@pytest.mark.asyncio
async def test_independent_entity_scopes_can_run_concurrently() -> None:
    queue = InMemoryGraphWriteQueue()
    both_running = asyncio.Event()
    release = asyncio.Event()
    running_scopes: set[str] = set()

    async def handler(operation: Any) -> str:
        running_scopes.add(operation.scope.label)
        if len(running_scopes) == 2:
            both_running.set()
        await release.wait()
        running_scopes.remove(operation.scope.label)
        return str(operation.entity_id)

    first_task = asyncio.create_task(queue.execute(_operation("entity-1"), handler))
    second_task = asyncio.create_task(queue.execute(_operation("entity-2"), handler))

    await asyncio.wait_for(both_running.wait(), timeout=1.0)
    state = queue.status()

    assert state.running_count == 2
    assert state.active_scopes == (
        "tenant-a:topic-a:entity-1",
        "tenant-a:topic-a:entity-2",
    )

    release.set()
    results = await asyncio.gather(first_task, second_task)

    assert sorted(result.result for result in results) == ["entity-1", "entity-2"]
    assert queue.status().completed_count == 2


@pytest.mark.asyncio
async def test_unscoped_mutation_requests_fail_closed_before_execution() -> None:
    queue = InMemoryGraphWriteQueue()
    executed = False

    async def handler(operation: Any) -> None:
        nonlocal executed
        executed = True

    with pytest.raises(GraphWriteQueueError, match="tenant_id is required"):
        await queue.execute(
            GraphWriteOperation(
                tenant_id=" ",
                topic_id="topic-a",
                entity_id="entity-1",
                operation_type="upsert_entity",
            ),
            handler,
        )

    assert executed is False
    assert queue.status().total_count == 0


@pytest.mark.asyncio
async def test_failed_mutations_are_recorded_without_blocking_later_scope_writes() -> None:
    queue = InMemoryGraphWriteQueue()

    async def failing_handler(operation: Any) -> None:
        raise RuntimeError(f"boom {operation.entity_id}")

    async def passing_handler(operation: Any) -> str:
        return str(operation.entity_id)

    failed = await queue.execute(_operation("entity-1"), failing_handler)
    passed = await queue.execute(_operation("entity-2"), passing_handler)

    state = queue.status()
    failed_entry = state.entries[0]

    assert failed.accepted is False
    assert failed.reason == "failed"
    assert failed_entry.status == GraphWriteStatus.FAILED
    assert "RuntimeError: boom entity-1" == failed_entry.error
    assert passed.result == "entity-2"
    assert state.failed_count == 1
    assert state.completed_count == 1


def test_status_introspection_is_deterministic_for_empty_no_infra_queue() -> None:
    queue = InMemoryGraphWriteQueue()

    assert queue.status().to_record() == {
        "enabled": True,
        "pending_count": 0,
        "running_count": 0,
        "completed_count": 0,
        "failed_count": 0,
        "total_count": 0,
        "count_scope": "latest_distinct_operations",
        "limit": None,
        "truncated": False,
        "active_scopes": (),
        "entries": [],
    }


class _NoopAsyncContext:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class _AcquireConnection:
    def __init__(self, connection: object) -> None:
        self.connection = connection

    async def __aenter__(self) -> object:
        return self.connection

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class _SingleConnectionPool:
    def __init__(self, connection: object) -> None:
        self.connection = connection

    def acquire(self) -> _AcquireConnection:
        return _AcquireConnection(self.connection)


def test_graph_write_queue_persistence_is_versioned_tenant_safe_v14_schema() -> None:
    schema = SCHEMA_PATH.read_text(encoding="utf-8")
    migration = (SCHEMA_PATH.parent / "migrations" / "V014__graph_write_queue.sql").read_text(
        encoding="utf-8"
    )

    for sql in (schema, migration):
        assert "CREATE TABLE IF NOT EXISTS graph_write_queue" in sql
        assert "tenant_id TEXT NOT NULL REFERENCES rag_tenants(id) ON DELETE CASCADE" in sql
        assert "payload JSONB NOT NULL" in sql
        assert "payload_hash TEXT NOT NULL" in sql
        assert "fencing_version BIGINT NOT NULL DEFAULT 0" in sql
        assert "ALTER TABLE graph_write_queue ENABLE ROW LEVEL SECURITY" in sql
        assert "ALTER TABLE graph_write_queue FORCE ROW LEVEL SECURITY" in sql
        assert "CREATE POLICY tenant_isolation ON graph_write_queue" in sql
        normalized_sql = sql.replace(" ", "")
        assert "current_setting('app.tenant_id',true)" in normalized_sql
        assert (
            "GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE graph_write_queue TO thr_runtime" in sql
        )
        assert (
            "GRANT USAGE, SELECT ON SEQUENCE graph_write_queue_sequence_id_seq TO thr_runtime"
            in sql
        )
        assert "GRANT SELECT ON TABLE rag_schema_migrations TO thr_runtime" in sql

    assert "graph_write_queue_claim_idx" in schema
    assert "graph_write_queue_scope_idx" in schema
    assert "graph_write_queue_status_idx" in schema
    assert "V014__graph_write_queue.sql" in schema


@pytest.mark.asyncio
async def test_cli_graph_queue_status_is_safe_and_deterministic() -> None:
    from triple_hybrid_rag.cli_graph import graph_queue_status_payload

    class EmptyConnection:
        def transaction(self) -> Any:
            return _NoopAsyncContext()

        async def execute(self, _query: str, *_args: Any) -> str:
            return "SELECT 1"

        async def fetch(self, _query: str, *_args: Any) -> list[dict[str, Any]]:
            return []

    payload = await graph_queue_status_payload(
        SimpleNamespace(command="graph-queue-status", tenant="tenant-a", limit=100, json=True),
        pool=_SingleConnectionPool(EmptyConnection()),
    )

    assert payload == {
        "command": "graph-queue-status",
        "external_services_used": False,
        "tenant_id": "tenant-a",
        "status": "empty",
        "queue": {
            "enabled": True,
            "pending_count": 0,
            "running_count": 0,
            "completed_count": 0,
            "failed_count": 0,
            "total_count": 0,
            "count_scope": "latest_distinct_operations",
            "limit": 100,
            "truncated": False,
            "active_scopes": (),
            "entries": [],
        },
    }

from __future__ import annotations

import asyncio
import copy
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from triple_hybrid_rag.graph.durable_queue import (
    GraphWriteClaim,
    PostgresGraphWriteQueue,
    operation_payload_hash,
)
from triple_hybrid_rag.graph.write_queue import (
    GraphWriteOperation,
    GraphWriteQueueEntry,
    GraphWriteQueueError,
    GraphWriteStatus,
)


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 9, 11, 20, 30, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


class FakeRawPool:
    def __init__(self, clock: Clock) -> None:
        self.clock = clock
        self.rows: dict[tuple[str, str], dict[str, Any]] = {}
        self.next_sequence = 1
        self.effects: list[tuple[str, str, str]] = []
        self.advisory_locks: list[int] = []
        self.tenant_contexts: list[str] = []

    @asynccontextmanager
    async def acquire(self):
        conn = FakeConnection(self)
        yield conn


class FakeTransaction:
    def __init__(self, conn: FakeConnection) -> None:
        self.conn = conn

    async def __aenter__(self):
        self.conn.begin()
        return self

    async def __aexit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.conn.commit()
        else:
            self.conn.rollback()
        return False


class FakeConnection:
    def __init__(self, pool: FakeRawPool) -> None:
        self.pool = pool
        self._snapshot: dict[tuple[str, str], dict[str, Any]] | None = None
        self._effects_snapshot: list[tuple[str, str, str]] | None = None
        self.tenant_id: str | None = None

    def transaction(self) -> FakeTransaction:
        return FakeTransaction(self)

    def begin(self) -> None:
        self._snapshot = copy.deepcopy(self.pool.rows)
        self._effects_snapshot = list(self.pool.effects)

    def commit(self) -> None:
        self._snapshot = None
        self._effects_snapshot = None

    def rollback(self) -> None:
        assert self._snapshot is not None
        self.pool.rows = self._snapshot
        self.pool.effects = self._effects_snapshot or []
        self._snapshot = None
        self._effects_snapshot = None

    async def execute(self, query: str, *args):
        normalized = " ".join(query.lower().split())
        if "set_config('app.tenant_id'" in normalized or "set_config($1" in normalized:
            tenant = args[0] if "set_config('app.tenant_id'" in normalized else args[1]
            self.tenant_id = tenant
            self.pool.tenant_contexts.append(tenant)
            return "SELECT 1"
        if "pg_advisory_xact_lock" in normalized:
            self.pool.advisory_locks.append(args[0])
            return "SELECT 1"
        if "content database role" in normalized or "has_table_privilege" in normalized:
            return False
        return "OK"

    async def fetchval(self, query: str, *args):
        normalized = " ".join(query.lower().split())
        if "content database role" in normalized or "has_table_privilege" in normalized:
            return False
        if "clock_timestamp()" in normalized:
            return self.pool.clock()
        if "select result from graph_write_queue" in normalized:
            assert normalized.count("where tenant_id = $1 and operation_id = $2") == 1
            row = self.pool.rows.get((args[0], args[1]))
            return None if row is None else row.get("result")
        raise AssertionError(f"unexpected fetchval: {query}")

    async def fetch(self, query: str, *args):
        normalized = " ".join(query.lower().split())
        if "from graph_write_queue" in normalized and "order by updated_at" in normalized:
            tenant, limit = args
            rows = [
                copy.deepcopy(row) for row in self.pool.rows.values() if row["tenant_id"] == tenant
            ]
            rows.sort(key=lambda row: (row["updated_at"], row["sequence_id"]), reverse=True)
            return rows[:limit]
        raise AssertionError(f"unexpected fetch: {query}")

    async def fetchrow(self, query: str, *args):
        normalized = " ".join(query.lower().split())
        if (
            "select * from graph_write_queue" in normalized
            and "where tenant_id = $1 and operation_id = $2" in normalized
            and "for update" not in normalized
        ):
            return copy.deepcopy(self.pool.rows.get((args[0], args[1])))
        if "insert into graph_write_queue" in normalized:
            return self._insert(*args)
        if "with candidate as" in normalized:
            return self._claim(*args)
        if "select * from graph_write_queue" in normalized and "for update" in normalized:
            return copy.deepcopy(self.pool.rows.get((args[0], args[1])))
        if "update graph_write_queue" in normalized and "status = 'completed'" in normalized:
            return self._complete(*args)
        if "update graph_write_queue" in normalized and "set status = 'pending'" in normalized:
            return self._retry(*args)
        if "update graph_write_queue" in normalized and "set status = 'failed'" in normalized:
            return self._fail(*args)
        if "count(*) filter" in normalized:
            tenant = args[0]
            rows = [row for row in self.pool.rows.values() if row["tenant_id"] == tenant]
            return {
                "pending_count": sum(row["status"] == "pending" for row in rows),
                "running_count": sum(row["status"] == "running" for row in rows),
                "completed_count": sum(row["status"] == "completed" for row in rows),
                "failed_count": sum(row["status"] == "failed" for row in rows),
            }
        raise AssertionError(f"unexpected fetchrow: {query}")

    def _insert(
        self,
        tenant_id,
        operation_id,
        topic_id,
        entity_id,
        scope_key,
        operation_type,
        payload,
        metadata,
        payload_hash,
        created_at,
    ):
        key = (tenant_id, operation_id)
        if key in self.pool.rows:
            return None
        now = self.pool.clock()
        row = {
            "tenant_id": tenant_id,
            "operation_id": operation_id,
            "sequence_id": self.pool.next_sequence,
            "topic_id": topic_id,
            "entity_id": entity_id,
            "scope_key": scope_key,
            "operation_type": operation_type,
            "payload": payload,
            "metadata": metadata,
            "payload_hash": payload_hash,
            "status": "pending",
            "attempts": 0,
            "owner_id": None,
            "fencing_version": 0,
            "lease_expires_at": None,
            "result": None,
            "error": None,
            "started_at": None,
            "completed_at": None,
            "created_at": created_at or now,
            "updated_at": now,
        }
        self.pool.next_sequence += 1
        self.pool.rows[key] = row
        return copy.deepcopy(row)

    def _claim(self, tenant_id, now, owner_id, lease_expires_at, operation_id=None):
        candidates = []
        for row in self.pool.rows.values():
            if row["tenant_id"] != tenant_id:
                continue
            if operation_id is not None and row["operation_id"] != operation_id:
                continue
            if not (
                row["status"] == "pending"
                or (row["status"] == "running" and row["lease_expires_at"] <= now)
            ):
                continue
            blocked = any(
                other["tenant_id"] == row["tenant_id"]
                and other["scope_key"] == row["scope_key"]
                and other["sequence_id"] < row["sequence_id"]
                and other["status"] in {"pending", "running", "failed"}
                for other in self.pool.rows.values()
            )
            if not blocked:
                candidates.append(row)
        candidates.sort(key=lambda row: row["sequence_id"])
        if not candidates:
            return None
        row = candidates[0]
        row.update(
            status="running",
            owner_id=owner_id,
            attempts=row["attempts"] + 1,
            fencing_version=row["fencing_version"] + 1,
            lease_expires_at=lease_expires_at,
            started_at=row["started_at"] or now,
            updated_at=now,
            error=None,
        )
        return copy.deepcopy(row)

    def _complete(
        self, tenant_id, operation_id, owner_id, completed_at, result_json, fencing_version
    ):
        row = self.pool.rows.get((tenant_id, operation_id))
        if row is None:
            return None
        if not (
            row["owner_id"] == owner_id
            and row["fencing_version"] == fencing_version
            and row["status"] == "running"
            and row["lease_expires_at"] > completed_at
        ):
            return None
        row.update(
            status="completed",
            result=result_json,
            error=None,
            completed_at=completed_at,
            updated_at=completed_at,
        )
        return copy.deepcopy(row)

    def _fail(self, tenant_id, operation_id, owner_id, error, completed_at, fencing_version):
        row = self.pool.rows.get((tenant_id, operation_id))
        if (
            row
            and row["owner_id"] == owner_id
            and row["fencing_version"] == fencing_version
            and row["status"] == "running"
        ):
            row.update(
                status="failed", error=error, completed_at=completed_at, updated_at=completed_at
            )
            return copy.deepcopy(row)
        return None

    def _retry(self, tenant_id, operation_id, now):
        row = self.pool.rows.get((tenant_id, operation_id))
        if row and row["status"] == "failed":
            row.update(
                status="pending", owner_id=None, lease_expires_at=None, error=None, updated_at=now
            )
            return copy.deepcopy(row)
        return None


def op(
    operation_id="op-1",
    tenant_id="tenant-a",
    topic="topic",
    entity="entity",
    payload=None,
    metadata=None,
):
    return GraphWriteOperation(
        tenant_id=tenant_id,
        topic_id=topic,
        entity_id=entity,
        operation_type="upsert_relation",
        payload=payload or {"value": "a"},
        metadata=metadata or {"source": "unit"},
        operation_id=operation_id,
        created_at=datetime(2026, 9, 11, 1, tzinfo=UTC),
    )


@pytest.fixture
def queue_env():
    clock = Clock()
    raw = FakeRawPool(clock)
    queue = PostgresGraphWriteQueue(raw, lease_seconds=10, poll_interval_seconds=0.001, clock=clock)
    return queue, raw, clock


@pytest.mark.asyncio
async def test_enqueue_exact_replay_conflict_and_cross_tenant_independence(queue_env):
    queue, raw, _ = queue_env
    first = op(operation_id="same")
    created = await queue.enqueue(first)
    replay = await queue.enqueue(op(operation_id="same"))
    assert replay.operation_id == created.operation_id
    assert replay.attempts == 0
    with pytest.raises(GraphWriteQueueError, match="payload conflict"):
        await queue.enqueue(op(operation_id="same", payload={"value": "different"}))
    other_tenant = await queue.enqueue(op(operation_id="same", tenant_id="tenant-b"))
    assert other_tenant.operation.tenant_id == "tenant-b"
    assert set(raw.rows) == {("tenant-a", "same"), ("tenant-b", "same")}
    assert operation_payload_hash(first) == operation_payload_hash(op(operation_id="same"))
    assert operation_payload_hash(first) != operation_payload_hash(
        op(operation_id="same", payload={"value": "different"})
    )


@pytest.mark.asyncio
async def test_hash_excludes_created_at_and_rejects_invalid_json(queue_env):
    queue, _, _ = queue_env
    first = op(operation_id="stable", payload={"number": 1})
    second = GraphWriteOperation(
        tenant_id="tenant-a",
        topic_id="topic",
        entity_id="entity",
        operation_type="upsert_relation",
        payload={"number": 1},
        metadata={"source": "unit"},
        operation_id="stable",
        created_at=datetime(2030, 1, 1, tzinfo=UTC),
    )
    assert operation_payload_hash(first) == operation_payload_hash(second)
    assert operation_payload_hash(
        op(operation_id="scope-a", topic="a:b", entity="c")
    ) != operation_payload_hash(op(operation_id="scope-a", topic="a", entity="b:c"))
    with pytest.raises(GraphWriteQueueError, match="non-finite"):
        await queue.enqueue(op(operation_id="nan", payload={"bad": float("nan")}))
    with pytest.raises(GraphWriteQueueError, match="JSON primitive"):
        await queue.enqueue(op(operation_id="object", metadata={"bad": object()}))
    with pytest.raises(GraphWriteQueueError, match="object keys must be strings"):
        await queue.enqueue(op(operation_id="key", payload={1: "ambiguous"}))


@pytest.mark.asyncio
async def test_claim_commits_fence_and_prevents_same_scope_overtaking(queue_env):
    queue, _, _ = queue_env
    await queue.enqueue(op(operation_id="first", entity="same"))
    await queue.enqueue(op(operation_id="second", entity="same"))
    await queue.enqueue(op(operation_id="third", entity="other"))
    claim1 = await queue.claim("tenant-a", owner_id="worker-a")
    claim2 = await queue.claim("tenant-a", owner_id="worker-b")
    assert claim1 is not None and claim1.operation_id == "first"
    assert claim1.fencing_version == 1
    assert claim2 is not None and claim2.operation_id == "third"
    claim3 = await queue.claim("tenant-a", owner_id="worker-c")
    assert claim3 is None


@pytest.mark.asyncio
async def test_apply_uses_authoritative_row_advisory_lock_and_replays_result(queue_env):
    queue, raw, _ = queue_env
    await queue.enqueue(op(operation_id="apply", topic="top:ic", entity="ent:ity"))
    assert raw.rows[("tenant-a", "apply")]["scope_key"] == '["tenant-a","top:ic","ent:ity"]'
    claim = await queue.claim("tenant-a", owner_id="worker")
    assert claim is not None
    forged_entry = GraphWriteQueueEntry(
        operation=op(operation_id="apply", topic="evil", entity="forged"),
        status=claim.entry.status,
        attempts=claim.entry.attempts,
        created_at=claim.entry.created_at,
        updated_at=claim.entry.updated_at,
        started_at=claim.entry.started_at,
        completed_at=claim.entry.completed_at,
        owner_id=claim.entry.owner_id,
        error=claim.entry.error,
    )
    forged_claim = GraphWriteClaim(
        entry=forged_entry,
        owner_id=claim.owner_id,
        fencing_version=claim.fencing_version,
        lease_expires_at=claim.lease_expires_at,
    )
    calls = 0

    async def handler(operation, conn):
        nonlocal calls
        calls += 1
        raw.effects.append((operation.tenant_id, operation.operation_id, operation.entity_id))
        return {
            "ok": True,
            "operation_id": operation.operation_id,
            "entity_id": operation.entity_id,
        }

    result = await queue.apply(forged_claim, handler)
    assert result.entry.status is GraphWriteStatus.COMPLETED
    assert result.result == {"ok": True, "operation_id": "apply", "entity_id": "ent:ity"}
    assert raw.effects == [("tenant-a", "apply", "ent:ity")]
    assert raw.advisory_locks
    replay = await queue.execute(
        op(operation_id="apply", topic="top:ic", entity="ent:ity"), handler
    )
    assert replay.reason == "replayed"
    assert replay.result == result.result
    assert calls == 1
    assert raw.effects == [("tenant-a", "apply", "ent:ity")]


@pytest.mark.asyncio
async def test_execute_replays_json_null_without_converting_to_object(queue_env):
    queue, raw, _ = queue_env
    calls = 0

    async def handler(operation, conn):
        nonlocal calls
        calls += 1
        raw.effects.append((operation.tenant_id, operation.operation_id, "none-result"))
        return None

    first = await queue.execute(op(operation_id="none-result"), handler)
    second = await queue.execute(op(operation_id="none-result"), handler)
    assert first.result is None
    assert second.result is None
    assert second.reason == "replayed"
    assert calls == 1
    assert raw.rows[("tenant-a", "none-result")]["result"] == "null"


@pytest.mark.asyncio
async def test_stale_claim_never_invokes_handler_or_blocks_recovery(queue_env):
    queue, raw, clock = queue_env
    await queue.enqueue(op(operation_id="stale"))
    claim = await queue.claim("tenant-a", owner_id="old")
    assert claim is not None
    clock.advance(20)
    called = False

    async def handler(operation, conn):
        nonlocal called
        called = True

    result = await queue.apply(claim, handler)
    assert called is False
    assert result.accepted is False
    assert result.reason == "stale_claim"
    stored = await queue.get("tenant-a", "stale")
    assert stored is not None
    assert stored.status is GraphWriteStatus.RUNNING
    assert stored.error is None
    assert raw.effects == []
    reclaimed = await queue.claim("tenant-a", owner_id="new-owner")
    assert reclaimed is not None
    assert reclaimed.operation_id == "stale"
    assert reclaimed.fencing_version == 2


@pytest.mark.asyncio
async def test_execute_failed_operation_returns_promptly_without_handler(queue_env):
    queue, raw, _ = queue_env
    await queue.enqueue(op(operation_id="failed-fast"))
    claim = await queue.claim("tenant-a", owner_id="worker")
    assert claim is not None

    async def failing(operation, conn):
        raise RuntimeError("boom")

    failed = await queue.apply(claim, failing)
    assert failed.entry.status is GraphWriteStatus.FAILED
    called = False

    async def handler(operation, conn):
        nonlocal called
        called = True

    replay = await queue.execute(op(operation_id="failed-fast"), handler, deadline_seconds=1)
    assert replay.accepted is False
    assert replay.reason == "failed"
    assert called is False
    assert raw.rows[("tenant-a", "failed-fast")]["attempts"] == 1


@pytest.mark.asyncio
async def test_failed_earlier_same_scope_blocks_successor_until_successful_retry(queue_env):
    queue, raw, _ = queue_env
    await queue.enqueue(op(operation_id="a-fails", entity="same"))
    await queue.enqueue(op(operation_id="b-waits", entity="same"))
    await queue.enqueue(op(operation_id="c-other", entity="other"))

    first_claim = await queue.claim("tenant-a", owner_id="worker-a")
    assert first_claim is not None and first_claim.operation_id == "a-fails"

    async def failing(operation, conn):
        raw.effects.append((operation.tenant_id, operation.operation_id, "rolled-back"))
        raise RuntimeError("boom")

    failed = await queue.apply(first_claim, failing)
    assert failed.entry.status is GraphWriteStatus.FAILED
    assert raw.effects == []

    unrelated = await queue.claim("tenant-a", owner_id="worker-b")
    assert unrelated is not None and unrelated.operation_id == "c-other"
    blocked_same_scope = await queue.claim("tenant-a", owner_id="worker-c", operation_id="b-waits")
    assert blocked_same_scope is None

    retried = await queue.retry_failed("tenant-a", "a-fails")
    assert retried.status is GraphWriteStatus.PENDING

    async def passing(operation, conn):
        raw.effects.append((operation.tenant_id, operation.operation_id, "committed"))
        return {"ok": operation.operation_id}

    completed_a = await queue.execute(op(operation_id="a-fails", entity="same"), passing)
    assert completed_a.entry.status is GraphWriteStatus.COMPLETED
    assert completed_a.result == {"ok": "a-fails"}

    successor = await queue.claim("tenant-a", owner_id="worker-d", operation_id="b-waits")
    assert successor is not None and successor.operation_id == "b-waits"
    assert raw.effects == [("tenant-a", "a-fails", "committed")]


@pytest.mark.asyncio
async def test_handler_failure_rolls_back_effects_then_retry_succeeds(queue_env):
    queue, raw, _ = queue_env
    await queue.enqueue(op(operation_id="retry"))
    claim = await queue.claim("tenant-a", owner_id="worker")
    assert claim is not None

    async def failing(operation, conn):
        raw.effects.append((operation.tenant_id, operation.operation_id, "partial"))
        raise RuntimeError("secret db detail")

    failed = await queue.apply(claim, failing)
    assert failed.entry.status is GraphWriteStatus.FAILED
    assert failed.entry.error == "graph_write_RuntimeError"
    assert raw.effects == []
    pending = await queue.retry_failed("tenant-a", "retry")
    assert pending.status is GraphWriteStatus.PENDING

    async def passing(operation, conn):
        raw.effects.append((operation.tenant_id, operation.operation_id, "committed"))
        return ["ok"]

    completed = await queue.execute(op(operation_id="retry"), passing)
    assert completed.entry.status is GraphWriteStatus.COMPLETED
    assert completed.result == ["ok"]
    assert raw.effects == [("tenant-a", "retry", "committed")]


@pytest.mark.asyncio
async def test_cancelled_apply_leaves_recoverable_running_lease(queue_env):
    queue, raw, _ = queue_env
    await queue.enqueue(op(operation_id="cancel"))
    claim = await queue.claim("tenant-a", owner_id="worker")
    assert claim is not None

    async def cancelling(operation, conn):
        raw.effects.append((operation.tenant_id, operation.operation_id, "partial"))
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await queue.apply(claim, cancelling)
    stored = await queue.get("tenant-a", "cancel")
    assert stored is not None
    assert stored.status is GraphWriteStatus.RUNNING
    assert stored.error is None
    assert raw.effects == []


@pytest.mark.asyncio
async def test_expired_lease_can_be_reclaimed_without_overtaking(queue_env):
    queue, _, clock = queue_env
    await queue.enqueue(op(operation_id="first", entity="scope"))
    await queue.enqueue(op(operation_id="second", entity="scope"))
    claim1 = await queue.claim("tenant-a", owner_id="worker-a")
    assert claim1 is not None and claim1.operation_id == "first"
    clock.advance(20)
    claim2 = await queue.claim("tenant-a", owner_id="worker-b")
    assert claim2 is not None
    assert claim2.operation_id == "first"
    assert claim2.fencing_version == 2


@pytest.mark.asyncio
async def test_status_counts_all_rows_and_marks_truncation(queue_env):
    queue, _, _ = queue_env
    await queue.enqueue(op(operation_id="a"))
    await queue.enqueue(op(operation_id="b", entity="b"))
    claim = await queue.claim("tenant-a", owner_id="worker")
    assert claim is not None
    state = await queue.status("tenant-a", limit=1)
    assert state.total_count == 1
    assert state.pending_count == 1
    assert state.running_count == 0
    assert state.completed_count == 0
    assert state.failed_count == 0
    assert state.truncated is True
    assert state.count_scope == "latest_limited_rows"


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_limit", [0, -1, True, 1.5, "1"])
async def test_status_rejects_non_plain_positive_integer_limit_before_sql(queue_env, bad_limit):
    queue, raw, _ = queue_env
    await queue.enqueue(op(operation_id="status-valid-row"))
    raw.tenant_contexts.clear()

    with pytest.raises(GraphWriteQueueError, match="limit must be a positive integer"):
        await queue.status("tenant-a", limit=bad_limit)

    assert raw.tenant_contexts == []


@pytest.mark.asyncio
async def test_execute_targeted_claim_does_not_orphan_other_operation(queue_env):
    queue, _, _ = queue_env
    await queue.enqueue(op(operation_id="earlier", entity="same"))
    later = op(operation_id="later", entity="same")
    await queue.enqueue(later)

    async def handler(operation, conn):
        return {"unexpected": operation.operation_id}

    with pytest.raises(GraphWriteQueueError, match="timed out"):
        await queue.execute(later, handler, deadline_seconds=0.001)
    earlier = await queue.get("tenant-a", "earlier")
    later_entry = await queue.get("tenant-a", "later")
    assert earlier is not None and earlier.status is GraphWriteStatus.PENDING
    assert later_entry is not None and later_entry.status is GraphWriteStatus.PENDING


@pytest.mark.asyncio
async def test_timing_validation_happens_before_enqueue(queue_env):
    queue, raw, _ = queue_env
    with pytest.raises(GraphWriteQueueError, match="deadline_seconds"):
        await queue.execute(
            op(operation_id="bad-deadline"), lambda operation, conn: {}, deadline_seconds=False
        )
    assert ("tenant-a", "bad-deadline") not in raw.rows
    with pytest.raises(GraphWriteQueueError, match="lease_seconds"):
        await queue.claim("tenant-a", owner_id="worker", lease_seconds=float("inf"))
    with pytest.raises(GraphWriteQueueError, match="poll_interval_seconds"):
        PostgresGraphWriteQueue(raw, poll_interval_seconds=0)
    with pytest.raises(GraphWriteQueueError, match="lease_seconds"):
        PostgresGraphWriteQueue(raw, lease_seconds=True)


@pytest.mark.asyncio
async def test_default_naive_operation_timestamp_normalizes_to_aware_utc(queue_env):
    queue, raw, _ = queue_env
    default_operation = GraphWriteOperation(
        tenant_id="tenant-a",
        topic_id="topic",
        entity_id="entity",
        operation_type="upsert_relation",
        payload={},
        metadata={},
        operation_id="naive-created",
    )
    assert default_operation.created_at is not None
    assert default_operation.created_at.tzinfo is None
    await queue.enqueue(default_operation)
    stored = raw.rows[("tenant-a", "naive-created")]["created_at"]
    assert stored.tzinfo is UTC


@pytest.mark.asyncio
async def test_default_queue_uses_database_clock_for_claim_and_completion():
    clock = Clock()
    raw = FakeRawPool(clock)
    queue = PostgresGraphWriteQueue(raw, lease_seconds=5, poll_interval_seconds=0.001)
    await queue.enqueue(op(operation_id="db-clock"))
    claim = await queue.claim("tenant-a", owner_id="worker")
    assert claim is not None
    assert claim.lease_expires_at == clock.now + timedelta(seconds=5)
    clock.advance(1)

    async def handler(operation, conn):
        return {"ok": True}

    completed = await queue.apply(claim, handler)
    assert completed.entry.completed_at == clock.now


@pytest.mark.asyncio
async def test_disabled_queue_fails_explicitly(queue_env):
    _, raw, clock = queue_env
    queue = PostgresGraphWriteQueue(raw, enabled=False, clock=clock)
    with pytest.raises(GraphWriteQueueError, match="disabled"):
        await queue.enqueue(op())

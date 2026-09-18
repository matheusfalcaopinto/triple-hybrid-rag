"""PostgreSQL-backed durable graph write queue."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import math
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, cast

from triple_hybrid_rag.graph.write_queue import (
    GraphWriteOperation,
    GraphWriteQueueEntry,
    GraphWriteQueueError,
    GraphWriteQueueState,
    GraphWriteResult,
    GraphWriteStatus,
)
from triple_hybrid_rag.tenant import TenantScopedPool, assert_tenant_scope

GraphWriteSQLHandler = Callable[[GraphWriteOperation, Any], Awaitable[object] | object]


@dataclass(frozen=True)
class GraphWriteClaim:
    """Committed lease claim for one durable graph write."""

    entry: GraphWriteQueueEntry
    owner_id: str
    fencing_version: int
    lease_expires_at: datetime

    @property
    def operation_id(self) -> str:
        return self.entry.operation_id

    @property
    def tenant_id(self) -> str:
        return self.entry.operation.tenant_id


class PostgresGraphWriteQueue:
    """Durable tenant-isolated queue for serialized graph SQL writes.

    Callers pass an explicit asyncpg-compatible pool or ``TenantScopedPool``.
    All content access is routed through ``TenantScopedPool`` so the table RLS
    policy remains authoritative.
    """

    def __init__(
        self,
        pool: Any,
        *,
        enabled: bool = True,
        lease_seconds: float = 30.0,
        poll_interval_seconds: float = 0.05,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if pool is None:
            raise GraphWriteQueueError("durable graph write queue requires a PostgreSQL pool")
        _validate_positive_seconds(lease_seconds, "lease_seconds")
        _validate_positive_seconds(poll_interval_seconds, "poll_interval_seconds")
        self.pool = pool if isinstance(pool, TenantScopedPool) else TenantScopedPool(pool)
        self.enabled = enabled
        self.lease_seconds = lease_seconds
        self.poll_interval_seconds = poll_interval_seconds
        self._clock = clock

    async def enqueue(self, operation: GraphWriteOperation) -> GraphWriteQueueEntry:
        """Persist a pending operation or replay an exact existing operation."""

        self._ensure_enabled()
        _validate_operation(operation)
        payload_json = _canonical_json(operation.payload, field_name="payload")
        metadata_json = _canonical_json(operation.metadata, field_name="metadata")
        payload_hash = operation_payload_hash(operation)
        async with self._tenant_pool(operation.tenant_id).acquire() as conn:
            # Allocate sequence IDs in commit order within a scope. Otherwise a
            # later committed enqueue can be claimed while its predecessor is
            # still invisible to the claim transaction.
            await conn.execute(
                "SELECT pg_advisory_xact_lock($1::bigint)",
                _advisory_lock_key(operation.tenant_id, operation.topic_id, operation.entity_id),
            )
            existing = await conn.fetchrow(
                """
                SELECT * FROM graph_write_queue
                WHERE tenant_id = $1 AND operation_id = $2
                """,
                operation.tenant_id,
                operation.operation_id,
            )
            if existing is not None:
                if _row_value(existing, "payload_hash") != payload_hash:
                    raise GraphWriteQueueError("graph write operation_id payload conflict")
                return _entry_from_row(existing)
            row = await conn.fetchrow(
                """
                INSERT INTO graph_write_queue (
                    tenant_id, operation_id, topic_id, entity_id, scope_key,
                    operation_type, payload, metadata, payload_hash, status,
                    attempts, created_at, updated_at
                ) VALUES (
                    $1, $2, $3, $4, $5, $6, $7::jsonb, $8::jsonb, $9,
                    'pending', 0, COALESCE($10::timestamptz, now()), now()
                )
                ON CONFLICT (tenant_id, operation_id) DO NOTHING
                RETURNING *
                """,
                operation.tenant_id,
                operation.operation_id,
                operation.topic_id,
                operation.entity_id,
                _scope_key(operation),
                operation.operation_type,
                payload_json,
                metadata_json,
                payload_hash,
                _aware_utc(operation.created_at),
            )
            if row is not None:
                return _entry_from_row(row)
            raced = await conn.fetchrow(
                """
                SELECT * FROM graph_write_queue
                WHERE tenant_id = $1 AND operation_id = $2
                """,
                operation.tenant_id,
                operation.operation_id,
            )
            if raced is None:
                raise GraphWriteQueueError("graph write operation was not persisted")
            if _row_value(raced, "payload_hash") != payload_hash:
                raise GraphWriteQueueError("graph write operation_id payload conflict")
            return _entry_from_row(raced)

    async def get(self, tenant_id: str, operation_id: str) -> GraphWriteQueueEntry | None:
        tenant_id = assert_tenant_scope(tenant_id)
        _require_text(operation_id, "operation_id")
        async with self._tenant_pool(tenant_id).acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT * FROM graph_write_queue
                WHERE tenant_id = $1 AND operation_id = $2
                """,
                tenant_id,
                operation_id,
            )
        return _entry_from_row(row) if row is not None else None

    async def claim(
        self,
        tenant_id: str,
        *,
        owner_id: str,
        lease_seconds: float | None = None,
        operation_id: str | None = None,
    ) -> GraphWriteClaim | None:
        """Commit one runnable claim without overtaking earlier same-scope work."""

        self._ensure_enabled()
        tenant_id = assert_tenant_scope(tenant_id)
        _require_text(owner_id, "owner_id")
        if operation_id is not None:
            _require_text(operation_id, "operation_id")
        lease = lease_seconds if lease_seconds is not None else self.lease_seconds
        _validate_positive_seconds(lease, "lease_seconds")
        async with self._tenant_pool(tenant_id).acquire() as conn:
            now = await self._now(conn)
            lease_expires_at = now + timedelta(seconds=lease)
            row = await conn.fetchrow(
                """
                WITH candidate AS (
                    SELECT q.tenant_id, q.operation_id
                    FROM graph_write_queue q
                    WHERE q.tenant_id = $1
                      AND ($5::text IS NULL OR q.operation_id = $5)
                      AND (q.status = 'pending' OR (q.status = 'running' AND q.lease_expires_at <= $2))
                      AND NOT EXISTS (
                        SELECT 1 FROM graph_write_queue earlier
                        WHERE earlier.tenant_id = q.tenant_id
                          AND earlier.scope_key = q.scope_key
                          AND earlier.sequence_id < q.sequence_id
                          AND earlier.status IN ('pending', 'running', 'failed')
                      )
                    ORDER BY q.sequence_id
                    FOR UPDATE SKIP LOCKED
                    LIMIT 1
                )
                UPDATE graph_write_queue q
                SET status = 'running', owner_id = $3, attempts = q.attempts + 1,
                    fencing_version = q.fencing_version + 1,
                    lease_expires_at = $4, started_at = COALESCE(q.started_at, $2),
                    updated_at = $2, error = NULL
                FROM candidate
                WHERE q.tenant_id = candidate.tenant_id
                  AND q.operation_id = candidate.operation_id
                RETURNING q.*
                """,
                tenant_id,
                now,
                owner_id,
                lease_expires_at,
                operation_id,
            )
        if row is None:
            return None
        return GraphWriteClaim(
            entry=_entry_from_row(row),
            owner_id=str(_row_value(row, "owner_id")),
            fencing_version=_row_int(row, "fencing_version"),
            lease_expires_at=_coerce_datetime(_row_value(row, "lease_expires_at")),
        )

    async def apply(
        self,
        claim: GraphWriteClaim,
        handler: GraphWriteSQLHandler,
    ) -> GraphWriteResult:
        """Apply one claimed operation and completion update atomically."""

        self._ensure_enabled()
        tenant_id = claim.tenant_id
        try:
            result_json: str | None = None
            async with self._tenant_pool(tenant_id).acquire() as conn:
                row = await conn.fetchrow(
                    """
                    SELECT * FROM graph_write_queue
                    WHERE tenant_id = $1 AND operation_id = $2
                    FOR UPDATE
                    """,
                    tenant_id,
                    claim.operation_id,
                )
                if row is None:
                    raise GraphWriteQueueError("graph write claim no longer exists")
                now = await self._now(conn)
                if not self._claim_row_is_current(row, claim, now=now):
                    return GraphWriteResult(
                        _entry_from_row(row),
                        None,
                        accepted=False,
                        reason="stale_claim",
                    )
                locked_operation = _entry_from_row(row).operation
                await conn.execute(
                    "SELECT pg_advisory_xact_lock($1::bigint)",
                    _advisory_lock_key(
                        locked_operation.tenant_id,
                        locked_operation.topic_id,
                        locked_operation.entity_id,
                    ),
                )
                result = handler(locked_operation, conn)
                if inspect.isawaitable(result):
                    result = await result
                result_json = _result_json(result)
                completed = await conn.fetchrow(
                    """
                    UPDATE graph_write_queue
                    SET status = 'completed', result = $5::jsonb, error = NULL,
                        completed_at = $4, updated_at = $4
                    WHERE tenant_id = $1 AND operation_id = $2 AND owner_id = $3
                      AND fencing_version = $6 AND status = 'running'
                      AND lease_expires_at > $4
                    RETURNING *
                    """,
                    tenant_id,
                    claim.operation_id,
                    claim.owner_id,
                    await self._now(conn),
                    result_json,
                    claim.fencing_version,
                )
                if completed is None:
                    raise GraphWriteQueueError("graph write claim expired before completion")
            return GraphWriteResult(_entry_from_row(completed), json.loads(result_json))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._record_failure(claim, exc)
            failed = await self.get(tenant_id, claim.operation_id)
            if failed is None:
                raise
            return GraphWriteResult(failed, None, accepted=False, reason="failed")

    async def execute(
        self,
        operation: GraphWriteOperation,
        handler: GraphWriteSQLHandler,
        *,
        owner_id: str = "graph-write-queue",
        deadline_seconds: float = 5.0,
    ) -> GraphWriteResult:
        """Enqueue and execute one operation, replaying completed results."""

        _validate_positive_seconds(deadline_seconds, "deadline_seconds")
        entry = await self.enqueue(operation)
        if entry.status is GraphWriteStatus.COMPLETED:
            stored = await self._stored_result(operation.tenant_id, operation.operation_id)
            return GraphWriteResult(entry, stored, reason="replayed")
        if entry.status is GraphWriteStatus.FAILED:
            return GraphWriteResult(entry, None, accepted=False, reason="failed")
        deadline = asyncio.get_running_loop().time() + deadline_seconds
        while True:
            current = await self.get(operation.tenant_id, operation.operation_id)
            if current is None:
                raise GraphWriteQueueError("graph write operation disappeared")
            if current.status is GraphWriteStatus.COMPLETED:
                stored = await self._stored_result(operation.tenant_id, operation.operation_id)
                return GraphWriteResult(current, stored, reason="replayed")
            if current.status is GraphWriteStatus.FAILED:
                return GraphWriteResult(current, None, accepted=False, reason="failed")
            claim = await self.claim(
                operation.tenant_id,
                owner_id=owner_id,
                operation_id=operation.operation_id,
            )
            if claim is not None:
                return await self.apply(claim, handler)
            if asyncio.get_running_loop().time() >= deadline:
                raise GraphWriteQueueError("timed out waiting for graph write claim")
            await asyncio.sleep(self.poll_interval_seconds)

    async def retry_failed(self, tenant_id: str, operation_id: str) -> GraphWriteQueueEntry:
        """Move a failed operation back to pending without changing payload identity."""

        self._ensure_enabled()
        tenant_id = assert_tenant_scope(tenant_id)
        async with self._tenant_pool(tenant_id).acquire() as conn:
            now = await self._now(conn)
            row = await conn.fetchrow(
                """
                UPDATE graph_write_queue
                SET status = 'pending', owner_id = NULL, lease_expires_at = NULL,
                    error = NULL, updated_at = $3
                WHERE tenant_id = $1 AND operation_id = $2 AND status = 'failed'
                RETURNING *
                """,
                tenant_id,
                operation_id,
                now,
            )
        if row is None:
            raise GraphWriteQueueError("only failed graph write operations can be retried")
        return _entry_from_row(row)

    async def status(self, tenant_id: str, *, limit: int = 100) -> GraphWriteQueueState:
        self._ensure_enabled()
        tenant_id = assert_tenant_scope(tenant_id)
        _validate_positive_integer(limit, "limit")
        async with self._tenant_pool(tenant_id).acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM graph_write_queue
                WHERE tenant_id = $1
                ORDER BY updated_at DESC, sequence_id DESC
                LIMIT $2
                """,
                tenant_id,
                limit + 1,
            )
        truncated = len(rows) > limit
        entries = tuple(_entry_from_row(row) for row in rows[:limit])
        return GraphWriteQueueState(
            enabled=True,
            pending_count=sum(1 for entry in entries if entry.status is GraphWriteStatus.PENDING),
            running_count=sum(1 for entry in entries if entry.status is GraphWriteStatus.RUNNING),
            completed_count=sum(
                1 for entry in entries if entry.status is GraphWriteStatus.COMPLETED
            ),
            failed_count=sum(1 for entry in entries if entry.status is GraphWriteStatus.FAILED),
            active_scopes=tuple(
                sorted({e.scope.label for e in entries if e.status is GraphWriteStatus.RUNNING})
            ),
            entries=entries,
            limit=limit,
            truncated=truncated,
            count_scope="latest_limited_rows",
        )

    async def _stored_result(self, tenant_id: str, operation_id: str) -> object | None:
        async with self._tenant_pool(tenant_id).acquire() as conn:
            value = await conn.fetchval(
                """
                SELECT result FROM graph_write_queue
                WHERE tenant_id = $1 AND operation_id = $2
                """,
                tenant_id,
                operation_id,
            )
        return _json_loads(value)

    async def _record_failure(self, claim: GraphWriteClaim, exc: Exception) -> None:
        async with self._tenant_pool(claim.tenant_id).acquire() as conn:
            await conn.fetchrow(
                """
                UPDATE graph_write_queue
                SET status = 'failed', error = $4, completed_at = $5, updated_at = $5
                WHERE tenant_id = $1 AND operation_id = $2 AND owner_id = $3
                  AND fencing_version = $6 AND status = 'running'
                RETURNING *
                """,
                claim.tenant_id,
                claim.operation_id,
                claim.owner_id,
                _sanitized_error(exc),
                await self._now(conn),
                claim.fencing_version,
            )

    def _claim_row_is_current(self, row: Any, claim: GraphWriteClaim, *, now: datetime) -> bool:
        return (
            _row_value(row, "status") == GraphWriteStatus.RUNNING.value
            and _row_value(row, "owner_id") == claim.owner_id
            and _row_int(row, "fencing_version") == claim.fencing_version
            and _coerce_datetime(_row_value(row, "lease_expires_at")) > now
        )

    async def _now(self, conn: Any) -> datetime:
        if self._clock is not None:
            value = _aware_utc(self._clock())
            if value is None:
                raise GraphWriteQueueError("clock returned no timestamp")
            return value
        value = await conn.fetchval("SELECT clock_timestamp()")
        return _coerce_datetime(value)

    def _tenant_pool(self, tenant_id: str) -> TenantScopedPool:
        return (
            self.pool.for_tenant(tenant_id)
            if isinstance(self.pool, TenantScopedPool)
            else TenantScopedPool(self.pool, tenant_id)
        )

    def _ensure_enabled(self) -> None:
        if not self.enabled:
            raise GraphWriteQueueError("durable graph write queue is disabled")


def operation_payload_hash(operation: GraphWriteOperation) -> str:
    """Hash immutable operation identity, excluding created_at."""

    payload = {
        "tenant_id": operation.tenant_id,
        "operation_id": operation.operation_id,
        "topic_id": operation.topic_id,
        "entity_id": operation.entity_id,
        "scope_key": _scope_key(operation),
        "operation_type": operation.operation_type,
        "payload": _jsonable(operation.payload, field_name="payload"),
        "metadata": _jsonable(operation.metadata, field_name="metadata"),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _scope_key(operation: GraphWriteOperation) -> str:
    return json.dumps(list(operation.scope.key), separators=(",", ":"), ensure_ascii=False)


def _aware_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _validate_positive_seconds(value: float, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GraphWriteQueueError(f"{field_name} must be a positive finite number")
    if not math.isfinite(float(value)) or float(value) <= 0:
        raise GraphWriteQueueError(f"{field_name} must be a positive finite number")


def _validate_positive_integer(value: int, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise GraphWriteQueueError(f"{field_name} must be a positive integer")
    if value < 1:
        raise GraphWriteQueueError(f"{field_name} must be a positive integer")


def _validate_operation(operation: GraphWriteOperation) -> None:
    _require_text(operation.tenant_id, "tenant_id")
    _require_text(operation.operation_id, "operation_id")
    _require_text(operation.topic_id, "topic_id")
    _require_text(operation.entity_id, "entity_id")
    _require_text(operation.operation_type, "operation_type")
    _canonical_json(operation.payload, field_name="payload")
    _canonical_json(operation.metadata, field_name="metadata")


def _canonical_json(value: object, *, field_name: str) -> str:
    try:
        return json.dumps(
            _jsonable(value, field_name=field_name),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise GraphWriteQueueError(f"{field_name} must be JSON serializable") from exc


def _result_json(value: object) -> str:
    return _canonical_json(value, field_name="result")


def _jsonable(value: object, *, field_name: str) -> object:
    if isinstance(value, Mapping):
        output: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise GraphWriteQueueError(f"{field_name} object keys must be strings")
            output[key] = _jsonable(item, field_name=field_name)
        return output
    if isinstance(value, (list, tuple)):
        return [_jsonable(item, field_name=field_name) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise GraphWriteQueueError(f"{field_name} must not contain non-finite numbers")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise GraphWriteQueueError(f"{field_name} must contain JSON primitive values")


def _entry_from_row(row: Any) -> GraphWriteQueueEntry:
    payload = _json_loads(_row_value(row, "payload", {}))
    metadata = _json_loads(_row_value(row, "metadata", {}))
    operation = GraphWriteOperation(
        tenant_id=str(_row_value(row, "tenant_id")),
        topic_id=str(_row_value(row, "topic_id")),
        entity_id=str(_row_value(row, "entity_id")),
        operation_type=str(_row_value(row, "operation_type")),
        payload=cast(Mapping[str, object], payload if isinstance(payload, Mapping) else {}),
        metadata=cast(Mapping[str, object], metadata if isinstance(metadata, Mapping) else {}),
        operation_id=str(_row_value(row, "operation_id")),
        created_at=_coerce_datetime(_row_value(row, "created_at")),
    )
    return GraphWriteQueueEntry(
        operation=operation,
        status=GraphWriteStatus(str(_row_value(row, "status"))),
        attempts=_row_int(row, "attempts"),
        created_at=_coerce_datetime(_row_value(row, "created_at")),
        updated_at=_coerce_datetime(_row_value(row, "updated_at")),
        started_at=_coerce_optional_datetime(_row_value(row, "started_at")),
        completed_at=_coerce_optional_datetime(_row_value(row, "completed_at")),
        owner_id=cast(str | None, _row_value(row, "owner_id")),
        error=cast(str | None, _row_value(row, "error")),
    )


def _row_value(row: Any, key: str, default: object = None) -> object:
    if row is None:
        return default
    if isinstance(row, Mapping):
        return row.get(key, default)
    try:
        return row[key]
    except (KeyError, IndexError, TypeError):
        return getattr(row, key, default)


def _row_int(row: Any, key: str) -> int:
    value = _row_value(row, key, 0)
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        return int(value)
    raise GraphWriteQueueError(f"queue row {key} must be an integer")


def _row_json_value(value: object) -> object | None:
    return _json_loads(value) if value is not None else None


def _json_loads(value: object) -> object:
    if isinstance(value, str):
        return json.loads(value)
    return value


def _coerce_datetime(value: object) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=UTC)
    if isinstance(value, str):
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
    raise GraphWriteQueueError("queue row timestamp is missing")


def _coerce_optional_datetime(value: object) -> datetime | None:
    if value is None:
        return None
    return _coerce_datetime(value)


def _advisory_lock_key(tenant_id: str, topic_id: str, entity_id: str) -> int:
    digest = hashlib.sha256(
        json.dumps([tenant_id, topic_id, entity_id], separators=(",", ":")).encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "big", signed=True)


def _sanitized_error(exc: Exception) -> str:
    return f"graph_write_{type(exc).__name__}"


def _require_text(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise GraphWriteQueueError(f"{field_name} is required")


__all__ = [
    "GraphWriteClaim",
    "GraphWriteSQLHandler",
    "PostgresGraphWriteQueue",
    "operation_payload_hash",
]

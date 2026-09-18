"""Async graph write serialization queue.

Graph mutations are represented as tenant/topic/entity-scoped operations and
executed through per-scope locks. The in-memory implementation is deterministic
and dependency-light for tests and CLI introspection, while the record shape maps
directly to the optional ``graph_write_queue`` persistence table.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import Enum
from types import MappingProxyType
from typing import Any, cast
from uuid import NAMESPACE_URL, uuid5

logger = logging.getLogger(__name__)

GraphWriteHandler = Callable[["GraphWriteOperation"], Awaitable[object] | object]


class GraphWriteStatus(str, Enum):
    """Durable lifecycle states for graph write queue operations."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class GraphWriteQueueError(RuntimeError):
    """Raised when an unsafe graph write request is rejected."""


@dataclass(frozen=True)
class GraphWriteScope:
    """Tenant/topic/entity scope used for graph write serialization.

    Args:
        tenant_id: Tenant that owns the mutation.
        topic_id: Topic or graph partition being mutated.
        entity_id: Entity, fact, relation, or aggregate key being mutated.
    """

    tenant_id: str
    topic_id: str
    entity_id: str

    def __post_init__(self) -> None:
        _validate_required_text(self.tenant_id, "tenant_id")
        _validate_required_text(self.topic_id, "topic_id")
        _validate_required_text(self.entity_id, "entity_id")

    @property
    def key(self) -> tuple[str, str, str]:
        """Return the stable lock key for this write scope."""

        return (self.tenant_id, self.topic_id, self.entity_id)

    @property
    def label(self) -> str:
        """Return a stable human-readable scope label."""

        return ":".join(self.key)


@dataclass(frozen=True)
class GraphWriteOperation:
    """SQL-shaped graph mutation queued for serialized execution.

    Args:
        tenant_id: Tenant that owns the mutation.
        topic_id: Topic or graph partition being mutated.
        entity_id: Entity, fact, relation, or aggregate key being mutated.
        operation_type: Logical mutation type, for example ``upsert_entity``.
        payload: Mutation payload for a graph backend adapter.
        metadata: Audit and provenance metadata for the queued write.
        operation_id: Optional durable id. When omitted, one is derived.
        created_at: Optional creation timestamp used for deterministic tests.
    """

    tenant_id: str
    topic_id: str
    entity_id: str
    operation_type: str
    payload: Mapping[str, object] = field(default_factory=dict)
    metadata: Mapping[str, object] = field(default_factory=dict)
    operation_id: str = ""
    created_at: datetime | None = None

    def __post_init__(self) -> None:
        _validate_required_text(self.tenant_id, "tenant_id")
        _validate_required_text(self.topic_id, "topic_id")
        _validate_required_text(self.entity_id, "entity_id")
        _validate_required_text(self.operation_type, "operation_type")
        object.__setattr__(self, "payload", MappingProxyType(dict(self.payload)))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))
        if self.created_at is None:
            object.__setattr__(self, "created_at", datetime.utcnow())
        if not self.operation_id:
            object.__setattr__(self, "operation_id", stable_graph_write_operation_id(self))
        else:
            _validate_required_text(self.operation_id, "operation_id")

    @property
    def scope(self) -> GraphWriteScope:
        """Return the scope that controls write serialization."""

        return GraphWriteScope(self.tenant_id, self.topic_id, self.entity_id)

    def to_record(self) -> Mapping[str, object]:
        """Return a deterministic JSON/SQL-friendly operation representation."""

        return MappingProxyType(
            {
                "operation_id": self.operation_id,
                "tenant_id": self.tenant_id,
                "topic_id": self.topic_id,
                "entity_id": self.entity_id,
                "scope_key": self.scope.label,
                "operation_type": self.operation_type,
                "payload": self.payload,
                "metadata": self.metadata,
                "created_at": _isoformat(self.created_at),
            }
        )


@dataclass(frozen=True)
class GraphWriteQueueEntry:
    """Durable queue entry with execution status and attempt metadata."""

    operation: GraphWriteOperation
    status: GraphWriteStatus
    attempts: int
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    owner_id: str | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        if self.attempts < 0:
            raise ValueError("attempts must be greater than or equal to 0")
        object.__setattr__(self, "status", GraphWriteStatus(self.status))

    @property
    def operation_id(self) -> str:
        """Return the queued operation id."""

        return self.operation.operation_id

    @property
    def scope(self) -> GraphWriteScope:
        """Return the queued operation scope."""

        return self.operation.scope

    def to_record(self) -> Mapping[str, object]:
        """Return a deterministic queue-row representation."""

        record = dict(self.operation.to_record())
        record.update(
            {
                "status": self.status.value,
                "attempts": self.attempts,
                "created_at": self.created_at.isoformat(),
                "updated_at": self.updated_at.isoformat(),
                "started_at": _isoformat(self.started_at),
                "completed_at": _isoformat(self.completed_at),
                "owner_id": self.owner_id,
                "error": self.error,
            }
        )
        return MappingProxyType(record)


@dataclass(frozen=True)
class GraphWriteResult:
    """Result of executing one queued graph write operation."""

    entry: GraphWriteQueueEntry
    result: object | None
    accepted: bool = True
    reason: str = "completed"


@dataclass(frozen=True)
class GraphWriteQueueState:
    """Deterministic status snapshot for CLI and tests."""

    enabled: bool
    pending_count: int
    running_count: int
    completed_count: int
    failed_count: int
    active_scopes: tuple[str, ...]
    entries: tuple[GraphWriteQueueEntry, ...]
    limit: int | None = None
    truncated: bool = False
    count_scope: str = "latest_distinct_operations"

    @property
    def total_count(self) -> int:
        """Return all tracked queue entries."""

        return len(self.entries)

    def to_record(self) -> Mapping[str, object]:
        """Return deterministic status data for operator output."""

        return MappingProxyType(
            {
                "enabled": self.enabled,
                "pending_count": self.pending_count,
                "running_count": self.running_count,
                "completed_count": self.completed_count,
                "failed_count": self.failed_count,
                "total_count": self.total_count,
                "count_scope": self.count_scope,
                "limit": self.limit,
                "truncated": self.truncated,
                "active_scopes": self.active_scopes,
                "entries": [entry.to_record() for entry in self.entries],
            }
        )


GRAPH_WRITE_QUEUE_AUDIT_ACTION = "graph.write_queue.operation"
GRAPH_EVENT_AUDIT_ACTION = "graph.fact_event.appended"


class AuditGraphWriteQueueStatusReader:
    """Read durable graph write status from the shared audit-event table.

    This compatibility projection uses ``rag_audit_events`` when the durable queue
    flag is disabled. Explicit queue audit records use
    ``metadata['graph_write_queue']``; canonical graph fact events are projected as
    completed graph writes so operators can still see durable graph mutations
    after restart.
    """

    def __init__(self, pool: object) -> None:
        self.pool = pool

    async def status(self, tenant_id: str, *, limit: int = 100) -> GraphWriteQueueState:
        _validate_required_text(tenant_id, "tenant_id")
        if limit < 1:
            raise GraphWriteQueueError("limit must be at least 1")
        rows = await _fetch_audit_rows(self.pool, tenant_id, limit=limit + 1)
        truncated = len(rows) > limit
        entries = _latest_entries_by_operation(rows[:limit], tenant_id)
        active_scopes = tuple(
            sorted(
                {entry.scope.label for entry in entries if entry.status is GraphWriteStatus.RUNNING}
            )
        )
        return GraphWriteQueueState(
            enabled=True,
            pending_count=sum(1 for entry in entries if entry.status is GraphWriteStatus.PENDING),
            running_count=sum(1 for entry in entries if entry.status is GraphWriteStatus.RUNNING),
            completed_count=sum(
                1 for entry in entries if entry.status is GraphWriteStatus.COMPLETED
            ),
            failed_count=sum(1 for entry in entries if entry.status is GraphWriteStatus.FAILED),
            active_scopes=active_scopes,
            entries=entries,
            limit=limit,
            truncated=truncated,
        )


class InMemoryGraphWriteQueue:
    """Deterministic single-writer graph mutation queue.

    Operations sharing the same tenant/topic/entity scope are serialized through
    a shared async lock. Different scopes use different locks, allowing safe
    concurrent execution for independent graph writes.
    """

    def __init__(
        self,
        entries: Iterable[GraphWriteQueueEntry] | None = None,
        *,
        enabled: bool = True,
    ) -> None:
        self.enabled = enabled
        self._entries: dict[str, GraphWriteQueueEntry] = {}
        self._locks: dict[tuple[str, str, str], asyncio.Lock] = {}
        self._registry_lock = asyncio.Lock()
        for entry in entries or ():
            if entry.operation_id in self._entries:
                raise ValueError("graph write queue entry already exists")
            self._entries[entry.operation_id] = entry

    async def execute(
        self,
        operation: GraphWriteOperation,
        handler: GraphWriteHandler,
        *,
        owner_id: str = "graph-write-queue",
        now: datetime | None = None,
    ) -> GraphWriteResult:
        """Queue and execute one graph mutation through its scoped writer lock.

        Args:
            operation: Tenant/topic/entity-scoped graph mutation.
            handler: Callable that applies the mutation to a graph backend.
            owner_id: Logical worker id recorded while the operation runs.
            now: Optional deterministic timestamp for the initial queue row.

        Returns:
            Completed or failed write result with the latest queue entry.

        Raises:
            GraphWriteQueueError: If the queue is disabled or the request is unscoped.
        """

        if not self.enabled:
            raise GraphWriteQueueError("graph write queue is disabled")
        _validate_operation_scope(operation)
        queued = await self.enqueue(operation, now=now)
        scope_lock = await self._lock_for_scope(operation.scope)
        async with scope_lock:
            started_at = datetime.utcnow()
            running = replace(
                queued,
                status=GraphWriteStatus.RUNNING,
                attempts=queued.attempts + 1,
                updated_at=started_at,
                started_at=started_at,
                owner_id=owner_id,
            )
            self._entries[operation.operation_id] = running
            try:
                result = handler(operation)
                if inspect.isawaitable(result):
                    result = await result
            except Exception as exc:  # noqa: BLE001
                logger.warning("Graph write operation failed: %s", operation.operation_id)
                failed_at = datetime.utcnow()
                failed = replace(
                    running,
                    status=GraphWriteStatus.FAILED,
                    updated_at=failed_at,
                    completed_at=failed_at,
                    error=f"{type(exc).__name__}: {exc}",
                )
                self._entries[operation.operation_id] = failed
                return GraphWriteResult(failed, None, accepted=False, reason="failed")
            completed_at = datetime.utcnow()
            completed = replace(
                running,
                status=GraphWriteStatus.COMPLETED,
                updated_at=completed_at,
                completed_at=completed_at,
                error=None,
            )
            self._entries[operation.operation_id] = completed
            return GraphWriteResult(completed, result)

    async def enqueue(
        self,
        operation: GraphWriteOperation,
        *,
        now: datetime | None = None,
    ) -> GraphWriteQueueEntry:
        """Record one pending graph write operation without executing it."""

        if not self.enabled:
            raise GraphWriteQueueError("graph write queue is disabled")
        _validate_operation_scope(operation)
        timestamp = now or operation.created_at or datetime.utcnow()
        entry = GraphWriteQueueEntry(
            operation=operation,
            status=GraphWriteStatus.PENDING,
            attempts=0,
            created_at=timestamp,
            updated_at=timestamp,
        )
        if entry.operation_id in self._entries:
            raise GraphWriteQueueError("graph write operation is already queued")
        self._entries[entry.operation_id] = entry
        return entry

    def status(self) -> GraphWriteQueueState:
        """Return a stable snapshot of graph write queue state."""

        entries = tuple(sorted(self._entries.values(), key=_entry_sort_key))
        active_scopes = tuple(
            sorted(
                {entry.scope.label for entry in entries if entry.status is GraphWriteStatus.RUNNING}
            )
        )
        return GraphWriteQueueState(
            enabled=self.enabled,
            pending_count=sum(1 for entry in entries if entry.status is GraphWriteStatus.PENDING),
            running_count=sum(1 for entry in entries if entry.status is GraphWriteStatus.RUNNING),
            completed_count=sum(
                1 for entry in entries if entry.status is GraphWriteStatus.COMPLETED
            ),
            failed_count=sum(1 for entry in entries if entry.status is GraphWriteStatus.FAILED),
            active_scopes=active_scopes,
            entries=entries,
        )

    async def _lock_for_scope(self, scope: GraphWriteScope) -> asyncio.Lock:
        async with self._registry_lock:
            lock = self._locks.get(scope.key)
            if lock is None:
                lock = asyncio.Lock()
                self._locks[scope.key] = lock
            return lock


def graph_write_queue_schema_sql() -> str:
    """Return the packaged additive queue migration without applying it.

    Existing databases must use the explicit checksummed migration runner. The
    shared asset keeps this compatibility reader aligned with tenant-scoped keys,
    leases, fencing, RLS and durable results in the canonical schema.
    """
    from triple_hybrid_rag.migrations import database_resources

    return cast(
        str,
        database_resources()
        .joinpath("migrations", "V014__graph_write_queue.sql")
        .read_text(encoding="utf-8"),
    )


async def _fetch_audit_rows(pool: object, tenant_id: str, *, limit: int) -> Sequence[object]:
    query = """
        SELECT event_id, action, outcome, metadata, payload, resource_id, created_at
        FROM rag_audit_events
        WHERE tenant_id = $1
          AND (
            action IN ($2, $3)
            OR metadata ? 'graph_write_queue'
            OR metadata ? 'graph_write_operation'
            OR metadata ? 'graph_event'
          )
        ORDER BY created_at DESC, event_id DESC
        LIMIT $4
    """
    scoped_pool = _tenant_scoped_pool(pool)
    if scoped_pool is not None:
        return cast(
            Sequence[object],
            await scoped_pool.fetch(
                query, tenant_id, GRAPH_WRITE_QUEUE_AUDIT_ACTION, GRAPH_EVENT_AUDIT_ACTION, limit
            ),
        )
    if hasattr(pool, "acquire"):
        async with pool.acquire() as connection:  # type: ignore[attr-defined]
            transaction = getattr(connection, "transaction", None)
            if callable(transaction):
                async with transaction():
                    await _set_tenant_context(connection, tenant_id)
                    return cast(
                        Sequence[object],
                        await connection.fetch(
                            query,
                            tenant_id,
                            GRAPH_WRITE_QUEUE_AUDIT_ACTION,
                            GRAPH_EVENT_AUDIT_ACTION,
                            limit,
                        ),
                    )
            await _set_tenant_context(connection, tenant_id)
            return cast(
                Sequence[object],
                await connection.fetch(
                    query,
                    tenant_id,
                    GRAPH_WRITE_QUEUE_AUDIT_ACTION,
                    GRAPH_EVENT_AUDIT_ACTION,
                    limit,
                ),
            )
    fetch = getattr(pool, "fetch", None)
    if callable(fetch):
        return cast(
            Sequence[object],
            await fetch(
                query, tenant_id, GRAPH_WRITE_QUEUE_AUDIT_ACTION, GRAPH_EVENT_AUDIT_ACTION, limit
            ),
        )
    raise GraphWriteQueueError("graph write queue status requires an asyncpg-compatible pool")


async def _set_tenant_context(connection: object, tenant_id: str) -> None:
    execute = getattr(connection, "execute", None)
    if callable(execute):
        await execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)


def _tenant_scoped_pool(pool: object) -> Any | None:
    from triple_hybrid_rag.tenant import TenantScopedPool

    return pool if isinstance(pool, TenantScopedPool) else None


def _latest_entries_by_operation(
    rows: Sequence[object], tenant_id: str
) -> tuple[GraphWriteQueueEntry, ...]:
    latest: dict[str, GraphWriteQueueEntry] = {}
    for row in rows:
        entry = _entry_from_audit_row(row, tenant_id)
        if entry is None:
            continue
        existing = latest.get(entry.operation_id)
        if existing is None or _entry_version_key(entry) > _entry_version_key(existing):
            latest[entry.operation_id] = entry
    return tuple(sorted(latest.values(), key=_entry_sort_key))


def _entry_version_key(entry: GraphWriteQueueEntry) -> tuple[str, str]:
    return (entry.updated_at.isoformat(), entry.created_at.isoformat())


def _entry_from_audit_row(row: object, tenant_id: str) -> GraphWriteQueueEntry | None:
    metadata = _row_mapping(row, "metadata") or _row_mapping(row, "payload")
    queue_payload = metadata.get("graph_write_queue")
    if isinstance(queue_payload, Mapping):
        return _entry_from_queue_payload(
            queue_payload, tenant_id, fallback_created_at=_row_datetime(row, "created_at")
        )
    operation_payload = metadata.get("graph_write_operation")
    if isinstance(operation_payload, Mapping):
        return _entry_from_queue_payload(
            operation_payload, tenant_id, fallback_created_at=_row_datetime(row, "created_at")
        )
    graph_event = metadata.get("graph_event")
    if isinstance(graph_event, Mapping):
        return _entry_from_graph_event_payload(
            graph_event, tenant_id, fallback_created_at=_row_datetime(row, "created_at")
        )
    return None


def _entry_from_queue_payload(
    payload: Mapping[str, object], tenant_id: str, *, fallback_created_at: datetime | None
) -> GraphWriteQueueEntry | None:
    operation_record = payload.get("operation")
    operation_source = operation_record if isinstance(operation_record, Mapping) else payload
    operation_tenant = str(operation_source.get("tenant_id") or tenant_id)
    if operation_tenant != tenant_id:
        return None
    created_at = _coerce_datetime(operation_source.get("created_at"), fallback=fallback_created_at)
    operation = GraphWriteOperation(
        tenant_id=operation_tenant,
        topic_id=str(operation_source.get("topic_id") or payload.get("topic_id") or "default"),
        entity_id=str(
            operation_source.get("entity_id")
            or payload.get("entity_id")
            or payload.get("resource_id")
            or "graph"
        ),
        operation_type=str(
            operation_source.get("operation_type") or payload.get("operation_type") or "graph_write"
        ),
        payload=_mapping_payload(operation_source.get("payload")),
        metadata=_mapping_payload(operation_source.get("metadata")),
        operation_id=str(operation_source.get("operation_id") or payload.get("operation_id") or ""),
        created_at=created_at,
    )
    updated_at = _coerce_datetime(payload.get("updated_at"), fallback=created_at)
    try:
        status = GraphWriteStatus(
            str(payload.get("status") or payload.get("outcome") or GraphWriteStatus.COMPLETED.value)
        )
    except ValueError:
        status = GraphWriteStatus.FAILED
    return GraphWriteQueueEntry(
        operation=operation,
        status=status,
        attempts=_int_value(payload.get("attempts")),
        created_at=created_at,
        updated_at=updated_at,
        started_at=_coerce_optional_datetime(payload.get("started_at")),
        completed_at=_coerce_optional_datetime(payload.get("completed_at")),
        owner_id=str(payload.get("owner_id")) if payload.get("owner_id") is not None else None,
        error=str(payload.get("error")) if payload.get("error") is not None else None,
    )


def _entry_from_graph_event_payload(
    payload: Mapping[str, object], tenant_id: str, *, fallback_created_at: datetime | None
) -> GraphWriteQueueEntry | None:
    event_tenant = str(payload.get("tenant_id") or tenant_id)
    if event_tenant != tenant_id:
        return None
    created_at = _coerce_datetime(payload.get("occurred_at"), fallback=fallback_created_at)
    operation = GraphWriteOperation(
        tenant_id=event_tenant,
        topic_id=str(payload.get("topic_id") or "default"),
        entity_id=str(payload.get("fact_id") or payload.get("resource_id") or "graph"),
        operation_type=f"graph_event.{payload.get('event_type') or 'unknown'}",
        payload=_mapping_payload(payload.get("payload")),
        metadata={"source": "rag_audit_events", "graph_event": dict(payload)},
        operation_id=str(payload.get("event_id") or ""),
        created_at=created_at,
    )
    return GraphWriteQueueEntry(
        operation=operation,
        status=GraphWriteStatus.COMPLETED,
        attempts=1,
        created_at=created_at,
        updated_at=created_at,
        completed_at=created_at,
        owner_id=str(payload.get("actor")) if payload.get("actor") is not None else None,
    )


def _row_value(row: object, key: str, default: object = None) -> object:
    if isinstance(row, Mapping):
        return row.get(key, default)
    try:
        return row[key]  # type: ignore[index]
    except (KeyError, TypeError, IndexError):
        return getattr(row, key, default)


def _row_mapping(row: object, key: str) -> Mapping[str, object]:
    return _mapping_payload(_row_value(row, key, {}))


def _row_datetime(row: object, key: str) -> datetime | None:
    value = _row_value(row, key)
    return value if isinstance(value, datetime) else _coerce_optional_datetime(value)


def _mapping_payload(value: object) -> dict[str, object]:
    if isinstance(value, Mapping):
        return {str(key): item for key, item in value.items()}
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            return {}
        if isinstance(decoded, Mapping):
            return {str(key): item for key, item in decoded.items()}
    return {}


def _int_value(value: object) -> int:
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return 0
    return 0


def _coerce_datetime(value: object, *, fallback: datetime | None) -> datetime:
    coerced = _coerce_optional_datetime(value)
    return coerced or fallback or datetime.utcnow()


def _coerce_optional_datetime(value: object) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if isinstance(value, str) and value.strip():
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    return None


def stable_graph_write_operation_id(operation: GraphWriteOperation) -> str:
    """Return a stable UUIDv5 id from immutable operation fields."""

    created_at = operation.created_at.isoformat() if operation.created_at else ""
    return str(
        uuid5(
            NAMESPACE_URL,
            ":".join(
                (
                    "graph-write-operation",
                    operation.tenant_id,
                    operation.topic_id,
                    operation.entity_id,
                    operation.operation_type,
                    created_at,
                )
            ),
        )
    )


def _entry_sort_key(entry: GraphWriteQueueEntry) -> tuple[str, str, str, str]:
    return (
        entry.operation.tenant_id,
        entry.created_at.isoformat(),
        entry.operation.scope.label,
        entry.operation_id,
    )


def _validate_operation_scope(operation: GraphWriteOperation) -> None:
    GraphWriteScope(operation.tenant_id, operation.topic_id, operation.entity_id)


def _validate_required_text(value: str, field_name: str) -> None:
    if not value.strip():
        raise GraphWriteQueueError(f"{field_name} is required")


def _isoformat(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


__all__ = [
    "GraphWriteHandler",
    "GraphWriteOperation",
    "GraphWriteQueueEntry",
    "GraphWriteQueueError",
    "GraphWriteQueueState",
    "GraphWriteResult",
    "GraphWriteScope",
    "GraphWriteStatus",
    "AuditGraphWriteQueueStatusReader",
    "GRAPH_EVENT_AUDIT_ACTION",
    "GRAPH_WRITE_QUEUE_AUDIT_ACTION",
    "InMemoryGraphWriteQueue",
    "graph_write_queue_schema_sql",
    "stable_graph_write_operation_id",
]

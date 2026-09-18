"""Dependency-light investigation queue for graph follow-up topics.

The queue persists topic-shaped investigation requests with deterministic
in-memory behavior for tests and a schema that maps directly to SQL storage.
Items are prioritized from contradiction evidence and leased for later agent
dispatch without invoking live agents or external services.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from enum import Enum
from types import MappingProxyType
from typing import Any
from uuid import NAMESPACE_URL, uuid5


class InvestigationQueueStatus(str, Enum):
    """Durable lifecycle states for investigation queue items."""

    PENDING = "pending"
    LEASED = "leased"
    COMPLETED = "completed"


@dataclass(frozen=True)
class InvestigationQueueConfig:
    """Configuration for cooldown, leasing, and dispatch metadata.

    Args:
        enabled: Whether the queue accepts and dispatches work.
        cooldown_window: Tenant/topic duplicate suppression window.
        lease_duration: Duration assigned when an item is popped.
        agent_kind: Logical downstream agent kind included in dispatch metadata.
        default_tenant_id: Safe tenant used by CLI-only empty queue checks.
    """

    enabled: bool = True
    cooldown_window: timedelta = timedelta(hours=24)
    lease_duration: timedelta = timedelta(minutes=15)
    agent_kind: str = "graph_investigator"
    default_tenant_id: str = "default"

    def __post_init__(self) -> None:
        if self.cooldown_window.total_seconds() < 0:
            raise ValueError("cooldown_window must be greater than or equal to 0")
        if self.lease_duration.total_seconds() <= 0:
            raise ValueError("lease_duration must be positive")
        _validate_required_text(self.agent_kind, "agent_kind")
        _validate_required_text(self.default_tenant_id, "default_tenant_id")


@dataclass(frozen=True)
class InvestigationTopic:
    """Follow-up topic with deterministic priority inputs.

    Args:
        tenant_id: Tenant that owns the follow-up topic.
        topic: Human-readable investigation topic.
        contradiction_count: Count of contradiction findings behind the topic.
        source_credibility_gap: Credibility gap used for prioritization.
        metadata: Optional provenance or contradiction details.
    """

    tenant_id: str
    topic: str
    contradiction_count: int
    source_credibility_gap: float
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_required_text(self.tenant_id, "tenant_id")
        _validate_required_text(self.topic, "topic")
        if self.contradiction_count <= 0:
            raise ValueError("contradiction_count must be positive")
        if self.source_credibility_gap < 0:
            raise ValueError("source_credibility_gap must be greater than or equal to 0")
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def topic_key(self) -> str:
        """Return the normalized tenant-local deduplication key."""

        return normalize_topic_key(self.topic)

    @property
    def priority_score(self) -> float:
        """Return ``contradiction_count * source_credibility_gap``."""

        return priority_score(self.contradiction_count, self.source_credibility_gap)


@dataclass(frozen=True)
class InvestigationQueueItem:
    """SQL-shaped durable investigation queue row."""

    item_id: str
    tenant_id: str
    topic: str
    topic_key: str
    contradiction_count: int
    source_credibility_gap: float
    priority_score: float
    status: InvestigationQueueStatus
    created_at: datetime
    updated_at: datetime
    leased_until: datetime | None = None
    lease_owner: str | None = None
    lease_count: int = 0
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_required_text(self.item_id, "item_id")
        _validate_required_text(self.tenant_id, "tenant_id")
        _validate_required_text(self.topic, "topic")
        _validate_required_text(self.topic_key, "topic_key")
        if self.contradiction_count <= 0:
            raise ValueError("contradiction_count must be positive")
        if self.source_credibility_gap < 0:
            raise ValueError("source_credibility_gap must be greater than or equal to 0")
        if self.priority_score != priority_score(
            self.contradiction_count, self.source_credibility_gap
        ):
            raise ValueError(
                "priority_score must equal contradiction_count * source_credibility_gap"
            )
        if self.lease_count < 0:
            raise ValueError("lease_count must be greater than or equal to 0")
        object.__setattr__(self, "status", InvestigationQueueStatus(self.status))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def is_leased(self) -> bool:
        """Return whether the item is currently leased."""

        return self.status is InvestigationQueueStatus.LEASED

    def is_dispatchable_at(self, now: datetime) -> bool:
        """Return whether the item may be popped at ``now``."""

        if self.status is InvestigationQueueStatus.PENDING:
            return True
        return self.status is InvestigationQueueStatus.LEASED and (
            self.leased_until is None or self.leased_until <= now
        )

    def to_record(self) -> Mapping[str, object]:
        """Return a deterministic JSON/SQL-friendly representation."""

        return MappingProxyType(
            {
                "item_id": self.item_id,
                "tenant_id": self.tenant_id,
                "topic": self.topic,
                "topic_key": self.topic_key,
                "contradiction_count": self.contradiction_count,
                "source_credibility_gap": self.source_credibility_gap,
                "priority_score": self.priority_score,
                "status": self.status.value,
                "created_at": self.created_at.isoformat(),
                "updated_at": self.updated_at.isoformat(),
                "leased_until": self.leased_until.isoformat() if self.leased_until else None,
                "lease_owner": self.lease_owner,
                "lease_count": self.lease_count,
                "metadata": self.metadata,
            }
        )


@dataclass(frozen=True)
class InvestigationDispatchMetadata:
    """Agent-dispatch metadata returned by queue pop without invoking agents."""

    dispatch_id: str
    agent_kind: str
    tenant_id: str
    topic: str
    topic_key: str
    priority_score: float
    contradiction_count: int
    source_credibility_gap: float
    queue_item_id: str
    leased_until: datetime
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def to_record(self) -> Mapping[str, object]:
        """Return deterministic dispatch metadata for CLI/tests."""

        return MappingProxyType(
            {
                "dispatch_id": self.dispatch_id,
                "agent_kind": self.agent_kind,
                "tenant_id": self.tenant_id,
                "topic": self.topic,
                "topic_key": self.topic_key,
                "priority_score": self.priority_score,
                "contradiction_count": self.contradiction_count,
                "source_credibility_gap": self.source_credibility_gap,
                "queue_item_id": self.queue_item_id,
                "leased_until": self.leased_until.isoformat(),
                "metadata": self.metadata,
            }
        )


@dataclass(frozen=True)
class InvestigationEnqueueResult:
    """Outcome of recording a follow-up topic."""

    accepted: bool
    item: InvestigationQueueItem | None
    suppressed_by: InvestigationQueueItem | None = None
    reason: str = "accepted"


@dataclass(frozen=True)
class InvestigationPopResult:
    """Outcome of popping the next dispatchable investigation item."""

    item: InvestigationQueueItem | None
    dispatch: InvestigationDispatchMetadata | None
    reason: str = "leased"

    @property
    def has_item(self) -> bool:
        """Return whether an item was leased for dispatch."""

        return self.item is not None


@dataclass(frozen=True)
class InvestigationQueueState:
    """Deterministic snapshot of queue state for tests and safe CLI output."""

    enabled: bool
    pending_count: int
    leased_count: int
    completed_count: int
    items: tuple[InvestigationQueueItem, ...]


class InMemoryInvestigationQueue:
    """Dependency-light persisted-follow-up-topic queue service."""

    def __init__(
        self,
        items: Iterable[InvestigationQueueItem] | None = None,
        config: InvestigationQueueConfig | None = None,
    ) -> None:
        self.config = config or InvestigationQueueConfig()
        self._items: dict[str, InvestigationQueueItem] = {}
        for item in items or ():
            if item.item_id in self._items:
                raise ValueError("investigation queue item already exists")
            self._items[item.item_id] = item

    def enqueue_topic(
        self,
        topic: InvestigationTopic,
        *,
        now: datetime | None = None,
    ) -> InvestigationEnqueueResult:
        """Record a follow-up topic unless tenant/topic cooldown suppresses it."""

        if not self.config.enabled:
            return InvestigationEnqueueResult(False, None, reason="queue_disabled")
        timestamp = now or datetime.utcnow()
        duplicate = self._cooldown_duplicate(topic, timestamp)
        if duplicate is not None:
            return InvestigationEnqueueResult(
                accepted=False,
                item=None,
                suppressed_by=duplicate,
                reason="cooldown_duplicate",
            )
        item = InvestigationQueueItem(
            item_id=stable_investigation_item_id(topic, timestamp),
            tenant_id=topic.tenant_id,
            topic=topic.topic,
            topic_key=topic.topic_key,
            contradiction_count=topic.contradiction_count,
            source_credibility_gap=topic.source_credibility_gap,
            priority_score=topic.priority_score,
            status=InvestigationQueueStatus.PENDING,
            created_at=timestamp,
            updated_at=timestamp,
            metadata=topic.metadata,
        )
        self._items[item.item_id] = item
        return InvestigationEnqueueResult(True, item)

    def enqueue_from_contradictions(
        self,
        findings: Iterable[object],
        *,
        now: datetime | None = None,
    ) -> tuple[InvestigationEnqueueResult, ...]:
        """Aggregate contradiction findings into tenant/topic queue entries."""

        grouped: dict[tuple[str, str], list[object]] = {}
        for finding in findings:
            tenant_id = str(_read_attr_or_key(finding, "tenant_id", ""))
            if not tenant_id:
                continue
            topic = _topic_from_finding(finding)
            grouped.setdefault((tenant_id, normalize_topic_key(topic)), []).append(finding)

        results: list[InvestigationEnqueueResult] = []
        for (tenant_id, _), group in sorted(grouped.items()):
            first = group[0]
            topic = _topic_from_finding(first)
            gap = max(_source_credibility_gap(finding) for finding in group)
            finding_ids = tuple(
                str(_read_attr_or_key(finding, "finding_id", "")) for finding in group
            )
            results.append(
                self.enqueue_topic(
                    InvestigationTopic(
                        tenant_id=tenant_id,
                        topic=topic,
                        contradiction_count=len(group),
                        source_credibility_gap=gap,
                        metadata={"finding_ids": finding_ids},
                    ),
                    now=now,
                )
            )
        return tuple(results)

    def pop_next(
        self,
        *,
        tenant_id: str | None = None,
        now: datetime | None = None,
        lease_owner: str = "investigation-queue",
    ) -> InvestigationPopResult:
        """Lease and return the highest-priority eligible investigation item."""

        if not self.config.enabled:
            return InvestigationPopResult(None, None, reason="queue_disabled")
        timestamp = now or datetime.utcnow()
        eligible = [
            item
            for item in self._items.values()
            if (tenant_id is None or item.tenant_id == tenant_id)
            and item.is_dispatchable_at(timestamp)
        ]
        if not eligible:
            return InvestigationPopResult(None, None, reason="empty")
        selected = sorted(eligible, key=_dispatch_sort_key)[0]
        leased_until = timestamp + self.config.lease_duration
        leased = replace(
            selected,
            status=InvestigationQueueStatus.LEASED,
            updated_at=timestamp,
            leased_until=leased_until,
            lease_owner=lease_owner,
            lease_count=selected.lease_count + 1,
        )
        self._items[leased.item_id] = leased
        dispatch = InvestigationDispatchMetadata(
            dispatch_id=stable_dispatch_id(leased, leased.lease_count),
            agent_kind=self.config.agent_kind,
            tenant_id=leased.tenant_id,
            topic=leased.topic,
            topic_key=leased.topic_key,
            priority_score=leased.priority_score,
            contradiction_count=leased.contradiction_count,
            source_credibility_gap=leased.source_credibility_gap,
            queue_item_id=leased.item_id,
            leased_until=leased_until,
            metadata={"lease_owner": lease_owner, "queue_status": leased.status.value},
        )
        return InvestigationPopResult(leased, dispatch)

    def state(self) -> InvestigationQueueState:
        """Return a stable queue state snapshot."""

        items = tuple(sorted(self._items.values(), key=_state_sort_key))
        return InvestigationQueueState(
            enabled=self.config.enabled,
            pending_count=sum(
                1 for item in items if item.status is InvestigationQueueStatus.PENDING
            ),
            leased_count=sum(1 for item in items if item.status is InvestigationQueueStatus.LEASED),
            completed_count=sum(
                1 for item in items if item.status is InvestigationQueueStatus.COMPLETED
            ),
            items=items,
        )

    def _cooldown_duplicate(
        self, topic: InvestigationTopic, now: datetime
    ) -> InvestigationQueueItem | None:
        cutoff = now - self.config.cooldown_window
        candidates = [
            item
            for item in self._items.values()
            if item.tenant_id == topic.tenant_id
            and item.topic_key == topic.topic_key
            and item.created_at >= cutoff
        ]
        if not candidates:
            return None
        return sorted(candidates, key=_state_sort_key)[-1]


def normalize_topic_key(topic: str) -> str:
    """Normalize a topic for deterministic tenant/topic deduplication."""

    normalized = re.sub(r"[^a-z0-9]+", "_", topic.casefold()).strip("_")
    return normalized or "topic"


def priority_score(contradiction_count: int, source_credibility_gap: float) -> float:
    """Return the required deterministic priority formula."""

    return contradiction_count * source_credibility_gap


def stable_investigation_item_id(topic: InvestigationTopic, created_at: datetime) -> str:
    """Return a stable durable id for an investigation queue item."""

    return _stable_id(
        "investigation-queue-item",
        topic.tenant_id,
        topic.topic_key,
        created_at.isoformat(),
        str(topic.contradiction_count),
        str(topic.source_credibility_gap),
    )


def stable_dispatch_id(item: InvestigationQueueItem, lease_count: int) -> str:
    """Return a stable dispatch id for one item lease."""

    return _stable_id("investigation-dispatch", item.item_id, str(lease_count))


def _dispatch_sort_key(item: InvestigationQueueItem) -> tuple[float, str, str, str]:
    return (-item.priority_score, item.created_at.isoformat(), item.topic_key, item.item_id)


def _state_sort_key(item: InvestigationQueueItem) -> tuple[str, str, str]:
    return (item.tenant_id, item.created_at.isoformat(), item.item_id)


def _topic_from_finding(finding: object) -> str:
    candidate = _read_attr_or_key(finding, "candidate_fact", None)
    if candidate is not None:
        subject = str(_read_attr_or_key(candidate, "subject", "")).strip()
        predicate = str(_read_attr_or_key(candidate, "predicate", "")).strip()
        if subject and predicate:
            return f"{subject} {predicate}"
    finding_id = str(_read_attr_or_key(finding, "finding_id", "contradiction"))
    return f"contradiction {finding_id}"


def _source_credibility_gap(finding: object) -> float:
    metadata = _read_attr_or_key(finding, "metadata", {})
    if isinstance(metadata, Mapping):
        explicit = metadata.get("source_credibility_gap")
        if isinstance(explicit, int | float) and not isinstance(explicit, bool):
            return max(float(explicit), 0.0)

    candidate = _read_attr_or_key(finding, "candidate_fact", None)
    conflicting = _read_attr_or_key(finding, "conflicting_fact", None)
    if candidate is not None and conflicting is not None:
        candidate_confidence = _float_or_none(_read_attr_or_key(candidate, "confidence", None))
        conflicting_confidence = _float_or_none(_read_attr_or_key(conflicting, "confidence", None))
        if candidate_confidence is not None and conflicting_confidence is not None:
            return abs(candidate_confidence - conflicting_confidence)
    score = _float_or_none(_read_attr_or_key(finding, "score", None))
    return score if score is not None else 0.0


def _read_attr_or_key(value: object, name: str, default: object) -> object:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _float_or_none(value: object) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int | float):
        return float(value)
    return None


def _stable_id(*parts: str) -> str:
    return str(uuid5(NAMESPACE_URL, ":".join(parts)))


def _validate_required_text(value: str, field_name: str) -> None:
    if not value or not value.strip():
        raise ValueError(f"{field_name} is required")


class AsyncAuditInvestigationQueue:
    """Durable investigation queue adapter backed by tenant-scoped audit events."""

    action = "graph.investigation_queue.item"

    def __init__(
        self,
        pool: Any,
        *,
        config: InvestigationQueueConfig | None = None,
    ) -> None:
        self.pool = pool
        self.config = config or InvestigationQueueConfig()

    def bind_connection(self, connection: Any) -> AsyncAuditInvestigationQueue:
        """Return a queue adapter that writes through an already tenant-bound connection."""

        return type(self)(connection, config=self.config)

    async def enqueue_topic(
        self,
        topic: InvestigationTopic,
        *,
        now: datetime | None = None,
    ) -> InvestigationEnqueueResult:
        queue = await self._load_queue(tenant_id=topic.tenant_id)
        result = queue.enqueue_topic(topic, now=now)
        if result.item is not None:
            await self._put_item(result.item, outcome="pending")
        return result

    async def enqueue_from_contradictions(
        self,
        findings: Iterable[object],
        *,
        now: datetime | None = None,
    ) -> tuple[InvestigationEnqueueResult, ...]:
        grouped: dict[str, list[object]] = {}
        for finding in findings:
            tenant_id = str(_read_attr_or_key(finding, "tenant_id", ""))
            if tenant_id:
                grouped.setdefault(tenant_id, []).append(finding)
        results: list[InvestigationEnqueueResult] = []
        for tenant_id, tenant_findings in sorted(grouped.items()):
            queue = await self._load_queue(tenant_id=tenant_id)
            tenant_results = queue.enqueue_from_contradictions(tenant_findings, now=now)
            for result in tenant_results:
                if result.item is not None:
                    await self._put_item(result.item, outcome="pending")
            results.extend(tenant_results)
        return tuple(results)

    async def pop_next(
        self,
        *,
        tenant_id: str | None = None,
        now: datetime | None = None,
        lease_owner: str = "investigation-queue",
    ) -> InvestigationPopResult:
        queue = await self._load_queue(tenant_id=tenant_id)
        result = queue.pop_next(tenant_id=tenant_id, now=now, lease_owner=lease_owner)
        if result.item is not None:
            await self._put_item(result.item, outcome=result.item.status.value)
        return result

    async def state(self, *, tenant_id: str | None = None) -> InvestigationQueueState:
        return (await self._load_queue(tenant_id=tenant_id)).state()

    async def _load_queue(self, *, tenant_id: str | None = None) -> InMemoryInvestigationQueue:
        rows = await self._fetch_item_rows(tenant_id=tenant_id)
        items = tuple(
            investigation_item_from_record(_metadata_payload(row).get("investigation_queue_item"))
            for row in rows
        )
        return InMemoryInvestigationQueue(items=items, config=self.config)

    async def _fetch_item_rows(self, *, tenant_id: str | None = None) -> Iterable[object]:
        if tenant_id is None:
            rows = await _fetch_tenant_rows(
                self.pool,
                self.config.default_tenant_id,
                """
                SELECT metadata
                FROM rag_audit_events
                WHERE action = $1
                ORDER BY created_at ASC, event_id ASC
                """,
                self.action,
            )
            return list(rows)
        rows = await _fetch_tenant_rows(
            self.pool,
            tenant_id,
            """
            SELECT metadata
            FROM rag_audit_events
            WHERE tenant_id = $1 AND action = $2
            ORDER BY created_at ASC, event_id ASC
            """,
            tenant_id,
            self.action,
        )
        return list(rows)

    async def _put_item(self, item: InvestigationQueueItem, *, outcome: str) -> None:
        from triple_hybrid_rag.contracts import ArtifactKind
        from triple_hybrid_rag.provenance import AsyncDBProvenanceRepository, AuditEvent

        repository = AsyncDBProvenanceRepository(_audit_repository_pool(self.pool, item.tenant_id))
        await repository.put_audit_event(
            AuditEvent(
                event_id=item.item_id,
                tenant_id=item.tenant_id,
                actor="investigation-queue",
                action=self.action,
                resource_type=ArtifactKind.RELATION,
                resource_id=item.item_id,
                outcome=outcome,
                created_at=item.updated_at,
                metadata={
                    "capability_id": "investigation_queue",
                    "investigation_queue_item": investigation_item_to_record(item),
                },
            )
        )


def _audit_repository_pool(pool: Any, tenant_id: str) -> Any:
    from triple_hybrid_rag.tenant import TenantScopedPool

    if hasattr(pool, "acquire"):
        return TenantScopedPool(pool, tenant_id)
    return pool


async def _fetch_tenant_rows(pool: Any, tenant_id: str, query: str, *args: object) -> Any:
    from triple_hybrid_rag.tenant import TenantScopedPool

    if hasattr(pool, "acquire"):
        return await TenantScopedPool(pool, tenant_id).fetch(query, *args)
    return await pool.fetch(query, *args)


def investigation_item_to_record(item: InvestigationQueueItem) -> dict[str, object]:
    return {
        "item_id": item.item_id,
        "tenant_id": item.tenant_id,
        "topic": item.topic,
        "topic_key": item.topic_key,
        "contradiction_count": item.contradiction_count,
        "source_credibility_gap": item.source_credibility_gap,
        "priority_score": item.priority_score,
        "status": item.status.value,
        "created_at": item.created_at.isoformat(),
        "updated_at": item.updated_at.isoformat(),
        "leased_until": item.leased_until.isoformat() if item.leased_until else None,
        "lease_owner": item.lease_owner,
        "lease_count": item.lease_count,
        "metadata": _jsonable(item.metadata),
    }


def investigation_item_from_record(record: object) -> InvestigationQueueItem:
    if not isinstance(record, Mapping):
        raise ValueError("investigation queue audit payload is missing")
    data = dict(record)
    leased_until = data.get("leased_until")
    metadata_obj = data.get("metadata")
    metadata = (
        {str(key): item for key, item in metadata_obj.items()}
        if isinstance(metadata_obj, Mapping)
        else {}
    )
    return InvestigationQueueItem(
        item_id=str(data.get("item_id") or ""),
        tenant_id=str(data.get("tenant_id") or ""),
        topic=str(data.get("topic") or ""),
        topic_key=str(data.get("topic_key") or ""),
        contradiction_count=int(data.get("contradiction_count") or 0),
        source_credibility_gap=float(data.get("source_credibility_gap") or 0.0),
        priority_score=float(data.get("priority_score") or 0.0),
        status=InvestigationQueueStatus(str(data.get("status") or "")),
        created_at=datetime.fromisoformat(str(data.get("created_at"))),
        updated_at=datetime.fromisoformat(str(data.get("updated_at"))),
        leased_until=datetime.fromisoformat(str(leased_until)) if leased_until else None,
        lease_owner=str(data.get("lease_owner")) if data.get("lease_owner") else None,
        lease_count=int(data.get("lease_count") or 0),
        metadata=metadata,
    )


def _metadata_payload(row: object) -> Mapping[str, object]:
    if isinstance(row, Mapping):
        raw = row.get("metadata")
    else:
        try:
            raw = row["metadata"]  # type: ignore[index]
        except (KeyError, TypeError, IndexError):
            raw = getattr(row, "metadata", None)
    if isinstance(raw, str):
        try:
            decoded = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        return decoded if isinstance(decoded, Mapping) else {}
    return raw if isinstance(raw, Mapping) else {}


def _jsonable(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_jsonable(item) for item in value]
    if isinstance(value, datetime):
        return value.isoformat()
    return value

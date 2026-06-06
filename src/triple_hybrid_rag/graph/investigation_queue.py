"""Dependency-light investigation queue for graph follow-up topics.

The queue persists topic-shaped investigation requests with deterministic
in-memory behavior for tests and a schema that maps directly to SQL storage.
Items are prioritized from contradiction evidence and leased for later agent
dispatch without invoking live agents or external services.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from enum import Enum
from types import MappingProxyType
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
            raise ValueError("priority_score must equal contradiction_count * source_credibility_gap")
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
            finding_ids = tuple(str(_read_attr_or_key(finding, "finding_id", "")) for finding in group)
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
            if (tenant_id is None or item.tenant_id == tenant_id) and item.is_dispatchable_at(timestamp)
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
            pending_count=sum(1 for item in items if item.status is InvestigationQueueStatus.PENDING),
            leased_count=sum(1 for item in items if item.status is InvestigationQueueStatus.LEASED),
            completed_count=sum(1 for item in items if item.status is InvestigationQueueStatus.COMPLETED),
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

"""Append-only event sourcing for graph fact lifecycle state.

Graph mutations are represented as immutable events. Queryable state is derived
by replaying tenant/topic-scoped event streams into deterministic projections,
so fact lifecycle changes never require deleting historical graph facts.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import Enum
from types import MappingProxyType
from uuid import NAMESPACE_URL, uuid5


class GraphEventType(str, Enum):
    """Supported append-only graph fact event types."""

    FACT_ADDED = "FACT_ADDED"
    CONTESTED = "CONTESTED"
    OVERRIDDEN = "OVERRIDDEN"
    EXPIRED = "EXPIRED"
    PINNED = "PINNED"


class GraphFactState(str, Enum):
    """Materialized lifecycle states derived from graph events."""

    ACTIVE = "active"
    CONTESTED = "contested"
    OVERRIDDEN = "overridden"
    EXPIRED = "expired"
    PINNED = "pinned"


@dataclass(frozen=True)
class GraphFactEvent:
    """One immutable graph fact lifecycle event.

    Args:
        tenant_id: Tenant that owns the event and fact.
        topic_id: Topic or graph partition used for deterministic replay.
        fact_id: Stable identifier of the affected graph fact.
        event_type: Lifecycle event type.
        occurred_at: Explicit event timestamp used for replay ordering.
        actor: Human, service, or policy actor that emitted the event.
        source_id: Evidence/source identifier backing the event.
        confidence: Event confidence in the unit interval.
        payload: Type-specific event data.
        metadata: Additional audit metadata.
        sequence: Optional monotonic sequence used to break timestamp ties.
        event_id: Optional durable event id. When omitted, a stable id is derived.
    """

    tenant_id: str
    topic_id: str
    fact_id: str
    event_type: GraphEventType
    occurred_at: datetime
    actor: str
    source_id: str
    confidence: float
    payload: Mapping[str, object] = field(default_factory=dict)
    metadata: Mapping[str, object] = field(default_factory=dict)
    sequence: int = 0
    event_id: str = ""

    def __post_init__(self) -> None:
        _validate_required_text(self.tenant_id, "tenant_id")
        _validate_required_text(self.topic_id, "topic_id")
        _validate_required_text(self.fact_id, "fact_id")
        _validate_required_text(self.actor, "actor")
        _validate_required_text(self.source_id, "source_id")
        _validate_unit_interval(self.confidence, "confidence")
        if self.sequence < 0:
            raise ValueError("sequence must be greater than or equal to 0")
        event_type = _resolve_event_type(self.event_type)
        _validate_payload(event_type, self.payload)
        object.__setattr__(self, "event_type", event_type)
        object.__setattr__(self, "payload", MappingProxyType(dict(self.payload)))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))
        if not self.event_id:
            object.__setattr__(self, "event_id", stable_graph_event_id(self))
        else:
            _validate_required_text(self.event_id, "event_id")

    @property
    def replay_key(self) -> tuple[str, str, str, int, str]:
        """Return the deterministic ordering key used by projection replay."""

        return (
            self.occurred_at.isoformat(),
            self.tenant_id,
            self.topic_id,
            self.sequence,
            self.event_id,
        )

    @property
    def audit_metadata(self) -> Mapping[str, object]:
        """Return claim-chain-compatible metadata for audit ingestion."""

        return MappingProxyType(
            {
                "event_id": self.event_id,
                "tenant_id": self.tenant_id,
                "topic_id": self.topic_id,
                "fact_id": self.fact_id,
                "event_type": self.event_type.value,
                "actor": self.actor,
                "source_id": self.source_id,
                "confidence": self.confidence,
                "occurred_at": self.occurred_at.isoformat(),
            }
        )


@dataclass(frozen=True)
class GraphFactProjection:
    """Current materialized graph fact state derived from event replay."""

    tenant_id: str
    topic_id: str
    fact_id: str
    subject: str
    predicate: str
    object_value: str
    confidence: float
    state: GraphFactState
    t_valid: datetime
    t_learned: datetime
    last_event_id: str
    last_event_at: datetime
    pinned: bool = False
    source_ids: tuple[str, ...] = ()
    superseded_by_fact_id: str | None = None
    expired_at: datetime | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_unit_interval(self.confidence, "confidence")
        object.__setattr__(self, "state", _resolve_fact_state(self.state))
        object.__setattr__(self, "source_ids", tuple(sorted(set(self.source_ids))))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def is_query_visible(self) -> bool:
        """Return whether graph queries should consume this projected fact."""

        return self.state in {
            GraphFactState.ACTIVE,
            GraphFactState.CONTESTED,
            GraphFactState.PINNED,
        }

    @property
    def graph_query_metadata(self) -> Mapping[str, object]:
        """Return projection metadata suitable for graph query adapters."""

        return MappingProxyType(
            {
                "tenant_id": self.tenant_id,
                "topic_id": self.topic_id,
                "fact_id": self.fact_id,
                "state": self.state.value,
                "confidence": self.confidence,
                "pinned": self.pinned,
                "source_ids": self.source_ids,
                "last_event_id": self.last_event_id,
                "last_event_at": self.last_event_at.isoformat(),
                "t_valid": self.t_valid.isoformat(),
                "t_learned": self.t_learned.isoformat(),
            }
        )


class InMemoryEventSourcedGraph:
    """Dependency-light append-only event store with materialized projections."""

    def __init__(self, events: Iterable[GraphFactEvent] | None = None) -> None:
        self._events: list[GraphFactEvent] = []
        self._projections: dict[tuple[str, str, str], GraphFactProjection] = {}
        for event in events or ():
            self.append_event(event)

    @property
    def events(self) -> tuple[GraphFactEvent, ...]:
        """Return the append-only event log in append order."""

        return tuple(self._events)

    def append_event(self, event: GraphFactEvent) -> GraphFactProjection | None:
        """Append one event and update the materialized projection.

        Args:
            event: Validated graph lifecycle event.

        Returns:
            The updated projection for the event's fact, or ``None`` when a
            lifecycle event references a fact that has not been added yet.

        Raises:
            ValueError: If the event id already exists in the append-only log.
        """

        if any(existing.event_id == event.event_id for existing in self._events):
            raise ValueError("graph event already appended")
        self._events.append(event)
        topic_projection = replay_events(
            self._events,
            topic_id=event.topic_id,
            tenant_id=event.tenant_id,
        )
        self._replace_topic_projection(event.tenant_id, event.topic_id, topic_projection)
        return self._projections.get((event.tenant_id, event.topic_id, event.fact_id))

    def replay_events(
        self, topic_id: str, tenant_id: str | None = None
    ) -> tuple[GraphFactProjection, ...]:
        """Reconstruct current state for one topic from the event stream."""

        return replay_events(self._events, topic_id=topic_id, tenant_id=tenant_id)

    def projection_for_fact(
        self, *, tenant_id: str, topic_id: str, fact_id: str
    ) -> GraphFactProjection | None:
        """Return the current projection for one fact if present."""

        return self._projections.get((tenant_id, topic_id, fact_id))

    def projections_for_topic(
        self, *, tenant_id: str, topic_id: str, visible_only: bool = False
    ) -> tuple[GraphFactProjection, ...]:
        """Return materialized projections for graph query consumers."""

        projections = [
            projection
            for (stored_tenant, stored_topic, _), projection in self._projections.items()
            if stored_tenant == tenant_id and stored_topic == topic_id
        ]
        if visible_only:
            projections = [projection for projection in projections if projection.is_query_visible]
        return tuple(sorted(projections, key=_projection_sort_key))

    def search_projections(
        self,
        keywords: Iterable[str],
        *,
        tenant_id: str,
        topic_id: str,
        visible_only: bool = True,
        limit: int = 50,
    ) -> tuple[GraphFactProjection, ...]:
        """Return tenant/topic-scoped projections matching simple graph keywords."""

        normalized_keywords = _normalized_keywords(keywords)
        if not normalized_keywords:
            return ()
        projections = self.projections_for_topic(
            tenant_id=tenant_id,
            topic_id=topic_id,
            visible_only=visible_only,
        )
        matches = [
            projection
            for projection in projections
            if projection_matches_keywords(projection, normalized_keywords)
        ]
        return tuple(matches[: max(0, limit)])

    def _replace_topic_projection(
        self,
        tenant_id: str,
        topic_id: str,
        projections: tuple[GraphFactProjection, ...],
    ) -> None:
        topic_keys = [
            key for key in self._projections if key[0] == tenant_id and key[1] == topic_id
        ]
        for key in topic_keys:
            del self._projections[key]
        for projection in projections:
            self._projections[(tenant_id, topic_id, projection.fact_id)] = projection


def replay_events(
    events: Iterable[GraphFactEvent],
    topic_id: str,
    tenant_id: str | None = None,
) -> tuple[GraphFactProjection, ...]:
    """Replay topic-scoped graph events into deterministic current projections.

    Args:
        events: Append-only graph fact events in any iterable order.
        topic_id: Topic to reconstruct.
        tenant_id: Optional tenant scope. When omitted, all tenants for the topic
            are replayed independently and returned together.

    Returns:
        Current fact projections sorted deterministically by tenant, topic,
        subject, predicate, object, and fact id.
    """

    _validate_required_text(topic_id, "topic_id")
    projections: dict[tuple[str, str, str], GraphFactProjection] = {}
    scoped_events = sorted(
        (
            event
            for event in events
            if event.topic_id == topic_id and (tenant_id is None or event.tenant_id == tenant_id)
        ),
        key=lambda event: event.replay_key,
    )
    for event in scoped_events:
        key = (event.tenant_id, event.topic_id, event.fact_id)
        projection = projections.get(key)
        next_projection = _apply_event_to_projection(projection, event)
        if next_projection is not None:
            projections[key] = next_projection
    return tuple(sorted(projections.values(), key=_projection_sort_key))


def graph_fact_event(
    *,
    tenant_id: str,
    topic_id: str,
    fact_id: str,
    event_type: GraphEventType | str,
    occurred_at: datetime,
    actor: str,
    source_id: str,
    confidence: float,
    payload: Mapping[str, object] | None = None,
    metadata: Mapping[str, object] | None = None,
    sequence: int = 0,
) -> GraphFactEvent:
    """Create a validated event with a stable deterministic event id."""

    return GraphFactEvent(
        tenant_id=tenant_id,
        topic_id=topic_id,
        fact_id=fact_id,
        event_type=_resolve_event_type(event_type),
        occurred_at=occurred_at,
        actor=actor,
        source_id=source_id,
        confidence=confidence,
        payload=MappingProxyType(dict(payload or {})),
        metadata=MappingProxyType(dict(metadata or {})),
        sequence=sequence,
    )


def projection_matches_keywords(
    projection: GraphFactProjection,
    keywords: Iterable[str],
) -> bool:
    """Return whether subject, predicate, or object text contains any keyword."""

    searchable_text = " ".join(
        (projection.subject, projection.predicate, projection.object_value)
    ).casefold()
    return any(keyword in searchable_text for keyword in _normalized_keywords(keywords))


def stable_graph_event_id(event: GraphFactEvent) -> str:
    """Return a stable UUIDv5 event id from immutable event fields."""

    return str(
        uuid5(
            NAMESPACE_URL,
            ":".join(
                (
                    "graph-event",
                    event.tenant_id,
                    event.topic_id,
                    event.fact_id,
                    _resolve_event_type(event.event_type).value,
                    event.occurred_at.isoformat(),
                    event.actor,
                    event.source_id,
                    str(event.sequence),
                )
            ),
        )
    )


def _apply_event_to_projection(
    projection: GraphFactProjection | None, event: GraphFactEvent
) -> GraphFactProjection | None:
    if event.event_type is GraphEventType.FACT_ADDED:
        subject = _payload_text(event.payload, "subject")
        predicate = _payload_text(event.payload, "predicate")
        object_value = _payload_text(event.payload, "object_value")
        t_valid = _payload_datetime(event.payload.get("t_valid"), default=event.occurred_at)
        t_learned = _payload_datetime(event.payload.get("t_learned"), default=event.occurred_at)
        return GraphFactProjection(
            tenant_id=event.tenant_id,
            topic_id=event.topic_id,
            fact_id=event.fact_id,
            subject=subject,
            predicate=predicate,
            object_value=object_value,
            confidence=event.confidence,
            state=GraphFactState.ACTIVE,
            t_valid=t_valid,
            t_learned=t_learned,
            last_event_id=event.event_id,
            last_event_at=event.occurred_at,
            pinned=False,
            source_ids=(event.source_id,),
            metadata=_merged_metadata(event, projection),
        )

    if projection is None:
        return None

    next_state = _state_for_event(event.event_type)
    source_ids = tuple(sorted({*projection.source_ids, event.source_id}))
    metadata = _merged_metadata(event, projection)
    superseded_by_fact_id = projection.superseded_by_fact_id
    expired_at = projection.expired_at
    pinned = projection.pinned
    if event.event_type is GraphEventType.OVERRIDDEN:
        superseded_by_fact_id = _payload_text(event.payload, "superseded_by_fact_id")
    elif event.event_type is GraphEventType.EXPIRED:
        expired_at = event.occurred_at
    elif event.event_type is GraphEventType.PINNED:
        pinned = True
    return replace(
        projection,
        confidence=event.confidence,
        state=next_state,
        last_event_id=event.event_id,
        last_event_at=event.occurred_at,
        pinned=pinned,
        source_ids=source_ids,
        superseded_by_fact_id=superseded_by_fact_id,
        expired_at=expired_at,
        metadata=metadata,
    )


def _merged_metadata(
    event: GraphFactEvent, projection: GraphFactProjection | None
) -> Mapping[str, object]:
    metadata = dict(projection.metadata if projection is not None else {})
    metadata.update(event.metadata)
    metadata.update(
        {
            "last_event_type": event.event_type.value,
            "last_actor": event.actor,
            "last_source_id": event.source_id,
            "event_payload": dict(event.payload),
        }
    )
    return MappingProxyType(metadata)


def _state_for_event(event_type: GraphEventType) -> GraphFactState:
    if event_type is GraphEventType.CONTESTED:
        return GraphFactState.CONTESTED
    if event_type is GraphEventType.OVERRIDDEN:
        return GraphFactState.OVERRIDDEN
    if event_type is GraphEventType.EXPIRED:
        return GraphFactState.EXPIRED
    if event_type is GraphEventType.PINNED:
        return GraphFactState.PINNED
    return GraphFactState.ACTIVE


def _validate_payload(event_type: GraphEventType, payload: Mapping[str, object]) -> None:
    if event_type is GraphEventType.FACT_ADDED:
        for key in ("subject", "predicate", "object_value"):
            _validate_required_text(payload.get(key), f"payload[{key!r}]")
    elif event_type is GraphEventType.OVERRIDDEN:
        _validate_required_text(
            payload.get("superseded_by_fact_id"), "payload['superseded_by_fact_id']"
        )


def _payload_text(payload: Mapping[str, object], key: str) -> str:
    value = payload.get(key)
    _validate_required_text(value, f"payload[{key!r}]")
    return str(value)


def _payload_datetime(value: object, *, default: datetime) -> datetime:
    if value is None:
        return default
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        return datetime.fromisoformat(value)
    raise ValueError("timestamp payload values must be datetime or ISO strings")


def _projection_sort_key(
    projection: GraphFactProjection,
) -> tuple[str, str, str, str, str, str]:
    return (
        projection.tenant_id,
        projection.topic_id,
        projection.subject.casefold(),
        projection.predicate.casefold(),
        projection.object_value.casefold(),
        projection.fact_id,
    )


def _normalized_keywords(keywords: Iterable[str]) -> tuple[str, ...]:
    return tuple(keyword.casefold() for keyword in keywords if keyword.strip())


def _resolve_event_type(event_type: GraphEventType | str) -> GraphEventType:
    if isinstance(event_type, GraphEventType):
        return event_type
    try:
        return GraphEventType(str(event_type))
    except ValueError as exc:
        supported = ", ".join(item.value for item in GraphEventType)
        raise ValueError(f"unsupported graph event type: {event_type!r}; expected {supported}") from exc


def _resolve_fact_state(state: GraphFactState | str) -> GraphFactState:
    if isinstance(state, GraphFactState):
        return state
    try:
        return GraphFactState(str(state))
    except ValueError as exc:
        supported = ", ".join(item.value for item in GraphFactState)
        raise ValueError(f"unsupported graph fact state: {state!r}; expected {supported}") from exc


def _validate_required_text(value: object, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} is required")


def _validate_unit_interval(value: float, field_name: str) -> None:
    if value < 0.0 or value > 1.0:
        raise ValueError(f"{field_name} must be between 0.0 and 1.0")

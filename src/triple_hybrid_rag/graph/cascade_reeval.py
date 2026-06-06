"""Cascade re-evaluation for dependent graph facts.

The service tracks tenant-scoped fact dependency edges and produces deterministic
breadth-first re-evaluation records for downstream facts when an upstream fact is
updated, contested, or promoted.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from types import MappingProxyType
from uuid import NAMESPACE_URL, uuid5

from triple_hybrid_rag.graph.voting import FactVoteOutcome, VoteTallyResult


class CascadeTriggerType(str, Enum):
    """Events that can trigger downstream fact re-evaluation."""

    FACT_UPDATED = "fact_updated"
    FACT_CONTESTED = "fact_contested"
    FACT_PROMOTED = "fact_promoted"
    BLIND_VOTE_OUTCOME = "blind_vote_outcome"


@dataclass(frozen=True)
class CascadeReevalConfig:
    """Configuration for downstream traversal and scoring.

    Args:
        max_depth: Maximum number of dependency hops to traverse.
        hop_confidence_decay: Multiplicative confidence decay applied for each hop.
        min_dependency_confidence: Lowest dependency edge confidence accepted.
    """

    max_depth: int = 3
    hop_confidence_decay: float = 0.85
    min_dependency_confidence: float = 0.0

    def __post_init__(self) -> None:
        if self.max_depth < 0:
            raise ValueError("max_depth must be greater than or equal to 0")
        _validate_unit_interval(self.hop_confidence_decay, "hop_confidence_decay")
        _validate_unit_interval(self.min_dependency_confidence, "min_dependency_confidence")


@dataclass(frozen=True)
class FactDependency:
    """Directed dependency between an upstream fact and a downstream fact."""

    tenant_id: str
    upstream_fact_id: str
    downstream_fact_id: str
    dependency_type: str = "depends_on"
    confidence: float = 1.0
    created_at: datetime | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.upstream_fact_id == self.downstream_fact_id:
            raise ValueError("fact dependency cannot point to itself")
        _validate_unit_interval(self.confidence, "confidence")

    @property
    def dependency_id(self) -> str:
        """Return a stable dependency id for durable persistence and audit."""

        return _stable_id(
            "fact-dependency",
            self.tenant_id,
            self.upstream_fact_id,
            self.downstream_fact_id,
            self.dependency_type,
        )


@dataclass(frozen=True)
class CascadeTrigger:
    """Normalized event that initiates cascade re-evaluation."""

    tenant_id: str
    fact_id: str
    trigger_type: CascadeTriggerType
    event_id: str
    occurred_at: datetime
    base_confidence: float = 1.0
    reason: str = "fact_changed"
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_unit_interval(self.base_confidence, "base_confidence")


@dataclass(frozen=True)
class CascadeReevaluationRecord:
    """Audit-ready downstream re-evaluation work item."""

    record_id: str
    tenant_id: str
    root_fact_id: str
    fact_id: str
    trigger_type: CascadeTriggerType
    trigger_event_id: str
    dependency_path: tuple[str, ...]
    dependency_types: tuple[str, ...]
    depth: int
    base_confidence: float
    dependency_confidence: float
    reevaluation_confidence: float
    reason: str
    created_at: datetime
    metadata: Mapping[str, object] = field(default_factory=dict)

    @property
    def claim_chain_metadata(self) -> Mapping[str, object]:
        """Return event-sourcing-compatible metadata for later claim-chain ingestion."""

        return MappingProxyType(
            {
                "tenant_id": self.tenant_id,
                "owner_type": "fact_reevaluation",
                "owner_id": self.record_id,
                "source_type": self.trigger_type.value,
                "source_event_id": self.trigger_event_id,
                "root_fact_id": self.root_fact_id,
                "target_fact_id": self.fact_id,
                "dependency_path": self.dependency_path,
                "dependency_types": self.dependency_types,
                "depth": self.depth,
                "confidence": self.reevaluation_confidence,
                "reason": self.reason,
            }
        )


class InMemoryFactDependencyStore:
    """Dependency-light tenant-scoped fact dependency store."""

    def __init__(self) -> None:
        self._dependencies: dict[str, FactDependency] = {}

    def add_dependency(self, dependency: FactDependency) -> FactDependency:
        """Store or replace one dependency edge by stable id."""

        self._dependencies[dependency.dependency_id] = dependency
        return dependency

    def downstream_dependencies(self, *, tenant_id: str, upstream_fact_id: str) -> tuple[FactDependency, ...]:
        """Return deterministic downstream dependencies for one upstream fact."""

        return tuple(
            sorted(
                (
                    dependency
                    for dependency in self._dependencies.values()
                    if dependency.tenant_id == tenant_id
                    and dependency.upstream_fact_id == upstream_fact_id
                ),
                key=lambda dependency: (
                    dependency.downstream_fact_id,
                    dependency.dependency_type,
                    dependency.dependency_id,
                ),
            )
        )

    def dependencies_for_tenant(self, tenant_id: str) -> tuple[FactDependency, ...]:
        """Return all dependencies for a tenant in deterministic order."""

        return tuple(
            sorted(
                (
                    dependency
                    for dependency in self._dependencies.values()
                    if dependency.tenant_id == tenant_id
                ),
                key=lambda dependency: (
                    dependency.upstream_fact_id,
                    dependency.downstream_fact_id,
                    dependency.dependency_type,
                ),
            )
        )


class CascadeReevaluationService:
    """Create deterministic downstream re-evaluation records from fact events."""

    def __init__(
        self,
        store: InMemoryFactDependencyStore | None = None,
        config: CascadeReevalConfig | None = None,
    ) -> None:
        self.store = store or InMemoryFactDependencyStore()
        self.config = config or CascadeReevalConfig()

    def add_dependency(self, dependency: FactDependency) -> FactDependency:
        """Register one downstream dependency edge."""

        return self.store.add_dependency(dependency)

    def reevaluate_from_fact_update(
        self,
        *,
        tenant_id: str,
        fact_id: str,
        event_id: str,
        occurred_at: datetime,
        base_confidence: float,
        metadata: Mapping[str, object] | None = None,
    ) -> tuple[CascadeReevaluationRecord, ...]:
        """Re-evaluate downstream facts after an upstream fact update."""

        trigger = CascadeTrigger(
            tenant_id=tenant_id,
            fact_id=fact_id,
            trigger_type=CascadeTriggerType.FACT_UPDATED,
            event_id=event_id,
            occurred_at=occurred_at,
            base_confidence=base_confidence,
            reason="upstream_fact_updated",
            metadata=MappingProxyType(dict(metadata or {})),
        )
        return self.reevaluate(trigger)

    def reevaluate_from_fact_promotion(
        self,
        *,
        tenant_id: str,
        fact_id: str,
        event_id: str,
        occurred_at: datetime,
        confidence: float,
        metadata: Mapping[str, object] | None = None,
    ) -> tuple[CascadeReevaluationRecord, ...]:
        """Re-evaluate downstream facts after fact promotion creates canonical state."""

        trigger = CascadeTrigger(
            tenant_id=tenant_id,
            fact_id=fact_id,
            trigger_type=CascadeTriggerType.FACT_PROMOTED,
            event_id=event_id,
            occurred_at=occurred_at,
            base_confidence=confidence,
            reason="upstream_fact_promoted",
            metadata=MappingProxyType(dict(metadata or {})),
        )
        return self.reevaluate(trigger)

    def reevaluate_from_vote_tally(
        self,
        tally: VoteTallyResult,
    ) -> tuple[CascadeReevaluationRecord, ...]:
        """Re-evaluate downstream facts from a Task 8.1 blind voting tally."""

        reason_by_outcome = {
            FactVoteOutcome.ACCEPTED: "blind_vote_accepted",
            FactVoteOutcome.REJECTED: "blind_vote_rejected",
            FactVoteOutcome.CONTESTED: "blind_vote_contested",
        }
        trigger_type = (
            CascadeTriggerType.FACT_CONTESTED
            if tally.outcome is FactVoteOutcome.CONTESTED
            else CascadeTriggerType.BLIND_VOTE_OUTCOME
        )
        trigger = CascadeTrigger(
            tenant_id=tally.tenant_id,
            fact_id=tally.fact_id,
            trigger_type=trigger_type,
            event_id=tally.audit_event_id,
            occurred_at=tally.tally_timestamp,
            base_confidence=_confidence_from_tally(tally),
            reason=reason_by_outcome[tally.outcome],
            metadata=MappingProxyType(
                {
                    "fact_type": tally.fact_type,
                    "outcome": tally.outcome.value,
                    "threshold": tally.threshold,
                    "support_ratio": tally.support_ratio,
                    "reject_ratio": tally.reject_ratio,
                    "claim_chain_records": tally.claim_chain_records,
                }
            ),
        )
        return self.reevaluate(trigger)

    def reevaluate(self, trigger: CascadeTrigger) -> tuple[CascadeReevaluationRecord, ...]:
        """Traverse downstream dependencies breadth-first and emit work records."""

        if self.config.max_depth == 0:
            return ()

        records: list[CascadeReevaluationRecord] = []
        visited_facts = {trigger.fact_id}
        queue: deque[tuple[str, tuple[str, ...], tuple[str, ...], float, int]] = deque(
            [(trigger.fact_id, (trigger.fact_id,), (), 1.0, 0)]
        )

        while queue:
            upstream_fact_id, path, dependency_types, cumulative_confidence, depth = queue.popleft()
            if depth >= self.config.max_depth:
                continue

            for dependency in self.store.downstream_dependencies(
                tenant_id=trigger.tenant_id,
                upstream_fact_id=upstream_fact_id,
            ):
                if dependency.confidence < self.config.min_dependency_confidence:
                    continue
                if dependency.downstream_fact_id in visited_facts:
                    continue

                next_depth = depth + 1
                next_path = (*path, dependency.downstream_fact_id)
                next_dependency_types = (*dependency_types, dependency.dependency_type)
                next_cumulative = cumulative_confidence * dependency.confidence
                reevaluation_confidence = _clamp_confidence(
                    trigger.base_confidence
                    * next_cumulative
                    * (self.config.hop_confidence_decay**next_depth)
                )
                record = self._record_for_dependency(
                    trigger=trigger,
                    fact_id=dependency.downstream_fact_id,
                    dependency_path=next_path,
                    dependency_types=next_dependency_types,
                    depth=next_depth,
                    dependency_confidence=next_cumulative,
                    reevaluation_confidence=reevaluation_confidence,
                    dependency=dependency,
                )
                records.append(record)
                visited_facts.add(dependency.downstream_fact_id)
                queue.append(
                    (
                        dependency.downstream_fact_id,
                        next_path,
                        next_dependency_types,
                        next_cumulative,
                        next_depth,
                    )
                )

        return tuple(records)

    def _record_for_dependency(
        self,
        *,
        trigger: CascadeTrigger,
        fact_id: str,
        dependency_path: tuple[str, ...],
        dependency_types: tuple[str, ...],
        depth: int,
        dependency_confidence: float,
        reevaluation_confidence: float,
        dependency: FactDependency,
    ) -> CascadeReevaluationRecord:
        record_id = _stable_id(
            "cascade-reeval",
            trigger.tenant_id,
            trigger.event_id,
            fact_id,
            "/".join(dependency_path),
        )
        return CascadeReevaluationRecord(
            record_id=record_id,
            tenant_id=trigger.tenant_id,
            root_fact_id=trigger.fact_id,
            fact_id=fact_id,
            trigger_type=trigger.trigger_type,
            trigger_event_id=trigger.event_id,
            dependency_path=dependency_path,
            dependency_types=dependency_types,
            depth=depth,
            base_confidence=trigger.base_confidence,
            dependency_confidence=_clamp_confidence(dependency_confidence),
            reevaluation_confidence=reevaluation_confidence,
            reason=trigger.reason,
            created_at=trigger.occurred_at,
            metadata=MappingProxyType(
                {
                    "root_trigger_metadata": trigger.metadata,
                    "last_dependency_id": dependency.dependency_id,
                    "last_dependency_metadata": dependency.metadata,
                    "cascade_contract": "cascade-reevaluation/v1",
                }
            ),
        )


def _confidence_from_tally(tally: VoteTallyResult) -> float:
    if tally.outcome is FactVoteOutcome.ACCEPTED:
        return _clamp_confidence(tally.support_ratio)
    if tally.outcome is FactVoteOutcome.REJECTED:
        return _clamp_confidence(tally.reject_ratio)
    return _clamp_confidence(1.0 - abs(tally.support_ratio - tally.reject_ratio))


def _stable_id(prefix: str, *parts: str) -> str:
    return f"{prefix}:{uuid5(NAMESPACE_URL, ':'.join(parts))}"


def _validate_unit_interval(value: float, field_name: str) -> None:
    if value < 0.0 or value > 1.0:
        raise ValueError(f"{field_name} must be between 0.0 and 1.0")


def _clamp_confidence(value: float) -> float:
    return max(0.0, min(1.0, float(value)))

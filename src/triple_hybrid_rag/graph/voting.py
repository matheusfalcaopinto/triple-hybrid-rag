"""Blind source voting for candidate graph facts.

The protocol records source ballots without exposing other votes during submission.
Tallies are explicit, deterministic operations that apply source credibility weights,
fact-type thresholds, and time decay to produce auditable fact outcomes.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from importlib import import_module
from types import MappingProxyType
from typing import Any
from uuid import NAMESPACE_URL, uuid5


class VoteChoice(str, Enum):
    """Supported blind ballot choices."""

    SUPPORT = "support"
    REJECT = "reject"
    ABSTAIN = "abstain"


class FactVoteOutcome(str, Enum):
    """Possible outcomes after tallying blind source votes."""

    ACCEPTED = "accepted"
    REJECTED = "rejected"
    CONTESTED = "contested"


def _default_temporal_decay_policy() -> Any:
    return import_module("triple_hybrid_rag.graph.temporal_decay").TemporalDecayPolicy()


@dataclass(frozen=True)
class BlindVotingConfig:
    """Configuration for weighted blind voting.

    Args:
        source_weights: Per-source credibility weights. Unknown sources use
            ``default_source_weight``.
        supermajority_thresholds: Optional per fact-type acceptance thresholds.
        default_supermajority_threshold: Threshold used when no fact-type override exists.
        default_source_weight: Weight assigned to unknown sources.
        evidence_half_life: Time period after which a vote contributes half of its weight.
        temporal_decay_policy: Optional fact-confidence temporal decay policy.
        default_information_type: Safe information type used when callers do not provide one.
    """

    source_weights: Mapping[str, float] = field(default_factory=dict)
    supermajority_thresholds: Mapping[str, float] = field(default_factory=dict)
    default_supermajority_threshold: float = 0.67
    default_source_weight: float = 1.0
    evidence_half_life: timedelta = timedelta(days=30)
    temporal_decay_policy: Any = field(default_factory=_default_temporal_decay_policy)
    default_information_type: str = "structural"

    def __post_init__(self) -> None:
        _validate_positive_weight(self.default_source_weight, "default_source_weight")
        if self.evidence_half_life.total_seconds() <= 0:
            raise ValueError("evidence_half_life must be positive")
        _validate_threshold(self.default_supermajority_threshold, "default_supermajority_threshold")
        for source_id, weight in self.source_weights.items():
            _validate_positive_weight(weight, f"source_weights[{source_id!r}]")
        for fact_type, threshold in self.supermajority_thresholds.items():
            _validate_threshold(threshold, f"supermajority_thresholds[{fact_type!r}]")
        _resolve_information_type_value(self.default_information_type)

    def source_weight(self, source_id: str) -> float:
        """Return the configured credibility weight for a source."""

        return float(self.source_weights.get(source_id, self.default_source_weight))

    def threshold_for(self, fact_type: str) -> float:
        """Return the supermajority threshold for a fact type."""

        return float(
            self.supermajority_thresholds.get(fact_type, self.default_supermajority_threshold)
        )


@dataclass(frozen=True)
class BlindVoteBallot:
    """A source's private vote on one fact."""

    tenant_id: str
    fact_id: str
    fact_type: str
    source_id: str
    choice: VoteChoice
    submitted_at: datetime
    evidence_id: str | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)

    @property
    def ballot_id(self) -> str:
        """Return a stable ballot id derived from immutable ballot fields."""

        return _stable_id(
            "blind-vote-ballot",
            self.tenant_id,
            self.fact_id,
            self.fact_type,
            self.source_id,
            self.choice.value,
            self.submitted_at.isoformat(),
        )


@dataclass(frozen=True)
class BlindVoteReceipt:
    """Receipt returned after submitting a blind vote.

    The receipt intentionally excludes current tally details and other source votes.
    """

    ballot_id: str
    tenant_id: str
    fact_id: str
    source_id: str
    submitted_at: datetime
    audit_event_id: str


@dataclass(frozen=True)
class VotingAuditRecord:
    """Inspectable append-only audit record for ballot and tally events."""

    event_id: str
    tenant_id: str
    fact_id: str
    action: str
    actor: str
    outcome: str
    created_at: datetime
    metadata: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class VoteTallyResult:
    """Weighted outcome of explicitly tallying a fact's blind votes."""

    tenant_id: str
    fact_id: str
    fact_type: str
    outcome: FactVoteOutcome
    threshold: float
    support_score: float
    reject_score: float
    abstain_score: float
    support_ratio: float
    reject_ratio: float
    tally_timestamp: datetime
    ballot_count: int
    audit_event_id: str
    claim_chain_records: tuple[Mapping[str, object], ...]
    metadata: Mapping[str, object] = field(default_factory=dict)

    @property
    def is_accepted(self) -> bool:
        """Return whether the tally accepted the fact."""

        return self.outcome is FactVoteOutcome.ACCEPTED


class BlindVotingProtocol:
    """Dependency-light blind voting service for candidate facts.

    Ballot submission stores the vote and returns only a receipt. Callers must use
    ``tally_fact`` explicitly to reveal aggregate outcomes.
    """

    def __init__(self, config: BlindVotingConfig | None = None) -> None:
        self.config = config or BlindVotingConfig()
        self._ballots: dict[tuple[str, str, str], BlindVoteBallot] = {}
        self._audit_records: list[VotingAuditRecord] = []

    def cast_vote(self, ballot: BlindVoteBallot) -> BlindVoteReceipt:
        """Store one blind ballot and return a non-tally receipt.

        Args:
            ballot: Source ballot to store.

        Returns:
            A receipt that confirms only the submitter's ballot metadata.

        Raises:
            ValueError: If the same source already voted on the same fact.
        """

        key = (ballot.tenant_id, ballot.fact_id, ballot.source_id)
        if key in self._ballots:
            raise ValueError("source has already submitted a blind ballot for this fact")

        self._ballots[key] = ballot
        audit_event_id = _stable_id("blind-vote-audit", ballot.ballot_id, "submit")
        self._audit_records.append(
            VotingAuditRecord(
                event_id=audit_event_id,
                tenant_id=ballot.tenant_id,
                fact_id=ballot.fact_id,
                action="ballot_submitted",
                actor=ballot.source_id,
                outcome="stored",
                created_at=ballot.submitted_at,
                metadata=MappingProxyType(
                    {
                        "ballot_id": ballot.ballot_id,
                        "fact_type": ballot.fact_type,
                        "choice": ballot.choice.value,
                        "evidence_id": ballot.evidence_id,
                    }
                ),
            )
        )
        return BlindVoteReceipt(
            ballot_id=ballot.ballot_id,
            tenant_id=ballot.tenant_id,
            fact_id=ballot.fact_id,
            source_id=ballot.source_id,
            submitted_at=ballot.submitted_at,
            audit_event_id=audit_event_id,
        )

    def tally_fact(
        self,
        *,
        tenant_id: str,
        fact_id: str,
        fact_type: str,
        tally_timestamp: datetime,
        information_type: str | None = None,
        fact_timestamp: datetime | None = None,
    ) -> VoteTallyResult:
        """Tally blind ballots for a fact at a deterministic timestamp.

        Args:
            tenant_id: Tenant that owns the fact.
            fact_id: Candidate or claim fact id being tallied.
            fact_type: Fact type used for threshold lookup.
            tally_timestamp: Explicit timestamp used for time decay.
            information_type: Optional information type for fact-confidence decay.
            fact_timestamp: Optional fact timestamp for fact-confidence decay.

        Returns:
            Weighted tally outcome plus audit and claim-chain-compatible metadata.
        """

        ballots = self._ballots_for_fact(tenant_id, fact_id)
        resolved_information_type = self._information_type_for_tally(
            ballots=ballots,
            fact_type=fact_type,
            information_type=information_type,
        )
        resolved_fact_timestamp = self._fact_timestamp_for_tally(
            ballots=ballots,
            fact_timestamp=fact_timestamp,
        )
        support_score = 0.0
        reject_score = 0.0
        abstain_score = 0.0
        source_summaries: list[dict[str, object]] = []

        for ballot in ballots:
            effective_weight = self._effective_weight(
                ballot,
                tally_timestamp,
                information_type=resolved_information_type,
                fact_timestamp=resolved_fact_timestamp,
            )
            if ballot.choice is VoteChoice.SUPPORT:
                support_score += effective_weight
            elif ballot.choice is VoteChoice.REJECT:
                reject_score += effective_weight
            else:
                abstain_score += effective_weight
            source_summaries.append(
                {
                    "source_id": ballot.source_id,
                    "choice": ballot.choice.value,
                    "effective_weight": round(effective_weight, 12),
                }
            )

        decisive_total = support_score + reject_score
        support_ratio = support_score / decisive_total if decisive_total > 0 else 0.0
        reject_ratio = reject_score / decisive_total if decisive_total > 0 else 0.0
        threshold = self.config.threshold_for(fact_type)
        outcome = _outcome_for_ratios(support_ratio, reject_ratio, threshold)
        audit_event_id = _stable_id(
            "blind-vote-audit",
            tenant_id,
            fact_id,
            fact_type,
            tally_timestamp.isoformat(),
            "tally",
        )
        claim_chain_records = self._claim_chain_records(
            tenant_id=tenant_id,
            fact_id=fact_id,
            fact_type=fact_type,
            outcome=outcome,
            audit_event_id=audit_event_id,
            tally_timestamp=tally_timestamp,
        )
        result = VoteTallyResult(
            tenant_id=tenant_id,
            fact_id=fact_id,
            fact_type=fact_type,
            outcome=outcome,
            threshold=threshold,
            support_score=support_score,
            reject_score=reject_score,
            abstain_score=abstain_score,
            support_ratio=support_ratio,
            reject_ratio=reject_ratio,
            tally_timestamp=tally_timestamp,
            ballot_count=len(ballots),
            audit_event_id=audit_event_id,
            claim_chain_records=claim_chain_records,
            metadata=MappingProxyType(
                {
                    "source_weights_version": "injectable-v1",
                    "time_weighting": {
                        "strategy": "exponential_decay",
                        "half_life_seconds": self.config.evidence_half_life.total_seconds(),
                    },
                    "fact_temporal_decay": {
                        "enabled": self.config.temporal_decay_policy.enabled,
                        "information_type": resolved_information_type,
                        "fact_timestamp": resolved_fact_timestamp.isoformat()
                        if resolved_fact_timestamp is not None
                        else None,
                        "reference_timestamp": tally_timestamp.isoformat(),
                    },
                    "sources": tuple(source_summaries),
                }
            ),
        )
        self._audit_records.append(
            VotingAuditRecord(
                event_id=audit_event_id,
                tenant_id=tenant_id,
                fact_id=fact_id,
                action="fact_tallied",
                actor="blind-voting-protocol",
                outcome=outcome.value,
                created_at=tally_timestamp,
                metadata=MappingProxyType(
                    {
                        "fact_type": fact_type,
                        "threshold": threshold,
                        "support_score": support_score,
                        "reject_score": reject_score,
                        "abstain_score": abstain_score,
                        "support_ratio": support_ratio,
                        "reject_ratio": reject_ratio,
                        "ballot_count": len(ballots),
                    }
                ),
            )
        )
        return result

    def audit_trail(self, *, tenant_id: str, fact_id: str | None = None) -> list[VotingAuditRecord]:
        """Return tenant-scoped voting audit records."""

        return [
            record
            for record in self._audit_records
            if record.tenant_id == tenant_id and (fact_id is None or record.fact_id == fact_id)
        ]

    def ballots_for_fact(self, *, tenant_id: str, fact_id: str) -> tuple[BlindVoteBallot, ...]:
        """Return stored ballots for explicit tally/review workflows."""

        return tuple(self._ballots_for_fact(tenant_id, fact_id))

    def _ballots_for_fact(self, tenant_id: str, fact_id: str) -> list[BlindVoteBallot]:
        return sorted(
            [
                ballot
                for ballot in self._ballots.values()
                if ballot.tenant_id == tenant_id and ballot.fact_id == fact_id
            ],
            key=lambda ballot: (ballot.submitted_at, ballot.source_id),
        )

    def _effective_weight(
        self,
        ballot: BlindVoteBallot,
        tally_timestamp: datetime,
        *,
        information_type: str,
        fact_timestamp: datetime | None,
    ) -> float:
        if ballot.submitted_at > tally_timestamp:
            raise ValueError("ballot submitted_at cannot be after tally_timestamp")
        age_seconds = (tally_timestamp - ballot.submitted_at).total_seconds()
        half_life_seconds = self.config.evidence_half_life.total_seconds()
        evidence_decay_factor = 0.5 ** (age_seconds / half_life_seconds)
        fact_decay_factor = 1.0
        if fact_timestamp is not None:
            fact_decay_factor = self.config.temporal_decay_policy.decay_factor(
                information_type=information_type,
                fact_timestamp=fact_timestamp,
                reference_timestamp=tally_timestamp,
            )
        return float(
            self.config.source_weight(ballot.source_id) * evidence_decay_factor * fact_decay_factor
        )

    def _information_type_for_tally(
        self,
        *,
        ballots: list[BlindVoteBallot],
        fact_type: str,
        information_type: str | None,
    ) -> str:
        if information_type is not None:
            return _resolve_information_type_value(information_type)
        supported_information_types = _information_type_values()
        if fact_type in supported_information_types:
            return fact_type
        for ballot in ballots:
            metadata_value = ballot.metadata.get("information_type") or ballot.metadata.get(
                "fact_information_type"
            )
            if isinstance(metadata_value, str) and metadata_value:
                return _resolve_information_type_value(metadata_value)
        return self.config.default_information_type

    def _fact_timestamp_for_tally(
        self,
        *,
        ballots: list[BlindVoteBallot],
        fact_timestamp: datetime | None,
    ) -> datetime | None:
        if fact_timestamp is not None:
            return fact_timestamp
        for ballot in ballots:
            for metadata_key in ("fact_timestamp", "t_valid", "t_learned"):
                metadata_value = ballot.metadata.get(metadata_key)
                if isinstance(metadata_value, datetime):
                    return metadata_value
        return None

    def _claim_chain_records(
        self,
        *,
        tenant_id: str,
        fact_id: str,
        fact_type: str,
        outcome: FactVoteOutcome,
        audit_event_id: str,
        tally_timestamp: datetime,
    ) -> tuple[Mapping[str, object], ...]:
        status_effect_by_outcome = {
            FactVoteOutcome.ACCEPTED: "active",
            FactVoteOutcome.REJECTED: "invalidated",
            FactVoteOutcome.CONTESTED: "disputed",
        }
        link_type_by_outcome = {
            FactVoteOutcome.ACCEPTED: "supports",
            FactVoteOutcome.REJECTED: "invalidates",
            FactVoteOutcome.CONTESTED: "contradicts",
        }
        return (
            MappingProxyType(
                {
                    "tenant_id": tenant_id,
                    "owner_type": "candidate_fact",
                    "owner_id": fact_id,
                    "source_type": "blind_vote_tally",
                    "source_event_id": audit_event_id,
                    "link_type": link_type_by_outcome[outcome],
                    "status_effect": status_effect_by_outcome[outcome],
                    "metadata": {
                        "fact_id": fact_id,
                        "fact_type": fact_type,
                        "outcome": outcome.value,
                        "tallied_at": tally_timestamp.isoformat(),
                    },
                }
            ),
        )


def _outcome_for_ratios(
    support_ratio: float, reject_ratio: float, threshold: float
) -> FactVoteOutcome:
    if support_ratio >= threshold:
        return FactVoteOutcome.ACCEPTED
    if reject_ratio >= threshold:
        return FactVoteOutcome.REJECTED
    return FactVoteOutcome.CONTESTED


def _stable_id(prefix: str, *parts: str) -> str:
    return f"{prefix}:{uuid5(NAMESPACE_URL, ':'.join(parts))}"


def _validate_positive_weight(value: float, field_name: str) -> None:
    if value <= 0:
        raise ValueError(f"{field_name} must be positive")


def _validate_threshold(value: float, field_name: str) -> None:
    if value <= 0.5 or value > 1.0:
        raise ValueError(f"{field_name} must be greater than 0.5 and less than or equal to 1.0")


def _information_type_values() -> set[str]:
    information_type = import_module("triple_hybrid_rag.graph.temporal_decay").InformationType
    return {item.value for item in information_type}


def _resolve_information_type_value(value: str) -> str:
    information_type = import_module("triple_hybrid_rag.graph.temporal_decay").InformationType
    return str(information_type(value).value)

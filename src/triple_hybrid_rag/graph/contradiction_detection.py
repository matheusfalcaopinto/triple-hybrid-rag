"""Dependency-light contradiction detection for extracted graph facts.

The detector compares newly extracted candidate facts with current graph facts
before promotion. It emits deterministic, claim-chain-compatible findings for
semantic conflicts that should be reviewed or escalated to blind source voting.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from types import MappingProxyType
from uuid import NAMESPACE_URL, uuid5


class ContradictionType(str, Enum):
    """Supported contradiction categories."""

    SAME_PREDICATE_DIFFERENT_OBJECT = "same_predicate_different_object"
    MUTUALLY_EXCLUSIVE_LOCATION = "mutually_exclusive_location"
    NUMERICAL_RANGE_VIOLATION = "numerical_range_violation"


@dataclass(frozen=True)
class FactClaim:
    """Normalized graph fact consumed by contradiction detection.

    Args:
        tenant_id: Tenant that owns the fact.
        fact_id: Stable fact or candidate identifier.
        subject: Canonical or display subject.
        predicate: Canonical predicate or relation type.
        object_value: Canonical or display object.
        confidence: Unit-interval confidence assigned by extraction or promotion.
        valid_from: Optional real-world validity start.
        valid_until: Optional real-world validity end.
        source_id: Optional source or evidence identifier.
        metadata: Claim-chain/provenance metadata carried through findings.
    """

    tenant_id: str
    fact_id: str
    subject: str
    predicate: str
    object_value: str
    confidence: float = 1.0
    valid_from: datetime | None = None
    valid_until: datetime | None = None
    source_id: str | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_text(self.tenant_id, "tenant_id")
        _validate_text(self.fact_id, "fact_id")
        _validate_text(self.subject, "subject")
        _validate_text(self.predicate, "predicate")
        _validate_text(self.object_value, "object_value")
        _validate_unit_interval(self.confidence, "confidence")
        if self.valid_from is not None and self.valid_until is not None:
            if self.valid_until < self.valid_from:
                raise ValueError("valid_until cannot be before valid_from")
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def canonical_subject(self) -> str:
        """Return a deterministic subject comparison key."""

        return _canonical_token(self.subject)

    @property
    def canonical_predicate(self) -> str:
        """Return a deterministic predicate comparison key."""

        return _canonical_predicate(self.predicate)

    @property
    def canonical_object(self) -> str:
        """Return a deterministic object comparison key."""

        return _canonical_token(self.object_value)

    @property
    def numeric_value(self) -> float | None:
        """Return the first parseable numeric value from metadata or object text."""

        metadata_value = self.metadata.get("numeric_value") or self.metadata.get("value")
        parsed_metadata = _parse_float(metadata_value)
        if parsed_metadata is not None:
            return parsed_metadata
        return _parse_number_from_text(self.object_value)

    @classmethod
    def from_mapping(cls, values: Mapping[str, object]) -> FactClaim:
        """Create a fact claim from a mapping-shaped extraction payload."""

        return cls(
            tenant_id=str(values.get("tenant_id", "")),
            fact_id=str(values.get("fact_id", values.get("id", ""))),
            subject=str(values.get("subject", "")),
            predicate=str(values.get("predicate", values.get("relation_type", ""))),
            object_value=str(values.get("object_value", values.get("object", ""))),
            confidence=_float_from_mapping(values, "confidence", 1.0),
            valid_from=_datetime_or_none(values.get("valid_from") or values.get("t_valid")),
            valid_until=_datetime_or_none(values.get("valid_until")),
            source_id=_string_or_none(values.get("source_id")),
            metadata=_metadata_from_mapping(values),
        )


@dataclass(frozen=True)
class NumericalRangeRule:
    """Plausible numeric range for facts with a matching predicate."""

    predicate: str
    minimum: float | None = None
    maximum: float | None = None
    unit: str | None = None
    rule_id: str | None = None

    def __post_init__(self) -> None:
        _validate_text(self.predicate, "predicate")
        if self.minimum is None and self.maximum is None:
            raise ValueError("range rule must define minimum or maximum")
        if self.minimum is not None and self.maximum is not None and self.maximum < self.minimum:
            raise ValueError("maximum cannot be less than minimum")

    @property
    def canonical_predicate(self) -> str:
        """Return a deterministic predicate comparison key."""

        return _canonical_predicate(self.predicate)

    @property
    def stable_rule_id(self) -> str:
        """Return an explicit or derived stable rule identifier."""

        if self.rule_id:
            return self.rule_id
        return _stable_id(
            "numerical-range-rule",
            self.canonical_predicate,
            str(self.minimum),
            str(self.maximum),
            self.unit or "",
        )


@dataclass(frozen=True)
class BlindVotingEscalation:
    """Minimal escalation payload compatible with blind voting workflows."""

    tenant_id: str
    fact_id: str
    fact_type: str
    reason: str
    score: float
    threshold: float
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_unit_interval(self.score, "score")
        _validate_unit_interval(self.threshold, "threshold")
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def request_metadata(self) -> Mapping[str, object]:
        """Return blind-voting-compatible request metadata."""

        return MappingProxyType(
            {
                "tenant_id": self.tenant_id,
                "fact_id": self.fact_id,
                "fact_type": self.fact_type,
                "source_type": "contradiction_detection",
                "reason": self.reason,
                "score": self.score,
                "threshold": self.threshold,
                "metadata": self.metadata,
            }
        )


@dataclass(frozen=True)
class ContradictionFinding:
    """One deterministic contradiction finding for audit and claim chains."""

    finding_id: str
    tenant_id: str
    candidate_fact: FactClaim
    contradiction_type: ContradictionType
    score: float
    reason: str
    conflicting_fact: FactClaim | None = None
    conflicting_rule: NumericalRangeRule | None = None
    escalation: BlindVotingEscalation | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_unit_interval(self.score, "score")
        object.__setattr__(
            self,
            "contradiction_type",
            ContradictionType(self.contradiction_type),
        )
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def claim_chain_metadata(self) -> Mapping[str, object]:
        """Return metadata compatible with claim-chain ingestion."""

        conflict_id = None
        conflict_kind = None
        if self.conflicting_fact is not None:
            conflict_id = self.conflicting_fact.fact_id
            conflict_kind = "fact"
        elif self.conflicting_rule is not None:
            conflict_id = self.conflicting_rule.stable_rule_id
            conflict_kind = "rule"

        return MappingProxyType(
            {
                "tenant_id": self.tenant_id,
                "owner_type": "candidate_fact",
                "owner_id": self.candidate_fact.fact_id,
                "source_type": "contradiction_detection",
                "source_event_id": self.finding_id,
                "link_type": "contradicts",
                "status_effect": "disputed",
                "metadata": {
                    "candidate_fact_id": self.candidate_fact.fact_id,
                    "conflict_kind": conflict_kind,
                    "conflict_id": conflict_id,
                    "contradiction_type": self.contradiction_type.value,
                    "score": self.score,
                    "reason": self.reason,
                    "escalation": self.escalation.request_metadata if self.escalation else None,
                },
            }
        )


@dataclass(frozen=True)
class ContradictionDetectionConfig:
    """Configuration for deterministic contradiction scoring and escalation."""

    escalation_threshold: float = 0.8
    location_predicates: frozenset[str] = frozenset(
        {"located_in", "location", "current_location", "based_in", "headquartered_in"}
    )
    mutually_exclusive_predicates: Mapping[str, frozenset[str]] = field(default_factory=dict)
    numerical_range_rules: tuple[NumericalRangeRule, ...] = ()

    def __post_init__(self) -> None:
        _validate_unit_interval(self.escalation_threshold, "escalation_threshold")
        object.__setattr__(
            self,
            "location_predicates",
            frozenset(_canonical_predicate(predicate) for predicate in self.location_predicates),
        )
        object.__setattr__(
            self,
            "mutually_exclusive_predicates",
            MappingProxyType(
                {
                    _canonical_predicate(predicate): frozenset(
                        _canonical_predicate(peer) for peer in peers
                    )
                    for predicate, peers in self.mutually_exclusive_predicates.items()
                }
            ),
        )
        object.__setattr__(self, "numerical_range_rules", tuple(self.numerical_range_rules))


class ContradictionDetector:
    """Detect contradictory candidate facts against current graph facts and rules."""

    def __init__(self, config: ContradictionDetectionConfig | None = None) -> None:
        self.config = config or ContradictionDetectionConfig()

    def detect(
        self,
        candidate_facts: Iterable[FactClaim | Mapping[str, object]],
        existing_facts: Iterable[FactClaim | Mapping[str, object]] = (),
    ) -> tuple[ContradictionFinding, ...]:
        """Return deterministic contradiction findings.

        Args:
            candidate_facts: Newly extracted facts being validated.
            existing_facts: Current or already accepted facts to compare against.

        Returns:
            Findings sorted by candidate id, contradiction type, and conflict id.
        """

        candidates = tuple(_coerce_fact(fact) for fact in candidate_facts)
        existing = tuple(_coerce_fact(fact) for fact in existing_facts)
        findings: list[ContradictionFinding] = []
        for candidate in sorted(candidates, key=_fact_sort_key):
            tenant_existing = [fact for fact in existing if fact.tenant_id == candidate.tenant_id]
            findings.extend(self._same_predicate_findings(candidate, tenant_existing))
            findings.extend(self._location_findings(candidate, tenant_existing))
            findings.extend(self._range_findings(candidate))
        return tuple(sorted(findings, key=_finding_sort_key))

    def _same_predicate_findings(
        self, candidate: FactClaim, existing_facts: Iterable[FactClaim]
    ) -> list[ContradictionFinding]:
        findings: list[ContradictionFinding] = []
        for existing in existing_facts:
            if not _same_subject_predicate(candidate, existing):
                continue
            if candidate.canonical_object == existing.canonical_object:
                continue
            if not _validity_windows_overlap(candidate, existing):
                continue
            findings.append(
                self._build_fact_finding(
                    candidate=candidate,
                    conflicting_fact=existing,
                    contradiction_type=ContradictionType.SAME_PREDICATE_DIFFERENT_OBJECT,
                    score=_score_from_confidence(0.62, 0.24, candidate, existing),
                    reason=(
                        f"{candidate.subject!r} has predicate {candidate.predicate!r} with "
                        f"different objects {candidate.object_value!r} and {existing.object_value!r}"
                    ),
                )
            )
        return findings

    def _location_findings(
        self, candidate: FactClaim, existing_facts: Iterable[FactClaim]
    ) -> list[ContradictionFinding]:
        if not self._is_location_predicate(candidate.canonical_predicate):
            return []
        findings: list[ContradictionFinding] = []
        for existing in existing_facts:
            if candidate.canonical_subject != existing.canonical_subject:
                continue
            if candidate.canonical_object == existing.canonical_object:
                continue
            if not self._predicates_are_location_exclusive(
                candidate.canonical_predicate, existing.canonical_predicate
            ):
                continue
            if not _validity_windows_overlap(candidate, existing):
                continue
            findings.append(
                self._build_fact_finding(
                    candidate=candidate,
                    conflicting_fact=existing,
                    contradiction_type=ContradictionType.MUTUALLY_EXCLUSIVE_LOCATION,
                    score=_score_from_confidence(0.72, 0.24, candidate, existing),
                    reason=(
                        f"{candidate.subject!r} cannot be in {candidate.object_value!r} "
                        f"and {existing.object_value!r} at the same valid time"
                    ),
                )
            )
        return findings

    def _range_findings(self, candidate: FactClaim) -> list[ContradictionFinding]:
        value = candidate.numeric_value
        if value is None:
            return []
        findings: list[ContradictionFinding] = []
        for rule in self.config.numerical_range_rules:
            if rule.canonical_predicate != candidate.canonical_predicate:
                continue
            if _value_inside_rule(value, rule):
                continue
            score = _numerical_range_score(value, rule, candidate.confidence)
            findings.append(
                self._build_rule_finding(
                    candidate=candidate,
                    rule=rule,
                    score=score,
                    reason=_range_reason(candidate, value, rule),
                )
            )
        return findings

    def _build_fact_finding(
        self,
        *,
        candidate: FactClaim,
        conflicting_fact: FactClaim,
        contradiction_type: ContradictionType,
        score: float,
        reason: str,
    ) -> ContradictionFinding:
        finding_id = _stable_id(
            "contradiction-finding",
            candidate.tenant_id,
            candidate.fact_id,
            conflicting_fact.fact_id,
            contradiction_type.value,
        )
        escalation = self._escalation_for(candidate, contradiction_type, score, reason, finding_id)
        return ContradictionFinding(
            finding_id=finding_id,
            tenant_id=candidate.tenant_id,
            candidate_fact=candidate,
            conflicting_fact=conflicting_fact,
            contradiction_type=contradiction_type,
            score=score,
            reason=reason,
            escalation=escalation,
            metadata={"conflicting_fact_id": conflicting_fact.fact_id},
        )

    def _build_rule_finding(
        self,
        *,
        candidate: FactClaim,
        rule: NumericalRangeRule,
        score: float,
        reason: str,
    ) -> ContradictionFinding:
        finding_id = _stable_id(
            "contradiction-finding",
            candidate.tenant_id,
            candidate.fact_id,
            rule.stable_rule_id,
            ContradictionType.NUMERICAL_RANGE_VIOLATION.value,
        )
        escalation = self._escalation_for(
            candidate,
            ContradictionType.NUMERICAL_RANGE_VIOLATION,
            score,
            reason,
            finding_id,
        )
        return ContradictionFinding(
            finding_id=finding_id,
            tenant_id=candidate.tenant_id,
            candidate_fact=candidate,
            conflicting_rule=rule,
            contradiction_type=ContradictionType.NUMERICAL_RANGE_VIOLATION,
            score=score,
            reason=reason,
            escalation=escalation,
            metadata={"conflicting_rule_id": rule.stable_rule_id},
        )

    def _escalation_for(
        self,
        candidate: FactClaim,
        contradiction_type: ContradictionType,
        score: float,
        reason: str,
        finding_id: str,
    ) -> BlindVotingEscalation | None:
        if score < self.config.escalation_threshold:
            return None
        return BlindVotingEscalation(
            tenant_id=candidate.tenant_id,
            fact_id=candidate.fact_id,
            fact_type=contradiction_type.value,
            reason=reason,
            score=score,
            threshold=self.config.escalation_threshold,
            metadata={
                "finding_id": finding_id,
                "candidate_source_id": candidate.source_id,
                "candidate_metadata": dict(candidate.metadata),
            },
        )

    def _is_location_predicate(self, predicate: str) -> bool:
        return predicate in self.config.location_predicates

    def _predicates_are_location_exclusive(self, left: str, right: str) -> bool:
        if right in self.config.location_predicates and left in self.config.location_predicates:
            return True
        return right in self.config.mutually_exclusive_predicates.get(left, frozenset())


def detect_contradictions(
    candidate_facts: Iterable[FactClaim | Mapping[str, object]],
    existing_facts: Iterable[FactClaim | Mapping[str, object]] = (),
    *,
    config: ContradictionDetectionConfig | None = None,
) -> tuple[ContradictionFinding, ...]:
    """Convenience wrapper around ``ContradictionDetector.detect``."""

    return ContradictionDetector(config).detect(candidate_facts, existing_facts)


def _same_subject_predicate(left: FactClaim, right: FactClaim) -> bool:
    return (
        left.canonical_subject == right.canonical_subject
        and left.canonical_predicate == right.canonical_predicate
    )


def _validity_windows_overlap(left: FactClaim, right: FactClaim) -> bool:
    left_start = left.valid_from or datetime.min
    right_start = right.valid_from or datetime.min
    left_end = left.valid_until or datetime.max
    right_end = right.valid_until or datetime.max
    return left_start <= right_end and right_start <= left_end


def _value_inside_rule(value: float, rule: NumericalRangeRule) -> bool:
    if rule.minimum is not None and value < rule.minimum:
        return False
    if rule.maximum is not None and value > rule.maximum:
        return False
    return True


def _numerical_range_score(value: float, rule: NumericalRangeRule, confidence: float) -> float:
    if rule.minimum is not None and value < rule.minimum:
        distance = rule.minimum - value
        reference = abs(rule.minimum) or 1.0
    elif rule.maximum is not None and value > rule.maximum:
        distance = value - rule.maximum
        reference = abs(rule.maximum) or 1.0
    else:
        distance = 0.0
        reference = 1.0
    distance_factor = min(distance / reference, 1.0)
    return _bounded_score(0.58 + (0.22 * confidence) + (0.18 * distance_factor))


def _score_from_confidence(
    base: float, confidence_weight: float, candidate: FactClaim, existing: FactClaim
) -> float:
    average_confidence = (candidate.confidence + existing.confidence) / 2.0
    return _bounded_score(base + (confidence_weight * average_confidence))


def _bounded_score(value: float) -> float:
    return round(min(max(value, 0.0), 1.0), 6)


def _range_reason(candidate: FactClaim, value: float, rule: NumericalRangeRule) -> str:
    unit = f" {rule.unit}" if rule.unit else ""
    if rule.minimum is not None and value < rule.minimum:
        return (
            f"{candidate.predicate!r} value {value:g}{unit} is below plausible "
            f"minimum {rule.minimum:g}{unit}"
        )
    if rule.maximum is not None and value > rule.maximum:
        return (
            f"{candidate.predicate!r} value {value:g}{unit} is above plausible "
            f"maximum {rule.maximum:g}{unit}"
        )
    return f"{candidate.predicate!r} value {value:g}{unit} violates plausible range"


def _finding_sort_key(finding: ContradictionFinding) -> tuple[str, str, str, str]:
    conflict_id = ""
    if finding.conflicting_fact is not None:
        conflict_id = finding.conflicting_fact.fact_id
    elif finding.conflicting_rule is not None:
        conflict_id = finding.conflicting_rule.stable_rule_id
    return (
        finding.candidate_fact.fact_id,
        finding.contradiction_type.value,
        conflict_id,
        finding.finding_id,
    )


def _fact_sort_key(fact: FactClaim) -> tuple[str, str, str, str, str]:
    return (
        fact.tenant_id,
        fact.canonical_subject,
        fact.canonical_predicate,
        fact.canonical_object,
        fact.fact_id,
    )


def _coerce_fact(fact: FactClaim | Mapping[str, object]) -> FactClaim:
    if isinstance(fact, FactClaim):
        return fact
    return FactClaim.from_mapping(fact)


def _canonical_token(value: str) -> str:
    return " ".join(value.casefold().replace("_", " ").split())


def _canonical_predicate(value: str) -> str:
    return "_".join(_canonical_token(value).split())


def _parse_float(value: object) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _parse_number_from_text(value: str) -> float | None:
    match = re.search(r"[-+]?\d+(?:\.\d+)?", value.replace(",", ""))
    if match is None:
        return None
    return float(match.group(0))


def _datetime_or_none(value: object) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    if isinstance(value, str) and value.strip():
        return datetime.fromisoformat(value)
    raise ValueError("datetime values must be datetime instances or ISO strings")


def _string_or_none(value: object) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if text else None


def _metadata_from_mapping(values: Mapping[str, object]) -> Mapping[str, object]:
    metadata = values.get("metadata")
    if isinstance(metadata, Mapping):
        return dict(metadata)
    return {}


def _float_from_mapping(values: Mapping[str, object], key: str, default: float) -> float:
    parsed = _parse_float(values.get(key))
    return default if parsed is None else parsed


def _stable_id(prefix: str, *parts: str) -> str:
    return f"{prefix}:{uuid5(NAMESPACE_URL, ':'.join(parts))}"


def _validate_text(value: str, field_name: str) -> None:
    if not value.strip():
        raise ValueError(f"{field_name} is required")


def _validate_unit_interval(value: float, field_name: str) -> None:
    if value < 0.0 or value > 1.0:
        raise ValueError(f"{field_name} must be between 0.0 and 1.0")

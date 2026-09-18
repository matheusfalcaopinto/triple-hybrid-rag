"""Dependency-light source credibility hierarchy for graph governance.

The hierarchy assigns deterministic unit-interval credibility scores to sources
using seven fixed baseline tiers, plus optional tenant/source/topic adjustments
that leave the global tier baseline unchanged. The resulting numeric scores are
ready for TEXXR ``source_credibility`` inputs and blind-voting source weights.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from math import isfinite
from types import MappingProxyType
from uuid import NAMESPACE_URL, uuid5


class SourceCredibilityTier(str, Enum):
    """Supported source credibility tiers."""

    GOVERNMENT_DATA = "government_data"
    WIRE_SERVICES = "wire_services"
    ACADEMIC = "academic"
    ESTABLISHED_MEDIA = "established_media"
    SPECIALIST_BLOG = "specialist_blog"
    SOCIAL_MEDIA_VERIFIED = "social_media_verified"
    UNVERIFIED = "unverified"


SOURCE_CREDIBILITY_BASE_SCORES: Mapping[str, float] = MappingProxyType(
    {
        SourceCredibilityTier.GOVERNMENT_DATA.value: 1.0,
        SourceCredibilityTier.WIRE_SERVICES.value: 0.9,
        SourceCredibilityTier.ACADEMIC.value: 0.8,
        SourceCredibilityTier.ESTABLISHED_MEDIA.value: 0.6,
        SourceCredibilityTier.SPECIALIST_BLOG.value: 0.4,
        SourceCredibilityTier.SOCIAL_MEDIA_VERIFIED.value: 0.2,
        SourceCredibilityTier.UNVERIFIED.value: 0.1,
    }
)


@dataclass(frozen=True)
class SourceCredibilityRecord:
    """Tenant-scoped source credibility assignment.

    Args:
        tenant_id: Tenant that owns the source assignment.
        source_id: Stable source identifier.
        tier: One of the seven supported credibility tiers.
        topic_id: Optional topic where the adjusted score applies.
        topic_adjustment: Additive per-topic score adjustment.
        metadata: Optional audit metadata.
    """

    tenant_id: str
    source_id: str
    tier: SourceCredibilityTier | str
    topic_id: str | None = None
    topic_adjustment: float = 0.0
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_required_text(self.tenant_id, "tenant_id")
        _validate_required_text(self.source_id, "source_id")
        if self.topic_id is not None:
            _validate_required_text(self.topic_id, "topic_id")
        resolved_tier = resolve_source_credibility_tier(self.tier)
        _validate_finite(self.topic_adjustment, "topic_adjustment")
        _validate_unit_interval(self.score, "score")
        object.__setattr__(self, "tier", resolved_tier)
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def record_id(self) -> str:
        """Return a stable persistence id for this tenant/source/topic assignment."""

        return stable_source_credibility_id(self.tenant_id, self.source_id, self.topic_id)

    @property
    def tier_name(self) -> str:
        """Return the string tier name used in records and schema rows."""

        return self.tier.value if isinstance(self.tier, SourceCredibilityTier) else str(self.tier)

    @property
    def base_score(self) -> float:
        """Return the immutable global baseline score for the tier."""

        return source_credibility_base_score(self.tier)

    @property
    def score(self) -> float:
        """Return the topic-adjusted unit-interval credibility score."""

        return _rounded_score(self.base_score + float(self.topic_adjustment))

    @property
    def source_weight(self) -> float:
        """Return the blind-voting-compatible numeric source weight."""

        return self.score

    @property
    def source_credibility(self) -> float:
        """Return the TEXXR-compatible numeric source credibility."""

        return self.score

    def for_topic(self, topic_id: str, adjustment: float) -> SourceCredibilityRecord:
        """Return a topic-specific assignment without mutating this baseline record."""

        _validate_required_text(topic_id, "topic_id")
        return replace(self, topic_id=topic_id, topic_adjustment=adjustment)

    def to_record(self) -> Mapping[str, object]:
        """Return a deterministic JSON/SQL-friendly representation."""

        return MappingProxyType(
            {
                "record_id": self.record_id,
                "tenant_id": self.tenant_id,
                "source_id": self.source_id,
                "tier": self.tier_name,
                "topic_id": self.topic_id,
                "base_score": self.base_score,
                "topic_adjustment": float(self.topic_adjustment),
                "score": self.score,
                "source_weight": self.source_weight,
                "source_credibility": self.source_credibility,
                "metadata": self.metadata,
            }
        )


@dataclass(frozen=True)
class SourceCredibilityScore:
    """Resolved credibility score for one tenant/source/topic lookup."""

    record_id: str
    tenant_id: str
    source_id: str
    tier: SourceCredibilityTier | str
    base_score: float
    score: float
    topic_id: str | None = None
    topic_adjustment: float = 0.0
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_required_text(self.record_id, "record_id")
        _validate_required_text(self.tenant_id, "tenant_id")
        _validate_required_text(self.source_id, "source_id")
        if self.topic_id is not None:
            _validate_required_text(self.topic_id, "topic_id")
        resolved_tier = resolve_source_credibility_tier(self.tier)
        _validate_unit_interval(self.base_score, "base_score")
        _validate_finite(self.topic_adjustment, "topic_adjustment")
        _validate_unit_interval(self.score, "score")
        object.__setattr__(self, "tier", resolved_tier)
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def tier_name(self) -> str:
        """Return the string tier name used in records and schema rows."""

        return self.tier.value if isinstance(self.tier, SourceCredibilityTier) else str(self.tier)

    @property
    def source_weight(self) -> float:
        """Return the blind-voting-compatible numeric source weight."""

        return self.score

    @property
    def source_credibility(self) -> float:
        """Return the TEXXR-compatible numeric source credibility."""

        return self.score

    def to_record(self) -> Mapping[str, object]:
        """Return a deterministic JSON/SQL-friendly score record."""

        return MappingProxyType(
            {
                "record_id": self.record_id,
                "tenant_id": self.tenant_id,
                "source_id": self.source_id,
                "tier": self.tier_name,
                "topic_id": self.topic_id,
                "base_score": self.base_score,
                "topic_adjustment": float(self.topic_adjustment),
                "score": self.score,
                "source_weight": self.source_weight,
                "source_credibility": self.source_credibility,
                "metadata": self.metadata,
            }
        )


class InMemorySourceCredibilityStore:
    """Deterministic no-infra persistence seam for source credibility records."""

    def __init__(self, records: Iterable[SourceCredibilityRecord] | None = None) -> None:
        self._records: dict[tuple[str, str, str | None], SourceCredibilityRecord] = {}
        for record in records or ():
            self.upsert(record)

    def upsert(self, record: SourceCredibilityRecord) -> SourceCredibilityRecord:
        """Insert or replace a tenant/source/topic assignment."""

        self._records[_record_key(record.tenant_id, record.source_id, record.topic_id)] = record
        return record

    def get(
        self,
        *,
        tenant_id: str,
        source_id: str,
        topic_id: str | None = None,
    ) -> SourceCredibilityRecord | None:
        """Return the topic-specific record, falling back to the global source record."""

        _validate_required_text(tenant_id, "tenant_id")
        _validate_required_text(source_id, "source_id")
        if topic_id is not None:
            _validate_required_text(topic_id, "topic_id")
            topic_record = self._records.get(_record_key(tenant_id, source_id, topic_id))
            if topic_record is not None:
                return topic_record
        return self._records.get(_record_key(tenant_id, source_id, None))

    def score(
        self,
        *,
        tenant_id: str,
        source_id: str,
        topic_id: str | None = None,
    ) -> SourceCredibilityScore | None:
        """Resolve the effective credibility score for a source lookup."""

        record = self.get(tenant_id=tenant_id, source_id=source_id, topic_id=topic_id)
        if record is None:
            return None
        return score_source_credibility(record)

    def list_scores(
        self,
        *,
        tenant_id: str | None = None,
        topic_id: str | None = None,
    ) -> tuple[SourceCredibilityScore, ...]:
        """Return scores sorted by descending score with stable tie-breaks."""

        if tenant_id is not None:
            _validate_required_text(tenant_id, "tenant_id")
        if topic_id is not None:
            _validate_required_text(topic_id, "topic_id")
        scores = [
            score_source_credibility(record)
            for record in self._records.values()
            if (tenant_id is None or record.tenant_id == tenant_id)
            and (topic_id is None or record.topic_id == topic_id)
        ]
        return tuple(sorted(scores, key=_score_sort_key))

    def source_weights(
        self,
        *,
        tenant_id: str,
        topic_id: str | None = None,
    ) -> Mapping[str, float]:
        """Return blind-voting-compatible source weights for a tenant/topic."""

        _validate_required_text(tenant_id, "tenant_id")
        if topic_id is not None:
            _validate_required_text(topic_id, "topic_id")
        source_ids = sorted(
            {
                record.source_id
                for record in self._records.values()
                if record.tenant_id == tenant_id
                and (record.topic_id is None or record.topic_id == topic_id)
            }
        )
        weights = {
            source_id: score.source_weight
            for source_id in source_ids
            if (
                score := self.score(
                    tenant_id=tenant_id,
                    source_id=source_id,
                    topic_id=topic_id,
                )
            )
            is not None
        }
        return MappingProxyType(weights)


def resolve_source_credibility_tier(
    tier: SourceCredibilityTier | str,
) -> SourceCredibilityTier:
    """Return a validated source credibility tier enum value."""

    try:
        return tier if isinstance(tier, SourceCredibilityTier) else SourceCredibilityTier(str(tier))
    except ValueError as exc:
        raise ValueError(f"unsupported source credibility tier: {tier!r}") from exc


def source_credibility_base_score(tier: SourceCredibilityTier | str) -> float:
    """Return the exact baseline score for a supported tier."""

    resolved_tier = resolve_source_credibility_tier(tier)
    return SOURCE_CREDIBILITY_BASE_SCORES[resolved_tier.value]


def score_source_credibility(record: SourceCredibilityRecord) -> SourceCredibilityScore:
    """Return the effective credibility score for one source record."""

    return SourceCredibilityScore(
        record_id=record.record_id,
        tenant_id=record.tenant_id,
        source_id=record.source_id,
        tier=record.tier,
        topic_id=record.topic_id,
        base_score=record.base_score,
        topic_adjustment=record.topic_adjustment,
        score=record.score,
        metadata=record.metadata,
    )


def build_source_weight_mapping(
    scores: Iterable[SourceCredibilityRecord | SourceCredibilityScore],
) -> Mapping[str, float]:
    """Return blind-voting-compatible weights keyed by source id."""

    weights = {score.source_id: score.source_weight for score in scores}
    return MappingProxyType(dict(sorted(weights.items())))


def stable_source_credibility_id(
    tenant_id: str,
    source_id: str,
    topic_id: str | None = None,
) -> str:
    """Return a stable persistence id for a tenant/source/topic assignment."""

    _validate_required_text(tenant_id, "tenant_id")
    _validate_required_text(source_id, "source_id")
    if topic_id is not None:
        _validate_required_text(topic_id, "topic_id")
    return f"source-credibility:{uuid5(NAMESPACE_URL, ':'.join((tenant_id, source_id, topic_id or '')))}"


def _record_key(
    tenant_id: str, source_id: str, topic_id: str | None
) -> tuple[str, str, str | None]:
    return (tenant_id, source_id, topic_id)


def _score_sort_key(score: SourceCredibilityScore) -> tuple[float, str, str, str, str]:
    return (-score.score, score.tenant_id, score.source_id, score.topic_id or "", score.record_id)


def _rounded_score(value: float) -> float:
    return round(float(value), 12)


def _validate_required_text(value: str, field_name: str) -> None:
    if not value or not value.strip():
        raise ValueError(f"{field_name} is required")


def _validate_finite(value: float, field_name: str) -> None:
    if not isfinite(value):
        raise ValueError(f"{field_name} must be finite")


def _validate_unit_interval(value: float, field_name: str) -> None:
    if not isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError(f"{field_name} must be between 0.0 and 1.0")

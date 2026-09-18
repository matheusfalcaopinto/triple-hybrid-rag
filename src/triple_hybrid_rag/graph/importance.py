"""Dependency-light TEXXR importance scoring for graph facts.

The scorer combines five explicit signals for ingestion/update metadata without
requiring PostgreSQL, live graph backends, network calls, or optional provider
imports: Time recency, Entity relevance, cross-source corroboration,
cross-layer impact, and source credibility.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from math import isfinite
from types import MappingProxyType
from typing import cast
from uuid import NAMESPACE_URL, uuid5

TEXXR_SIGNAL_NAMES: tuple[str, str, str, str, str] = (
    "time_recency",
    "entity_relevance",
    "cross_source_corroboration",
    "cross_layer_impact",
    "source_credibility",
)


@dataclass(frozen=True)
class TEXXRImportanceWeights:
    """Configurable weights for the five TEXXR signals.

    Args:
        time_recency: Weight for temporal freshness.
        entity_relevance: Weight for fact entity relevance.
        cross_source_corroboration: Weight for independent source support.
        cross_layer_impact: Weight for retrieval/graph layer impact.
        source_credibility: Weight for caller-provided source credibility.
    """

    time_recency: float = 0.2
    entity_relevance: float = 0.2
    cross_source_corroboration: float = 0.2
    cross_layer_impact: float = 0.2
    source_credibility: float = 0.2

    def __post_init__(self) -> None:
        values = self.as_mapping()
        for name, value in values.items():
            _validate_non_negative_finite(value, name)
        if sum(values.values()) <= 0.0:
            raise ValueError("at least one TEXXR weight must be positive")

    def as_mapping(self) -> Mapping[str, float]:
        """Return weights keyed by signal name."""

        return MappingProxyType(
            {
                "time_recency": float(self.time_recency),
                "entity_relevance": float(self.entity_relevance),
                "cross_source_corroboration": float(self.cross_source_corroboration),
                "cross_layer_impact": float(self.cross_layer_impact),
                "source_credibility": float(self.source_credibility),
            }
        )


@dataclass(frozen=True)
class TEXXRImportanceConfig:
    """Configuration for deterministic TEXXR fact scoring.

    Args:
        weights: Weighted-sum coefficients for the five signal scores.
        recency_half_life: Age at which the time-recency signal contributes half.
        corroboration_target_sources: Independent source count that saturates corroboration.
        cross_layer_target_count: Layer count that saturates cross-layer impact.
        default_source_credibility: Credibility used when the fact omits a value.
    """

    weights: TEXXRImportanceWeights = field(default_factory=TEXXRImportanceWeights)
    recency_half_life: timedelta = timedelta(days=30)
    corroboration_target_sources: int = 3
    cross_layer_target_count: int = 3
    default_source_credibility: float = 0.5

    def __post_init__(self) -> None:
        if self.recency_half_life.total_seconds() <= 0:
            raise ValueError("recency_half_life must be positive")
        if self.corroboration_target_sources <= 0:
            raise ValueError("corroboration_target_sources must be positive")
        if self.cross_layer_target_count <= 0:
            raise ValueError("cross_layer_target_count must be positive")
        _validate_unit_interval(self.default_source_credibility, "default_source_credibility")


@dataclass(frozen=True)
class TEXXRFact:
    """Normalized graph fact consumed by TEXXR scoring.

    Args:
        fact_id: Stable fact identifier.
        subject: Fact subject/entity.
        predicate: Fact predicate/relation.
        object_value: Fact object/value.
        tenant_id: Optional tenant owner carried into outputs.
        observed_at: Optional fact/evidence timestamp used for recency.
        source_id: Primary source identifier.
        source_credibility: Optional unit-interval source credibility.
        entity_relevance: Optional explicit unit-interval entity relevance.
        entity_scores: Optional per-entity relevance scores.
        corroborating_sources: Independent source ids supporting the fact.
        retrieval_layers: Retrieval or graph layers affected by the fact.
        impacted_layers: Additional impacted layer names.
        metadata: Optional audit metadata.
    """

    fact_id: str
    subject: str
    predicate: str
    object_value: str
    tenant_id: str | None = None
    observed_at: datetime | None = None
    source_id: str | None = None
    source_credibility: float | None = None
    entity_relevance: float | None = None
    entity_scores: Mapping[str, float] = field(default_factory=dict[str, float])
    corroborating_sources: tuple[str, ...] = ()
    retrieval_layers: tuple[str, ...] = ()
    impacted_layers: tuple[str, ...] = ()
    metadata: Mapping[str, object] = field(default_factory=dict[str, object])

    def __post_init__(self) -> None:
        _validate_required_text(self.fact_id, "fact_id")
        _validate_required_text(self.subject, "subject")
        _validate_required_text(self.predicate, "predicate")
        _validate_required_text(self.object_value, "object_value")
        if self.tenant_id is not None:
            _validate_required_text(self.tenant_id, "tenant_id")
        if self.source_credibility is not None:
            _validate_unit_interval(self.source_credibility, "source_credibility")
        if self.entity_relevance is not None:
            _validate_unit_interval(self.entity_relevance, "entity_relevance")
        for entity, score in self.entity_scores.items():
            _validate_required_text(str(entity), "entity_scores key")
            _validate_unit_interval(score, f"entity_scores[{entity!r}]")
        object.__setattr__(self, "entity_scores", MappingProxyType(dict(self.entity_scores)))
        object.__setattr__(self, "corroborating_sources", _string_tuple(self.corroborating_sources))
        object.__setattr__(self, "retrieval_layers", _string_tuple(self.retrieval_layers))
        object.__setattr__(self, "impacted_layers", _string_tuple(self.impacted_layers))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @classmethod
    def from_mapping(cls, values: Mapping[str, object]) -> TEXXRFact:
        """Create a fact from a mapping-shaped ingestion/update payload."""

        metadata = _metadata_from_mapping(values)
        return cls(
            fact_id=str(values.get("fact_id", values.get("id", ""))),
            subject=str(values.get("subject", "")),
            predicate=str(values.get("predicate", values.get("relation_type", ""))),
            object_value=str(values.get("object_value", values.get("object", ""))),
            tenant_id=_string_or_none(values.get("tenant_id")),
            observed_at=_datetime_or_none(
                values.get("observed_at")
                or values.get("valid_from")
                or values.get("t_valid")
                or metadata.get("observed_at")
            ),
            source_id=_string_or_none(values.get("source_id") or metadata.get("source_id")),
            source_credibility=_optional_unit_float(
                values.get("source_credibility", metadata.get("source_credibility")),
                "source_credibility",
            ),
            entity_relevance=_optional_unit_float(
                values.get("entity_relevance", metadata.get("entity_relevance")),
                "entity_relevance",
            ),
            entity_scores=_float_mapping(
                values.get("entity_scores", metadata.get("entity_scores", {})), "entity_scores"
            ),
            corroborating_sources=_sequence_from_values(
                values,
                metadata,
                ("corroborating_sources", "source_ids", "sources"),
            ),
            retrieval_layers=_sequence_from_values(
                values,
                metadata,
                ("retrieval_layers", "layers"),
            ),
            impacted_layers=_sequence_from_values(
                values,
                metadata,
                ("impacted_layers", "cross_layer_impacts"),
            ),
            metadata=metadata,
        )

    @property
    def canonical_entities(self) -> frozenset[str]:
        """Return deterministic entity tokens derived from fact endpoints and metadata."""

        entities = {_canonical_token(self.subject), _canonical_token(self.object_value)}
        for entity in self.entity_scores:
            entities.add(_canonical_token(str(entity)))
        metadata_entities = self.metadata.get("entities")
        if isinstance(metadata_entities, Sequence) and not isinstance(
            metadata_entities, str | bytes
        ):
            entities.update(_canonical_token(str(entity)) for entity in metadata_entities)
        return frozenset(entity for entity in entities if entity)


@dataclass(frozen=True)
class TEXXRImportanceScore:
    """Auditable TEXXR importance result for one graph fact."""

    score_id: str
    fact_id: str
    tenant_id: str | None
    score: float
    components: Mapping[str, float]
    weights: Mapping[str, float]
    priority_score: float
    metadata: Mapping[str, object] = field(default_factory=dict[str, object])

    def __post_init__(self) -> None:
        _validate_required_text(self.score_id, "score_id")
        _validate_required_text(self.fact_id, "fact_id")
        _validate_non_negative_finite(self.score, "score")
        _validate_non_negative_finite(self.priority_score, "priority_score")
        for name in TEXXR_SIGNAL_NAMES:
            if name not in self.components:
                raise ValueError(f"missing TEXXR component: {name}")
            _validate_unit_interval(self.components[name], f"components[{name!r}]")
            if name not in self.weights:
                raise ValueError(f"missing TEXXR weight: {name}")
            _validate_non_negative_finite(self.weights[name], f"weights[{name!r}]")
        object.__setattr__(self, "components", MappingProxyType(dict(self.components)))
        object.__setattr__(self, "weights", MappingProxyType(dict(self.weights)))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def priority_signal(self) -> float:
        """Return the queue-compatible numeric priority signal."""

        return self.priority_score

    def to_record(self) -> Mapping[str, object]:
        """Return a deterministic JSON/SQL-friendly score record."""

        return MappingProxyType(
            {
                "score_id": self.score_id,
                "fact_id": self.fact_id,
                "tenant_id": self.tenant_id,
                "score": self.score,
                "priority_score": self.priority_score,
                "priority_signal": self.priority_signal,
                "components": self.components,
                "weights": self.weights,
                "metadata": self.metadata,
            }
        )


class TEXXRImportanceScorer:
    """Compute deterministic TEXXR importance scores for fact-like objects."""

    def __init__(self, config: TEXXRImportanceConfig | None = None) -> None:
        self.config: TEXXRImportanceConfig = config or TEXXRImportanceConfig()

    def score_fact(
        self,
        fact: TEXXRFact | Mapping[str, object] | object,
        *,
        reference_time: datetime | None = None,
        query_entities: Iterable[str] = (),
    ) -> TEXXRImportanceScore:
        """Return an auditable TEXXR importance score for one fact."""

        normalized = _coerce_fact(fact)
        timestamp = reference_time or datetime.now(UTC)
        components = {
            "time_recency": self.time_recency_score(normalized, timestamp),
            "entity_relevance": self.entity_relevance_score(normalized, query_entities),
            "cross_source_corroboration": self.cross_source_corroboration_score(normalized),
            "cross_layer_impact": self.cross_layer_impact_score(normalized),
            "source_credibility": self.source_credibility_score(normalized),
        }
        weights = self.config.weights.as_mapping()
        score = round(sum(components[name] * weights[name] for name in TEXXR_SIGNAL_NAMES), 12)
        score_id = _stable_id("texxr-importance", normalized.tenant_id or "", normalized.fact_id)
        metadata = {
            "scoring_model": "texxr-v1",
            "reference_time": timestamp.isoformat(),
            "signal_names": TEXXR_SIGNAL_NAMES,
        }
        if normalized.tenant_id is not None:
            metadata["tenant_id"] = normalized.tenant_id
        return TEXXRImportanceScore(
            score_id=score_id,
            fact_id=normalized.fact_id,
            tenant_id=normalized.tenant_id,
            score=score,
            components=components,
            weights=weights,
            priority_score=score,
            metadata=metadata,
        )

    def rank_facts(
        self,
        facts: Iterable[TEXXRFact | Mapping[str, object] | object],
        *,
        reference_time: datetime | None = None,
        query_entities: Iterable[str] = (),
    ) -> tuple[TEXXRImportanceScore, ...]:
        """Return fact scores sorted by descending importance with stable tie-breaks."""

        timestamp = reference_time or datetime.now(UTC)
        scores = [
            self.score_fact(fact, reference_time=timestamp, query_entities=query_entities)
            for fact in facts
        ]
        return tuple(sorted(scores, key=_score_sort_key))

    def time_recency_score(self, fact: TEXXRFact, reference_time: datetime) -> float:
        """Return the Time recency signal in the unit interval."""

        if fact.observed_at is None:
            return 1.0
        if fact.observed_at > reference_time:
            raise ValueError("observed_at cannot be after reference_time")
        age_seconds = (reference_time - fact.observed_at).total_seconds()
        half_life_seconds = self.config.recency_half_life.total_seconds()
        return _bounded_score(0.5 ** (age_seconds / half_life_seconds))

    def entity_relevance_score(self, fact: TEXXRFact, query_entities: Iterable[str] = ()) -> float:
        """Return the Entity relevance signal in the unit interval."""

        if fact.entity_relevance is not None:
            return float(fact.entity_relevance)
        if fact.entity_scores:
            return _bounded_score(max(float(score) for score in fact.entity_scores.values()))
        query_entity_set = frozenset(
            _canonical_token(entity) for entity in query_entities if entity
        )
        if not query_entity_set:
            return 0.0
        overlap = fact.canonical_entities.intersection(query_entity_set)
        return _bounded_score(len(overlap) / len(query_entity_set))

    def cross_source_corroboration_score(self, fact: TEXXRFact) -> float:
        """Return the cross-source corroboration signal in the unit interval."""

        sources = set(fact.corroborating_sources)
        if fact.source_id:
            sources.add(fact.source_id)
        return _bounded_score(len(sources) / self.config.corroboration_target_sources)

    def cross_layer_impact_score(self, fact: TEXXRFact) -> float:
        """Return the cross-layer impact signal in the unit interval."""

        layers = set(fact.retrieval_layers).union(fact.impacted_layers)
        return _bounded_score(len(layers) / self.config.cross_layer_target_count)

    def source_credibility_score(self, fact: TEXXRFact) -> float:
        """Return the source credibility signal in the unit interval."""

        if fact.source_credibility is None:
            return float(self.config.default_source_credibility)
        return float(fact.source_credibility)


def score_fact_importance(
    fact: TEXXRFact | Mapping[str, object] | object,
    *,
    config: TEXXRImportanceConfig | None = None,
    reference_time: datetime | None = None,
    query_entities: Iterable[str] = (),
) -> TEXXRImportanceScore:
    """Convenience wrapper around ``TEXXRImportanceScorer.score_fact``."""

    return TEXXRImportanceScorer(config).score_fact(
        fact,
        reference_time=reference_time,
        query_entities=query_entities,
    )


def rank_facts_by_importance(
    facts: Iterable[TEXXRFact | Mapping[str, object] | object],
    *,
    config: TEXXRImportanceConfig | None = None,
    reference_time: datetime | None = None,
    query_entities: Iterable[str] = (),
) -> tuple[TEXXRImportanceScore, ...]:
    """Score and rank facts by deterministic TEXXR importance."""

    return TEXXRImportanceScorer(config).rank_facts(
        facts,
        reference_time=reference_time,
        query_entities=query_entities,
    )


def _coerce_fact(fact: TEXXRFact | Mapping[str, object] | object) -> TEXXRFact:
    if isinstance(fact, TEXXRFact):
        return fact
    if isinstance(fact, Mapping):
        return TEXXRFact.from_mapping(fact)
    values: dict[str, object] = {
        "fact_id": _read_attr(fact, "fact_id", _read_attr(fact, "id", "")),
        "tenant_id": _read_attr(fact, "tenant_id", None),
        "subject": _read_attr(fact, "subject", ""),
        "predicate": _read_attr(fact, "predicate", _read_attr(fact, "relation_type", "")),
        "object_value": _read_attr(fact, "object_value", _read_attr(fact, "object", "")),
        "observed_at": _read_attr(fact, "observed_at", _read_attr(fact, "valid_from", None)),
        "source_id": _read_attr(fact, "source_id", None),
        "source_credibility": _read_attr(fact, "source_credibility", None),
        "entity_relevance": _read_attr(fact, "entity_relevance", None),
        "entity_scores": _read_attr(fact, "entity_scores", {}),
        "corroborating_sources": _read_attr(fact, "corroborating_sources", ()),
        "retrieval_layers": _read_attr(fact, "retrieval_layers", ()),
        "impacted_layers": _read_attr(fact, "impacted_layers", ()),
        "metadata": _read_attr(fact, "metadata", {}),
    }
    return TEXXRFact.from_mapping(values)


def _score_sort_key(score: TEXXRImportanceScore) -> tuple[float, str, str, str]:
    return (-score.score, score.tenant_id or "", score.fact_id, score.score_id)


def _read_attr(value: object, name: str, default: object) -> object:
    return getattr(value, name, default)


def _stable_id(prefix: str, *parts: str) -> str:
    return f"{prefix}:{uuid5(NAMESPACE_URL, ':'.join(parts))}"


def _bounded_score(value: float) -> float:
    return round(min(max(float(value), 0.0), 1.0), 12)


def _canonical_token(value: str) -> str:
    return " ".join(value.casefold().replace("_", " ").split())


def _metadata_from_mapping(values: Mapping[str, object]) -> Mapping[str, object]:
    metadata = values.get("metadata")
    if isinstance(metadata, Mapping):
        return dict(cast(Mapping[str, object], metadata))
    return {}


def _datetime_or_none(value: object) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        return datetime.fromisoformat(value)
    raise ValueError("datetime values must be datetime instances or ISO strings")


def _string_or_none(value: object) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if text else None


def _string_tuple(values: object) -> tuple[str, ...]:
    if values is None:
        return ()
    if isinstance(values, str):
        candidates: Iterable[object] = (values,)
    elif isinstance(values, Iterable):
        candidates = values
    else:
        raise ValueError("sequence values must be strings or iterables")
    return tuple(str(value) for value in candidates if str(value))


def _sequence_from_values(
    values: Mapping[str, object], metadata: Mapping[str, object], keys: Sequence[str]
) -> tuple[str, ...]:
    for key in keys:
        if key in values:
            return _string_tuple(values[key])
        if key in metadata:
            return _string_tuple(metadata[key])
    return ()


def _float_mapping(value: object, field_name: str) -> Mapping[str, float]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be a mapping")
    result: dict[str, float] = {}
    typed_value = cast(Mapping[object, object], value)
    for key, raw_score in typed_value.items():
        score = _required_float(raw_score, f"{field_name}[{key!r}]")
        _validate_unit_interval(score, f"{field_name}[{key!r}]")
        result[str(key)] = score
    return result


def _optional_unit_float(value: object, field_name: str) -> float | None:
    if value is None or value == "":
        return None
    parsed = _required_float(value, field_name)
    _validate_unit_interval(parsed, field_name)
    return parsed


def _required_float(value: object, field_name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be numeric")
    if isinstance(value, int | float):
        parsed = float(value)
    elif isinstance(value, str):
        parsed = float(value.strip())
    else:
        raise ValueError(f"{field_name} must be numeric")
    if not isfinite(parsed):
        raise ValueError(f"{field_name} must be finite")
    return parsed


def _validate_required_text(value: str, field_name: str) -> None:
    if not value or not value.strip():
        raise ValueError(f"{field_name} is required")


def _validate_unit_interval(value: float, field_name: str) -> None:
    if not isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError(f"{field_name} must be between 0.0 and 1.0")


def _validate_non_negative_finite(value: float, field_name: str) -> None:
    if not isfinite(value) or value < 0.0:
        raise ValueError(f"{field_name} must be a non-negative finite number")

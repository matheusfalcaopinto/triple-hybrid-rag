"""Dependency-optional Granger causality validation for temporal graph edges.

Temporal graph edges can be validated without requiring live graph storage by
supplying tenant/topic-scoped edge records and in-memory time series. When the
optional ``statsmodels`` dependency is unavailable, validation returns an
operator-visible unavailable result instead of failing imports.
"""

from __future__ import annotations

import importlib
import json
import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from types import MappingProxyType
from typing import Any, cast

logger = logging.getLogger(__name__)

DEFAULT_GRANGER_P_VALUE_THRESHOLD = 0.1
DEFAULT_GRANGER_MAX_LAG = 2
MINIMUM_OBSERVATIONS_PER_LAG = 3

GrangerTester = Callable[[Sequence[float], Sequence[float], int], float | None]


class GrangerValidationStatus(str, Enum):
    """Result states for one temporal edge validation."""

    VALIDATED = "validated"
    UNVALIDATED = "unvalidated"
    UNAVAILABLE = "unavailable"
    INSUFFICIENT_DATA = "insufficient_data"
    ERROR = "error"


@dataclass(frozen=True)
class TemporalEdge:
    """Tenant/topic-scoped temporal graph edge eligible for causal validation."""

    tenant_id: str
    topic_id: str
    edge_id: str
    source_entity_id: str
    target_entity_id: str
    relation_type: str
    confidence: float = 1.0
    granger_p_value: float | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_required_text(self.tenant_id, "tenant_id")
        _validate_required_text(self.topic_id, "topic_id")
        _validate_required_text(self.edge_id, "edge_id")
        _validate_required_text(self.source_entity_id, "source_entity_id")
        _validate_required_text(self.target_entity_id, "target_entity_id")
        _validate_required_text(self.relation_type, "relation_type")
        _validate_unit_interval(self.confidence, "confidence")
        if self.granger_p_value is not None:
            _validate_unit_interval(self.granger_p_value, "granger_p_value")
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def with_granger_p_value(self, p_value: float | None) -> TemporalEdge:
        """Return a copy with persisted Granger p-value metadata applied."""

        if p_value is not None:
            _validate_unit_interval(p_value, "granger_p_value")
        return replace(self, granger_p_value=p_value)


@dataclass(frozen=True)
class TemporalSeries:
    """Tenant/topic-scoped numeric observations for one graph entity."""

    tenant_id: str
    topic_id: str
    entity_id: str
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        _validate_required_text(self.tenant_id, "tenant_id")
        _validate_required_text(self.topic_id, "topic_id")
        _validate_required_text(self.entity_id, "entity_id")
        if not self.values:
            raise ValueError("values must not be empty")
        object.__setattr__(self, "values", tuple(float(value) for value in self.values))


@dataclass(frozen=True)
class GrangerValidationPolicy:
    """Configuration for applying the Granger p-value threshold."""

    enabled: bool = True
    p_value_threshold: float = DEFAULT_GRANGER_P_VALUE_THRESHOLD
    max_lag: int = DEFAULT_GRANGER_MAX_LAG

    def __post_init__(self) -> None:
        _validate_unit_interval(self.p_value_threshold, "p_value_threshold")
        if self.max_lag < 1:
            raise ValueError("max_lag must be at least 1")


@dataclass(frozen=True)
class GrangerValidationResult:
    """Validation outcome for one temporal edge."""

    edge: TemporalEdge
    status: GrangerValidationStatus
    p_value: float | None
    validated: bool
    reason: str
    pruned: bool = False

    @property
    def relation_id(self) -> str:
        """Return the source graph relation identifier."""

        return self.edge.edge_id

    def to_record(self) -> dict[str, object]:
        """Serialize the result for CLI output or persistence adapters."""

        return {
            "tenant_id": self.edge.tenant_id,
            "topic_id": self.edge.topic_id,
            "edge_id": self.edge.edge_id,
            "source_entity_id": self.edge.source_entity_id,
            "target_entity_id": self.edge.target_entity_id,
            "relation_type": self.edge.relation_type,
            "status": self.status.value,
            "validated": self.validated,
            "pruned": self.pruned,
            "granger_p_value": self.p_value,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class GrangerValidationSummary:
    """Aggregate validation summary for a batch of temporal edges."""

    tenant_id: str
    topic_id: str
    results: tuple[GrangerValidationResult, ...]
    statsmodels_available: bool

    @property
    def edge_count(self) -> int:
        """Return total edges evaluated."""

        return len(self.results)

    @property
    def validated_count(self) -> int:
        """Return edges accepted by the Granger threshold."""

        return sum(1 for result in self.results if result.validated)

    @property
    def unvalidated_count(self) -> int:
        """Return edges rejected by the Granger threshold."""

        return sum(
            1 for result in self.results if result.status is GrangerValidationStatus.UNVALIDATED
        )

    @property
    def unavailable_count(self) -> int:
        """Return edges that could not be statistically evaluated."""

        return sum(
            1
            for result in self.results
            if result.status
            in {
                GrangerValidationStatus.UNAVAILABLE,
                GrangerValidationStatus.INSUFFICIENT_DATA,
                GrangerValidationStatus.ERROR,
            }
        )

    def to_record(self) -> dict[str, object]:
        """Serialize the batch summary for deterministic CLI output."""

        return {
            "tenant_id": self.tenant_id,
            "topic_id": self.topic_id,
            "edge_count": self.edge_count,
            "validated_count": self.validated_count,
            "unvalidated_count": self.unvalidated_count,
            "unavailable_count": self.unavailable_count,
            "statsmodels_available": self.statsmodels_available,
            "external_services_used": False,
            "results": [result.to_record() for result in self.results],
        }


class InMemoryGrangerCausalityValidator:
    """Validate temporal graph edges against deterministic in-memory series."""

    def __init__(
        self,
        *,
        policy: GrangerValidationPolicy | None = None,
        tester: GrangerTester | None = None,
    ) -> None:
        self.policy = policy or GrangerValidationPolicy()
        self._tester = tester

    def validate_edges(
        self,
        edges: Iterable[TemporalEdge],
        series: Iterable[TemporalSeries],
        *,
        tenant_id: str,
        topic_id: str,
        prune_unvalidated: bool = True,
    ) -> GrangerValidationSummary:
        """Validate all tenant/topic edges with source-target time series."""

        _validate_required_text(tenant_id, "tenant_id")
        _validate_required_text(topic_id, "topic_id")
        series_by_entity = _series_lookup(series, tenant_id=tenant_id, topic_id=topic_id)
        results = tuple(
            self.validate_edge(
                edge,
                source_values=series_by_entity.get(edge.source_entity_id),
                target_values=series_by_entity.get(edge.target_entity_id),
                prune_unvalidated=prune_unvalidated,
            )
            for edge in sorted(
                (
                    edge
                    for edge in edges
                    if edge.tenant_id == tenant_id and edge.topic_id == topic_id
                ),
                key=lambda item: item.edge_id,
            )
        )
        return GrangerValidationSummary(
            tenant_id=tenant_id,
            topic_id=topic_id,
            results=results,
            statsmodels_available=self._tester is not None or statsmodels_available(),
        )

    def validate_edge(
        self,
        edge: TemporalEdge,
        *,
        source_values: Sequence[float] | None,
        target_values: Sequence[float] | None,
        prune_unvalidated: bool = True,
    ) -> GrangerValidationResult:
        """Validate the null hypothesis that source does not Granger-cause target."""

        if not self.policy.enabled:
            return GrangerValidationResult(
                edge=edge,
                status=GrangerValidationStatus.UNAVAILABLE,
                p_value=None,
                validated=False,
                reason="granger validation policy is disabled",
            )
        if source_values is None or target_values is None:
            return GrangerValidationResult(
                edge=edge,
                status=GrangerValidationStatus.INSUFFICIENT_DATA,
                p_value=None,
                validated=False,
                reason="source or target time series is missing",
            )
        if len(source_values) != len(target_values):
            return GrangerValidationResult(
                edge=edge,
                status=GrangerValidationStatus.INSUFFICIENT_DATA,
                p_value=None,
                validated=False,
                reason="source and target time series lengths differ",
            )
        minimum_observations = self.policy.max_lag * MINIMUM_OBSERVATIONS_PER_LAG
        if len(source_values) < minimum_observations:
            return GrangerValidationResult(
                edge=edge,
                status=GrangerValidationStatus.INSUFFICIENT_DATA,
                p_value=None,
                validated=False,
                reason=f"at least {minimum_observations} observations are required",
            )

        try:
            p_value = self._run_tester(source_values, target_values)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Granger validation failed for edge %s: %s", edge.edge_id, exc)
            return GrangerValidationResult(
                edge=edge,
                status=GrangerValidationStatus.ERROR,
                p_value=None,
                validated=False,
                reason=f"granger test failed: {type(exc).__name__}",
            )
        if p_value is None:
            return GrangerValidationResult(
                edge=edge,
                status=GrangerValidationStatus.UNAVAILABLE,
                p_value=None,
                validated=False,
                reason="statsmodels is unavailable",
            )

        _validate_unit_interval(p_value, "granger_p_value")
        validated = p_value <= self.policy.p_value_threshold
        return GrangerValidationResult(
            edge=edge.with_granger_p_value(p_value),
            status=(
                GrangerValidationStatus.VALIDATED
                if validated
                else GrangerValidationStatus.UNVALIDATED
            ),
            p_value=p_value,
            validated=validated,
            pruned=not validated and prune_unvalidated,
            reason=(
                "null hypothesis rejected"
                if validated
                else "p-value exceeds Granger validation threshold"
            ),
        )

    def _run_tester(
        self, source_values: Sequence[float], target_values: Sequence[float]
    ) -> float | None:
        tester = self._tester or statsmodels_granger_p_value
        return tester(source_values, target_values, self.policy.max_lag)


def statsmodels_available() -> bool:
    """Return whether optional statsmodels Granger testing can be imported."""

    try:
        importlib.import_module("statsmodels.tsa.stattools")
    except ImportError:
        return False
    return True


def statsmodels_granger_p_value(
    source_values: Sequence[float], target_values: Sequence[float], max_lag: int
) -> float | None:
    """Return the minimum Granger p-value across lags using optional statsmodels."""

    try:
        stattools = importlib.import_module("statsmodels.tsa.stattools")
    except ImportError:
        return None
    paired_values = [
        [float(target_value), float(source_value)]
        for source_value, target_value in zip(source_values, target_values, strict=True)
    ]
    granger_tests = stattools.grangercausalitytests(paired_values, maxlag=max_lag, verbose=False)
    p_values: list[float] = []
    for lag_result in granger_tests.values():
        test_payload = lag_result[0]
        p_values.append(float(test_payload["ssr_ftest"][1]))
    return min(p_values) if p_values else None


async def load_granger_inputs_from_db(
    pool: object, *, tenant_id: str, topic_id: str, limit: int = 200
) -> tuple[tuple[TemporalEdge, ...], tuple[TemporalSeries, ...]]:
    """Load tenant/topic graph edges and explicit time series from ``rag_relations``.

    Time series must be proven in relation metadata. Supported metadata shapes are:
    ``source_series`` + ``target_series``, ``granger.source_series`` +
    ``granger.target_series``, or ``time_series`` keyed by entity id/name. Missing
    series are left missing so the validator returns ``insufficient_data`` rather
    than passing by default.
    """

    _validate_required_text(tenant_id, "tenant_id")
    _validate_required_text(topic_id, "topic_id")
    if limit < 1:
        raise ValueError("limit must be at least 1")
    rows = await _fetch_temporal_relation_rows(pool, tenant_id, topic_id, limit=limit)
    edges: list[TemporalEdge] = []
    series_by_key: dict[tuple[str, str, str], TemporalSeries] = {}
    for row in rows:
        metadata = _row_mapping(row, "metadata")
        resolved_topic = str(metadata.get("topic_id") or topic_id)
        source_id = str(_row_value(row, "subject_entity_id") or "")
        target_id = str(_row_value(row, "object_entity_id") or "")
        edge = TemporalEdge(
            tenant_id=tenant_id,
            topic_id=resolved_topic,
            edge_id=str(_row_value(row, "id") or ""),
            source_entity_id=source_id,
            target_entity_id=target_id,
            relation_type=str(_row_value(row, "relation_type") or ""),
            confidence=_optional_float(_row_value(row, "confidence", 1.0)) or 0.0,
            granger_p_value=_optional_float(metadata.get("granger_p_value")),
            metadata=metadata,
        )
        edges.append(edge)
        for item in _series_from_metadata(
            metadata,
            tenant_id=tenant_id,
            topic_id=resolved_topic,
            source_id=source_id,
            source_name=str(_row_value(row, "source_name") or ""),
            target_id=target_id,
            target_name=str(_row_value(row, "target_name") or ""),
        ):
            series_by_key[(item.tenant_id, item.topic_id, item.entity_id)] = item
    return tuple(edges), tuple(sorted(series_by_key.values(), key=lambda item: item.entity_id))


def granger_persistence_sql() -> str:
    """Return additive SQL needed to persist relation-level Granger p-values."""

    return "ALTER TABLE rag_relations ADD COLUMN IF NOT EXISTS granger_p_value REAL;"


async def _fetch_temporal_relation_rows(
    pool: object, tenant_id: str, topic_id: str, *, limit: int
) -> Sequence[object]:
    query = """
        SELECT r.id, r.tenant_id, r.relation_type, r.subject_entity_id, r.object_entity_id,
               r.confidence, r.metadata, s.name AS source_name, o.name AS target_name
        FROM rag_relations r
        JOIN rag_entities s ON s.tenant_id = r.tenant_id AND s.id = r.subject_entity_id
        JOIN rag_entities o ON o.tenant_id = r.tenant_id AND o.id = r.object_entity_id
        WHERE r.tenant_id = $1
          AND COALESCE(r.metadata->>'topic_id', $2) = $2
        ORDER BY r.created_at ASC, r.id ASC
        LIMIT $3
    """
    scoped_pool = _tenant_scoped_pool(pool)
    if scoped_pool is not None:
        return cast(Sequence[object], await scoped_pool.fetch(query, tenant_id, topic_id, limit))
    if hasattr(pool, "acquire"):
        async with pool.acquire() as connection:  # type: ignore[attr-defined]
            transaction = getattr(connection, "transaction", None)
            if callable(transaction):
                async with transaction():
                    await _set_tenant_context(connection, tenant_id)
                    return cast(
                        Sequence[object], await connection.fetch(query, tenant_id, topic_id, limit)
                    )
            await _set_tenant_context(connection, tenant_id)
            return cast(Sequence[object], await connection.fetch(query, tenant_id, topic_id, limit))
    fetch = getattr(pool, "fetch", None)
    if callable(fetch):
        return cast(Sequence[object], await fetch(query, tenant_id, topic_id, limit))
    raise ValueError("Granger validation requires an asyncpg-compatible pool")


async def _set_tenant_context(connection: object, tenant_id: str) -> None:
    execute = getattr(connection, "execute", None)
    if callable(execute):
        await execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)


def _tenant_scoped_pool(pool: object) -> Any | None:
    from triple_hybrid_rag.tenant import TenantScopedPool

    return pool if isinstance(pool, TenantScopedPool) else None


def _series_from_metadata(
    metadata: Mapping[str, object],
    *,
    tenant_id: str,
    topic_id: str,
    source_id: str,
    source_name: str,
    target_id: str,
    target_name: str,
) -> tuple[TemporalSeries, ...]:
    nested = _mapping_payload(metadata.get("granger"))
    time_series = _mapping_payload(metadata.get("time_series"))
    source_values = _number_sequence(metadata.get("source_series")) or _number_sequence(
        nested.get("source_series")
    )
    target_values = _number_sequence(metadata.get("target_series")) or _number_sequence(
        nested.get("target_series")
    )
    if source_values is None:
        source_values = _series_by_alias(time_series, source_id, source_name)
    if target_values is None:
        target_values = _series_by_alias(time_series, target_id, target_name)
    series: list[TemporalSeries] = []
    if source_values is not None:
        series.append(
            TemporalSeries(
                tenant_id=tenant_id, topic_id=topic_id, entity_id=source_id, values=source_values
            )
        )
    if target_values is not None:
        series.append(
            TemporalSeries(
                tenant_id=tenant_id, topic_id=topic_id, entity_id=target_id, values=target_values
            )
        )
    return tuple(series)


def _series_by_alias(
    time_series: Mapping[str, object], entity_id: str, entity_name: str
) -> tuple[float, ...] | None:
    for key in (entity_id, entity_name):
        if key and (values := _number_sequence(time_series.get(key))) is not None:
            return values
    return None


def _row_value(row: object, key: str, default: object = None) -> object:
    if isinstance(row, Mapping):
        return row.get(key, default)
    try:
        return row[key]  # type: ignore[index]
    except (KeyError, TypeError, IndexError):
        return getattr(row, key, default)


def _row_mapping(row: object, key: str) -> Mapping[str, object]:
    return _mapping_payload(_row_value(row, key, {}))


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


def _number_sequence(value: object) -> tuple[float, ...] | None:
    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        return None
    numbers: list[float] = []
    for item in value:
        try:
            numbers.append(float(item))
        except (TypeError, ValueError):
            return None
    return tuple(numbers) if numbers else None


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    if not isinstance(value, int | float | str):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _series_lookup(
    series: Iterable[TemporalSeries], *, tenant_id: str, topic_id: str
) -> dict[str, tuple[float, ...]]:
    return {
        item.entity_id: item.values
        for item in series
        if item.tenant_id == tenant_id and item.topic_id == topic_id
    }


def _validate_required_text(value: str, field_name: str) -> None:
    if not value.strip():
        raise ValueError(f"{field_name} is required")


def _validate_unit_interval(value: float, field_name: str) -> None:
    if value < 0.0 or value > 1.0:
        raise ValueError(f"{field_name} must be between 0.0 and 1.0")

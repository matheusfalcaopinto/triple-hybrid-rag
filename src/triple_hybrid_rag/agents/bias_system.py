"""Deterministic agent bias tracking with Brier calibration.

The bias system keeps two weight layers for each agent:

- agent-level confidence weights
- dimension-level weights scoped under each agent

All calibration is local and deterministic. No provider SDKs, network calls, or
runtime infrastructure are imported by this module.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Self

CONTRARIAN_AGENT_ID = "contrarian"
DEFAULT_DIMENSION = "general"
DEFAULT_WEIGHT = 1.0
MIN_WEIGHT = 0.0
MAX_WEIGHT = 10.0
MAX_CORRECTION = 0.20
BRIER_NEUTRAL_SCORE = 0.25


@dataclass(frozen=True)
class PredictionRecord:
    """One deterministic probabilistic prediction and observed binary outcome.

    Args:
        agent_id: Agent identifier that made the prediction.
        predicted_probability: Forecast probability in the inclusive range [0, 1].
        outcome: Observed outcome; bools are accepted as 1/0.
        dimension: Bias category or capability dimension for hierarchical weighting.
        timestamp: Optional deterministic timestamp. The first seven characters are
            used for monthly evolution if present, otherwise ``unknown`` is used.
        metadata: Safe caller-provided metadata copied into reports.
    """

    agent_id: str
    predicted_probability: float
    outcome: bool | int | float
    dimension: str = DEFAULT_DIMENSION
    timestamp: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.agent_id.strip():
            raise ValueError("agent_id is required")
        if not self.dimension.strip():
            raise ValueError("dimension is required")
        if not 0.0 <= self.predicted_probability <= 1.0:
            raise ValueError("predicted_probability must be between 0 and 1")
        if not 0.0 <= float(self.outcome) <= 1.0:
            raise ValueError("outcome must be between 0 and 1")

    @property
    def normalized_agent_id(self) -> str:
        """Return the stripped agent id."""

        return self.agent_id.strip()

    @property
    def normalized_dimension(self) -> str:
        """Return the stripped dimension id."""

        return self.dimension.strip()

    @property
    def month(self) -> str:
        """Return a deterministic month bucket for evolution reports."""

        if self.timestamp is None or len(self.timestamp.strip()) < 7:
            return "unknown"
        return self.timestamp.strip()[:7]

    def squared_error(self) -> float:
        """Return the Brier squared error contribution for this record."""

        outcome_value = float(self.outcome)
        return (self.predicted_probability - outcome_value) ** 2

    def to_dict(self) -> dict[str, Any]:
        """Return a stable JSON-compatible representation."""

        return {
            "agent_id": self.normalized_agent_id,
            "dimension": self.normalized_dimension,
            "predicted_probability": self.predicted_probability,
            "outcome": float(self.outcome),
            "timestamp": self.timestamp,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class BrierScoreResult:
    """Brier score and bounded correction for a prediction slice."""

    brier_score: float
    prediction_count: int
    correction: float
    multiplier: float

    def to_dict(self) -> dict[str, Any]:
        """Return a stable JSON-compatible representation."""

        return {
            "brier_score": self.brier_score,
            "prediction_count": self.prediction_count,
            "correction": self.correction,
            "multiplier": self.multiplier,
        }


class BrierScorer:
    """Compute mean Brier scores and bounded calibration multipliers."""

    def score(self, records: Sequence[PredictionRecord]) -> BrierScoreResult:
        """Compute mean squared prediction error and a ±20% correction.

        Empty history is neutral: score 0.25, correction 0.0, multiplier 1.0.

        Args:
            records: Prediction records to score.

        Returns:
            Brier score result with a stable bounded correction.
        """

        if not records:
            return BrierScoreResult(
                brier_score=BRIER_NEUTRAL_SCORE,
                prediction_count=0,
                correction=0.0,
                multiplier=DEFAULT_WEIGHT,
            )

        brier_score = sum(record.squared_error() for record in records) / len(records)
        raw_correction = (
            (BRIER_NEUTRAL_SCORE - brier_score) / BRIER_NEUTRAL_SCORE
        ) * MAX_CORRECTION
        correction = _clamp(raw_correction, -MAX_CORRECTION, MAX_CORRECTION)
        return BrierScoreResult(
            brier_score=brier_score,
            prediction_count=len(records),
            correction=correction,
            multiplier=DEFAULT_WEIGHT + correction,
        )


@dataclass(frozen=True)
class AgentBiasWeights:
    """Two-layer hierarchical weights for one agent."""

    agent_id: str
    agent_weight: float = DEFAULT_WEIGHT
    dimension_weights: Mapping[str, float] = field(default_factory=dict)
    locked: bool = False
    always_show: bool = False

    def effective_weight(self, dimension: str = DEFAULT_DIMENSION) -> float:
        """Return agent-level weight multiplied by the selected dimension weight."""

        normalized_dimension = dimension.strip() or DEFAULT_DIMENSION
        dimension_weight = self.dimension_weights.get(normalized_dimension, DEFAULT_WEIGHT)
        if self.locked:
            return DEFAULT_WEIGHT
        return _clamp(self.agent_weight * dimension_weight, MIN_WEIGHT, MAX_WEIGHT)

    def to_dict(self) -> dict[str, Any]:
        """Return a stable JSON-compatible representation."""

        return {
            "agent_id": self.agent_id,
            "agent_weight": self.agent_weight,
            "dimension_weights": dict(sorted(self.dimension_weights.items())),
            "locked": self.locked,
            "always_show": self.always_show,
        }


@dataclass(frozen=True)
class MonthlyEvolutionPoint:
    """Deterministic monthly calibration summary."""

    month: str
    prediction_count: int
    brier_score: float
    correction: float
    effective_weight: float

    def to_dict(self) -> dict[str, Any]:
        """Return a stable JSON-compatible representation."""

        return {
            "month": self.month,
            "prediction_count": self.prediction_count,
            "brier_score": self.brier_score,
            "correction": self.correction,
            "effective_weight": self.effective_weight,
        }


@dataclass(frozen=True)
class AgentBiasReport:
    """Display-ready deterministic report for one agent."""

    agent_id: str
    weights: AgentBiasWeights
    brier: BrierScoreResult
    monthly_evolution: tuple[MonthlyEvolutionPoint, ...]
    shown: bool
    contrarian: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return a stable JSON-compatible representation."""

        return {
            "agent_id": self.agent_id,
            "weights": self.weights.to_dict(),
            "brier": self.brier.to_dict(),
            "monthly_evolution": [point.to_dict() for point in self.monthly_evolution],
            "shown": self.shown,
            "contrarian": self.contrarian,
        }


@dataclass(frozen=True)
class ContrarianAgent:
    """Mandatory devil's advocate agent with locked weight and always-shown behavior."""

    agent_id: str = CONTRARIAN_AGENT_ID
    weight: float = DEFAULT_WEIGHT
    always_show: bool = True

    def __post_init__(self) -> None:
        if self.weight != DEFAULT_WEIGHT:
            object.__setattr__(self, "weight", DEFAULT_WEIGHT)

    def challenge(self, claim: str, *, context: str = "") -> str:
        """Return a deterministic devil's advocate challenge."""

        cleaned_claim = claim.strip() or "the current claim"
        cleaned_context = context.strip()
        if cleaned_context:
            return (
                f"Contrarian challenge: test whether '{cleaned_claim}' still holds when "
                f"the strongest counter-evidence is considered: {cleaned_context}"
            )
        return (
            f"Contrarian challenge: test assumptions, missing evidence, and downside risk for "
            f"'{cleaned_claim}'."
        )

    def weights(self) -> AgentBiasWeights:
        """Return the locked bias weights for display and fusion."""

        return AgentBiasWeights(
            agent_id=self.agent_id,
            agent_weight=DEFAULT_WEIGHT,
            dimension_weights={},
            locked=True,
            always_show=True,
        )


class BiasTracker:
    """Track two-layer agent bias weights and deterministic Brier calibration."""

    def __init__(
        self,
        *,
        agent_weights: Mapping[str, float] | None = None,
        dimension_weights: Mapping[str, Mapping[str, float]] | None = None,
        scorer: BrierScorer | None = None,
        contrarian: ContrarianAgent | None = None,
    ) -> None:
        self._agent_weights: dict[str, float] = {}
        self._baseline_agent_weights: dict[str, float] = {}
        self._dimension_weights: dict[str, dict[str, float]] = {}
        self._scorer = scorer or BrierScorer()
        self._contrarian = contrarian or ContrarianAgent()
        for agent_id, weight in (agent_weights or {}).items():
            self.set_agent_weight(agent_id, weight)
        for agent_id, dimensions in (dimension_weights or {}).items():
            for dimension, weight in dimensions.items():
                self.set_dimension_weight(agent_id, dimension, weight)
        self._ensure_contrarian()

    def set_agent_weight(self, agent_id: str, weight: float) -> Self:
        """Set the top-level agent weight, preserving the contrarian lock."""

        normalized_agent = _normalize_id(agent_id, "agent_id")
        weight = _clamp(weight, MIN_WEIGHT, MAX_WEIGHT)
        if normalized_agent == self._contrarian.agent_id:
            self._agent_weights[normalized_agent] = DEFAULT_WEIGHT
            return self
        self._agent_weights[normalized_agent] = _clamp(weight, MIN_WEIGHT, MAX_WEIGHT)
        self._baseline_agent_weights[normalized_agent] = self._agent_weights[normalized_agent]
        return self

    def set_dimension_weight(self, agent_id: str, dimension: str, weight: float) -> Self:
        """Set a second-layer dimension weight under one agent."""

        normalized_agent = _normalize_id(agent_id, "agent_id")
        normalized_dimension = _normalize_id(dimension, "dimension")
        weight = _clamp(weight, MIN_WEIGHT, MAX_WEIGHT)
        if normalized_agent == self._contrarian.agent_id:
            return self
        self._dimension_weights.setdefault(normalized_agent, {})[normalized_dimension] = _clamp(
            weight, MIN_WEIGHT, MAX_WEIGHT
        )
        return self

    def weights_for(self, agent_id: str) -> AgentBiasWeights:
        """Return hierarchical weights for one agent."""

        normalized_agent = _normalize_id(agent_id, "agent_id")
        if normalized_agent == self._contrarian.agent_id:
            return self._contrarian.weights()
        return AgentBiasWeights(
            agent_id=normalized_agent,
            agent_weight=self._agent_weights.get(normalized_agent, DEFAULT_WEIGHT),
            dimension_weights=dict(self._dimension_weights.get(normalized_agent, {})),
        )

    def effective_weight(self, agent_id: str, dimension: str = DEFAULT_DIMENSION) -> float:
        """Return the two-layer effective weight for an agent and dimension."""

        return self.weights_for(agent_id).effective_weight(dimension)

    def apply_brier_corrections(
        self, records: Sequence[PredictionRecord]
    ) -> dict[str, AgentBiasWeights]:
        """Apply bounded Brier calibration to agent and dimension weights.

        Args:
            records: Prediction records grouped by agent and dimension.

        Returns:
            Updated weights keyed by agent id, including the locked contrarian.
        """

        agent_records: dict[str, list[PredictionRecord]] = defaultdict(list)
        dimension_records: dict[tuple[str, str], list[PredictionRecord]] = defaultdict(list)
        for record in records:
            agent_records[record.normalized_agent_id].append(record)
            dimension_records[(record.normalized_agent_id, record.normalized_dimension)].append(
                record
            )

        for agent_id, grouped_records in agent_records.items():
            if agent_id == self._contrarian.agent_id:
                continue
            current_weight = self._agent_weights.get(agent_id, DEFAULT_WEIGHT)
            score = self._scorer.score(tuple(grouped_records))
            self._agent_weights[agent_id] = _clamp(
                current_weight * score.multiplier, MIN_WEIGHT, MAX_WEIGHT
            )

        for (agent_id, dimension), grouped_records in dimension_records.items():
            if agent_id == self._contrarian.agent_id:
                continue
            current_weight = self._dimension_weights.get(agent_id, {}).get(
                dimension, DEFAULT_WEIGHT
            )
            score = self._scorer.score(tuple(grouped_records))
            self.set_dimension_weight(agent_id, dimension, current_weight * score.multiplier)

        self._ensure_contrarian()
        return self.all_weights()

    def report(
        self,
        agent_id: str,
        records: Sequence[PredictionRecord] = (),
        *,
        show: bool = True,
    ) -> AgentBiasReport:
        """Build a deterministic report for one agent.

        Args:
            agent_id: Agent to report.
            records: Optional prediction history. Records for other agents are ignored.
            show: Caller display preference. The contrarian ignores this and is shown.

        Returns:
            Display-ready agent bias report.
        """

        normalized_agent = _normalize_id(agent_id, "agent_id")
        agent_records = tuple(
            record for record in records if record.normalized_agent_id == normalized_agent
        )
        weights = self.weights_for(normalized_agent)
        return AgentBiasReport(
            agent_id=normalized_agent,
            weights=weights,
            brier=self._scorer.score(agent_records),
            monthly_evolution=self._monthly_evolution(normalized_agent, agent_records),
            shown=show or weights.always_show,
            contrarian=normalized_agent == self._contrarian.agent_id,
        )

    def display_reports(
        self,
        agent_ids: Sequence[str],
        records: Sequence[PredictionRecord] = (),
    ) -> tuple[AgentBiasReport, ...]:
        """Return display reports with the contrarian included by default."""

        normalized_agents = {_normalize_id(agent_id, "agent_id") for agent_id in agent_ids}
        normalized_agents.add(self._contrarian.agent_id)
        return tuple(self.report(agent_id, records) for agent_id in sorted(normalized_agents))

    def all_weights(self) -> dict[str, AgentBiasWeights]:
        """Return all known weights, including the locked contrarian."""

        self._ensure_contrarian()
        agent_ids = (
            set(self._agent_weights) | set(self._dimension_weights) | {self._contrarian.agent_id}
        )
        return {agent_id: self.weights_for(agent_id) for agent_id in sorted(agent_ids)}

    def _monthly_evolution(
        self,
        agent_id: str,
        records: Sequence[PredictionRecord],
    ) -> tuple[MonthlyEvolutionPoint, ...]:
        monthly_records: dict[str, list[PredictionRecord]] = defaultdict(list)
        for record in records:
            monthly_records[record.month].append(record)

        points: list[MonthlyEvolutionPoint] = []
        running_weight = self._baseline_agent_weights.get(agent_id, DEFAULT_WEIGHT)
        for month in sorted(monthly_records):
            score = self._scorer.score(tuple(monthly_records[month]))
            if agent_id == self._contrarian.agent_id:
                running_weight = DEFAULT_WEIGHT
            else:
                running_weight = _clamp(running_weight * score.multiplier, MIN_WEIGHT, MAX_WEIGHT)
            points.append(
                MonthlyEvolutionPoint(
                    month=month,
                    prediction_count=score.prediction_count,
                    brier_score=score.brier_score,
                    correction=score.correction,
                    effective_weight=running_weight,
                )
            )
        return tuple(points)

    def _ensure_contrarian(self) -> None:
        self._agent_weights[self._contrarian.agent_id] = DEFAULT_WEIGHT
        self._dimension_weights.pop(self._contrarian.agent_id, None)


def default_bias_report(agent_id: str) -> AgentBiasReport:
    """Return a deterministic empty-history report for CLI/default callers."""

    return BiasTracker().report(agent_id)


def _normalize_id(value: str, field_name: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field_name} is required")
    return normalized


def _clamp(value: float, lower: float, upper: float) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError("weight or correction must be a finite number")
    return min(max(value, lower), upper)


__all__ = [
    "BRIER_NEUTRAL_SCORE",
    "CONTRARIAN_AGENT_ID",
    "MAX_CORRECTION",
    "AgentBiasReport",
    "AgentBiasWeights",
    "BiasTracker",
    "BrierScoreResult",
    "BrierScorer",
    "ContrarianAgent",
    "MonthlyEvolutionPoint",
    "PredictionRecord",
    "default_bias_report",
]

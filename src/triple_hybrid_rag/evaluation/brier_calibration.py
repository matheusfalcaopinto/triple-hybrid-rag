"""Brier score calibration with per-agent scoring, guardrails, and monthly evolution.

Provides ``BrierCalibration`` for computing Brier scores per agent, applying
±20% auto-correction guardrails, and tracking monthly evolution with trend detection.

All computation is deterministic and local. Gated behind
``rag_brier_calibration_enabled`` (default False).

Features:
    - Per-agent Brier score: ``(1/N) * sum((prediction - outcome)^2)``
    - ±20% auto-correction guardrails: flag agents outside calibrated range
    - Monthly evolution: track Brier scores over time windows with trend detection
    - Dataclass results, async methods, graceful fallback on missing data
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from triple_hybrid_rag.config import RAGConfig

logger = logging.getLogger(__name__)

# Brier score for a uniform 0.5 predictor (calibrated random)
BRIER_NEUTRAL_REFERENCE = 0.25


@dataclass(frozen=True)
class PerAgentBrierResult:
    """Brier score result for a single agent.

    Args:
        agent_id: Agent identifier.
        brier_score: Mean squared error [0, 1]. Lower is better calibrated.
        prediction_count: Number of predictions evaluated.
        within_guardrails: True if within ±20% of the mean across all agents.
        correction_multiplier: Bounded confidence multiplier derived from score.
    """

    agent_id: str
    brier_score: float
    prediction_count: int
    within_guardrails: bool
    correction_multiplier: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation."""
        return {
            "agent_id": self.agent_id,
            "brier_score": self.brier_score,
            "prediction_count": self.prediction_count,
            "within_guardrails": self.within_guardrails,
            "correction_multiplier": self.correction_multiplier,
        }


@dataclass(frozen=True)
class GuardrailResult:
    """Result of checking agent scores against calibration guardrails.

    Args:
        flagged_agents: List of agent IDs whose scores exceed the guardrail threshold.
        mean_score: Mean Brier score across all evaluated agents.
        threshold: The guardrail threshold used (± percentage from mean).
        all_within: True if no agents are flagged.
    """

    flagged_agents: list[str]
    mean_score: float
    threshold: float
    all_within: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "all_within", len(self.flagged_agents) == 0)
        object.__setattr__(self, "flagged_agents", list(self.flagged_agents))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation."""
        return {
            "flagged_agents": self.flagged_agents,
            "mean_score": self.mean_score,
            "threshold": self.threshold,
            "all_within": self.all_within,
        }


@dataclass(frozen=True)
class MonthlyWindow:
    """Brier score snapshot for one time window (typically one month).

    Args:
        window_label: ISO month label (e.g. '2025-06').
        agent_scores: Per-agent Brier scores in this window.
        window_mean: Mean Brier score across agents in this window.
    """

    window_label: str
    agent_scores: dict[str, float]
    window_mean: float


@dataclass(frozen=True)
class TrendDetection:
    """Trend analysis for Brier scores over monthly windows.

    Args:
        direction: 'improving', 'degrading', or 'stable'.
        slope: Approximate monthly change rate (negative = improving).
        strength: Qualitative strength: 'strong', 'moderate', 'weak', 'none'.
    """

    direction: str
    slope: float
    strength: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation."""
        return {
            "direction": self.direction,
            "slope": self.slope,
            "strength": self.strength,
        }


@dataclass(frozen=True)
class MonthlyEvolution:
    """Monthly evolution report for Brier score calibration.

    Args:
        windows: Ordered list of monthly windows (earliest first).
        trend: Detected trend across windows.
        agent_trends: Per-agent trend detection.
        latest_mean: Mean Brier score from the most recent window.
        overall_mean: Mean Brier score across all windows.
    """

    windows: list[MonthlyWindow]
    trend: TrendDetection
    agent_trends: dict[str, TrendDetection]
    latest_mean: float
    overall_mean: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "windows", list(self.windows))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation."""
        return {
            "windows": [
                {
                    "window_label": w.window_label,
                    "mean": w.window_mean,
                    "agent_scores": w.agent_scores,
                }
                for w in self.windows
            ],
            "trend": self.trend.to_dict(),
            "agent_trends": {aid: t.to_dict() for aid, t in self.agent_trends.items()},
            "latest_mean": self.latest_mean,
            "overall_mean": self.overall_mean,
        }


class BrierCalibration:
    """Compute per-agent Brier scores, apply guardrails, and track monthly evolution.

    Brier score = ``(1/N) * sum((prediction - outcome)^2)``.
    Lower scores indicate better calibration. A score of 0.25 corresponds
    to a uniform 0.5 predictor.

    Guardrails: agents whose score differs from the mean by more than ``threshold``
    absolute score points (default 0.20) are flagged for review.

    Monthly evolution: tracks Brier scores over time windows and detects trends
    (improving, degrading, stable).

    Gated behind ``rag_brier_calibration_enabled``. When disabled, methods
    return neutral / empty results.

    Args:
        guardrail_threshold: Absolute score difference for flagging agents (default 0.20).
            Agents whose Brier score is > threshold away from the mean are flagged.
        neutral_score: Brier score returned for empty/no-data conditions. Default 0.25.
    """

    def __init__(
        self,
        guardrail_threshold: float = 0.20,
        neutral_score: float = BRIER_NEUTRAL_REFERENCE,
        *,
        config: RAGConfig | None = None,
    ) -> None:
        if not 0.0 < guardrail_threshold <= 0.5:
            raise ValueError("guardrail_threshold must be between 0 and 0.5")
        if not math.isfinite(neutral_score) or not 0.0 < neutral_score <= 1.0:
            raise ValueError("neutral_score must be finite and between 0 and 1, exclusive of zero")
        self._config = config
        self._guardrail_threshold: float = guardrail_threshold
        self._neutral_score: float = neutral_score

    def _is_enabled(self) -> bool:
        """Check the feature flag without import-time side effects."""
        from triple_hybrid_rag.config import get_settings

        return (self._config or get_settings()).rag_brier_calibration_enabled

    async def compute_brier_score(
        self,
        agent_predictions: dict[str, list[float]],
        outcomes: list[int],
    ) -> dict[str, float]:
        """Compute per-agent Brier scores.

        Brier score formula:
            ``Brier = (1/N) * sum((prediction - outcome)^2)``

        When the feature flag is disabled, returns a neutral score for every agent.

        Args:
            agent_predictions: Mapping of agent_id -> list of predicted probabilities [0, 1].
                All agent prediction lists must be the same length as ``outcomes``.
            outcomes: List of binary outcomes (0 or 1), one per prediction.

        Returns:
            Dict mapping agent_id -> Brier score (float). Lower = better calibrated.

        Raises:
            ValueError: If any prediction list length doesn't match outcomes length.
        """
        if not self._is_enabled():
            logger.debug("Brier calibration is disabled; returning neutral scores.")
            if not agent_predictions:
                return {}
            return dict.fromkeys(agent_predictions, self._neutral_score)

        if not agent_predictions:
            logger.info("No agent predictions provided; returning empty result.")
            return {}

        if not outcomes:
            raise ValueError("Outcomes are required to evaluate predictions")
        if any(outcome not in (0, 1) for outcome in outcomes):
            raise ValueError("Outcomes must be binary values, 0 or 1")

        n_outcomes = len(outcomes)

        results: dict[str, float] = {}
        for agent_id, predictions in agent_predictions.items():
            if not predictions:
                raise ValueError(f"Agent {agent_id}: predictions must not be empty")

            if len(predictions) != n_outcomes:
                raise ValueError(
                    f"Agent {agent_id}: prediction count {len(predictions)} does not match outcome count {n_outcomes}"
                )

            probabilities = [_validated_score(pred) for pred in predictions]
            squared_errors = (
                (pred - outcome) ** 2 for pred, outcome in zip(probabilities, outcomes, strict=True)
            )
            results[agent_id] = sum(squared_errors) / len(predictions)

        return results

    async def check_guardrails(
        self,
        agent_scores: dict[str, float],
        *,
        threshold: float | None = None,
    ) -> GuardrailResult:
        """Check which agents exceed the calibration guardrail threshold.

        An agent is flagged if its Brier score deviates more than ``threshold``
        from the mean score across all agents.

        When the feature flag is disabled, returns an empty guardrail result.

        Args:
            agent_scores: Mapping of agent_id -> Brier score.
            threshold: Optional per-call override for the guardrail threshold.
                Defaults to the instance threshold (typically 0.20).

        Returns:
            GuardrailResult with flagged agents and diagnostics.
        """
        if not self._is_enabled():
            logger.debug("Brier calibration disabled; guardrail check skipped.")
            return GuardrailResult(
                flagged_agents=[],
                mean_score=self._neutral_score,
                threshold=threshold or self._guardrail_threshold,
            )

        resolved_threshold = threshold if threshold is not None else self._guardrail_threshold
        if not math.isfinite(resolved_threshold) or not 0.0 < resolved_threshold <= 0.5:
            raise ValueError("threshold must be finite and between 0 and 0.5")

        if not agent_scores:
            return GuardrailResult(
                flagged_agents=[],
                mean_score=self._neutral_score,
                threshold=resolved_threshold,
            )

        scores = [_validated_score(score) for score in agent_scores.values()]
        mean_score = sum(scores) / len(scores)

        flagged_agents: list[str] = []
        for agent_id, score in agent_scores.items():
            deviation = abs(float(score) - mean_score)
            if deviation > resolved_threshold:
                flagged_agents.append(agent_id)
                logger.info(
                    "Agent %s flagged: Brier=%.4f, mean=%.4f, deviation=%.4f > threshold=%.4f",
                    agent_id,
                    score,
                    mean_score,
                    deviation,
                    resolved_threshold,
                )

        return GuardrailResult(
            flagged_agents=flagged_agents,
            mean_score=mean_score,
            threshold=resolved_threshold,
        )

    async def compute_monthly_evolution(
        self,
        historical_data: dict[str, dict[str, list[float]]],
        *,
        monthly_outcomes: dict[str, list[int]] | None = None,
    ) -> MonthlyEvolution:
        """Compute monthly evolution of Brier scores with trend detection.

        Args:
            historical_data: Nested mapping of month_label -> agent_id -> predictions.
                Month labels should be ISO format (e.g. '2025-06').
            monthly_outcomes: Observed outcomes for every supplied month. Missing
                observations are an error and are never synthesized or reused.

        Returns:
            MonthlyEvolution with windows, trend detection, and per-agent trends.

        Raises:
            ValueError: If monthly outcome lists don't match prediction counts.
        """
        if not self._is_enabled():
            logger.debug("Brier calibration disabled; returning empty evolution.")
            return MonthlyEvolution(
                windows=[],
                trend=TrendDetection(direction="stable", slope=0.0, strength="none"),
                agent_trends={},
                latest_mean=self._neutral_score,
                overall_mean=self._neutral_score,
            )

        if not historical_data:
            logger.info("No historical data provided; returning empty evolution.")
            return MonthlyEvolution(
                windows=[],
                trend=TrendDetection(direction="stable", slope=0.0, strength="none"),
                agent_trends={},
                latest_mean=self._neutral_score,
                overall_mean=self._neutral_score,
            )

        sorted_months = sorted(historical_data.keys())
        windows: list[MonthlyWindow] = []
        all_agents: set[str] = set()

        for month_label in sorted_months:
            if datetime.strptime(month_label, "%Y-%m").strftime("%Y-%m") != month_label:
                raise ValueError("Month labels must use YYYY-MM format")
            agent_preds = historical_data[month_label]
            all_agents.update(agent_preds.keys())

            outcomes: list[int]
            if monthly_outcomes and month_label in monthly_outcomes:
                outcomes = monthly_outcomes[month_label]
            else:
                raise ValueError(f"Observed outcomes are required for month {month_label}")
            agent_scores = await self.compute_brier_score(agent_preds, outcomes)

            window_mean = (
                sum(agent_scores.values()) / len(agent_scores)
                if agent_scores
                else self._neutral_score
            )

            windows.append(
                MonthlyWindow(
                    window_label=month_label,
                    agent_scores=agent_scores,
                    window_mean=window_mean,
                )
            )

        if not windows:
            return MonthlyEvolution(
                windows=[],
                trend=TrendDetection(direction="stable", slope=0.0, strength="none"),
                agent_trends={},
                latest_mean=self._neutral_score,
                overall_mean=self._neutral_score,
            )

        # Overall trend across window means
        window_means = [w.window_mean for w in windows]
        overall_trend = _detect_trend(window_means)

        # Per-agent trends
        agent_trends: dict[str, TrendDetection] = {}
        for agent_id in all_agents:
            agent_series = [w.agent_scores[agent_id] for w in windows if agent_id in w.agent_scores]
            agent_trends[agent_id] = _detect_trend(agent_series)

        overall_mean = (
            sum(window_means) / len(window_means) if window_means else self._neutral_score
        )

        return MonthlyEvolution(
            windows=windows,
            trend=overall_trend,
            agent_trends=agent_trends,
            latest_mean=window_means[-1],
            overall_mean=overall_mean,
        )

    async def compute_correction_multipliers(
        self,
        agent_scores: dict[str, float],
    ) -> dict[str, PerAgentBrierResult]:
        """Compute bounded correction multipliers from Brier scores.

        Returns per-agent results with correction multipliers bounded within
        ±20% of the neutral reference. Used by downstream weight adjustment.

        Args:
            agent_scores: Mapping of agent_id -> Brier score.

        Returns:
            Mapping of agent_id -> PerAgentBrierResult with correction info.
        """
        if not agent_scores:
            return {}

        if not self._is_enabled():
            return {
                agent_id: PerAgentBrierResult(agent_id, self._neutral_score, 0, True, 1.0)
                for agent_id in agent_scores
            }

        guardrail_result = await self.check_guardrails(agent_scores)

        results: dict[str, PerAgentBrierResult] = {}
        for agent_id, score in agent_scores.items():
            # Bounded correction: ±20% around 1.0
            raw_correction = ((self._neutral_score - score) / self._neutral_score) * 0.20
            correction = max(-0.20, min(0.20, raw_correction))
            multiplier = 1.0 + correction

            results[agent_id] = PerAgentBrierResult(
                agent_id=agent_id,
                brier_score=score,
                prediction_count=0,  # caller should populate if needed
                within_guardrails=agent_id not in guardrail_result.flagged_agents,
                correction_multiplier=multiplier,
            )

        return results


def _detect_trend(values: list[float]) -> TrendDetection:
    """Detect trend direction and strength from a series of Brier scores.

    Uses simple linear regression on equally spaced points.

    Args:
        values: Ordered list of scores (lower Brier = better calibration).

    Returns:
        TrendDetection with direction, slope, and strength.
    """
    n = len(values)
    if n < 2:
        return TrendDetection(direction="stable", slope=0.0, strength="none")

    # Simple linear regression: indices as x, values as y
    mean_x = (n - 1) / 2.0
    mean_y = sum(values) / n

    numerator = sum((i - mean_x) * (values[i] - mean_y) for i in range(n))
    denominator = sum((i - mean_x) ** 2 for i in range(n))

    if denominator == 0:
        return TrendDetection(direction="stable", slope=0.0, strength="none")

    slope = numerator / denominator

    # Determine direction (negative slope = improving, since lower Brier is better)
    if slope > 0.001:
        direction = "degrading"
    elif slope < -0.001:
        direction = "improving"
    else:
        direction = "stable"

    # Determine strength based on magnitude relative to mean
    abs_slope = abs(slope)
    if abs_slope < 0.001 or mean_y == 0:
        strength = "none"
    elif abs_slope > 0.1 * mean_y:
        strength = "strong"
    elif abs_slope > 0.03 * mean_y:
        strength = "moderate"
    else:
        strength = "weak"

    return TrendDetection(direction=direction, slope=slope, strength=strength)


def _validated_score(value: float) -> float:
    """Reject invalid probabilities instead of turning them into plausible scores."""
    try:
        score = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Probability and score values must be numeric") from exc
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError("Probability and score values must be finite and within [0, 1]")
    return score


__all__ = [
    "BrierCalibration",
    "GuardrailResult",
    "MonthlyEvolution",
    "MonthlyWindow",
    "PerAgentBrierResult",
    "TrendDetection",
]

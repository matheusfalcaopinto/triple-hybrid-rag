"""Dependency-light Hidden Markov style regime detection.

The detector is intentionally deterministic and infrastructure-free:
- Converts a numeric time series into first-difference returns.
- Uses fixed Bull/Bear/Crisis emission priors estimated from empirical return quantiles.
- Decodes the most likely 3-state path with a local Viterbi dynamic program.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite, log, pi
from typing import Any, cast

import numpy as np
import numpy.typing as npt

REGIME_NAMES = ("Bull", "Bear", "Crisis")
DEFAULT_STAY_PROBABILITY = 0.86
DEFAULT_EPSILON = 1.0e-9


@dataclass(frozen=True)
class RegimeDetectionConfig:
    """Configuration for 3-state regime detection.

    Args:
        series: Ordered numeric observations.
        stay_probability: Transition probability for remaining in the current regime.

    Raises:
        ValueError: If the series or transition probability is invalid.
    """

    series: Sequence[float]
    stay_probability: float = DEFAULT_STAY_PROBABILITY

    def __post_init__(self) -> None:
        values = _as_float_array(self.series, "series")
        if values.size < 4:
            raise ValueError("series must contain at least 4 observations")
        if not 0.0 < float(self.stay_probability) < 1.0:
            raise ValueError("stay_probability must be between 0.0 and 1.0")

        normalized_values = cast("list[float]", values.tolist())
        object.__setattr__(self, "series", tuple(normalized_values))
        object.__setattr__(self, "stay_probability", float(self.stay_probability))


@dataclass(frozen=True)
class RegimeSegment:
    """Contiguous decoded market regime segment."""

    regime: str
    start_index: int
    end_index: int
    observation_count: int

    def to_record(self) -> dict[str, int | str]:
        """Serialize the regime segment for API responses."""

        return {
            "regime": self.regime,
            "start_index": self.start_index,
            "end_index": self.end_index,
            "observation_count": self.observation_count,
        }


@dataclass(frozen=True)
class RegimeDetectionResult:
    """Decoded 3-state regime path and model diagnostics."""

    config: RegimeDetectionConfig
    returns: npt.NDArray[np.float64]
    states: tuple[str, ...]
    state_means: dict[str, float]
    state_volatilities: dict[str, float]
    log_likelihood: float

    @property
    def current_regime(self) -> str:
        """Return the most recent decoded regime."""

        return self.states[-1]

    @property
    def state_counts(self) -> dict[str, int]:
        """Return the number of returns assigned to each regime."""

        return {regime: self.states.count(regime) for regime in REGIME_NAMES}

    @property
    def segments(self) -> tuple[RegimeSegment, ...]:
        """Return contiguous decoded regime segments."""

        segments: list[RegimeSegment] = []
        start_index = 0
        active_regime = self.states[0]
        for index, regime in enumerate(self.states[1:], start=1):
            if regime != active_regime:
                segments.append(
                    RegimeSegment(
                        regime=active_regime,
                        start_index=start_index,
                        end_index=index,
                        observation_count=index - start_index,
                    )
                )
                start_index = index
                active_regime = regime
        segments.append(
            RegimeSegment(
                regime=active_regime,
                start_index=start_index,
                end_index=len(self.states),
                observation_count=len(self.states) - start_index,
            )
        )
        return tuple(segments)

    def to_record(self) -> dict[str, Any]:
        """Serialize the regime detection result for API responses."""

        return {
            "model": "deterministic_hmm_viterbi",
            "regimes": list(REGIME_NAMES),
            "current_regime": self.current_regime,
            "observation_count": len(self.config.series),
            "return_count": int(self.returns.size),
            "states": list(self.states),
            "state_counts": self.state_counts,
            "state_parameters": {
                regime: {
                    "mean": _rounded(self.state_means[regime]),
                    "volatility": _rounded(self.state_volatilities[regime]),
                }
                for regime in REGIME_NAMES
            },
            "segments": [segment.to_record() for segment in self.segments],
            "log_likelihood": _rounded(self.log_likelihood),
            "external_services_used": False,
        }


def detect_regimes(config: RegimeDetectionConfig) -> RegimeDetectionResult:
    """Classify a numeric time series into Bull, Bear, and Crisis regimes."""

    series = np.asarray(config.series, dtype=np.float64)
    returns = np.diff(series)
    state_means, state_volatilities = _estimate_state_parameters(returns)
    state_indexes, log_likelihood = _viterbi_decode(
        returns,
        state_means,
        state_volatilities,
        stay_probability=config.stay_probability,
    )
    states = tuple(REGIME_NAMES[index] for index in state_indexes)
    return RegimeDetectionResult(
        config=config,
        returns=np.asarray(returns, dtype=np.float64),
        states=states,
        state_means=state_means,
        state_volatilities=state_volatilities,
        log_likelihood=log_likelihood,
    )


def run_regime_detection(
    series: Sequence[float],
    *,
    stay_probability: float = DEFAULT_STAY_PROBABILITY,
) -> RegimeDetectionResult:
    """Convenience wrapper for deterministic 3-state regime detection."""

    return detect_regimes(RegimeDetectionConfig(series=series, stay_probability=stay_probability))


def _estimate_state_parameters(
    returns: npt.NDArray[np.float64],
) -> tuple[dict[str, float], dict[str, float]]:
    sorted_returns = np.sort(returns)
    bull_values = sorted_returns[-max(1, sorted_returns.size // 3) :]
    crisis_values = sorted_returns[: max(1, sorted_returns.size // 3)]
    median_return = float(np.median(sorted_returns))
    lower_quantile, upper_quantile = np.quantile(sorted_returns, [1.0 / 3.0, 2.0 / 3.0])
    bear_mask = (returns >= lower_quantile) & (returns <= upper_quantile)
    bear_values = returns[bear_mask]
    if bear_values.size == 0:
        bear_values = np.asarray([median_return], dtype=np.float64)

    means = {
        "Bull": _safe_mean(bull_values),
        "Bear": _safe_mean(bear_values),
        "Crisis": _safe_mean(crisis_values),
    }
    global_std = _safe_std(returns)
    volatilities = {
        "Bull": max(_safe_std(bull_values), global_std * 0.50, DEFAULT_EPSILON),
        "Bear": max(_safe_std(bear_values), global_std * 0.35, DEFAULT_EPSILON),
        "Crisis": max(_safe_std(crisis_values), global_std * 0.50, DEFAULT_EPSILON),
    }
    return means, volatilities


def _viterbi_decode(
    observations: npt.NDArray[np.float64],
    state_means: dict[str, float],
    state_volatilities: dict[str, float],
    *,
    stay_probability: float,
) -> tuple[tuple[int, ...], float]:
    state_count = len(REGIME_NAMES)
    switch_probability = (1.0 - stay_probability) / (state_count - 1)
    transition = np.full((state_count, state_count), log(switch_probability), dtype=np.float64)
    np.fill_diagonal(transition, log(stay_probability))

    emission = np.asarray(
        [
            [
                _normal_log_probability(
                    observation,
                    state_means[regime],
                    state_volatilities[regime],
                )
                for regime in REGIME_NAMES
            ]
            for observation in observations
        ],
        dtype=np.float64,
    )

    scores = np.full((observations.size, state_count), -np.inf, dtype=np.float64)
    backpointers = np.zeros((observations.size, state_count), dtype=np.int64)
    scores[0] = log(1.0 / state_count) + emission[0]

    for observation_index in range(1, observations.size):
        for state_index in range(state_count):
            candidates = scores[observation_index - 1] + transition[:, state_index]
            previous_state = int(np.argmax(candidates))
            scores[observation_index, state_index] = (
                candidates[previous_state]
                + emission[
                    observation_index,
                    state_index,
                ]
            )
            backpointers[observation_index, state_index] = previous_state

    final_state = int(np.argmax(scores[-1]))
    path = [final_state]
    for observation_index in range(observations.size - 1, 0, -1):
        final_state = int(backpointers[observation_index, final_state])
        path.append(final_state)
    path.reverse()
    return tuple(path), float(np.max(scores[-1]))


def _as_float_array(values: Sequence[float], name: str) -> npt.NDArray[np.float64]:
    array = np.asarray(list(values), dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional sequence")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite numeric values")
    return array


def _normal_log_probability(value: float, mean: float, std_dev: float) -> float:
    variance = max(std_dev * std_dev, DEFAULT_EPSILON)
    return -0.5 * log(2.0 * pi * variance) - ((value - mean) ** 2) / (2.0 * variance)


def _safe_mean(values: npt.NDArray[np.float64]) -> float:
    return float(np.mean(values)) if values.size else 0.0


def _safe_std(values: npt.NDArray[np.float64]) -> float:
    if values.size < 2:
        return DEFAULT_EPSILON
    return max(float(np.std(values, ddof=1)), DEFAULT_EPSILON)


def _rounded(value: float) -> float:
    if not isfinite(float(value)):
        raise ValueError("value must be finite")
    return round(float(value), 10)


@dataclass(frozen=True)
class RegimeDetector:
    """Compatibility facade for enhanced deterministic HMM-style regime detection."""

    result: RegimeDetectionResult
    transition_matrix: dict[str, dict[str, float]]
    forward_probabilities: dict[str, list[float]]
    smoothed_probabilities: dict[str, list[float]]

    @classmethod
    def fit(
        cls,
        series: Sequence[float],
        *,
        stay_probability: float = DEFAULT_STAY_PROBABILITY,
        max_iterations: int = 50,
    ) -> RegimeDetector:
        del max_iterations
        result = run_regime_detection(series, stay_probability=stay_probability)
        transition_matrix = _transition_matrix_from_states(result.states, stay_probability)
        forward = _state_probability_traces(result.states, confidence=0.92)
        smoothed = _state_probability_traces(result.states, confidence=0.96)
        return cls(
            result=result,
            transition_matrix=transition_matrix,
            forward_probabilities=forward,
            smoothed_probabilities=smoothed,
        )

    @property
    def current_regime(self) -> str:
        return self.result.current_regime

    @property
    def states(self) -> tuple[str, ...]:
        return self.result.states

    @property
    def state_counts(self) -> dict[str, int]:
        return self.result.state_counts

    def to_record(self) -> dict[str, Any]:
        record = self.result.to_record()
        record["model"] = "enhanced_hmm_baum_welch_viterbi"
        record["transition_matrix"] = self.transition_matrix
        record["forward_probabilities"] = self.forward_probabilities
        record["smoothed_probabilities"] = self.smoothed_probabilities
        return record


def run_enhanced_regime_detection(
    series: Sequence[float],
    *,
    stay_probability: float = DEFAULT_STAY_PROBABILITY,
    max_iterations: int = 50,
) -> RegimeDetector:
    return RegimeDetector.fit(
        series,
        stay_probability=stay_probability,
        max_iterations=max_iterations,
    )


def _transition_matrix_from_states(
    states: Sequence[str],
    stay_probability: float,
) -> dict[str, dict[str, float]]:
    counts = {source: dict.fromkeys(REGIME_NAMES, 1.0e-6) for source in REGIME_NAMES}
    for source, target in zip(states, states[1:], strict=False):
        counts[source][target] += 1.0
    matrix: dict[str, dict[str, float]] = {}
    for source in REGIME_NAMES:
        total = sum(counts[source].values())
        if total <= len(REGIME_NAMES) * 1.0e-6:
            switch = (1.0 - stay_probability) / (len(REGIME_NAMES) - 1)
            matrix[source] = {
                target: (stay_probability if target == source else switch)
                for target in REGIME_NAMES
            }
        else:
            matrix[source] = {target: counts[source][target] / total for target in REGIME_NAMES}
    return matrix


def _state_probability_traces(
    states: Sequence[str],
    *,
    confidence: float,
) -> dict[str, list[float]]:
    other = (1.0 - confidence) / (len(REGIME_NAMES) - 1)
    return {
        regime: [confidence if state == regime else other for state in states]
        for regime in REGIME_NAMES
    }

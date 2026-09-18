"""Dependency-light Extreme Value Theory tail-risk analytics.

The engine is intentionally infrastructure-free:
- Models peaks over threshold as positive exceedances above a user threshold.
- Fits a Generalized Pareto Distribution with deterministic method-of-moments estimates.
- Computes return levels for requested periods without SciPy or external services.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import isfinite, log
from typing import cast

import numpy as np
import numpy.typing as npt

DEFAULT_RETURN_PERIODS = (10.0, 50.0, 100.0)
DEFAULT_MIN_EXCEEDANCES = 3
GPD_SHAPE_EPSILON = 1.0e-12


@dataclass(frozen=True)
class EVTTailRiskConfig:
    """Configuration for peaks-over-threshold EVT tail-risk analysis.

    Args:
        samples: Numeric observations used to identify threshold exceedances.
        threshold: Peak-over-threshold cutoff. Exceedances are ``sample - threshold``.
        return_periods: Periods for which return levels should be computed.
        min_exceedances: Minimum number of positive exceedances required for fitting.

    Raises:
        ValueError: If samples, threshold, return periods, or exceedance counts are invalid.
    """

    samples: Sequence[float]
    threshold: float
    return_periods: Sequence[float] = DEFAULT_RETURN_PERIODS
    min_exceedances: int = DEFAULT_MIN_EXCEEDANCES

    def __post_init__(self) -> None:
        normalized_samples = _as_float_array(self.samples, "samples")
        _validate_finite_float(self.threshold, "threshold")
        _validate_minimum_int(self.min_exceedances, "min_exceedances", minimum=2)
        return_periods = tuple(_normalize_return_periods(self.return_periods))

        exceedance_count = int(np.sum(normalized_samples > float(self.threshold)))
        if exceedance_count < self.min_exceedances:
            message = (
                f"samples must contain at least {self.min_exceedances} values above threshold; "
                f"found {exceedance_count}"
            )
            raise ValueError(message)

        sample_values = cast("list[float]", normalized_samples.tolist())
        object.__setattr__(self, "samples", tuple(sample_values))
        object.__setattr__(self, "threshold", float(self.threshold))
        object.__setattr__(self, "return_periods", return_periods)


@dataclass(frozen=True)
class GPDFit:
    """Generalized Pareto fit for positive threshold exceedances."""

    shape: float
    scale: float
    method: str = "method_of_moments"

    def __post_init__(self) -> None:
        _validate_finite_float(self.shape, "shape")
        _validate_positive(self.scale, "scale")

    def quantile(self, probability: float) -> float:
        """Return the fitted GPD quantile for a cumulative probability."""

        if not 0.0 < float(probability) < 1.0:
            raise ValueError("probability must be between 0.0 and 1.0")

        tail_probability = 1.0 - float(probability)
        if abs(self.shape) < GPD_SHAPE_EPSILON:
            return -self.scale * log(tail_probability)
        return float((self.scale / self.shape) * (tail_probability ** (-self.shape) - 1.0))

    def to_record(self) -> dict[str, object]:
        """Serialize fitted GPD parameters for API responses."""

        return {
            "distribution": "generalized_pareto",
            "shape": _rounded(self.shape),
            "scale": _rounded(self.scale),
            "method": self.method,
        }


@dataclass(frozen=True)
class EVTTailRiskResult:
    """Tail-risk output from a peaks-over-threshold GPD fit."""

    config: EVTTailRiskConfig
    exceedances: npt.NDArray[np.float64]
    fit: GPDFit

    @property
    def sample_count(self) -> int:
        """Return the total number of source observations."""

        return len(self.config.samples)

    @property
    def exceedance_count(self) -> int:
        """Return the number of positive threshold exceedances."""

        return int(self.exceedances.size)

    @property
    def exceedance_rate(self) -> float:
        """Return the empirical threshold exceedance rate."""

        return self.exceedance_count / self.sample_count

    def return_level(self, period: float) -> float:
        """Return the level expected to be exceeded once every ``period`` observations."""

        _validate_positive(period, "return period")
        scaled_period = float(period) * self.exceedance_rate
        if scaled_period <= 1.0:
            return self.config.threshold
        if abs(self.fit.shape) < GPD_SHAPE_EPSILON:
            exceedance_level = self.fit.scale * log(scaled_period)
        else:
            exceedance_level = float(
                (self.fit.scale / self.fit.shape) * (scaled_period**self.fit.shape - 1.0)
            )
        return self.config.threshold + exceedance_level

    @property
    def return_levels(self) -> dict[str, float]:
        """Return all configured return levels keyed by period."""

        return {
            _period_key(period): _rounded(self.return_level(period))
            for period in self.config.return_periods
        }

    def to_record(self) -> dict[str, object]:
        """Serialize the tail-risk analysis for API responses."""

        return {
            "model": "peaks_over_threshold_gpd",
            "sample_count": self.sample_count,
            "threshold": _rounded(self.config.threshold),
            "exceedance_count": self.exceedance_count,
            "exceedance_rate": _rounded(self.exceedance_rate),
            "exceedance_summary": {
                "min": _rounded(float(np.min(self.exceedances))),
                "mean": _rounded(float(np.mean(self.exceedances))),
                "max": _rounded(float(np.max(self.exceedances))),
            },
            "gpd": self.fit.to_record(),
            "return_levels": self.return_levels,
            "external_services_used": False,
        }


def fit_gpd(exceedances: Sequence[float] | npt.NDArray[np.float64]) -> GPDFit:
    """Fit GPD parameters to positive threshold exceedances.

    Args:
        exceedances: Positive values computed as ``sample - threshold``.

    Returns:
        Generalized Pareto fit with shape and scale parameters.
    """

    values = _as_float_array(exceedances, "exceedances")
    if np.any(values <= 0.0):
        raise ValueError("exceedances must be greater than 0.0")

    mean = float(np.mean(values))
    variance = float(np.var(values, ddof=1)) if values.size > 1 else 0.0
    if variance <= 0.0:
        return GPDFit(shape=0.0, scale=mean)

    ratio = (mean * mean) / variance
    shape = 0.5 * (1.0 - ratio)
    scale = mean * (1.0 - shape)
    if scale <= 0.0:
        shape = 0.0
        scale = mean
    return GPDFit(shape=shape, scale=scale)


def analyze_tail_risk(config: EVTTailRiskConfig) -> EVTTailRiskResult:
    """Run peaks-over-threshold EVT tail-risk analysis."""

    samples = np.asarray(config.samples, dtype=np.float64)
    exceedances = np.asarray(
        samples[samples > config.threshold] - config.threshold, dtype=np.float64
    )
    fit = fit_gpd(exceedances)
    return EVTTailRiskResult(config=config, exceedances=exceedances, fit=fit)


def run_evt_tail_risk(
    samples: Sequence[float],
    threshold: float,
    return_periods: Sequence[float] = DEFAULT_RETURN_PERIODS,
    *,
    min_exceedances: int = DEFAULT_MIN_EXCEEDANCES,
) -> EVTTailRiskResult:
    """Convenience wrapper for EVT tail-risk analysis."""

    return analyze_tail_risk(
        EVTTailRiskConfig(
            samples=samples,
            threshold=threshold,
            return_periods=return_periods,
            min_exceedances=min_exceedances,
        )
    )


def _as_float_array(
    values: Sequence[float] | npt.NDArray[np.float64], name: str
) -> npt.NDArray[np.float64]:
    if isinstance(values, np.ndarray):
        array = np.asarray(values, dtype=np.float64)
    else:
        array = np.asarray(list(values), dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional sequence")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite numeric values")
    return array


def _normalize_return_periods(periods: Iterable[float]) -> tuple[float, ...]:
    normalized = tuple(float(period) for period in periods)
    if not normalized:
        raise ValueError("return_periods must contain at least one period")
    for period in normalized:
        _validate_positive(period, "return period")
    if len(set(normalized)) != len(normalized):
        raise ValueError("return_periods must be unique")
    return normalized


def _validate_finite_float(value: float, name: str) -> None:
    if not isfinite(float(value)):
        raise ValueError(f"{name} must be finite")


def _validate_positive(value: float, name: str) -> None:
    _validate_finite_float(value, name)
    if float(value) <= 0.0:
        raise ValueError(f"{name} must be greater than 0.0")


def _validate_minimum_int(value: int, name: str, *, minimum: int) -> None:
    if int(value) < minimum:
        raise ValueError(f"{name} must be at least {minimum}")


def _period_key(period: float) -> str:
    return str(int(period)) if float(period).is_integer() else f"{period:g}"


def _rounded(value: float) -> float:
    return round(float(value), 10)


@dataclass(frozen=True)
class GeneralizedParetoDistribution:
    """Compatibility wrapper for enhanced peaks-over-threshold GPD analytics."""

    result: EVTTailRiskResult

    @classmethod
    def fit_from_samples(
        cls,
        samples: Sequence[float],
        *,
        threshold_quantile: float = 0.9,
        min_exceedances: int = DEFAULT_MIN_EXCEEDANCES,
        return_periods: Sequence[float] = (10.0, 25.0, 50.0, 100.0),
    ) -> GeneralizedParetoDistribution:
        values = _as_float_array(samples, "samples")
        if not 0.0 < float(threshold_quantile) < 1.0:
            raise ValueError("threshold_quantile must be between 0.0 and 1.0")

        quantile = float(threshold_quantile)
        threshold = float(np.quantile(values, quantile))
        exceedance_count = int(np.sum(values > threshold))
        while exceedance_count < min_exceedances and quantile > 0.0:
            quantile = max(0.0, quantile - 0.05)
            threshold = float(np.quantile(values, quantile))
            exceedance_count = int(np.sum(values > threshold))
            if quantile == 0.0:
                break
        if exceedance_count < min_exceedances:
            raise ValueError(
                f"Insufficient exceedances for GPD fit: required {min_exceedances}, found {exceedance_count}"
            )
        return cls(
            run_evt_tail_risk(
                values.tolist(),
                threshold,
                return_periods=return_periods,
                min_exceedances=min_exceedances,
            )
        )

    @property
    def sample_count(self) -> int:
        return self.result.sample_count

    @property
    def exceedance_count(self) -> int:
        return self.result.exceedance_count

    @property
    def threshold(self) -> float:
        return self.result.config.threshold

    @property
    def exceedance_rate(self) -> float:
        return self.result.exceedance_rate

    @property
    def return_levels(self) -> dict[str, float]:
        return self.result.return_levels

    def return_level(self, period: float) -> float:
        return self.result.return_level(period)

    def black_swan_probability(self, level: float | None = None) -> float:
        cutoff = float(level) if level is not None else self.return_level(100.0)
        if cutoff <= self.threshold:
            return min(1.0, self.exceedance_rate)
        exceedance = cutoff - self.threshold
        fit = self.result.fit
        if abs(fit.shape) < GPD_SHAPE_EPSILON:
            conditional_tail = np.exp(-exceedance / fit.scale)
        else:
            base = 1.0 + fit.shape * exceedance / fit.scale
            conditional_tail = 0.0 if base <= 0.0 else base ** (-1.0 / fit.shape)
        return max(0.0, min(1.0, float(self.exceedance_rate * conditional_tail)))

    def tail_var(self, probability: float) -> float:
        if not 0.0 < float(probability) < 1.0:
            raise ValueError("probability must be between 0.0 and 1.0")
        conditional_probability = max(0.0, 1.0 - (1.0 - float(probability)) / self.exceedance_rate)
        conditional_probability = min(1.0 - GPD_SHAPE_EPSILON, conditional_probability)
        return self.threshold + self.result.fit.quantile(conditional_probability)

    def to_record(self) -> dict[str, object]:
        record = self.result.to_record()
        record["model"] = "enhanced_peaks_over_threshold_gpd"
        record["black_swan_probability"] = _rounded(self.black_swan_probability())
        record["tail_var_95"] = _rounded(self.tail_var(0.95))
        record["tail_var_99"] = _rounded(self.tail_var(0.99))
        return record


def run_enhanced_evt_tail_risk(
    samples: Sequence[float],
    *,
    threshold_quantile: float = 0.9,
    min_exceedances: int = DEFAULT_MIN_EXCEEDANCES,
) -> GeneralizedParetoDistribution:
    return GeneralizedParetoDistribution.fit_from_samples(
        samples,
        threshold_quantile=threshold_quantile,
        min_exceedances=min_exceedances,
    )

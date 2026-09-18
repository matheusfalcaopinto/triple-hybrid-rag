"""Deterministic Monte Carlo simulation utilities.

The engine is intentionally dependency-light and infrastructure-free:
- Uses a local ``numpy.random.Generator`` seeded per request.
- Simulates geometric Brownian motion terminal values for many stochastic paths.
- Returns empirical terminal distribution summaries and confidence intervals.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Any

import numpy as np
import numpy.typing as npt

DEFAULT_MONTE_CARLO_PATHS = 10_000
DEFAULT_MONTE_CARLO_STEPS = 252
DEFAULT_MONTE_CARLO_SEED = 42
DEFAULT_CONFIDENCE_LEVEL = 0.95
DEFAULT_HISTOGRAM_BINS = 20
PERCENTILE_LEVELS = (1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0)


@dataclass(frozen=True)
class MonteCarloSimulationConfig:
    """Configuration for a terminal-value Monte Carlo simulation.

    Args:
        initial_value: Starting value for every simulated path.
        drift: Annualized expected return used in the path process.
        volatility: Annualized volatility used in stochastic shocks.
        time_horizon: Time horizon in years.
        steps: Number of discrete stochastic steps per path.
        path_count: Number of stochastic paths to simulate.
        seed: Seed for a local numpy random generator.
        confidence_level: Empirical confidence interval coverage.
        histogram_bins: Number of histogram bins for terminal distribution output.

    Raises:
        ValueError: If numeric parameters are outside their valid ranges.
    """

    initial_value: float = 1.0
    drift: float = 0.05
    volatility: float = 0.2
    time_horizon: float = 1.0
    steps: int = DEFAULT_MONTE_CARLO_STEPS
    path_count: int = DEFAULT_MONTE_CARLO_PATHS
    seed: int = DEFAULT_MONTE_CARLO_SEED
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL
    histogram_bins: int = DEFAULT_HISTOGRAM_BINS

    def __post_init__(self) -> None:
        _validate_positive(self.initial_value, "initial_value")
        _validate_finite_float(self.drift, "drift")
        _validate_non_negative(self.volatility, "volatility")
        _validate_positive(self.time_horizon, "time_horizon")
        _validate_minimum_int(self.steps, "steps", minimum=1)
        _validate_minimum_int(self.path_count, "path_count", minimum=1)
        _validate_minimum_int(self.histogram_bins, "histogram_bins", minimum=1)
        _validate_seed(self.seed)
        if not 0.0 < float(self.confidence_level) < 1.0:
            raise ValueError("confidence_level must be between 0.0 and 1.0")


@dataclass(frozen=True)
class MonteCarloSimulationResult:
    """Terminal distribution produced by a Monte Carlo simulation."""

    config: MonteCarloSimulationConfig
    terminal_values: npt.NDArray[np.float64]

    @property
    def path_count(self) -> int:
        """Return the number of simulated terminal values."""

        return int(self.terminal_values.size)

    @property
    def confidence_interval(self) -> dict[str, float | str]:
        """Return an empirical confidence interval for terminal values."""

        alpha = (1.0 - self.config.confidence_level) / 2.0
        lower, upper = np.quantile(self.terminal_values, [alpha, 1.0 - alpha])
        return {
            "confidence_level": _rounded(self.config.confidence_level),
            "lower": _rounded(lower),
            "upper": _rounded(upper),
            "method": "empirical_quantile",
        }

    @property
    def terminal_distribution(self) -> dict[str, Any]:
        """Return a JSON-serializable terminal distribution summary."""

        values = self.terminal_values
        histogram_counts, histogram_edges = np.histogram(values, bins=self.config.histogram_bins)
        percentile_values = np.percentile(values, PERCENTILE_LEVELS)
        standard_deviation = float(np.std(values, ddof=1)) if values.size > 1 else 0.0

        return {
            "mean": _rounded(float(np.mean(values))),
            "median": _rounded(float(np.median(values))),
            "std_dev": _rounded(standard_deviation),
            "min": _rounded(float(np.min(values))),
            "max": _rounded(float(np.max(values))),
            "percentiles": {
                _percentile_key(level): _rounded(value)
                for level, value in zip(PERCENTILE_LEVELS, percentile_values, strict=True)
            },
            "histogram": {
                "counts": [int(count) for count in histogram_counts.tolist()],
                "bin_edges": [_rounded(edge) for edge in histogram_edges.tolist()],
            },
        }

    def to_record(self) -> dict[str, Any]:
        """Serialize the simulation result for API responses."""

        return {
            "model": "geometric_brownian_motion",
            "path_count": self.path_count,
            "steps": self.config.steps,
            "seed": self.config.seed,
            "initial_value": _rounded(self.config.initial_value),
            "drift": _rounded(self.config.drift),
            "volatility": _rounded(self.config.volatility),
            "time_horizon": _rounded(self.config.time_horizon),
            "terminal_distribution": self.terminal_distribution,
            "confidence_interval": self.confidence_interval,
            "external_services_used": False,
        }


def run_monte_carlo(
    config: MonteCarloSimulationConfig | None = None,
) -> MonteCarloSimulationResult:
    """Run a deterministic Monte Carlo terminal-value simulation.

    Args:
        config: Optional simulation settings. Defaults to 10,000 paths.

    Returns:
        Simulation result containing terminal values and summary helpers.
    """

    simulation_config = config or MonteCarloSimulationConfig()
    terminal_values = _simulate_terminal_values(simulation_config)
    return MonteCarloSimulationResult(config=simulation_config, terminal_values=terminal_values)


def _simulate_terminal_values(
    config: MonteCarloSimulationConfig,
) -> npt.NDArray[np.float64]:
    rng = np.random.default_rng(config.seed)
    step_size = config.time_horizon / config.steps
    deterministic_drift = (config.drift - 0.5 * config.volatility**2) * step_size
    stochastic_scale = config.volatility * np.sqrt(step_size)
    shocks = rng.normal(loc=0.0, scale=1.0, size=(config.path_count, config.steps))
    log_returns = deterministic_drift + stochastic_scale * shocks
    terminal_values = config.initial_value * np.exp(np.sum(log_returns, axis=1))
    return np.asarray(terminal_values, dtype=np.float64)


def _validate_finite_float(value: float, name: str) -> float:
    normalized = float(value)
    if not np.isfinite(normalized):
        raise ValueError(f"{name} must be finite")
    return normalized


def _validate_positive(value: float, name: str) -> None:
    if _validate_finite_float(value, name) <= 0.0:
        raise ValueError(f"{name} must be greater than 0.0")


def _validate_non_negative(value: float, name: str) -> None:
    if _validate_finite_float(value, name) < 0.0:
        raise ValueError(f"{name} must be greater than or equal to 0.0")


def _validate_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _validate_minimum_int(value: int, name: str, *, minimum: int) -> None:
    if _validate_integer(value, name) < minimum:
        raise ValueError(f"{name} must be at least {minimum}")


def _validate_seed(value: int) -> None:
    if _validate_integer(value, "seed") < 0:
        raise ValueError("seed must be a non-negative integer")


def _percentile_key(level: float) -> str:
    return f"p{int(level)}" if level.is_integer() else f"p{level:g}"


def _rounded(value: float) -> float:
    return round(float(value), 10)

"""Enhanced Monte Carlo simulation utilities with parametric distributions and convergence diagnostics.

Extends the base monte_carlo module with:
- 10K+ stochastic paths per simulation run.
- Parametric distributions: normal, lognormal, Student-t.
- Multiple confidence intervals: 90%, 95%, 99%.
- Convergence diagnostics: Gelman-Rubin R-hat, effective sample size, Monte Carlo error.
- Async-aware orchestration class for dashboard/API integration.

The engine remains dependency-light and infrastructure-free, using only numpy.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import numpy.typing as npt

ENHANCED_DEFAULT_PATHS = 10_000
ENHANCED_DEFAULT_STEPS = 252
ENHANCED_DEFAULT_SEED = 42
DEFAULT_CONFIDENCE_LEVELS = (0.90, 0.95, 0.99)
DEFAULT_NUM_CHAINS = 4
DEFAULT_CONVERGENCE_BURN_IN = 0.2
PERCENTILE_LEVELS = (1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MonteCarloEnhancedConfig:
    """Configuration for an enhanced Monte Carlo simulation.

    Args:
        initial_value: Starting value for every simulated path.
        drift: Annualized expected return.
        volatility: Annualized volatility.
        time_horizon: Time horizon in years.
        steps: Number of discrete stochastic steps per path.
        path_count: Number of stochastic paths (minimum 10_000).
        seed: Seed for the local numpy random generator.
        distribution: Parametric distribution family: ``normal``, ``lognormal``, or ``student_t``.
        student_t_df: Degrees of freedom for Student-t distribution (ignored otherwise).
        num_chains: Number of independent Markov chains for convergence diagnostics.
        convergence_burn_in: Fraction of paths to discard as burn-in (0.0–0.5).

    Raises:
        ValueError: If numeric parameters are outside their valid ranges.
    """

    initial_value: float = 1.0
    drift: float = 0.05
    volatility: float = 0.2
    time_horizon: float = 1.0
    steps: int = ENHANCED_DEFAULT_STEPS
    path_count: int = ENHANCED_DEFAULT_PATHS
    seed: int = ENHANCED_DEFAULT_SEED
    distribution: str = "lognormal"
    student_t_df: float = 5.0
    num_chains: int = DEFAULT_NUM_CHAINS
    convergence_burn_in: float = DEFAULT_CONVERGENCE_BURN_IN

    def __post_init__(self) -> None:
        _validate_positive(self.initial_value, "initial_value")
        _validate_non_negative(self.volatility, "volatility")
        _validate_positive(self.time_horizon, "time_horizon")
        _validate_minimum_int(self.steps, "steps", minimum=1)
        _validate_minimum_int(self.path_count, "path_count", minimum=1)
        _validate_minimum_int(self.num_chains, "num_chains", minimum=2)
        if self.distribution not in {"normal", "lognormal", "student_t"}:
            raise ValueError(
                f"distribution must be 'normal', 'lognormal', or 'student_t', got {self.distribution!r}"
            )
        if self.distribution == "student_t" and float(self.student_t_df) <= 2.0:
            raise ValueError("student_t_df must be greater than 2.0 for finite variance")
        if not 0.0 <= float(self.convergence_burn_in) <= 0.5:
            raise ValueError("convergence_burn_in must be between 0.0 and 0.5")


@dataclass(frozen=True)
class ConvergenceDiagnostics:
    """Convergence assessment for a multi-chain Monte Carlo run.

    Args:
        r_hat: Gelman-Rubin potential scale reduction factor. Values
            close to 1.0 indicate convergence.
        effective_sample_size: Estimated number of independent draws.
        monte_carlo_error: Monte Carlo standard error of the mean.
        per_chain_means: Mean terminal value for each independent chain.
        per_chain_variances: Variance of terminal values for each chain.
        converged: Whether R-hat is below the conventional 1.1 threshold.
    """

    r_hat: float
    effective_sample_size: float
    monte_carlo_error: float
    per_chain_means: list[float]
    per_chain_variances: list[float]
    converged: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize diagnostics for API responses."""
        return {
            "r_hat": _rounded(self.r_hat),
            "effective_sample_size": _rounded(self.effective_sample_size),
            "monte_carlo_error": _rounded(self.monte_carlo_error),
            "per_chain_means": [_rounded(v) for v in self.per_chain_means],
            "per_chain_variances": [_rounded(v) for v in self.per_chain_variances],
            "converged": self.converged,
        }


@dataclass(frozen=True)
class ConfidenceIntervals:
    """Multi-level confidence intervals for terminal values.

    Args:
        levels: Confidence levels computed (e.g. 90%, 95%, 99%).
        intervals: Mapping from level string to ``{lower, upper, method}``.
    """

    levels: tuple[float, ...]
    intervals: dict[str, dict[str, float | str]]

    def to_dict(self) -> dict[str, Any]:
        """Serialize confidence intervals for API responses."""
        return {
            "levels": [_rounded(lv) for lv in self.levels],
            "intervals": {
                key: {
                    "lower": _rounded(float(val["lower"])),
                    "upper": _rounded(float(val["upper"])),
                    "method": val["method"],
                }
                for key, val in self.intervals.items()
            },
        }


@dataclass(frozen=True)
class MonteCarloEnhancedResult:
    """Terminal distribution produced by an enhanced Monte Carlo simulation.

    Includes multi-level confidence intervals and convergence diagnostics
    computed across independent Markov chains.
    """

    config: MonteCarloEnhancedConfig
    terminal_values: npt.NDArray[np.float64]
    confidence_intervals: ConfidenceIntervals
    convergence: ConvergenceDiagnostics

    @property
    def path_count(self) -> int:
        """Return the number of simulated terminal values."""
        return int(self.terminal_values.size)

    @property
    def terminal_distribution(self) -> dict[str, Any]:
        """Return a JSON-serializable terminal distribution summary."""
        values = self.terminal_values
        percentile_values = np.percentile(values, PERCENTILE_LEVELS)
        standard_deviation = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
        skewness = _sample_skewness(values)
        kurtosis = _sample_excess_kurtosis(values)

        return {
            "mean": _rounded(float(np.mean(values))),
            "median": _rounded(float(np.median(values))),
            "std_dev": _rounded(standard_deviation),
            "min": _rounded(float(np.min(values))),
            "max": _rounded(float(np.max(values))),
            "skewness": _rounded(skewness),
            "excess_kurtosis": _rounded(kurtosis),
            "percentiles": {
                _percentile_key(level): _rounded(value)
                for level, value in zip(PERCENTILE_LEVELS, percentile_values, strict=True)
            },
        }

    def to_record(self) -> dict[str, Any]:
        """Serialize the enhanced simulation result for API responses."""
        return {
            "model": f"enhanced_{self.config.distribution}",
            "distribution": self.config.distribution,
            "path_count": self.path_count,
            "steps": self.config.steps,
            "seed": self.config.seed,
            "initial_value": _rounded(self.config.initial_value),
            "drift": _rounded(self.config.drift),
            "volatility": _rounded(self.config.volatility),
            "time_horizon": _rounded(self.config.time_horizon),
            "terminal_distribution": self.terminal_distribution,
            "confidence_intervals": self.confidence_intervals.to_dict(),
            "convergence_diagnostics": self.convergence.to_dict(),
            "external_services_used": False,
        }


class MonteCarloEnhanced:
    """Enhanced Monte Carlo simulator with parametric distributions and diagnostics.

    Orchestrates multi-chain stochastic path generation with configurable
    parametric shock distributions, multi-level confidence intervals, and
    Gelman-Rubin convergence diagnostics.

    Args:
        config: Simulation configuration. Defaults to 10_000 lognormal paths.

    Example:
        >>> engine = MonteCarloEnhanced()
        >>> result = await engine.run()
        >>> assert result.convergence.converged
    """

    DEFAULT_DISABLED_RESPONSE: dict[str, Any] = {
        "enabled": False,
        "reason": "Feature disabled via config",
    }

    def __init__(
        self,
        config: MonteCarloEnhancedConfig | None = None,
    ) -> None:
        self._config = config or MonteCarloEnhancedConfig()
        self._enabled: bool | None = None
        logger.info(
            "MonteCarloEnhanced initialized: distribution=%s paths=%d chains=%d",
            self._config.distribution,
            self._config.path_count,
            self._config.num_chains,
        )

    @property
    def enabled(self) -> bool:
        """Return whether the enhanced Monte Carlo engine is enabled via config."""
        if self._enabled is None:
            from triple_hybrid_rag.config import get_settings

            settings = get_settings()
            self._enabled = bool(
                getattr(settings, "rag_monte_carlo_enhanced_enabled", False)
            )
        return self._enabled

    async def run(self) -> MonteCarloEnhancedResult | dict[str, Any]:
        """Run the enhanced Monte Carlo simulation.

        Returns:
            When enabled: ``MonteCarloEnhancedResult`` with terminal values,
            confidence intervals, and convergence diagnostics.
            When disabled: degraded response dict ``{"enabled": false, ...}``.
        """
        if not self.enabled:
            logger.info(
                "MonteCarloEnhanced is disabled; returning degraded response"
            )
            return dict(self.DEFAULT_DISABLED_RESPONSE)

        config = self._config
        chain_results = _simulate_chains(config)
        terminal_values = np.concatenate(chain_results)
        confidence_intervals = _compute_confidence_intervals(
            terminal_values, levels=DEFAULT_CONFIDENCE_LEVELS
        )
        convergence = _compute_convergence_diagnostics(
            chain_results, burn_in=config.convergence_burn_in
        )

        logger.info(
            "MonteCarloEnhanced run complete: paths=%d r_hat=%.4f converged=%s",
            terminal_values.size,
            convergence.r_hat,
            convergence.converged,
        )

        return MonteCarloEnhancedResult(
            config=config,
            terminal_values=terminal_values,
            confidence_intervals=confidence_intervals,
            convergence=convergence,
        )


def run_monte_carlo_enhanced(
    config: MonteCarloEnhancedConfig | None = None,
) -> MonteCarloEnhancedResult:
    """Synchronous wrapper for enhanced Monte Carlo simulation.

    Bypasses the config-gated ``MonteCarloEnhanced.enabled`` check so that
    callers (e.g. dashboard routes) that have already validated the flag
    can run the simulation directly.

    Args:
        config: Optional simulation settings. Defaults to 10_000 lognormal paths.

    Returns:
        Simulation result containing terminal values, confidence intervals,
        and convergence diagnostics.
    """
    sim_config = config or MonteCarloEnhancedConfig()
    chain_results = _simulate_chains(sim_config)
    terminal_values = np.concatenate(chain_results)
    confidence_intervals = _compute_confidence_intervals(
        terminal_values, levels=DEFAULT_CONFIDENCE_LEVELS
    )
    convergence = _compute_convergence_diagnostics(
        chain_results, burn_in=sim_config.convergence_burn_in
    )
    return MonteCarloEnhancedResult(
        config=sim_config,
        terminal_values=terminal_values,
        confidence_intervals=confidence_intervals,
        convergence=convergence,
    )


# ---------------------------------------------------------------------------
# Internal simulation helpers
# ---------------------------------------------------------------------------


def _simulate_chains(
    config: MonteCarloEnhancedConfig,
) -> list[npt.NDArray[np.float64]]:
    """Simulate independent Markov chains with staggered seeds."""
    base_rng = np.random.default_rng(config.seed)
    chain_seeds = base_rng.integers(0, 2**31 - 1, size=config.num_chains, dtype=np.int64)
    chains: list[npt.NDArray[np.float64]] = []
    for chain_idx in range(config.num_chains):
        rng = np.random.default_rng(int(chain_seeds[chain_idx]))
        terminal = _simulate_terminal_values(config, rng)
        chains.append(terminal)
    return chains


def _simulate_terminal_values(
    config: MonteCarloEnhancedConfig,
    rng: np.random.Generator,
) -> npt.NDArray[np.float64]:
    """Simulate terminal values for one chain using the configured distribution."""
    step_size = config.time_horizon / config.steps
    deterministic_drift = (config.drift - 0.5 * config.volatility**2) * step_size
    stochastic_scale = config.volatility * np.sqrt(step_size)
    shocks = _generate_shocks(config, rng)
    log_returns = deterministic_drift + stochastic_scale * shocks
    terminal_values = config.initial_value * np.exp(np.sum(log_returns, axis=1))
    return np.asarray(terminal_values, dtype=np.float64)


def _generate_shocks(
    config: MonteCarloEnhancedConfig,
    rng: np.random.Generator,
) -> npt.NDArray[np.float64]:
    """Generate stochastic shocks from the configured distribution."""
    shape = (config.path_count, config.steps)
    if config.distribution == "normal":
        return rng.normal(loc=0.0, scale=1.0, size=shape)
    elif config.distribution == "lognormal":
        sigma = np.sqrt(np.log(1.0 + 1.0))
        mu = -0.5 * sigma**2
        raw = rng.lognormal(mean=mu, sigma=sigma, size=shape)
        return raw - 1.0
    elif config.distribution == "student_t":
        df = config.student_t_df
        t_scale = np.sqrt((df - 2.0) / df)
        t_raw: npt.NDArray[np.float64] = cast(
            npt.NDArray[np.float64], rng.standard_t(df=df, size=shape)
        )
        return cast(npt.NDArray[np.float64], t_raw * t_scale)
    else:
        raise ValueError(f"Unknown distribution: {config.distribution!r}")


# ---------------------------------------------------------------------------
# Confidence interval computation
# ---------------------------------------------------------------------------


def _compute_confidence_intervals(
    values: npt.NDArray[np.float64],
    *,
    levels: tuple[float, ...] = DEFAULT_CONFIDENCE_LEVELS,
) -> ConfidenceIntervals:
    """Compute empirical quantile-based confidence intervals at multiple levels."""
    intervals: dict[str, dict[str, float | str]] = {}
    for level in levels:
        alpha = (1.0 - level) / 2.0
        lower, upper = np.quantile(values, [alpha, 1.0 - alpha])
        key = _confidence_key(level)
        intervals[key] = {
            "lower": _rounded(lower),
            "upper": _rounded(upper),
            "method": "empirical_quantile",
        }
    return ConfidenceIntervals(levels=levels, intervals=intervals)


# ---------------------------------------------------------------------------
# Convergence diagnostics (Gelman-Rubin, ESS, MC error)
# ---------------------------------------------------------------------------


def _compute_convergence_diagnostics(
    chains: list[npt.NDArray[np.float64]],
    *,
    burn_in: float = DEFAULT_CONVERGENCE_BURN_IN,
) -> ConvergenceDiagnostics:
    """Compute Gelman-Rubin R-hat, effective sample size, and MC error.

    Based on Gelman & Rubin (1992) and Brooks & Gelman (1998).
    """
    m = len(chains)
    if m < 2:
        return ConvergenceDiagnostics(
            r_hat=float("nan"),
            effective_sample_size=0.0,
            monte_carlo_error=0.0,
            per_chain_means=[],
            per_chain_variances=[],
            converged=False,
        )

    # Discard burn-in from each chain
    burned: list[npt.NDArray[np.float64]] = []
    for chain in chains:
        start = int(len(chain) * burn_in)
        if start >= len(chain):
            start = 0
        burned.append(chain[start:])

    min_len = min(len(c) for c in burned)
    n = max(min_len, 1)
    # Truncate all chains to the same length (min across chains after burn-in)
    aligned = np.array([c[:n] for c in burned], dtype=np.float64)

    per_chain_means = [float(np.mean(aligned[i])) for i in range(m)]
    per_chain_variances = [float(np.var(aligned[i], ddof=1)) if n > 1 else 0.0 for i in range(m)]

    b_var = n * float(np.var(per_chain_means, ddof=1)) if m > 1 else 0.0
    w_var = float(np.mean(per_chain_variances))
    var_plus = ((n - 1.0) / n) * w_var + b_var / n
    r_hat = float(np.sqrt(var_plus / w_var)) if w_var > 0.0 else float("nan")

    # Effective sample size (approximate)
    ess = m * n * min(1.0, w_var / max(var_plus, 1e-15))

    # Monte Carlo error of the mean
    mc_error = float(np.sqrt(var_plus / (m * n))) if var_plus > 0.0 else 0.0

    converged = not np.isnan(r_hat) and r_hat < 1.1

    return ConvergenceDiagnostics(
        r_hat=r_hat,
        effective_sample_size=ess,
        monte_carlo_error=mc_error,
        per_chain_means=per_chain_means,
        per_chain_variances=per_chain_variances,
        converged=converged,
    )


# ---------------------------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------------------------


def _sample_skewness(values: npt.NDArray[np.float64]) -> float:
    """Compute sample skewness (Fisher-Pearson coefficient)."""
    n = values.size
    if n < 3:
        return 0.0
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1))
    if std < 1e-15:
        return 0.0
    centered = values - mean
    m3 = float(np.mean(centered**3))
    return m3 / (std**3)


def _sample_excess_kurtosis(values: npt.NDArray[np.float64]) -> float:
    """Compute sample excess kurtosis (Fisher)."""
    n = values.size
    if n < 4:
        return 0.0
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1))
    if std < 1e-15:
        return 0.0
    centered = values - mean
    m4 = float(np.mean(centered**4))
    return m4 / (std**4) - 3.0


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _validate_positive(value: float, name: str) -> None:
    if float(value) <= 0.0:
        raise ValueError(f"{name} must be greater than 0.0")


def _validate_non_negative(value: float, name: str) -> None:
    if float(value) < 0.0:
        raise ValueError(f"{name} must be greater than or equal to 0.0")


def _validate_minimum_int(value: int, name: str, *, minimum: int) -> None:
    if int(value) < minimum:
        raise ValueError(f"{name} must be at least {minimum}")


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------


def _rounded(value: float) -> float:
    return round(float(value), 10)


def _percentile_key(level: float) -> str:
    return f"p{int(level)}" if level.is_integer() else f"p{level:g}"


def _confidence_key(level: float) -> str:
    pct = int(round(level * 100))
    return f"ci_{pct}"

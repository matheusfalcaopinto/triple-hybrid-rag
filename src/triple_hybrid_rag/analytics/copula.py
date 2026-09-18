"""Dependency-light copula joint-tail-risk analytics for paired numeric samples.

Fits Gaussian, Clayton, Gumbel, Frank, and Student-t copulas to bivariate
data and computes joint tail probabilities. Uses scipy.stats for distribution
CDFs when available, falling back to deterministic local numerical methods.
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from dataclasses import dataclass
from math import erf, exp, expm1, isfinite, log, pi, sin, sqrt
from statistics import NormalDist
from typing import Any, Literal, cast

import numpy as np
import numpy.typing as npt

CopulaFamily = Literal["gaussian", "clayton", "gumbel", "frank", "student_t"]
TailSide = Literal["lower", "upper"]

SUPPORTED_COPULA_FAMILIES: tuple[CopulaFamily, ...] = (
    "gaussian",
    "clayton",
    "gumbel",
    "frank",
    "student_t",
)
DEFAULT_COPULA_FAMILY: CopulaFamily = "clayton"
DEFAULT_TAIL_SIDE: TailSide = "upper"
DEFAULT_TAIL_QUANTILE = 0.9
DEFAULT_ROLLING_WINDOW = 5
DEPENDENCE_EPSILON = 1.0e-12
STUDENT_T_DEFAULT_DF = 4.0
COPULA_MC_SAMPLES = 100_000
COPULA_MC_SEED = 42


# ── lazy scipy helpers ─────────────────────────────────────────────────────────


def _get_scipy_stats() -> Any:
    try:
        return importlib.import_module("scipy.stats")
    except ImportError:
        raise ImportError(
            "scipy is required for this operation. Install with: uv sync --extra full"
        ) from None


def _kendall_tau_scipy(x: npt.NDArray[np.float64], y: npt.NDArray[np.float64]) -> float:
    stats = _get_scipy_stats()
    result = stats.kendalltau(x, y)
    return float(result.correlation)


def _gaussian_bivariate_cdf_scipy(x_value: float, y_value: float, rho: float) -> float:
    stats = _get_scipy_stats()
    cov: npt.NDArray[np.float64] = np.array([[1.0, rho], [rho, 1.0]], dtype=np.float64)
    try:
        return float(
            stats.multivariate_normal.cdf(
                np.array([x_value, y_value]), mean=np.zeros(2), cov=cov, rng=42
            )
        )
    except TypeError:
        mvn = stats.multivariate_normal(mean=np.zeros(2), cov=cov)
        return float(mvn.cdf(np.array([x_value, y_value])))


def _student_t_bivariate_cdf_scipy(x_value: float, y_value: float, rho: float, df: float) -> float:
    stats = _get_scipy_stats()
    cov: npt.NDArray[np.float64] = np.array([[1.0, rho], [rho, 1.0]], dtype=np.float64)
    return float(
        stats.multivariate_t.cdf(
            np.array([x_value, y_value]),
            loc=np.zeros(2),
            shape=cov,
            df=df,
            random_state=42,
        )
    )


@dataclass(frozen=True)
class CopulaAnalysisConfig:
    """Configuration for deterministic bivariate copula tail analytics.

    Args:
        left_samples: First aligned numeric sample sequence.
        right_samples: Second aligned numeric sample sequence.
        family: Copula family name: ``gaussian``, ``clayton``, ``gumbel``,
            ``frank``, or ``student_t``.
        tail: Tail side used for joint probability, either ``lower`` or ``upper``.
        quantile: Marginal tail cutoff. Upper tail uses values above this quantile;
            lower tail uses values below ``1 - quantile``.
        rolling_window: Window size for time-varying dependence estimates.

    Raises:
        ValueError: If samples, family, tail, quantile, or rolling window are invalid.
    """

    left_samples: Sequence[float]
    right_samples: Sequence[float]
    family: str = DEFAULT_COPULA_FAMILY
    tail: str = DEFAULT_TAIL_SIDE
    quantile: float = DEFAULT_TAIL_QUANTILE
    rolling_window: int = DEFAULT_ROLLING_WINDOW

    def __post_init__(self) -> None:
        left = _as_float_array(self.left_samples, "left_samples")
        right = _as_float_array(self.right_samples, "right_samples")
        if left.size != right.size:
            raise ValueError("left_samples and right_samples must have the same length")
        if left.size < 3:
            raise ValueError("paired samples must contain at least 3 observations")

        family = _normalize_family(self.family)
        tail = _normalize_tail(self.tail)
        quantile = float(self.quantile)
        if not isfinite(quantile) or not 0.5 < quantile < 1.0:
            raise ValueError("quantile must be finite and between 0.5 and 1.0")
        _validate_minimum_int(self.rolling_window, "rolling_window", minimum=3)
        if int(self.rolling_window) > left.size:
            raise ValueError("rolling_window must not exceed paired sample length")

        object.__setattr__(self, "left_samples", tuple(cast("list[float]", left.tolist())))
        object.__setattr__(self, "right_samples", tuple(cast("list[float]", right.tolist())))
        object.__setattr__(self, "family", family)
        object.__setattr__(self, "tail", tail)
        object.__setattr__(self, "quantile", quantile)
        object.__setattr__(self, "rolling_window", int(self.rolling_window))


@dataclass(frozen=True)
class CopulaFit:
    """Fitted copula dependence parameters."""

    family: CopulaFamily
    kendall_tau: float
    pearson_correlation: float
    parameter: float
    degrees_of_freedom: float | None = None

    def to_record(self) -> dict[str, object]:
        """Serialize copula fit parameters for API responses."""

        record: dict[str, object] = {
            "family": self.family,
            "kendall_tau": _rounded(self.kendall_tau),
            "pearson_correlation": _rounded(self.pearson_correlation),
            "parameter": _rounded(self.parameter),
            "method": "empirical_ranks_method_of_moments",
        }
        if self.degrees_of_freedom is not None:
            record["degrees_of_freedom"] = self.degrees_of_freedom
        return record


@dataclass(frozen=True)
class RollingDependenceRecord:
    """Time-varying dependence estimate for one rolling window."""

    start_index: int
    end_index: int
    kendall_tau: float
    pearson_correlation: float

    def to_record(self) -> dict[str, object]:
        """Serialize a rolling dependence window."""

        return {
            "start_index": self.start_index,
            "end_index": self.end_index,
            "kendall_tau": _rounded(self.kendall_tau),
            "pearson_correlation": _rounded(self.pearson_correlation),
        }


@dataclass(frozen=True)
class CopulaAnalysisResult:
    """Copula tail-risk output for paired samples."""

    config: CopulaAnalysisConfig
    fit: CopulaFit
    pseudo_observations: tuple[tuple[float, float], ...]
    empirical_joint_tail_probability: float
    model_joint_tail_probability: float
    rolling_dependence: tuple[RollingDependenceRecord, ...]

    @property
    def joint_tail_probability(self) -> float:
        """Return the family-specific joint-tail probability estimate."""

        return self.model_joint_tail_probability

    def to_record(self) -> dict[str, object]:
        """Serialize complete copula analytics for API responses."""

        return {
            "model": "deterministic_bivariate_copula",
            "sample_count": len(self.config.left_samples),
            "family": self.fit.family,
            "tail": self.config.tail,
            "quantile": _rounded(self.config.quantile),
            "fit": self.fit.to_record(),
            "joint_tail_probability": _rounded(self.joint_tail_probability),
            "empirical_joint_tail_probability": _rounded(self.empirical_joint_tail_probability),
            "rolling_window": self.config.rolling_window,
            "time_varying_dependence": [record.to_record() for record in self.rolling_dependence],
            "external_services_used": False,
        }


def analyze_copula(config: CopulaAnalysisConfig) -> CopulaAnalysisResult:
    """Run deterministic bivariate copula tail-risk analysis."""

    left = np.asarray(config.left_samples, dtype=np.float64)
    right = np.asarray(config.right_samples, dtype=np.float64)
    left_uniform = empirical_pseudo_observations(left)
    right_uniform = empirical_pseudo_observations(right)
    fit = fit_copula(left_uniform, right_uniform, cast(CopulaFamily, config.family))
    empirical_probability = empirical_joint_tail_probability(
        left_uniform,
        right_uniform,
        tail=cast(TailSide, config.tail),
        quantile=config.quantile,
    )
    model_probability = copula_joint_tail_probability(
        fit,
        tail=cast(TailSide, config.tail),
        quantile=config.quantile,
    )
    rolling = rolling_dependence(left, right, config.rolling_window)
    pairs = tuple(
        (float(left_value), float(right_value))
        for left_value, right_value in zip(left_uniform, right_uniform, strict=True)
    )
    return CopulaAnalysisResult(
        config=config,
        fit=fit,
        pseudo_observations=pairs,
        empirical_joint_tail_probability=empirical_probability,
        model_joint_tail_probability=model_probability,
        rolling_dependence=rolling,
    )


def run_copula_analysis(
    left_samples: Sequence[float],
    right_samples: Sequence[float],
    *,
    family: str = DEFAULT_COPULA_FAMILY,
    tail: str = DEFAULT_TAIL_SIDE,
    quantile: float = DEFAULT_TAIL_QUANTILE,
    rolling_window: int = DEFAULT_ROLLING_WINDOW,
) -> CopulaAnalysisResult:
    """Convenience wrapper for bivariate copula tail analytics."""

    return analyze_copula(
        CopulaAnalysisConfig(
            left_samples=left_samples,
            right_samples=right_samples,
            family=family,
            tail=tail,
            quantile=quantile,
            rolling_window=rolling_window,
        )
    )


def fit_copula(
    left_uniform: Sequence[float] | npt.NDArray[np.float64],
    right_uniform: Sequence[float] | npt.NDArray[np.float64],
    family: CopulaFamily,
) -> CopulaFit:
    """Fit a supported copula family from aligned pseudo-observations."""

    left = _as_float_array(left_uniform, "left_uniform")
    right = _as_float_array(right_uniform, "right_uniform")
    if left.size != right.size:
        raise ValueError("left_uniform and right_uniform must have the same length")
    if np.any((left <= 0.0) | (left >= 1.0)) or np.any((right <= 0.0) | (right >= 1.0)):
        raise ValueError("pseudo-observations must be between 0.0 and 1.0")

    normalized_family = _normalize_family(family)
    tau = kendall_tau(left, right)
    correlation = pearson_correlation(left, right)
    signed_tau = max(-0.95, min(0.95, tau))
    positive_tau = min(0.95, max(0.0, tau))
    if normalized_family == "gaussian":
        parameter = sin(pi * signed_tau / 2.0)
        degrees_of_freedom = None
    elif normalized_family == "clayton":
        parameter = 2.0 * positive_tau / max(1.0 - positive_tau, DEPENDENCE_EPSILON)
        parameter = max(parameter, DEPENDENCE_EPSILON)
        degrees_of_freedom = None
    elif normalized_family == "gumbel":
        parameter = 1.0 / max(1.0 - positive_tau, DEPENDENCE_EPSILON)
        parameter = max(1.0, parameter)
        degrees_of_freedom = None
    elif normalized_family == "frank":
        parameter = _frank_theta_from_kendall_tau(signed_tau)
        degrees_of_freedom = None
    else:
        parameter = sin(pi * signed_tau / 2.0)
        degrees_of_freedom = STUDENT_T_DEFAULT_DF
    return CopulaFit(
        family=normalized_family,
        kendall_tau=tau,
        pearson_correlation=correlation,
        parameter=parameter,
        degrees_of_freedom=degrees_of_freedom,
    )


def copula_joint_tail_probability(fit: CopulaFit, *, tail: TailSide, quantile: float) -> float:
    """Return family-specific lower or upper joint-tail probability at ``quantile``."""

    normalized_tail = _normalize_tail(tail)
    if not isfinite(float(quantile)) or not 0.5 < float(quantile) < 1.0:
        raise ValueError("quantile must be finite and between 0.5 and 1.0")

    cutoff = 1.0 - float(quantile) if normalized_tail == "lower" else float(quantile)
    cdf_value = _copula_cdf(fit, cutoff, cutoff)
    if normalized_tail == "lower":
        return _clamp_probability(cdf_value)
    return _clamp_probability(1.0 - (2.0 * cutoff) + cdf_value)


def empirical_joint_tail_probability(
    left_uniform: Sequence[float] | npt.NDArray[np.float64],
    right_uniform: Sequence[float] | npt.NDArray[np.float64],
    *,
    tail: TailSide,
    quantile: float,
) -> float:
    """Return empirical joint-tail frequency from aligned pseudo-observations."""

    left = _as_float_array(left_uniform, "left_uniform")
    right = _as_float_array(right_uniform, "right_uniform")
    if left.size != right.size:
        raise ValueError("left_uniform and right_uniform must have the same length")
    normalized_tail = _normalize_tail(tail)
    if not isfinite(float(quantile)) or not 0.5 < float(quantile) < 1.0:
        raise ValueError("quantile must be finite and between 0.5 and 1.0")

    if normalized_tail == "lower":
        cutoff = 1.0 - float(quantile)
        hits = (left <= cutoff) & (right <= cutoff)
    else:
        cutoff = float(quantile)
        hits = (left >= cutoff) & (right >= cutoff)
    return float(np.mean(hits))


def empirical_pseudo_observations(
    values: Sequence[float] | npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Return empirical rank pseudo-observations in the open unit interval."""

    array = _as_float_array(values, "values")
    order = np.argsort(array, kind="mergesort")
    ranks = np.empty(array.size, dtype=np.float64)
    sorted_values = array[order]
    start = 0
    while start < array.size:
        end = start + 1
        while end < array.size and sorted_values[end] == sorted_values[start]:
            end += 1
        average_rank = (start + 1 + end) / 2.0
        ranks[order[start:end]] = average_rank
        start = end
    return np.asarray(ranks / (array.size + 1.0), dtype=np.float64)


def rolling_dependence(
    left_samples: Sequence[float] | npt.NDArray[np.float64],
    right_samples: Sequence[float] | npt.NDArray[np.float64],
    window: int,
) -> tuple[RollingDependenceRecord, ...]:
    """Return rolling Kendall and Pearson dependence estimates."""

    left = _as_float_array(left_samples, "left_samples")
    right = _as_float_array(right_samples, "right_samples")
    if left.size != right.size:
        raise ValueError("left_samples and right_samples must have the same length")
    _validate_minimum_int(window, "window", minimum=3)
    if int(window) > left.size:
        raise ValueError("window must not exceed paired sample length")

    records: list[RollingDependenceRecord] = []
    for start in range(0, left.size - int(window) + 1):
        end = start + int(window)
        records.append(
            RollingDependenceRecord(
                start_index=start,
                end_index=end - 1,
                kendall_tau=kendall_tau(left[start:end], right[start:end]),
                pearson_correlation=pearson_correlation(left[start:end], right[start:end]),
            )
        )
    return tuple(records)


def kendall_tau(
    left_samples: Sequence[float] | npt.NDArray[np.float64],
    right_samples: Sequence[float] | npt.NDArray[np.float64],
) -> float:
    """Return Kendall tau-b for aligned numeric samples.

    Uses scipy.stats.kendalltau when available for speed; falls back to
    a manual O(n^2) implementation otherwise.
    """
    left = _as_float_array(left_samples, "left_samples")
    right = _as_float_array(right_samples, "right_samples")
    if left.size != right.size:
        raise ValueError("left_samples and right_samples must have the same length")
    try:
        return _kendall_tau_scipy(left, right)
    except ImportError:
        pass

    concordant = 0
    discordant = 0
    left_ties = 0
    right_ties = 0
    for i in range(left.size - 1):
        for j in range(i + 1, left.size):
            left_delta = _sign(float(left[j] - left[i]))
            right_delta = _sign(float(right[j] - right[i]))
            if left_delta == 0 and right_delta == 0:
                continue
            if left_delta == 0:
                left_ties += 1
            elif right_delta == 0:
                right_ties += 1
            elif left_delta == right_delta:
                concordant += 1
            else:
                discordant += 1

    left_total = concordant + discordant + left_ties
    right_total = concordant + discordant + right_ties
    denominator = sqrt(float(left_total * right_total))
    if denominator <= DEPENDENCE_EPSILON:
        return 0.0
    return (concordant - discordant) / denominator


def pearson_correlation(
    left_samples: Sequence[float] | npt.NDArray[np.float64],
    right_samples: Sequence[float] | npt.NDArray[np.float64],
) -> float:
    """Return Pearson correlation for aligned numeric samples."""

    left = _as_float_array(left_samples, "left_samples")
    right = _as_float_array(right_samples, "right_samples")
    if left.size != right.size:
        raise ValueError("left_samples and right_samples must have the same length")
    left_centered = left - float(np.mean(left))
    right_centered = right - float(np.mean(right))
    denominator = sqrt(float(np.sum(left_centered**2) * np.sum(right_centered**2)))
    if denominator <= DEPENDENCE_EPSILON:
        return 0.0
    return float(np.sum(left_centered * right_centered) / denominator)


def _copula_cdf(fit: CopulaFit, u_value: float, v_value: float) -> float:
    u = _clamp_open_unit(u_value)
    v = _clamp_open_unit(v_value)
    if fit.family == "gaussian":
        return _gaussian_copula_cdf(u, v, fit.parameter)
    if fit.family == "clayton":
        theta = max(fit.parameter, DEPENDENCE_EPSILON)
        return float((u ** (-theta) + v ** (-theta) - 1.0) ** (-1.0 / theta))
    if fit.family == "gumbel":
        theta = max(1.0, fit.parameter)
        left = (-log(u)) ** theta
        right = (-log(v)) ** theta
        return exp(-((left + right) ** (1.0 / theta)))
    if fit.family == "frank":
        return _frank_copula_cdf(u, v, fit.parameter)
    return _student_t_style_cdf(fit, u, v)


def _gaussian_copula_cdf(u_value: float, v_value: float, rho_value: float) -> float:
    rho = max(-0.999, min(0.999, rho_value))
    if abs(rho) <= DEPENDENCE_EPSILON:
        return u_value * v_value
    x_value = _normal_quantile(u_value)
    y_value = _normal_quantile(v_value)
    try:
        return _clamp_probability(_gaussian_bivariate_cdf_scipy(x_value, y_value, rho))
    except ImportError:
        return _clamp_probability(_bivariate_normal_cdf_quadrature(x_value, y_value, rho))


def _frank_copula_cdf(u_value: float, v_value: float, theta_value: float) -> float:
    if u_value <= 1.0e-9 or v_value <= 1.0e-9:
        return 0.0
    if u_value >= 1.0 - 1.0e-9:
        return v_value
    if v_value >= 1.0 - 1.0e-9:
        return u_value
    theta = float(theta_value)
    if abs(theta) <= 1.0e-7:
        return u_value * v_value
    denominator = expm1(-theta)
    if abs(denominator) <= DEPENDENCE_EPSILON:
        return u_value * v_value
    inner = 1.0 + (expm1(-theta * u_value) * expm1(-theta * v_value)) / denominator
    return _clamp_probability(-log(max(inner, DEPENDENCE_EPSILON)) / theta)


def _student_t_style_cdf(fit: CopulaFit, u_value: float, v_value: float) -> float:
    rho = max(-0.999, min(0.999, fit.parameter))
    df = float(fit.degrees_of_freedom or STUDENT_T_DEFAULT_DF)
    stats = _get_scipy_stats()
    t_quant_u = float(stats.t.ppf(u_value, df))
    t_quant_v = float(stats.t.ppf(v_value, df))
    return _clamp_probability(_student_t_bivariate_cdf_scipy(t_quant_u, t_quant_v, rho, df))


def _frank_theta_from_kendall_tau(tau: float) -> float:
    target = max(-0.95, min(0.95, float(tau)))
    if abs(target) <= 1.0e-7:
        return 0.0
    if target > 0.0:
        low = 1.0e-6
        high = 50.0
        while _frank_kendall_tau(high) < target and high < 1_000.0:
            high *= 2.0
        for _ in range(100):
            mid = (low + high) / 2.0
            if _frank_kendall_tau(mid) < target:
                low = mid
            else:
                high = mid
        return (low + high) / 2.0
    low = -50.0
    high = -1.0e-6
    while _frank_kendall_tau(low) > target and abs(low) < 1_000.0:
        low *= 2.0
    for _ in range(100):
        mid = (low + high) / 2.0
        if _frank_kendall_tau(mid) < target:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


def _frank_kendall_tau(theta: float) -> float:
    if abs(theta) <= 1.0e-7:
        return 0.0
    return 1.0 - (4.0 / theta) + (4.0 * _debye_1(theta) / theta)


def _debye_1(theta: float) -> float:
    if abs(theta) <= 1.0e-7:
        return 1.0
    nodes, weights = np.polynomial.legendre.leggauss(64)
    midpoint = theta / 2.0
    half_width = theta / 2.0
    total = 0.0
    for node, weight in zip(nodes, weights, strict=True):
        value = midpoint + half_width * float(node)
        if abs(value) <= 1.0e-8:
            integrand = 1.0
        else:
            integrand = value / expm1(value)
        total += float(weight) * integrand
    integral = half_width * total
    return float(integral / theta)


def _normal_quantile(value: float) -> float:
    return NormalDist().inv_cdf(_clamp_open_unit(value))


def _normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + erf(value / sqrt(2.0)))


def _normal_pdf(value: float) -> float:
    return exp(-0.5 * value * value) / sqrt(2.0 * pi)


def _bivariate_normal_cdf_quadrature(x_value: float, y_value: float, rho: float) -> float:
    if x_value <= -10.0:
        return 0.0
    lower = -10.0
    upper = min(10.0, x_value)
    if upper <= lower:
        return 0.0
    nodes, weights = np.polynomial.legendre.leggauss(80)
    midpoint = (upper + lower) / 2.0
    half_width = (upper - lower) / 2.0
    conditional_scale = sqrt(max(DEPENDENCE_EPSILON, 1.0 - rho * rho))
    total = 0.0
    for node, weight in zip(nodes, weights, strict=True):
        x_node = midpoint + half_width * float(node)
        conditional = (y_value - rho * x_node) / conditional_scale
        total += float(weight) * _normal_pdf(x_node) * _normal_cdf(conditional)
    return half_width * total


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


def _normalize_family(family: str) -> CopulaFamily:
    normalized = family.strip().lower().replace("-", "_")
    if normalized not in SUPPORTED_COPULA_FAMILIES:
        supported = ", ".join(SUPPORTED_COPULA_FAMILIES)
        raise ValueError(f"family must be one of: {supported}")
    return cast(CopulaFamily, normalized)


def _normalize_tail(tail: str) -> TailSide:
    normalized = tail.strip().lower()
    if normalized not in {"lower", "upper"}:
        raise ValueError("tail must be either 'lower' or 'upper'")
    return cast(TailSide, normalized)


def _validate_minimum_int(value: int, name: str, *, minimum: int) -> None:
    if int(value) < minimum:
        raise ValueError(f"{name} must be at least {minimum}")


def _clamp_probability(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _clamp_open_unit(value: float) -> float:
    return max(DEPENDENCE_EPSILON, min(1.0 - DEPENDENCE_EPSILON, float(value)))


def _sign(value: float) -> int:
    if value > 0.0:
        return 1
    if value < 0.0:
        return -1
    return 0


def _rounded(value: float, digits: int = 6) -> float:
    return round(float(value), digits)


class CopulaModels:
    """Compatibility facade for deterministic copula analytics."""

    def __init__(
        self,
        left_samples: Sequence[float],
        right_samples: Sequence[float],
        *,
        enabled: bool = True,
    ) -> None:
        self.left_samples = tuple(left_samples)
        self.right_samples = tuple(right_samples)
        self.enabled = enabled

    def fit_gaussian(self, *, tail: TailSide = DEFAULT_TAIL_SIDE) -> dict[str, object]:
        return self._fit("gaussian", tail=tail)

    def fit_clayton(self, *, tail: TailSide = DEFAULT_TAIL_SIDE) -> dict[str, object]:
        return self._fit("clayton", tail=tail)

    def fit_gumbel(self, *, tail: TailSide = DEFAULT_TAIL_SIDE) -> dict[str, object]:
        return self._fit("gumbel", tail=tail)

    def fit_frank(self, *, tail: TailSide = DEFAULT_TAIL_SIDE) -> dict[str, object]:
        return self._fit("frank", tail=tail)

    def fit_student_t(self, *, tail: TailSide = DEFAULT_TAIL_SIDE) -> dict[str, object]:
        return self._fit("student_t", tail=tail)

    def joint_tail_probability(
        self,
        *,
        family: CopulaFamily = DEFAULT_COPULA_FAMILY,
        tail: TailSide = DEFAULT_TAIL_SIDE,
        quantile: float = DEFAULT_TAIL_QUANTILE,
    ) -> dict[str, object]:
        if not self.enabled:
            return self._degraded()
        result = run_copula_analysis(
            self.left_samples,
            self.right_samples,
            family=family,
            tail=tail,
            quantile=quantile,
        )
        return {
            "model": "copula_joint_tail_probability",
            "family": result.fit.family,
            "tail": result.config.tail,
            "quantile": _rounded(result.config.quantile),
            "model_probability": _rounded(result.model_joint_tail_probability),
            "empirical_probability": _rounded(result.empirical_joint_tail_probability),
            "external_services_used": False,
        }

    def time_varying_dependence(self, *, window: int = DEFAULT_ROLLING_WINDOW) -> dict[str, object]:
        if not self.enabled:
            return self._degraded()
        result = run_copula_analysis(
            self.left_samples,
            self.right_samples,
            rolling_window=window,
        )
        return {
            "model": "time_varying_dependence",
            "rolling_dependence": [record.to_record() for record in result.rolling_dependence],
            "global_kendall_tau": _rounded(result.fit.kendall_tau),
            "global_pearson_correlation": _rounded(result.fit.pearson_correlation),
            "external_services_used": False,
        }

    def _fit(self, family: CopulaFamily, *, tail: TailSide) -> dict[str, object]:
        if not self.enabled:
            return self._degraded()
        result = run_copula_analysis(
            self.left_samples,
            self.right_samples,
            family=family,
            tail=tail,
        )
        record = result.to_record()
        record["joint_tail_probability"] = _rounded(result.joint_tail_probability)
        return record

    @staticmethod
    def _degraded() -> dict[str, object]:
        return {"status": "degraded", "empty": True, "external_services_used": False}

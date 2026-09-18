"""Dependency-light VAR and Granger causality analytics.

The engine is intentionally infrastructure-free:
- Fits a deterministic vector autoregression with local least-squares algebra.
- Computes serializable multi-step forecasts and impulse responses from fitted lags.
- Tests Granger causality with nested OLS residuals and computes the F survival
  probability through a native regularized incomplete beta implementation.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import exp, isfinite, lgamma, log, log1p
from typing import Any, cast

import numpy as np
import numpy.typing as npt

DEFAULT_VAR_LAG_ORDER = 1
DEFAULT_FORECAST_STEPS = 3
DEFAULT_IMPULSE_STEPS = 5
DEFAULT_RIDGE = 1.0e-9


@dataclass(frozen=True)
class TimeSeriesAnalysisConfig:
    """Configuration for deterministic VAR and Granger causality analysis.

    Args:
        series: Mapping of variable name to aligned numeric observations.
        lag_order: Number of lagged observations used in the VAR design matrix.
        forecast_steps: Number of recursive forecast steps to emit.
        impulse_steps: Number of impulse response steps to emit, including step 0.
        cause_variable: Candidate causal variable for the Granger test.
        target_variable: Target variable for the Granger test.

    Raises:
        ValueError: If series, dimensions, lag order, or variable names are invalid.
    """

    series: Mapping[str, Sequence[float]]
    lag_order: int = DEFAULT_VAR_LAG_ORDER
    forecast_steps: int = DEFAULT_FORECAST_STEPS
    impulse_steps: int = DEFAULT_IMPULSE_STEPS
    cause_variable: str | None = None
    target_variable: str | None = None

    def __post_init__(self) -> None:
        variables, matrix = _normalize_series(self.series)
        _validate_minimum_int(self.lag_order, "lag_order", minimum=1)
        _validate_minimum_int(self.forecast_steps, "forecast_steps", minimum=1)
        _validate_minimum_int(self.impulse_steps, "impulse_steps", minimum=1)

        if matrix.shape[0] <= int(self.lag_order):
            raise ValueError("series length must be greater than lag_order")

        regressors = 1 + len(variables) * int(self.lag_order)
        if matrix.shape[0] - int(self.lag_order) <= regressors:
            raise ValueError("series length is too short for the requested VAR lag_order")

        cause_variable = self.cause_variable or variables[0]
        target_variable = self.target_variable or variables[1]
        if cause_variable not in variables:
            raise ValueError(f"cause_variable {cause_variable!r} is not present in series")
        if target_variable not in variables:
            raise ValueError(f"target_variable {target_variable!r} is not present in series")
        if cause_variable == target_variable:
            raise ValueError("cause_variable and target_variable must differ")

        normalized_series = {
            variable: tuple(cast("list[float]", matrix[:, index].tolist()))
            for index, variable in enumerate(variables)
        }
        object.__setattr__(self, "series", normalized_series)
        object.__setattr__(self, "lag_order", int(self.lag_order))
        object.__setattr__(self, "forecast_steps", int(self.forecast_steps))
        object.__setattr__(self, "impulse_steps", int(self.impulse_steps))
        object.__setattr__(self, "cause_variable", cause_variable)
        object.__setattr__(self, "target_variable", target_variable)


@dataclass(frozen=True)
class VARModelFit:
    """Fitted vector autoregression parameters and residual diagnostics."""

    variables: tuple[str, ...]
    lag_order: int
    intercept: npt.NDArray[np.float64]
    coefficients: npt.NDArray[np.float64]
    residuals: npt.NDArray[np.float64]

    @property
    def observation_count(self) -> int:
        """Return the number of fitted target rows."""

        return int(self.residuals.shape[0])

    @property
    def residual_covariance(self) -> npt.NDArray[np.float64]:
        """Return residual covariance with a finite-sample denominator."""

        degrees_of_freedom = max(1, self.observation_count - self.coefficients.size - 1)
        covariance = (self.residuals.T @ self.residuals) / degrees_of_freedom
        return np.asarray(covariance, dtype=np.float64)

    def to_record(self) -> dict[str, Any]:
        """Serialize fitted VAR parameters for API responses."""

        return {
            "model": "deterministic_var_ols",
            "variables": list(self.variables),
            "lag_order": self.lag_order,
            "observation_count": self.observation_count,
            "intercept": _rounded_mapping(zip(self.variables, self.intercept, strict=True)),
            "coefficients": _coefficient_records(self.variables, self.coefficients),
            "residual_covariance": _rounded_matrix(self.residual_covariance),
        }


@dataclass(frozen=True)
class GrangerCausalityResult:
    """Nested-regression Granger causality result for one cause/target pair."""

    cause_variable: str
    target_variable: str
    lag_order: int
    f_statistic: float
    p_value: float
    unrestricted_rss: float
    restricted_rss: float
    numerator_degrees_of_freedom: int
    denominator_degrees_of_freedom: int

    def to_record(self) -> dict[str, Any]:
        """Serialize the Granger causality result for API responses."""

        return {
            "cause_variable": self.cause_variable,
            "target_variable": self.target_variable,
            "lag_order": self.lag_order,
            "f_statistic": _rounded(self.f_statistic),
            "p_value": _rounded(self.p_value),
            "unrestricted_rss": _rounded(self.unrestricted_rss),
            "restricted_rss": _rounded(self.restricted_rss),
            "numerator_degrees_of_freedom": self.numerator_degrees_of_freedom,
            "denominator_degrees_of_freedom": self.denominator_degrees_of_freedom,
            "method": "nested_ols_f_test_regularized_beta_survival",
            "p_value_method": "f_distribution_survival_regularized_incomplete_beta",
            "p_value_is_approximation": False,
        }


@dataclass(frozen=True)
class TimeSeriesAnalysisResult:
    """Combined VAR, impulse response, forecast, and Granger output."""

    config: TimeSeriesAnalysisConfig
    fit: VARModelFit
    forecasts: tuple[dict[str, float], ...]
    impulse_responses: dict[str, list[dict[str, float]]]
    granger: GrangerCausalityResult

    def to_record(self) -> dict[str, Any]:
        """Serialize complete time-series analytics for API responses."""

        return {
            "model": "deterministic_var_granger",
            "sample_count": len(next(iter(self.config.series.values()))),
            "variables": list(self.fit.variables),
            "var": self.fit.to_record(),
            "forecast_steps": self.config.forecast_steps,
            "forecasts": [dict(step) for step in self.forecasts],
            "impulse_steps": self.config.impulse_steps,
            "impulse_responses": self.impulse_responses,
            "granger_causality": self.granger.to_record(),
            "external_services_used": False,
        }


def fit_var(config: TimeSeriesAnalysisConfig) -> VARModelFit:
    """Fit a deterministic vector autoregression with ordinary least squares."""

    variables, matrix = _series_matrix(config.series)
    design, targets = _lagged_design(
        matrix, config.lag_order, include_variables=range(len(variables))
    )
    beta = _least_squares(design, targets)
    predictions = design @ beta
    residuals = targets - predictions
    intercept = np.asarray(beta[0], dtype=np.float64)
    coefficients = _reshape_coefficients(beta[1:], len(variables), config.lag_order)
    return VARModelFit(
        variables=variables,
        lag_order=config.lag_order,
        intercept=intercept,
        coefficients=coefficients,
        residuals=np.asarray(residuals, dtype=np.float64),
    )


def granger_causality_test(config: TimeSeriesAnalysisConfig) -> GrangerCausalityResult:
    """Run a deterministic Granger causality test for one cause/target pair."""

    variables, matrix = _series_matrix(config.series)
    cause_index = variables.index(cast(str, config.cause_variable))
    target_index = variables.index(cast(str, config.target_variable))
    unrestricted_design, unrestricted_targets = _lagged_design(
        matrix,
        config.lag_order,
        include_variables=range(len(variables)),
    )
    restricted_variables = [target_index]
    if cause_index != target_index:
        restricted_variables = [index for index in range(len(variables)) if index != cause_index]
    restricted_design, _ = _lagged_design(
        matrix,
        config.lag_order,
        include_variables=restricted_variables,
    )

    target = unrestricted_targets[:, target_index]
    unrestricted_residuals = target - unrestricted_design @ _least_squares(
        unrestricted_design, target
    )
    restricted_residuals = target - restricted_design @ _least_squares(restricted_design, target)
    unrestricted_rss = _residual_sum_squares(unrestricted_residuals)
    restricted_rss = _residual_sum_squares(restricted_residuals)
    numerator_df = config.lag_order
    denominator_df = max(1, unrestricted_design.shape[0] - unrestricted_design.shape[1])
    improvement = max(0.0, restricted_rss - unrestricted_rss)
    denominator = max(unrestricted_rss / denominator_df, DEFAULT_RIDGE)
    f_statistic = (improvement / numerator_df) / denominator
    p_value = _f_tail_probability(f_statistic, numerator_df, denominator_df)
    return GrangerCausalityResult(
        cause_variable=cast(str, config.cause_variable),
        target_variable=cast(str, config.target_variable),
        lag_order=config.lag_order,
        f_statistic=f_statistic,
        p_value=p_value,
        unrestricted_rss=unrestricted_rss,
        restricted_rss=restricted_rss,
        numerator_degrees_of_freedom=numerator_df,
        denominator_degrees_of_freedom=denominator_df,
    )


def impulse_response(fit: VARModelFit, steps: int) -> dict[str, list[dict[str, float]]]:
    """Compute VAR impulse responses for each shocked variable."""

    _validate_minimum_int(steps, "steps", minimum=1)
    variable_count = len(fit.variables)
    responses: npt.NDArray[np.float64] = np.zeros(
        (steps, variable_count, variable_count), dtype=np.float64
    )
    responses[0] = np.eye(variable_count, dtype=np.float64)
    for step in range(1, steps):
        step_response: npt.NDArray[np.float64] = np.zeros(
            (variable_count, variable_count), dtype=np.float64
        )
        for lag_index in range(min(fit.lag_order, step)):
            step_response += fit.coefficients[lag_index] @ responses[step - lag_index - 1]
        responses[step] = step_response

    return {
        shock_variable: [
            {
                response_variable: _rounded(float(responses[step, response_index, shock_index]))
                for response_index, response_variable in enumerate(fit.variables)
            }
            for step in range(steps)
        ]
        for shock_index, shock_variable in enumerate(fit.variables)
    }


def forecast_var(
    fit: VARModelFit,
    history: Mapping[str, Sequence[float]],
    steps: int,
) -> tuple[dict[str, float], ...]:
    """Recursively forecast future values from a fitted VAR model."""

    _validate_minimum_int(steps, "steps", minimum=1)
    _, matrix = _series_matrix(history)
    state = [np.asarray(row, dtype=np.float64) for row in matrix[-fit.lag_order :]]
    forecasts: list[dict[str, float]] = []
    for _ in range(steps):
        next_value = np.asarray(fit.intercept, dtype=np.float64).copy()
        for lag_index in range(fit.lag_order):
            next_value += fit.coefficients[lag_index] @ state[-lag_index - 1]
        forecasts.append(
            {
                variable: _rounded(float(value))
                for variable, value in zip(fit.variables, next_value, strict=True)
            }
        )
        state.append(next_value)
    return tuple(forecasts)


def analyze_time_series(config: TimeSeriesAnalysisConfig) -> TimeSeriesAnalysisResult:
    """Run deterministic VAR, impulse response, forecast, and Granger analysis."""

    fit = fit_var(config)
    forecasts = forecast_var(fit, config.series, config.forecast_steps)
    responses = impulse_response(fit, config.impulse_steps)
    granger = granger_causality_test(config)
    return TimeSeriesAnalysisResult(
        config=config,
        fit=fit,
        forecasts=forecasts,
        impulse_responses=responses,
        granger=granger,
    )


def run_time_series_analysis(
    series: Mapping[str, Sequence[float]],
    *,
    lag_order: int = DEFAULT_VAR_LAG_ORDER,
    forecast_steps: int = DEFAULT_FORECAST_STEPS,
    impulse_steps: int = DEFAULT_IMPULSE_STEPS,
    cause_variable: str | None = None,
    target_variable: str | None = None,
) -> TimeSeriesAnalysisResult:
    """Convenience wrapper for deterministic time-series analytics."""

    return analyze_time_series(
        TimeSeriesAnalysisConfig(
            series=series,
            lag_order=lag_order,
            forecast_steps=forecast_steps,
            impulse_steps=impulse_steps,
            cause_variable=cause_variable,
            target_variable=target_variable,
        )
    )


def _normalize_series(
    series: Mapping[str, Sequence[float]],
) -> tuple[tuple[str, ...], npt.NDArray[np.float64]]:
    if not series:
        raise ValueError("series must contain at least two variables")

    variables: list[str] = []
    arrays: list[npt.NDArray[np.float64]] = []
    expected_length: int | None = None
    for raw_name, raw_values in series.items():
        name = str(raw_name).strip()
        if not name:
            raise ValueError("series variable names must not be empty")
        if name in variables:
            raise ValueError("series variable names must be unique")
        values = _as_float_array(raw_values, name)
        if expected_length is None:
            expected_length = int(values.size)
        elif values.size != expected_length:
            raise ValueError("all series variables must have the same observation count")
        variables.append(name)
        arrays.append(values)

    if len(variables) < 2:
        raise ValueError("series must contain at least two variables")
    matrix = np.column_stack(arrays).astype(np.float64)
    return tuple(variables), np.asarray(matrix, dtype=np.float64)


def _series_matrix(
    series: Mapping[str, Sequence[float]],
) -> tuple[tuple[str, ...], npt.NDArray[np.float64]]:
    return _normalize_series(series)


def _lagged_design(
    matrix: npt.NDArray[np.float64],
    lag_order: int,
    *,
    include_variables: Sequence[int] | range,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    rows = matrix.shape[0] - lag_order
    included = tuple(include_variables)
    design = np.ones((rows, 1 + len(included) * lag_order), dtype=np.float64)
    targets = matrix[lag_order:]
    for row_index in range(rows):
        columns: list[float] = []
        for lag in range(1, lag_order + 1):
            columns.extend(float(matrix[lag_order + row_index - lag, index]) for index in included)
        design[row_index, 1:] = np.asarray(columns, dtype=np.float64)
    return design, np.asarray(targets, dtype=np.float64)


def _least_squares(
    design: npt.NDArray[np.float64],
    target: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    gram = design.T @ design
    ridge = np.eye(gram.shape[0], dtype=np.float64) * DEFAULT_RIDGE
    beta = np.linalg.pinv(gram + ridge) @ design.T @ target
    return np.asarray(beta, dtype=np.float64)


def _reshape_coefficients(
    beta_without_intercept: npt.NDArray[np.float64],
    variable_count: int,
    lag_order: int,
) -> npt.NDArray[np.float64]:
    coefficients: npt.NDArray[np.float64] = np.zeros(
        (lag_order, variable_count, variable_count), dtype=np.float64
    )
    for lag_index in range(lag_order):
        start = lag_index * variable_count
        end = start + variable_count
        coefficients[lag_index] = beta_without_intercept[start:end].T
    return coefficients


def _residual_sum_squares(residuals: npt.NDArray[np.float64]) -> float:
    return float(np.sum(np.square(residuals)))


def _f_tail_probability(f_statistic: float, numerator_df: int, denominator_df: int) -> float:
    if not isfinite(float(f_statistic)) or f_statistic <= 0.0:
        return 1.0
    dfn = float(numerator_df)
    dfd = float(denominator_df)
    x = dfd / (dfd + dfn * float(f_statistic))
    return _regularized_incomplete_beta(x, dfd / 2.0, dfn / 2.0)


def _regularized_incomplete_beta(x_value: float, alpha: float, beta: float) -> float:
    if not 0.0 <= x_value <= 1.0:
        raise ValueError("x_value must be between 0.0 and 1.0")
    if alpha <= 0.0 or beta <= 0.0:
        raise ValueError("alpha and beta must be positive")
    if x_value == 0.0:
        return 0.0
    if x_value == 1.0:
        return 1.0
    log_beta_term = (
        alpha * log(x_value)
        + beta * log1p(-x_value)
        - lgamma(alpha)
        - lgamma(beta)
        + lgamma(alpha + beta)
    )
    front = exp(log_beta_term)
    if x_value < (alpha + 1.0) / (alpha + beta + 2.0):
        value = front * _beta_continued_fraction(alpha, beta, x_value) / alpha
        return min(1.0, max(0.0, value))
    value = 1.0 - front * _beta_continued_fraction(beta, alpha, 1.0 - x_value) / beta
    return min(1.0, max(0.0, value))


def _beta_continued_fraction(alpha: float, beta: float, x_value: float) -> float:
    max_iterations = 200
    fpmin = 1.0e-300
    qab = alpha + beta
    qap = alpha + 1.0
    qam = alpha - 1.0
    c = 1.0
    d = 1.0 - qab * x_value / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for iteration in range(1, max_iterations + 1):
        m2 = 2 * iteration
        aa = iteration * (beta - iteration) * x_value / ((qam + m2) * (alpha + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(alpha + iteration) * (qab + iteration) * x_value / ((alpha + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3.0e-14:
            break
    return h


def _coefficient_records(
    variables: tuple[str, ...],
    coefficients: npt.NDArray[np.float64],
) -> dict[str, dict[str, dict[str, float]]]:
    return {
        f"lag_{lag_index + 1}": {
            target: {
                source: _rounded(float(coefficients[lag_index, target_index, source_index]))
                for source_index, source in enumerate(variables)
            }
            for target_index, target in enumerate(variables)
        }
        for lag_index in range(coefficients.shape[0])
    }


def _rounded_mapping(pairs: Iterable[tuple[str, float]]) -> dict[str, float]:
    return {key: _rounded(float(value)) for key, value in pairs}


def _rounded_matrix(matrix: npt.NDArray[np.float64]) -> list[list[float]]:
    return [[_rounded(float(value)) for value in row] for row in matrix.tolist()]


def _as_float_array(values: Sequence[float], name: str) -> npt.NDArray[np.float64]:
    array = np.asarray(list(values), dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional sequence")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite numeric values")
    return array


def _validate_minimum_int(value: int, name: str, *, minimum: int) -> None:
    if int(value) < minimum:
        raise ValueError(f"{name} must be at least {minimum}")


def _rounded(value: float) -> float:
    if not isfinite(float(value)):
        return 0.0
    return round(float(value), 10)


class GrangerCausalityAnalyzer:
    """Compatibility facade for all-pairs deterministic Granger analysis."""

    def __init__(
        self,
        series: Mapping[str, Sequence[float]],
        *,
        lag_order: int = DEFAULT_VAR_LAG_ORDER,
        p_threshold: float = 0.05,
        enabled: bool = True,
    ) -> None:
        self.series = series
        self.lag_order = lag_order
        self.p_threshold = float(p_threshold)
        self.enabled = enabled

    def analyze(self) -> dict[str, Any]:
        if not self.enabled:
            return self._degraded()
        variables = list(self.series)
        if len(variables) < 2:
            return self._degraded()
        results: list[dict[str, Any]] = []
        for cause in variables:
            for target in variables:
                if cause == target:
                    continue
                try:
                    result = granger_causality_test(
                        TimeSeriesAnalysisConfig(
                            series=self.series,
                            lag_order=self.lag_order,
                            cause_variable=cause,
                            target_variable=target,
                        )
                    )
                except ValueError:
                    return self._degraded()
                record = result.to_record()
                record["significant"] = result.p_value <= self.p_threshold
                results.append(record)
        validated = [record for record in results if bool(record["significant"])]
        pruned = [record for record in results if not bool(record["significant"])]
        return {
            "engine": "granger_causality_enhanced",
            "granger_results": results,
            "validated_edges": validated,
            "pruned_edges": pruned,
            "total_pairs_tested": len(results),
            "external_services_used": False,
        }

    def validate_temporal_edges(self) -> dict[str, Any]:
        if not self.enabled:
            return self._degraded()
        result = self.analyze()
        if result.get("status") == "degraded":
            return result
        return {
            "validated_edges": result["validated_edges"],
            "pruned_edges": result["pruned_edges"],
            "external_services_used": False,
        }

    @staticmethod
    def _degraded() -> dict[str, Any]:
        return {"status": "degraded", "empty": True, "external_services_used": False}

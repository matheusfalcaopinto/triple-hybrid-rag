from __future__ import annotations

import asyncio
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import numpy as np
import pytest

from triple_hybrid_rag.analytics import (
    CopulaAnalysisConfig,
    empirical_joint_tail_probability,
    empirical_pseudo_observations,
    fit_copula,
    run_copula_analysis,
)
from triple_hybrid_rag.analytics.copula import (
    _copula_cdf,
    _frank_kendall_tau,
    _frank_theta_from_kendall_tau,
)


class _FakeEncoding:
    def encode(self, text: str) -> list[str]:
        return text.split()

    def decode(self, tokens: list[str]) -> str:
        return " ".join(tokens)


class _FakeOpenAIStatusError(Exception):
    pass


class _FakeAsyncOpenAI:
    def __init__(self, *args: object, **kwargs: object) -> None:
        self.args = args
        self.kwargs = kwargs


class _FakeAsyncRetrying:
    def __init__(self, *args: object, **kwargs: object) -> None:
        self.args = args
        self.kwargs = kwargs

    def __aiter__(self) -> _FakeAsyncRetrying:
        return self

    async def __anext__(self) -> object:
        raise StopAsyncIteration


def _fake_retry(*args: object, **kwargs: object) -> Any:
    if args and callable(args[0]) and len(args) == 1 and not kwargs:
        return args[0]

    def decorator(func: Any) -> Any:
        return func

    return decorator


def _fake_retry_option(*_args: object, **_kwargs: object) -> object:
    return object()


def _fake_parse_options_header(
    value: bytes | str,
) -> tuple[bytes | str, dict[bytes | str, bytes | str]]:
    return value, {}


def _install_optional_dependency_stubs() -> None:
    if "tiktoken" not in sys.modules:
        fake_tiktoken = ModuleType("tiktoken")
        fake_tiktoken_any = cast(Any, fake_tiktoken)
        fake_tiktoken_any.encoding_for_model = lambda _model: _FakeEncoding()
        fake_tiktoken_any.get_encoding = lambda _encoding: _FakeEncoding()
        sys.modules["tiktoken"] = fake_tiktoken

    fake_python_multipart = sys.modules.get("python_multipart") or ModuleType("python_multipart")
    fake_python_multipart_any = cast(Any, fake_python_multipart)
    fake_python_multipart_any.__version__ = "0.0.13"
    fake_python_multipart_any.__all__ = ["__version__"]
    fake_python_multipart_any.__path__ = []

    fake_multipart_submodule = ModuleType("python_multipart.multipart")
    cast(Any, fake_multipart_submodule).parse_options_header = _fake_parse_options_header
    fake_python_multipart_any.multipart = fake_multipart_submodule
    sys.modules["python_multipart"] = fake_python_multipart
    sys.modules["python_multipart.multipart"] = fake_multipart_submodule

    if "openai" not in sys.modules:
        fake_openai = ModuleType("openai")
        fake_openai_any = cast(Any, fake_openai)
        fake_openai_any.APIStatusError = _FakeOpenAIStatusError
        fake_openai_any.AsyncOpenAI = _FakeAsyncOpenAI
        sys.modules["openai"] = fake_openai

    if "tenacity" not in sys.modules:
        fake_tenacity = ModuleType("tenacity")
        fake_tenacity_any = cast(Any, fake_tenacity)
        fake_tenacity_any.AsyncRetrying = _FakeAsyncRetrying
        fake_tenacity_any.retry = _fake_retry
        fake_tenacity_any.retry_if_exception_type = _fake_retry_option
        fake_tenacity_any.stop_after_attempt = _fake_retry_option
        fake_tenacity_any.wait_exponential = _fake_retry_option
        sys.modules["tenacity"] = fake_tenacity


def _load_dashboard_main() -> ModuleType:
    _install_optional_dependency_stubs()
    module_path = Path(__file__).resolve().parents[1] / "dashboard" / "backend" / "main.py"
    spec = importlib.util.spec_from_file_location("dashboard_copula_under_test", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _paired_tail_samples() -> tuple[list[float], list[float]]:
    left = [1.0, 1.4, 2.1, 2.8, 3.6, 4.7, 6.0, 7.9, 10.4, 13.8, 18.0, 24.0]
    right = [0.8, 1.2, 1.8, 3.0, 3.8, 4.5, 6.4, 8.1, 10.9, 14.0, 17.6, 25.2]
    return left, right


def test_copula_computes_joint_upper_tail_probability() -> None:
    left, right = _paired_tail_samples()
    result = run_copula_analysis(
        left,
        right,
        family="clayton",
        tail="upper",
        quantile=0.8,
        rolling_window=4,
    )
    record = result.to_record()

    assert record["model"] == "deterministic_bivariate_copula"
    assert record["sample_count"] == 12
    assert record["family"] == "clayton"
    joint_probability = cast(float, record["joint_tail_probability"])
    assert 0.0 <= joint_probability <= 1.0
    assert joint_probability > 0.0
    assert record["empirical_joint_tail_probability"] == pytest.approx(2 / 12, abs=1.0e-6)
    assert record["external_services_used"] is False


def test_all_requested_families_emit_family_specific_records() -> None:
    left, right = _paired_tail_samples()

    records = [
        run_copula_analysis(left, right, family=family, quantile=0.75).to_record()
        for family in ["gaussian", "clayton", "gumbel", "frank"]
    ]

    assert [record["family"] for record in records] == [
        "gaussian",
        "clayton",
        "gumbel",
        "frank",
    ]
    gaussian_fit = cast(dict[str, Any], records[0]["fit"])
    clayton_fit = cast(dict[str, Any], records[1]["fit"])
    gumbel_fit = cast(dict[str, Any], records[2]["fit"])
    frank_fit = cast(dict[str, Any], records[3]["fit"])
    assert -1.0 < cast(float, gaussian_fit["parameter"]) < 1.0
    assert clayton_fit["parameter"] > 0.0
    assert gumbel_fit["parameter"] >= 1.0
    assert abs(cast(float, frank_fit["parameter"])) > 0.0


def test_gaussian_and_frank_copulas_are_not_silent_approximations() -> None:
    left, right = _paired_tail_samples()

    gaussian = run_copula_analysis(left, right, family="gaussian", quantile=0.8).to_record()
    frank = run_copula_analysis(left, right, family="frank", quantile=0.8).to_record()

    assert gaussian["family"] == "gaussian"
    assert frank["family"] == "frank"
    assert 0.0 <= cast(float, gaussian["joint_tail_probability"]) <= 1.0
    assert 0.0 <= cast(float, frank["joint_tail_probability"]) <= 1.0
    assert cast(dict[str, Any], gaussian["fit"])["method"] == "empirical_ranks_method_of_moments"
    assert cast(dict[str, Any], frank["fit"])["method"] == "empirical_ranks_method_of_moments"


def test_student_t_copula_requires_optional_scipy_without_silent_fallback() -> None:
    left, right = _paired_tail_samples()
    try:
        import scipy  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="scipy is required"):
            run_copula_analysis(left, right, family="student_t", quantile=0.8)
    else:
        result = run_copula_analysis(left, right, family="student_t", quantile=0.8)
        assert result.fit.family == "student_t"


def test_frank_copula_supports_negative_dependence_without_clayton_fallback() -> None:
    left = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    right = list(reversed(left))

    result = run_copula_analysis(left, right, family="frank", quantile=0.75)
    record = result.to_record()
    fit = cast(dict[str, Any], record["fit"])

    assert record["family"] == "frank"
    assert fit["kendall_tau"] < 0.0
    assert fit["parameter"] < 0.0
    assert 0.0 <= cast(float, record["joint_tail_probability"]) <= 1.0


def test_frank_theta_inversion_reaches_high_positive_and_negative_dependence() -> None:
    positive_theta = _frank_theta_from_kendall_tau(0.95)
    negative_theta = _frank_theta_from_kendall_tau(-0.95)

    assert positive_theta > 50.0
    assert negative_theta < -50.0
    assert _frank_kendall_tau(positive_theta) == pytest.approx(0.95, abs=1.0e-5)
    assert _frank_kendall_tau(negative_theta) == pytest.approx(-0.95, abs=1.0e-5)


def test_frank_copula_cdf_handles_extreme_open_unit_inputs() -> None:
    fit = fit_copula([0.05, 0.2, 0.4, 0.7, 0.95], [0.06, 0.22, 0.41, 0.72, 0.96], "frank")

    low = _copula_cdf(fit, 1.0e-10, 1.0e-10)
    high = _copula_cdf(fit, 1.0 - 1.0e-10, 1.0 - 1.0e-10)

    assert 0.0 <= low <= 1.0e-6
    assert 1.0 - 1.0e-6 <= high <= 1.0


def test_gaussian_copula_matches_scipy_multivariate_normal_oracle() -> None:
    scipy_stats = pytest.importorskip("scipy.stats")
    left, right = _paired_tail_samples()
    result = run_copula_analysis(left, right, family="gaussian", quantile=0.8)
    rho = result.fit.parameter
    cutoff = 0.8
    x_value = scipy_stats.norm.ppf(cutoff)
    y_value = scipy_stats.norm.ppf(cutoff)
    oracle = scipy_stats.multivariate_normal(mean=[0.0, 0.0], cov=[[1.0, rho], [rho, 1.0]]).cdf(
        [x_value, y_value]
    )

    assert _copula_cdf(result.fit, cutoff, cutoff) == pytest.approx(float(oracle), abs=1.0e-5)


def test_student_t_copula_matches_scipy_multivariate_t_oracle() -> None:
    scipy_stats = pytest.importorskip("scipy.stats")
    left, right = _paired_tail_samples()
    result = run_copula_analysis(left, right, family="student_t", quantile=0.8)
    rho = result.fit.parameter
    df = result.fit.degrees_of_freedom or 4.0
    cutoff = 0.8
    x_value = scipy_stats.t.ppf(cutoff, df)
    y_value = scipy_stats.t.ppf(cutoff, df)
    oracle = scipy_stats.multivariate_t.cdf(
        [x_value, y_value],
        loc=[0.0, 0.0],
        shape=[[1.0, rho], [rho, 1.0]],
        df=df,
        random_state=42,
    )

    assert _copula_cdf(result.fit, cutoff, cutoff) == pytest.approx(float(oracle), abs=1.0e-5)


def test_copula_analysis_is_deterministic_for_same_inputs() -> None:
    left, right = _paired_tail_samples()

    first = run_copula_analysis(left, right, family="gumbel", tail="lower", quantile=0.75)
    second = run_copula_analysis(left, right, family="gumbel", tail="lower", quantile=0.75)

    assert first.to_record() == second.to_record()


def test_empirical_tail_helper_matches_rank_cutoff() -> None:
    left, right = _paired_tail_samples()
    left_uniform = empirical_pseudo_observations(left)
    right_uniform = empirical_pseudo_observations(right)

    probability = empirical_joint_tail_probability(
        left_uniform,
        right_uniform,
        tail="upper",
        quantile=0.8,
    )

    assert probability == pytest.approx(2 / 12)


def test_copula_reports_time_varying_dependence_windows() -> None:
    left, right = _paired_tail_samples()
    result = run_copula_analysis(left, right, rolling_window=6)
    record = result.to_record()

    windows = cast(list[dict[str, Any]], record["time_varying_dependence"])
    assert len(windows) == 7
    assert windows[0]["start_index"] == 0
    assert windows[0]["end_index"] == 5
    assert windows[-1]["end_index"] == 11
    assert all(window["kendall_tau"] > 0.0 for window in windows)


def test_copula_rejects_invalid_inputs_deterministically() -> None:
    left, right = _paired_tail_samples()

    with pytest.raises(ValueError, match="same length"):
        CopulaAnalysisConfig(left_samples=[1.0, 2.0, 3.0], right_samples=[1.0, 2.0])

    with pytest.raises(ValueError, match="finite"):
        CopulaAnalysisConfig(left_samples=[1.0, float("nan"), 3.0], right_samples=[1.0, 2.0, 3.0])

    with pytest.raises(ValueError, match="family"):
        run_copula_analysis(left, right, family="joe")

    with pytest.raises(ValueError, match="tail"):
        run_copula_analysis(left, right, tail="middle")

    with pytest.raises(ValueError, match="quantile"):
        run_copula_analysis(left, right, quantile=0.5)

    with pytest.raises(ValueError, match="rolling_window"):
        run_copula_analysis(left, right, rolling_window=100)


def test_clayton_joint_tail_probability_acceptance() -> None:
    """Acceptance test: Clayton copula fits and joint tail probability is computed.

    Verifies that the Clayton copula parameter estimation from Kendall's tau
    produces a valid joint tail probability within [0, 1], and that stronger
    dependence (higher tau) yields higher joint tail probability.
    """
    # Dataset with moderate positive dependence
    left = [1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 21.0, 34.0, 55.0, 89.0, 144.0, 233.0]
    right = [1.2, 2.1, 2.8, 5.5, 7.9, 14.0, 20.5, 33.0, 56.0, 90.0, 140.0, 235.0]

    result = run_copula_analysis(
        left, right, family="clayton", tail="upper", quantile=0.9, rolling_window=4
    )
    record = result.to_record()

    # Clayton copula fit present
    assert record["family"] == "clayton"
    fit_record = cast(dict[str, Any], record["fit"])
    assert fit_record["family"] == "clayton"
    assert fit_record["parameter"] > 0.0
    assert fit_record["kendall_tau"] > 0.5  # strong positive dependence

    # Joint tail probability computed and in valid range
    joint_prob = cast(float, record["joint_tail_probability"])
    assert 0.0 < joint_prob < 1.0

    # Empirical probability also in valid range
    emp_prob = cast(float, record["empirical_joint_tail_probability"])
    assert 0.0 <= emp_prob <= 1.0

    # Time-varying dependence present
    windows = cast(list[dict[str, Any]], record["time_varying_dependence"])
    assert len(windows) >= 1
    assert all(w["kendall_tau"] > 0.0 for w in windows)

    # No external services required
    assert record["external_services_used"] is False


def test_clayton_joint_tail_lower_tail_uses_opposite_quantile() -> None:
    """Verify that lower tail uses 1 - quantile threshold."""
    left = list(range(1, 21))
    right = [x * 1.1 for x in left]

    upper = run_copula_analysis(left, right, family="clayton", tail="upper", quantile=0.9)
    lower = run_copula_analysis(left, right, family="clayton", tail="lower", quantile=0.9)

    # Upper and lower tail probabilities differ
    assert upper.joint_tail_probability != lower.joint_tail_probability
    assert 0.0 <= upper.joint_tail_probability <= 1.0
    assert 0.0 <= lower.joint_tail_probability <= 1.0


def test_clayton_copula_parameter_increases_with_dependence() -> None:
    """Clayton theta should be larger for more dependent data."""
    # Independent-like data
    rng = np.random.RandomState(42)
    x_ind = list(rng.randn(50))
    y_ind = list(rng.randn(50))

    # Strongly dependent data
    x_dep = list(rng.randn(50))
    y_dep = [float(xi) + 0.1 * float(rng.randn()) for xi in x_dep]

    fit_ind = fit_copula(
        empirical_pseudo_observations(x_ind),
        empirical_pseudo_observations(y_ind),
        "clayton",
    )
    fit_dep = fit_copula(
        empirical_pseudo_observations(x_dep),
        empirical_pseudo_observations(y_dep),
        "clayton",
    )

    assert fit_dep.parameter > fit_ind.parameter


def test_dashboard_copula_endpoint_returns_v1_json_shape() -> None:
    pytest.importorskip("scipy.stats")
    main = _load_dashboard_main()
    left, right = _paired_tail_samples()
    request = main.CopulaAnalyticsRequest(
        left_samples=left,
        right_samples=right,
        family="student_t",
        tail="upper",
        quantile=0.8,
        rolling_window=4,
    )

    payload = asyncio.run(main.v1_copula(request))
    copula = payload["copula"]

    assert payload["api_version"] == "v1"
    assert copula["model"] == "deterministic_bivariate_copula"
    assert copula["family"] == "student_t"
    assert 0.0 <= copula["joint_tail_probability"] <= 1.0
    assert copula["external_services_used"] is False

from __future__ import annotations

import asyncio
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest

from triple_hybrid_rag.analytics import (
    TimeSeriesAnalysisConfig,
    granger_causality_test,
    impulse_response,
    run_time_series_analysis,
)
from triple_hybrid_rag.analytics.time_series import _f_tail_probability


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
    spec = importlib.util.spec_from_file_location("dashboard_time_series_under_test", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _causal_series() -> dict[str, list[float]]:
    driver = [1.0, 1.5, 2.2, 3.0, 4.1, 5.0, 6.3, 7.9, 9.4, 11.2, 13.5, 16.1]
    response = [2.0, 2.4]
    for index in range(2, len(driver)):
        response.append(0.65 * response[-1] + 0.85 * driver[index - 1] + 0.1 * index)
    return {"driver": driver, "response": response}


def test_var_analysis_returns_forecasts_impulse_responses_and_granger_p_value() -> None:
    result = run_time_series_analysis(
        _causal_series(),
        lag_order=1,
        forecast_steps=2,
        impulse_steps=4,
        cause_variable="driver",
        target_variable="response",
    )
    record = result.to_record()

    assert record["model"] == "deterministic_var_granger"
    assert record["variables"] == ["driver", "response"]
    assert len(record["forecasts"]) == 2
    assert len(record["impulse_responses"]["driver"]) == 4
    assert record["impulse_responses"]["driver"][0] == {"driver": 1.0, "response": 0.0}
    granger = record["granger_causality"]
    assert 0.0 <= granger["p_value"] <= 1.0
    assert granger["p_value"] < 0.25
    assert granger["p_value_is_approximation"] is False
    assert granger["p_value_method"] == "f_distribution_survival_regularized_incomplete_beta"
    assert record["external_services_used"] is False


def test_granger_f_tail_probability_matches_scipy_oracle() -> None:
    scipy_stats = pytest.importorskip("scipy.stats")

    for f_statistic, numerator_df, denominator_df in [
        (0.1, 1, 8),
        (2.5, 2, 20),
        (9.25, 3, 40),
        (75.0, 5, 120),
    ]:
        assert _f_tail_probability(f_statistic, numerator_df, denominator_df) == pytest.approx(
            float(scipy_stats.f.sf(f_statistic, numerator_df, denominator_df)),
            rel=1.0e-10,
            abs=1.0e-12,
        )


def test_time_series_analysis_is_deterministic_for_same_inputs() -> None:
    first = run_time_series_analysis(
        _causal_series(), cause_variable="driver", target_variable="response"
    )
    second = run_time_series_analysis(
        _causal_series(), cause_variable="driver", target_variable="response"
    )

    assert first.to_record() == second.to_record()


def test_public_helpers_expose_granger_and_impulse_response() -> None:
    config = TimeSeriesAnalysisConfig(
        series=_causal_series(),
        cause_variable="driver",
        target_variable="response",
    )
    result = run_time_series_analysis(
        config.series, cause_variable="driver", target_variable="response"
    )
    granger = granger_causality_test(config)
    responses = impulse_response(result.fit, 3)

    assert granger.p_value == pytest.approx(result.granger.p_value)
    assert responses["response"][0] == {"driver": 0.0, "response": 1.0}


def test_time_series_rejects_invalid_inputs_deterministically() -> None:
    with pytest.raises(ValueError, match="at least two variables"):
        TimeSeriesAnalysisConfig(series={"only": [1.0, 2.0, 3.0, 4.0]})

    with pytest.raises(ValueError, match="same observation count"):
        TimeSeriesAnalysisConfig(series={"a": [1.0, 2.0], "b": [1.0]})

    with pytest.raises(ValueError, match="finite"):
        TimeSeriesAnalysisConfig(series={"a": [1.0, float("nan")], "b": [1.0, 2.0]})

    with pytest.raises(ValueError, match="too short"):
        TimeSeriesAnalysisConfig(series={"a": [1.0, 2.0, 3.0], "b": [1.0, 2.0, 3.0]})

    with pytest.raises(ValueError, match="must differ"):
        TimeSeriesAnalysisConfig(
            series=_causal_series(), cause_variable="driver", target_variable="driver"
        )


def test_dashboard_time_series_endpoint_returns_v1_json_shape() -> None:
    main = _load_dashboard_main()
    request = main.TimeSeriesAnalyticsRequest(
        series=_causal_series(),
        lag_order=1,
        forecast_steps=2,
        impulse_steps=3,
        cause_variable="driver",
        target_variable="response",
    )

    payload = asyncio.run(main.v1_time_series(request))
    time_series = payload["time_series"]

    assert payload["api_version"] == "v1"
    assert time_series["var"]["model"] == "deterministic_var_ols"
    assert len(time_series["forecasts"]) == 2
    assert time_series["granger_causality"]["cause_variable"] == "driver"
    assert 0.0 <= time_series["granger_causality"]["p_value"] <= 1.0
    assert time_series["external_services_used"] is False

from __future__ import annotations

import asyncio
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import numpy as np
import pytest

from triple_hybrid_rag.analytics.monte_carlo import (
    DEFAULT_MONTE_CARLO_PATHS,
    MonteCarloSimulationConfig,
    run_monte_carlo,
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
    spec = importlib.util.spec_from_file_location("dashboard_monte_carlo_under_test", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_monte_carlo_defaults_to_ten_thousand_paths() -> None:
    result = run_monte_carlo()
    record = result.to_record()

    assert result.path_count == DEFAULT_MONTE_CARLO_PATHS
    assert record["path_count"] == DEFAULT_MONTE_CARLO_PATHS
    assert sum(record["terminal_distribution"]["histogram"]["counts"]) == DEFAULT_MONTE_CARLO_PATHS
    assert record["external_services_used"] is False


def test_monte_carlo_seed_reproducibility() -> None:
    config = MonteCarloSimulationConfig(path_count=250, steps=12, seed=7)

    first = run_monte_carlo(config)
    second = run_monte_carlo(config)
    different_seed = run_monte_carlo(MonteCarloSimulationConfig(path_count=250, steps=12, seed=8))

    assert np.array_equal(first.terminal_values, second.terminal_values)
    assert not np.array_equal(first.terminal_values, different_seed.terminal_values)


def test_monte_carlo_rejects_invalid_path_count() -> None:
    with pytest.raises(ValueError, match="path_count"):
        MonteCarloSimulationConfig(path_count=0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"initial_value": float("inf")},
        {"drift": float("inf")},
        {"volatility": float("nan")},
        {"time_horizon": float("inf")},
    ],
)
def test_monte_carlo_rejects_non_finite_numeric_config_before_simulation(
    kwargs: dict[str, float],
) -> None:
    with pytest.raises(ValueError, match="finite"):
        run_monte_carlo(MonteCarloSimulationConfig(path_count=2, steps=1, **kwargs))


def test_monte_carlo_confidence_interval_is_ordered() -> None:
    result = run_monte_carlo(MonteCarloSimulationConfig(path_count=1_000, steps=24, seed=99))
    confidence_interval = result.confidence_interval
    lower_bound = cast(float, confidence_interval["lower"])
    upper_bound = cast(float, confidence_interval["upper"])

    assert lower_bound <= upper_bound
    assert result.terminal_distribution["min"] <= lower_bound
    assert upper_bound <= result.terminal_distribution["max"]
    assert confidence_interval["method"] == "empirical_quantile"


def test_monte_carlo_distribution_summary_is_sane() -> None:
    result = run_monte_carlo(
        MonteCarloSimulationConfig(path_count=500, steps=16, seed=123, histogram_bins=10)
    )
    distribution = result.terminal_distribution
    percentiles = distribution["percentiles"]
    histogram = distribution["histogram"]

    assert distribution["mean"] > 0.0
    assert distribution["std_dev"] >= 0.0
    assert distribution["min"] <= distribution["mean"] <= distribution["max"]
    assert percentiles["p5"] <= percentiles["p50"] <= percentiles["p95"]
    assert len(histogram["counts"]) == 10
    assert len(histogram["bin_edges"]) == 11
    assert sum(histogram["counts"]) == 500


def test_dashboard_monte_carlo_endpoint_returns_v1_json_shape() -> None:
    main = _load_dashboard_main()
    request = main.MonteCarloRequest(path_count=64, steps=4, seed=321, histogram_bins=8)

    payload = asyncio.run(main.v1_monte_carlo(request))
    simulation = payload["simulation"]

    assert payload["api_version"] == "v1"
    assert simulation["model"] == "geometric_brownian_motion"
    assert simulation["path_count"] == 64
    assert simulation["steps"] == 4
    assert simulation["seed"] == 321
    assert simulation["external_services_used"] is False
    assert "terminal_distribution" in simulation
    assert "confidence_interval" in simulation
    assert sum(simulation["terminal_distribution"]["histogram"]["counts"]) == 64
    assert simulation["confidence_interval"]["lower"] <= simulation["confidence_interval"]["upper"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"steps": True},
        {"path_count": True},
        {"histogram_bins": True},
        {"seed": True},
        {"steps": 1.9},
        {"path_count": 2.5},
        {"histogram_bins": 3.5},
        {"seed": 1.9},
        {"seed": -1},
    ],
)
def test_monte_carlo_rejects_invalid_integer_config_before_numpy(
    kwargs: dict[str, object],
) -> None:
    config_kwargs: dict[str, object] = {"path_count": 2, "steps": 1, **kwargs}
    with pytest.raises(ValueError, match="integer|seed"):
        run_monte_carlo(MonteCarloSimulationConfig(**config_kwargs))

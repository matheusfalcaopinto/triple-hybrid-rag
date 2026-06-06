from __future__ import annotations

import asyncio
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest

from triple_hybrid_rag.analytics.evt import EVTTailRiskConfig, fit_gpd, run_evt_tail_risk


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
    spec = importlib.util.spec_from_file_location("dashboard_evt_under_test", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _heavy_tail_samples() -> list[float]:
    return [
        4.0,
        4.5,
        5.0,
        5.5,
        6.0,
        6.5,
        7.0,
        8.0,
        9.5,
        11.0,
        14.0,
        18.0,
        24.0,
        32.0,
        45.0,
        63.0,
        90.0,
        130.0,
        190.0,
        280.0,
    ]


def test_gpd_method_of_moments_parameters_are_sane_for_heavy_tail() -> None:
    fit = fit_gpd([1.0, 2.0, 4.0, 8.0, 16.0, 32.0])

    assert fit.shape > 0.0
    assert fit.scale > 0.0
    assert fit.to_record()["distribution"] == "generalized_pareto"
    assert fit.quantile(0.95) > fit.quantile(0.5)


def test_tail_risk_reports_threshold_exceedance_metadata() -> None:
    result = run_evt_tail_risk(_heavy_tail_samples(), threshold=10.0, return_periods=[10.0, 100.0])
    record = result.to_record()

    assert record["model"] == "peaks_over_threshold_gpd"
    assert record["sample_count"] == 20
    assert record["threshold"] == 10.0
    assert record["exceedance_count"] == 11
    assert record["exceedance_rate"] == pytest.approx(0.55)
    assert result.exceedances[0] == pytest.approx(1.0)
    assert record["external_services_used"] is False


def test_tail_risk_computes_100_year_return_level_above_threshold() -> None:
    result = run_evt_tail_risk(_heavy_tail_samples(), threshold=10.0, return_periods=[100.0])
    return_levels = cast(dict[str, float], result.to_record()["return_levels"])

    assert "100" in return_levels
    assert return_levels["100"] > 10.0
    assert return_levels["100"] == pytest.approx(result.return_level(100.0))


def test_tail_risk_rejects_invalid_inputs_deterministically() -> None:
    with pytest.raises(ValueError, match="finite"):
        EVTTailRiskConfig(samples=[1.0, float("nan"), 3.0], threshold=1.0)

    with pytest.raises(ValueError, match="at least 3 values above threshold"):
        EVTTailRiskConfig(samples=[1.0, 2.0, 3.0], threshold=2.5)

    with pytest.raises(ValueError, match="return period"):
        run_evt_tail_risk([1.0, 2.0, 3.0, 4.0], threshold=0.5, return_periods=[0.0])


def test_dashboard_tail_risk_endpoint_returns_v1_json_shape() -> None:
    main = _load_dashboard_main()
    request = main.TailRiskRequest(
        samples=_heavy_tail_samples(),
        threshold=10.0,
        return_periods=[100.0],
    )

    payload = asyncio.run(main.v1_tail_risk(request))
    tail_risk = payload["tail_risk"]

    assert payload["api_version"] == "v1"
    assert tail_risk["model"] == "peaks_over_threshold_gpd"
    assert tail_risk["exceedance_count"] == 11
    assert tail_risk["return_levels"]["100"] > tail_risk["threshold"]
    assert tail_risk["external_services_used"] is False

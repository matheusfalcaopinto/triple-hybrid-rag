from __future__ import annotations

import asyncio
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest

from triple_hybrid_rag.analytics import (
    REGIME_NAMES,
    RegimeDetectionConfig,
    run_regime_detection,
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
    spec = importlib.util.spec_from_file_location("dashboard_hmm_under_test", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _three_regime_series() -> list[float]:
    return [
        100.0,
        103.0,
        106.0,
        109.0,
        111.0,
        110.0,
        109.0,
        108.0,
        107.0,
        94.0,
        82.0,
        70.0,
        58.0,
        60.0,
        63.0,
        66.0,
    ]


def test_regime_detection_classifies_time_series_into_three_named_states() -> None:
    result = run_regime_detection(_three_regime_series(), stay_probability=0.60)
    record = result.to_record()

    assert record["model"] == "deterministic_hmm_viterbi"
    assert record["regimes"] == list(REGIME_NAMES)
    assert set(result.states) == set(REGIME_NAMES)
    assert set(record["state_counts"]) == set(REGIME_NAMES)
    assert record["return_count"] == len(_three_regime_series()) - 1
    assert record["external_services_used"] is False


def test_regime_detection_is_deterministic_for_same_inputs() -> None:
    first = run_regime_detection(_three_regime_series(), stay_probability=0.60)
    second = run_regime_detection(_three_regime_series(), stay_probability=0.60)

    assert first.states == second.states
    assert first.to_record() == second.to_record()


def test_regime_detection_rejects_invalid_inputs_deterministically() -> None:
    with pytest.raises(ValueError, match="at least 4 observations"):
        RegimeDetectionConfig(series=[1.0, 2.0, 3.0])

    with pytest.raises(ValueError, match="finite"):
        RegimeDetectionConfig(series=[1.0, 2.0, float("nan"), 4.0])

    with pytest.raises(ValueError, match="stay_probability"):
        RegimeDetectionConfig(series=[1.0, 2.0, 3.0, 4.0], stay_probability=1.0)


def test_dashboard_regime_endpoint_returns_v1_json_shape() -> None:
    main = _load_dashboard_main()
    request = main.RegimeDetectionRequest(series=_three_regime_series(), stay_probability=0.60)

    payload = asyncio.run(main.v1_regime_detection(request))
    regime = payload["regime"]

    assert payload["api_version"] == "v1"
    assert regime["regimes"] == ["Bull", "Bear", "Crisis"]
    assert set(regime["states"]) == {"Bull", "Bear", "Crisis"}
    assert regime["current_regime"] in {"Bull", "Bear", "Crisis"}
    assert regime["external_services_used"] is False

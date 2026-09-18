from __future__ import annotations

import asyncio
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest

from triple_hybrid_rag.analytics import (
    InformationTheoryConfig,
    empirical_distribution,
    kl_divergence,
    mutual_information,
    run_information_metrics,
    shannon_entropy,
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
    spec = importlib.util.spec_from_file_location(
        "dashboard_information_theory_under_test", module_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_agent_disagreement_entropy_is_positive() -> None:
    result = run_information_metrics(["approve", "reject", "approve", "escalate"])
    record = result.to_record()

    assert record["model"] == "empirical_categorical_information_theory"
    assert record["sample_count"] == 4
    assert record["entropy"] > 0.0
    assert record["label_distribution"] == {"approve": 0.5, "escalate": 0.25, "reject": 0.25}
    assert record["external_services_used"] is False


def test_unanimous_agents_have_zero_entropy() -> None:
    result = run_information_metrics(["approve", "approve", "approve"])

    assert result.entropy == pytest.approx(0.0)
    assert result.to_record()["entropy"] == 0.0


def test_mutual_information_is_positive_for_dependent_labels() -> None:
    result = run_information_metrics(
        ["A", "A", "B", "B"],
        paired_observations=["x", "x", "y", "y"],
    )
    record = result.to_record()

    assert record["mutual_information"] == pytest.approx(1.0)
    assert record["mutual_information_units"] == "bits"
    assert record["paired_distribution"] == {"x": 0.5, "y": 0.5}


def test_kl_divergence_is_zero_for_matching_distributions_and_positive_for_shift() -> None:
    observed = empirical_distribution(["A", "A", "B", "B"])

    assert shannon_entropy(observed) == pytest.approx(1.0)
    assert kl_divergence(observed, {"A": 0.5, "B": 0.5}) == pytest.approx(0.0)
    assert kl_divergence(observed, {"A": 0.75, "B": 0.25}) > 0.0


def test_public_mutual_information_helper_matches_perfect_dependence() -> None:
    score = mutual_information(
        {"A": {"x": 0.5}, "B": {"y": 0.5}},
        {"A": 0.5, "B": 0.5},
        {"x": 0.5, "y": 0.5},
    )

    assert score == pytest.approx(1.0)


def test_information_theory_rejects_invalid_inputs_deterministically() -> None:
    with pytest.raises(ValueError, match="at least one observation"):
        InformationTheoryConfig(observations=[])

    with pytest.raises(ValueError, match="match observations length"):
        InformationTheoryConfig(observations=["A", "B"], paired_observations=["x"])

    with pytest.raises(ValueError, match="missing observed labels"):
        InformationTheoryConfig(observations=["A", "B"], reference_distribution={"A": 1.0})

    with pytest.raises(ValueError, match="greater than 0.0"):
        kl_divergence({"A": 1.0}, {"A": 0.0})


def test_dashboard_info_metrics_endpoint_returns_v1_json_shape() -> None:
    main = _load_dashboard_main()
    request = main.InformationTheoryRequest(
        observations=["approve", "reject", "approve", "escalate"],
        paired_observations=["high", "low", "high", "medium"],
        reference_distribution={"approve": 0.34, "reject": 0.33, "escalate": 0.33},
    )

    payload = asyncio.run(main.v1_information_metrics(request))
    info_metrics = payload["info_metrics"]

    assert payload["api_version"] == "v1"
    assert info_metrics["model"] == "empirical_categorical_information_theory"
    assert info_metrics["entropy"] > 0.0
    assert info_metrics["mutual_information"] > 0.0
    assert info_metrics["kl_divergence"] >= 0.0
    assert info_metrics["external_services_used"] is False

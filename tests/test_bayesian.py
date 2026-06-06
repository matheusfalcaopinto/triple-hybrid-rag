from __future__ import annotations

import asyncio
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest

from triple_hybrid_rag.analytics.bayesian import (
    BayesianNetwork,
    BayesianNode,
    counterfactual_distribution,
    run_causal_analysis,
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
    spec = importlib.util.spec_from_file_location("dashboard_bayesian_under_test", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _confounded_network() -> BayesianNetwork:
    return BayesianNetwork(
        (
            BayesianNode("Z", cpt={(): {"0": 0.6, "1": 0.4}}),
            BayesianNode(
                "X",
                parents=("Z",),
                cpt={
                    ("0",): {"0": 0.8, "1": 0.2},
                    ("1",): {"0": 0.2, "1": 0.8},
                },
            ),
            BayesianNode(
                "Y",
                parents=("X", "Z"),
                cpt={
                    ("0", "0"): {"0": 0.9, "1": 0.1},
                    ("1", "0"): {"0": 0.4, "1": 0.6},
                    ("0", "1"): {"0": 0.7, "1": 0.3},
                    ("1", "1"): {"0": 0.1, "1": 0.9},
                },
            ),
        )
    )


def _confounded_network_records() -> list[dict[str, Any]]:
    return [node.to_record() for node in _confounded_network().nodes]


def test_do_intervention_uses_graph_surgery_not_observational_conditioning() -> None:
    network = _confounded_network()

    observational = network.infer_distribution("Y", evidence={"X": "1"})
    interventional = network.infer_distribution("Y", interventions={"X": "1"})

    assert observational.probabilities["1"] == pytest.approx(0.8181818182)
    assert interventional.probabilities["1"] == pytest.approx(0.72)
    assert interventional.probabilities["1"] < observational.probabilities["1"]


def test_counterfactual_keeps_non_intervened_evidence() -> None:
    network = _confounded_network()

    counterfactual = counterfactual_distribution(
        network,
        "Y",
        evidence={"Z": "1", "X": "0"},
        interventions={"X": "1"},
    )

    assert counterfactual.probabilities == {"0": pytest.approx(0.1), "1": pytest.approx(0.9)}
    assert counterfactual.evidence == {"Z": "1"}
    assert counterfactual.interventions == {"X": "1"}


def test_run_causal_analysis_returns_serializable_output() -> None:
    analysis = run_causal_analysis(
        _confounded_network(),
        "Y",
        evidence={"X": "1"},
        interventions={"X": "1"},
        treatment="X",
        outcome="Y",
        adjustment_set=("Z",),
    )
    record = analysis.to_record()

    assert record["observational"]["probabilities"]["1"] == pytest.approx(0.8181818182)
    assert record["interventional"]["probabilities"]["1"] == pytest.approx(0.72)
    assert record["counterfactual"]["probabilities"]["1"] == pytest.approx(0.72)
    assert record["backdoor"]["eligible"] is True
    assert record["external_services_used"] is False


def test_backdoor_helper_blocks_confounding_path_with_adjustment() -> None:
    network = _confounded_network()

    unadjusted = network.check_backdoor_criterion("X", "Y", ())
    adjusted = network.check_backdoor_criterion("X", "Y", ("Z",))

    assert unadjusted.eligible is False
    assert unadjusted.open_paths == (("X", "Z", "Y"),)
    assert unadjusted.reason == "open_backdoor_paths_remain"
    assert adjusted.eligible is True
    assert adjusted.blocked_paths == (("X", "Z", "Y"),)
    assert adjusted.reason == "all_backdoor_paths_blocked"


def test_network_record_parser_supports_named_parent_keys() -> None:
    network = BayesianNetwork.from_records(
        [
            {"name": "X", "states": ["0", "1"], "cpt": {"": {"0": 0.5, "1": 0.5}}},
            {
                "name": "Y",
                "states": ["0", "1"],
                "parents": ["X"],
                "cpt": {
                    "X=0": {"0": 0.9, "1": 0.1},
                    "X=1": {"0": 0.25, "1": 0.75},
                },
            },
        ]
    )

    result = network.infer_distribution("Y", interventions={"X": "1"})

    assert result.probabilities["1"] == pytest.approx(0.75)


def test_network_rejects_incomplete_cpt_rows() -> None:
    with pytest.raises(ValueError, match="missing"):
        BayesianNetwork(
            (
                BayesianNode("X", cpt={(): {"0": 0.5, "1": 0.5}}),
                BayesianNode(
                    "Y",
                    parents=("X",),
                    cpt={("0",): {"0": 0.9, "1": 0.1}},
                ),
            )
        )


def test_dashboard_causal_endpoint_returns_v1_json_shape() -> None:
    main = _load_dashboard_main()
    request = main.CausalAnalyticsRequest(
        nodes=_confounded_network_records(),
        query="Y",
        evidence={"X": "1"},
        interventions={"X": "1"},
        treatment="X",
        outcome="Y",
        adjustment_set=["Z"],
    )

    payload = asyncio.run(main.v1_causal_analytics(request))
    causal = payload["causal"]

    assert payload["api_version"] == "v1"
    assert causal["observational"]["probabilities"]["1"] == pytest.approx(0.8181818182)
    assert causal["interventional"]["probabilities"]["1"] == pytest.approx(0.72)
    assert causal["counterfactual"]["probabilities"]["1"] == pytest.approx(0.72)
    assert causal["backdoor"]["eligible"] is True
    assert causal["external_services_used"] is False

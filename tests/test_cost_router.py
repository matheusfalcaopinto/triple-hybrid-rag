"""Deterministic tests for 2-tier LLM cost routing."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

from triple_hybrid_rag.config import RAGConfig


def _load_cost_router_module() -> types.ModuleType:
    module_name = "triple_hybrid_rag.core.cost_router"
    module_path = Path(__file__).resolve().parents[1] / "src/triple_hybrid_rag/core/cost_router.py"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to load cost_router.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


cost_router = _load_cost_router_module()
CostRouter = cost_router.CostRouter
CostTier = cost_router.CostTier
LLMOperation = cost_router.LLMOperation


def _config(**overrides: object) -> RAGConfig:
    return RAGConfig(
        _env_file=None,
        rag_llm_cheap_model="cheap-local",
        rag_llm_expensive_model="expensive-reasoner",
        openai_model="baseline-model",
        **overrides,
    )


def test_default_operations_route_to_expected_cost_tiers() -> None:
    router = CostRouter(_config())

    cheap_operations = [
        LLMOperation.NER,
        LLMOperation.CLASSIFICATION,
        LLMOperation.CHUNKING,
    ]
    expensive_operations = [LLMOperation.REASONING, LLMOperation.SYNTHESIS]

    for operation in cheap_operations:
        route = router.route(operation)
        assert route.tier is CostTier.CHEAP
        assert route.model_id == "cheap-local"

    for operation in expensive_operations:
        route = router.route(operation)
        assert route.tier is CostTier.EXPENSIVE
        assert route.model_id == "expensive-reasoner"


def test_operation_tier_can_be_overridden_from_config_json() -> None:
    router = CostRouter(
        _config(rag_llm_cost_route_overrides='{"classification": "expensive"}')
    )

    route = router.route("classification")

    assert route.tier is CostTier.EXPENSIVE
    assert route.model_id == "expensive-reasoner"
    assert route.reason == "configured tier override"


def test_operation_model_can_be_overridden_with_dict_config() -> None:
    router = CostRouter(
        _config(rag_llm_cost_route_overrides='{"synthesis": {"model": "custom-synth"}}')
    )

    route = router.route("synthesis")

    assert route.tier is CostTier.EXPENSIVE
    assert route.model_id == "custom-synth"
    assert route.reason == "configured model override"


def test_cost_routing_disabled_uses_baseline_model() -> None:
    router = CostRouter(_config(rag_llm_cost_routing_enabled=False))

    route = router.route("ner")

    assert route.tier is CostTier.EXPENSIVE
    assert route.model_id == "baseline-model"
    assert route.reason == "cost routing disabled"


def test_unknown_operation_defaults_to_expensive_tier() -> None:
    router = CostRouter(_config())

    route = router.route("answer_verification")

    assert route.tier is CostTier.EXPENSIVE
    assert route.model_id == "expensive-reasoner"

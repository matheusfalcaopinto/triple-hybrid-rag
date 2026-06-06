"""Focused tests for deterministic query features and adaptive query routing."""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src" / "triple_hybrid_rag" / "retrieval"


def _load_module(module_name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {module_name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


query_features_module = _load_module(
    "triple_hybrid_rag.retrieval.query_features",
    SRC_ROOT / "query_features.py",
)
query_router_module = _load_module(
    "triple_hybrid_rag.retrieval.query_router",
    SRC_ROOT / "query_router.py",
)

extract_query_features = cast(
    Callable[[str], Any],
    query_features_module.extract_query_features,
)
IndexType = query_router_module.IndexType
QueryRouter = query_router_module.QueryRouter
RetrievalStrategy = query_router_module.RetrievalStrategy
RouterConfig = query_router_module.RouterConfig


def test_extract_query_features_counts_tokens_and_entity_density() -> None:
    features = extract_query_features("Users Orders Payments")

    assert features.token_count == 3
    assert features.entity_count == 3
    assert features.entity_density == pytest.approx(1.0)
    assert "entity_dense" in features.reasons


def test_extract_query_features_detects_exact_and_natural_language_queries() -> None:
    exact = extract_query_features('"ERR42"')
    natural = extract_query_features("Why do vector indexes improve conceptual retrieval quality?")

    assert exact.is_short_exact is True
    assert exact.is_natural_language is False
    assert natural.is_natural_language is True
    assert natural.conceptual_score >= 0.5
    assert "conceptual" in natural.reasons


def test_entity_dense_queries_route_toward_graph() -> None:
    decision = QueryRouter().route("Users Orders Payments")

    assert decision.strategy == RetrievalStrategy.GRAPH_HEAVY
    assert decision.primary_index == IndexType.GRAPH
    assert decision.graph_weight > decision.semantic_weight
    assert "entity_dense" in decision.reasoning


def test_short_exact_queries_route_toward_lexical() -> None:
    decision = QueryRouter().route("ERR42")

    assert decision.strategy == RetrievalStrategy.LEXICAL_HEAVY
    assert decision.primary_index == IndexType.BM25
    assert decision.lexical_weight > decision.semantic_weight
    assert "short_exact" in decision.reasoning


def test_natural_language_conceptual_queries_route_toward_semantic() -> None:
    decision = QueryRouter().route(
        "Why do vector indexes improve conceptual retrieval quality?"
    )

    assert decision.strategy == RetrievalStrategy.SEMANTIC_HEAVY
    assert decision.primary_index == IndexType.VECTOR
    assert decision.semantic_weight > decision.lexical_weight
    assert "conceptual" in decision.reasoning


def test_dynamic_features_can_be_disabled_to_preserve_baseline_routing() -> None:
    router = QueryRouter(config=RouterConfig(use_dynamic_features=False))

    decision = router.route("Users Orders Payments")

    assert decision.classification.features is None
    assert decision.strategy == RetrievalStrategy.HYBRID_BALANCED
    assert "Features:" not in decision.reasoning


def test_missing_target_index_falls_back_to_existing_strategy_rules() -> None:
    config = RouterConfig(available_indices=[IndexType.VECTOR, IndexType.BM25])
    router = QueryRouter(config=config)

    decision = router.route("Users Orders Payments")

    assert decision.strategy == RetrievalStrategy.HYBRID_BALANCED
    assert decision.primary_index in {IndexType.VECTOR, IndexType.BM25}
    assert decision.primary_index != IndexType.GRAPH


def test_router_disabled_still_returns_default_routing() -> None:
    router = QueryRouter(config=RouterConfig(enabled=False))

    decision = router.route("Users Orders Payments")

    assert decision.strategy == RetrievalStrategy.HYBRID_BALANCED
    assert decision.strategy_confidence == 1.0
    assert decision.reasoning == "Default routing (router disabled)"

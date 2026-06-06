# ruff: noqa: E402

from __future__ import annotations

import pytest

pytest.importorskip("openai")

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.core.query_planner import AdvancedQueryIntent, QueryPlanner


def test_discovery_query_has_bounded_graph_depth_and_candidates() -> None:
    planner = QueryPlanner(RAGConfig(rag_query_planner_enabled=False))

    plan = planner.plan_advanced(
        "Discover relationships between refunds, receipts, and approval workflows"
    )

    assert plan.intent == AdvancedQueryIntent.DISCOVERY
    assert plan.enabled_routes() == ["dense", "sparse", "graph"]
    graph = plan.routes["graph"]
    assert graph.enabled
    assert 0 < graph.max_depth <= 2
    assert 0 < graph.max_paths <= 25
    assert 0 < graph.candidate_cap <= 35
    assert 0 < graph.rerank_cap <= graph.candidate_cap
    assert 0 < graph.timeout_ms <= plan.max_latency_ms
    assert graph.cost_budget == 0.0
    assert plan.max_total_candidates <= 120
    assert plan.max_total_rerank <= 40
    assert plan.max_cost <= 0.05


def test_intent_taxonomy_routes_memory_and_multimodal_safely() -> None:
    planner = QueryPlanner(RAGConfig(rag_query_planner_enabled=False))

    memory_plan = planner.plan_advanced("What did I ask last time about refund approvals?")
    multimodal_plan = planner.plan_advanced("Find the table on page 3 showing refund rates")

    assert memory_plan.intent == AdvancedQueryIntent.MEMORY
    assert memory_plan.routes["memory"].enabled
    assert memory_plan.routes["web"].enabled is False
    assert multimodal_plan.intent == AdvancedQueryIntent.MULTIMODAL
    assert multimodal_plan.routes["graph"].max_depth <= 1
    assert multimodal_plan.routes["dense"].candidate_cap <= 50


def test_web_route_requires_explicit_safe_config() -> None:
    disabled = QueryPlanner(
        RAGConfig(rag_query_planner_enabled=False, rag_web_search_enabled=False)
    )
    enabled = QueryPlanner(RAGConfig(rag_query_planner_enabled=False, rag_web_search_enabled=True))

    assert (
        disabled.plan_advanced("Troubleshoot the latest API timeout error").routes["web"].enabled
        is False
    )
    web_route = enabled.plan_advanced("Troubleshoot the latest API timeout error").routes["web"]
    assert web_route.enabled
    assert web_route.candidate_cap <= 5
    assert web_route.timeout_ms <= 800
    assert web_route.cost_budget <= 0.01

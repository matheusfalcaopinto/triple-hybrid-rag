from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.core.query_planner import QueryPlanner
from triple_hybrid_rag.graph.backends import GraphBackendError, SQLGraphStoreAdapter
from triple_hybrid_rag.policy import RuntimeBudget, RuntimeBudgetEnforcer, RuntimeBudgetError
from triple_hybrid_rag.retrieval.service import CanonicalRetrievalService, RetrievalServiceRequest
from triple_hybrid_rag.web_search import FakeWebSearchProvider
from triple_hybrid_rag.workflows import (
    LocalDBWorkflowRunner,
    WorkflowJobState,
    WorkflowJobStore,
    default_cold_path_workflow_definition,
)


def test_graph_route_budget_enforced() -> None:
    config = RAGConfig(
        rag_query_planner_enabled=False,
        rag_runtime_max_graph_depth=1,
        rag_runtime_max_graph_paths=4,
        rag_runtime_max_candidates_per_route=8,
    )
    plan = QueryPlanner(config).plan_advanced("map relationships between products and incidents")

    graph_route = plan.routes["graph"]

    assert graph_route.enabled is True
    assert graph_route.max_depth == 1
    assert graph_route.max_paths == 4
    assert graph_route.candidate_cap == 8


@pytest.mark.asyncio
async def test_retrieval_candidate_and_rerank_budgets_degrade_trace() -> None:
    calls: dict[str, int] = {"lexical_top_k": 0, "semantic_top_k": 0}
    config = RAGConfig(
        rag_query_planner_enabled=False,
        rag_graph_enabled=False,
        rag_rerank_enabled=False,
        rag_safety_threshold=0.0,
        rag_runtime_max_candidates_per_route=3,
        rag_runtime_max_rerank_candidates=4,
        rag_runtime_max_total_candidates=6,
    )

    async def lexical_search(query: str, *, top_k: int) -> list[dict[str, Any]]:
        calls["lexical_top_k"] = top_k
        return _fake_candidates("lexical", top_k)

    async def semantic_search(query: str, *, top_k: int) -> list[dict[str, Any]]:
        calls["semantic_top_k"] = top_k
        return _fake_candidates("semantic", top_k)

    service = CanonicalRetrievalService(
        config=config,
        lexical_search_fn=lexical_search,
        semantic_search_fn=semantic_search,
    )

    result = await service.retrieve(
        RetrievalServiceRequest(query="compare refund policy tradeoffs")
    )
    budget_trace = result.metadata["trace"]["route_policy"]["runtime_budget"]

    assert calls == {"lexical_top_k": 3, "semantic_top_k": 3}
    assert budget_trace["degraded"] is True
    assert budget_trace["effective"]["rerank_candidates"] <= 4


@pytest.mark.asyncio
async def test_web_provider_budget_caps_results_and_timeout() -> None:
    provider = FakeWebSearchProvider(
        result_cap=10,
        runtime_budget=RuntimeBudget(max_web_results=2, provider_timeout_ms=250),
    )

    results = await provider.search("fresh incident", tenant_id="tenant-a", top_k=9)

    assert len(results) == 2
    assert provider.result_cap == 2


def test_provider_and_cost_budget_degradation_is_typed() -> None:
    config = RAGConfig(
        rag_query_planner_enabled=False,
        rag_web_search_enabled=True,
        rag_runtime_provider_timeout_ms=250,
        rag_runtime_max_estimated_cost=0.005,
        rag_runtime_max_web_results=2,
    )
    plan = QueryPlanner(config).plan_advanced("debug failing search with graph relationships")
    decision = RuntimeBudgetEnforcer(RuntimeBudget.from_config(config)).evaluate_plan(plan)

    assert decision.allowed is True
    assert decision.effective["provider_timeout_ms"] <= 250
    assert decision.effective["estimated_cost"] <= 0.005
    assert decision.effective["web_results"] <= 2


def test_agent_step_budget_rejects_over_budget_execution() -> None:
    enforcer = RuntimeBudgetEnforcer(RuntimeBudget(max_agent_steps=2))

    with pytest.raises(RuntimeBudgetError) as exc_info:
        enforcer.assert_agent_steps(3)

    assert exc_info.value.reason == "agent_steps_exceeded"


@pytest.mark.asyncio
async def test_graph_backend_rejects_unbounded_depth_and_paths() -> None:
    adapter = SQLGraphStoreAdapter(_UnusedPool(), max_depth_cap=1, max_path_cap=2)

    with pytest.raises(GraphBackendError):
        await adapter.find_paths(
            "11111111-1111-1111-1111-111111111111",
            "22222222-2222-2222-2222-222222222222",
            tenant_id="tenant-a",
            max_depth=2,
            limit=1,
        )
    with pytest.raises(GraphBackendError):
        await adapter.find_paths(
            "11111111-1111-1111-1111-111111111111",
            "22222222-2222-2222-2222-222222222222",
            tenant_id="tenant-a",
            max_depth=1,
            limit=3,
        )


@pytest.mark.asyncio
async def test_workflow_concurrency_budget_serializes_local_runner() -> None:
    store = InMemoryWorkflowStore()
    runner = LocalDBWorkflowRunner(
        job_store=store,
        definitions=[default_cold_path_workflow_definition()],
        runtime_budget=RuntimeBudget(max_workflow_concurrency=1),
    )
    running = 0
    max_running = 0

    async def handler(state: WorkflowJobState, step: str) -> Mapping[str, Any] | None:
        nonlocal running, max_running
        if step != "parse":
            return None
        running += 1
        max_running = max(max_running, running)
        await asyncio.sleep(0.01)
        running -= 1
        return {"step": step}

    results = await asyncio.gather(
        runner.run_workflow(
            "cold_path", {}, tenant_id="tenant-a", job_id="job-1", handlers={"parse": handler}
        ),
        runner.run_workflow(
            "cold_path", {}, tenant_id="tenant-a", job_id="job-2", handlers={"parse": handler}
        ),
    )

    assert [result.success for result in results] == [True, True]
    assert max_running == 1


def _fake_candidates(prefix: str, count: int) -> list[dict[str, Any]]:
    return [
        {
            "id": f"{prefix}-{index}",
            "text": f"{prefix} candidate {index}",
            "score": 1.0 / (index + 1),
        }
        for index in range(count)
    ]


class _UnusedPool:
    def acquire(self) -> Any:
        raise AssertionError("graph budget failure should happen before DB acquire")


class InMemoryWorkflowStore(WorkflowJobStore):
    def __init__(self) -> None:
        self.states: dict[str, WorkflowJobState] = {}

    async def get(self, job_id: str) -> WorkflowJobState | None:
        return self.states.get(job_id)

    async def save(self, state: WorkflowJobState) -> None:
        self.states[state.job_id] = state

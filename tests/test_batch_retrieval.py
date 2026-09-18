# ruff: noqa: E402,I001

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from typing import Any, cast
from uuid import UUID, uuid4

import pytest


def _install_optional_dependency_stubs() -> None:
    if "openai" not in sys.modules:
        fake_openai = ModuleType("openai")
        fake_openai_any = cast(Any, fake_openai)
        fake_openai_any.APIStatusError = Exception
        fake_openai_any.AsyncOpenAI = object
        sys.modules["openai"] = fake_openai
    if "tenacity" not in sys.modules:
        fake_tenacity = ModuleType("tenacity")
        fake_tenacity_any = cast(Any, fake_tenacity)
        fake_tenacity_any.retry = lambda *_args, **_kwargs: (lambda fn: fn)
        fake_tenacity_any.stop_after_attempt = lambda *_args, **_kwargs: None
        fake_tenacity_any.wait_exponential = lambda *_args, **_kwargs: None
        sys.modules["tenacity"] = fake_tenacity


_install_optional_dependency_stubs()

from triple_hybrid_rag.capabilities import CAPABILITY_REGISTRY, CapabilityLifecycle
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.evaluation.harness import (
    run_feature_eval,
)
from triple_hybrid_rag.retrieval.batch import (
    BatchRetrievalConfig,
    BatchRetrievalPlanner,
    EmbeddingReuseCache,
)
from triple_hybrid_rag.retrieval.service import CanonicalRetrievalService, RetrievalServiceRequest
from triple_hybrid_rag.types import Modality, QueryPlan, SearchChannel, SearchResult


def _result(
    text: str,
    *,
    chunk_id: UUID | None = None,
    parent_id: UUID | None = None,
    document_id: UUID | None = None,
    score: float = 0.9,
) -> SearchResult:
    result = SearchResult(
        chunk_id=chunk_id or uuid4(),
        parent_id=parent_id or uuid4(),
        document_id=document_id or uuid4(),
        text=text,
        page=1,
        modality=Modality.TEXT,
        source_channel=SearchChannel.SEMANTIC,
    )
    result.semantic_score = score
    result.rrf_score = score
    result.final_score = score
    return result


def test_batch_retrieval_planner_coalesces_similar_queries_conservatively() -> None:
    planner = BatchRetrievalPlanner(
        BatchRetrievalConfig(coalesce_window_ms=25),
        clock_ms=lambda: 1234.0,
    )

    plan = planner.plan(
        [
            "refund approval policy",
            "refund approval policy steps",
            "security approval process",
        ]
    )

    assert plan.enabled is True
    assert plan.submitted_at_ms == 1234.0
    assert len(plan.groups) == 2
    assert plan.groups[0].queries == ("refund approval policy", "refund approval policy steps")
    assert plan.groups[1].queries == ("security approval process",)
    assert plan.coalesced_count == 1


def test_disabled_batch_retrieval_plan_keeps_one_query_per_group() -> None:
    planner = BatchRetrievalPlanner(BatchRetrievalConfig(coalesce_window_ms=0))

    plan = planner.plan(["refund approval policy", "refund approval policy steps"])

    assert plan.enabled is False
    assert [group.queries for group in plan.groups] == [
        ("refund approval policy",),
        ("refund approval policy steps",),
    ]


@pytest.mark.asyncio
async def test_batch_retrieval_reuses_embeddings_for_coalesced_queries() -> None:
    calls: list[str] = []
    planner = BatchRetrievalPlanner(
        BatchRetrievalConfig(coalesce_window_ms=10),
        embedding_cache=EmbeddingReuseCache(),
    )

    async def embed(query: str) -> list[float]:
        calls.append(query)
        return [float(len(query))]

    first_plan = planner.plan(["refund approval policy", "refund approval policy steps"])
    second_plan = planner.plan(["refund approval policy", "refund approval policy extra"])

    first_embeddings = await planner.embed_representatives(first_plan, embed)
    second_embeddings = await planner.embed_representatives(second_plan, embed)

    assert calls == ["refund approval policy"]
    assert first_embeddings["refund approval policy"] == second_embeddings["refund approval policy"]
    assert len(planner.embedding_cache) == 1


def test_batch_retrieval_deduplicates_by_stable_ids_then_text_hash() -> None:
    parent_id = uuid4()
    document_id = uuid4()
    planner = BatchRetrievalPlanner(BatchRetrievalConfig(coalesce_window_ms=10))
    results = [
        _result("same parent first", parent_id=parent_id),
        _result("same parent second", parent_id=parent_id),
        _result("same document first", document_id=document_id),
        _result("same document second", document_id=document_id),
        _result("same text fallback"),
        _result("same text fallback"),
    ]

    deduped = planner.deduplicate_results(results)

    assert [item.text for item in deduped] == [
        "same parent first",
        "same document first",
        "same text fallback",
    ]


@pytest.mark.asyncio
async def test_canonical_retrieval_service_retrieve_batch_coalesces_and_deduplicates() -> None:
    calls: list[str] = []
    parent_id = uuid4()

    async def semantic_search(query: str, top_k: int = 10) -> list[SearchResult]:
        calls.append(query)
        return [
            _result(f"primary {query}", parent_id=parent_id, score=0.9),
            _result(f"duplicate {query}", parent_id=parent_id, score=0.8),
        ][:top_k]

    service = CanonicalRetrievalService(
        config=RAGConfig(
            _env_file=None,
            rag_lexical_enabled=False,
            rag_semantic_enabled=True,
            rag_graph_enabled=False,
            rag_rerank_enabled=False,
            rag_denoise_enabled=False,
            rag_safety_threshold=0.0,
            rag_hyde_enabled=False,
            rag_query_expansion_enabled=False,
            rag_diversity_enabled=False,
            rag_context_compression_enabled=False,
            rag_batch_coalesce_window_ms=10,
            rag_runtime_max_total_candidates=10,
            rag_runtime_max_candidates_per_route=10,
            rag_runtime_max_rerank_candidates=10,
            rag_final_top_k=2,
        ),
        query_planner=cast(Any, _Planner()),
        fusion=cast(Any, _Fusion()),
        semantic_search_fn=semantic_search,
    )

    results = await service.retrieve_batch(
        [
            RetrievalServiceRequest(query="refund approval policy", top_k=2),
            RetrievalServiceRequest(query="refund approval policy steps", top_k=2),
            RetrievalServiceRequest(query="security approval process", top_k=2),
        ]
    )

    assert calls == ["refund approval policy", "security approval process"]
    assert [result.query for result in results] == [
        "refund approval policy",
        "refund approval policy steps",
        "security approval process",
    ]
    assert [len(result.results) for result in results] == [1, 1, 1]
    batch_status = results[1].metadata["batch_retrieval"]
    assert batch_status["enabled"] is True
    assert batch_status["representative_query"] == "refund approval policy"


@pytest.mark.asyncio
async def test_batch_retrieval_does_not_coalesce_across_tenant_or_collection() -> None:
    calls: list[str] = []

    async def semantic_search(query: str, top_k: int = 10) -> list[SearchResult]:
        calls.append(query)
        return [_result(f"primary {query}", score=0.9)][:top_k]

    service = CanonicalRetrievalService(
        config=RAGConfig(
            _env_file=None,
            rag_lexical_enabled=False,
            rag_semantic_enabled=True,
            rag_graph_enabled=False,
            rag_rerank_enabled=False,
            rag_denoise_enabled=False,
            rag_safety_threshold=0.0,
            rag_hyde_enabled=False,
            rag_query_expansion_enabled=False,
            rag_diversity_enabled=False,
            rag_context_compression_enabled=False,
            rag_batch_coalesce_window_ms=10,
            rag_runtime_max_total_candidates=10,
            rag_runtime_max_candidates_per_route=10,
            rag_runtime_max_rerank_candidates=10,
            rag_final_top_k=2,
        ),
        query_planner=cast(Any, _Planner()),
        fusion=cast(Any, _Fusion()),
        semantic_search_fn=semantic_search,
    )

    results = await service.retrieve_batch(
        [
            RetrievalServiceRequest(
                query="refund approval policy",
                tenant_id="tenant-a",
                collection="policies",
                top_k=2,
            ),
            RetrievalServiceRequest(
                query="refund approval policy steps",
                tenant_id="tenant-b",
                collection="policies",
                top_k=2,
            ),
            RetrievalServiceRequest(
                query="refund approval policy extra",
                tenant_id="tenant-a",
                collection="legal",
                top_k=2,
            ),
        ]
    )

    assert calls == [
        "refund approval policy",
        "refund approval policy steps",
        "refund approval policy extra",
    ]
    assert [result.metadata["batch_retrieval"]["coalesced_count"] for result in results] == [
        0,
        0,
        0,
    ]


def test_config_and_capability_metadata_promote_batch_retrieval() -> None:
    config = RAGConfig(_env_file=None, rag_batch_coalesce_window_ms=250)
    capability = CAPABILITY_REGISTRY["batch_retrieval"]

    assert config.rag_batch_coalesce_window_ms == 250
    assert capability.lifecycle_state == CapabilityLifecycle.PRODUCTION_READY
    assert capability.rollback_state == CapabilityLifecycle.IMPLEMENTED_DISABLED
    assert capability.requires_eval_gate is True
    assert capability.metadata is not None
    assert capability.metadata["ledger_feature_id"] == "18"
    assert capability.metadata["safe_default"] == "disabled_zero_ms_coalesce_window"
    assert capability.metadata["eval_gate_evidence_status"] == "passing"
    assert (
        capability.metadata["evidence_file"] == ".sisyphus/evidence/task-7.11-batch-retrieval.txt"
    )


def test_invalid_batch_coalesce_window_fails_validation() -> None:
    with pytest.raises(ValueError, match="greater than or equal to 0"):
        RAGConfig(_env_file=None, rag_batch_coalesce_window_ms=-1)


def test_run_feature_eval_requires_explicit_batch_runtime_context() -> None:
    with pytest.raises(ValueError, match="explicit runtime_context"):
        run_feature_eval("batch_retrieval", {"rag_batch_coalesce_window_ms": 25})


class _Planner:
    async def plan(self, query: str) -> QueryPlan:
        return QueryPlan(
            original_query=query,
            keywords=query.split(),
            semantic_query_text=query,
            semantic_top_k=10,
            lexical_top_k=0,
            graph_top_k=0,
            weights={"semantic": 1.0, "lexical": 0.0, "graph": 0.0},
        )

    def plan_advanced(self, _query: str) -> SimpleNamespace:
        routes = {
            "dense": SimpleNamespace(enabled=True, candidate_cap=10),
            "sparse": SimpleNamespace(enabled=False, candidate_cap=0),
            "graph": SimpleNamespace(enabled=False, candidate_cap=0),
        }
        return SimpleNamespace(routes=routes, to_dict=lambda: {"routes": {}})


class _Fusion:
    def fuse(
        self, *, semantic_results: list[SearchResult], top_k: int, **_kwargs: Any
    ) -> list[SearchResult]:
        return semantic_results[:top_k]

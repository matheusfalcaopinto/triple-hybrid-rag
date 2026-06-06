# ruff: noqa: E402,I001

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from typing import Any, cast
from uuid import uuid4

import pytest

from triple_hybrid_rag.capabilities import CAPABILITY_REGISTRY, CapabilityLifecycle
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.evaluation.harness import latest_gate_status, published_eval_gates, run_feature_eval
from triple_hybrid_rag.retrieval.diversity import DiversityConfig, DiversityOptimizer, DiversityResult
from triple_hybrid_rag.types import Modality, QueryPlan, SearchChannel, SearchResult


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

from triple_hybrid_rag.retrieval.service import CanonicalRetrievalService, RetrievalServiceRequest


def _result(
    text: str,
    *,
    document_id: Any | None = None,
    score: float = 0.8,
) -> SearchResult:
    result = SearchResult(
        chunk_id=uuid4(),
        parent_id=uuid4(),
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


def test_mmr_uses_configured_lambda_tradeoff() -> None:
    doc_a = uuid4()
    candidates = [
        _result("alpha alpha alpha policy", document_id=doc_a, score=1.0),
        _result("alpha alpha alpha refund", score=0.95),
        _result("zebra quantum orchard", score=0.6),
    ]

    relevance_first = DiversityOptimizer(
        DiversityConfig(method="mmr", mmr_lambda=0.95, max_per_document=10)
    ).optimize(candidates, query="alpha", top_k=2)
    diversity_first = DiversityOptimizer(
        DiversityConfig(method="mmr", mmr_lambda=0.05, max_per_document=10)
    ).optimize(candidates, query="alpha", top_k=2)

    assert relevance_first.results == candidates[:2]
    assert diversity_first.results[0] == candidates[0]
    assert diversity_first.results[1] == candidates[2]
    assert diversity_first.metadata["method"] == "mmr"


def test_dpp_selects_textually_diverse_results_without_external_embeddings() -> None:
    candidates = [
        _result("alpha alpha alpha", score=1.0),
        _result("alpha alpha alpha", score=0.95),
        _result("bravo charlie delta", score=0.9),
        _result("echo foxtrot golf", score=0.85),
    ]

    result = DiversityOptimizer(DiversityConfig(method="dpp")).optimize(
        candidates,
        query="alpha",
        top_k=3,
    )

    assert len(result.results) == 3
    assert candidates[0] in result.results
    assert candidates[2] in result.results
    assert candidates[3] in result.results
    assert result.metadata["method"] == "dpp"


def test_source_diversity_caps_single_document_concentration() -> None:
    crowded_doc = uuid4()
    candidates = [
        _result(f"crowded {index}", document_id=crowded_doc, score=1.0 - index * 0.01)
        for index in range(4)
    ]
    candidates.extend([_result("fresh source", score=0.7), _result("another source", score=0.6)])

    result = DiversityOptimizer(
        DiversityConfig(method="source", max_per_document=2, max_per_page=10)
    ).optimize(candidates, query="crowded", top_k=5)

    crowded_count = sum(1 for item in result.results if item.document_id == crowded_doc)

    assert crowded_count == 2
    assert len(result.results) == 4
    assert result.metadata["method"] == "source"


@pytest.mark.asyncio
async def test_canonical_retrieval_service_applies_configured_diversity_method() -> None:
    crowded_doc = uuid4()
    candidates = [
        _result(f"same source {index}", document_id=crowded_doc, score=1.0 - index * 0.01)
        for index in range(4)
    ]
    candidates.append(_result("separate source", score=0.7))

    async def semantic_search(_query: str, top_k: int = 10) -> list[SearchResult]:
        return candidates[:top_k]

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
            rag_diversity_enabled=True,
            rag_diversity_method="source",
            rag_diversity_max_per_document=2,
            rag_diversity_max_per_page=10,
            rag_runtime_max_total_candidates=10,
            rag_runtime_max_candidates_per_route=10,
            rag_runtime_max_rerank_candidates=10,
            rag_final_top_k=5,
        ),
        query_planner=cast(Any, _Planner()),
        fusion=cast(Any, _Fusion()),
        diversity_optimizer=cast(Any, _RecordingDiversityOptimizer("source")),
        semantic_search_fn=semantic_search,
    )

    result = await service.retrieve(RetrievalServiceRequest(query="source diversity", top_k=5))

    diversity_status = result.metadata["trace"]["enhancement_status"]["diversity_optimization"]

    assert sum(1 for item in result.results if item.document_id == crowded_doc) <= 2
    assert diversity_status["enabled"] is True
    assert diversity_status["method"] == "source"
    assert "diversity" in result.metadata["trace"]["stages"]


def test_config_and_capability_metadata_promote_diversity_optimization() -> None:
    config = RAGConfig(_env_file=None, rag_diversity_method="DPP", rag_diversity_lambda=0.25)
    capability = CAPABILITY_REGISTRY["diversity_optimization"]

    assert config.rag_diversity_method == "dpp"
    assert DiversityConfig.from_rag_config(config).mmr_lambda == 0.25
    assert capability.lifecycle_state == CapabilityLifecycle.PRODUCTION_READY
    assert capability.rollback_state == CapabilityLifecycle.IMPLEMENTED_DISABLED
    assert capability.metadata is not None
    assert capability.metadata["ledger_feature_id"] == "16"
    assert capability.metadata["safe_default"] == "enabled_local_deterministic_mmr"
    assert capability.metadata["eval_gate_evidence_status"] == "passing"
    assert capability.metadata["evidence_file"] == ".sisyphus/evidence/task-7.9-diversity-optimization.txt"


def test_run_feature_eval_publishes_diversity_gate() -> None:
    metrics = run_feature_eval(
        "diversity_optimization",
        {"rag_diversity_enabled": True, "rag_diversity_method": "mmr"},
    )

    assert metrics["pass"] is True
    assert latest_gate_status(published_eval_gates())["eval.diversity_optimization.retrieval_quality"] == "passing"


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
    def fuse(self, *, semantic_results: list[SearchResult], top_k: int, **_kwargs: Any) -> list[SearchResult]:
        return semantic_results[:top_k]


class _RecordingDiversityOptimizer:
    def __init__(self, method: str) -> None:
        self.method = method

    def optimize(
        self,
        results: list[SearchResult],
        query: str | None = None,
        top_k: int = 10,
        embeddings: list[list[float]] | None = None,
    ) -> DiversityResult:
        del query, embeddings
        crowded_seen: set[str] = set()
        selected: list[SearchResult] = []
        for result in results:
            doc_key = str(result.document_id)
            if doc_key in crowded_seen:
                continue
            crowded_seen.add(doc_key)
            selected.append(result)
        return DiversityResult(
            results=selected[:top_k],
            removed_count=max(0, len(results) - len(selected)),
            diversity_score=1.0,
            metadata={"method": self.method},
        )

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from uuid import UUID, uuid4

import pytest

import triple_hybrid_rag
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.retrieval.service import CanonicalRetrievalService, RetrievalServiceRequest
from triple_hybrid_rag.types import Modality, QueryPlan, SearchChannel, SearchResult


def _assert_expected_package_root() -> None:
    expected = os.environ.get("THR_EXPECT_PACKAGE_ROOT")
    if not expected:
        return
    imported = Path(triple_hybrid_rag.__file__).resolve()
    root = Path(expected).resolve()
    assert imported.is_relative_to(root), f"imported {imported}, expected under {root}"


_assert_expected_package_root()


def _runtime_config(**overrides: Any) -> RAGConfig:
    values: dict[str, Any] = {
        "_env_file": None,
        "rag_lexical_enabled": False,
        "rag_semantic_enabled": True,
        "rag_graph_enabled": False,
        "rag_rerank_enabled": False,
        "rag_denoise_enabled": False,
        "rag_safety_threshold": 0.0,
        "rag_hyde_enabled": False,
        "rag_query_expansion_enabled": False,
        "rag_diversity_enabled": False,
        "rag_context_compression_enabled": False,
        "rag_batch_coalesce_window_ms": 0,
        "rag_runtime_max_total_candidates": 10,
        "rag_runtime_max_candidates_per_route": 10,
        "rag_runtime_max_rerank_candidates": 10,
        "rag_final_top_k": 2,
    }
    values.update(overrides)
    return RAGConfig(**values)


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


class _FailingReranker:
    async def rerank(
        self, query: str, documents: list[str], *, raise_on_error: bool = False
    ) -> list[float]:
        assert raise_on_error is True
        raise RuntimeError(f"reranker unavailable for {query}: {len(documents)} docs")


@pytest.mark.asyncio
async def test_reranker_provider_failure_propagates_when_enabled() -> None:
    async def semantic_search(query: str, top_k: int = 10) -> list[SearchResult]:
        return [_result(f"primary {query}", score=0.9)][:top_k]

    service = CanonicalRetrievalService(
        config=_runtime_config(rag_rerank_enabled=True),
        query_planner=cast(Any, _Planner()),
        fusion=cast(Any, _Fusion()),
        reranker=cast(Any, _FailingReranker()),
        semantic_search_fn=semantic_search,
    )

    with pytest.raises(RuntimeError, match="reranker unavailable"):
        await service.retrieve(RetrievalServiceRequest(query="refund approval policy", top_k=1))


@pytest.mark.asyncio
async def test_batch_coalescing_keeps_explain_requests_isolated() -> None:
    calls: list[str] = []

    async def semantic_search(query: str, top_k: int = 10) -> list[SearchResult]:
        calls.append(query)
        return [_result(f"primary {query}", score=0.9)][:top_k]

    service = CanonicalRetrievalService(
        config=_runtime_config(rag_batch_coalesce_window_ms=10),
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
                top_k=1,
                explain=False,
            ),
            RetrievalServiceRequest(
                query="refund approval policy steps",
                tenant_id="tenant-a",
                collection="policies",
                top_k=1,
                explain=True,
            ),
        ]
    )

    assert calls == ["refund approval policy", "refund approval policy steps"]
    assert "evidence" not in results[0].metadata
    assert results[1].metadata["evidence"]
    assert results[1].metadata["verification_status"] in {"passed", "citations_ready"}

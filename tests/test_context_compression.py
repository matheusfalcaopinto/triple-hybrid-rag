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
from triple_hybrid_rag.retrieval.context_compression import (
    CompressionConfig,
    CompressionStrategy,
    ContextCompressor,
)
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


def _long_policy_text(topic: str) -> str:
    relevant = f"The {topic} policy requires itemized evidence and manager approval. "
    irrelevant = "Background operational notes describe unrelated warehouse staffing details. "
    return relevant * 12 + irrelevant * 18


def _result(text: str, score: float = 0.9) -> SearchResult:
    result = SearchResult(
        chunk_id=uuid4(),
        parent_id=uuid4(),
        document_id=uuid4(),
        text=text,
        page=1,
        modality=Modality.TEXT,
        source_channel=SearchChannel.SEMANTIC,
    )
    result.semantic_score = score
    result.rrf_score = score
    result.final_score = score
    return result


def test_extractive_within_budget() -> None:
    compressor = ContextCompressor(
        CompressionConfig(
            strategy=CompressionStrategy.EXTRACTIVE,
            max_tokens=30,
            sentences_per_chunk=2,
            enable_cache=False,
        )
    )

    result = compressor.compress(_long_policy_text("refund"), "refund policy", max_tokens=30)

    assert result.strategy_used == CompressionStrategy.EXTRACTIVE
    assert result.compressed_tokens <= 30
    assert result.compressed_tokens < result.original_tokens
    assert "refund" in result.compressed_context.lower()


def test_truncate_handles_single_oversized_sentence_without_network() -> None:
    compressor = ContextCompressor(
        CompressionConfig(strategy=CompressionStrategy.TRUNCATE, max_tokens=8, enable_cache=False)
    )
    text = "oversized " * 80

    result = compressor.compress(text, "oversized", max_tokens=8)

    assert result.strategy_used == CompressionStrategy.TRUNCATE
    assert 0 < result.compressed_tokens <= 8
    assert len(result.compressed_context) < len(text)


def test_abstractive_without_provider_falls_back_to_extractive() -> None:
    compressor = ContextCompressor(
        CompressionConfig(strategy=CompressionStrategy.ABSTRACTIVE, max_tokens=24, enable_cache=False)
    )

    result = compressor.compress(_long_policy_text("refund"), "refund policy", max_tokens=24)

    assert result.strategy_used == CompressionStrategy.EXTRACTIVE
    assert result.compressed_tokens <= 24


@pytest.mark.asyncio
async def test_canonical_retrieval_service_compresses_packed_context_with_budget() -> None:
    candidates = [_result(_long_policy_text("refund")), _result(_long_policy_text("approval"), 0.8)]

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
            rag_diversity_enabled=False,
            rag_context_compression_enabled=True,
            rag_context_compression_method="extractive",
            rag_context_compression_max_tokens=36,
            rag_runtime_max_total_candidates=10,
            rag_runtime_max_candidates_per_route=10,
            rag_runtime_max_rerank_candidates=10,
            rag_final_top_k=2,
        ),
        query_planner=cast(Any, _Planner()),
        fusion=cast(Any, _Fusion()),
        semantic_search_fn=semantic_search,
    )

    result = await service.retrieve(RetrievalServiceRequest(query="refund policy", top_k=2))
    status = result.metadata["trace"]["enhancement_status"]["context_compression"]

    assert status["enabled"] is True
    assert status["method"] == "extractive"
    assert status["compressed_tokens"] <= 36
    assert status["compressed_count"] >= 1
    assert "context_compression" in result.metadata["trace"]["stages"]
    assert all("context_compression" in item.metadata for item in result.results)


@pytest.mark.asyncio
async def test_disabled_context_compression_preserves_packed_context_order_and_text() -> None:
    original_texts = [_long_policy_text("refund"), _long_policy_text("approval")]
    candidates = [_result(original_texts[0]), _result(original_texts[1], 0.8)]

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
            rag_diversity_enabled=False,
            rag_context_compression_enabled=False,
            rag_context_compression_max_tokens=20,
            rag_runtime_max_total_candidates=10,
            rag_runtime_max_candidates_per_route=10,
            rag_runtime_max_rerank_candidates=10,
            rag_final_top_k=2,
        ),
        query_planner=cast(Any, _Planner()),
        fusion=cast(Any, _Fusion()),
        semantic_search_fn=semantic_search,
    )

    result = await service.retrieve(RetrievalServiceRequest(query="refund policy", top_k=2))
    status = result.metadata["trace"]["enhancement_status"]["context_compression"]

    assert result.results
    assert [item.text for item in result.results] == original_texts[: len(result.results)]
    assert status["enabled"] is False
    assert status["reason"] == "flag_disabled"


def test_config_and_capability_metadata_promote_context_compression() -> None:
    config = RAGConfig(
        _env_file=None,
        rag_context_compression_method="TrUnCaTe",
        rag_context_compression_max_tokens=128,
    )
    capability = CAPABILITY_REGISTRY["context_compression"]

    assert config.rag_context_compression_method == "truncate"
    assert capability.lifecycle_state == CapabilityLifecycle.PRODUCTION_READY
    assert capability.rollback_state == CapabilityLifecycle.IMPLEMENTED_DISABLED
    assert capability.metadata is not None
    assert capability.metadata["ledger_feature_id"] == "17"
    assert capability.metadata["safe_default"] == "disabled_local_deterministic_extract_or_truncate"
    assert capability.metadata["eval_gate_evidence_status"] == "passing"
    assert capability.metadata["evidence_file"] == ".sisyphus/evidence/task-7.10-context-compression.txt"


def test_invalid_context_compression_method_fails_validation() -> None:
    with pytest.raises(ValueError, match="extractive.*abstractive.*truncate"):
        RAGConfig(_env_file=None, rag_context_compression_method="hybrid")


def test_run_feature_eval_publishes_context_compression_gate() -> None:
    metrics = run_feature_eval(
        "context_compression",
        {"rag_context_compression_enabled": True, "rag_context_compression_method": "truncate"},
    )

    assert metrics["pass"] is True
    assert latest_gate_status(published_eval_gates())["eval.context_compression.retrieval_quality"] == "passing"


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

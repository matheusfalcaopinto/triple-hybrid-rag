from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from uuid import UUID

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.types import SearchResult


def _load_staged_rerank_module() -> ModuleType:
    module_path = (
        Path(__file__).parents[1]
        / "src"
        / "triple_hybrid_rag"
        / "retrieval"
        / "multi_stage_rerank.py"
    )
    spec = importlib.util.spec_from_file_location("test_staged_rerank_module", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_rerank_module = _load_staged_rerank_module()
MultiStageReranker = _rerank_module.MultiStageReranker
RerankerConfig = _rerank_module.RerankerConfig
register_rerank_stage = _rerank_module.register_rerank_stage


def _result(index: int, text: str, score: float) -> SearchResult:
    identifier = UUID(int=index)
    return SearchResult(
        chunk_id=identifier,
        parent_id=identifier,
        document_id=identifier,
        text=text,
        rrf_score=score,
        semantic_score=score,
        final_score=score,
    )


def _config(stage_pipeline: list[str], *, stage2_enabled: bool = False) -> RerankerConfig:
    return RerankerConfig(
        stage_pipeline=stage_pipeline,
        stage2_enabled=stage2_enabled,
    )


class RecordingStage:
    def __init__(self, label: str, calls: list[str]) -> None:
        self.label = label
        self.calls = calls

    async def rerank(
        self,
        reranker: MultiStageReranker,
        query: str,
        results: list[SearchResult],
    ) -> list[SearchResult]:
        self.calls.append(self.label)
        for result in results:
            result.metadata.setdefault("visited", []).append(self.label)
        return results


@pytest.mark.asyncio
async def test_registered_custom_stage_executes_in_configured_order() -> None:
    calls: list[str] = []
    register_rerank_stage("test_order_first", RecordingStage("first", calls))
    register_rerank_stage("test_order_second", RecordingStage("second", calls))
    reranker = MultiStageReranker(
        config=RAGConfig(_env_file=None),
        reranker_config=_config(["test_order_second", "test_order_first"]),
    )
    results = [_result(1, "alpha refund policy", 0.3)]

    reranked = await reranker.rerank("refund", results)

    assert calls == ["second", "first"]
    assert reranked.results[0].metadata["visited"] == ["second", "first"]
    assert [metric["stage"] for metric in reranked.metadata["stage_metrics"]] == [
        "test_order_second",
        "test_order_first",
    ]


@pytest.mark.asyncio
async def test_builtin_stage_pipeline_order_is_honored_without_network() -> None:
    config = RerankerConfig(
        stage_pipeline=["freshness", "relevance", "diversity", "cross_encoder"],
        stage1_top_k=2,
        stage2_enabled=False,
    )
    reranker = MultiStageReranker(config=RAGConfig(_env_file=None), reranker_config=config)
    results = [
        _result(1, "refund return exchange", 0.2),
        _result(2, "shipping delivery tracking", 0.9),
        _result(3, "refund return window", 0.5),
    ]

    reranked = await reranker.rerank("refund", results)

    assert reranked.metadata["stage_pipeline"] == [
        "freshness",
        "relevance",
        "diversity",
        "cross_encoder",
    ]
    assert [metric["stage"] for metric in reranked.metadata["stage_metrics"]] == [
        "freshness",
        "relevance",
        "diversity",
    ]
    assert len(reranked.results) == 2
    assert reranked.stage1_count == 2
    assert reranked.stage3_count == 2
    assert reranked.stage2_count == 0


@pytest.mark.asyncio
async def test_per_stage_metrics_include_latency_and_counts() -> None:
    reranker = MultiStageReranker(
        config=RAGConfig(_env_file=None),
        reranker_config=_config(["relevance", "diversity", "freshness"]),
    )
    results = [
        _result(1, "one alpha", 0.1),
        _result(2, "two beta", 0.7),
        _result(3, "three gamma", 0.4),
    ]

    reranked = await reranker.rerank("query", results, top_k=2)

    metrics = reranked.metadata["stage_metrics"]
    assert [metric["stage"] for metric in metrics] == ["relevance", "diversity", "freshness"]
    assert metrics[0]["input_count"] == 3
    assert metrics[0]["output_count"] == 3
    assert all(metric["latency_ms"] >= 0.0 for metric in metrics)
    assert len(reranked.results) == 2
    assert reranked.rerank_time_ms >= sum(metric["latency_ms"] for metric in metrics)

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from uuid import UUID

import pytest

from triple_hybrid_rag.capabilities import CAPABILITY_REGISTRY, CapabilityLifecycle
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.types import SearchResult


def _load_multi_stage_module() -> ModuleType:
    module_path = (
        Path(__file__).parents[1]
        / "src"
        / "triple_hybrid_rag"
        / "retrieval"
        / "multi_stage_rerank.py"
    )
    spec = importlib.util.spec_from_file_location("test_multi_stage_rerank_module", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_rerank_module = _load_multi_stage_module()
MultiStageReranker = _rerank_module.MultiStageReranker
RerankerConfig = _rerank_module.RerankerConfig
register_rerank_stage = _rerank_module.register_rerank_stage
unregister_rerank_stage = _rerank_module.unregister_rerank_stage
clear_registered_rerank_stages = _rerank_module.clear_registered_rerank_stages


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


def _clock(values: list[float]) -> Callable[[], float]:
    remaining = values.copy()

    def read_time() -> float:
        if remaining:
            return remaining.pop(0)
        return values[-1]

    return read_time


class CalibratingStage:
    async def rerank(
        self,
        reranker: object,
        query: str,
        results: list[SearchResult],
    ) -> list[SearchResult]:
        for offset, result in enumerate(results):
            result.rerank_score = 10.0 - offset * 5.0
        return results

    def calibrate(self, scores: list[float]) -> list[float]:
        assert scores == [10.0, 5.0, 0.0]
        return [0.95, 0.55, 0.15]


class PlainStage:
    async def rerank(
        self,
        reranker: object,
        query: str,
        results: list[SearchResult],
    ) -> list[SearchResult]:
        for result in results:
            result.metadata["plain_stage_ran"] = True
        return results


@pytest.mark.asyncio
async def test_custom_stage_calibration_contract_sets_confidence_scores() -> None:
    register_rerank_stage("test_calibrating_stage", CalibratingStage())
    reranker = MultiStageReranker(
        config=RAGConfig(_env_file=None),
        reranker_config=RerankerConfig(stage_pipeline=["test_calibrating_stage"]),
        clock=_clock([0.0, 0.001, 0.004, 0.004]),
    )
    results = [
        _result(1, "refund policy", 0.1),
        _result(2, "shipping policy", 0.2),
        _result(3, "warranty policy", 0.3),
    ]

    reranked = await reranker.rerank("policy", results)

    assert [result.final_score for result in reranked.results] == [0.95, 0.55, 0.15]
    assert reranked.results[0].metadata["stage_calibrated_scores"] == {
        "test_calibrating_stage": 0.95
    }
    assert reranked.metadata["stage_metrics"][0]["calibrated"] is True


@pytest.mark.asyncio
async def test_stage_latency_and_budget_metadata_are_clock_deterministic() -> None:
    reranker = MultiStageReranker(
        config=RAGConfig(_env_file=None),
        reranker_config=RerankerConfig(
            stage_pipeline=["relevance", "freshness"],
            stage_budget_ms=4.0,
        ),
        clock=_clock([0.0, 0.001, 0.006, 0.006, 0.009, 0.009]),
    )

    reranked = await reranker.rerank(
        "policy",
        [_result(1, "a", 0.1), _result(2, "b", 0.5), _result(3, "c", 0.3)],
    )

    metrics = reranked.metadata["stage_metrics"]
    assert [metric["stage"] for metric in metrics] == ["relevance", "freshness"]
    assert metrics[0]["latency_ms"] == pytest.approx(5.0)
    assert metrics[0]["budget_ms"] == 4.0
    assert metrics[0]["budget_exceeded"] is True
    assert metrics[1]["latency_ms"] == pytest.approx(3.0)
    assert metrics[1]["budget_exceeded"] is False
    assert metrics[1]["cumulative_latency_ms"] == pytest.approx(8.0)
    assert reranked.metadata["total_stage_latency_ms"] == pytest.approx(8.0)


@pytest.mark.asyncio
async def test_disabled_cross_encoder_is_recorded_without_provider_call() -> None:
    async def fail_if_called(query: str, results: list[SearchResult]) -> list[SearchResult]:
        raise AssertionError("cross-encoder provider should not be called")

    reranker = MultiStageReranker(
        config=RAGConfig(_env_file=None),
        reranker_config=RerankerConfig(
            stage_pipeline=["relevance", "cross_encoder", "freshness"],
            stage2_enabled=False,
            stage_budget_ms=10.0,
        ),
        clock=_clock([0.0, 0.001, 0.002, 0.003, 0.004, 0.004]),
    )
    reranker._stage2_crossencoder = fail_if_called

    reranked = await reranker.rerank("policy", [_result(1, "refund", 0.2)])

    assert [metric["stage"] for metric in reranked.metadata["stage_metrics"]] == [
        "relevance",
        "freshness",
    ]
    assert reranked.metadata["skipped_stage_metrics"] == [
        {
            "stage": "cross_encoder",
            "input_count": 1,
            "output_count": 1,
            "latency_ms": 0.0,
            "budget_ms": 10.0,
            "budget_exceeded": False,
            "cumulative_latency_ms": pytest.approx(1.0),
            "remaining_budget_ms": 10.0,
            "calibrated": False,
            "skipped": True,
            "skip_reason": "disabled",
        }
    ]
    assert reranked.stage2_count == 0


@pytest.mark.asyncio
async def test_stage_without_calibrate_remains_backward_compatible() -> None:
    register_rerank_stage("test_plain_stage", PlainStage())
    reranker = MultiStageReranker(
        config=RAGConfig(_env_file=None),
        reranker_config=RerankerConfig(stage_pipeline=["test_plain_stage"]),
        clock=_clock([0.0, 0.0, 0.0, 0.0]),
    )

    reranked = await reranker.rerank("policy", [_result(1, "refund", 0.2)])

    assert reranked.results[0].metadata["plain_stage_ran"] is True
    assert reranked.metadata["stage_metrics"][0]["calibrated"] is False


@pytest.mark.asyncio
async def test_stage_pipeline_does_not_mutate_caller_owned_results() -> None:
    register_rerank_stage("test_no_mutation_plain", PlainStage())
    original = _result(1, "refund", 0.2)
    reranker = MultiStageReranker(
        config=RAGConfig(_env_file=None),
        reranker_config=RerankerConfig(stage_pipeline=["test_no_mutation_plain"]),
        clock=_clock([0.0, 0.0, 0.0, 0.0]),
    )

    reranked = await reranker.rerank("policy", [original])

    assert "plain_stage_ran" not in original.metadata
    assert reranked.results[0] is not original
    assert reranked.results[0].metadata["plain_stage_ran"] is True


@pytest.mark.asyncio
async def test_stage_registry_unregister_and_instance_snapshot_are_safe() -> None:
    calls: list[str] = []
    register_rerank_stage("test_snapshot_stage", PlainStage())
    snapshot_reranker = MultiStageReranker(
        config=RAGConfig(_env_file=None),
        reranker_config=RerankerConfig(stage_pipeline=["test_snapshot_stage"]),
        clock=_clock([0.0, 0.0, 0.0, 0.0]),
    )
    unregister_rerank_stage("test_snapshot_stage")
    fresh_reranker = MultiStageReranker(
        config=RAGConfig(_env_file=None),
        reranker_config=RerankerConfig(stage_pipeline=["test_snapshot_stage"]),
        clock=_clock([0.0, 0.0, 0.0, 0.0]),
    )

    snapshot_result = await snapshot_reranker.rerank("policy", [_result(1, "refund", 0.2)])
    fresh_result = await fresh_reranker.rerank("policy", [_result(2, "refund", 0.2)])
    clear_registered_rerank_stages()

    assert snapshot_result.results[0].metadata["plain_stage_ran"] is True
    assert "plain_stage_ran" not in fresh_result.results[0].metadata
    assert calls == []


def test_multi_stage_rerank_capability_is_production_ready_with_evidence() -> None:
    capability = CAPABILITY_REGISTRY["multi_stage_rerank"]

    assert capability.lifecycle_state == CapabilityLifecycle.PRODUCTION_READY
    assert capability.rollback_state == CapabilityLifecycle.IMPLEMENTED_DISABLED
    assert capability.metadata is not None
    assert capability.metadata["eval_gate_evidence_status"] == "passing"
    assert capability.metadata["eval_gate_evidence_source"] == "tests/test_multi_stage_rerank.py"
    assert capability.metadata["evidence_file"] == (
        ".sisyphus/evidence/task-7.5-multi-stage-rerank.txt"
    )
    assert capability.metadata["calibration_contract"].startswith("RerankStage optional")

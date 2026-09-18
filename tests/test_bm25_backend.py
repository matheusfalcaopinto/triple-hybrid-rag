"""Deterministic BM25 lexical backend contract tests."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from triple_hybrid_rag.capabilities import GateStatus
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.evaluation.gate_binding import EvalGateBinding


def _load_stores_module() -> ModuleType:
    module_path = (
        Path(__file__).parent.parent / "src" / "triple_hybrid_rag" / "retrieval" / "stores.py"
    )
    spec = importlib.util.spec_from_file_location("test_bm25_stores_module", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


BM25LexicalStore = _load_stores_module().BM25LexicalStore


def _gate_binding(capability_id: str = "default") -> EvalGateBinding:
    _ = capability_id
    return EvalGateBinding(
        tenant_id="default",
        config_fingerprint="config:test",
        model_fingerprint="model:test",
        corpus_fingerprint="corpus:test",
        schema_revision="schema:test",
        code_revision="code:test",
    )


def _passing_bm25_gate() -> dict[str, dict[str, object]]:
    return {
        "eval.bm25.retrieval_quality": {
            "status": GateStatus.PASSING.value,
            "metrics": {
                "ndcg@5": 1.0,
                "mrr": 1.0,
                "recall@10": 1.0,
                "p95_latency_ms": 1.0,
                "provider_calls": 0,
                "pass": True,
            },
            "metadata": {
                "tenant_id": "default",
                "capability_id": "bm25",
                "config_fingerprint": "config:test",
                "model_fingerprint": "model:test",
                "corpus_fingerprint": "corpus:test",
                "schema_revision": "schema:test",
                "code_revision": "code:test",
                "required_metrics": ["ndcg", "mrr", "recall"],
                "threshold_version": "retrieval_quality.v1",
                "metric_thresholds": {"min_ndcg": 1.0, "min_mrr": 1.0, "min_recall": 1.0},
                "pass_explicit": True,
                "validation_tier": "candidate_runtime_real_provider",
                "real_provider_validation": True,
                "promotion_eligible": True,
                "controlled_degradation_detected": True,
                "feature_exercised": True,
            },
        }
    }


class FakeBM25Okapi:
    def __init__(self, corpus: Sequence[Sequence[str]]) -> None:
        self.corpus = [list(tokens) for tokens in corpus]

    def get_scores(self, query_tokens: Sequence[str]) -> list[float]:
        return [float(sum(tokens.count(token) for token in query_tokens)) for tokens in self.corpus]


class FailingBM25Okapi:
    def __init__(self, corpus: Sequence[Sequence[str]]) -> None:
        self.corpus = corpus

    def get_scores(self, query_tokens: Sequence[str]) -> list[float]:
        raise RuntimeError("score explosion")


@pytest.mark.asyncio
async def test_bm25_backend_ranks_enabled_corpus_deterministically() -> None:
    store = BM25LexicalStore(
        documents=[
            {
                "id": "chunk-1",
                "tenant_id": "tenant-a",
                "text": "refund refund shipping policy",
                "collection": "policies",
            },
            {
                "id": "chunk-2",
                "tenant_id": "tenant-a",
                "text": "refund warranty policy",
                "collection": "policies",
            },
            {
                "id": "chunk-3",
                "tenant_id": "tenant-b",
                "text": "refund refund refund policy",
                "collection": "policies",
            },
        ],
        config=RAGConfig(rag_bm25_enabled=True),
        eval_gate_status=_passing_bm25_gate(),
        eval_gate_binding=_gate_binding("bm25"),
        bm25_factory=FakeBM25Okapi,
    )

    results = await store.search_text(
        "refund shipping",
        tenant_id="tenant-a",
        top_k=2,
        filters={"collection": "policies", "namespace": "tenant:tenant-a"},
    )

    assert [result.text for result in results] == [
        "refund refund shipping policy",
        "refund warranty policy",
    ]
    assert [result.lexical_score for result in results] == [3.0, 1.0]
    assert all(result.source_channel.value == "lexical" for result in results)
    assert all(result.metadata["tenant_id"] == "tenant-a" for result in results)


@pytest.mark.asyncio
async def test_bm25_backend_disabled_by_default_falls_back_to_empty_results() -> None:
    store = BM25LexicalStore(
        documents=[{"id": "chunk-1", "tenant_id": "tenant-a", "text": "refund policy"}],
        bm25_factory=FakeBM25Okapi,
    )

    results = await store.search_text("refund", tenant_id="tenant-a", top_k=5)

    assert results == []


@pytest.mark.asyncio
async def test_bm25_backend_missing_dependency_falls_back_to_empty_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "rank_bm25":
            raise ImportError("missing rank_bm25")
        return original_import_module(name, *args, **kwargs)

    original_import_module = importlib.import_module
    monkeypatch.setattr(importlib, "import_module", fail_import)
    store = BM25LexicalStore(
        documents=[{"id": "chunk-1", "tenant_id": "tenant-a", "text": "refund policy"}],
        config=RAGConfig(rag_bm25_enabled=True),
        eval_gate_status=_passing_bm25_gate(),
        eval_gate_binding=_gate_binding("bm25"),
    )

    results = await store.search_text("refund", tenant_id="tenant-a", top_k=5)

    assert results == []


@pytest.mark.asyncio
async def test_bm25_backend_scoring_failure_falls_back_to_empty_results() -> None:
    store = BM25LexicalStore(
        documents=[{"id": "chunk-1", "tenant_id": "tenant-a", "text": "refund policy"}],
        config=RAGConfig(rag_bm25_enabled=True),
        eval_gate_status=_passing_bm25_gate(),
        eval_gate_binding=_gate_binding("bm25"),
        bm25_factory=FailingBM25Okapi,
    )

    results = await store.search_text("refund", tenant_id="tenant-a", top_k=5)

    assert results == []


@pytest.mark.asyncio
async def test_bm25_backend_rebuilds_index_through_async_wrapper() -> None:
    store = BM25LexicalStore(
        documents=[],
        config=RAGConfig(rag_bm25_enabled=True),
        eval_gate_status=_passing_bm25_gate(),
        eval_gate_binding=_gate_binding("bm25"),
        bm25_factory=FakeBM25Okapi,
    )

    await store.replace_documents(
        [{"id": "chunk-1", "tenant_id": "tenant-a", "text": "shipping policy"}]
    )
    results = await store.search_text("shipping", tenant_id="tenant-a", top_k=1)

    assert [result.text for result in results] == ["shipping policy"]

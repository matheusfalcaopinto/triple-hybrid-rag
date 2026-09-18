# ruff: noqa: E402

"""Code-aware retrieval provenance and safe citation regressions."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast
from uuid import uuid4

import pytest

pytest.importorskip("openai")

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.evaluation.gate_binding import EvalGateBinding, build_eval_gate_binding
from triple_hybrid_rag.retrieval import service as retrieval_service
from triple_hybrid_rag.types import Modality, QueryPlan, SearchChannel, SearchResult


class _FakeQueryPlanner:
    def __init__(self, query: str) -> None:
        self.query = query

    async def plan(self, _query: str) -> QueryPlan:
        return _plan(self.query)

    def plan_advanced(self, _query: str) -> SimpleNamespace:
        return _advanced_plan()


def _plan(query: str) -> QueryPlan:
    return QueryPlan(
        original_query=query,
        keywords=query.split(),
        semantic_query_text=query,
        semantic_top_k=5,
        lexical_top_k=5,
        graph_top_k=0,
        requires_graph=False,
        weights={"lexical": 1.0, "semantic": 1.0, "graph": 0.0},
    )


def _advanced_plan() -> SimpleNamespace:
    return SimpleNamespace(
        routes={
            "dense": SimpleNamespace(enabled=True, candidate_cap=5, rerank_cap=5),
            "sparse": SimpleNamespace(enabled=True, candidate_cap=5, rerank_cap=5),
            "graph": SimpleNamespace(enabled=False, candidate_cap=0, rerank_cap=0),
        },
        max_cost=0.0,
        max_latency_ms=100,
        to_dict=lambda: {"routes": ["dense", "sparse"]},
    )


def _query_planner(query: str) -> _FakeQueryPlanner:
    return _FakeQueryPlanner(query)


def _config(*, code_enabled: bool) -> RAGConfig:
    return RAGConfig(
        rag_lexical_enabled=True,
        rag_semantic_enabled=True,
        rag_graph_enabled=False,
        rag_rerank_enabled=False,
        rag_denoise_enabled=False,
        rag_safety_threshold=0.0,
        rag_final_top_k=5,
        rag_code_ingestion_enabled=code_enabled,
        rag_code_ingestion_mode="code" if code_enabled else "disabled",
    )


def _passing_gate(
    capability_id: str,
    gate_id: str,
    *,
    binding: EvalGateBinding,
) -> dict[str, dict[str, object]]:
    return {
        gate_id: {
            "status": "passing",
            "metrics": {
                "ndcg@5": 1.0,
                "mrr": 1.0,
                "recall@10": 1.0,
                "p95_latency_ms": 1.0,
                "provider_calls": 0,
                "pass": True,
            },
            "metadata": {
                "tenant_id": binding.tenant_id,
                "capability_id": capability_id,
                "config_fingerprint": binding.config_fingerprint,
                "model_fingerprint": binding.model_fingerprint,
                "corpus_fingerprint": binding.corpus_fingerprint,
                "schema_revision": binding.schema_revision,
                "code_revision": binding.code_revision,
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


def _retrieval_gate_binding(config: RAGConfig, tenant_id: str) -> EvalGateBinding:
    return build_eval_gate_binding(
        config=config,
        tenant_id=tenant_id,
        corpus_id="canonical_retrieval_corpus",
        corpus_revision=1,
    )


def _code_result(
    *,
    text: str = "def add(a: int, b: int) -> int:\n    return a + b\n",
    parse_status: str = "parsed",
    symbol_name: str | None = "add",
    symbol_kind: str | None = "function",
    path: str = "sample_app/math_utils.py",
    line_start: int = 3,
    line_end: int = 4,
) -> SearchResult:
    result = SearchResult(
        chunk_id=uuid4(),
        parent_id=uuid4(),
        document_id=uuid4(),
        text=text,
        page=1,
        modality=Modality.TEXT,
        source_channel=SearchChannel.SEMANTIC,
    )
    result.semantic_score = 0.95
    result.lexical_score = 0.9
    result.metadata.update(
        {
            "code_chunk": True,
            "language": "python",
            "source_root_id": "repo-sample-app",
            "relative_path": path,
            "module_name": "sample_app.math_utils",
            "symbol_name": symbol_name,
            "symbol_kind": symbol_kind,
            "qualified_name": f"sample_app.math_utils.{symbol_name}" if symbol_name else None,
            "source_span": {
                "start_line": line_start,
                "end_line": line_end,
                "start_char": 41,
                "end_char": 87,
            },
            "parser_status": parse_status,
            "content_hash": "sha256:symbol-content",
            "source_checksum": "sha256:file-source",
            "evidence_ids": ["evidence-code-add"],
        }
    )
    return result


def _text_result() -> SearchResult:
    result = SearchResult(
        chunk_id=uuid4(),
        parent_id=uuid4(),
        document_id=uuid4(),
        text="Refunds require an itemized receipt within 30 days.",
        page=2,
        modality=Modality.TEXT,
        source_channel=SearchChannel.SEMANTIC,
    )
    result.semantic_score = 0.8
    result.metadata.update(
        {
            "evidence_id": "evidence-refund-policy",
            "span_text": "Refunds require an itemized receipt within 30 days.",
            "source_uri": "s3://receipts/refund-policy.pdf",
            "title": "Refund Policy",
            "page_start": 2,
            "page_end": 2,
        }
    )
    return result


@pytest.mark.asyncio
async def test_code_symbol_retrieval_returns_safe_symbol_provenance() -> None:
    code_candidate = _code_result()

    async def semantic_search(_query: str, top_k: int = 10) -> list[SearchResult]:
        return [code_candidate]

    async def lexical_search(_query: str, top_k: int = 10) -> list[SearchResult]:
        return [code_candidate]

    config = _config(code_enabled=True)
    binding = _retrieval_gate_binding(config, "tenant-a")
    service = retrieval_service.CanonicalRetrievalService(
        config=config,
        query_planner=cast(Any, _query_planner("where is add defined")),
        semantic_search_fn=semantic_search,
        lexical_search_fn=lexical_search,
        eval_gate_status=_passing_gate(
            "code_aware_ingestion",
            "eval.code_aware_ingestion.ingestion_security",
            binding=binding,
        ),
        corpus_revision_reader=lambda _pool, _tenant_id: 1,
    )

    result = await service.retrieve(
        retrieval_service.RetrievalServiceRequest(
            query="where is add defined",
            tenant_id="tenant-a",
            explain=True,
        )
    )

    assert result.results[0].metadata["qualified_name"] == "sample_app.math_utils.add"
    assert result.results[0].metadata["relative_path"] == "sample_app/math_utils.py"
    assert result.results[0].metadata["line_range"] == {"start": 3, "end": 4}
    assert result.results[0].metadata["symbol_precise"] is True
    assert result.results[0].metadata["evidence_ids"] == ["evidence-code-add"]
    assert result.results[0].metadata["source_checksum"] == "sha256:file-source"

    citation = result.metadata["citations"][0]
    evidence = next(iter(result.metadata["evidence"].values()))
    assert citation["source_uri"] == "sample_app/math_utils.py#L3-L4"
    assert evidence["metadata"]["source_uri"] == "sample_app/math_utils.py#L3-L4"
    assert evidence["metadata"]["parser_status"] == "parsed"
    assert evidence["metadata"]["symbol_kind"] == "function"
    assert "/mnt/" not in str(citation)
    assert ".env" not in str(citation)
    assert result.metadata["trace"]["enhancement_status"]["code_aware_retrieval"]["enabled"] is True


@pytest.mark.asyncio
async def test_degraded_code_result_is_honest_without_symbol_precise_citation() -> None:
    degraded_candidate = _code_result(
        text="export const add = (a: number, b: number) => a + b;\n",
        parse_status="degraded",
        symbol_name="add",
        symbol_kind="function",
        path="sample_app/math_utils.ts",
        line_start=1,
        line_end=1,
    )
    degraded_candidate.metadata["language"] = "typescript"

    async def semantic_search(_query: str, top_k: int = 10) -> list[SearchResult]:
        return [degraded_candidate]

    config = _config(code_enabled=True)
    binding = _retrieval_gate_binding(config, "default")
    service = retrieval_service.CanonicalRetrievalService(
        config=config,
        query_planner=cast(Any, _query_planner("where is add defined")),
        semantic_search_fn=semantic_search,
        eval_gate_status=_passing_gate(
            "code_aware_ingestion",
            "eval.code_aware_ingestion.ingestion_security",
            binding=binding,
        ),
        corpus_revision_reader=lambda _pool, _tenant_id: 1,
    )

    result = await service.retrieve(
        retrieval_service.RetrievalServiceRequest(query="where is add defined", explain=True)
    )

    metadata = result.results[0].metadata
    evidence = next(iter(result.metadata["evidence"].values()))
    assert metadata["parser_status"] == "degraded"
    assert metadata["degraded"] is True
    assert metadata["symbol_precise"] is False
    assert metadata["symbol_name"] is None
    assert metadata["symbol_kind"] is None
    assert metadata["citation_precision"] == "file"
    assert evidence["metadata"]["symbol_precise"] is False
    assert evidence["metadata"]["citation_precision"] == "file"


@pytest.mark.asyncio
async def test_code_candidates_are_excluded_until_gate_is_enabled_and_evaluated() -> None:
    async def semantic_search(_query: str, top_k: int = 10) -> list[SearchResult]:
        return [_code_result(), _text_result()]

    service = retrieval_service.CanonicalRetrievalService(
        config=_config(code_enabled=False),
        query_planner=cast(Any, _query_planner("where is add defined")),
        semantic_search_fn=semantic_search,
    )

    result = await service.retrieve(
        retrieval_service.RetrievalServiceRequest(query="where is add defined", explain=True)
    )

    assert [candidate.text for candidate in result.results] == [
        "Refunds require an itemized receipt within 30 days."
    ]
    assert result.metadata["trace"]["channel_counts"] == {"lexical": 0, "semantic": 1, "graph": 0}
    assert (
        result.metadata["trace"]["enhancement_status"]["code_aware_retrieval"]["enabled"] is False
    )


@pytest.mark.asyncio
async def test_non_code_retrieval_citation_behavior_remains_unchanged() -> None:
    async def semantic_search(_query: str, top_k: int = 10) -> list[SearchResult]:
        return [_text_result()]

    service = retrieval_service.CanonicalRetrievalService(
        config=_config(code_enabled=False),
        query_planner=cast(Any, _query_planner("refund proof")),
        semantic_search_fn=semantic_search,
    )

    result = await service.retrieve(
        retrieval_service.RetrievalServiceRequest(
            query="refund proof", tenant_id="tenant-a", explain=True
        )
    )

    citation = result.metadata["citations"][0]
    evidence = result.metadata["evidence"]["evidence-refund-policy"]
    assert citation["source_uri"] == "s3://receipts/refund-policy.pdf"
    assert citation["title"] == "Refund Policy"
    assert evidence["metadata"]["generated_fallback"] is False
    assert result.metadata["context_pack"][0]["page_start"] == 2
    assert "code_chunk" not in evidence["metadata"]

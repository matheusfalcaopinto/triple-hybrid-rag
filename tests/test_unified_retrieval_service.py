# ruff: noqa: E402

"""Regression tests for canonical retrieval service convergence."""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import sys
from types import ModuleType, SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

pytestmark = pytest.mark.slow


class _FakeEncoding:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def encode(self, text: str) -> list[str]:
        return text.split()

    def decode(self, tokens: list[str]) -> str:
        return " ".join(tokens)


def _install_optional_dependency_stubs() -> None:
    if "tiktoken" not in sys.modules:
        fake_tiktoken = ModuleType("tiktoken")
        fake_tiktoken_any = cast(Any, fake_tiktoken)
        fake_tiktoken_any.Encoding = _FakeEncoding
        fake_tiktoken_any.encoding_for_model = lambda _model: _FakeEncoding()
        fake_tiktoken_any.get_encoding = lambda _encoding: _FakeEncoding()
        sys.modules["tiktoken"] = fake_tiktoken
    if "python_multipart" not in sys.modules:
        fake_python_multipart = ModuleType("python_multipart")
        cast(Any, fake_python_multipart).__version__ = "0.0.13"
        sys.modules["python_multipart"] = fake_python_multipart


_install_optional_dependency_stubs()

from triple_hybrid_rag.config import RAGConfig  # noqa: E402
from triple_hybrid_rag.evaluation.gate_binding import (  # noqa: E402
    EvalGateBinding,
    build_eval_gate_binding,
)
from triple_hybrid_rag.policy import SubjectContext  # noqa: E402
from triple_hybrid_rag.retrieval import service as retrieval_service  # noqa: E402
from triple_hybrid_rag.retrieval.caching import QueryCache  # noqa: E402
from triple_hybrid_rag.types import (  # noqa: E402
    Modality,
    QueryPlan,
    RetrievalResult,
    SearchChannel,
    SearchResult,
)


def _load_dashboard_main() -> ModuleType:
    _install_optional_dependency_stubs()
    module_path = (
        __import__("pathlib").Path(__file__).resolve().parents[1]
        / "dashboard"
        / "backend"
        / "main.py"
    )
    spec = importlib.util.spec_from_file_location("dashboard_backend_task8_under_test", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _passing_gate(
    capability_id: str,
    gate_id: str,
    *,
    binding: EvalGateBinding | None = None,
) -> dict[str, dict[str, object]]:
    binding = binding or EvalGateBinding(
        tenant_id="default",
        config_fingerprint="config:test",
        model_fingerprint="model:test",
        corpus_fingerprint="corpus:test",
        schema_revision="schema:test",
        code_revision="code:test",
    )
    return {
        gate_id: {
            "status": "passing",
            "metrics": {
                "ndcg@5": 1.0,
                "mrr": 1.0,
                "recall@10": 1.0,
                "p95_latency_ms": 1.0,
                "provider_calls": 1,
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


def _result(text: str, channel: SearchChannel = SearchChannel.SEMANTIC) -> SearchResult:
    result = SearchResult(
        chunk_id=uuid4(),
        parent_id=uuid4(),
        document_id=uuid4(),
        text=text,
        page=1,
        modality=Modality.TEXT,
        source_channel=channel,
    )
    result.semantic_score = 0.9
    return result


class _NoopComponent:
    async def close(self) -> None:
        pass


@pytest.mark.asyncio
async def test_cli_and_dashboard_retrieval_share_service(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Patch the canonical retrieval service once and observe CLI plus dashboard using it."""

    calls: list[retrieval_service.RetrievalServiceRequest] = []

    class FakeCanonicalRetrievalService:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        async def retrieve(
            self,
            request: retrieval_service.RetrievalServiceRequest,
        ) -> RetrievalResult:
            calls.append(request)
            search_result = _result(f"service result for {request.query}")
            if request.query == "cli query":
                search_result.rerank_score = 0.0
                search_result.final_score = 0.8
                search_result.rrf_score = 0.4
            return RetrievalResult(
                query=request.query,
                results=[search_result],
                semantic_results=[search_result],
                metadata={
                    "trace_id": f"trace-{len(calls)}",
                    "trace": {"channel_counts": {"semantic": 1, "lexical": 0, "graph": 0}},
                },
            )

        async def close(self) -> None:
            pass

    monkeypatch.setattr(
        retrieval_service, "CanonicalRetrievalService", FakeCanonicalRetrievalService
    )

    from triple_hybrid_rag import cli
    from triple_hybrid_rag.rag import RAG

    def fake_rag_init(self: RAG, config: RAGConfig | None = None, pool: Any | None = None) -> None:
        fake_self = cast(Any, self)
        fake_self.config = config or RAGConfig(rag_rerank_enabled=False)
        fake_self.embedder = _NoopComponent()
        fake_self.query_planner = _NoopComponent()
        fake_self.fusion = _NoopComponent()
        fake_self.reranker = _NoopComponent()
        fake_self.entity_store = _NoopComponent()
        fake_self._pool = pool
        fake_self._owns_pool = False

    async def fake_get_pool(self: RAG) -> None:
        return None

    async def fake_close(self: RAG) -> None:
        pass

    monkeypatch.setattr(RAG, "__init__", fake_rag_init)
    monkeypatch.setattr(RAG, "_get_pool", fake_get_pool)
    monkeypatch.setattr(RAG, "close", fake_close)

    args = argparse.Namespace(query="cli query", tenant="tenant-a", collection="docs", top_k=2)
    await cli._run_retrieve(args)
    cli_output = capsys.readouterr().out

    dashboard = _load_dashboard_main()
    monkeypatch.setattr(dashboard, "get_settings", lambda: RAGConfig(rag_rerank_enabled=False))
    response = await dashboard.retrieve(
        dashboard.QueryRequest(query="dashboard query", collection="docs", top_k=3),
        tenant_id="tenant-a",
        pool=None,
        policy_svc=object(),
    )

    assert [request.query for request in calls] == ["cli query", "dashboard query"]
    assert calls[0].tenant_id == "tenant-a"
    assert calls[0].collection == "docs"
    assert calls[1].tenant_id == "tenant-a"
    assert calls[1].top_k == 3
    assert "trace-1" in cli_output
    assert json.loads(cli_output)["results"][0]["score"] == 0.0
    assert response["trace_id"] == "trace-2"


@pytest.mark.asyncio
async def test_async_enhancement_components_are_awaited() -> None:
    """Async HyDE and query-expansion hooks are awaited and never leaked as coroutines."""

    config = RAGConfig(
        rag_lexical_enabled=False,
        rag_semantic_enabled=True,
        rag_graph_enabled=False,
        rag_rerank_enabled=False,
        rag_denoise_enabled=False,
        rag_safety_threshold=0.0,
        rag_hyde_enabled=True,
        rag_query_expansion_enabled=True,
        rag_final_top_k=5,
    )
    query_planner = SimpleNamespace(
        plan=AsyncMock(
            return_value=QueryPlan(
                original_query="original query",
                keywords=["original"],
                semantic_query_text="planned query",
                semantic_top_k=5,
                lexical_top_k=5,
                graph_top_k=0,
                weights={"lexical": 0.0, "semantic": 1.0, "graph": 0.0},
            )
        )
    )
    hyde = SimpleNamespace(
        generate=AsyncMock(return_value=SimpleNamespace(hypothetical_documents=["hyde document"]))
    )
    expander = SimpleNamespace(
        expand=AsyncMock(
            return_value=SimpleNamespace(all_queries=["original query", "expanded query"])
        )
    )
    searched_queries: list[str] = []

    async def semantic_search(query: str, top_k: int = 10) -> list[SearchResult]:
        searched_queries.append(query)
        return [_result(f"semantic {query}")]

    binding = build_eval_gate_binding(
        config=config,
        tenant_id="tenant-a",
        corpus_id="canonical_retrieval_corpus",
        corpus_revision=1,
    )

    service = retrieval_service.CanonicalRetrievalService(
        config=config,
        query_planner=cast(Any, query_planner),
        hyde_generator=hyde,
        query_expander=expander,
        semantic_search_fn=semantic_search,
        eval_gate_status={
            **_passing_gate("hyde", "eval.hyde.retrieval_quality", binding=binding),
            **_passing_gate(
                "query_expansion",
                "eval.query_expansion.retrieval_quality",
                binding=binding,
            ),
        },
        corpus_revision_reader=lambda _pool, _tenant_id: 1,
    )

    result = await service.retrieve(
        retrieval_service.RetrievalServiceRequest(query="original query", tenant_id="tenant-a")
    )

    hyde.generate.assert_awaited_once()
    expander.expand.assert_awaited_once()
    assert searched_queries == ["hyde document", "expanded query"]
    assert result.metadata["trace"]["enhancement_status"]["hyde"]["enabled"] is True
    assert result.metadata["trace"]["enhancement_status"]["query_expansion"]["enabled"] is True
    assert not _contains_coroutine(result.metadata)
    assert not _contains_coroutine(result.results)


def test_canonical_service_builds_flagged_hyde_and_expander_components() -> None:
    config = RAGConfig(
        _env_file=None,
        rag_hyde_enabled=True,
        rag_query_expansion_enabled=True,
    )

    service = retrieval_service.CanonicalRetrievalService(config=config)

    assert service.hyde_generator is not None
    assert service.query_expander is not None
    assert [component.__class__.__name__ for component in service._owned_components] == [
        "HyDEGenerator",
        "QueryExpander",
    ]


def _contains_coroutine(value: Any) -> bool:
    if inspect.iscoroutine(value):
        return True
    if isinstance(value, dict):
        return any(_contains_coroutine(item) for item in value.values())
    if isinstance(value, list | tuple | set):
        return any(_contains_coroutine(item) for item in value)
    return False


def test_sql_row_reader_preserves_occurrence_id() -> None:
    occurrence_id = uuid4()
    row = {
        "child_id": uuid4(),
        "occurrence_id": occurrence_id,
        "parent_id": uuid4(),
        "document_id": uuid4(),
        "text": "source chunk text",
        "page": 3,
        "modality": "text",
        "similarity": 0.87,
    }

    result = retrieval_service._row_to_result(  # noqa: SLF001
        cast(Any, row),
        SearchChannel.SEMANTIC,
        "similarity",
    )

    assert result.occurrence_id == occurrence_id
    assert result.metadata["occurrence_id"] == str(occurrence_id)


@pytest.mark.asyncio
async def test_reranker_all_zero_scores_are_preserved_without_reordering() -> None:
    results = [_result("first"), _result("second")]
    results[0].rrf_score = 0.2
    results[1].rrf_score = 0.1

    reranker = SimpleNamespace(rerank=AsyncMock(return_value=[0.0, 0.0]))

    reranked = await retrieval_service._rerank_parents(reranker, "query", results)  # noqa: SLF001

    assert reranked == results
    assert [result.rerank_score for result in reranked] == [0.0, 0.0]
    assert [result.final_score for result in reranked] == [0.0, 0.0]


@pytest.mark.asyncio
async def test_channel_status_distinguishes_disabled_empty_failed_and_ok() -> None:
    config = RAGConfig(
        _env_file=None,
        rag_lexical_enabled=False,
        rag_semantic_enabled=True,
        rag_graph_enabled=True,
        rag_rerank_enabled=True,
        rag_denoise_enabled=False,
        rag_safety_threshold=0.0,
        rag_final_top_k=5,
    )
    query_planner = SimpleNamespace(
        plan=AsyncMock(
            return_value=QueryPlan(
                original_query="status query",
                keywords=["status"],
                semantic_query_text="status query",
                semantic_top_k=5,
                lexical_top_k=0,
                graph_top_k=5,
                weights={"lexical": 0.0, "semantic": 1.0, "graph": 0.0},
            )
        )
    )

    async def semantic_search(_query: str, top_k: int = 10) -> list[SearchResult]:
        return [_result("semantic result")]

    async def graph_search(_query: str, top_k: int = 10) -> list[SearchResult]:
        raise RuntimeError("graph unavailable")

    reranker = SimpleNamespace(rerank=AsyncMock(return_value=[0.0]))
    service = retrieval_service.CanonicalRetrievalService(
        config=config,
        query_planner=cast(Any, query_planner),
        semantic_search_fn=semantic_search,
        graph_search_fn=graph_search,
        reranker=cast(Any, reranker),
    )

    result = await service.retrieve(
        retrieval_service.RetrievalServiceRequest(query="status query", tenant_id="tenant-a")
    )

    assert result.metadata["channel_status"] == {
        "lexical": "disabled",
        "semantic": "ok",
        "graph": "failed",
        "rerank": "ok",
    }
    assert result.metadata["trace"]["channel_status"] == result.metadata["channel_status"]


@pytest.mark.asyncio
async def test_canonical_retrieval_cache_is_scoped_by_tenant_collection_and_config() -> None:
    config = RAGConfig(
        _env_file=None,
        rag_lexical_enabled=False,
        rag_semantic_enabled=True,
        rag_graph_enabled=False,
        rag_rerank_enabled=False,
        rag_denoise_enabled=False,
        rag_safety_threshold=0.0,
        rag_final_top_k=5,
    )
    query_planner = SimpleNamespace(
        plan=AsyncMock(
            return_value=QueryPlan(
                original_query="refund policy",
                keywords=["refund", "policy"],
                semantic_query_text="refund policy",
                semantic_top_k=5,
                lexical_top_k=0,
                graph_top_k=0,
                weights={"lexical": 0.0, "semantic": 1.0, "graph": 0.0},
            )
        )
    )
    searched: list[tuple[str, str]] = []

    async def semantic_search(query: str, top_k: int = 10) -> list[SearchResult]:
        searched.append((query, str(top_k)))
        return [_result(f"semantic {query}")]

    service = retrieval_service.CanonicalRetrievalService(
        config=config,
        query_planner=cast(Any, query_planner),
        semantic_search_fn=semantic_search,
        cache=QueryCache(),
        corpus_revision_reader=lambda _pool, _tenant_id: 1,
    )

    first = await service.retrieve(
        retrieval_service.RetrievalServiceRequest(
            query="refund policy",
            tenant_id="tenant-a",
            collection="docs",
        )
    )
    second = await service.retrieve(
        retrieval_service.RetrievalServiceRequest(
            query="refund policy",
            tenant_id="tenant-a",
            collection="docs",
        )
    )
    tenant_miss = await service.retrieve(
        retrieval_service.RetrievalServiceRequest(
            query="refund policy",
            tenant_id="tenant-b",
            collection="docs",
        )
    )
    collection_miss = await service.retrieve(
        retrieval_service.RetrievalServiceRequest(
            query="refund policy",
            tenant_id="tenant-a",
            collection="wiki",
        )
    )

    assert "cache_hit" not in first.metadata
    assert second.metadata["cache_hit"] is True
    assert "cache_hit" not in tenant_miss.metadata
    assert "cache_hit" not in collection_miss.metadata
    assert searched == [
        ("refund policy", "5"),
        ("refund policy", "5"),
        ("refund policy", "5"),
    ]


@pytest.mark.asyncio
async def test_canonical_cache_hit_rebinds_trace_and_finalizes_current_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = RAGConfig(
        _env_file=None,
        rag_lexical_enabled=False,
        rag_semantic_enabled=True,
        rag_graph_enabled=False,
        rag_rerank_enabled=False,
        rag_denoise_enabled=False,
        rag_safety_threshold=0.0,
        rag_final_top_k=5,
        rag_retrieval_observability_export_enabled=True,
        rag_retrieval_observability_export_sinks="local",
    )
    query_planner = SimpleNamespace(
        plan=AsyncMock(
            return_value=QueryPlan(
                original_query="refund policy",
                keywords=["refund", "policy"],
                semantic_query_text="refund policy",
                semantic_top_k=5,
                lexical_top_k=0,
                graph_top_k=0,
                weights={"lexical": 0.0, "semantic": 1.0, "graph": 0.0},
            )
        )
    )
    searched: list[str] = []

    async def semantic_search(query: str, top_k: int = 10) -> list[SearchResult]:
        searched.append(query)
        result = _result(f"semantic {query}")
        result.metadata["citation_label"] = "[c1]"
        return [result]

    cache = QueryCache()
    service = retrieval_service.CanonicalRetrievalService(
        config=config,
        query_planner=cast(Any, query_planner),
        semantic_search_fn=semantic_search,
        cache=cache,
        corpus_revision_reader=lambda _pool, _tenant_id: 1,
    )

    first = await service.retrieve(
        retrieval_service.RetrievalServiceRequest(
            query="refund policy", tenant_id="tenant-a", trace_id="trace-first", explain=True
        )
    )
    cache_namespace = retrieval_service._retrieval_cache_namespace(  # noqa: SLF001
        config,
        request=retrieval_service.RetrievalServiceRequest(
            query="refund policy", tenant_id="tenant-a", trace_id="trace-first", explain=True
        ),
        tenant_id="tenant-a",
        top_k=5,
        subject=SubjectContext(subject_id="retrieval-service", allowed_tenant_ids=("tenant-a",)),
        corpus_revision=1,
    )
    cached_snapshot = cache.get("refund policy", namespace=cache_namespace)
    assert cached_snapshot is not None

    second = await service.retrieve(
        retrieval_service.RetrievalServiceRequest(
            query="refund policy", tenant_id="tenant-a", trace_id="trace-second", explain=True
        )
    )

    assert searched == ["refund policy"]
    assert first.metadata["trace_id"] == "trace-first"
    assert len(service.trace_service.query_traces) == 2
    assert service.trace_service.query_traces[0].trace_id == "trace-first"
    assert service.trace_service.query_traces[1].trace_id == "trace-second"

    assert second.metadata["cache_hit"] is True
    assert second.metadata["cache_source_trace_id"] == "trace-first"
    assert second.metadata["trace_id"] == "trace-second"
    assert second.metadata["trace"]["trace_id"] == "trace-second"
    assert second.metadata["trace"]["stages"] == ["cache_lookup"]
    assert second.metadata["trace"]["route_policy"]["cache_hit"] is True
    assert second.metadata["trace"]["cache"] == {
        "hit": True,
        "namespace": cache_namespace,
        "source_trace_id": "trace-first",
    }
    assert second.metadata["query_trace"]["trace_id"] == "trace-second"
    assert [step["name"] for step in second.metadata["query_trace"]["steps"]] == ["cache_lookup"]
    assert second.metadata["query_trace"]["steps"][0]["step_id"] == ("trace-second:cache_lookup:1")
    assert second.metadata["query_trace"]["metadata"]["cache_hit"] is True
    assert second.metadata["query_trace"]["metadata"]["source_trace_id"] == "trace-first"
    assert all(
        not step.get("step_id", "").startswith("trace-first:")
        for step in second.metadata["query_trace"]["steps"]
    )

    assert len(service.observability_exporter.exported_payloads) == 2
    assert service.observability_exporter.exported_payloads[0]["trace_id"] == "trace-first"
    cache_export = service.observability_exporter.exported_payloads[1]
    assert cache_export["trace_id"] == "trace-second"
    assert cache_export["total_duration_ms"] == pytest.approx(second.total_duration_ms)
    assert cache_export["spans"] == [
        {
            "name": "cache_lookup",
            "duration_ms": pytest.approx(second.metadata["trace"]["timings_ms"]["cache_lookup"]),
        }
    ]
    assert second.metadata["observability_export"]["enabled"] is True
    assert second.metadata["observability_export"]["exported"] is True

    assert second.total_duration_ms >= 0.0
    assert second.metadata["citations"] == first.metadata["citations"]
    assert second.metadata["evidence"] == first.metadata["evidence"]
    assert second.metadata["source_spans"] == first.metadata["source_spans"]
    assert second.results[0].chunk_id == first.results[0].chunk_id
    assert second.metadata["budget"]["usage"]["query_id"] == "trace-second"
    assert second.metadata["budget"]["snapshot"]["usage"]["query_id"] == "trace-second"

    cached_after_hit = cache.get("refund policy", namespace=cache_namespace)
    assert cached_after_hit is not None
    assert cached_after_hit.metadata["trace_id"] == "trace-first"
    assert cached_after_hit.metadata["query_trace"]["trace_id"] == "trace-first"
    assert (
        cached_after_hit.metadata["observability_export"] == first.metadata["observability_export"]
    )

    generated = await service.retrieve(
        retrieval_service.RetrievalServiceRequest(
            query="REFUND POLICY", tenant_id="tenant-a", explain=True
        )
    )
    assert generated.query == "REFUND POLICY"
    assert generated.metadata["cache_hit"] is True
    assert generated.metadata["trace_id"] not in {"trace-first", "trace-second"}
    assert generated.metadata["trace"]["trace_id"] == generated.metadata["trace_id"]
    assert generated.metadata["query_trace"]["trace_id"] == generated.metadata["trace_id"]

    cached_again = cache.get(
        "refund policy",
        namespace=retrieval_service._retrieval_cache_namespace(  # noqa: SLF001
            config,
            request=retrieval_service.RetrievalServiceRequest(
                query="refund policy", tenant_id="tenant-a", trace_id="trace-first", explain=True
            ),
            tenant_id="tenant-a",
            top_k=5,
            subject=SubjectContext(
                subject_id="retrieval-service", allowed_tenant_ids=("tenant-a",)
            ),
            corpus_revision=1,
        ),
    )
    assert cached_again is not None
    assert cached_again.metadata["trace_id"] == "trace-first"
    assert cached_again.metadata["query_trace"]["trace_id"] == "trace-first"
    assert cached_again.query == "refund policy"

    def unexpected_cache_call(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("disabled query cache must not read or write entries")

    service.config = config.model_copy(update={"rag_query_cache_enabled": False})
    monkeypatch.setattr(cache, "get", unexpected_cache_call)
    monkeypatch.setattr(cache, "set", unexpected_cache_call)
    uncached = await service.retrieve(
        retrieval_service.RetrievalServiceRequest(query="refund policy", tenant_id="tenant-a")
    )
    assert uncached.metadata["trace"]["route_policy"]["cache_bypassed"] == "disabled"


@pytest.mark.asyncio
async def test_canonical_retrieval_cache_requires_corpus_revision() -> None:
    config = RAGConfig(
        _env_file=None,
        rag_lexical_enabled=False,
        rag_semantic_enabled=True,
        rag_graph_enabled=False,
        rag_rerank_enabled=False,
        rag_denoise_enabled=False,
        rag_safety_threshold=0.0,
        rag_final_top_k=5,
    )
    query_planner = SimpleNamespace(
        plan=AsyncMock(
            return_value=QueryPlan(
                original_query="refund policy",
                keywords=["refund", "policy"],
                semantic_query_text="refund policy",
                semantic_top_k=5,
                lexical_top_k=0,
                graph_top_k=0,
                weights={"lexical": 0.0, "semantic": 1.0, "graph": 0.0},
            )
        )
    )
    searched = 0

    async def semantic_search(query: str, top_k: int = 10) -> list[SearchResult]:
        nonlocal searched
        searched += 1
        return [_result(f"{query}:{searched}")]

    service = retrieval_service.CanonicalRetrievalService(
        config=config,
        query_planner=cast(Any, query_planner),
        semantic_search_fn=semantic_search,
        cache=QueryCache(),
        corpus_revision_reader=lambda _pool, _tenant_id: None,
    )

    first = await service.retrieve(
        retrieval_service.RetrievalServiceRequest(query="refund policy", tenant_id="tenant-a")
    )
    second = await service.retrieve(
        retrieval_service.RetrievalServiceRequest(query="refund policy", tenant_id="tenant-a")
    )

    assert searched == 2
    assert "cache_hit" not in second.metadata
    assert first.metadata["trace"]["route_policy"]["cache_bypassed"] == (
        "corpus_revision_unavailable"
    )


@pytest.mark.asyncio
async def test_canonical_retrieval_cache_is_scoped_by_revision_and_subject() -> None:
    config = RAGConfig(
        _env_file=None,
        rag_lexical_enabled=False,
        rag_semantic_enabled=True,
        rag_graph_enabled=False,
        rag_rerank_enabled=False,
        rag_denoise_enabled=False,
        rag_safety_threshold=0.0,
        rag_final_top_k=5,
    )
    query_planner = SimpleNamespace(
        plan=AsyncMock(
            return_value=QueryPlan(
                original_query="refund policy",
                keywords=["refund", "policy"],
                semantic_query_text="refund policy",
                semantic_top_k=5,
                lexical_top_k=0,
                graph_top_k=0,
                weights={"lexical": 0.0, "semantic": 1.0, "graph": 0.0},
            )
        )
    )
    revision = 1
    searched: list[str] = []

    async def semantic_search(query: str, top_k: int = 10) -> list[SearchResult]:
        searched.append(query)
        return [_result(f"{query}:{len(searched)}")]

    service = retrieval_service.CanonicalRetrievalService(
        config=config,
        query_planner=cast(Any, query_planner),
        semantic_search_fn=semantic_search,
        cache=QueryCache(),
        corpus_revision_reader=lambda _pool, _tenant_id: revision,
    )
    subject_a = SubjectContext(
        subject_id="alice", allowed_tenant_ids=("tenant-a",), roles=("reader",)
    )
    subject_b = SubjectContext(
        subject_id="bob", allowed_tenant_ids=("tenant-a",), roles=("reader",)
    )

    await service.retrieve(
        retrieval_service.RetrievalServiceRequest(
            query="refund policy", tenant_id="tenant-a", subject=subject_a
        )
    )
    cached = await service.retrieve(
        retrieval_service.RetrievalServiceRequest(
            query="refund policy", tenant_id="tenant-a", subject=subject_a
        )
    )
    revision = 2
    revision_miss = await service.retrieve(
        retrieval_service.RetrievalServiceRequest(
            query="refund policy", tenant_id="tenant-a", subject=subject_a
        )
    )
    subject_miss = await service.retrieve(
        retrieval_service.RetrievalServiceRequest(
            query="refund policy", tenant_id="tenant-a", subject=subject_b
        )
    )

    assert cached.metadata["cache_hit"] is True
    assert "cache_hit" not in revision_miss.metadata
    assert "cache_hit" not in subject_miss.metadata
    assert searched == ["refund policy", "refund policy", "refund policy"]


class _FakeAcquire:
    def __init__(self, conn: Any) -> None:
        self.conn = conn

    async def __aenter__(self) -> Any:
        return self.conn

    async def __aexit__(self, *_args: Any) -> None:
        return None


class _FakePool:
    def __init__(self, conn: Any) -> None:
        self.conn = conn

    def acquire(self) -> _FakeAcquire:
        return _FakeAcquire(self.conn)


class _UndefinedFunctionError(Exception):
    sqlstate = "42883"


@pytest.mark.asyncio
async def test_sql_lexical_reader_prefers_occurrence_function() -> None:
    occurrence_id = uuid4()

    class Conn:
        calls: list[str]

        def __init__(self) -> None:
            self.calls = []

        async def fetch(self, sql: str, *_args: Any) -> list[dict[str, Any]]:
            self.calls.append(sql)
            return [
                {
                    "child_id": uuid4(),
                    "occurrence_id": occurrence_id,
                    "document_id": uuid4(),
                    "parent_id": uuid4(),
                    "text": "content",
                    "rank": 0.9,
                }
            ]

    conn = Conn()
    rows = await retrieval_service._lexical_search(
        cast(Any, _FakePool(conn)), "tenant-a", "query", 5, "docs"
    )

    assert "rag_lexical_search_occurrences" in conn.calls[0]
    assert rows[0].occurrence_id == occurrence_id


@pytest.mark.asyncio
async def test_sql_semantic_reader_falls_back_to_legacy_function() -> None:
    class Savepoint:
        def __init__(self, conn: Conn) -> None:
            self.conn = conn

        async def __aenter__(self) -> None:
            self.conn.savepoints_started += 1

        async def __aexit__(self, exc_type: object, *_args: Any) -> bool:
            if exc_type is not None:
                self.conn.savepoints_rolled_back += 1
            return False

    class Conn:
        calls: list[str]

        def __init__(self) -> None:
            self.calls = []
            self.savepoints_started = 0
            self.savepoints_rolled_back = 0

        def transaction(self) -> Savepoint:
            return Savepoint(self)

        async def fetch(self, sql: str, *_args: Any) -> list[dict[str, Any]]:
            self.calls.append(sql)
            if "rag_semantic_search_occurrences" in sql:
                raise _UndefinedFunctionError("missing occurrence reader")
            return [
                {
                    "child_id": uuid4(),
                    "document_id": uuid4(),
                    "parent_id": uuid4(),
                    "text": "content",
                    "similarity": 0.9,
                }
            ]

        async def fetchrow(self, *_args: Any) -> None:
            return None

    conn = Conn()
    rows = await retrieval_service._semantic_search(
        cast(Any, _FakePool(conn)), "tenant-a", [0.1, 0.2], 5, "docs"
    )

    assert "rag_semantic_search_occurrences" in conn.calls[0]
    assert "rag_semantic_search(" in conn.calls[1]
    assert conn.savepoints_started == 2
    assert conn.savepoints_rolled_back == 1
    assert rows[0].occurrence_id is None

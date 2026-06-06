# ruff: noqa: E402

"""Regression tests for canonical retrieval service convergence."""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import sys
from types import ModuleType, SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

pytestmark = pytest.mark.slow


class _FakeEncoding:
    def encode(self, text: str) -> list[str]:
        return text.split()

    def decode(self, tokens: list[str]) -> str:
        return " ".join(tokens)


def _install_optional_dependency_stubs() -> None:
    if "tiktoken" not in sys.modules:
        fake_tiktoken = ModuleType("tiktoken")
        fake_tiktoken_any = cast(Any, fake_tiktoken)
        fake_tiktoken_any.encoding_for_model = lambda _model: _FakeEncoding()
        fake_tiktoken_any.get_encoding = lambda _encoding: _FakeEncoding()
        sys.modules["tiktoken"] = fake_tiktoken
    if "python_multipart" not in sys.modules:
        fake_python_multipart = ModuleType("python_multipart")
        cast(Any, fake_python_multipart).__version__ = "0.0.13"
        sys.modules["python_multipart"] = fake_python_multipart


_install_optional_dependency_stubs()

from triple_hybrid_rag.config import RAGConfig  # noqa: E402
from triple_hybrid_rag.retrieval import service as retrieval_service  # noqa: E402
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
        pool=object(),
        policy_svc=object(),
    )

    assert [request.query for request in calls] == ["cli query", "dashboard query"]
    assert calls[0].tenant_id == "tenant-a"
    assert calls[0].collection == "docs"
    assert calls[1].tenant_id == "tenant-a"
    assert calls[1].top_k == 3
    assert "trace-1" in cli_output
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

    service = retrieval_service.CanonicalRetrievalService(
        config=config,
        query_planner=cast(Any, query_planner),
        hyde_generator=hyde,
        query_expander=expander,
        semantic_search_fn=semantic_search,
        eval_gate_status={
            "eval.hyde.retrieval_quality": "passing",
            "eval.query_expansion.retrieval_quality": "passing",
        },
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


def _contains_coroutine(value: Any) -> bool:
    if inspect.iscoroutine(value):
        return True
    if isinstance(value, dict):
        return any(_contains_coroutine(item) for item in value.values())
    if isinstance(value, list | tuple | set):
        return any(_contains_coroutine(item) for item in value)
    return False

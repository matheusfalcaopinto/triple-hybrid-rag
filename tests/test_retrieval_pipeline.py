"""Integration-style tests for retrieval fusion and reranking."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

import triple_hybrid_rag.rag as rag_module
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.core.fusion import RRFFusion
from triple_hybrid_rag.core.local_vrag_reranker import LocalVisualRAGReranker
from triple_hybrid_rag.rag import RAG
from triple_hybrid_rag.types import Modality, QueryPlan, SearchChannel, SearchResult

pytestmark = pytest.mark.usefixtures("local_tiktoken_encoding")


class _FakeTenantTransaction:
    async def __aenter__(self) -> _FakeTenantTransaction:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        return None


class _FakeTenantConnection:
    def transaction(self) -> _FakeTenantTransaction:
        return _FakeTenantTransaction()

    async def execute(self, *_args: Any) -> str:
        return "OK"

    async def fetchval(self, *_args: Any) -> bool:
        return False

    async def fetch(self, sql: str, *args: Any) -> list[Any]:
        if "SELECT d.id AS document_id FROM rag_documents d" in sql:
            return [{"document_id": document_id} for document_id in args[2]]
        return []

    async def fetchrow(self, *_args: Any) -> None:
        return None


class _FakeTenantPool:
    @asynccontextmanager
    async def acquire(self):
        yield _FakeTenantConnection()


class _FakeEmbedder:
    def __init__(self) -> None:
        self.embed_query = AsyncMock(return_value=[0.1, 0.2])


def _use_fake_embedder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rag_module, "get_embedder", lambda _config: _FakeEmbedder())


class _FakeGraphStore:
    def __init__(self, expected: list[SearchResult]) -> None:
        self.expected = expected
        self.calls: list[dict[str, Any]] = []

    async def search_graph(
        self, query: str, *, tenant_id: str, top_k: int, filters: dict[str, Any]
    ) -> list[SearchResult]:
        self.calls.append(
            {"query": query, "tenant_id": tenant_id, "top_k": top_k, "filters": filters}
        )
        return self.expected

    async def close(self) -> None:
        return None


def _make_result(text: str, channel: SearchChannel) -> SearchResult:
    return SearchResult(
        chunk_id=uuid4(),
        parent_id=uuid4(),
        document_id=uuid4(),
        text=text,
        page=1,
        modality=Modality.TEXT,
        source_channel=channel,
    )


def test_rrf_fusion_combines_channels() -> None:
    config = RAGConfig(rag_denoise_enabled=False, rag_safety_threshold=0.0)
    fusion = RRFFusion(config)

    lexical = [_make_result("lexical", SearchChannel.LEXICAL)]
    semantic = [_make_result("semantic", SearchChannel.SEMANTIC)]

    plan = QueryPlan(
        original_query="test",
        keywords=["test"],
        semantic_query_text="test",
        weights={"lexical": 1.0, "semantic": 1.0, "graph": 0.0},
    )

    fused = fusion.fuse(
        lexical_results=lexical,
        semantic_results=semantic,
        graph_results=[],
        query_plan=plan,
        top_k=5,
        apply_safety=False,
        apply_denoise=False,
    )

    assert len(fused) == 2
    assert all(result.rrf_score > 0 for result in fused)
    source_channels = [set(result.metadata.get("source_channels", [])) for result in fused]
    assert {"lexical"} in source_channels
    assert {"semantic"} in source_channels


def test_rag_uses_configured_local_vrag_reranker() -> None:
    config = RAGConfig(
        _env_file=None,
        rag_embed_provider="local",
        rag_rerank_provider="local_vrag",
    )

    rag = RAG(config)

    assert isinstance(rag.reranker, LocalVisualRAGReranker)


@pytest.mark.asyncio
async def test_rag_retrieve_reranks_results(monkeypatch: pytest.MonkeyPatch) -> None:
    config = RAGConfig(
        _env_file=None,
        rag_config_toml_path="",
        rag_lexical_enabled=True,
        rag_semantic_enabled=True,
        rag_graph_enabled=False,
        rag_rerank_enabled=True,
        rag_denoise_enabled=False,
        rag_safety_threshold=0.0,
    )
    _use_fake_embedder(monkeypatch)
    rag = RAG(config)

    plan = QueryPlan(
        original_query="hello",
        keywords=["hello"],
        semantic_query_text="hello",
        lexical_top_k=2,
        semantic_top_k=2,
        graph_top_k=0,
        weights={"lexical": 1.0, "semantic": 1.0, "graph": 0.0},
    )

    rag.query_planner.plan = AsyncMock(return_value=plan)
    rag.embedder.embed_query = AsyncMock(return_value=[0.1, 0.2])

    lexical = [_make_result("lexical", SearchChannel.LEXICAL)]
    semantic = [_make_result("semantic", SearchChannel.SEMANTIC)]

    monkeypatch.setattr(rag_module, "_lexical_search", AsyncMock(return_value=lexical))
    monkeypatch.setattr(rag_module, "_semantic_search", AsyncMock(return_value=semantic))
    monkeypatch.setattr(rag, "_get_pool", AsyncMock(return_value=None))
    monkeypatch.setattr(
        rag_module, "_expand_to_parents", AsyncMock(side_effect=lambda _pool, results: results)
    )
    rag.reranker.rerank = AsyncMock(return_value=[0.1, 0.9])

    result = await rag.retrieve("hello")

    assert len(result.results) == 2
    assert result.results[0].rerank_score == 0.9
    assert result.results[0].text == "semantic"
    assert result.results[1].rerank_score == 0.1


@pytest.mark.asyncio
async def test_rag_retrieve_embeds_queries_with_query_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = RAGConfig(
        _env_file=None,
        rag_config_toml_path="",
        rag_lexical_enabled=False,
        rag_semantic_enabled=True,
        rag_graph_enabled=False,
        rag_rerank_enabled=False,
        rag_denoise_enabled=False,
        rag_safety_threshold=0.0,
    )
    _use_fake_embedder(monkeypatch)
    rag = RAG(config)
    plan = QueryPlan(
        original_query="hello",
        keywords=["hello"],
        semantic_query_text="planned query",
        lexical_top_k=0,
        semantic_top_k=2,
        graph_top_k=0,
        weights={"lexical": 0.0, "semantic": 1.0, "graph": 0.0},
    )

    rag.query_planner.plan = AsyncMock(return_value=plan)
    rag.embedder.embed_query = AsyncMock(return_value=[0.9, 0.1])
    rag.embedder.embed_text = AsyncMock(side_effect=AssertionError("embed_text is for documents"))

    semantic = [_make_result("semantic", SearchChannel.SEMANTIC)]
    semantic_search = AsyncMock(return_value=semantic)
    monkeypatch.setattr(rag_module, "_semantic_search", semantic_search)
    monkeypatch.setattr(rag, "_get_pool", AsyncMock(return_value=None))
    monkeypatch.setattr(
        rag_module, "_expand_to_parents", AsyncMock(side_effect=lambda _pool, results: results)
    )

    result = await rag.retrieve("hello")

    rag.embedder.embed_query.assert_awaited_once_with("planned query")
    rag.embedder.embed_text.assert_not_awaited()
    semantic_search.assert_awaited_once()
    assert result.semantic_results == semantic


@pytest.mark.asyncio
async def test_graph_search_sql_baseline_bypasses_puppygraph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = RAGConfig(
        _env_file=None,
        rag_config_toml_path="",
        rag_graph_enabled=True,
        rag_graph_backend="sql_fallback",
        rag_graph_store_provider="postgres",
    )
    _use_fake_embedder(monkeypatch)
    rag = RAG(config, pool=_FakeTenantPool())
    expected = [_make_result("graph", SearchChannel.GRAPH)]
    graph_store = _FakeGraphStore(expected)
    factory_calls: list[dict[str, Any]] = []

    def fake_create_graph_store(**kwargs: Any) -> _FakeGraphStore:
        factory_calls.append(dict(kwargs))
        return graph_store

    import triple_hybrid_rag.providers as providers

    monkeypatch.setattr(providers, "create_graph_store", fake_create_graph_store)

    result = await rag._graph_search(
        QueryPlan(
            original_query="risk",
            keywords=["risk"],
            cypher_query="MATCH (n) RETURN n",
            graph_top_k=3,
        ),
        "tenant-a",
    )

    assert result == expected
    assert rag.graph_client is None
    assert factory_calls[0]["provider_name"] == "postgres"
    assert factory_calls[0]["tenant_id"] == "tenant-a"
    assert graph_store.calls[0]["filters"]["keywords"] == ["risk"]


@pytest.mark.asyncio
async def test_graph_search_uses_puppygraph_when_explicitly_selected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = RAGConfig(
        _env_file=None,
        rag_config_toml_path="",
        rag_graph_enabled=True,
        rag_graph_backend="puppygraph",
        rag_graph_store_provider="puppygraph",
    )
    _use_fake_embedder(monkeypatch)
    rag = RAG(config, pool=_FakeTenantPool())
    expected = [_make_result("graph", SearchChannel.GRAPH)]
    graph_store = _FakeGraphStore(expected)
    factory_calls: list[dict[str, Any]] = []

    def fake_create_graph_store(**kwargs: Any) -> _FakeGraphStore:
        factory_calls.append(dict(kwargs))
        return graph_store

    import triple_hybrid_rag.providers as providers

    monkeypatch.setattr(providers, "create_graph_store", fake_create_graph_store)

    result = await rag._graph_search(
        QueryPlan(original_query="risk", keywords=["risk"], graph_top_k=3), "tenant-a"
    )

    assert result == expected
    assert factory_calls[0]["provider_name"] == "puppygraph"
    assert factory_calls[0]["tenant_id"] == "tenant-a"
    assert graph_store.calls[0]["query"] == "risk"
    assert graph_store.calls[0]["top_k"] >= 3

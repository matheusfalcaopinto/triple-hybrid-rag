from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.retrieval import service as retrieval_service
from triple_hybrid_rag.types import QueryPlan, SearchChannel, SearchResult


class _NoopConnection:
    async def fetch(self, _sql: str, *args: Any) -> list[dict[str, Any]]:
        return [{"document_id": identifier} for identifier in args[2]]

    async def fetchrow(self, *_args: Any, **_kwargs: Any) -> None:
        return None


class _NoopPool:
    @asynccontextmanager
    async def acquire(self):
        yield _NoopConnection()


class _GraphStore:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, int, dict[str, Any]]] = []

    async def search_graph(
        self,
        query: str,
        *,
        tenant_id: str,
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        filters = dict(filters or {})
        self.calls.append((query, tenant_id, top_k, filters))
        if tenant_id != "tenant-a":
            return []
        result = SearchResult(
            chunk_id=uuid4(),
            parent_id=uuid4(),
            document_id=uuid4(),
            text="graph provider result",
            source_channel=SearchChannel.GRAPH,
            metadata={"tenant_id": tenant_id, "provider": "injected"},
        )
        result.graph_score = 0.8
        return [result]


@pytest.mark.asyncio
async def test_canonical_graph_path_uses_injected_store_with_tenant_scope() -> None:
    graph_store = _GraphStore()
    service = retrieval_service.CanonicalRetrievalService(
        config=RAGConfig(
            _env_file=None,
            rag_graph_top_k=5,
            rag_runtime_max_graph_depth=3,
            rag_runtime_provider_timeout_ms=4200,
        ),  # type: ignore[call-arg]
        graph_store=graph_store,
    )

    results = await service._graph_candidates(
        QueryPlan(keywords=["refund"], graph_top_k=2),
        "refund policy",
        "tenant-a",
        "policies",
    )
    other_tenant = await service._graph_candidates(
        QueryPlan(keywords=["refund"], graph_top_k=2),
        "refund policy",
        "tenant-b",
        "policies",
    )

    assert [result.text for result in results] == ["graph provider result"]
    assert other_tenant == []
    assert graph_store.calls[0] == (
        "refund policy",
        "tenant-a",
        5,
        {
            "tenant_id": "tenant-a",
            "namespace": "tenant:tenant-a",
            "keywords": ["refund"],
            "collection": "policies",
            "max_depth": 3,
            "timeout_seconds": 4.2,
            "temporal_decay_reference_timestamp": None,
        },
    )
    assert graph_store.calls[1][1] == "tenant-b"


@pytest.mark.asyncio
async def test_canonical_graph_path_resolves_configured_provider_through_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[dict[str, Any]] = []
    graph_store = _GraphStore()

    def fake_create_graph_store(**kwargs: Any) -> _GraphStore:
        created.append(kwargs)
        return graph_store

    import triple_hybrid_rag.providers as providers

    monkeypatch.setattr(providers, "create_graph_store", fake_create_graph_store)
    service = retrieval_service.CanonicalRetrievalService(
        config=RAGConfig(_env_file=None, rag_graph_store_provider="networkx"),  # type: ignore[call-arg]
        pool=_NoopPool(),  # factory seam receives a tenant-scoped wrapper; no DB IO in this test
    )

    results = await service._graph_candidates(
        QueryPlan(keywords=["alpha"], graph_top_k=1),
        "alpha",
        "tenant-a",
    )

    assert results
    assert created[0]["provider_name"] == "networkx"
    assert created[0]["tenant_id"] == "tenant-a"
    assert created[0]["metadata"]["pool"].tenant_id == "tenant-a"


@pytest.mark.asyncio
@pytest.mark.parametrize("callback", [False, True])
async def test_graph_collection_is_checked_against_persisted_tenant_membership(callback) -> None:
    allowed, other_collection, other_tenant = [
        SearchResult(text=name) for name in ("allowed", "other collection", "other tenant")
    ]

    class BroadStore:
        async def search_graph(self, *_args: Any, **_kwargs: Any) -> list[SearchResult]:
            return [allowed, other_collection, other_tenant]

    class Connection:
        async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
            assert "rag_document_collections" in sql
            assert args[0:2] == ("tenant-a", "policies")
            assert set(args[2]) == {
                allowed.document_id,
                other_collection.document_id,
                other_tenant.document_id,
            }
            return [{"document_id": allowed.document_id}]

    class Pool:
        @asynccontextmanager
        async def acquire(self):
            yield Connection()

    service = retrieval_service.CanonicalRetrievalService(
        config=RAGConfig(_env_file=None),  # type: ignore[call-arg]
        pool=Pool(),
        graph_store=None if callback else BroadStore(),
        graph_search_fn=BroadStore().search_graph if callback else None,
    )
    results = await service._graph_candidates(
        QueryPlan(keywords=["alpha"], graph_top_k=3), "alpha", "tenant-a", "policies"
    )
    assert results == [allowed]


@pytest.mark.parametrize("legacy", [False, True])
async def test_graph_callback_preserves_legacy_signature_and_passes_available_scope(legacy):
    calls = []
    result = SearchResult(text="allowed", metadata={"tenant_id": "tenant-a"})
    other = SearchResult(text="other", metadata={"tenant_id": "tenant-b"})
    if legacy:

        def callback(query, *, top_k):
            calls.append((query, top_k))
            return [result, other]
    else:

        def callback(query, *, top_k, tenant_id, collection):
            calls.append((query, top_k, tenant_id, collection))
            return [result, other]

    service = retrieval_service.CanonicalRetrievalService(
        config=RAGConfig(_env_file=None), graph_search_fn=callback
    )
    results = await service._graph_candidates(
        QueryPlan(graph_top_k=3), "alpha", "tenant-a", "policies"
    )
    assert results == [result]
    assert calls == [("alpha", 3)] if legacy else calls == [("alpha", 3, "tenant-a", "policies")]


@pytest.mark.parametrize("channel", ["lexical", "semantic", "sparse", "memory"])
async def test_injected_search_receives_scope_and_excludes_foreign_tenant(channel):
    calls = []

    def callback(query, *, top_k, tenant_id, collection):
        calls.append((query, top_k, tenant_id, collection))
        return [
            SearchResult(text="allowed", metadata={"tenant_id": "tenant-a"}),
            SearchResult(text="foreign", metadata={"tenant_id": "tenant-b"}),
        ]

    service = retrieval_service.CanonicalRetrievalService(
        config=RAGConfig(_env_file=None, rag_splade_enabled=False),
        **{f"{channel}_search_fn": callback},
    )
    plan = QueryPlan(keywords=["alpha"], lexical_top_k=3, semantic_top_k=3)
    if channel in {"lexical", "sparse"}:
        results = await service._lexical_candidates(plan, "alpha", [], "tenant-a", "policies")
    else:
        results = await service._semantic_candidates("alpha", [], plan, "tenant-a", "policies")
    assert [result.text for result in results] == ["allowed"]
    assert calls == [("alpha", 3, "tenant-a", "policies")]

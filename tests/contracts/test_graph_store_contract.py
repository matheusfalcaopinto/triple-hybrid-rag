from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any
from uuid import uuid4

import pytest

from triple_hybrid_rag.contracts import ArtifactKind, GraphStoreProtocol
from triple_hybrid_rag.graph.backends import (
    GraphBackendError,
    Neo4jGraphStore,
    SQLGraphStoreAdapter,
)
from triple_hybrid_rag.providers import (
    ProviderConfigurationError,
    build_default_provider_registry,
    create_graph_store,
)


class FakeRow(dict[str, Any]):
    def get(self, key: str, default: Any = None) -> Any:
        return super().get(key, default)


class FakeConnection:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows: list[dict[str, Any]] = rows
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    async def fetch(self, sql: str, *args: Any) -> list[FakeRow]:
        self.calls.append((sql, args))
        tenant_id = str(args[0])
        return [FakeRow(row) for row in self.rows if row["tenant_id"] == tenant_id]


class FakePool:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.connection: FakeConnection = FakeConnection(rows)

    @asynccontextmanager
    async def acquire(self):
        yield self.connection


@pytest.mark.asyncio
async def test_neighborhood_is_tenant_scoped() -> None:
    tenant_a_source = uuid4()
    tenant_b_source = uuid4()
    pool = FakePool(
        [
            _edge_row("tenant-a", tenant_a_source, uuid4(), "SharedName"),
            _edge_row("tenant-b", tenant_b_source, uuid4(), "SharedName"),
        ]
    )
    store = SQLGraphStoreAdapter(pool)

    edges = await store.neighborhood(str(tenant_a_source), tenant_id="tenant-a", radius=2, limit=10)

    assert isinstance(store, GraphStoreProtocol)
    assert {edge.tenant_id for edge in edges} == {"tenant-a"}
    assert all(edge.metadata["name"] == "SharedName" for edge in edges)
    assert all("tenant-b" not in edge.edge_id for edge in edges)
    sql, args = pool.connection.calls[0]
    assert "WHERE r.tenant_id = $1" in sql
    assert args[0] == "tenant-a"


@pytest.mark.asyncio
async def test_graph_store_rejects_cross_tenant_filter_before_io() -> None:
    pool = FakePool([])
    store = SQLGraphStoreAdapter(pool)

    with pytest.raises(GraphBackendError, match="tenant namespace mismatch"):
        await store.search_graph(
            "refund",
            tenant_id="tenant-a",
            top_k=3,
            filters={"tenant_id": "tenant-b"},
        )

    assert pool.connection.calls == []


def test_postgres_graph_factory_requires_explicit_pool() -> None:
    registry = build_default_provider_registry()

    with pytest.raises(ProviderConfigurationError, match=r"metadata\['pool'\]"):
        _ = create_graph_store(provider_name="postgres", registry=registry)


def test_neo4j_factory_is_registered_but_lazy_without_sdk_import() -> None:
    registry = build_default_provider_registry()
    graph = create_graph_store(
        provider_name="neo4j",
        registry=registry,
        no_network=False,
        metadata={"client": _Neo4jClient()},
    )

    assert isinstance(graph, Neo4jGraphStore)
    assert isinstance(graph, GraphStoreProtocol)


@pytest.mark.asyncio
async def test_neo4j_scaffold_requires_explicit_client() -> None:
    graph = Neo4jGraphStore()

    with pytest.raises(GraphBackendError, match="NEO4J_URI"):
        _ = await graph.search_graph("refund", tenant_id="tenant-a", top_k=1)


@pytest.mark.asyncio
async def test_evidence_for_owner_is_tenant_scoped() -> None:
    relation_id = uuid4()
    pool = FakePool([_edge_row("tenant-a", uuid4(), uuid4(), "Alpha", relation_id=relation_id)])
    store = SQLGraphStoreAdapter(pool)

    evidence = await store.evidence_for_owner(
        tenant_id="tenant-a",
        owner_type=ArtifactKind.RELATION,
        owner_id=str(relation_id),
    )

    assert evidence
    assert evidence[0].tenant_id == "tenant-a"
    assert evidence[0].owner_id == str(relation_id)
    assert pool.connection.calls[0][1][:2] == ("tenant-a", str(relation_id))


class _Neo4jClient:
    async def search_graph(
        self,
        query: str,
        *,
        tenant_id: str,
        top_k: int,
        filters: dict[str, Any],
    ) -> list[dict[str, Any]]:
        del query, filters
        return [{"id": f"{tenant_id}-graph-result", "text": "graph:neo4j", "score": 1.0}][:top_k]

    async def evidence_for_owner(
        self,
        *,
        tenant_id: str,
        owner_type: ArtifactKind,
        owner_id: str,
    ) -> list[Any]:
        del tenant_id, owner_type, owner_id
        return []

    async def neighborhood(self, *args: Any, **kwargs: Any) -> list[Any]:
        del args, kwargs
        return []

    async def find_paths(self, *args: Any, **kwargs: Any) -> list[Any]:
        del args, kwargs
        return []

    async def temporal_slice(self, *args: Any, **kwargs: Any) -> list[Any]:
        del args, kwargs
        return []


def _edge_row(
    tenant_id: str,
    subject_id: Any,
    object_id: Any,
    name: str,
    *,
    relation_id: Any | None = None,
    created_at: datetime | None = None,
) -> dict[str, Any]:
    row_id = relation_id or uuid4()
    return {
        "id": row_id,
        "tenant_id": tenant_id,
        "subject_entity_id": subject_id,
        "object_entity_id": object_id,
        "relation_type": "RELATED_TO",
        "confidence": 0.9,
        "document_id": uuid4(),
        "source_parent_id": uuid4(),
        "created_at": created_at or datetime(2026, 1, 10, 12, 0, 0),
        "metadata": {"name": name, "tenant_id": tenant_id},
    }

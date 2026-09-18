from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime
from types import SimpleNamespace
from typing import Any, cast
from uuid import UUID, uuid4

import pytest

from triple_hybrid_rag.contracts import ArtifactKind, GraphStoreProtocol
from triple_hybrid_rag.graph.backends import (
    GraphBackendError,
    GraphEdge,
    GraphNode,
    Neo4jGraphStore,
    NetworkXGraphStoreAdapter,
    PuppyGraphStoreAdapter,
    SQLGraphStoreAdapter,
    TigerGraphStoreAdapter,
)
from triple_hybrid_rag.graph.networkx_traversal import (
    NetworkXEntityRecord,
    NetworkXGraphTraversal,
    NetworkXRelationRecord,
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


def test_named_graph_factories_are_registered() -> None:
    registry = build_default_provider_registry()

    assert {"postgres", "neo4j", "puppygraph", "tigergraph", "networkx"}.issubset(
        registry.allowed_values("graph_store")
    )


def test_puppygraph_factory_returns_protocol_adapter_with_injected_client() -> None:
    registry = build_default_provider_registry()
    graph = create_graph_store(
        provider_name="puppygraph",
        registry=registry,
        metadata={"client": _PuppyGraphClient()},
    )

    assert isinstance(graph, PuppyGraphStoreAdapter)
    assert isinstance(graph, GraphStoreProtocol)


@pytest.mark.asyncio
async def test_puppygraph_adapter_search_is_tenant_scoped_and_explicit() -> None:
    graph = PuppyGraphStoreAdapter(_PuppyGraphClient())

    results = await graph.search_graph(
        "refund",
        tenant_id="tenant-a",
        top_k=2,
        filters={"namespace": "tenant:tenant-a"},
    )

    assert [result.text for result in results] == ["graph:puppygraph"]
    assert results[0].metadata["provider"] == "puppygraph"

    with pytest.raises(GraphBackendError, match="tenant namespace mismatch"):
        await graph.search_graph(
            "refund",
            tenant_id="tenant-a",
            top_k=2,
            filters={"tenant_id": "tenant-b"},
        )


def test_tigergraph_factory_returns_protocol_adapter_with_injected_client() -> None:
    registry = build_default_provider_registry()
    graph = create_graph_store(
        provider_name="tigergraph",
        registry=registry,
        metadata={"client": _TigerGraphClient()},
    )

    assert isinstance(graph, TigerGraphStoreAdapter)
    assert isinstance(graph, GraphStoreProtocol)


@pytest.mark.asyncio
async def test_tigergraph_adapter_search_uses_tenant_scoped_gsql_query() -> None:
    client = _TigerGraphClient()
    graph = TigerGraphStoreAdapter(client, search_query_name="tenant_chunk_search")

    results = await graph.search_graph(
        "refund",
        tenant_id="tenant-a",
        top_k=1,
        filters={"namespace": "tenant:tenant-a"},
    )

    assert client.calls == [
        ("tenant_chunk_search", "tenant-a", {"query": "refund", "keywords": ["refund"], "limit": 1})
    ]
    assert results[0].text == "graph:tigergraph"
    assert results[0].metadata["provider"] == "tigergraph"


def test_networkx_factory_returns_protocol_adapter_without_network() -> None:
    registry = build_default_provider_registry()
    graph = cast(
        NetworkXGraphStoreAdapter,
        create_graph_store(
            provider_name="networkx",
            registry=registry,
            metadata={
                "entities": [
                    NetworkXEntityRecord("tenant-a", "alpha"),
                    NetworkXEntityRecord("tenant-a", "beta"),
                    NetworkXEntityRecord("tenant-b", "alpha"),
                    NetworkXEntityRecord("tenant-b", "gamma"),
                ],
                "relations": [
                    NetworkXRelationRecord("tenant-a", "rel-a", "alpha", "beta"),
                    NetworkXRelationRecord("tenant-b", "rel-b", "alpha", "gamma"),
                ],
            },
        ),
    )

    assert isinstance(graph, NetworkXGraphStoreAdapter)
    assert isinstance(graph, GraphStoreProtocol)


@pytest.mark.asyncio
async def test_networkx_adapter_search_keeps_tenants_separate() -> None:
    registry = build_default_provider_registry()
    graph = cast(
        NetworkXGraphStoreAdapter,
        create_graph_store(
            provider_name="networkx",
            registry=registry,
            metadata={
                "entities": [
                    NetworkXEntityRecord("tenant-a", "alpha"),
                    NetworkXEntityRecord("tenant-a", "beta"),
                    NetworkXEntityRecord("tenant-b", "alpha"),
                    NetworkXEntityRecord("tenant-b", "gamma"),
                ],
                "relations": [
                    NetworkXRelationRecord("tenant-a", "rel-a", "alpha", "beta"),
                    NetworkXRelationRecord("tenant-b", "rel-b", "alpha", "gamma"),
                ],
            },
        ),
    )

    tenant_a = await graph.search_graph("alpha", tenant_id="tenant-a", top_k=3)
    tenant_b = await graph.search_graph("alpha", tenant_id="tenant-b", top_k=3)

    assert [result.metadata["entity_id"] for result in tenant_a] == ["beta"]
    assert [result.metadata["entity_id"] for result in tenant_b] == ["gamma"]


@pytest.mark.asyncio
async def test_neo4j_scaffold_requires_explicit_client() -> None:
    graph = Neo4jGraphStore()

    with pytest.raises(GraphBackendError, match="NEO4J_URI"):
        _ = await graph.search_graph("refund", tenant_id="tenant-a", top_k=1)


@pytest.mark.asyncio
async def test_evidence_for_owner_is_tenant_scoped() -> None:
    relation_id = uuid4()
    chunk_id = uuid4()
    pool = FakePool(
        [
            _edge_row(
                "tenant-a",
                uuid4(),
                uuid4(),
                "Alpha",
                relation_id=relation_id,
                child_chunk_id=chunk_id,
            )
        ]
    )
    store = SQLGraphStoreAdapter(pool)

    evidence = await store.evidence_for_owner(
        tenant_id="tenant-a",
        owner_type=ArtifactKind.RELATION,
        owner_id=str(relation_id),
    )

    assert evidence
    assert evidence[0].tenant_id == "tenant-a"
    assert evidence[0].owner_id == str(relation_id)
    assert evidence[0].chunk_id == str(chunk_id)
    assert pool.connection.calls[0][1][:2] == ("tenant-a", str(relation_id))


@pytest.mark.asyncio
async def test_evidence_for_owner_does_not_fabricate_child_chunk_from_parent() -> None:
    relation_id = uuid4()
    pool = FakePool([_edge_row("tenant-a", uuid4(), uuid4(), "Alpha", relation_id=relation_id)])
    store = SQLGraphStoreAdapter(pool)

    evidence = await store.evidence_for_owner(
        tenant_id="tenant-a",
        owner_type=ArtifactKind.RELATION,
        owner_id=str(relation_id),
    )

    assert evidence == []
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


class _Neo4jDashboardClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def execute_query(
        self, query: str, parameters_: dict[str, Any], database_: str
    ) -> tuple[list[dict[str, Any]], None, None]:
        del database_
        self.calls.append((query, dict(parameters_)))
        return (
            [
                {
                    "node": {
                        "id": "neo-node-a",
                        "tenant_id": parameters_["tenant_id"],
                        "name": "Neo Node",
                        "entity_type": "ORG",
                        "metadata": {"obsidian": {"vault_id": "vault-a"}},
                    },
                    "mention_count": 4,
                }
            ],
            None,
            None,
        )


class _PuppyGraphClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def query_cypher(self, cypher: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        self.calls.append((cypher, params))
        assert params["tenant_id"] == "tenant-a"
        normalized = " ".join(cypher.lower().split())
        if "return e as node" in normalized:
            return [
                {
                    "node": {
                        "id": "puppy-node-a",
                        "tenant_id": "tenant-a",
                        "name": "Puppy Node",
                        "entity_type": "ORG",
                        "metadata": {"obsidian": {"vault_id": "vault-a"}},
                    },
                    "mention_count": 2,
                }
            ]
        if "return r as edge" in normalized:
            return [
                {
                    "edge": {
                        "id": "puppy-edge-a",
                        "tenant_id": "tenant-a",
                        "relation_type": "SUPPORTS",
                        "confidence": 0.8,
                        "document_id": str(uuid4()),
                        "metadata": {"obsidian": {"vault_id": "vault-a"}},
                    },
                    "source": {"id": "puppy-node-a", "tenant_id": "tenant-a"},
                    "target": {"id": "puppy-node-b", "tenant_id": "tenant-a"},
                }
            ]
        return [
            {
                "chunk_id": str(uuid4()),
                "parent_id": str(uuid4()),
                "document_id": str(uuid4()),
                "text": "graph:puppygraph",
                "graph_score": 1.0,
            }
        ]

    def _record_to_search_result(self, record: dict[str, Any]) -> Any:
        from triple_hybrid_rag.types import SearchChannel, SearchResult

        result = SearchResult(
            chunk_id=UUID(str(record["chunk_id"])),
            parent_id=UUID(str(record["parent_id"])),
            document_id=UUID(str(record["document_id"])),
            text=str(record["text"]),
            graph_score=float(record["graph_score"]),
            source_channel=SearchChannel.GRAPH,
        )
        return result

    async def close(self) -> None:
        return None


class _TigerGraphClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    async def execute_gsql(self, query_name: str, *, tenant_id: str, params: dict[str, Any]) -> Any:
        self.calls.append((query_name, tenant_id, dict(params)))
        if query_name == "list_dashboard_nodes":
            return SimpleNamespace(
                data={
                    "results": [
                        {
                            "id": "tg-node-a",
                            "tenant_id": tenant_id,
                            "name": "Tiger Node",
                            "entity_type": "ORG",
                            "metadata": {"obsidian": {"vault_id": "vault-a"}},
                        }
                    ]
                }
            )
        if query_name == "list_dashboard_edges":
            return SimpleNamespace(
                data={
                    "results": [
                        {
                            "id": "tg-edge-a",
                            "tenant_id": tenant_id,
                            "source_id": "tg-node-a",
                            "target_id": "tg-node-b",
                            "relation_type": "SUPPORTS",
                            "confidence": 0.7,
                            "metadata": {"obsidian": {"vault_id": "vault-a"}},
                        }
                    ]
                }
            )
        return SimpleNamespace(
            data={
                "results": [
                    {
                        "chunk_id": str(uuid4()),
                        "parent_id": str(uuid4()),
                        "document_id": str(uuid4()),
                        "text": "graph:tigergraph",
                        "score": 0.75,
                    }
                ]
            }
        )

    async def close(self) -> None:
        return None


def _edge_row(
    tenant_id: str,
    subject_id: Any,
    object_id: Any,
    name: str,
    *,
    relation_id: Any | None = None,
    created_at: datetime | None = None,
    child_chunk_id: Any | None = None,
) -> dict[str, Any]:
    row_id = relation_id or uuid4()
    metadata = {"name": name, "tenant_id": tenant_id}
    if child_chunk_id is not None:
        metadata["chunk_id"] = str(child_chunk_id)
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
        "metadata": metadata,
    }


@pytest.mark.asyncio
async def test_neo4j_adapter_lists_dashboard_nodes_with_tenant_filters() -> None:
    client = _Neo4jDashboardClient()
    graph = Neo4jGraphStore(client=client)

    nodes = await graph.list_nodes(
        tenant_id="tenant-a",
        limit=5,
        filters={"namespace": "tenant:tenant-a", "entity_type": "ORG", "vault_id": "vault-a"},
    )

    assert nodes == [
        GraphNode(
            node_id="neo-node-a",
            tenant_id="tenant-a",
            name="Neo Node",
            entity_type="ORG",
            metadata={"obsidian": {"vault_id": "vault-a"}, "mentions": 4},
        )
    ]
    assert client.calls[0][1] == {
        "tenant_id": "tenant-a",
        "entity_type": "ORG",
        "vault_id": "vault-a",
        "limit": 5,
    }


@pytest.mark.asyncio
async def test_puppygraph_adapter_lists_dashboard_nodes_and_edges_with_filters() -> None:
    client = _PuppyGraphClient()
    graph = PuppyGraphStoreAdapter(client)

    nodes = await graph.list_nodes(
        tenant_id="tenant-a",
        limit=5,
        filters={"namespace": "tenant:tenant-a", "entity_type": "ORG", "vault_id": "vault-a"},
    )
    edges = await graph.temporal_slice(
        tenant_id="tenant-a",
        start_time=datetime(2026, 1, 1),
        end_time=datetime(2026, 1, 2),
        limit=5,
        filters={
            "namespace": "tenant:tenant-a",
            "relation_type": "SUPPORTS",
            "vault_id": "vault-a",
        },
    )

    assert nodes[0].node_id == "puppy-node-a"
    assert nodes[0].metadata["mentions"] == 2
    assert edges[0].edge_id == "puppy-edge-a"
    assert edges[0].source_id == "puppy-node-a"
    assert edges[0].target_id == "puppy-node-b"
    assert client.calls[0][1]["entity_type"] == "ORG"
    assert client.calls[1][1]["relation_type"] == "SUPPORTS"


@pytest.mark.asyncio
async def test_tigergraph_adapter_lists_dashboard_nodes_and_edges_with_named_queries() -> None:
    client = _TigerGraphClient()
    graph = TigerGraphStoreAdapter(client)

    nodes = await graph.list_nodes(
        tenant_id="tenant-a",
        limit=3,
        filters={"namespace": "tenant:tenant-a", "entity_type": "ORG", "vault_id": "vault-a"},
    )
    edges = await graph.temporal_slice(
        tenant_id="tenant-a",
        start_time=datetime(2026, 1, 1),
        end_time=datetime(2026, 1, 2),
        limit=3,
        filters={
            "namespace": "tenant:tenant-a",
            "relation_type": "SUPPORTS",
            "vault_id": "vault-a",
        },
    )

    assert nodes[0].node_id == "tg-node-a"
    assert edges[0].edge_id == "tg-edge-a"
    assert client.calls[0][0] == "list_dashboard_nodes"
    assert client.calls[0][2]["entity_type"] == "ORG"
    assert client.calls[1][0] == "list_dashboard_edges"
    assert client.calls[1][2]["relation_type"] == "SUPPORTS"


@pytest.mark.asyncio
async def test_networkx_adapter_lists_dashboard_nodes_and_edges_without_cross_tenant_data() -> None:
    graph = NetworkXGraphStoreAdapter(
        NetworkXGraphTraversal(
            entities=[
                NetworkXEntityRecord("tenant-a", "alpha", "Alpha", {"entity_type": "ORG"}),
                NetworkXEntityRecord("tenant-a", "beta", "Beta", {"entity_type": "PERSON"}),
                NetworkXEntityRecord("tenant-b", "gamma", "Gamma", {"entity_type": "ORG"}),
            ],
            relations=[
                NetworkXRelationRecord("tenant-a", "rel-a", "alpha", "beta", "SUPPORTS", 0.8),
                NetworkXRelationRecord("tenant-b", "rel-b", "gamma", "alpha", "SUPPORTS", 0.9),
            ],
        )
    )

    nodes = await graph.list_nodes(tenant_id="tenant-a", limit=10)
    edges = await graph.temporal_slice(
        tenant_id="tenant-a",
        start_time=datetime(2026, 1, 1),
        end_time=datetime(2026, 1, 2),
        limit=10,
        filters={"relation_type": "SUPPORTS"},
    )

    assert [node.node_id for node in nodes] == ["alpha", "beta"]
    assert edges == [
        GraphEdge(
            edge_id="rel-a",
            tenant_id="tenant-a",
            source_id="alpha",
            target_id="beta",
            relation_type="SUPPORTS",
            confidence=0.8,
        )
    ]


def test_runtime_graph_config_accepts_named_dashboard_backends() -> None:
    from triple_hybrid_rag.config import RAGConfig

    for provider in ("postgres", "neo4j", "puppygraph", "tigergraph", "networkx"):
        config = RAGConfig(
            _env_file=None,  # type: ignore[call-arg]
            rag_graph_backend=provider,
            rag_graph_store_provider=provider,
        )
        assert config.rag_graph_backend == provider
        assert config.rag_graph_store_provider == provider

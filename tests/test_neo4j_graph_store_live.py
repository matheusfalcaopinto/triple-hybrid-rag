from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta

import pytest

from triple_hybrid_rag.graph.backends import GraphEdge, GraphNode, Neo4jGraphStore

pytestmark = pytest.mark.integration


@pytest.mark.asyncio
async def test_live_neo4j_graph_store_dashboard_and_traversal_are_tenant_scoped() -> None:
    if os.getenv("THR_RUN_LIVE_NEO4J_GRAPH") != "1":
        pytest.skip("set THR_RUN_LIVE_NEO4J_GRAPH=1 to run against an isolated Neo4j service")
    graph = Neo4jGraphStore(
        uri=os.getenv("THR_NEO4J_TEST_URI", "bolt://127.0.0.1:17687"),
        username=os.getenv("THR_NEO4J_TEST_USERNAME", "neo4j"),
        password=os.getenv("THR_NEO4J_TEST_PASSWORD", "thrcompletionpass"),
        database=os.getenv("THR_NEO4J_TEST_DATABASE", "neo4j"),
        timeout=5,
    )
    client = graph._client()  # noqa: SLF001 - keep the live test bounded and non-flaky.
    if hasattr(client, "_config"):
        client._config.max_transaction_retry_time = 2
    try:
        health = await graph.health()
        assert health.ready is True
        await graph._execute(  # noqa: SLF001 - delete only synthetic test namespace.
            "MATCH (n:GraphEntity) WHERE n.tenant_id IN $tenant_ids DETACH DELETE n",
            {"tenant_ids": ["tenant-a", "tenant-b"]},
        )
        await graph.upsert_entities(
            [
                GraphNode(
                    node_id="alpha",
                    tenant_id="tenant-a",
                    name="Alpha",
                    entity_type="ORG",
                    metadata={"obsidian": {"vault_id": "vault-a"}},
                ),
                GraphNode(
                    node_id="beta",
                    tenant_id="tenant-a",
                    name="Beta",
                    entity_type="PERSON",
                    metadata={"obsidian": {"vault_id": "vault-a"}},
                ),
            ]
        )
        await graph.upsert_entities(
            [
                GraphNode(
                    node_id="alpha",
                    tenant_id="tenant-b",
                    name="Alpha Other",
                    entity_type="ORG",
                    metadata={"obsidian": {"vault_id": "vault-b"}},
                ),
                GraphNode(
                    node_id="gamma",
                    tenant_id="tenant-b",
                    name="Gamma",
                    entity_type="ORG",
                    metadata={"obsidian": {"vault_id": "vault-b"}},
                ),
            ]
        )
        await graph.upsert_relations(
            [
                GraphEdge(
                    edge_id="edge-a",
                    tenant_id="tenant-a",
                    source_id="alpha",
                    target_id="beta",
                    relation_type="SUPPORTS",
                    confidence=0.8,
                    document_id="doc-a",
                    source_parent_id="chunk-a",
                    metadata={"obsidian": {"vault_id": "vault-a"}},
                )
            ]
        )
        await graph.upsert_relations(
            [
                GraphEdge(
                    edge_id="edge-b",
                    tenant_id="tenant-b",
                    source_id="gamma",
                    target_id="alpha",
                    relation_type="SUPPORTS",
                    confidence=0.9,
                    metadata={"obsidian": {"vault_id": "vault-b"}},
                )
            ]
        )

        nodes_a = await graph.list_nodes(
            tenant_id="tenant-a",
            limit=10,
            filters={"namespace": "tenant:tenant-a", "vault_id": "vault-a"},
        )
        nodes_b = await graph.list_nodes(
            tenant_id="tenant-b", limit=10, filters={"namespace": "tenant:tenant-b"}
        )
        edges_a = await graph.temporal_slice(
            tenant_id="tenant-a",
            start_time=datetime(1970, 1, 1, tzinfo=UTC),
            end_time=datetime.now(UTC) + timedelta(days=1),
            limit=10,
            filters={"namespace": "tenant:tenant-a", "relation_type": "SUPPORTS"},
        )
        neighborhood = await graph.neighborhood(
            "alpha",
            tenant_id="tenant-a",
            radius=1,
            limit=10,
            filters={"namespace": "tenant:tenant-a"},
        )
        paths = await graph.find_paths(
            "alpha",
            "beta",
            tenant_id="tenant-a",
            max_depth=2,
            limit=10,
            filters={"namespace": "tenant:tenant-a"},
        )
        search = await graph.search_graph(
            "Alpha", tenant_id="tenant-a", top_k=5, filters={"namespace": "tenant:tenant-a"}
        )

        assert {node.node_id for node in nodes_a} == {"alpha", "beta"}
        assert {node.node_id for node in nodes_b} == {"alpha", "gamma"}
        assert all(node.tenant_id == "tenant-a" for node in nodes_a)
        assert all(node.metadata["obsidian"]["vault_id"] == "vault-a" for node in nodes_a)
        assert [edge.edge_id for edge in edges_a] == ["edge-a"]
        assert edges_a[0].metadata["obsidian"]["vault_id"] == "vault-a"
        assert [edge.edge_id for edge in neighborhood] == ["edge-a"]
        assert paths and [node.node_id for node in paths[0].nodes] == ["alpha", "beta"]
        assert search and all(result.metadata["tenant_id"] == "tenant-a" for result in search)
        assert all(result.metadata["provider"] == "neo4j" for result in search)
    finally:
        await graph.close()

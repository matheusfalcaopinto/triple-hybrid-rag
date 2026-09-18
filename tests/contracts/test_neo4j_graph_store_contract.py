from __future__ import annotations

import os
from datetime import datetime
from typing import Any

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.contracts import ArtifactKind
from triple_hybrid_rag.graph.backends import (
    GraphBackendError,
    GraphEdge,
    GraphNode,
    Neo4jGraphStore,
)
from triple_hybrid_rag.providers import build_default_provider_registry, create_graph_store


class FakeNeo4jClient:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.closed = False
        self.calls: list[tuple[str, dict[str, Any], str | None]] = []

    async def execute_query(
        self,
        query: str,
        parameters_: dict[str, Any] | None = None,
        database_: str | None = None,
    ) -> tuple[list[dict[str, Any]], None, None]:
        if self.fail:
            raise RuntimeError("auth failed for password super-secret")
        parameters = dict(parameters_ or {})
        self.calls.append((query, parameters, database_))
        if "RETURN 1 AS ok" in query or "CREATE " in query:
            return ([{"ok": 1}], None, None)
        if "UNWIND $entities" in query:
            return ([{"node": entity} for entity in parameters["entities"]], None, None)
        if "UNWIND $edges" in query:
            records = []
            for edge in parameters["edges"]:
                records.append(
                    {
                        "edge": {"id": edge["edge_id"], **edge},
                        "source": {"id": edge["source_id"], "tenant_id": edge["tenant_id"]},
                        "target": {"id": edge["target_id"], "tenant_id": edge["tenant_id"]},
                    }
                )
            return (records, None, None)
        if "toLower(n.name)" in query:
            return (
                [
                    {
                        "node": {
                            "id": "entity-a",
                            "tenant_id": parameters["tenant_id"],
                            "name": "Refund Policy",
                            "entity_type": "POLICY",
                        },
                        "match_count": 2,
                    }
                ],
                None,
                None,
            )
        if "MATCH ()-[r:GRAPH_RELATION" in query and "owner_id" in parameters:
            return (
                [
                    {
                        "edge": {
                            "id": parameters["owner_id"],
                            "tenant_id": parameters["tenant_id"],
                            "document_id": "doc-a",
                            "source_parent_id": "chunk-a",
                            "confidence": 0.8,
                            "metadata_json": '{"chunk_id":"chunk-a"}',
                        }
                    }
                ],
                None,
                None,
            )
        if "relationships(path) AS edges" in query:
            return (
                [
                    {
                        "nodes": [
                            {"id": "entity-a", "tenant_id": parameters["tenant_id"], "name": "A"},
                            {"id": "entity-b", "tenant_id": parameters["tenant_id"], "name": "B"},
                        ],
                        "edges": [
                            {
                                "id": "rel-a",
                                "tenant_id": parameters["tenant_id"],
                                "relation_type": "RELATED_TO",
                                "confidence": 0.7,
                                "document_id": "doc-a",
                            }
                        ],
                        "path_confidence": 0.7,
                    }
                ],
                None,
                None,
            )
        if "UNWIND relationships(path)" in query or "created_at" in query:
            return (
                [
                    {
                        "edge": {
                            "id": "rel-a",
                            "tenant_id": parameters["tenant_id"],
                            "relation_type": "RELATED_TO",
                            "confidence": 0.7,
                            "document_id": "doc-a",
                        },
                        "source": {"id": "entity-a", "tenant_id": parameters["tenant_id"]},
                        "target": {"id": "entity-b", "tenant_id": parameters["tenant_id"]},
                    }
                ],
                None,
                None,
            )
        return ([], None, None)

    async def close(self) -> None:
        self.closed = True


class ParentOnlyEvidenceNeo4jClient(FakeNeo4jClient):
    async def execute_query(
        self,
        query: str,
        parameters_: dict[str, Any] | None = None,
        database_: str | None = None,
    ) -> tuple[list[dict[str, Any]], None, None]:
        parameters = dict(parameters_ or {})
        self.calls.append((query, parameters, database_))
        if "MATCH ()-[r:GRAPH_RELATION" in query and "owner_id" in parameters:
            return (
                [
                    {
                        "edge": {
                            "id": parameters["owner_id"],
                            "tenant_id": parameters["tenant_id"],
                            "document_id": "doc-a",
                            "source_parent_id": "parent-a",
                            "confidence": 0.8,
                        }
                    }
                ],
                None,
                None,
            )
        return await super().execute_query(query, parameters, database_)


def test_neo4j_factory_constructs_from_typed_config_without_driver_import() -> None:
    config = RAGConfig(
        rag_graph_store_provider="neo4j",
        neo4j_uri="neo4j://neo4j.example.test:7687",
        neo4j_username="neo4j",
        neo4j_password="secret-value",
        neo4j_database="tenantgraph",
    )

    graph = create_graph_store(
        config=config,
        registry=build_default_provider_registry(),
        no_network=False,
    )

    assert isinstance(graph, Neo4jGraphStore)
    assert graph.client is None
    assert graph.uri == "neo4j://neo4j.example.test:7687"
    assert graph.database == "tenantgraph"


@pytest.mark.asyncio
async def test_neo4j_health_requires_auth_and_schema_without_leaking_secret() -> None:
    graph = Neo4jGraphStore(
        client=FakeNeo4jClient(fail=True),
        username="neo4j",
        password="super-secret",
    )

    health = await graph.health()

    assert health.ready is False
    assert health.conditions["Ready"] is False
    assert health.conditions["SchemaValidated"] is False
    assert "super-secret" not in health.message


@pytest.mark.asyncio
async def test_neo4j_write_and_search_are_tenant_scoped_and_sql_shape_compatible() -> None:
    client = FakeNeo4jClient()
    graph = Neo4jGraphStore(client=client)

    nodes = await graph.upsert_entities(
        [GraphNode(node_id="entity-a", tenant_id="tenant-a", name="Refund Policy")]
    )
    edges = await graph.upsert_relations(
        [
            GraphEdge(
                edge_id="rel-a",
                tenant_id="tenant-a",
                source_id="entity-a",
                target_id="entity-b",
                relation_type="RELATED_TO",
                document_id="doc-a",
            )
        ]
    )
    results = await graph.search_graph("refund", tenant_id="tenant-a", top_k=3)

    assert nodes[0].tenant_id == "tenant-a"
    assert edges[0].source_id == "entity-a"
    assert results[0].source_channel.value == "graph"
    assert results[0].metadata["tenant_id"] == "tenant-a"
    assert all(call[1].get("tenant_id") in {None, "tenant-a"} for call in client.calls)
    assert client.calls[-1][1]["tenant_id"] == "tenant-a"


@pytest.mark.asyncio
async def test_neo4j_traversal_paths_temporal_and_evidence_keep_tenant_filters() -> None:
    client = FakeNeo4jClient()
    graph = Neo4jGraphStore(client=client)

    neighborhood = await graph.neighborhood("entity-a", tenant_id="tenant-a", radius=2, limit=5)
    paths = await graph.find_paths(
        "entity-a", "entity-b", tenant_id="tenant-a", max_depth=2, limit=5
    )
    temporal = await graph.temporal_slice(
        tenant_id="tenant-a",
        start_time=datetime(2026, 1, 1),
        end_time=datetime(2026, 1, 31),
    )
    evidence = await graph.evidence_for_owner(
        tenant_id="tenant-a", owner_type=ArtifactKind.RELATION, owner_id="rel-a"
    )

    assert neighborhood[0].tenant_id == "tenant-a"
    assert paths[0].nodes[0].tenant_id == "tenant-a"
    assert temporal[0].target_id == "entity-b"
    assert evidence[0].tenant_id == "tenant-a"
    assert all("tenant_id" in parameters for _, parameters, _ in client.calls if parameters)


@pytest.mark.asyncio
async def test_neo4j_evidence_for_owner_does_not_fabricate_child_chunk_from_parent() -> None:
    client = ParentOnlyEvidenceNeo4jClient()
    graph = Neo4jGraphStore(client=client)

    evidence = await graph.evidence_for_owner(
        tenant_id="tenant-a", owner_type=ArtifactKind.RELATION, owner_id="rel-a"
    )

    assert evidence == []
    assert client.calls[0][1]["tenant_id"] == "tenant-a"


@pytest.mark.asyncio
async def test_neo4j_rejects_cross_tenant_filter_before_io() -> None:
    client = FakeNeo4jClient()
    graph = Neo4jGraphStore(client=client)

    with pytest.raises(GraphBackendError, match="tenant namespace mismatch"):
        await graph.neighborhood(
            "entity-a",
            tenant_id="tenant-a",
            filters={"tenant_id": "tenant-b"},
        )

    assert client.calls == []


@pytest.mark.asyncio
async def test_neo4j_close_lifecycle_closes_owned_or_injected_client() -> None:
    client = FakeNeo4jClient()
    graph = Neo4jGraphStore(client=client)

    await graph.close()

    assert client.closed is True


@pytest.mark.asyncio
async def test_live_neo4j_smoke_skips_without_required_env() -> None:
    required = ("NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD")
    missing = [name for name in required if not os.getenv(name)]
    if missing:
        pytest.skip(f"live Neo4j smoke requires {', '.join(required)}")

    graph = Neo4jGraphStore()
    health = await graph.health()
    try:
        assert health.ready is True
    finally:
        await graph.close()

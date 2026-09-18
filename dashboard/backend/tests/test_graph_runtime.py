from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any

import pytest

from dashboard.backend.graph_runtime import (
    DashboardGraphFilters,
    GraphDashboardRuntimeError,
    build_dashboard_graph_payload,
    create_dashboard_graph_store,
    dashboard_graph_filters_from_query,
)
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.graph.backends import GraphEdge, GraphNode, SQLGraphStoreAdapter
from triple_hybrid_rag.tenant import TenantScopedPool


def _config(**overrides: Any) -> RAGConfig:
    return RAGConfig(_env_file=None, **overrides)  # type: ignore[call-arg]


class FakeTransaction:
    async def __aenter__(self) -> FakeTransaction:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        return None


class FakeConnection:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    def transaction(self) -> FakeTransaction:
        return FakeTransaction()

    async def execute(self, query: str, *args: Any) -> str:
        self.calls.append((query, args))
        return "OK"

    async def fetchval(self, query: str, *args: Any) -> bool:
        self.calls.append((query, args))
        return False

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        self.calls.append((query, args))
        sql = query.lower()
        tenant_id = args[0]
        if "from rag_entities e" in sql:
            return [
                {
                    "id": uuid.UUID("00000000-0000-0000-0000-0000000000a1"),
                    "name": "Tenant Entity",
                    "entity_type": "ORG",
                    "mention_count": 2,
                    "metadata": {"obsidian": {"vault_id": "vault-a"}},
                    "document_id": uuid.UUID("00000000-0000-0000-0000-0000000000d1"),
                }
            ]
        if "from rag_relations r" in sql:
            return [
                {
                    "id": uuid.UUID("00000000-0000-0000-0000-0000000000b1"),
                    "subject_entity_id": uuid.UUID("00000000-0000-0000-0000-0000000000a1"),
                    "object_entity_id": uuid.UUID("00000000-0000-0000-0000-0000000000a2"),
                    "relation_type": "RELATED_TO",
                    "confidence": 0.75,
                    "document_id": uuid.UUID("00000000-0000-0000-0000-0000000000d1"),
                    "source_parent_id": uuid.UUID("00000000-0000-0000-0000-0000000000c1"),
                    "metadata": {"tenant_seen": tenant_id},
                    "created_at": datetime(2026, 1, 1, 12, 0, 0),
                    "source_name": "Tenant Entity",
                    "source_type": "ORG",
                    "target_name": "Target Entity",
                    "target_type": "PERSON",
                }
            ]
        return []


class FakePool:
    def __init__(self) -> None:
        self.connection = FakeConnection()

    @asynccontextmanager
    async def acquire(self, **_kwargs: Any):
        yield self.connection


class DashboardProviderStore:
    def __init__(self) -> None:
        self.temporal_calls: list[dict[str, Any]] = []
        self.close_calls = 0

    async def list_nodes(self, *, tenant_id: str, limit: int) -> list[GraphNode]:
        return [
            GraphNode(
                node_id=f"{tenant_id}-node",
                tenant_id=tenant_id,
                name="Provider Entity",
                entity_type="CLAUSE",
                metadata={"mentions": 3},
            )
        ][:limit]

    async def temporal_slice(self, **kwargs: Any) -> list[GraphEdge]:
        self.temporal_calls.append(dict(kwargs))
        return [
            GraphEdge(
                edge_id="provider-edge",
                tenant_id=kwargs["tenant_id"],
                source_id=f"{kwargs['tenant_id']}-node",
                target_id="provider-target",
                relation_type="SUPPORTS",
                confidence=0.91,
                document_id="document-provider",
                source_parent_id="parent-provider",
            )
        ]

    async def close(self) -> None:
        self.close_calls += 1


class MissingDashboardMethodsStore:
    async def search_graph(self, **_kwargs: Any) -> list[Any]:
        return []


@pytest.mark.asyncio
async def test_postgres_dashboard_payload_is_tenant_scoped_and_preserves_source_metadata() -> None:
    pool = FakePool()

    payload = await build_dashboard_graph_payload(
        config=_config(rag_graph_store_provider="postgres"),
        tenant_id="tenant-a",
        pool=pool,
        filters=DashboardGraphFilters(
            entity_type="ORG", relation_type="RELATED_TO", vault_id="vault-a"
        ),
    )

    assert payload["api_version"] == "v1"
    assert payload["metadata"] == {"graph_status": "ok"}
    assert payload["stats"] == {"total_nodes": 1, "total_edges": 1, "entity_types": ["ORG"]}
    assert payload["nodes"][0] == {
        "id": "00000000-0000-0000-0000-0000000000a1",
        "name": "Tenant Entity",
        "type": "ORG",
        "mentions": 2,
        "metadata": {
            "obsidian": {"vault_id": "vault-a"},
            "document_id": "00000000-0000-0000-0000-0000000000d1",
        },
        "overlay": payload["nodes"][0]["overlay"],
    }
    assert payload["edges"][0]["metadata"] == {
        "tenant_seen": "tenant-a",
        "document_id": "00000000-0000-0000-0000-0000000000d1",
        "source_parent_id": "00000000-0000-0000-0000-0000000000c1",
        "source_name": "Tenant Entity",
        "source_type": "ORG",
        "target_name": "Target Entity",
        "target_type": "PERSON",
    }
    relation_sql = pool.connection.calls[3][0]
    assert "FROM rag_relations r" in relation_sql
    assert "rag_candidate_facts" not in relation_sql
    entity_query_args = pool.connection.calls[2][1]
    relation_query_args = pool.connection.calls[3][1]
    assert entity_query_args[:3] == ("tenant-a", "ORG", "vault-a")
    assert relation_query_args[:3] == ("tenant-a", "RELATED_TO", "vault-a")


@pytest.mark.asyncio
async def test_dashboard_graph_disabled_returns_disabled_status_without_sql() -> None:
    pool = FakePool()

    payload = await build_dashboard_graph_payload(
        config=_config(rag_graph_store_provider="postgres", rag_graph_enabled=False),
        tenant_id="tenant-a",
        pool=pool,
    )

    assert payload["metadata"]["graph_status"] == "disabled"
    assert payload["nodes"] == []
    assert payload["edges"] == []
    assert pool.connection.calls == []


@pytest.mark.asyncio
async def test_postgres_dashboard_sql_error_is_not_reported_as_empty() -> None:
    class FailingConnection(FakeConnection):
        async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
            self.calls.append((query, args))
            if "FROM rag_relations r" in query:
                raise RuntimeError("synthetic sql failure")
            return await super().fetch(query, *args)

    class FailingPool(FakePool):
        def __init__(self) -> None:
            self.connection = FailingConnection()

    with pytest.raises(RuntimeError, match="synthetic sql failure"):
        await build_dashboard_graph_payload(
            config=_config(rag_graph_store_provider="postgres"),
            tenant_id="tenant-a",
            pool=FailingPool(),
        )


@pytest.mark.asyncio
async def test_named_provider_uses_injected_graph_factory_and_ui_shape() -> None:
    store = DashboardProviderStore()
    factory_calls: list[dict[str, Any]] = []

    def factory(**kwargs: Any) -> DashboardProviderStore:
        factory_calls.append(dict(kwargs))
        return store

    payload = await build_dashboard_graph_payload(
        config=_config(rag_graph_store_provider="neo4j"),
        tenant_id="tenant-a",
        pool=FakePool(),
        filters={"relation_type": "SUPPORTS"},
        graph_store_factory=factory,
    )

    assert factory_calls[0]["provider_name"] == "neo4j"
    assert factory_calls[0]["tenant_id"] == "tenant-a"
    assert isinstance(factory_calls[0]["metadata"]["pool"], TenantScopedPool)
    assert payload["nodes"][0]["id"] == "tenant-a-node"
    assert payload["edges"][0]["metadata"] == {
        "document_id": "document-provider",
        "source_parent_id": "parent-provider",
    }
    assert store.temporal_calls[0]["filters"] == {
        "tenant_id": "tenant-a",
        "namespace": "tenant:tenant-a",
        "relation_type": "SUPPORTS",
    }
    assert store.close_calls == 1


@pytest.mark.asyncio
async def test_named_provider_without_dashboard_contract_fails_explicitly() -> None:
    def factory(**_kwargs: Any) -> MissingDashboardMethodsStore:
        return MissingDashboardMethodsStore()

    with pytest.raises(GraphDashboardRuntimeError, match="cannot serve /v1/graphs"):
        await build_dashboard_graph_payload(
            config=_config(rag_graph_store_provider="tigergraph"),
            tenant_id="tenant-a",
            pool=FakePool(),
            graph_store_factory=factory,
        )


@pytest.mark.asyncio
async def test_create_dashboard_graph_store_uses_real_factory_for_postgres() -> None:
    store = await create_dashboard_graph_store(
        config=_config(rag_graph_store_provider="postgres"),
        tenant_id="tenant-a",
        pool=FakePool(),
    )

    assert isinstance(store, SQLGraphStoreAdapter)


def test_dashboard_graph_filters_from_query_strips_empty_values() -> None:
    filters = dashboard_graph_filters_from_query(
        {"entity_type": " ORG ", "relation_type": "", "vault_id": None}
    )

    assert filters == DashboardGraphFilters(entity_type="ORG")


@pytest.mark.asyncio
async def test_live_synthetic_postgres_dashboard_graph_tenant_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    if os.environ.get("THR_RUN_LIVE_DASHBOARD_GRAPH") != "1":
        pytest.skip(
            "set THR_RUN_LIVE_DASHBOARD_GRAPH=1 to run synthetic PostgreSQL dashboard graph"
        )
    dsn = os.environ.get(
        "THR_DASHBOARD_GRAPH_LIVE_DSN",
        "postgresql://thr_completion_login:thr_synthetic_runtime_only@127.0.0.1:55439/thr_completion",
    )
    if ":55439/" not in dsn:
        pytest.skip("dashboard graph live test only runs against the synthetic 55439 database")
    asyncpg = pytest.importorskip("asyncpg")
    tenant_a = f"dashboard-graph-a-{uuid.uuid4().hex}"
    tenant_b = f"dashboard-graph-b-{uuid.uuid4().hex}"
    entity_a = uuid.uuid4()
    entity_b = uuid.uuid4()
    relation_id = uuid.uuid4()
    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=1)
    try:
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_a)
                await conn.execute(
                    """
                    INSERT INTO rag_entities (id, tenant_id, entity_type, name, canonical_name, metadata)
                    VALUES
                        ($1, $2, 'ORG', 'Live Entity A', 'live-entity-a', '{"obsidian":{"vault_id":"vault-live"}}'),
                        ($3, $2, 'PERSON', 'Live Entity B', 'live-entity-b', '{}')
                    """,
                    entity_a,
                    tenant_a,
                    entity_b,
                )
                await conn.execute(
                    """
                    INSERT INTO rag_relations (
                        id, tenant_id, relation_type, subject_entity_id, object_entity_id, confidence, metadata
                    ) VALUES ($1, $2, 'SUPPORTS', $3, $4, 0.66, '{"source_uri":"file:///live.txt"}')
                    """,
                    relation_id,
                    tenant_a,
                    entity_a,
                    entity_b,
                )
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_b)
        payload_a = await build_dashboard_graph_payload(
            config=_config(rag_graph_store_provider="postgres"),
            tenant_id=tenant_a,
            pool=pool,
            filters=DashboardGraphFilters(relation_type="SUPPORTS"),
        )
        payload_b = await build_dashboard_graph_payload(
            config=_config(rag_graph_store_provider="postgres"),
            tenant_id=tenant_b,
            pool=pool,
        )

        assert payload_a["stats"] == {
            "total_nodes": 2,
            "total_edges": 1,
            "entity_types": ["ORG", "PERSON"],
        }
        assert payload_a["edges"][0]["metadata"]["source_uri"] == "file:///live.txt"
        assert payload_a["edges"][0]["metadata"]["source_name"] == "Live Entity A"
        assert payload_a["edges"][0]["metadata"]["target_name"] == "Live Entity B"
        assert payload_b["metadata"] == {"graph_status": "empty"}
        assert payload_b["stats"] == {"total_nodes": 0, "total_edges": 0, "entity_types": []}
    finally:
        async with pool.acquire() as conn:
            for tenant_id in (tenant_a, tenant_b):
                async with conn.transaction():
                    await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                    await conn.execute("DELETE FROM rag_relations WHERE tenant_id = $1", tenant_id)
                    await conn.execute("DELETE FROM rag_entities WHERE tenant_id = $1", tenant_id)
        await pool.close()


@pytest.mark.asyncio
async def test_dashboard_payload_uses_real_networkx_factory_without_monkeypatch() -> None:
    from triple_hybrid_rag.graph.networkx_traversal import (
        NetworkXEntityRecord,
        NetworkXRelationRecord,
    )

    payload = await build_dashboard_graph_payload(
        config=_config(rag_graph_store_provider="networkx"),
        tenant_id="tenant-a",
        pool=FakePool(),
        filters={"relation_type": "SUPPORTS"},
        graph_store_metadata={
            "entities": [
                NetworkXEntityRecord("tenant-a", "alpha", "Alpha", {"entity_type": "ORG"}),
                NetworkXEntityRecord("tenant-a", "beta", "Beta", {"entity_type": "PERSON"}),
                NetworkXEntityRecord("tenant-b", "gamma", "Gamma", {"entity_type": "ORG"}),
            ],
            "relations": [
                NetworkXRelationRecord("tenant-a", "rel-a", "alpha", "beta", "SUPPORTS", 0.8),
                NetworkXRelationRecord("tenant-b", "rel-b", "gamma", "alpha", "SUPPORTS", 0.9),
            ],
        },
    )

    assert payload["stats"] == {
        "total_nodes": 2,
        "total_edges": 1,
        "entity_types": ["ORG", "PERSON"],
    }
    assert [node["id"] for node in payload["nodes"]] == ["alpha", "beta"]
    assert payload["edges"][0]["id"] == "rel-a"

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import pytest

from triple_hybrid_rag.capabilities import CAPABILITY_REGISTRY, CapabilityLifecycle
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.graph.schema import GRAPH_LAYERS
from triple_hybrid_rag.graph.tigergraph import (
    TigerGraphClient,
    TigerGraphEdge,
    TigerGraphError,
    TigerGraphVertex,
)


class FakeResponse:
    def __init__(self, status_code: int, payload: Mapping[str, Any]) -> None:
        self.status_code = status_code
        self.payload = dict(payload)

    def json(self) -> dict[str, Any]:
        return self.payload


class FakeTigerGraphHttpClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.vertices: dict[tuple[str, str], dict[str, Any]] = {}
        self.edges: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
        self.closed = False
        self.fail_next_count = 0

    async def request(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        json: Mapping[str, Any] | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> FakeResponse:
        call: dict[str, Any] = {
            "method": method,
            "url": url,
            "headers": dict(headers or {}),
            "json": dict(json or {}),
            "params": dict(params or {}),
        }
        self.calls.append(call)
        if self.fail_next_count > 0:
            self.fail_next_count -= 1
            return FakeResponse(503, {"error": "temporary"})
        if url.endswith("/restpp/requesttoken"):
            return FakeResponse(200, {"results": {"token": "issued-token"}})
        if url.endswith("/restpp/echo"):
            return FakeResponse(200, {"message": "Hello GSQL"})
        if "/restpp/graph/Finance" in url and method == "POST":
            return self._upsert_graph(cast(Mapping[str, Any], call["json"]))
        if "/restpp/graph/Finance/vertices/" in url:
            return self._vertex_response(method, url)
        if "/restpp/graph/Finance/edges/" in url:
            return self._edge_response(method, url)
        if url.endswith("/restpp/query/Finance/tenantTraversal") and method == "POST":
            return FakeResponse(
                200,
                {
                    "results": [
                        {
                            "tenant_id": cast(Mapping[str, Any], call["json"])["tenant_id"],
                            "layer_filter": cast(Mapping[str, Any], call["json"]).get(
                                "layer_filter"
                            ),
                        }
                    ]
                },
            )
        return FakeResponse(404, {"error": "not found"})

    async def close(self) -> None:
        self.closed = True

    def _upsert_graph(self, payload: Mapping[str, Any]) -> FakeResponse:
        for vertex_type, by_id in dict(payload.get("vertices") or {}).items():
            for vertex_id, body in dict(by_id).items():
                attributes = dict(dict(body).get("attributes") or {})
                self.vertices[(str(vertex_type), str(vertex_id))] = {
                    "v_type": str(vertex_type),
                    "v_id": str(vertex_id),
                    "attributes": attributes,
                }
        for from_type, by_source in dict(payload.get("edges") or {}).items():
            for from_id, by_edge_type in dict(by_source).items():
                for edge_type, by_to_type in dict(by_edge_type).items():
                    for to_type, by_to_id in dict(by_to_type).items():
                        for to_id, body in dict(by_to_id).items():
                            attributes = dict(dict(body).get("attributes") or {})
                            key = (
                                str(from_type),
                                str(from_id),
                                str(edge_type),
                                str(to_type),
                                str(to_id),
                            )
                            self.edges[key] = {
                                "e_type": str(edge_type),
                                "from_id": str(from_id),
                                "to_id": str(to_id),
                                "attributes": attributes,
                            }
        return FakeResponse(
            200, {"accepted_vertices": len(self.vertices), "accepted_edges": len(self.edges)}
        )

    def _vertex_response(self, method: str, url: str) -> FakeResponse:
        vertex_type, vertex_id = url.rsplit("/vertices/", 1)[1].split("/", 1)
        key = (vertex_type, vertex_id)
        if method == "GET":
            vertex = self.vertices.get(key)
            return FakeResponse(200, {"vertices": [vertex] if vertex else []})
        if method == "DELETE":
            deleted = self.vertices.pop(key, None)
            return FakeResponse(200, {"deleted_vertices": 1 if deleted else 0})
        return FakeResponse(405, {"error": "method"})

    def _edge_response(self, method: str, url: str) -> FakeResponse:
        parts = url.rsplit("/edges/", 1)[1].split("/")
        key = (parts[0], parts[1], parts[2], parts[3], parts[4])
        if method == "GET":
            edge = self.edges.get(key)
            return FakeResponse(200, {"edges": [edge] if edge else []})
        if method == "DELETE":
            deleted = self.edges.pop(key, None)
            return FakeResponse(200, {"deleted_edges": 1 if deleted else 0})
        return FakeResponse(405, {"error": "method"})


@pytest.fixture
def fake_http_client() -> FakeTigerGraphHttpClient:
    return FakeTigerGraphHttpClient()


@pytest.fixture
def tigergraph(fake_http_client: FakeTigerGraphHttpClient) -> TigerGraphClient:
    return TigerGraphClient(
        config=RAGConfig(
            _env_file=None,
            rag_graph_enabled=True,
            rag_graph_store_provider="tigergraph",
            tigergraph_base_url="https://tg.example.test",
            tigergraph_graph_name="Finance",
            tigergraph_token="static-token",
        ),
        http_client=fake_http_client,
    )


@pytest.mark.asyncio
async def test_vertex_crud_is_tenant_scoped_and_preserves_layer_metadata(
    tigergraph: TigerGraphClient,
    fake_http_client: FakeTigerGraphHttpClient,
) -> None:
    vertex = TigerGraphVertex(
        vertex_type="Entity",
        vertex_id="macro-rate",
        tenant_id="tenant-a",
        attributes={"name": "Rates", "tenant_id": "spoofed"},
        graph_layer="Macro-Economic",
    )

    await tigergraph.create_vertex(vertex)
    tenant_a_read = await tigergraph.get_vertex("Entity", "macro-rate", tenant_id="tenant-a")
    tenant_b_read = await tigergraph.get_vertex("Entity", "macro-rate", tenant_id="tenant-b")
    await tigergraph.update_vertex(
        "Entity",
        "macro-rate",
        tenant_id="tenant-a",
        attributes={"name": "Policy Rates"},
        graph_layer="Macro-Economic",
    )
    deleted = await tigergraph.delete_vertex("Entity", "macro-rate", tenant_id="tenant-a")
    after_delete = await tigergraph.get_vertex("Entity", "macro-rate", tenant_id="tenant-a")

    assert tenant_a_read is not None
    assert tenant_a_read["attributes"]["tenant_id"] == "tenant-a"
    assert tenant_a_read["attributes"]["graph_layer"] == "Macro-Economic"
    assert tenant_b_read is None
    assert deleted is True
    assert after_delete is None
    assert (
        fake_http_client.calls[0]["json"]["vertices"]["Entity"]["macro-rate"]["attributes"][
            "tenant_id"
        ]
        == "tenant-a"
    )


@pytest.mark.asyncio
async def test_edge_crud_is_tenant_scoped_and_preserves_cross_layer_metadata(
    tigergraph: TigerGraphClient,
) -> None:
    edge = TigerGraphEdge(
        edge_type="causes",
        from_vertex_type="Entity",
        from_vertex_id="macro-rate",
        to_vertex_type="Entity",
        to_vertex_id="market-liquidity",
        tenant_id="tenant-a",
        attributes={"confidence": 0.91},
        source_layer="Macro-Economic",
        target_layer="Corporate-Market",
    )

    await tigergraph.create_edge(edge)
    tenant_a_read = await tigergraph.get_edge(edge)
    tenant_b_read = await tigergraph.get_edge(
        TigerGraphEdge(
            edge_type="causes",
            from_vertex_type="Entity",
            from_vertex_id="macro-rate",
            to_vertex_type="Entity",
            to_vertex_id="market-liquidity",
            tenant_id="tenant-b",
        )
    )
    deleted = await tigergraph.delete_edge(edge)
    after_delete = await tigergraph.get_edge(edge)

    assert tenant_a_read is not None
    assert tenant_a_read["attributes"]["tenant_id"] == "tenant-a"
    assert tenant_a_read["attributes"]["source_layer"] == "Macro-Economic"
    assert tenant_a_read["attributes"]["target_layer"] == "Corporate-Market"
    assert tenant_b_read is None
    assert deleted is True
    assert after_delete is None


@pytest.mark.asyncio
async def test_gsql_execution_injects_tenant_scope_and_auth_headers(
    tigergraph: TigerGraphClient,
    fake_http_client: FakeTigerGraphHttpClient,
) -> None:
    result = await tigergraph.execute_gsql(
        "tenantTraversal",
        tenant_id="tenant-a",
        params={"layer_filter": "Information-Media"},
    )

    query_call = fake_http_client.calls[-1]
    assert result.tenant_id == "tenant-a"
    assert result.data == [{"tenant_id": "tenant-a", "layer_filter": "Information-Media"}]
    assert query_call["json"]["tenant_id"] == "tenant-a"
    assert query_call["headers"]["Authorization"] == "Bearer static-token"
    assert query_call["headers"]["X-Token"] == "static-token"


@pytest.mark.asyncio
async def test_authentication_token_request_uses_fake_client_without_network(
    fake_http_client: FakeTigerGraphHttpClient,
) -> None:
    client = TigerGraphClient(
        config=RAGConfig(
            _env_file=None,
            rag_graph_enabled=True,
            rag_graph_store_provider="tigergraph",
            tigergraph_base_url="https://tg.example.test",
            tigergraph_graph_name="Finance",
            tigergraph_secret="super-secret",
        ),
        http_client=fake_http_client,
    )

    connected = await client.connect()

    assert connected is True
    assert client.token == "issued-token"
    assert fake_http_client.calls[0]["url"] == "https://tg.example.test/restpp/requesttoken"
    assert fake_http_client.calls[0]["params"] == {"secret": "super-secret"}


@pytest.mark.asyncio
async def test_retry_failure_fallback_redacts_secret(
    fake_http_client: FakeTigerGraphHttpClient,
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake_http_client.fail_next_count = 3
    client = TigerGraphClient(
        config=RAGConfig(
            _env_file=None,
            rag_graph_enabled=True,
            rag_graph_store_provider="tigergraph",
            tigergraph_base_url="https://tg.example.test",
            tigergraph_graph_name="Finance",
            tigergraph_token="secret-token",
            tigergraph_retry_attempts=2,
        ),
        http_client=fake_http_client,
    )

    with pytest.raises(TigerGraphError, match="TigerGraph request failed"):
        await client.create_vertex(TigerGraphVertex("Entity", "failed", "tenant-a"))

    assert len(fake_http_client.calls) == 2
    assert "secret-token" not in caplog.text
    assert "Bearer secret-token" not in caplog.text


@pytest.mark.asyncio
async def test_unscoped_or_unsafe_inputs_are_rejected_before_http(
    tigergraph: TigerGraphClient,
    fake_http_client: FakeTigerGraphHttpClient,
) -> None:
    with pytest.raises(TigerGraphError, match="tenant_id is required"):
        TigerGraphVertex("Entity", "unsafe", "")
    with pytest.raises(TigerGraphError, match="safe TigerGraph identifier"):
        await tigergraph.execute_gsql("unsafe query", tenant_id="tenant-a")
    with pytest.raises(TigerGraphError, match="does not match"):
        await tigergraph.execute_gsql(
            "tenantTraversal",
            tenant_id="tenant-a",
            params={"tenant_id": "tenant-b"},
        )
    with pytest.raises(ValueError, match="unsupported graph layer"):
        TigerGraphVertex("Entity", "bad-layer", "tenant-a", graph_layer="Technology")

    assert fake_http_client.calls == []


@pytest.mark.asyncio
async def test_disabled_default_postgres_backend_does_not_connect(
    fake_http_client: FakeTigerGraphHttpClient,
) -> None:
    client = TigerGraphClient(
        config=RAGConfig(_env_file=None, rag_graph_enabled=True),
        http_client=fake_http_client,
    )

    connected = await client.connect()

    assert connected is False
    assert RAGConfig(_env_file=None).rag_graph_store_provider == "postgres"
    assert fake_http_client.calls == []


def test_tigergraph_capability_tracks_absent_state_and_five_layer_contract() -> None:
    capability = CAPABILITY_REGISTRY["tigergraph_integration"]

    assert capability.lifecycle_state == CapabilityLifecycle.ABSENT
    assert capability.default_enabled is False
    assert capability.requires_eval_gate is False
    assert capability.metadata is not None
    assert capability.metadata["safe_default"] == "optional_not_default_graph_backend"
    assert capability.metadata["eval_gate_evidence_source"] == "tests/test_tigergraph.py"
    assert tuple(capability.metadata["graph_layers"].split(",")) == GRAPH_LAYERS


def test_graph_package_preserves_existing_exports_and_adds_tigergraph() -> None:
    from triple_hybrid_rag.graph import GraphSearch, PuppyGraphClient
    from triple_hybrid_rag.graph import TigerGraphClient as Exported
    from triple_hybrid_rag.graph.sql_fallback import SQLGraphFallback
    from triple_hybrid_rag.graph.tigergraph import TigerGraphClient as Direct

    assert GraphSearch is SQLGraphFallback
    assert PuppyGraphClient.__name__ == "PuppyGraphClient"
    assert Exported is Direct

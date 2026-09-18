from __future__ import annotations

from typing import Any

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.mcp_adapter import MCPReadOnlyAdapter, MCPSessionClaims


def _claims() -> MCPSessionClaims:
    return MCPSessionClaims(subject_id="subject-a", allowed_tenant_ids=("tenant-a",))


def _config(*, graph_enabled: bool) -> RAGConfig:
    return RAGConfig(
        _env_file=None,
        default_tenant_id="tenant-a",
        rag_graph_enabled=graph_enabled,
        rag_mcp_max_graph_depth=1,
        rag_mcp_max_graph_nodes=2,
        rag_mcp_max_graph_edges=2,
        rag_mcp_timeout_ms=1000,
        rag_mcp_max_response_bytes=10_000,
    )


@pytest.mark.asyncio
async def test_thr_graph_neighbors_returns_disabled_without_touching_graph_reader() -> None:
    async def graph_reader(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise AssertionError("graph reader must not be called when rag_graph_enabled=false")

    adapter = MCPReadOnlyAdapter(config=_config(graph_enabled=False), graph_reader=graph_reader)

    payload = await adapter.thr_graph_neighbors(
        {"tenant_id": "tenant-a", "entity_id": "entity-a"}, _claims()
    )

    assert payload == {
        "error": {
            "code": "graph_disabled",
            "message": "Graph reads are disabled by rag_graph_enabled",
            "status": 503,
        }
    }


@pytest.mark.asyncio
async def test_thr_graph_neighbors_still_uses_reader_when_graph_enabled() -> None:
    calls: list[tuple[str, str, int, int, int]] = []

    async def graph_reader(
        tenant_id: str, entity_id: str, depth: int, max_nodes: int, max_edges: int
    ) -> dict[str, Any]:
        calls.append((tenant_id, entity_id, depth, max_nodes, max_edges))
        return {"nodes": [{"id": "entity-a"}], "edges": [], "truncated": False}

    adapter = MCPReadOnlyAdapter(config=_config(graph_enabled=True), graph_reader=graph_reader)

    payload = await adapter.thr_graph_neighbors(
        {"tenant_id": "tenant-a", "entity_id": "entity-a"}, _claims()
    )

    assert payload["nodes"] == [{"id": "entity-a"}]
    assert payload["edges"] == []
    assert calls == [("tenant-a", "entity-a", 1, 2, 2)]

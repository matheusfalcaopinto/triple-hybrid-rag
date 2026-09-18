from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any
from uuid import uuid4

import pytest

from triple_hybrid_rag.graph.backends import SQLGraphStoreAdapter


class FakeRow(dict[str, Any]):
    def get(self, key: str, default: Any = None) -> Any:
        return super().get(key, default)


class CharacterizationConnection:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.source: Any = uuid4()
        self.middle: Any = uuid4()
        self.target: Any = uuid4()
        self.cycle: Any = uuid4()

    async def fetch(self, sql: str, *args: Any) -> list[FakeRow]:
        self.calls.append((sql, args))
        tenant_id = str(args[0])
        if "node_ids, edge_ids" in sql:
            return [
                FakeRow(
                    {
                        "tenant_id": tenant_id,
                        "node_ids": [self.source, self.middle, self.target],
                        "edge_ids": [uuid4(), uuid4()],
                        "path_confidence": 0.72,
                    }
                )
            ]
        if "created_at >=" in sql:
            return [
                FakeRow(
                    _edge_row(tenant_id, self.source, self.target, created_at=datetime(2026, 1, 12))
                )
            ]
        return [
            FakeRow(_edge_row(tenant_id, self.source, self.middle, confidence=0.9)),
            FakeRow(_edge_row(tenant_id, self.source, self.target, confidence=0.8)),
            FakeRow(_edge_row("tenant-b", self.source, self.cycle, confidence=1.0)),
        ][: int(args[-1])]


class FakePool:
    def __init__(self) -> None:
        self.connection: CharacterizationConnection = CharacterizationConnection()

    @asynccontextmanager
    async def acquire(self):
        yield self.connection


@pytest.mark.asyncio
async def test_cycle_safe_bounded_paths() -> None:
    pool = FakePool()
    store = SQLGraphStoreAdapter(pool)

    paths = await store.find_paths(
        str(pool.connection.source),
        str(pool.connection.target),
        tenant_id="tenant-a",
        max_depth=3,
        limit=5,
    )

    sql, args = pool.connection.calls[0]
    assert "NOT r.object_entity_id = ANY(paths.node_ids)" in sql
    assert args[0] == "tenant-a"
    assert paths
    assert len(paths[0].nodes) == len({node.node_id for node in paths[0].nodes})
    assert all(edge.has_provenance for edge in paths[0].edges)


@pytest.mark.asyncio
async def test_high_degree_neighborhood_honors_limit_and_tenant() -> None:
    pool = FakePool()
    store = SQLGraphStoreAdapter(pool)

    edges = await store.neighborhood(
        str(pool.connection.source), tenant_id="tenant-a", radius=1, limit=2
    )

    assert len(edges) == 2
    assert {edge.tenant_id for edge in edges} == {"tenant-a"}
    assert all(edge.has_provenance for edge in edges)
    assert pool.connection.calls[0][1][-1] == 2


@pytest.mark.asyncio
async def test_temporal_slice_uses_created_at_bounds() -> None:
    pool = FakePool()
    store = SQLGraphStoreAdapter(pool)
    start = datetime(2026, 1, 1)
    end = datetime(2026, 1, 31)

    edges = await store.temporal_slice(
        tenant_id="tenant-a", start_time=start, end_time=end, limit=10
    )

    sql, args = pool.connection.calls[0]
    assert "created_at >= $2" in sql
    assert "created_at <= $3" in sql
    assert args[:3] == ("tenant-a", start, end)
    assert [edge.tenant_id for edge in edges] == ["tenant-a"]


@pytest.mark.asyncio
async def test_neighborhood_edges_include_provenance_links() -> None:
    pool = FakePool()
    store = SQLGraphStoreAdapter(pool)

    edges = await store.neighborhood(
        str(pool.connection.source), tenant_id="tenant-a", radius=1, limit=1
    )

    assert edges[0].evidence_links
    assert edges[0].evidence_links[0].tenant_id == "tenant-a"
    assert edges[0].evidence_links[0].chunk_id == edges[0].metadata["chunk_id"]
    assert edges[0].evidence_links[0].chunk_id != edges[0].source_parent_id
    assert edges[0].document_id is not None


def _edge_row(
    tenant_id: str,
    subject_id: Any,
    object_id: Any,
    *,
    confidence: float = 0.9,
    created_at: datetime | None = None,
) -> dict[str, Any]:
    return {
        "id": uuid4(),
        "tenant_id": tenant_id,
        "subject_entity_id": subject_id,
        "object_entity_id": object_id,
        "relation_type": "RELATED_TO",
        "confidence": confidence,
        "document_id": uuid4(),
        "source_parent_id": uuid4(),
        "created_at": created_at or datetime(2026, 1, 10),
        "metadata": {"source": "characterization", "chunk_id": str(uuid4())},
    }

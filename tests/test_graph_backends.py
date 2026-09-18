"""Tests for GraphDBRouter and GraphBackend Protocol."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import uuid4

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.contracts import ArtifactKind, EvidenceLink
from triple_hybrid_rag.graph.backends import (
    GraphBackend,
    GraphBackendError,
    GraphDBRouter,
    GraphEdge,
    GraphPath,
)
from triple_hybrid_rag.types import SearchResult

# ── Fake backends ────────────────────────────────────────────────────────


class FakePuppyGraphBackend:
    """Minimal GraphBackend implementation that records calls."""

    def __init__(self, name: str = "puppygraph") -> None:
        self.name = name
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    async def search_graph(
        self,
        query: str,
        *,
        tenant_id: str,
        top_k: int,
        filters: Any | None = None,
    ) -> list[SearchResult]:
        self.calls.append(("search_graph", (query,), {"tenant_id": tenant_id, "top_k": top_k}))
        return []

    async def evidence_for_owner(
        self,
        *,
        tenant_id: str,
        owner_type: ArtifactKind,
        owner_id: str,
    ) -> list[EvidenceLink]:
        self.calls.append(
            ("evidence_for_owner", (), {"tenant_id": tenant_id, "owner_id": owner_id})
        )
        return []

    async def neighborhood(
        self,
        center_entity_id: str,
        *,
        tenant_id: str,
        radius: int = 1,
        limit: int = 50,
        filters: Any | None = None,
    ) -> list[GraphEdge]:
        self.calls.append(("neighborhood", (center_entity_id,), {"tenant_id": tenant_id}))
        return []

    async def find_paths(
        self,
        source_entity_id: str,
        target_entity_id: str,
        *,
        tenant_id: str,
        max_depth: int = 3,
        limit: int = 10,
        filters: Any | None = None,
    ) -> list[GraphPath]:
        self.calls.append(
            ("find_paths", (source_entity_id, target_entity_id), {"tenant_id": tenant_id})
        )
        return []

    async def temporal_slice(
        self,
        *,
        tenant_id: str,
        start_time: datetime,
        end_time: datetime,
        limit: int = 50,
        filters: Any | None = None,
    ) -> list[GraphEdge]:
        self.calls.append(
            ("temporal_slice", (), {"tenant_id": tenant_id, "start_time": start_time})
        )
        return []

    async def close(self) -> None:
        self.calls.append(("close", (), {}))


class FakeNeo4jBackend(FakePuppyGraphBackend):
    """Another backend for multi-backend tests."""

    def __init__(self) -> None:
        super().__init__(name="neo4j")


class FakeSQLFallbackBackend(FakePuppyGraphBackend):
    """SQL fallback for multi-backend tests."""

    def __init__(self) -> None:
        super().__init__(name="sql_fallback")


# ── Helpers ──────────────────────────────────────────────────────────────


def fake_search_result(chunk_id: str | None = None) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id or uuid4(),
        parent_id=uuid4(),
        document_id=uuid4(),
        text="test",
    )


# ── Tests ────────────────────────────────────────────────────────────────


class TestGraphDBRouter:
    """Suite covering router registration, per-tenant dispatch, and errors."""

    # ── Registration ─────────────────────────────────────────────────────

    def test_register_backend_stores_instance(self) -> None:
        router = GraphDBRouter()
        backend = FakePuppyGraphBackend()
        router.register_backend("pg", backend)
        assert "pg" in router.registered_backends()

    def test_register_multiple_backends(self) -> None:
        router = GraphDBRouter()
        router.register_backend("a", FakePuppyGraphBackend())
        router.register_backend("b", FakeNeo4jBackend())
        router.register_backend("c", FakeSQLFallbackBackend())
        assert router.registered_backends() == frozenset({"a", "b", "c"})

    # ── get_backend – default fallback ──────────────────────────────────

    def test_get_backend_returns_default_when_no_tenant_mapping(self) -> None:
        router = GraphDBRouter(default_backend="sql")
        sql = FakeSQLFallbackBackend()
        router.register_backend("sql", sql)
        backend = router.get_backend("tenant-unknown")
        assert backend is sql

    def test_get_backend_default_is_sql_fallback_when_not_specified(self) -> None:
        router = GraphDBRouter()
        sql = FakeSQLFallbackBackend()
        router.register_backend("sql_fallback", sql)
        backend = router.get_backend("any-tenant")
        assert backend is sql

    # ── set_tenant_backend / get_backend per-tenant ─────────────────────

    def test_set_tenant_backend_pins_tenant(self) -> None:
        router = GraphDBRouter()
        pg = FakePuppyGraphBackend()
        neo4j = FakeNeo4jBackend()
        router.register_backend("pg", pg)
        router.register_backend("neo4j", neo4j)
        router.set_tenant_backend("tenant-1", "pg")
        router.set_tenant_backend("tenant-2", "neo4j")
        assert router.get_backend("tenant-1") is pg
        assert router.get_backend("tenant-2") is neo4j

    def test_get_backend_falls_back_to_default_for_unmapped_tenant(self) -> None:
        router = GraphDBRouter(default_backend="fallback")
        fallback = FakeSQLFallbackBackend()
        router.register_backend("fallback", fallback)
        router.register_backend("pg", FakePuppyGraphBackend())
        router.set_tenant_backend("mapped-tenant", "pg")
        assert router.get_backend("mapped-tenant") is not fallback
        assert router.get_backend("unmapped-tenant") is fallback

    def test_tenant_backend_method_returns_name(self) -> None:
        router = GraphDBRouter(default_backend="sql")
        router.register_backend("sql", FakeSQLFallbackBackend())
        assert router.tenant_backend("any") == "sql"
        router.register_backend("neo4j", FakeNeo4jBackend())
        router.set_tenant_backend("custom", "neo4j")
        assert router.tenant_backend("custom") == "neo4j"
        assert router.tenant_backend("other") == "sql"

    # ── Error cases ─────────────────────────────────────────────────────

    def test_get_backend_raises_when_backend_not_registered(self) -> None:
        router = GraphDBRouter(default_backend="missing")
        with pytest.raises(GraphBackendError, match="not registered"):
            router.get_backend("any-tenant")

    def test_set_tenant_backend_raises_when_backend_not_registered(self) -> None:
        router = GraphDBRouter()
        with pytest.raises(GraphBackendError, match="not registered"):
            router.set_tenant_backend("tenant-x", "nonexistent")

    def test_set_tenant_backend_does_not_raise_for_registered_backend(self) -> None:
        router = GraphDBRouter()
        router.register_backend("neo4j", FakeNeo4jBackend())
        router.set_tenant_backend("tenant-x", "neo4j")  # should not raise

    # ── Protocol conformance ────────────────────────────────────────────

    def test_fake_backend_satisfies_graph_backend_protocol(self) -> None:
        backend: GraphBackend = FakePuppyGraphBackend()
        assert isinstance(backend, FakePuppyGraphBackend)

    # ── Integration: router handles dispatch correctly ──────────────────

    @pytest.mark.asyncio
    async def test_router_dispatches_to_correct_backend(self) -> None:
        router = GraphDBRouter(default_backend="sql")
        pg = FakePuppyGraphBackend()
        sql = FakeSQLFallbackBackend()
        router.register_backend("pg", pg)
        router.register_backend("sql", sql)
        router.set_tenant_backend("premium-tenant", "pg")

        pg_backend = router.get_backend("premium-tenant")
        await pg_backend.search_graph("hello", tenant_id="premium-tenant", top_k=5)
        assert len(pg.calls) == 1
        assert pg.calls[0][0] == "search_graph"

        sql_backend = router.get_backend("free-tenant")
        await sql_backend.search_graph("world", tenant_id="free-tenant", top_k=3)
        assert len(sql.calls) == 1
        assert sql.calls[0][0] == "search_graph"

    # ── Config integration ──────────────────────────────────────────────

    def test_config_accepts_valid_backend_values(self) -> None:
        for val in ("puppygraph", "neo4j", "sql_fallback"):
            config = RAGConfig(rag_graph_backend=val, _env_file=None)
            assert config.rag_graph_backend == val

    def test_config_accepts_case_insensitive_backend_values(self) -> None:
        config = RAGConfig(rag_graph_backend="NEO4J", _env_file=None)
        assert config.rag_graph_backend == "neo4j"

    def test_config_rejects_invalid_backend_values(self) -> None:
        with pytest.raises(ValueError, match="rag_graph_backend must be one of"):
            RAGConfig(rag_graph_backend="mysql", _env_file=None)

    def test_config_default_backend_value(self) -> None:
        config = RAGConfig(_env_file=None)
        assert config.rag_graph_backend == "sql_fallback"

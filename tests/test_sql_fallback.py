"""Tests for SQL graph fallback (graph/sql_fallback.py).

Validates error handling, timeout, cleanup, and normal operation of
``SQLGraphFallback`` using a fake asyncpg pool - no Docker or DB required.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Any
from uuid import UUID, uuid4

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.graph.sql_fallback import (
    SQLGraphFallback,
    SQLGraphFallbackError,
    SQLGraphFallbackTimeoutError,
)
from triple_hybrid_rag.types import SearchChannel

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeRow(dict[str, Any]):
    def get(self, key: str, default: Any = None) -> Any:
        return super().get(key, default)


class _QueryHandler:
    def __init__(self, handler: Callable[..., list[dict[str, Any]]]) -> None:
        self.handler = handler

    def __call__(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        return self.handler(sql, args)


class FakeConnection:
    """Returns rows from a query_plan based on SQL substring matching."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.query_plan: list[tuple[str, _QueryHandler]] = []
        self._fail_on_fetch: Exception | None = None

    def set_fail_on_fetch(self, exc: Exception) -> None:
        self._fail_on_fetch = exc

    async def fetch(self, sql: str, *args: Any) -> list[FakeRow]:
        self.calls.append((sql, args))
        if self._fail_on_fetch is not None:
            e = self._fail_on_fetch
            self._fail_on_fetch = None
            raise e
        for pattern, handler in self.query_plan:
            if pattern in sql:
                return [FakeRow(r) for r in handler(sql, args)]
        return []


class FakePool:
    def __init__(self) -> None:
        self.connection = FakeConnection()

    @asynccontextmanager
    async def acquire(self):
        yield self.connection


# ---------------------------------------------------------------------------
# Test data builders
# ---------------------------------------------------------------------------


def _entity_row(name: str = "Acme Corp") -> dict[str, Any]:
    return {"id": uuid4(), "name": name}


def _chunk_rows(n: int = 2) -> list[dict[str, Any]]:
    return [
        {
            "child_id": uuid4(),
            "parent_id": uuid4(),
            "document_id": uuid4(),
            "text": f"Chunk with entity mentions {i}",
            "page": i,
            "modality": "text",
            "match_count": 3 - i,
        }
        for i in range(n)
    ]


def _relation_row() -> dict[str, Any]:
    return {"related_id": uuid4()}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def pool() -> FakePool:
    return FakePool()


@pytest.fixture
def entity_chunk_pool(pool: FakePool) -> FakePool:
    pool.connection.query_plan = [
        ("FROM rag_entities", _QueryHandler(lambda _sql, _a: [_entity_row()])),
        ("FROM rag_entity_mentions", _QueryHandler(lambda _sql, _a: _chunk_rows(2))),
    ]
    return pool


@pytest.fixture
def entity_relation_chunk_pool(pool: FakePool) -> FakePool:
    pool.connection.query_plan = [
        ("FROM rag_entities", _QueryHandler(lambda _sql, _a: [_entity_row()])),
        ("FROM rag_relations", _QueryHandler(lambda _sql, _a: [_relation_row(), _relation_row()])),
        ("FROM rag_entity_mentions", _QueryHandler(lambda _sql, _a: _chunk_rows(2))),
    ]
    return pool


@pytest.fixture
def fallback(entity_chunk_pool: FakePool) -> SQLGraphFallback:
    return SQLGraphFallback(entity_chunk_pool)


# ===================================================================
# Empty input
# ===================================================================


@pytest.mark.asyncio
async def test_search_by_keywords_empty_returns_empty(fallback: SQLGraphFallback) -> None:
    assert await fallback.search_by_keywords([], tenant_id="t1") == []


@pytest.mark.asyncio
async def test_traverse_relations_empty_returns_empty(fallback: SQLGraphFallback) -> None:
    assert await fallback.traverse_relations([], tenant_id="t1") == []


@pytest.mark.asyncio
async def test_find_related_chunks_empty_returns_empty(fallback: SQLGraphFallback) -> None:
    assert await fallback.find_related_chunks([], tenant_id="t1") == []


# ===================================================================
# Normal operation
# ===================================================================


@pytest.mark.asyncio
async def test_search_by_keywords_returns_results(fallback: SQLGraphFallback) -> None:
    results = await fallback.search_by_keywords(["Acme"], tenant_id="t1", limit=10)
    assert len(results) == 2
    assert results[0].graph_score >= results[1].graph_score
    assert results[0].source_channel == SearchChannel.GRAPH
    assert "entity mentions" in results[0].text


@pytest.mark.asyncio
async def test_search_by_keywords_no_entity_match_returns_empty(pool: FakePool) -> None:
    pool.connection.query_plan = [
        ("FROM rag_entities", _QueryHandler(lambda _sql, _a: [])),
    ]
    fb = SQLGraphFallback(pool)
    results = await fb.search_by_keywords(["NoMatch"], tenant_id="t1")
    assert results == []


@pytest.mark.asyncio
async def test_search_by_keywords_entity_found_no_chunks_returns_empty(pool: FakePool) -> None:
    pool.connection.query_plan = [
        ("FROM rag_entities", _QueryHandler(lambda _sql, _a: [_entity_row()])),
        ("FROM rag_entity_mentions", _QueryHandler(lambda _sql, _a: [])),
    ]
    fb = SQLGraphFallback(pool)
    results = await fb.search_by_keywords(["Acme"], tenant_id="t1")
    assert results == []


@pytest.mark.asyncio
async def test_traverse_relations_returns_ids(pool: FakePool) -> None:
    pool.connection.query_plan = [
        ("FROM rag_relations", _QueryHandler(lambda _sql, _a: [_relation_row(), _relation_row()])),
    ]
    fb = SQLGraphFallback(pool)
    results = await fb.traverse_relations([uuid4()], tenant_id="t1", limit=10)
    assert len(results) == 2
    assert all(isinstance(r, UUID) for r in results)


@pytest.mark.asyncio
async def test_find_related_chunks_returns_results(entity_relation_chunk_pool: FakePool) -> None:
    fb = SQLGraphFallback(entity_relation_chunk_pool)
    results = await fb.find_related_chunks(["Acme"], tenant_id="t1", limit=10)
    assert len(results) == 2
    assert all(r.source_channel == SearchChannel.GRAPH for r in results)


@pytest.mark.asyncio
async def test_find_related_chunks_no_entity_match_returns_empty(pool: FakePool) -> None:
    pool.connection.query_plan = [
        ("FROM rag_entities", _QueryHandler(lambda _sql, _a: [])),
    ]
    fb = SQLGraphFallback(pool)
    results = await fb.find_related_chunks(["NoMatch"], tenant_id="t1")
    assert results == []


@pytest.mark.asyncio
async def test_find_related_chunks_entity_only_no_relations_falls_back(pool: FakePool) -> None:
    pool.connection.query_plan = [
        ("FROM rag_entities", _QueryHandler(lambda _sql, _a: [_entity_row("LoneEntity")])),
        ("FROM rag_relations", _QueryHandler(lambda _sql, _a: [])),
        ("FROM rag_entity_mentions", _QueryHandler(lambda _sql, _a: [])),
    ]
    fb = SQLGraphFallback(pool)
    results = await fb.find_related_chunks(["LoneEntity"], tenant_id="t1", limit=10)
    assert results == []


# ===================================================================
# Error handling
# ===================================================================


@pytest.mark.asyncio
async def test_search_by_keywords_db_error_is_explicit(fallback: SQLGraphFallback) -> None:
    fallback.pool.connection.set_fail_on_fetch(RuntimeError("private database detail"))
    with pytest.raises(SQLGraphFallbackError, match="search_by_keywords failed") as exc_info:
        await fallback.search_by_keywords(["Acme"], tenant_id="t1")
    assert "private database detail" not in str(exc_info.value)


@pytest.mark.asyncio
async def test_traverse_relations_db_error_is_explicit(pool: FakePool) -> None:
    pool.connection.set_fail_on_fetch(RuntimeError("connection lost"))
    fb = SQLGraphFallback(pool)
    with pytest.raises(SQLGraphFallbackError, match="traverse_relations failed"):
        await fb.traverse_relations([uuid4()], tenant_id="t1")


@pytest.mark.asyncio
async def test_find_related_chunks_db_error_is_explicit(pool: FakePool) -> None:
    pool.connection.set_fail_on_fetch(RuntimeError("connection lost"))
    fb = SQLGraphFallback(pool)
    with pytest.raises(SQLGraphFallbackError, match="find_related_chunks entity lookup failed"):
        await fb.find_related_chunks(["Acme"], tenant_id="t1")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method_name", ["search_by_keywords", "traverse_relations", "find_related_chunks"]
)
async def test_permission_errors_preserve_authorization_boundary(
    pool: FakePool, method_name: str
) -> None:
    failure = PermissionError("tenant access denied")
    pool.connection.set_fail_on_fetch(failure)
    fb = SQLGraphFallback(pool)
    arguments = [uuid4()] if method_name == "traverse_relations" else ["Acme"]
    with pytest.raises(PermissionError) as exc_info:
        await getattr(fb, method_name)(arguments, tenant_id="t1")
    assert exc_info.value is failure


# ===================================================================
# Timeout handling
# ===================================================================


@pytest.mark.asyncio
async def test_timeout_raises_typed_error() -> None:
    pool = FakePool()
    cfg = RAGConfig(rag_sql_fallback_timeout_seconds=0.001, _env_file=None)
    fb = SQLGraphFallback(pool, config=cfg)

    async def _fetch(_sql: str, *args: Any) -> Any:
        await asyncio.sleep(10)
        return []

    pool.connection.fetch = _fetch  # type: ignore[assignment]

    with pytest.raises(SQLGraphFallbackTimeoutError, match="search_by_keywords timed out"):
        await fb.search_by_keywords(["Acme"], tenant_id="t1")


@pytest.mark.asyncio
async def test_cancellation_propagates_and_stops_database_work() -> None:
    pool = FakePool()
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def fetch(_sql: str, *args: Any) -> list[FakeRow]:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()
        return []

    pool.connection.fetch = fetch  # type: ignore[assignment]
    fb = SQLGraphFallback(pool)
    task = asyncio.create_task(fb.search_by_keywords(["Acme"], tenant_id="t1"))
    await asyncio.wait_for(started.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert stopped.is_set()


@pytest.mark.asyncio
async def test_timeout_disabled_when_zero() -> None:
    pool = FakePool()
    cfg = RAGConfig(rag_sql_fallback_timeout_seconds=0, _env_file=None)
    fb = SQLGraphFallback(pool, config=cfg)
    assert await fb.search_by_keywords(["Acme"], tenant_id="t1") == []


# ===================================================================
# Cleanup / close
# ===================================================================


@pytest.mark.asyncio
async def test_close_does_not_raise() -> None:
    await SQLGraphFallback(FakePool()).close()


@pytest.mark.asyncio
async def test_close_is_idempotent() -> None:
    fb = SQLGraphFallback(FakePool())
    await fb.close()
    await fb.close()


@pytest.mark.asyncio
async def test_methods_raise_after_close() -> None:
    fb = SQLGraphFallback(FakePool())
    await fb.close()
    with pytest.raises(SQLGraphFallbackError, match="closed SQLGraphFallback"):
        await fb.search_by_keywords(["Acme"], "t1")
    with pytest.raises(SQLGraphFallbackError, match="closed SQLGraphFallback"):
        await fb.traverse_relations([uuid4()], "t1")
    with pytest.raises(SQLGraphFallbackError, match="closed SQLGraphFallback"):
        await fb.find_related_chunks(["Acme"], "t1")
    assert fb.pool.connection.calls == []


# ===================================================================
# Config integration
# ===================================================================


@pytest.mark.asyncio
async def test_uses_config_timeout() -> None:
    cfg = RAGConfig(rag_sql_fallback_timeout_seconds=15.0, _env_file=None)
    fb = SQLGraphFallback(FakePool(), config=cfg)
    assert fb._timeout == 15.0


@pytest.mark.asyncio
async def test_default_config_timeout() -> None:
    fb = SQLGraphFallback(FakePool())
    assert fb._timeout == 30.0


# ===================================================================
# GraphProjectionProvider protocol acceptance
# ===================================================================


class _FakeProjector:
    def __init__(self) -> None:
        self.events: list[tuple[Any, str]] = []

    async def project_event(self, event: Any, tenant_id: str) -> None:
        self.events.append((event, tenant_id))


@pytest.mark.asyncio
async def test_accepts_event_projection_provider() -> None:
    provider = _FakeProjector()
    fb = SQLGraphFallback(FakePool(), event_projection_provider=provider)
    assert fb._event_projection_provider is provider
    await fb.close()
    assert fb._event_projection_provider is None


# ===================================================================
# Edge cases
# ===================================================================


@pytest.mark.asyncio
async def test_unknown_modality_falls_back_to_text(pool: FakePool) -> None:
    pool.connection.query_plan = [
        ("FROM rag_entities", _QueryHandler(lambda _sql, _a: [_entity_row()])),
        (
            "FROM rag_entity_mentions",
            _QueryHandler(
                lambda _sql, _a: [
                    {
                        "child_id": uuid4(),
                        "parent_id": uuid4(),
                        "document_id": uuid4(),
                        "text": "weird modality",
                        "page": 1,
                        "modality": "unknown_modality_value",
                        "match_count": 1,
                    }
                ]
            ),
        ),
    ]
    fb = SQLGraphFallback(pool)
    results = await fb.search_by_keywords(["Acme"], tenant_id="t1")
    assert len(results) == 1
    assert results[0].modality.value == "text"


@pytest.mark.asyncio
async def test_find_related_chunks_accepts_topic_id(pool: FakePool) -> None:
    pool.connection.query_plan = [
        ("FROM rag_entities", _QueryHandler(lambda _sql, _a: [_entity_row()])),
        ("FROM rag_relations", _QueryHandler(lambda _sql, _a: [_relation_row()])),
        ("FROM rag_entity_mentions", _QueryHandler(lambda _sql, _a: _chunk_rows(1))),
    ]
    fb = SQLGraphFallback(pool)
    results = await fb.find_related_chunks(["Acme"], tenant_id="t1", limit=10, topic_id="t-1")
    assert len(results) == 1

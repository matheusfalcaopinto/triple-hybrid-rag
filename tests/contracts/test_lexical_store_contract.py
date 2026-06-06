# ruff: noqa: E402

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import pytest

pytestmark = pytest.mark.slow


def _load_stores_module() -> ModuleType:
    module_path = (
        Path(__file__).parents[2] / "src" / "triple_hybrid_rag" / "retrieval" / "stores.py"
    )
    spec = importlib.util.spec_from_file_location("test_lexical_stores_module", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_stores = _load_stores_module()
BM25LexicalStore = _stores.BM25LexicalStore
PostgresLexicalStore = _stores.PostgresLexicalStore
StoreCompatibilityError = _stores.StoreCompatibilityError


class FakeConnection:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows
        self.fetch_calls: list[tuple[str, tuple[Any, ...]]] = []

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        self.fetch_calls.append((sql, args))
        tenant_id = str(args[0])
        return [row for row in self.rows if row["tenant_id"] == tenant_id]


class FakeAcquire:
    def __init__(self, connection: FakeConnection) -> None:
        self.connection = connection

    async def __aenter__(self) -> FakeConnection:
        return self.connection

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        return None


class FakePool:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.connection = FakeConnection(rows)

    def acquire(self) -> FakeAcquire:
        return FakeAcquire(self.connection)


@pytest.mark.asyncio
async def test_postgres_fts_store_uses_tenant_collection_and_filters_results() -> None:
    pool = FakePool([_row("tenant-a", 0.9), _row("tenant-b", 0.8)])
    store = PostgresLexicalStore(pool)

    results = await store.search_text(
        "refund policy",
        tenant_id="tenant-a",
        top_k=5,
        filters={"collection": "policies", "namespace": "tenant:tenant-a"},
    )

    assert [result.metadata["tenant_id"] for result in results] == ["tenant-a"]
    sql, args = pool.connection.fetch_calls[0]
    assert "rag_lexical_search" in sql
    assert args == ("tenant-a", "refund policy", 5, "policies")


@pytest.mark.asyncio
async def test_postgres_fts_store_rejects_tenant_namespace_mismatch_before_sql() -> None:
    pool = FakePool([_row("tenant-a", 0.9)])
    store = PostgresLexicalStore(pool)

    with pytest.raises(StoreCompatibilityError, match="tenant namespace mismatch"):
        await store.search_text(
            "refund policy",
            tenant_id="tenant-a",
            top_k=5,
            filters={"tenant_id": "tenant-b", "namespace": "tenant:tenant-a"},
        )

    assert pool.connection.fetch_calls == []


@pytest.mark.asyncio
async def test_bm25_store_remains_experiment_gated_without_eval_artifact() -> None:
    store = BM25LexicalStore()

    with pytest.raises(StoreCompatibilityError, match="experiment-gated"):
        await store.search_text("refund", tenant_id="tenant-a", top_k=5)


def _row(tenant_id: str, score: float) -> dict[str, Any]:
    return {
        "tenant_id": tenant_id,
        "child_id": uuid5(NAMESPACE_URL, f"{tenant_id}:lexical:child"),
        "parent_id": uuid5(NAMESPACE_URL, f"{tenant_id}:lexical:parent"),
        "document_id": uuid5(NAMESPACE_URL, f"{tenant_id}:lexical:document"),
        "text": f"lexical:{tenant_id}:refund policy",
        "page": 1,
        "modality": "text",
        "rank": score,
    }

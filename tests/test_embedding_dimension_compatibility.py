from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from triple_hybrid_rag.config import RAGConfig


def _load_stores_module() -> ModuleType:
    module_path = (
        Path(__file__).parents[1] / "src" / "triple_hybrid_rag" / "retrieval" / "stores.py"
    )
    spec = importlib.util.spec_from_file_location("test_dimension_stores_module", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_stores = _load_stores_module()
PostgresVectorStore = _stores.PostgresVectorStore
StoreCompatibilityError = _stores.StoreCompatibilityError


class FakeConnection:
    def __init__(self) -> None:
        self.fetch_calls: list[tuple[str, tuple[Any, ...]]] = []

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        self.fetch_calls.append((sql, args))
        return []


class FakeAcquire:
    def __init__(self, connection: FakeConnection) -> None:
        self.connection = connection

    async def __aenter__(self) -> FakeConnection:
        return self.connection

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        return None


class FakePool:
    def __init__(self) -> None:
        self.connection = FakeConnection()

    def acquire(self) -> FakeAcquire:
        return FakeAcquire(self.connection)


@pytest.mark.asyncio
async def test_vector_store_rejects_wrong_dimensions() -> None:
    pool = FakePool()
    store = PostgresVectorStore(
        pool,
        config=RAGConfig(rag_embed_dim_store=4, rag_embed_model="fake-model"),
    )

    with pytest.raises(StoreCompatibilityError, match="dimension mismatch"):
        await store.search_vector(
            [0.1, 0.2, 0.3],
            tenant_id="tenant-a",
            top_k=5,
            filters={"model_id": "fake-model", "namespace": "tenant:tenant-a"},
        )

    assert pool.connection.fetch_calls == []


@pytest.mark.asyncio
async def test_vector_store_rejects_request_dimension_mismatch_before_sql() -> None:
    pool = FakePool()
    store = PostgresVectorStore(
        pool,
        config=RAGConfig(rag_embed_dim_store=4, rag_embed_model="fake-model"),
    )

    with pytest.raises(StoreCompatibilityError, match="store expects 4"):
        await store.search_vector(
            [0.1, 0.2, 0.3, 0.4, 0.5],
            tenant_id="tenant-a",
            top_k=5,
            filters={"dimensions": 5, "model_id": "fake-model", "namespace": "tenant:tenant-a"},
        )

    assert pool.connection.fetch_calls == []


@pytest.mark.asyncio
async def test_vector_store_rejects_namespace_mismatch_before_sql() -> None:
    pool = FakePool()
    store = PostgresVectorStore(
        pool,
        config=RAGConfig(rag_embed_dim_store=4, rag_embed_model="fake-model"),
    )

    with pytest.raises(StoreCompatibilityError, match="tenant namespace mismatch"):
        await store.search_vector(
            [0.1, 0.2, 0.3, 0.4],
            tenant_id="tenant-a",
            top_k=5,
            filters={"model_id": "fake-model", "namespace": "tenant:tenant-b"},
        )

    assert pool.connection.fetch_calls == []

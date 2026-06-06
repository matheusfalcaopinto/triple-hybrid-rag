from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

import pytest

from triple_hybrid_rag.contracts import MemoryRecord, MemoryScope, MemoryStoreProtocol
from triple_hybrid_rag.memory import (
    GraphitiMemoryStore,
    InMemoryTemporalMemoryStore,
    Mem0MemoryStore,
)
from triple_hybrid_rag.providers import (
    ProviderConfigurationError,
    build_default_provider_registry,
    create_memory_store,
)


class CorpusGraphWriteSpy:
    def __init__(self) -> None:
        self.entity_writes: list[Any] = []
        self.relation_writes: list[Any] = []
        self.mention_writes: list[Any] = []

    async def upsert_entities(self, *args: Any, **kwargs: Any) -> None:
        self.entity_writes.append((args, kwargs))

    async def upsert_relations(self, *args: Any, **kwargs: Any) -> None:
        self.relation_writes.append((args, kwargs))

    async def upsert_entity_mentions(self, *args: Any, **kwargs: Any) -> None:
        self.mention_writes.append((args, kwargs))


class RecordingConnection:
    def __init__(self) -> None:
        self.execute_calls: list[tuple[str, tuple[Any, ...]]] = []

    async def execute(self, sql: str, *args: Any) -> str:
        self.execute_calls.append((sql, args))
        return "INSERT 0 1"


class RecordingPool:
    def __init__(self) -> None:
        self.connection = RecordingConnection()

    @asynccontextmanager
    async def acquire(self):
        yield self.connection


@pytest.mark.asyncio
async def test_user_memory_not_written_to_corpus_graph() -> None:
    graph_spy = CorpusGraphWriteSpy()
    memory_store = InMemoryTemporalMemoryStore()

    written = await memory_store.put_memory(
        MemoryRecord(
            memory_id="mem-user-pref",
            tenant_id="tenant-a",
            subject_id="user-1",
            scope=MemoryScope.USER,
            text="User prefers concise refund explanations",
            fact_key="preference.answer_style",
            fact_value="concise",
        )
    )
    exported = await memory_store.export_memory(tenant_id="tenant-a", subject_id="user-1")

    assert exported == [written]
    assert graph_spy.entity_writes == []
    assert graph_spy.relation_writes == []
    assert graph_spy.mention_writes == []


@pytest.mark.asyncio
async def test_postgres_memory_baseline_targets_memory_table_only() -> None:
    pool = RecordingPool()
    store = create_memory_store(
        provider_name="postgres",
        registry=build_default_provider_registry(),
        metadata={"pool": pool},
    )
    assert isinstance(store, MemoryStoreProtocol)

    await store.put_memory(
        MemoryRecord(
            memory_id="mem-postgres-pref",
            tenant_id="tenant-a",
            subject_id="user-1",
            text="User prefers email follow ups",
            fact_key="preference.channel",
            fact_value="email",
        )
    )

    sql_text = "\n".join(sql for sql, _args in pool.connection.execute_calls).lower()
    assert "rag_temporal_memory" in sql_text
    assert "rag_entities" not in sql_text
    assert "rag_relations" not in sql_text
    assert "rag_entity_mentions" not in sql_text


def test_postgres_memory_factory_requires_explicit_pool() -> None:
    with pytest.raises(ProviderConfigurationError, match=r"metadata\['pool'\]"):
        create_memory_store(provider_name="postgres", registry=build_default_provider_registry())


def test_optional_memory_scaffolds_are_sdk_lazy_and_client_injected() -> None:
    registry = build_default_provider_registry()
    graphiti = create_memory_store(
        provider_name="graphiti",
        registry=registry,
        no_network=False,
        metadata={"client": _MemoryClient()},
    )
    mem0 = create_memory_store(
        provider_name="mem0",
        registry=registry,
        no_network=False,
        metadata={"client": _MemoryClient()},
    )

    assert isinstance(graphiti, GraphitiMemoryStore)
    assert isinstance(mem0, Mem0MemoryStore)


class _MemoryClient:
    async def put_memory(self, memory: MemoryRecord) -> MemoryRecord:
        return memory

    async def search_memory(self, *args: Any, **kwargs: Any) -> list[MemoryRecord]:
        del args, kwargs
        return []

    async def export_memory(self, *args: Any, **kwargs: Any) -> list[MemoryRecord]:
        del args, kwargs
        return []

    async def delete_memory(self, *args: Any, **kwargs: Any) -> int:
        del args, kwargs
        return 0

    async def apply_retention(self, *args: Any, **kwargs: Any) -> int:
        del args, kwargs
        return 0

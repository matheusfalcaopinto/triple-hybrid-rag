from __future__ import annotations

import importlib
from dataclasses import replace
from datetime import datetime, timedelta
from typing import Any

import pytest

from triple_hybrid_rag.capabilities import CAPABILITY_REGISTRY, CapabilityLifecycle
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.contracts import MemoryRecord, MemoryScope, MemoryStatus
from triple_hybrid_rag.memory import MemoryStoreError
from triple_hybrid_rag.providers import build_default_provider_registry, create_memory_store

Mem0MemoryStore = importlib.import_module("triple_hybrid_rag.memory_mem0").Mem0MemoryStore


class FakeMem0Client:
    def __init__(self) -> None:
        self.records: dict[str, MemoryRecord] = {}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def health(self) -> dict[str, Any]:
        return {"ready": True}

    async def put_memory(self, memory: MemoryRecord) -> MemoryRecord:
        self.calls.append(("put_memory", {"tenant_id": memory.tenant_id}))
        self.records[memory.memory_id] = memory
        return memory

    async def search_memory(self, **payload: Any) -> dict[str, list[dict[str, Any]]]:
        self.calls.append(("search_memory", dict(payload)))
        query = str(payload["query"]).lower()
        memories = [
            _memory_to_mem0_raw(record)
            for record in self.records.values()
            if not query or query in record.text.lower() or query in (record.fact_key or "").lower()
        ]
        return {"results": memories}

    async def list_memories(self, **payload: Any) -> dict[str, list[dict[str, Any]]]:
        self.calls.append(("list_memories", dict(payload)))
        return {"results": [_memory_to_mem0_raw(record) for record in self.records.values()]}

    async def update_memory(self, **payload: Any) -> MemoryRecord | None:
        self.calls.append(("update_memory", dict(payload)))
        record = self.records.get(str(payload["memory_id"]))
        if record is None:
            return None
        updates = dict(payload["updates"])
        updated = replace(record, **updates, updated_at=NOW + timedelta(minutes=5))
        self.records[updated.memory_id] = updated
        return updated

    async def delete_memory(self, **payload: Any) -> dict[str, int]:
        self.calls.append(("delete_memory", dict(payload)))
        deleted = 0
        for memory_id in payload.get("memory_ids") or []:
            record = self.records.get(memory_id)
            if record is None:
                continue
            self.records[memory_id] = replace(
                record,
                status=MemoryStatus.DELETED,
                deleted_at=NOW + timedelta(minutes=10),
            )
            deleted += 1
        return {"deleted": deleted}


NOW = datetime(2026, 5, 15, 12, 0, 0)


def _memory(
    memory_id: str,
    tenant_id: str,
    subject_id: str,
    text: str,
    *,
    created_at: datetime,
    scope: MemoryScope = MemoryScope.USER,
    agent_id: str | None = None,
) -> MemoryRecord:
    return MemoryRecord(
        memory_id=memory_id,
        tenant_id=tenant_id,
        subject_id=subject_id,
        scope=scope,
        text=text,
        fact_key="preference.topic",
        fact_value=text,
        agent_id=agent_id,
        created_at=created_at,
        updated_at=created_at,
    )


def _memory_to_mem0_raw(memory: MemoryRecord) -> dict[str, Any]:
    metadata = {
        **memory.metadata,
        "tenant_id": memory.tenant_id,
        "subject_id": memory.subject_id,
        "scope": memory.scope.value,
        "status": memory.status.value,
        "fact_key": memory.fact_key,
        "fact_value": memory.fact_value,
        "agent_id": memory.agent_id,
        "created_at": memory.created_at.isoformat(),
        "updated_at": memory.updated_at.isoformat(),
        "deleted_at": memory.deleted_at.isoformat() if memory.deleted_at else None,
    }
    return {
        "id": memory.memory_id,
        "user_id": memory.subject_id,
        "memory": memory.text,
        "score": memory.confidence,
        "metadata": metadata,
    }


@pytest.mark.asyncio
async def test_create_and_search_mem0_memory_is_tenant_and_subject_scoped() -> None:
    client = FakeMem0Client()
    store = Mem0MemoryStore(client=client)

    created = await store.put_memory(
        _memory("mem-a", "tenant-a", "user-1", "refund preference concise", created_at=NOW)
    )
    await store.put_memory(
        _memory("mem-b", "tenant-b", "user-1", "refund preference verbose", created_at=NOW)
    )
    tenant_a = await store.search_memory(
        "refund",
        tenant_id="tenant-a",
        subject_id="user-1",
        top_k=10,
    )
    tenant_b_read = await store.search_memory(
        "refund",
        tenant_id="tenant-b",
        subject_id="user-1",
        top_k=10,
    )

    assert created.metadata["memory_provider"] == "mem0"
    assert created.metadata["memory_namespace"] == "mem0_memory"
    assert created.metadata["corpus_graph_backend"] == "none"
    assert [record.memory_id for record in tenant_a] == ["mem-a"]
    assert [record.memory_id for record in tenant_b_read] == ["mem-b"]
    assert client.calls[-1][1]["filters"]["tenant_id"] == "tenant-b"
    assert client.calls[-1][1]["filters"]["corpus_graph_backend"] == "none"


@pytest.mark.asyncio
async def test_mem0_update_delete_list_and_agent_memory_scope() -> None:
    client = FakeMem0Client()
    store = Mem0MemoryStore(client=client)
    await store.put_memory(
        _memory(
            "agent-a",
            "tenant-a",
            "agent-subject",
            "agent remembers escalation policy",
            created_at=NOW,
            scope=MemoryScope.AGENT,
            agent_id="agent-7",
        )
    )

    updated = await store.update_memory(
        tenant_id="tenant-a",
        subject_id="agent-subject",
        memory_id="agent-a",
        updates={"text": "agent remembers refund escalation", "tenant_id": "tenant-b"},
    )
    listed = await store.list_memory(tenant_id="tenant-a", subject_id="agent-subject")
    deleted = await store.delete_memory(
        tenant_id="tenant-a",
        subject_id="agent-subject",
        memory_ids=["agent-a"],
    )
    after_delete = await store.search_memory(
        "refund",
        tenant_id="tenant-a",
        subject_id="agent-subject",
        scopes=[MemoryScope.AGENT],
        top_k=10,
    )

    assert updated is not None
    assert updated.tenant_id == "tenant-a"
    assert updated.scope == MemoryScope.AGENT
    assert updated.text == "agent remembers refund escalation"
    assert [record.memory_id for record in listed] == ["agent-a"]
    assert deleted == 1
    assert after_delete == []


@pytest.mark.asyncio
async def test_mem0_temporal_queries_are_deterministic() -> None:
    client = FakeMem0Client()
    store = Mem0MemoryStore(client=client)
    old = _memory("old", "tenant-a", "user-1", "project alpha", created_at=NOW - timedelta(days=2))
    current = _memory("current", "tenant-a", "user-1", "project alpha", created_at=NOW)
    future = _memory("future", "tenant-a", "user-1", "project alpha", created_at=NOW + timedelta(days=2))

    await store.put_memory(old)
    await store.put_memory(current)
    await store.put_memory(future)

    since_results = await store.search_memory(
        "project",
        tenant_id="tenant-a",
        subject_id="user-1",
        top_k=10,
        filters={"created_after": (NOW - timedelta(hours=1)).isoformat()},
    )
    as_of_results = await store.search_memory(
        "project",
        tenant_id="tenant-a",
        subject_id="user-1",
        top_k=10,
        filters={"as_of": NOW.isoformat()},
    )

    assert [record.memory_id for record in since_results] == ["current", "future"]
    assert [record.memory_id for record in as_of_results] == ["old", "current"]


@pytest.mark.asyncio
async def test_missing_mem0_configuration_is_safe_and_redacted() -> None:
    store = Mem0MemoryStore(api_key="secret-token")
    health = await store.health()

    assert health.ready is False
    assert health.conditions == {
        "Configured": False,
        "Reachable": False,
        "Authenticated": False,
        "Ready": False,
    }
    assert "secret-token" not in health.message
    with pytest.raises(MemoryStoreError, match="endpoint/auth config"):
        await store.search_memory("x", tenant_id="tenant-a", subject_id="user-1", top_k=1)


def test_mem0_provider_factory_uses_production_adapter_without_network() -> None:
    client = FakeMem0Client()
    store = create_memory_store(
        provider_name="mem0",
        registry=build_default_provider_registry(),
        no_network=False,
        metadata={"client": client},
    )

    assert isinstance(store, Mem0MemoryStore)


def test_mem0_provider_is_not_default_memory_backend() -> None:
    config = RAGConfig(_env_file=None)

    assert config.rag_memory_store_provider == "postgres"


def test_mem0_memory_capability_is_production_ready_but_disabled_by_default() -> None:
    definition = CAPABILITY_REGISTRY["mem0_memory"]

    assert definition.lifecycle_state == CapabilityLifecycle.PRODUCTION_READY
    assert definition.default_enabled is False
    assert definition.requires_eval_gate is False
    assert definition.metadata is not None
    assert definition.metadata["safe_default"] == "optional_not_default_memory_backend"
    assert definition.metadata["eval_gate_evidence_source"] == "tests/test_mem0_memory.py"
    assert definition.metadata["storage_boundary"] == "mem0_memory_not_corpus_graph"

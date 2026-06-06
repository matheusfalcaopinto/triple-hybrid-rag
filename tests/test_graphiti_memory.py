from __future__ import annotations

import importlib
from dataclasses import replace
from datetime import datetime, timedelta
from typing import Any

import pytest

from triple_hybrid_rag.capabilities import CAPABILITY_REGISTRY, CapabilityLifecycle
from triple_hybrid_rag.contracts import MemoryRecord, MemoryScope, MemoryStatus
from triple_hybrid_rag.memory import MemoryStoreError
from triple_hybrid_rag.providers import build_default_provider_registry, create_memory_store

GraphitiMemoryStore = importlib.import_module(
    "triple_hybrid_rag.memory_graphiti"
).GraphitiMemoryStore


class FakeGraphitiClient:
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
            _memory_to_raw(record)
            for record in self.records.values()
            if not query or query in record.text.lower() or query in (record.fact_key or "").lower()
        ]
        return {"memories": memories}

    async def list_memories(self, **payload: Any) -> dict[str, list[dict[str, Any]]]:
        self.calls.append(("list_memories", dict(payload)))
        return {"memories": [_memory_to_raw(record) for record in self.records.values()]}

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
) -> MemoryRecord:
    return MemoryRecord(
        memory_id=memory_id,
        tenant_id=tenant_id,
        subject_id=subject_id,
        scope=scope,
        text=text,
        fact_key="preference.topic",
        fact_value=text,
        created_at=created_at,
        updated_at=created_at,
    )


def _memory_to_raw(memory: MemoryRecord) -> dict[str, Any]:
    return {
        "memory_id": memory.memory_id,
        "tenant_id": memory.tenant_id,
        "subject_id": memory.subject_id,
        "scope": memory.scope.value,
        "status": memory.status.value,
        "text": memory.text,
        "fact_key": memory.fact_key,
        "fact_value": memory.fact_value,
        "confidence": memory.confidence,
        "evidence_links": [],
        "metadata": dict(memory.metadata),
        "created_at": memory.created_at.isoformat(),
        "updated_at": memory.updated_at.isoformat(),
        "expires_at": memory.expires_at.isoformat() if memory.expires_at else None,
        "deleted_at": memory.deleted_at.isoformat() if memory.deleted_at else None,
        "compression": dict(memory.compression),
        "contradiction": dict(memory.contradiction),
        "retention": dict(memory.retention),
    }


@pytest.mark.asyncio
async def test_graphiti_memory_crud_is_tenant_and_subject_scoped() -> None:
    client = FakeGraphitiClient()
    store = GraphitiMemoryStore(client=client)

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
    updated = await store.update_memory(
        tenant_id="tenant-a",
        subject_id="user-1",
        memory_id="mem-a",
        updates={"text": "refund preference detailed", "tenant_id": "tenant-b"},
    )
    deleted = await store.delete_memory(
        tenant_id="tenant-a",
        subject_id="user-1",
        memory_ids=["mem-a"],
    )
    after_delete = await store.search_memory(
        "refund",
        tenant_id="tenant-a",
        subject_id="user-1",
        top_k=10,
    )

    assert created.metadata["memory_provider"] == "graphiti"
    assert created.metadata["graph_namespace"] == "graphiti_memory"
    assert created.metadata["corpus_graph_backend"] == "none"
    assert [record.memory_id for record in tenant_a] == ["mem-a"]
    assert [record.memory_id for record in tenant_b_read] == ["mem-b"]
    assert updated is not None
    assert updated.tenant_id == "tenant-a"
    assert updated.text == "refund preference detailed"
    assert deleted == 1
    assert after_delete == []


@pytest.mark.asyncio
async def test_graphiti_temporal_queries_are_deterministic() -> None:
    client = FakeGraphitiClient()
    store = GraphitiMemoryStore(client=client)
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
async def test_missing_graphiti_configuration_is_safe_and_redacted() -> None:
    store = GraphitiMemoryStore(api_key="secret-token")
    health = await store.health()

    assert health.ready is False
    assert health.conditions == {
        "Configured": False,
        "Reachable": False,
        "Authenticated": False,
        "Ready": False,
    }
    with pytest.raises(MemoryStoreError, match="endpoint/auth config"):
        await store.search_memory("x", tenant_id="tenant-a", subject_id="user-1", top_k=1)


def test_graphiti_provider_factory_uses_production_adapter_without_network() -> None:
    client = FakeGraphitiClient()
    store = create_memory_store(
        provider_name="graphiti",
        registry=build_default_provider_registry(),
        no_network=False,
        metadata={"client": client},
    )

    assert isinstance(store, GraphitiMemoryStore)


def test_graphiti_memory_capability_is_production_ready_but_disabled_by_default() -> None:
    definition = CAPABILITY_REGISTRY["graphiti_memory"]

    assert definition.lifecycle_state == CapabilityLifecycle.PRODUCTION_READY
    assert definition.default_enabled is False
    assert definition.requires_eval_gate is False
    assert definition.metadata is not None
    assert definition.metadata["safe_default"] == "optional_not_default_memory_backend"
    assert definition.metadata["eval_gate_evidence_source"] == "tests/test_graphiti_memory.py"

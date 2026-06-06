from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import pytest

from triple_hybrid_rag.contracts import MemoryRecord, MemoryScope, MemoryStatus, MemoryStoreProtocol
from triple_hybrid_rag.memory import (
    GraphitiMemoryStore,
    InMemoryTemporalMemoryStore,
    Mem0MemoryStore,
    MemoryStoreError,
)


@pytest.mark.asyncio
async def test_memory_store_is_tenant_subject_and_scope_scoped() -> None:
    store = InMemoryTemporalMemoryStore()

    await store.put_memory(
        _memory("mem-a", tenant_id="tenant-a", subject_id="user-1", text="likes refund emails")
    )
    await store.put_memory(
        _memory("mem-b", tenant_id="tenant-a", subject_id="user-2", text="likes refund emails")
    )
    await store.put_memory(
        _memory("mem-c", tenant_id="tenant-b", subject_id="user-1", text="likes refund emails")
    )
    await store.put_memory(
        _memory(
            "mem-d",
            tenant_id="tenant-a",
            subject_id="user-1",
            scope=MemoryScope.SESSION,
            text="session refund draft",
        )
    )

    results = await store.search_memory(
        "refund",
        tenant_id="tenant-a",
        subject_id="user-1",
        scopes=[MemoryScope.USER],
        top_k=10,
    )

    assert isinstance(store, MemoryStoreProtocol)
    assert [record.memory_id for record in results] == ["mem-a"]


@pytest.mark.asyncio
async def test_memory_export_delete_and_retention_are_subject_scoped() -> None:
    store = InMemoryTemporalMemoryStore()
    expired_at = datetime(2026, 1, 1, 12, 0, 0)

    await store.put_memory(_memory("mem-a", tenant_id="tenant-a", subject_id="user-1"))
    await store.put_memory(_memory("mem-b", tenant_id="tenant-a", subject_id="user-2"))
    await store.put_memory(
        _memory(
            "mem-expired",
            tenant_id="tenant-a",
            subject_id="user-1",
            text="temporary session note",
            expires_at=expired_at,
        )
    )

    exported = await store.export_memory(tenant_id="tenant-a", subject_id="user-1")
    expired_count = await store.apply_retention(
        tenant_id="tenant-a",
        subject_id="user-1",
        now=expired_at + timedelta(seconds=1),
    )
    deleted_count = await store.delete_memory(
        tenant_id="tenant-a",
        subject_id="user-1",
        memory_ids=["mem-a"],
    )
    remaining = await store.search_memory("refund", tenant_id="tenant-a", top_k=10)
    full_export = await store.export_memory(
        tenant_id="tenant-a",
        subject_id="user-1",
        include_deleted=True,
    )

    assert [record.memory_id for record in exported] == ["mem-a", "mem-expired"]
    assert expired_count == 1
    assert deleted_count == 1
    assert [record.memory_id for record in remaining] == ["mem-b"]
    assert {record.memory_id: record.status for record in full_export} == {
        "mem-a": MemoryStatus.DELETED,
        "mem-expired": MemoryStatus.EXPIRED,
    }


@pytest.mark.asyncio
async def test_conflicting_memory_requires_resolution() -> None:
    store = InMemoryTemporalMemoryStore()
    trusted = await store.put_memory(
        _memory(
            "mem-coffee",
            tenant_id="tenant-a",
            subject_id="user-1",
            text="User prefers coffee",
            fact_key="preference.drink",
            fact_value="coffee",
            status=MemoryStatus.TRUSTED,
        )
    )

    conflict = await store.put_memory(
        _memory(
            "mem-tea",
            tenant_id="tenant-a",
            subject_id="user-1",
            text="User prefers tea",
            fact_key="preference.drink",
            fact_value="tea",
        )
    )
    trusted_results = await store.search_memory(
        "tea",
        tenant_id="tenant-a",
        subject_id="user-1",
        top_k=10,
    )
    pending_results = await store.search_memory(
        "tea",
        tenant_id="tenant-a",
        subject_id="user-1",
        top_k=10,
        filters={"resolution_policy": "allow_conflicts"},
    )

    assert trusted.status == MemoryStatus.TRUSTED
    assert conflict.status == MemoryStatus.PENDING_CONFLICT
    assert conflict.contradiction["conflicts_with"] == ["mem-coffee"]
    assert conflict.contradiction["candidate_value"] == "tea"
    assert trusted_results == []
    assert [record.memory_id for record in pending_results] == ["mem-tea"]


@pytest.mark.asyncio
async def test_retrieval_trace_and_compression_metadata_are_first_class_memory() -> None:
    store = InMemoryTemporalMemoryStore()
    trace_memory = _memory(
        "mem-trace",
        tenant_id="tenant-a",
        subject_id="agent-1",
        scope=MemoryScope.RETRIEVAL_TRACE,
        text="trace reused refund routing plan",
        source_trace_id="trace-123",
        compression={"algorithm": "extractive-summary", "source_tokens": 512, "summary_tokens": 64},
        metadata={"route": "triple_hybrid"},
    )

    await store.put_memory(trace_memory)
    results = await store.search_memory(
        "refund routing",
        tenant_id="tenant-a",
        subject_id="agent-1",
        scopes=[MemoryScope.RETRIEVAL_TRACE],
        top_k=5,
    )

    assert [record.memory_id for record in results] == [trace_memory.memory_id]
    assert results[0].source_trace_id == "trace-123"
    assert results[0].compression["summary_tokens"] == 64


@pytest.mark.asyncio
async def test_optional_graphiti_and_mem0_scaffolds_require_injected_clients() -> None:
    for store in (GraphitiMemoryStore(), Mem0MemoryStore()):
        with pytest.raises(MemoryStoreError, match="injected SDK client"):
            await store.search_memory("refund", tenant_id="tenant-a", subject_id="user-1", top_k=1)


def _memory(
    memory_id: str,
    *,
    tenant_id: str = "tenant-a",
    subject_id: str = "user-1",
    scope: MemoryScope = MemoryScope.USER,
    text: str = "refund preference memory",
    fact_key: str | None = None,
    fact_value: str | None = None,
    status: MemoryStatus = MemoryStatus.ACTIVE,
    source_trace_id: str | None = None,
    compression: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    expires_at: datetime | None = None,
) -> MemoryRecord:
    return MemoryRecord(
        memory_id=memory_id,
        tenant_id=tenant_id,
        text=text,
        subject_id=subject_id,
        scope=scope,
        status=status,
        fact_key=fact_key,
        fact_value=fact_value,
        source_trace_id=source_trace_id,
        compression=compression or {},
        metadata=metadata or {},
        expires_at=expires_at,
    )

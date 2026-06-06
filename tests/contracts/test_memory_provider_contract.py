from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.contracts import MemoryRecord, MemoryScope, MemoryStatus, MemoryStoreProtocol
from triple_hybrid_rag.memory import GraphitiMemoryStore, Mem0MemoryStore, MemoryStoreError
from triple_hybrid_rag.providers import build_default_provider_registry, create_memory_store


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider_name", "store_type"),
    [("graphiti", GraphitiMemoryStore), ("mem0", Mem0MemoryStore)],
)
async def test_external_memory_provider_crud_retention_and_tenant_isolation(
    provider_name: str,
    store_type: type[GraphitiMemoryStore] | type[Mem0MemoryStore],
) -> None:
    client = ContractMemoryClient()
    store = create_memory_store(
        provider_name=provider_name,
        config=_config_for(provider_name),
        registry=build_default_provider_registry(),
        no_network=False,
        metadata={"client": client},
    )
    assert isinstance(store, store_type)
    assert isinstance(store, MemoryStoreProtocol)

    expired_at = datetime(2026, 1, 1, 12, 0, 0)
    await store.put_memory(_memory("mem-a", tenant_id="tenant-a", subject_id="user-1"))
    await store.put_memory(_memory("mem-b", tenant_id="tenant-b", subject_id="user-1"))
    await store.put_memory(
        _memory(
            "mem-expiring",
            tenant_id="tenant-a",
            subject_id="user-1",
            text="temporary refund context",
            expires_at=expired_at,
        )
    )
    updated = await store.put_memory(
        _memory(
            "mem-a",
            tenant_id="tenant-a",
            subject_id="user-1",
            text="updated refund preference",
            fact_value="email",
        )
    )
    tenant_a_results = await store.search_memory(
        "refund",
        tenant_id="tenant-a",
        subject_id="user-1",
        scopes=[MemoryScope.USER],
        top_k=10,
    )
    tenant_b_results = await store.search_memory("refund", tenant_id="tenant-b", top_k=10)
    expired_count = await store.apply_retention(
        tenant_id="tenant-a", subject_id="user-1", now=expired_at + timedelta(seconds=1)
    )
    deleted_count = await store.delete_memory(
        tenant_id="tenant-a", subject_id="user-1", memory_ids=["mem-a"]
    )
    exported = await store.export_memory(
        tenant_id="tenant-a", subject_id="user-1", include_deleted=True
    )

    assert updated.text == "updated refund preference"
    assert [record.memory_id for record in tenant_a_results] == ["mem-a", "mem-expiring"]
    assert [record.memory_id for record in tenant_b_results] == ["mem-b"]
    assert expired_count == 1
    assert deleted_count == 1
    assert {record.memory_id: record.status for record in exported} == {
        "mem-a": MemoryStatus.DELETED,
        "mem-expiring": MemoryStatus.EXPIRED,
    }
    assert client.corpus_graph_writes == []


@pytest.mark.asyncio
@pytest.mark.parametrize("store", [GraphitiMemoryStore(), Mem0MemoryStore()])
async def test_external_memory_provider_missing_config_is_not_ready(
    store: GraphitiMemoryStore | Mem0MemoryStore,
) -> None:
    health = await store.health()

    assert health.ready is False
    assert health.conditions == {
        "Configured": False,
        "Reachable": False,
        "Authenticated": False,
        "Ready": False,
    }
    assert "secret" not in health.message.lower()
    with pytest.raises(MemoryStoreError, match="endpoint/auth config"):
        await store.search_memory("refund", tenant_id="tenant-a", top_k=1)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_name", ["graphiti", "mem0"])
async def test_external_memory_provider_unreachable_errors_are_sanitized(
    provider_name: str,
) -> None:
    store = _external_store(provider_name, UnreachableMemoryClient(f"{provider_name}-secret-value"))
    health = await store.health()

    assert health.ready is False
    assert health.conditions["Configured"] is True
    assert health.conditions["Reachable"] is False
    assert health.conditions["Authenticated"] is False
    assert "secret-value" not in health.message
    assert "token" not in health.message.lower()


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_name", ["graphiti", "mem0"])
async def test_external_memory_provider_redacts_raw_configured_api_key_from_errors(
    provider_name: str,
) -> None:
    raw_key = "abc123-raw-key"
    store = _external_store(provider_name, RawKeyErrorMemoryClient(raw_key), api_key=raw_key)

    health = await store.health()
    with pytest.raises(MemoryStoreError) as exc_info:
        await store.search_memory("refund", tenant_id="tenant-a", subject_id="user-1", top_k=1)

    assert raw_key not in health.message
    assert raw_key not in str(exc_info.value)
    assert "<redacted>" in health.message
    assert "<redacted>" in str(exc_info.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_name", ["graphiti", "mem0"])
async def test_external_memory_provider_auth_failure_is_not_ready(
    provider_name: str,
) -> None:
    store = _external_store(provider_name, ContractMemoryClient(ready=False))
    health = await store.health()

    assert health.ready is False
    assert health.conditions["Configured"] is True
    assert health.conditions["Reachable"] is True
    assert health.conditions["Authenticated"] is True
    assert health.conditions["Ready"] is False


class ContractMemoryClient:
    def __init__(self, *, ready: bool = True) -> None:
        self.ready = ready
        self.records: dict[str, MemoryRecord] = {}
        self.corpus_graph_writes: list[tuple[str, Any]] = []

    async def health(self) -> dict[str, Any]:
        return {"ready": self.ready}

    async def put_memory(self, memory: MemoryRecord) -> MemoryRecord:
        existing = self.records.get(memory.memory_id)
        prepared = memory if existing is None else memory
        self.records[memory.memory_id] = prepared
        return prepared

    async def search_memory(
        self,
        *,
        query: str,
        tenant_id: str,
        subject_id: str | None,
        scopes: list[str],
        top_k: int,
        include_pending: bool,
        include_expired: bool,
        filters: dict[str, Any],
    ) -> list[MemoryRecord]:
        del include_pending, filters
        query_terms = set(query.lower().split())
        results = []
        for record in self.records.values():
            if record.tenant_id != tenant_id:
                continue
            if subject_id and record.subject_id != subject_id:
                continue
            if scopes and record.scope.value not in scopes:
                continue
            if record.status == MemoryStatus.DELETED:
                continue
            if record.status == MemoryStatus.EXPIRED and not include_expired:
                continue
            if query_terms and not query_terms.intersection(record.text.lower().split()):
                continue
            results.append(record)
        return sorted(results, key=lambda record: record.memory_id)[:top_k]

    async def export_memory(
        self, *, tenant_id: str, subject_id: str, include_deleted: bool
    ) -> list[MemoryRecord]:
        return [
            record
            for record in sorted(self.records.values(), key=lambda item: item.memory_id)
            if record.tenant_id == tenant_id
            and record.subject_id == subject_id
            and (
                include_deleted or record.status not in {MemoryStatus.DELETED, MemoryStatus.EXPIRED}
            )
        ]

    async def delete_memory(
        self,
        *,
        tenant_id: str,
        subject_id: str,
        memory_ids: list[str],
        scopes: list[str],
        before: str | None,
    ) -> dict[str, int]:
        del before
        changed = 0
        for memory_id in memory_ids:
            record = self.records.get(memory_id)
            if record is None or record.tenant_id != tenant_id or record.subject_id != subject_id:
                continue
            if scopes and record.scope.value not in scopes:
                continue
            self.records[memory_id] = _replace_status(record, MemoryStatus.DELETED)
            changed += 1
        return {"deleted": changed}

    async def apply_retention(self, *, tenant_id: str, subject_id: str, now: str) -> dict[str, int]:
        cutoff = datetime.fromisoformat(now)
        changed = 0
        for memory_id, record in list(self.records.items()):
            if record.tenant_id != tenant_id or record.subject_id != subject_id:
                continue
            if record.expires_at is None or record.expires_at > cutoff:
                continue
            self.records[memory_id] = _replace_status(record, MemoryStatus.EXPIRED)
            changed += 1
        return {"expired": changed}


class UnreachableMemoryClient:
    def __init__(self, secret: str) -> None:
        self.secret = secret

    async def health(self) -> dict[str, Any]:
        raise RuntimeError(f"provider rejected bearer token {self.secret}")


class RawKeyErrorMemoryClient:
    def __init__(self, raw_key: str) -> None:
        self.raw_key = raw_key

    async def health(self) -> dict[str, Any]:
        raise RuntimeError(f"provider rejected {self.raw_key}")

    async def search_memory(self, **_kwargs: Any) -> list[MemoryRecord]:
        raise RuntimeError(f"operation failed for {self.raw_key}")


def _replace_status(record: MemoryRecord, status: MemoryStatus) -> MemoryRecord:
    return MemoryRecord(
        memory_id=record.memory_id,
        tenant_id=record.tenant_id,
        text=record.text,
        evidence_links=record.evidence_links,
        created_at=record.created_at,
        metadata=record.metadata,
        subject_id=record.subject_id,
        scope=record.scope,
        status=status,
        fact_key=record.fact_key,
        fact_value=record.fact_value,
        session_id=record.session_id,
        agent_id=record.agent_id,
        source_trace_id=record.source_trace_id,
        confidence=record.confidence,
        updated_at=datetime.utcnow(),
        expires_at=record.expires_at,
        deleted_at=datetime.utcnow(),
        compression=record.compression,
        contradiction=record.contradiction,
        retention=record.retention,
    )


def _config_for(provider_name: str) -> RAGConfig:
    values: dict[str, Any] = {"rag_memory_store_provider": provider_name}
    if provider_name == "graphiti":
        values.update(
            {"graphiti_base_url": "https://graphiti.example.test", "graphiti_api_key": "x"}
        )
    else:
        values.update({"mem0_base_url": "https://mem0.example.test", "mem0_api_key": "x"})
    return RAGConfig(**values)


def _external_store(
    provider_name: str, client: Any, *, api_key: str = ""
) -> GraphitiMemoryStore | Mem0MemoryStore:
    if provider_name == "graphiti":
        return GraphitiMemoryStore(client=client, api_key=api_key)
    return Mem0MemoryStore(client=client, api_key=api_key)


def _memory(
    memory_id: str,
    *,
    tenant_id: str,
    subject_id: str,
    text: str = "refund preference memory",
    fact_value: str | None = None,
    expires_at: datetime | None = None,
) -> MemoryRecord:
    return MemoryRecord(
        memory_id=memory_id,
        tenant_id=tenant_id,
        subject_id=subject_id,
        scope=MemoryScope.USER,
        text=text,
        fact_key="preference.channel",
        fact_value=fact_value or "chat",
        expires_at=expires_at,
    )

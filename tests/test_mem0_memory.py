from __future__ import annotations

import importlib
import sys
from dataclasses import replace
from datetime import datetime, timedelta
from types import ModuleType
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
    future = _memory(
        "future", "tenant-a", "user-1", "project alpha", created_at=NOW + timedelta(days=2)
    )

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
async def test_mem0_can_build_explicit_sdk_client_without_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sdk_module = ModuleType("mem0")

    class FakeMem0SDKClient:
        def __init__(self) -> None:
            self.records: dict[str, dict[str, Any]] = {}
            self.calls: list[tuple[str, dict[str, Any]]] = []

        def add(
            self,
            messages: list[dict[str, str]],
            *,
            user_id: str,
            metadata: dict[str, Any],
            expiration_date: datetime | None,
            infer: bool,
        ) -> dict[str, list[dict[str, Any]]]:
            payload = {
                "messages": messages,
                "user_id": user_id,
                "metadata": metadata,
                "expiration_date": expiration_date,
                "infer": infer,
            }
            self.calls.append(("add", payload))
            raw = {
                "id": metadata["memory_id"],
                "user_id": user_id,
                "memory": messages[0]["content"],
                "metadata": metadata,
            }
            self.records[metadata["memory_id"]] = raw
            return {"results": [raw]}

        def search(
            self,
            query: str,
            *,
            top_k: int,
            filters: dict[str, Any],
            show_expired: bool,
        ) -> dict[str, list[dict[str, Any]]]:
            payload = {
                "query": query,
                "top_k": top_k,
                "filters": filters,
                "show_expired": show_expired,
            }
            self.calls.append(("search", payload))
            return {"results": list(self.records.values())[:top_k]}

    created_clients: list[FakeMem0SDKClient] = []

    class FakeMemory:
        @staticmethod
        def from_config(config: dict[str, Any]) -> FakeMem0SDKClient:
            client = FakeMem0SDKClient()
            client.calls.append(("from_config", config))
            created_clients.append(client)
            return client

    sdk_module.Memory = FakeMemory  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mem0", sdk_module)

    sdk_config = {
        "llm": {
            "provider": "ollama",
            "config": {"model": "llama-local", "ollama_base_url": "http://127.0.0.1:11434"},
        },
        "embedder": {
            "provider": "openai",
            "config": {"model": "embed-local", "openai_base_url": "http://127.0.0.1:11434/v1"},
        },
        "vector_store": {
            "provider": "qdrant",
            "config": {"host": "127.0.0.1", "port": 6333, "collection_name": "mem0"},
        },
    }
    store = Mem0MemoryStore(
        use_sdk=True,
        sdk_config=sdk_config,
    )
    created = await store.put_memory(
        _memory("sdk-mem", "tenant-a", "user-1", "sdk backed memory", created_at=NOW)
    )
    results = await store.search_memory(
        "sdk",
        tenant_id="tenant-a",
        subject_id="user-1",
        top_k=5,
    )

    assert created.memory_id == "sdk-mem"
    assert isinstance(store.client, FakeMem0SDKClient)
    assert created_clients[0].calls[0] == ("from_config", sdk_config)
    assert store.client.calls[1][0] == "add"
    assert store.client.calls[1][1]["messages"] == [
        {"role": "user", "content": "sdk backed memory"}
    ]
    assert store.client.calls[1][1]["user_id"] == "user-1"
    assert store.client.calls[1][1]["metadata"]["tenant_id"] == "tenant-a"
    assert store.client.calls[2] == (
        "search",
        {
            "query": "sdk",
            "top_k": 5,
            "filters": {
                "tenant_id": "tenant-a",
                "subject_id": "user-1",
                "user_id": "user-1",
                "corpus_graph_backend": "none",
                "memory_provider": "mem0",
            },
            "show_expired": False,
        },
    )
    assert [record.memory_id for record in results] == ["sdk-mem"]


def test_mem0_sdk_rejects_cloud_default_config_without_explicit_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sdk_module = ModuleType("mem0")
    sdk_module.Memory = object  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mem0", sdk_module)

    store = Mem0MemoryStore(
        use_sdk=True,
        sdk_config={
            "llm": {"provider": "openai", "config": {"model": "gpt-5-mini"}},
            "embedder": {"provider": "openai", "config": {"model": "text-embedding-3-small"}},
            "vector_store": {"provider": "qdrant", "config": {"path": "/tmp/qdrant"}},
        },
    )

    with pytest.raises(MemoryStoreError, match="rejects llm provider 'openai'"):
        store._client()  # noqa: SLF001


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


def test_mem0_provider_factory_wires_sdk_config_without_network() -> None:
    settings_kwargs: dict[str, Any] = {"_env_file": None}
    sdk_config = {
        "llm": {
            "provider": "ollama",
            "config": {"model": "local-chat", "ollama_base_url": "http://127.0.0.1:11434"},
        },
        "embedder": {
            "provider": "ollama",
            "config": {"model": "local-embed", "ollama_base_url": "http://127.0.0.1:11434"},
        },
        "vector_store": {"provider": "qdrant", "config": {"host": "127.0.0.1"}},
    }
    store = create_memory_store(
        provider_name="mem0",
        registry=build_default_provider_registry(),
        config=RAGConfig(
            mem0_use_sdk=True,
            mem0_sdk_config=sdk_config,
            **settings_kwargs,
        ),
        no_network=False,
    )

    assert isinstance(store, Mem0MemoryStore)
    assert store.use_sdk is True
    assert store.sdk_config == sdk_config
    assert store.allow_cloud_sdk is False


def test_mem0_provider_is_not_default_memory_backend() -> None:
    settings_kwargs: dict[str, Any] = {"_env_file": None}
    config = RAGConfig(**settings_kwargs)

    assert config.rag_memory_store_provider == "postgres"


@pytest.mark.asyncio
async def test_native_mutations_verify_ownership_before_any_write() -> None:
    foreign = _memory_to_mem0_raw(
        _memory("foreign-id", "tenant-b", "user-1", "private", created_at=NOW)
    )

    class NativeClient:
        def __init__(self) -> None:
            self.mutations: list[str] = []

        def get_all(self, **kwargs: Any) -> dict[str, Any]:
            # Even a buggy/misconfigured SDK filter may return a foreign row.
            return {"results": [foreign]}

        def delete(self, memory_id: str) -> None:
            self.mutations.append(memory_id)

        def update(self, memory_id: str, **kwargs: Any) -> None:
            self.mutations.append(memory_id)

    client = NativeClient()
    store = Mem0MemoryStore(client=client)
    assert (
        await store.update_memory(
            tenant_id="tenant-a",
            subject_id="user-1",
            memory_id="foreign-id",
            updates={"text": "overwrite"},
        )
        is None
    )
    assert (
        await store.delete_memory(
            tenant_id="tenant-a", subject_id="user-1", memory_ids=["foreign-id"]
        )
        == 0
    )
    assert client.mutations == []


@pytest.mark.parametrize("provider,key", [("openai", "base_url"), ("ollama", "ollama_base_url")])
def test_local_sdk_rejects_ignored_or_remote_endpoint(provider: str, key: str) -> None:
    endpoint = "http://127.0.0.1:9999" if provider == "openai" else "https://remote.example.invalid"
    store = Mem0MemoryStore(
        use_sdk=True,
        sdk_config={
            "llm": {"provider": provider, "config": {key: endpoint}},
            "embedder": {"provider": "ollama", "config": {"model": "local"}},
            "vector_store": {"provider": "qdrant", "config": {"path": "/tmp/synthetic"}},
        },
    )
    with pytest.raises(MemoryStoreError, match="rejects"):
        store._client()


def test_local_sdk_disallows_telemetry_before_constructor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEM0_TELEMETRY", "true")
    store = Mem0MemoryStore(
        use_sdk=True,
        sdk_config={
            "llm": {"provider": "ollama", "config": {"ollama_base_url": "http://127.0.0.1:11434"}},
            "embedder": {
                "provider": "ollama",
                "config": {"ollama_base_url": "http://127.0.0.1:11434"},
            },
            "vector_store": {"provider": "qdrant", "config": {"path": "/tmp/synthetic"}},
        },
    )
    with pytest.raises(MemoryStoreError, match="MEM0_TELEMETRY=false"):
        store._client()


def test_local_ollama_embedding_avoids_sdk_constructor_model_pull(monkeypatch):
    configs = []
    sdk_module = ModuleType("mem0")

    class Memory:
        @staticmethod
        def from_config(config):
            configs.append(config)
            return object()

    sdk_module.Memory = Memory
    monkeypatch.setitem(sys.modules, "mem0", sdk_module)
    monkeypatch.setenv("MEM0_TELEMETRY", "false")
    original = {
        "llm": {
            "provider": "ollama",
            "config": {"model": "synthetic-chat", "ollama_base_url": "http://127.0.0.1:11434"},
        },
        "embedder": {
            "provider": "ollama",
            "config": {
                "model": "synthetic-embed",
                "ollama_base_url": "http://127.0.0.1:11434",
                "embedding_dims": 8,
            },
        },
        "vector_store": {"provider": "qdrant", "config": {"path": "/tmp/synthetic"}},
    }
    Mem0MemoryStore(use_sdk=True, sdk_config=original)._client()
    assert configs[0]["embedder"] == {
        "provider": "openai",
        "config": {
            "model": "synthetic-embed",
            "embedding_dims": 8,
            "openai_base_url": "http://127.0.0.1:11434/v1",
            "api_key": "ollama-local",
        },
    }
    assert original["embedder"]["provider"] == "ollama"


def test_local_huggingface_requires_offline_loading():
    store = Mem0MemoryStore(
        use_sdk=True,
        sdk_config={
            "llm": {
                "provider": "openai",
                "config": {"openai_base_url": "http://127.0.0.1:9999/v1"},
            },
            "embedder": {"provider": "huggingface", "config": {"model": "not-downloaded"}},
            "vector_store": {"provider": "qdrant", "config": {"path": "/tmp/synthetic"}},
        },
    )
    with pytest.raises(MemoryStoreError, match="local_files_only"):
        store._client()


def test_local_ollama_requires_actual_endpoint_key():
    store = Mem0MemoryStore(
        use_sdk=True,
        sdk_config={
            "llm": {"provider": "ollama", "config": {"host": "127.0.0.1"}},
            "embedder": {
                "provider": "openai",
                "config": {"openai_base_url": "http://127.0.0.1:9999/v1"},
            },
            "vector_store": {"provider": "qdrant", "config": {"path": "/tmp/synthetic"}},
        },
    )
    with pytest.raises(MemoryStoreError, match="llm.ollama_base_url"):
        store._client()


def test_mem0_memory_capability_remains_scaffold_until_live_gate_passes() -> None:
    definition = CAPABILITY_REGISTRY["mem0_memory"]

    assert definition.lifecycle_state == CapabilityLifecycle.SCAFFOLD_ONLY
    assert definition.default_enabled is False
    assert definition.requires_eval_gate is True
    assert definition.metadata is not None
    assert definition.metadata["safe_default"] == "optional_not_default_memory_backend"
    assert definition.metadata["eval_gate_evidence_source"] == "tests/test_mem0_memory.py"
    assert definition.metadata["storage_boundary"] == "mem0_memory_not_corpus_graph"

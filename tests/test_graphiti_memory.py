from __future__ import annotations

import asyncio
import importlib
import inspect
import json
import os
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest

from triple_hybrid_rag.capabilities import CAPABILITY_REGISTRY, CapabilityLifecycle
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.contracts import MemoryRecord, MemoryScope, MemoryStatus
from triple_hybrid_rag.memory import MemoryStoreError
from triple_hybrid_rag.providers import build_default_provider_registry, create_memory_store

graphiti_memory_mod = importlib.import_module("triple_hybrid_rag.memory_graphiti")
GraphitiMemoryStore = graphiti_memory_mod.GraphitiMemoryStore


def test_public_memory_import_resolves_graphiti_adapter() -> None:
    memory_pkg = importlib.import_module("triple_hybrid_rag.memory")

    assert memory_pkg.GraphitiMemoryStore is GraphitiMemoryStore
    assert memory_pkg._GraphitiMemoryStoreBase is not GraphitiMemoryStore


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
async def test_graphiti_can_build_explicit_sdk_client_without_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sdk_module = ModuleType("graphiti_core")

    class FakeDriver:
        def __init__(self) -> None:
            self.nodes: dict[str, Any] = {}

    class FakeEpisodicNode:
        def __init__(self, *, uuid: str, group_id: str, content: str) -> None:
            self.uuid = uuid
            self.group_id = group_id
            self.content = content
            self.name = uuid

        @classmethod
        async def get_by_uuid(cls, driver: FakeDriver, uuid: str) -> FakeEpisodicNode | None:
            return driver.nodes.get(uuid)

    class FakeGraphitiSDKClient:
        def __init__(
            self,
            uri: str,
            *,
            llm_client: object,
            embedder: object,
            cross_encoder: object,
            graph_driver: object | None = None,
        ) -> None:
            self.uri = uri
            self.llm_client = llm_client
            self.embedder = embedder
            self.cross_encoder = cross_encoder
            self.graph_driver = graph_driver
            self.driver = FakeDriver()
            self.calls: list[tuple[str, dict[str, Any]]] = []

        async def add_episode(self, **payload: Any) -> object:
            self.calls.append(("add_episode", dict(payload)))
            self.driver.nodes[payload["uuid"]] = FakeEpisodicNode(
                uuid=payload["uuid"],
                group_id=payload["group_id"],
                content=payload["episode_body"],
            )
            return object()

        async def search(
            self,
            query: str,
            *,
            group_ids: list[str],
            num_results: int,
        ) -> list[object]:
            self.calls.append(
                ("search", {"query": query, "group_ids": group_ids, "num_results": num_results})
            )
            episode_uuid = self.calls[0][1]["uuid"]
            edge = type(
                "FakeEntityEdge",
                (),
                {
                    "uuid": "edge-1",
                    "group_id": group_ids[0],
                    "fact": "sdk backed memory",
                    "score": 0.9,
                    "episodes": [episode_uuid],
                    "attributes": {},
                },
            )()
            wrong_subject_edge = type(
                "FakeEntityEdge",
                (),
                {
                    "uuid": "edge-2",
                    "group_id": "thr-memory:v1:tenant:tenant-a:subject:user-2",
                    "fact": "sdk backed memory from another subject",
                    "score": 1.0,
                    "episodes": ["wrong-subject-episode"],
                    "attributes": {},
                },
            )()
            return [edge, wrong_subject_edge]

    sdk_module.Graphiti = FakeGraphitiSDKClient  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "graphiti_core", sdk_module)
    monkeypatch.setattr(
        graphiti_memory_mod, "_graphiti_episode_node_class", lambda: FakeEpisodicNode
    )

    llm_client = object()
    embedder = object()
    cross_encoder = object()
    store = GraphitiMemoryStore(
        use_sdk=True,
        sdk_config={
            "uri": "bolt://127.0.0.1:7687",
            "llm_client": llm_client,
            "embedder": embedder,
            "cross_encoder": cross_encoder,
        },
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
    assert isinstance(store.client, FakeGraphitiSDKClient)
    assert store.client.uri == "bolt://127.0.0.1:7687"
    assert store.client.calls[0][0] == "add_episode"
    payload = store.client.calls[0][1]
    assert payload["name"] != "sdk-mem"
    assert payload["name"] == payload["uuid"]
    episode = json.loads(payload["episode_body"])
    assert episode["graphiti_memory_envelope"] == "triple-hybrid-rag.memory.v1"
    assert episode["public_memory_id"] == "sdk-mem"
    assert episode["text"] == "sdk backed memory"
    assert episode["tenant_id"] == "tenant-a"
    assert episode["subject_id"] == "user-1"
    assert payload["source_description"].startswith("triple-hybrid-rag memory")
    assert payload["reference_time"] == NOW
    assert payload["group_id"] == graphiti_memory_mod._graphiti_group_id(  # noqa: SLF001
        "tenant-a", "user-1"
    )
    assert payload["group_id"].startswith("thr_memory_v1_")
    assert ":" not in payload["group_id"]
    assert store.client.calls[1] == (
        "search",
        {
            "query": "sdk",
            "group_ids": graphiti_memory_mod._graphiti_group_ids(  # noqa: SLF001
                "tenant-a", "user-1"
            ),
            "num_results": 5,
        },
    )
    assert [record.memory_id for record in results] == ["sdk-mem"]
    assert results[0].subject_id == "user-1"


@pytest.mark.asyncio
async def test_graphiti_core_add_episode_requires_returned_episode_for_create_proof() -> None:
    class FakeDriver:
        _database = "neo4j"

    class GraphitiCoreLikeClient:
        __module__ = "graphiti_core.graphiti"

        def __init__(self) -> None:
            self.driver = FakeDriver()
            self.add_called = False

        async def add_episode(self, **payload: Any) -> object:
            self.add_called = True
            return object()

        async def search(self, query: str, *, group_ids: list[str], num_results: int) -> list[Any]:
            return []

    client = GraphitiCoreLikeClient()
    store = GraphitiMemoryStore(client=client)

    with pytest.raises(MemoryStoreError, match="did not return an episode"):
        await store.put_memory(
            _memory("sdk-mem", "tenant-a", "user-a", "sdk backed memory", created_at=NOW)
        )

    assert client.add_called is True


@pytest.mark.asyncio
async def test_graphiti_core_add_episode_omits_uuid_and_verifies_returned_episode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeDriver:
        _database = "neo4j"

    class FakeEpisode:
        def __init__(self, *, content: str) -> None:
            self.content = content

    class FakeAddEpisodeResult:
        def __init__(self, episode: FakeEpisode) -> None:
            self.episode = episode

    class GraphitiCoreLikeClient:
        __module__ = "graphiti_core.graphiti"

        def __init__(self) -> None:
            self.driver = FakeDriver()
            self.payload: dict[str, Any] | None = None

        async def add_episode(self, **payload: Any) -> FakeAddEpisodeResult:
            self.payload = dict(payload)
            return FakeAddEpisodeResult(FakeEpisode(content=payload["episode_body"]))

        async def search(self, query: str, *, group_ids: list[str], num_results: int) -> list[Any]:
            return []

    monkeypatch.setattr(graphiti_memory_mod, "_graphiti_group_id", lambda *_args: "neo4j")
    client = GraphitiCoreLikeClient()
    store = GraphitiMemoryStore(client=client)

    created = await store.put_memory(
        _memory("sdk-mem", "tenant-a", "user-a", "sdk backed memory", created_at=NOW)
    )

    assert created.memory_id == "sdk-mem"
    assert client.payload is not None
    assert "uuid" not in client.payload
    assert client.payload["name"]
    assert client.payload["group_id"] == "neo4j"


@pytest.mark.asyncio
async def test_graphiti_native_search_does_not_stamp_requested_subject_on_unowned_edges() -> None:
    class NativeLikeClient:
        async def add_episode(self, **payload: Any) -> object:
            return object()

        async def search(
            self,
            query: str,
            *,
            group_ids: list[str],
            num_results: int,
        ) -> list[object]:
            return [
                type(
                    "Edge",
                    (),
                    {
                        "uuid": "wrong",
                        "group_id": "thr-memory:v1:tenant:tenant-a:subject:user-b",
                        "fact": "belongs to another subject",
                        "score": 1.0,
                        "attributes": {},
                    },
                )()
            ]

    store = GraphitiMemoryStore(client=NativeLikeClient())

    assert (
        await store.search_memory("belongs", tenant_id="tenant-a", subject_id="user-a", top_k=5)
        == []
    )


@pytest.mark.asyncio
async def test_graphiti_native_search_falls_back_to_scoped_episode_envelopes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class NativeLikeClient:
        async def add_episode(self, **payload: Any) -> object:
            return object()

        async def search(
            self,
            query: str,
            *,
            group_ids: list[str],
            num_results: int,
        ) -> list[object]:
            return []

    async def fake_export(client: Any, tenant_id: str, subject_id: str) -> list[MemoryRecord]:
        return [
            _memory("mem-a", tenant_id, subject_id, "concise refund answer", created_at=NOW),
            _memory("mem-b", tenant_id, subject_id, "verbose travel answer", created_at=NOW),
        ]

    monkeypatch.setattr(graphiti_memory_mod, "_looks_like_graphiti_core_client", lambda _c: True)
    monkeypatch.setattr(graphiti_memory_mod, "_graphiti_native_export", fake_export)
    store = GraphitiMemoryStore(client=NativeLikeClient())

    results = await store.search_memory(
        "refund", tenant_id="tenant-a", subject_id="user-a", top_k=5
    )

    assert [record.memory_id for record in results] == ["mem-a"]


@pytest.mark.asyncio
async def test_graphiti_native_sdk_requires_driver_for_durable_crud() -> None:
    class NativeLikeClient:
        async def add_episode(self, **payload: Any) -> object:
            return object()

        async def search(
            self,
            query: str,
            *,
            group_ids: list[str],
            num_results: int,
        ) -> list[object]:
            return []

    store = GraphitiMemoryStore(client=NativeLikeClient())

    with pytest.raises(MemoryStoreError, match="EpisodicNode|requires client.driver"):
        await store.export_memory(tenant_id="tenant-a", subject_id="user-a")
    with pytest.raises(MemoryStoreError, match="EpisodicNode|requires client.driver"):
        await store.update_memory(
            tenant_id="tenant-a",
            subject_id="user-a",
            memory_id="mem-1",
            updates={"text": "new"},
        )
    with pytest.raises(MemoryStoreError, match="EpisodicNode|requires client.driver"):
        await store.delete_memory(tenant_id="tenant-a", subject_id="user-a", memory_ids=["mem-1"])


@pytest.mark.asyncio
async def test_graphiti_native_episode_export_update_and_delete_round_trip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeDriver:
        def __init__(self) -> None:
            self.nodes: dict[str, Any] = {}
            self.saved: list[str] = []
            self.deleted: list[str] = []

    class FakeEpisodicNode:
        def __init__(self, *, uuid: str, group_id: str, content: str, name: str) -> None:
            self.uuid = uuid
            self.group_id = group_id
            self.content = content
            self.name = name
            self.source_description = ""
            self.valid_at = NOW

        @classmethod
        async def get_by_group_ids(
            cls,
            driver: FakeDriver,
            group_ids: list[str],
            limit: int | None = None,
            uuid_cursor: str | None = None,
        ) -> list[FakeEpisodicNode]:
            nodes = sorted(
                (node for node in driver.nodes.values() if node.group_id in group_ids),
                key=lambda node: node.uuid,
            )
            if uuid_cursor is not None:
                nodes = [node for node in nodes if node.uuid > uuid_cursor]
            return nodes[:limit]

        @classmethod
        async def get_by_uuid(cls, driver: FakeDriver, uuid: str) -> FakeEpisodicNode | None:
            return driver.nodes.get(uuid)

        async def save(self, driver: FakeDriver) -> None:
            driver.nodes[self.uuid] = self
            driver.saved.append(self.uuid)

        async def delete(self, driver: FakeDriver) -> None:
            driver.nodes.pop(self.uuid, None)
            driver.deleted.append(self.uuid)

    class NativeClient:
        def __init__(self) -> None:
            self.driver = FakeDriver()
            self.added: list[dict[str, Any]] = []
            self.removed: list[str] = []

        async def add_episode(self, **payload: Any) -> object:
            self.added.append(dict(payload))
            self.driver.nodes[payload["uuid"]] = FakeEpisodicNode(
                uuid=payload["uuid"],
                group_id=payload["group_id"],
                content=payload["episode_body"],
                name=payload["name"],
            )
            return object()

        async def search(self, query: str, *, group_ids: list[str], num_results: int) -> list[Any]:
            return [
                type(
                    "FakeEntityEdge",
                    (),
                    {
                        "uuid": f"edge-{node.uuid}",
                        "group_id": node.group_id,
                        "fact": "stale extracted fact from original graph edge",
                        "score": 0.9,
                        "episodes": [node.uuid],
                        "attributes": {},
                    },
                )()
                for node in self.driver.nodes.values()
                if node.group_id in group_ids
            ]

        async def remove_episode(self, episode_uuid: str) -> None:
            self.removed.append(episode_uuid)
            episode = self.driver.nodes.get(episode_uuid)
            if episode is not None:
                await episode.delete(self.driver)

    monkeypatch.setattr(
        graphiti_memory_mod, "_graphiti_episode_node_class", lambda: FakeEpisodicNode
    )
    client = NativeClient()
    store = GraphitiMemoryStore(client=client)
    health = await store.health()
    original = _memory(
        "native-mem",
        "tenant-a",
        "user-a",
        "original text",
        created_at=NOW,
        scope=MemoryScope.SESSION,
    )
    original = replace(
        original,
        session_id="session-1",
        metadata={"source": "unit"},
        compression={"kind": "none"},
        retention={"policy": "short"},
    )

    created = await store.put_memory(original)
    tenant_b_same_public_id = _memory(
        "native-mem",
        "tenant-b",
        "user-a",
        "tenant b text",
        created_at=NOW,
        scope=MemoryScope.SESSION,
    )
    await store.put_memory(replace(tenant_b_same_public_id, metadata={"source": "tenant-b"}))
    exported = await store.export_memory(tenant_id="tenant-a", subject_id="user-a")
    updated = await store.update_memory(
        tenant_id="tenant-a",
        subject_id="user-a",
        memory_id="native-mem",
        updates={"text": "updated text", "metadata": {"source": "updated"}},
    )
    after_update = await store.export_memory(tenant_id="tenant-a", subject_id="user-a")
    tenant_b_after_update = await store.export_memory(tenant_id="tenant-b", subject_id="user-a")
    search_after_update = await store.search_memory(
        "original", tenant_id="tenant-a", subject_id="user-a", top_k=5
    )
    expiring = replace(
        _memory("native-expiring", "tenant-a", "user-a", "temporary", created_at=NOW),
        expires_at=NOW - timedelta(minutes=1),
    )
    await store.put_memory(expiring)
    expired = await store.apply_retention(
        tenant_id="tenant-a", subject_id="user-a", now=NOW + timedelta(minutes=1)
    )
    after_retention = await store.export_memory(
        tenant_id="tenant-a", subject_id="user-a", include_deleted=True
    )
    deleted = await store.delete_memory(
        tenant_id="tenant-a", subject_id="user-a", memory_ids=["native-mem"]
    )
    after_delete = await store.export_memory(tenant_id="tenant-a", subject_id="user-a")

    assert health.ready is True
    assert health.conditions == {
        "Configured": True,
        "Reachable": True,
        "Authenticated": True,
        "Ready": True,
    }
    assert created.memory_id == "native-mem"
    assert [record.memory_id for record in exported] == ["native-mem"]
    assert exported[0].session_id == "session-1"
    assert exported[0].compression == {"kind": "none"}
    assert exported[0].retention == {"policy": "short"}
    assert updated is not None
    assert updated.memory_id == "native-mem"
    assert updated.text == "updated text"
    assert updated.metadata["source"] == "updated"
    assert (
        updated.metadata["graphiti_episode_uuid"]
        == after_update[0].metadata["graphiti_episode_uuid"]
    )
    assert [record.text for record in after_update] == ["updated text"]
    assert [record.text for record in tenant_b_after_update] == ["tenant b text"]
    assert tenant_b_after_update[0].tenant_id == "tenant-b"
    assert [record.text for record in search_after_update] == ["updated text"]
    assert search_after_update[0].memory_id == "native-mem"
    assert search_after_update[0].metadata["source"] == "updated"
    assert expired == 1
    retained = {record.memory_id: record for record in after_retention}
    assert retained["native-expiring"].status == MemoryStatus.EXPIRED
    assert retained["native-expiring"].deleted_at == NOW + timedelta(minutes=1)
    assert retained["native-expiring"].retention["last_retention_action"] == "expired"
    assert deleted == 1
    assert after_delete == []
    assert client.driver.saved
    assert client.removed
    assert client.driver.deleted


@pytest.mark.asyncio
async def test_graphiti_native_export_paginates_scoped_episodes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeDriver:
        def __init__(self) -> None:
            self.nodes: dict[str, Any] = {}
            self.cursors: list[str | None] = []

    class FakeEpisodicNode:
        def __init__(self, *, uuid: str, group_id: str, content: str) -> None:
            self.uuid = uuid
            self.group_id = group_id
            self.content = content
            self.name = uuid

        @classmethod
        async def get_by_group_ids(
            cls,
            driver: FakeDriver,
            group_ids: list[str],
            limit: int | None = None,
            uuid_cursor: str | None = None,
        ) -> list[FakeEpisodicNode]:
            driver.cursors.append(uuid_cursor)
            nodes = sorted(
                (node for node in driver.nodes.values() if node.group_id in group_ids),
                key=lambda node: node.uuid,
            )
            if uuid_cursor is not None:
                nodes = [node for node in nodes if node.uuid > uuid_cursor]
            return nodes[:limit]

    class NativeClient:
        def __init__(self) -> None:
            self.driver = FakeDriver()

        async def add_episode(self, **payload: Any) -> object:
            self.driver.nodes[payload["uuid"]] = FakeEpisodicNode(
                uuid=payload["uuid"],
                group_id=payload["group_id"],
                content=payload["episode_body"],
            )
            return object()

        async def search(self, query: str, *, group_ids: list[str], num_results: int) -> list[Any]:
            return []

    monkeypatch.setattr(
        graphiti_memory_mod, "_graphiti_episode_node_class", lambda: FakeEpisodicNode
    )
    client = NativeClient()
    store = GraphitiMemoryStore(client=client)

    for index in range(101):
        await store.put_memory(
            _memory(
                f"mem-{index:03d}",
                "tenant-a",
                "user-a",
                f"text {index}",
                created_at=NOW,
            )
        )
    await store.put_memory(
        _memory("other-subject", "tenant-a", "user-b", "outside scope", created_at=NOW)
    )

    exported = await store.export_memory(tenant_id="tenant-a", subject_id="user-a")

    assert len(exported) == 101
    assert {record.subject_id for record in exported} == {"user-a"}
    assert client.driver.cursors[0] is None
    assert client.driver.cursors[1] is not None


def test_graphiti_core_0301_sdk_signature_matches_native_adapter_payload() -> None:
    graphiti_core = pytest.importorskip("graphiti_core")
    nodes = pytest.importorskip("graphiti_core.nodes")

    add_signature = inspect.signature(graphiti_core.Graphiti.add_episode)
    search_signature = inspect.signature(graphiti_core.Graphiti.search)
    payload = graphiti_memory_mod._graphiti_add_episode_payload(  # noqa: SLF001
        _memory(
            "public-memory-id",
            "tenant-a",
            "subject-a",
            "remember provenance",
            created_at=NOW,
        )
    )

    assert set(payload).issubset(set(add_signature.parameters))
    assert {
        "name",
        "episode_body",
        "source_description",
        "reference_time",
        "source",
        "group_id",
        "uuid",
    }.issubset(set(add_signature.parameters))
    assert {"query", "group_ids", "num_results"}.issubset(set(search_signature.parameters))
    assert payload["source"] == nodes.EpisodeType.text
    assert payload["uuid"] != "public-memory-id"
    episode = json.loads(payload["episode_body"])
    assert episode["graphiti_memory_envelope"] == "triple-hybrid-rag.memory.v1"
    assert episode["public_memory_id"] == "public-memory-id"
    assert episode["provider_episode_uuid"] == payload["uuid"]


def test_graphiti_sdk_requires_explicit_local_clients_to_avoid_cloud_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sdk_module = ModuleType("graphiti_core")
    sdk_module.Graphiti = object  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "graphiti_core", sdk_module)

    store = GraphitiMemoryStore(
        use_sdk=True,
        sdk_config={"uri": "bolt://127.0.0.1:7687"},
    )

    with pytest.raises(MemoryStoreError, match="prevent cloud provider defaults"):
        store._client()  # noqa: SLF001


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


def test_graphiti_provider_factory_wires_sdk_config_without_network() -> None:
    sdk_config = {
        "uri": "bolt://127.0.0.1:7687",
        "llm_client": object(),
        "embedder": object(),
        "cross_encoder": object(),
    }
    store = create_memory_store(
        provider_name="graphiti",
        registry=build_default_provider_registry(),
        config=RAGConfig(
            _env_file=None,  # type: ignore[call-arg]
            graphiti_use_sdk=True,
            graphiti_sdk_config=sdk_config,
        ),
        no_network=False,
    )

    assert isinstance(store, GraphitiMemoryStore)
    assert store.use_sdk is True
    assert store.sdk_config == sdk_config
    assert store.allow_cloud_sdk is False


def test_graphiti_sdk_builds_local_clients_from_serializable_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    constructed: dict[str, Any] = {}
    graphiti_module = ModuleType("graphiti_core")
    driver_module = ModuleType("graphiti_core.driver.neo4j_driver")
    llm_client_module = ModuleType("graphiti_core.llm_client.openai_generic_client")
    llm_config_module = ModuleType("graphiti_core.llm_client.config")
    embedder_module = ModuleType("graphiti_core.embedder.openai")
    openai_module = ModuleType("openai")

    class FakeGraphiti:
        def __init__(
            self,
            *,
            graph_driver: object,
            llm_client: object,
            embedder: object,
            cross_encoder: object,
        ) -> None:
            constructed["graphiti"] = {
                "graph_driver": graph_driver,
                "llm_client": llm_client,
                "embedder": embedder,
                "cross_encoder": cross_encoder,
            }

    class FakeNeo4jDriver:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class FakeLLMConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class FakeOpenAIGenericClient:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class FakeOpenAIEmbedderConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class FakeOpenAIEmbedder:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class FakeAsyncOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    graphiti_module.Graphiti = FakeGraphiti  # type: ignore[attr-defined]
    driver_module.Neo4jDriver = FakeNeo4jDriver  # type: ignore[attr-defined]
    llm_config_module.LLMConfig = FakeLLMConfig  # type: ignore[attr-defined]
    llm_client_module.OpenAIGenericClient = FakeOpenAIGenericClient  # type: ignore[attr-defined]
    embedder_module.OpenAIEmbedderConfig = FakeOpenAIEmbedderConfig  # type: ignore[attr-defined]
    embedder_module.OpenAIEmbedder = FakeOpenAIEmbedder  # type: ignore[attr-defined]
    openai_module.AsyncOpenAI = FakeAsyncOpenAI  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "graphiti_core", graphiti_module)
    monkeypatch.setitem(sys.modules, "graphiti_core.driver.neo4j_driver", driver_module)
    monkeypatch.setitem(
        sys.modules, "graphiti_core.llm_client.openai_generic_client", llm_client_module
    )
    monkeypatch.setitem(sys.modules, "graphiti_core.llm_client.config", llm_config_module)
    monkeypatch.setitem(sys.modules, "graphiti_core.embedder.openai", embedder_module)
    monkeypatch.setitem(sys.modules, "openai", openai_module)

    store = GraphitiMemoryStore(
        use_sdk=True,
        sdk_config={
            "graph_driver": {
                "provider": "neo4j",
                "uri": "bolt://127.0.0.1:17687",
                "user": "neo4j",
                "password": "synthetic-pass",
                "database": "neo4j",
            },
            "llm": {
                "provider": "ollama_openai",
                "base_url": "http://127.0.0.1:11435/v1",
                "model": "qwen2.5:1.5b",
                "small_model": "qwen2.5:1.5b",
            },
            "embedder": {
                "provider": "ollama_openai",
                "base_url": "http://127.0.0.1:11435/v1",
                "model": "mxbai-embed-large:latest",
                "dimension": 1024,
            },
            "cross_encoder": {"provider": "local_keyword"},
        },
    )

    client = store._client()  # noqa: SLF001

    assert isinstance(client, FakeGraphiti)
    kwargs = constructed["graphiti"]
    assert kwargs["graph_driver"].kwargs == {
        "uri": "bolt://127.0.0.1:17687",
        "user": "neo4j",
        "password": "synthetic-pass",
        "database": "neo4j",
    }
    assert kwargs["llm_client"].kwargs["config"].kwargs["base_url"] == "http://127.0.0.1:11435/v1"
    assert kwargs["embedder"].kwargs["config"].kwargs == {
        "api_key": "ollama-local",
        "base_url": "http://127.0.0.1:11435/v1",
        "embedding_model": "mxbai-embed-large:latest",
        "embedding_dim": 1024,
    }
    assert kwargs["cross_encoder"].__class__.__name__ == "LocalKeywordCrossEncoder"


def test_graphiti_serializable_sdk_config_rejects_remote_model_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graphiti_module = ModuleType("graphiti_core")
    graphiti_module.Graphiti = object  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "graphiti_core", graphiti_module)

    store = GraphitiMemoryStore(
        use_sdk=True,
        sdk_config={
            "graph_driver": {
                "provider": "neo4j",
                "uri": "bolt://127.0.0.1:17687",
                "user": "neo4j",
                "password": "synthetic-pass",
            },
            "llm": {
                "provider": "openai",
                "base_url": "https://api.openai.com/v1",
                "model": "gpt-cloud",
            },
            "embedder": {
                "provider": "ollama_openai",
                "base_url": "http://127.0.0.1:11435/v1",
                "model": "mxbai-embed-large:latest",
                "dimension": 1024,
            },
            "cross_encoder": {"provider": "local_keyword"},
        },
    )

    with pytest.raises(MemoryStoreError, match="rejects remote llm provider"):
        store._client()  # noqa: SLF001


def test_graphiti_serializable_sdk_config_allows_local_ipv6(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    constructed: dict[str, Any] = {}
    graphiti_module = ModuleType("graphiti_core")
    driver_module = ModuleType("graphiti_core.driver.neo4j_driver")
    llm_client_module = ModuleType("graphiti_core.llm_client.openai_generic_client")
    llm_config_module = ModuleType("graphiti_core.llm_client.config")
    embedder_module = ModuleType("graphiti_core.embedder.openai")
    openai_module = ModuleType("openai")

    class FakeGraphiti:
        def __init__(
            self,
            *,
            graph_driver: object,
            llm_client: object,
            embedder: object,
            cross_encoder: object,
        ) -> None:
            constructed["graphiti"] = {
                "graph_driver": graph_driver,
                "llm_client": llm_client,
                "embedder": embedder,
                "cross_encoder": cross_encoder,
            }

    class FakeNeo4jDriver:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class FakeLLMConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class FakeOpenAIGenericClient:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class FakeOpenAIEmbedderConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class FakeOpenAIEmbedder:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class FakeAsyncOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    graphiti_module.Graphiti = FakeGraphiti  # type: ignore[attr-defined]
    driver_module.Neo4jDriver = FakeNeo4jDriver  # type: ignore[attr-defined]
    llm_config_module.LLMConfig = FakeLLMConfig  # type: ignore[attr-defined]
    llm_client_module.OpenAIGenericClient = FakeOpenAIGenericClient  # type: ignore[attr-defined]
    embedder_module.OpenAIEmbedderConfig = FakeOpenAIEmbedderConfig  # type: ignore[attr-defined]
    embedder_module.OpenAIEmbedder = FakeOpenAIEmbedder  # type: ignore[attr-defined]
    openai_module.AsyncOpenAI = FakeAsyncOpenAI  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "graphiti_core", graphiti_module)
    monkeypatch.setitem(sys.modules, "graphiti_core.driver.neo4j_driver", driver_module)
    monkeypatch.setitem(
        sys.modules, "graphiti_core.llm_client.openai_generic_client", llm_client_module
    )
    monkeypatch.setitem(sys.modules, "graphiti_core.llm_client.config", llm_config_module)
    monkeypatch.setitem(sys.modules, "graphiti_core.embedder.openai", embedder_module)
    monkeypatch.setitem(sys.modules, "openai", openai_module)

    store = GraphitiMemoryStore(
        use_sdk=True,
        sdk_config={
            "graph_driver": {
                "provider": "neo4j",
                "uri": "bolt://[::1]:17687",
                "user": "neo4j",
                "password": "synthetic-pass",
            },
            "llm": {
                "provider": "ollama_openai",
                "base_url": "http://[::1]:11435/v1",
                "model": "qwen2.5:1.5b",
            },
            "embedder": {
                "provider": "ollama_openai",
                "base_url": "http://[::1]:11435/v1",
                "model": "mxbai-embed-large:latest",
                "dimension": 1024,
            },
        },
    )

    store._client()  # noqa: SLF001

    assert constructed["graphiti"]["graph_driver"].kwargs["uri"] == "bolt://[::1]:17687"
    assert (
        constructed["graphiti"]["llm_client"].kwargs["config"].kwargs["base_url"]
        == "http://[::1]:11435/v1"
    )


def test_graphiti_serializable_sdk_config_rejects_url_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graphiti_module = ModuleType("graphiti_core")
    graphiti_module.Graphiti = object  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "graphiti_core", graphiti_module)

    base_config: dict[str, Any] = {
        "graph_driver": {
            "provider": "neo4j",
            "uri": "bolt://127.0.0.1:17687",
            "user": "neo4j",
            "password": "synthetic-pass",
        },
        "llm": {
            "provider": "ollama_openai",
            "base_url": "http://127.0.0.1:11435/v1",
            "model": "qwen2.5:1.5b",
        },
        "embedder": {
            "provider": "ollama_openai",
            "base_url": "http://127.0.0.1:11435/v1",
            "model": "mxbai-embed-large:latest",
            "dimension": 1024,
        },
    }
    graph_credentials = dict(base_config)
    graph_credentials["graph_driver"] = {
        **base_config["graph_driver"],
        "uri": "bolt://neo4j:secret@127.0.0.1:17687",
    }
    llm_credentials = dict(base_config)
    llm_credentials["llm"] = {
        **base_config["llm"],
        "base_url": "http://token@127.0.0.1:11435/v1",
    }

    with pytest.raises(MemoryStoreError, match="local Neo4j uri"):
        GraphitiMemoryStore(use_sdk=True, sdk_config=graph_credentials)._client()  # noqa: SLF001
    with pytest.raises(MemoryStoreError, match="local llm.base_url"):
        GraphitiMemoryStore(use_sdk=True, sdk_config=llm_credentials)._client()  # noqa: SLF001


@pytest.mark.asyncio
async def test_graphiti_serializable_sdk_config_closes_owned_openai_clients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed: list[str] = []
    graphiti_module = ModuleType("graphiti_core")
    driver_module = ModuleType("graphiti_core.driver.neo4j_driver")
    llm_client_module = ModuleType("graphiti_core.llm_client.openai_generic_client")
    llm_config_module = ModuleType("graphiti_core.llm_client.config")
    embedder_module = ModuleType("graphiti_core.embedder.openai")
    openai_module = ModuleType("openai")

    class FakeGraphiti:
        def __init__(
            self,
            *,
            graph_driver: object,
            llm_client: object,
            embedder: object,
            cross_encoder: object,
        ) -> None:
            self.graph_driver = graph_driver
            self.llm_client = llm_client
            self.embedder = embedder
            self.cross_encoder = cross_encoder

        async def close(self) -> None:
            closed.append("graphiti")

    class FakeNeo4jDriver:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class FakeLLMConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class FakeOpenAIGenericClient:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class FakeOpenAIEmbedderConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class FakeOpenAIEmbedder:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class FakeAsyncOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        async def close(self) -> None:
            closed.append(self.kwargs["base_url"])

    graphiti_module.Graphiti = FakeGraphiti  # type: ignore[attr-defined]
    driver_module.Neo4jDriver = FakeNeo4jDriver  # type: ignore[attr-defined]
    llm_config_module.LLMConfig = FakeLLMConfig  # type: ignore[attr-defined]
    llm_client_module.OpenAIGenericClient = FakeOpenAIGenericClient  # type: ignore[attr-defined]
    embedder_module.OpenAIEmbedderConfig = FakeOpenAIEmbedderConfig  # type: ignore[attr-defined]
    embedder_module.OpenAIEmbedder = FakeOpenAIEmbedder  # type: ignore[attr-defined]
    openai_module.AsyncOpenAI = FakeAsyncOpenAI  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "graphiti_core", graphiti_module)
    monkeypatch.setitem(sys.modules, "graphiti_core.driver.neo4j_driver", driver_module)
    monkeypatch.setitem(
        sys.modules, "graphiti_core.llm_client.openai_generic_client", llm_client_module
    )
    monkeypatch.setitem(sys.modules, "graphiti_core.llm_client.config", llm_config_module)
    monkeypatch.setitem(sys.modules, "graphiti_core.embedder.openai", embedder_module)
    monkeypatch.setitem(sys.modules, "openai", openai_module)
    store = GraphitiMemoryStore(
        use_sdk=True,
        sdk_config={
            "graph_driver": {
                "provider": "neo4j",
                "uri": "bolt://127.0.0.1:17687",
                "user": "neo4j",
                "password": "synthetic-pass",
            },
            "llm": {
                "provider": "ollama_openai",
                "base_url": "http://127.0.0.1:11435/v1",
                "model": "qwen2.5:1.5b",
            },
            "embedder": {
                "provider": "ollama_openai",
                "base_url": "http://[::1]:11435/v1",
                "model": "mxbai-embed-large:latest",
                "dimension": 1024,
            },
        },
    )

    store._client()  # noqa: SLF001
    await store.close()

    assert closed == [
        "graphiti",
        "http://127.0.0.1:11435/v1",
        "http://[::1]:11435/v1",
    ]
    assert store._owned_sdk_closeables == []  # noqa: SLF001


def test_graphiti_memory_capability_remains_scaffold_until_live_gate_passes() -> None:
    definition = CAPABILITY_REGISTRY["graphiti_memory"]

    assert definition.lifecycle_state == CapabilityLifecycle.SCAFFOLD_ONLY
    assert definition.default_enabled is False
    assert definition.requires_eval_gate is True
    assert definition.metadata is not None
    assert definition.metadata["safe_default"] == "optional_not_default_memory_backend"
    assert definition.metadata["eval_gate_evidence_source"] == "tests/test_graphiti_memory.py"


@pytest.mark.asyncio
async def test_live_graphiti_sdk_add_episode_search_restart_and_tenant_isolation() -> None:
    if os.getenv("THR_RUN_LIVE_GRAPHITI_NEO4J") != "1":
        pytest.skip("set THR_RUN_LIVE_GRAPHITI_NEO4J=1 to run against isolated Neo4j")

    graphiti_core = pytest.importorskip("graphiti_core")
    graphiti_driver = pytest.importorskip("graphiti_core.driver.neo4j_driver")
    llm_client = pytest.importorskip("graphiti_core.llm_client.client")
    llm_config = pytest.importorskip("graphiti_core.llm_client.config")
    embedder_client = pytest.importorskip("graphiti_core.embedder.client")
    cross_encoder_client = pytest.importorskip("graphiti_core.cross_encoder.client")

    llm_client_base: Any = llm_client.LLMClient
    embedder_client_base: Any = embedder_client.EmbedderClient
    cross_encoder_client_base: Any = cross_encoder_client.CrossEncoderClient

    class DeterministicLLM(llm_client_base):
        def __init__(self) -> None:
            super().__init__(llm_config.LLMConfig(model="synthetic-local-graphiti"), cache=False)
            self.calls: list[str] = []

        async def _generate_response(
            self,
            messages: list[Any],
            response_model: type[Any] | None = None,
            max_tokens: int = 2048,
            model_size: Any = None,
        ) -> dict[str, Any]:
            name = getattr(response_model, "__name__", "") if response_model is not None else ""
            self.calls.append(name or "none")
            content = "\n".join(str(getattr(message, "content", message)) for message in messages)
            fact = "User prefers concise refund explanations with provenance links."
            if "travel" in content.lower():
                fact = "User prefers verbose travel planning details."
            if name == "ExtractedEntities":
                return {
                    "extracted_entities": [
                        {"name": "User", "entity_type_id": 0, "episode_indices": [0]},
                        {"name": "Preference", "entity_type_id": 0, "episode_indices": [0]},
                    ]
                }
            if name == "ExtractedEdges":
                return {
                    "edges": [
                        {
                            "source_entity_name": "User",
                            "target_entity_name": "Preference",
                            "relation_type": "PREFERS",
                            "fact": fact,
                            "episode_indices": [0],
                        }
                    ]
                }
            if name == "NodeResolutions":
                return {
                    "entity_resolutions": [
                        {"id": 0, "name": "User", "duplicate_candidate_id": -1},
                        {"id": 1, "name": "Preference", "duplicate_candidate_id": -1},
                    ]
                }
            if name == "BatchEdgeTimestamps":
                return {"timestamps": [{"valid_at": None, "invalid_at": None}]}
            if name == "EdgeDuplicate":
                return {"duplicate_facts": [], "contradicted_facts": []}
            if name in {"SummarizedEntities"}:
                return {"summaries": []}
            if name in {"EntitySummary", "Summary"}:
                return {"summary": "Synthetic local summary"}
            if name == "SummaryDescription":
                return {"description": "Synthetic local summary"}
            return {}

    class DeterministicEmbedder(embedder_client_base):
        async def create(self, input_data: Any) -> list[float]:
            raw = str(input_data).encode()
            seed = sum(raw) or 1
            return [((seed + index) % 31) / 31.0 for index in range(1024)]

        async def create_batch(self, input_data_list: list[str]) -> list[list[float]]:
            return [await self.create(item) for item in input_data_list]

    class DeterministicCrossEncoder(cross_encoder_client_base):
        async def rank(self, query: str, passages: list[str]) -> list[tuple[str, float]]:
            tokens = set(query.lower().split())
            return [
                (passage, 1.0 if tokens.intersection(passage.lower().split()) else 0.1)
                for passage in passages
            ]

    def make_client() -> tuple[Any, DeterministicLLM]:
        driver = graphiti_driver.Neo4jDriver(
            os.getenv("THR_NEO4J_TEST_URI", "bolt://127.0.0.1:17687"),
            os.getenv("THR_NEO4J_TEST_USERNAME", "neo4j"),
            os.getenv("THR_NEO4J_TEST_PASSWORD", "thrcompletionpass"),
            os.getenv("THR_NEO4J_TEST_DATABASE", "neo4j"),
        )
        llm = DeterministicLLM()
        return (
            graphiti_core.Graphiti(
                graph_driver=driver,
                llm_client=llm,
                embedder=DeterministicEmbedder(),
                cross_encoder=DeterministicCrossEncoder(),
            ),
            llm,
        )

    async def drain_driver_init(driver: Any) -> None:
        init_task = getattr(driver, "_init_task", None)
        if init_task is not None:
            await graphiti_memory_mod._maybe_await(init_task)  # noqa: SLF001

    async def close_client(client: Any) -> None:
        close = getattr(client, "close", None)
        if close is not None:
            await graphiti_memory_mod._maybe_await(close())  # noqa: SLF001

    cleanup_driver = graphiti_driver.Neo4jDriver(
        os.getenv("THR_NEO4J_TEST_URI", "bolt://127.0.0.1:17687"),
        os.getenv("THR_NEO4J_TEST_USERNAME", "neo4j"),
        os.getenv("THR_NEO4J_TEST_PASSWORD", "thrcompletionpass"),
        os.getenv("THR_NEO4J_TEST_DATABASE", "neo4j"),
    )
    try:
        await drain_driver_init(cleanup_driver)
        await cleanup_driver.execute_query(
            "MATCH (n) WHERE n.group_id STARTS WITH $prefix DETACH DELETE n",
            params={"prefix": "thr_memory_v1_"},
        )
    finally:
        await cleanup_driver.close()

    client, llm = make_client()
    try:
        await drain_driver_init(client.driver)
        store = GraphitiMemoryStore(client=client)
        now = datetime.now(UTC)
        created_a = await store.put_memory(
            MemoryRecord(
                memory_id="live-add-a",
                tenant_id="tenant-a",
                subject_id="subject-a",
                text="User prefers concise refund explanations with provenance links.",
                scope=MemoryScope.USER,
                created_at=now,
                metadata={"source": "synthetic-client"},
            )
        )
        created_b = await store.put_memory(
            MemoryRecord(
                memory_id="live-add-b",
                tenant_id="tenant-b",
                subject_id="subject-a",
                text="User prefers verbose travel planning details.",
                scope=MemoryScope.USER,
                created_at=now,
                metadata={"source": "synthetic-client"},
            )
        )
        assert created_a.memory_id == "live-add-a"
        assert created_b.memory_id == "live-add-b"
        assert created_a.metadata["graphiti_episode_uuid"]
        assert "ExtractedEdges" in llm.calls
    finally:
        await close_client(client)

    restarted, restarted_llm = make_client()
    try:
        await drain_driver_init(restarted.driver)
        store = GraphitiMemoryStore(client=restarted)
        export_a = await store.export_memory(tenant_id="tenant-a", subject_id="subject-a")
        export_b = await store.export_memory(tenant_id="tenant-b", subject_id="subject-a")
        search_a = await store.search_memory(
            "refund provenance", tenant_id="tenant-a", subject_id="subject-a", top_k=5
        )
        search_b_for_refund = await store.search_memory(
            "refund provenance", tenant_id="tenant-b", subject_id="subject-a", top_k=5
        )
        updated = await store.update_memory(
            tenant_id="tenant-a",
            subject_id="subject-a",
            memory_id="live-add-a",
            updates={"text": "User prefers updated refund provenance summaries."},
        )
        search_updated = await store.search_memory(
            "updated refund", tenant_id="tenant-a", subject_id="subject-a", top_k=5
        )
        deleted = await store.delete_memory(
            tenant_id="tenant-a", subject_id="subject-a", memory_ids=["live-add-a"]
        )
        deleted_b = await store.delete_memory(
            tenant_id="tenant-b", subject_id="subject-a", memory_ids=["live-add-b"]
        )
        after_delete = await store.export_memory(tenant_id="tenant-a", subject_id="subject-a")
        after_delete_b = await store.export_memory(tenant_id="tenant-b", subject_id="subject-a")

        assert [record.memory_id for record in export_a] == ["live-add-a"]
        assert [record.memory_id for record in export_b] == ["live-add-b"]
        assert [record.memory_id for record in search_a] == ["live-add-a"]
        assert [record.memory_id for record in search_b_for_refund] == ["live-add-b"]
        assert all(record.tenant_id == "tenant-b" for record in search_b_for_refund)
        assert updated is not None
        assert updated.text == "User prefers updated refund provenance summaries."
        assert [record.memory_id for record in search_updated] == ["live-add-a"]
        assert deleted == 1
        assert deleted_b == 1
        assert after_delete == []
        assert after_delete_b == []
        assert restarted_llm.calls == []
    finally:
        await close_client(restarted)


@pytest.mark.asyncio
async def test_live_graphiti_sdk_neo4j_episode_lifecycle_without_cloud_defaults() -> None:
    if os.getenv("THR_RUN_LIVE_GRAPHITI_NEO4J") != "1":
        pytest.skip("set THR_RUN_LIVE_GRAPHITI_NEO4J=1 to run against isolated Neo4j")

    graphiti_core = pytest.importorskip("graphiti_core")
    graphiti_nodes = pytest.importorskip("graphiti_core.nodes")
    graphiti_driver = pytest.importorskip("graphiti_core.driver.neo4j_driver")
    llm_client = pytest.importorskip("graphiti_core.llm_client.client")
    llm_config = pytest.importorskip("graphiti_core.llm_client.config")
    embedder_client = pytest.importorskip("graphiti_core.embedder.client")
    cross_encoder_client = pytest.importorskip("graphiti_core.cross_encoder.client")

    llm_client_base: Any = llm_client.LLMClient
    embedder_client_base: Any = embedder_client.EmbedderClient
    cross_encoder_client_base: Any = cross_encoder_client.CrossEncoderClient

    class NoCloudLLM(llm_client_base):
        def __init__(self) -> None:
            super().__init__(llm_config.LLMConfig(model="no-cloud-test"), cache=False)

        async def _generate_response(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            raise AssertionError("Graphiti live lifecycle test must not call an LLM")

        async def generate_response(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            raise AssertionError("Graphiti live lifecycle test must not call an LLM")

    class NoCloudEmbedder(embedder_client_base):
        async def create(self, *args: Any, **kwargs: Any) -> list[float]:
            raise AssertionError("Graphiti live lifecycle test must not call an embedder")

        async def create_batch(self, *args: Any, **kwargs: Any) -> list[list[float]]:
            raise AssertionError("Graphiti live lifecycle test must not call an embedder")

    class NoCloudCrossEncoder(cross_encoder_client_base):
        async def rank(self, *args: Any, **kwargs: Any) -> list[tuple[str, float]]:
            raise AssertionError("Graphiti live lifecycle test must not call a reranker")

    driver = graphiti_driver.Neo4jDriver(
        os.getenv("THR_NEO4J_TEST_URI", "bolt://127.0.0.1:17687"),
        os.getenv("THR_NEO4J_TEST_USERNAME", "neo4j"),
        os.getenv("THR_NEO4J_TEST_PASSWORD", "thrcompletionpass"),
        os.getenv("THR_NEO4J_TEST_DATABASE", "neo4j"),
    )
    client = graphiti_core.Graphiti(
        graph_driver=driver,
        llm_client=NoCloudLLM(),
        embedder=NoCloudEmbedder(),
        cross_encoder=NoCloudCrossEncoder(),
    )
    store = GraphitiMemoryStore(client=client)
    record = MemoryRecord(
        memory_id="live-graphiti-neo4j",
        tenant_id="tenant-a",
        subject_id="subject-a",
        text="remember neo4j graphiti provenance",
        scope=MemoryScope.USER,
        created_at=datetime.now(UTC),
        metadata={"source": "live-graphiti-test"},
    )
    episode = graphiti_nodes.EpisodicNode(
        name=graphiti_memory_mod._graphiti_episode_uuid(record),  # noqa: SLF001
        uuid=graphiti_memory_mod._graphiti_episode_uuid(record),  # noqa: SLF001
        group_id=graphiti_memory_mod._graphiti_group_id(  # noqa: SLF001
            record.tenant_id, record.subject_id
        ),
        source=graphiti_nodes.EpisodeType.text,
        source_description="triple-hybrid-rag live Graphiti SDK lifecycle test",
        content=graphiti_memory_mod._graphiti_episode_body(record),  # noqa: SLF001
        valid_at=record.created_at,
    )
    try:
        await episode.save(driver)
        health = await store.health()
        exported = await store.export_memory(tenant_id="tenant-a", subject_id="subject-a")
        updated = await store.update_memory(
            tenant_id="tenant-a",
            subject_id="subject-a",
            memory_id="live-graphiti-neo4j",
            updates={
                "text": "updated graphiti memory",
                "metadata": {"source": "live-graphiti-test", "updated": True},
            },
        )
        exported_after_update = await store.export_memory(
            tenant_id="tenant-a", subject_id="subject-a"
        )
        tenant_b = await store.export_memory(tenant_id="tenant-b", subject_id="subject-a")
        deleted = await store.delete_memory(
            tenant_id="tenant-a",
            subject_id="subject-a",
            memory_ids=["live-graphiti-neo4j"],
        )
        exported_after_delete = await store.export_memory(
            tenant_id="tenant-a", subject_id="subject-a", include_deleted=True
        )

        assert health.ready is True
        assert [memory.memory_id for memory in exported] == ["live-graphiti-neo4j"]
        assert exported[0].metadata["source"] == "live-graphiti-test"
        assert updated is not None
        assert updated.text == "updated graphiti memory"
        assert exported_after_update[0].metadata["updated"] is True
        assert tenant_b == []
        assert deleted == 1
        assert exported_after_delete == []
    finally:
        close = getattr(client, "close", None)
        if close is not None:
            await graphiti_memory_mod._maybe_await(close())  # noqa: SLF001


@pytest.mark.asyncio
async def test_live_graphiti_sdk_ollama_real_inference_search_restart_and_tenant_isolation() -> (
    None
):
    if os.getenv("THR_RUN_LIVE_GRAPHITI_OLLAMA") != "1":
        pytest.skip("set THR_RUN_LIVE_GRAPHITI_OLLAMA=1 to run Graphiti with local Ollama")

    graphiti_core = pytest.importorskip("graphiti_core")
    graphiti_driver = pytest.importorskip("graphiti_core.driver.neo4j_driver")
    llm_config = pytest.importorskip("graphiti_core.llm_client.config")
    llm_openai = pytest.importorskip("graphiti_core.llm_client.openai_generic_client")
    embedder_openai = pytest.importorskip("graphiti_core.embedder.openai")
    cross_encoder_client = pytest.importorskip("graphiti_core.cross_encoder.client")
    openai_mod = pytest.importorskip("openai")

    bolt_uri = os.getenv("THR_NEO4J_TEST_URI", "bolt://127.0.0.1:17687")
    username = os.getenv("THR_NEO4J_TEST_USERNAME", "neo4j")
    password = os.getenv("THR_NEO4J_TEST_PASSWORD", "thrcompletionpass")
    database = os.getenv("THR_NEO4J_TEST_DATABASE", "neo4j")
    ollama_base_url = os.getenv("THR_OLLAMA_TEST_BASE_URL", "http://127.0.0.1:11435/v1")
    llm_model = os.getenv("THR_GRAPHITI_TEST_LLM_MODEL", "qwen2.5:1.5b")
    embedding_model = os.getenv("THR_GRAPHITI_TEST_EMBED_MODEL", "mxbai-embed-large:latest")
    timeout = float(os.getenv("THR_GRAPHITI_REAL_MODEL_TIMEOUT", "600"))
    tenant_id = "tenant-real-ollama"
    subject_id = "subject-real-ollama"
    tenant_b = "tenant-real-ollama-b"
    group_id = graphiti_memory_mod._graphiti_group_id(tenant_id, subject_id)  # noqa: SLF001
    tenant_b_group_id = graphiti_memory_mod._graphiti_group_id(tenant_b, subject_id)  # noqa: SLF001
    assert group_id.startswith("thr_memory_v1_")
    assert ":" not in group_id

    cross_encoder_base: Any = cross_encoder_client.CrossEncoderClient

    class LocalKeywordCrossEncoder(cross_encoder_base):
        async def rank(self, query: str, passages: list[str]) -> list[tuple[str, float]]:
            tokens = {token.lower() for token in query.split()}
            return [
                (passage, 1.0 if tokens.intersection(passage.lower().split()) else 0.1)
                for passage in passages
            ]

    async def cleanup_groups(*group_ids: str) -> None:
        cleanup_driver = graphiti_driver.Neo4jDriver(bolt_uri, username, password, database)
        try:
            init_task = getattr(cleanup_driver, "_init_task", None)
            if init_task is not None:
                await graphiti_memory_mod._maybe_await(init_task)  # noqa: SLF001
            for cleanup_group_id in group_ids:
                await cleanup_driver.execute_query(
                    "MATCH (n) WHERE n.group_id = $group_id DETACH DELETE n",
                    params={"group_id": cleanup_group_id},
                )
        finally:
            await cleanup_driver.close()

    async def make_store() -> Any:
        driver = graphiti_driver.Neo4jDriver(bolt_uri, username, password, database)
        cloned_driver = driver.clone(database=group_id)
        assert cloned_driver is driver
        assert getattr(driver, "_database", None) == database
        llm_client = llm_openai.OpenAIGenericClient(
            config=llm_config.LLMConfig(
                api_key="ollama-local-no-secret",
                base_url=ollama_base_url,
                model=llm_model,
                small_model=llm_model,
                temperature=0.0,
            ),
            client=openai_mod.AsyncOpenAI(
                api_key="ollama-local-no-secret",
                base_url=ollama_base_url,
                timeout=60.0,
            ),
            max_tokens=2048,
            structured_output_mode="json_schema",
        )
        embedder = embedder_openai.OpenAIEmbedder(
            config=embedder_openai.OpenAIEmbedderConfig(
                api_key="ollama-local-no-secret",
                base_url=ollama_base_url,
                embedding_model=embedding_model,
                embedding_dim=1024,
            ),
            client=openai_mod.AsyncOpenAI(
                api_key="ollama-local-no-secret",
                base_url=ollama_base_url,
                timeout=60.0,
            ),
        )
        graphiti = graphiti_core.Graphiti(
            graph_driver=driver,
            llm_client=llm_client,
            embedder=embedder,
            cross_encoder=LocalKeywordCrossEncoder(),
        )
        init_task = getattr(driver, "_init_task", None)
        if init_task is not None:
            await graphiti_memory_mod._maybe_await(init_task)  # noqa: SLF001
        return GraphitiMemoryStore(client=graphiti)

    async def close_store(store: Any) -> None:
        close = getattr(store.client, "close", None)
        if close is not None:
            await graphiti_memory_mod._maybe_await(close())  # noqa: SLF001

    proof_path = Path(
        os.getenv(
            "THR_GRAPHITI_REAL_MODEL_PROOF",
            "/mnt/nvme1tb/.thr-completion-tmp-20260907/graphiti-proof/live-graphiti-ollama-proof.json",
        )
    )
    proof_path.parent.mkdir(parents=True, exist_ok=True)
    await cleanup_groups(group_id, tenant_b_group_id)
    record = MemoryRecord(
        memory_id="live-real-ollama-episode",
        tenant_id=tenant_id,
        subject_id=subject_id,
        text="The user prefers concise refund answers with one concrete next step.",
        scope=MemoryScope.USER,
        created_at=datetime.now(UTC),
        evidence_links=cast(
            Any,
            [
                {
                    "source_uri": "synthetic://graphiti-real-ollama",
                    "quote": "concise refund answers",
                }
            ],
        ),
        metadata={"probe": "real-ollama-graphiti"},
    )
    timings: dict[str, float] = {}

    store = await make_store()
    try:
        started = datetime.now(UTC)
        created = await asyncio.wait_for(store.put_memory(record), timeout=timeout)
        timings["put_seconds"] = (datetime.now(UTC) - started).total_seconds()
        started = datetime.now(UTC)
        search = await asyncio.wait_for(
            store.search_memory(
                "refund answers", tenant_id=tenant_id, subject_id=subject_id, top_k=5
            ),
            timeout=180,
        )
        timings["search_seconds"] = (datetime.now(UTC) - started).total_seconds()
        assert created.memory_id == record.memory_id
        assert any(item.memory_id == record.memory_id for item in search)
    finally:
        await close_store(store)

    restarted = await make_store()
    try:
        started = datetime.now(UTC)
        exported = await asyncio.wait_for(
            restarted.export_memory(tenant_id=tenant_id, subject_id=subject_id), timeout=180
        )
        timings["restart_export_seconds"] = (datetime.now(UTC) - started).total_seconds()
        tenant_b_search = await asyncio.wait_for(
            restarted.search_memory(
                "refund answers", tenant_id=tenant_b, subject_id=subject_id, top_k=5
            ),
            timeout=180,
        )
        assert any(item.memory_id == record.memory_id for item in exported)
        assert tenant_b_search == []
    finally:
        await close_store(restarted)
        await cleanup_groups(group_id, tenant_b_group_id)

    proof_path.write_text(
        json.dumps(
            {
                "ok": True,
                "llm_model": llm_model,
                "embedding_model": embedding_model,
                "group_id": group_id,
                "driver_database": database,
                "timings_seconds": {key: round(value, 3) for key, value in timings.items()},
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


@pytest.mark.asyncio
async def test_live_graphiti_sdk_serialized_config_factory_search_restart_and_tenant_isolation() -> (
    None
):
    if os.getenv("THR_RUN_LIVE_GRAPHITI_OLLAMA_CONFIG_FACTORY") != "1":
        pytest.skip(
            "set THR_RUN_LIVE_GRAPHITI_OLLAMA_CONFIG_FACTORY=1 to run serialized Graphiti SDK config"
        )

    graphiti_driver = pytest.importorskip("graphiti_core.driver.neo4j_driver")
    bolt_uri = os.getenv("THR_NEO4J_TEST_URI", "bolt://127.0.0.1:17687")
    username = os.getenv("THR_NEO4J_TEST_USERNAME", "neo4j")
    password = os.getenv("THR_NEO4J_TEST_PASSWORD", "thrcompletionpass")
    database = os.getenv("THR_NEO4J_TEST_DATABASE", "neo4j")
    ollama_base_url = os.getenv("THR_OLLAMA_TEST_BASE_URL", "http://127.0.0.1:11435/v1")
    llm_model = os.getenv("THR_GRAPHITI_TEST_LLM_MODEL", "qwen2.5:1.5b")
    embedding_model = os.getenv("THR_GRAPHITI_TEST_EMBED_MODEL", "mxbai-embed-large:latest")
    timeout = float(os.getenv("THR_GRAPHITI_REAL_MODEL_TIMEOUT", "600"))
    tenant_id = "tenant-real-ollama-config"
    tenant_b = "tenant-real-ollama-config-b"
    subject_id = "subject-real-ollama-config"
    group_id = graphiti_memory_mod._graphiti_group_id(tenant_id, subject_id)  # noqa: SLF001
    tenant_b_group_id = graphiti_memory_mod._graphiti_group_id(tenant_b, subject_id)  # noqa: SLF001
    serialized_config: dict[str, Any] = {
        "graph_driver": {
            "provider": "neo4j",
            "uri": bolt_uri,
            "user": username,
            "password": password,
            "database": database,
        },
        "llm": {
            "provider": "ollama_openai",
            "base_url": ollama_base_url,
            "model": llm_model,
            "small_model": llm_model,
            "temperature": 0.0,
            "timeout": 60.0,
            "max_tokens": 2048,
            "structured_output_mode": "json_schema",
        },
        "embedder": {
            "provider": "ollama_openai",
            "base_url": ollama_base_url,
            "model": embedding_model,
            "dimension": 1024,
            "timeout": 60.0,
        },
        "cross_encoder": {"provider": "local_keyword"},
    }
    proof_path = Path(
        os.getenv(
            "THR_GRAPHITI_SERIALIZED_CONFIG_PROOF",
            "/mnt/nvme1tb/.thr-completion-tmp-20260907/graphiti-proof/live-graphiti-serialized-config-proof.json",
        )
    )
    proof_path.parent.mkdir(parents=True, exist_ok=True)
    redacted_config = json.loads(json.dumps(serialized_config))
    redacted_config["graph_driver"]["password"] = "<redacted>"
    proof_path.with_name("live-graphiti-serialized-config-input.redacted.json").write_text(
        json.dumps(redacted_config, indent=2, sort_keys=True) + "\n"
    )

    async def cleanup_groups(*group_ids: str) -> None:
        cleanup_driver = graphiti_driver.Neo4jDriver(bolt_uri, username, password, database)
        try:
            init_task = getattr(cleanup_driver, "_init_task", None)
            if init_task is not None:
                await graphiti_memory_mod._maybe_await(init_task)  # noqa: SLF001
            for cleanup_group_id in group_ids:
                await cleanup_driver.execute_query(
                    "MATCH (n) WHERE n.group_id = $group_id DETACH DELETE n",
                    params={"group_id": cleanup_group_id},
                )
        finally:
            await cleanup_driver.close()

    def make_store() -> GraphitiMemoryStore:
        config = RAGConfig(
            _env_file=None,  # type: ignore[call-arg]
            graphiti_use_sdk=True,
            graphiti_sdk_config=json.loads(json.dumps(serialized_config)),
        )
        store = create_memory_store(
            provider_name="graphiti",
            registry=build_default_provider_registry(),
            config=config,
            no_network=False,
        )
        assert isinstance(store, GraphitiMemoryStore)
        return store

    await cleanup_groups(group_id, tenant_b_group_id)
    record = MemoryRecord(
        memory_id="live-real-ollama-serialized-config",
        tenant_id=tenant_id,
        subject_id=subject_id,
        text="The user prefers serialized Graphiti config with local-only provenance.",
        scope=MemoryScope.USER,
        created_at=datetime.now(UTC),
        evidence_links=cast(
            Any,
            [
                {
                    "source_uri": "synthetic://graphiti-serialized-config",
                    "quote": "local-only provenance",
                }
            ],
        ),
        metadata={"probe": "real-ollama-graphiti-serialized-config"},
    )
    timings: dict[str, float] = {}

    store = make_store()
    try:
        started = datetime.now(UTC)
        created = await asyncio.wait_for(store.put_memory(record), timeout=timeout)
        timings["put_seconds"] = (datetime.now(UTC) - started).total_seconds()
        started = datetime.now(UTC)
        search = await asyncio.wait_for(
            store.search_memory(
                "serialized Graphiti provenance",
                tenant_id=tenant_id,
                subject_id=subject_id,
                top_k=5,
            ),
            timeout=180,
        )
        timings["search_seconds"] = (datetime.now(UTC) - started).total_seconds()
        assert created.memory_id == record.memory_id
        assert any(item.memory_id == record.memory_id for item in search)
    finally:
        await store.close()

    restarted = make_store()
    try:
        started = datetime.now(UTC)
        exported = await asyncio.wait_for(
            restarted.export_memory(tenant_id=tenant_id, subject_id=subject_id), timeout=180
        )
        timings["restart_export_seconds"] = (datetime.now(UTC) - started).total_seconds()
        tenant_b_search = await asyncio.wait_for(
            restarted.search_memory(
                "serialized Graphiti provenance", tenant_id=tenant_b, subject_id=subject_id, top_k=5
            ),
            timeout=180,
        )
        assert any(item.memory_id == record.memory_id for item in exported)
        assert tenant_b_search == []
    finally:
        await restarted.close()
        await cleanup_groups(group_id, tenant_b_group_id)

    proof_path.write_text(
        json.dumps(
            {
                "ok": True,
                "config_artifact": str(
                    proof_path.with_name("live-graphiti-serialized-config-input.redacted.json")
                ),
                "cross_encoder": "local_keyword",
                "llm_model": llm_model,
                "embedding_model": embedding_model,
                "group_id": group_id,
                "tenant_b_group_id": tenant_b_group_id,
                "timings_seconds": {key: round(value, 3) for key, value in timings.items()},
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )

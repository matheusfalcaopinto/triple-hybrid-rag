"""Tests for the Zep Cloud episodic memory adapter.

Uses mocked Zep Cloud SDK — no real API calls, no network, no Docker.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.contracts import (
    ArtifactKind,
    EvidenceLink,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    SpanOffsets,
)
from triple_hybrid_rag.memory import MemoryStoreError
from triple_hybrid_rag.memory.zep_adapter import ZepAdapter, ZepMemoryStore
from triple_hybrid_rag.providers import build_default_provider_registry, create_memory_store


class FakeMessage:
    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs
        self.content = kwargs.get("content")
        self.role = kwargs.get("role")
        self.metadata = kwargs.get("metadata")


class ConflictError(Exception):
    status_code = 409


class ServerError(Exception):
    status_code = 500


@pytest.fixture(autouse=True)
def _mock_zep_cloud_and_enable_adapter() -> None:
    import triple_hybrid_rag.memory.zep_adapter as mod

    mod._ZEP_CLOUD_AVAILABLE = True  # noqa: SLF001
    mock_mod = MagicMock()
    mock_mod.AsyncZep = MagicMock()
    mock_mod.Message = FakeMessage
    sys.modules["zep_cloud"] = mock_mod

    yield

    sys.modules.pop("zep_cloud", None)


@pytest.fixture
def zep_config() -> RAGConfig:
    return RAGConfig(
        _env_file=None,
        rag_zep_enabled=True,
        rag_zep_api_key="test-key-123",
        rag_zep_api_url="https://api.zep.test/api/v2",
        default_tenant_id="tenant-default",
    )


@pytest.fixture
def mock_async_zep() -> MagicMock:
    client = MagicMock()
    client.user = MagicMock()
    client.user.add = AsyncMock()
    client.thread = MagicMock()
    client.thread.create = AsyncMock()
    client.thread.add_messages = AsyncMock()
    client.thread.delete = AsyncMock()
    client.graph = MagicMock()
    client.graph.search = AsyncMock(return_value=MagicMock(episodes=[]))
    client.graph.episode = MagicMock()
    client.graph.episode.list_by_user_id = AsyncMock(return_value=[])
    client.graph.episode.delete = AsyncMock()
    client.graph.episode.update = AsyncMock()

    import zep_cloud  # type: ignore[import-untyped]

    zep_cloud.AsyncZep.return_value = client  # type: ignore[attr-defined]
    return client


async def test_adapter_raises_when_disabled() -> None:
    config = RAGConfig(_env_file=None, rag_zep_enabled=False)
    adapter = ZepAdapter(config=config, tenant_id="tenant-a", subject_id="subject-a")

    with pytest.raises(RuntimeError, match="disabled"):
        await adapter.store_episode("s1", [{"role": "user", "content": "hi"}])


async def test_adapter_raises_when_api_key_missing() -> None:
    config = RAGConfig(_env_file=None, rag_zep_enabled=True, rag_zep_api_key="")
    adapter = ZepAdapter(config=config, tenant_id="tenant-a", subject_id="subject-a")

    with pytest.raises(ValueError, match="api_key"):
        await adapter.store_episode("s1", [{"role": "user", "content": "hi"}])


async def test_adapter_raises_when_sdk_not_installed() -> None:
    import triple_hybrid_rag.memory.zep_adapter as mod

    saved = mod._ZEP_CLOUD_AVAILABLE  # noqa: SLF001
    mod._ZEP_CLOUD_AVAILABLE = False  # noqa: SLF001
    try:
        config = RAGConfig(_env_file=None, rag_zep_enabled=True, rag_zep_api_key="k")
        adapter = ZepAdapter(config=config, tenant_id="tenant-a", subject_id="subject-a")
        with pytest.raises(ImportError, match="zep_cloud"):
            await adapter.store_episode("s1", [{"role": "user", "content": "hi"}])
    finally:
        mod._ZEP_CLOUD_AVAILABLE = saved  # noqa: SLF001


async def test_injected_zep_client_does_not_require_real_sdk_or_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import triple_hybrid_rag.memory.zep_adapter as mod

    mod._ZEP_CLOUD_AVAILABLE = False  # noqa: SLF001
    monkeypatch.delitem(sys.modules, "zep_cloud", raising=False)
    client = MagicMock()
    client.user = MagicMock(add=AsyncMock())
    client.thread = MagicMock(create=AsyncMock(), add_messages=AsyncMock())
    client.graph = MagicMock(search=AsyncMock(return_value=MagicMock(episodes=[])))
    client.graph.episode = MagicMock()
    client.graph.episode.list_by_user_id = AsyncMock(return_value=[])
    client.graph.episode.delete = AsyncMock()
    client.graph.episode.update = AsyncMock()
    config = RAGConfig(_env_file=None, rag_zep_enabled=True, rag_zep_api_key="")
    adapter = ZepAdapter(config=config, client=client, tenant_id="tenant-a", subject_id="subject-a")

    result = await adapter.store_episode("injected", [{"role": "user", "content": "hi"}])
    search = await adapter.search_episodes("hi")

    assert result["session_id"] == "injected"
    assert result["messages_count"] == 1
    assert search == []
    client.thread.add_messages.assert_awaited_once()


async def test_store_episode_creates_scoped_user_thread_and_adds_metadata(
    zep_config: RAGConfig,
    mock_async_zep: MagicMock,
) -> None:
    adapter = ZepAdapter(config=zep_config, tenant_id="tenant-a")

    result = await adapter.store_episode(
        session_id="session-1",
        messages=[
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
        ],
        user_id="subject-1",
    )

    provider_user_id = adapter.provider_user_id("subject-1")
    provider_thread_id = adapter.provider_thread_id("session-1", "subject-1")
    assert provider_user_id != "subject-1"
    assert provider_thread_id != "session-1"
    assert result == {
        "session_id": "session-1",
        "user_id": "subject-1",
        "provider_thread_id": provider_thread_id,
        "provider_user_id": provider_user_id,
        "messages_count": 2,
    }
    mock_async_zep.user.add.assert_awaited_once()
    assert mock_async_zep.user.add.call_args.kwargs == {
        "user_id": provider_user_id,
        "metadata": {
            "provider_namespace_version": "thr-zep-v1",
            "tenant_id": "tenant-a",
            "subject_id": "subject-1",
            "user_id": "subject-1",
            "session_id": "session-1",
            "provider_user_id": provider_user_id,
            "provider_thread_id": provider_thread_id,
        },
    }
    mock_async_zep.thread.create.assert_awaited_once_with(
        thread_id=provider_thread_id,
        user_id=provider_user_id,
    )
    mock_async_zep.thread.add_messages.assert_awaited_once()
    call_kwargs = mock_async_zep.thread.add_messages.call_args.kwargs
    assert call_kwargs["thread_id"] == provider_thread_id
    assert [message.content for message in call_kwargs["messages"]] == ["Hello", "Hi there!"]
    assert call_kwargs["messages"][0].metadata["tenant_id"] == "tenant-a"
    assert call_kwargs["messages"][0].metadata["session_id"] == "session-1"


async def test_constructor_subject_is_used_when_call_user_id_is_omitted(
    zep_config: RAGConfig,
    mock_async_zep: MagicMock,
) -> None:
    adapter = ZepAdapter(config=zep_config, tenant_id="tenant-a", subject_id="subject-default")

    await adapter.store_episode("session-2", [{"role": "user", "content": "hi"}])
    await adapter.search_episodes("hi")

    provider_user_id = adapter.provider_user_id("subject-default")
    assert mock_async_zep.user.add.call_args.kwargs["user_id"] == provider_user_id
    assert mock_async_zep.graph.search.call_args.kwargs["user_id"] == provider_user_id


async def test_store_episode_requires_scoped_subject(
    zep_config: RAGConfig,
) -> None:
    adapter = ZepAdapter(config=zep_config, tenant_id="tenant-a")

    with pytest.raises(ValueError, match="user_id or constructor subject_id"):
        await adapter.store_episode("session-1", [{"role": "user", "content": "hi"}])


async def test_store_episode_tolerates_only_409_create_conflicts(
    zep_config: RAGConfig,
    mock_async_zep: MagicMock,
) -> None:
    mock_async_zep.user.add.side_effect = ConflictError("exists")
    mock_async_zep.thread.create.side_effect = ConflictError("exists")
    adapter = ZepAdapter(config=zep_config, tenant_id="tenant-a")

    await adapter.store_episode(
        "session-3", [{"role": "user", "content": "hi"}], user_id="subject-1"
    )

    mock_async_zep.thread.add_messages.assert_awaited_once()


async def test_store_episode_does_not_append_after_non_conflict_create_failure(
    zep_config: RAGConfig,
    mock_async_zep: MagicMock,
) -> None:
    mock_async_zep.thread.create.side_effect = ServerError("boom")
    adapter = ZepAdapter(config=zep_config, tenant_id="tenant-a")

    with pytest.raises(ServerError):
        await adapter.store_episode(
            "session-4", [{"role": "user", "content": "hi"}], user_id="subject-1"
        )

    mock_async_zep.thread.add_messages.assert_not_awaited()


async def test_search_episodes_uses_v3_episode_scope_and_filters_isolation(
    zep_config: RAGConfig,
    mock_async_zep: MagicMock,
) -> None:
    adapter = ZepAdapter(config=zep_config, tenant_id="tenant-a", subject_id="subject-1")
    expected_thread_id = adapter.provider_thread_id("session-1", "subject-1")
    expected_metadata = {
        "provider_namespace_version": "thr-zep-v1",
        "tenant_id": "tenant-a",
        "subject_id": "subject-1",
        "user_id": "subject-1",
        "session_id": "session-1",
        "provider_user_id": adapter.provider_user_id("subject-1"),
        "provider_thread_id": expected_thread_id,
    }
    accepted = SimpleNamespace(
        uuid="episode-accepted",
        thread_id=expected_thread_id,
        content="User likes Python",
        score=0.92,
        metadata=expected_metadata,
    )
    wrong_tenant = SimpleNamespace(
        uuid="episode-wrong-tenant",
        thread_id=expected_thread_id,
        content="tenant leak",
        score=0.99,
        metadata={**expected_metadata, "tenant_id": "tenant-b"},
    )
    wrong_thread = SimpleNamespace(
        uuid="episode-wrong-thread",
        thread_id="raw-session-1",
        content="raw leak",
        score=0.98,
        metadata=expected_metadata,
    )
    missing_metadata = SimpleNamespace(
        uuid="episode-missing-metadata",
        thread_id=expected_thread_id,
        content="unknown",
        score=0.1,
        metadata=None,
    )
    mock_async_zep.graph.search.return_value = MagicMock(
        episodes=[accepted, wrong_tenant, wrong_thread, missing_metadata],
        edges=[MagicMock(fact="edge result should not be parsed")],
    )

    results = await adapter.search_episodes("Python", limit=5)

    mock_async_zep.graph.search.assert_awaited_once_with(
        query="Python",
        user_id=adapter.provider_user_id("subject-1"),
        scope="episodes",
        limit=5,
    )
    assert len(results) == 1
    assert results[0] == {
        "session_id": "session-1",
        "user_id": "subject-1",
        "content": "User likes Python",
        "score": 0.92,
        "provider_thread_id": expected_thread_id,
        "metadata": {**expected_metadata, "zep_episode_uuid": "episode-accepted"},
    }


async def test_search_episodes_returns_empty_list_when_no_episodes(
    zep_config: RAGConfig,
    mock_async_zep: MagicMock,
) -> None:
    mock_async_zep.graph.search.return_value = MagicMock(episodes=None)
    adapter = ZepAdapter(config=zep_config, tenant_id="tenant-a", subject_id="subject-a")

    assert await adapter.search_episodes("nothing", limit=10) == []


async def test_search_episodes_clamps_limit(
    zep_config: RAGConfig,
    mock_async_zep: MagicMock,
) -> None:
    adapter = ZepAdapter(config=zep_config, tenant_id="tenant-a", subject_id="subject-a")

    await adapter.search_episodes("test", limit=999)

    assert mock_async_zep.graph.search.call_args.kwargs["limit"] == 50


@pytest.mark.parametrize(
    ("method", "args", "match"),
    [
        ("store_episode", ("", [{"role": "user", "content": "hi"}]), "session_id"),
        ("store_episode", ("session", []), "messages"),
        ("store_episode", ("session", [{"role": "user", "content": ""}]), "content"),
        ("search_episodes", ("",), "query"),
        ("search_episodes", ("q", 0), "limit"),
    ],
)
async def test_adapter_validates_empty_invalid_inputs(
    zep_config: RAGConfig,
    method: str,
    args: tuple[object, ...],
    match: str,
) -> None:
    adapter = ZepAdapter(config=zep_config, tenant_id="tenant-a", subject_id="subject-a")

    with pytest.raises(ValueError, match=match):
        await getattr(adapter, method)(*args)


async def test_delete_session_uses_scoped_provider_thread_not_raw_public_id(
    zep_config: RAGConfig,
    mock_async_zep: MagicMock,
) -> None:
    adapter = ZepAdapter(config=zep_config, tenant_id="tenant-a", subject_id="subject-a")

    await adapter.delete_session("session-to-delete")

    mock_async_zep.thread.delete.assert_awaited_once_with(
        thread_id=adapter.provider_thread_id("session-to-delete", "subject-a"),
    )


async def test_close_does_not_close_injected_client(
    zep_config: RAGConfig,
) -> None:
    client = MagicMock()
    client.close = AsyncMock()
    adapter = ZepAdapter(
        config=zep_config, client=client, tenant_id="tenant-a", subject_id="subject-a"
    )

    await adapter.close()

    client.close.assert_not_awaited()


def test_provider_ids_are_stable_and_tenant_isolated(zep_config: RAGConfig) -> None:
    tenant_a = ZepAdapter(config=zep_config, tenant_id="tenant-a", subject_id="subject-a")
    tenant_a_restart = ZepAdapter(config=zep_config, tenant_id="tenant-a", subject_id="subject-a")
    tenant_b = ZepAdapter(config=zep_config, tenant_id="tenant-b", subject_id="subject-a")

    assert tenant_a.provider_user_id() == tenant_a_restart.provider_user_id()
    assert tenant_a.provider_thread_id("session-1") == tenant_a_restart.provider_thread_id(
        "session-1"
    )
    assert tenant_a.provider_user_id() != tenant_b.provider_user_id()
    assert tenant_a.provider_thread_id("session-1") != tenant_b.provider_thread_id("session-1")
    assert "session-1" not in tenant_a.provider_thread_id("session-1")
    assert "subject-a" not in tenant_a.provider_user_id()


async def test_zep_memory_store_put_and_search_use_tenant_subject_runtime_scope(
    zep_config: RAGConfig,
    mock_async_zep: MagicMock,
) -> None:
    store = ZepMemoryStore(config=zep_config, tenant_id="tenant-a", subject_id="subject-a")
    created_at = datetime(2026, 9, 8, 12, 0, 0)
    record = MemoryRecord(
        memory_id="mem-1",
        tenant_id="tenant-a",
        subject_id="subject-a",
        text="refund preference concise",
        scope=MemoryScope.USER,
        status=MemoryStatus.TRUSTED,
        fact_key="preference.refund",
        fact_value="concise",
        confidence=0.77,
        created_at=created_at,
        updated_at=created_at,
    )

    stored = await store.put_memory(record)
    adapter = store._adapter_for("tenant-a", "subject-a")  # noqa: SLF001
    thread_id = adapter.provider_thread_id("mem-1", "subject-a")
    metadata = {
        "provider_namespace_version": "thr-zep-v1",
        "tenant_id": "tenant-a",
        "subject_id": "subject-a",
        "user_id": "subject-a",
        "session_id": "mem-1",
        "provider_user_id": adapter.provider_user_id("subject-a"),
        "provider_thread_id": thread_id,
        "memory_provider": "zep",
        "memory_namespace": "zep_thread",
        "memory_id": "mem-1",
        "scope": "user",
        "status": "trusted",
        "fact_key": "preference.refund",
        "fact_value": "concise",
        "agent_id": None,
        "source_trace_id": None,
        "confidence": 0.77,
        "created_at": created_at.isoformat(),
        "updated_at": created_at.isoformat(),
        "expires_at": None,
    }
    mock_async_zep.graph.search.return_value = MagicMock(
        episodes=[
            MagicMock(
                thread_id=thread_id,
                content="refund preference concise",
                score=0.77,
                metadata=metadata,
            )
        ]
    )

    results = await store.search_memory(
        "refund", tenant_id="tenant-a", subject_id="subject-a", top_k=3
    )

    assert stored.metadata["memory_provider"] == "zep"
    assert mock_async_zep.thread.add_messages.call_args.kwargs["thread_id"] == thread_id
    assert mock_async_zep.graph.search.call_args.kwargs == {
        "query": "refund",
        "user_id": adapter.provider_user_id("subject-a"),
        "scope": "episodes",
        "limit": 3,
    }
    assert [item.memory_id for item in results] == ["mem-1"]
    assert results[0].tenant_id == "tenant-a"
    assert results[0].subject_id == "subject-a"
    assert results[0].status is MemoryStatus.TRUSTED


async def test_zep_memory_store_fails_closed_without_subject(zep_config: RAGConfig) -> None:
    store = ZepMemoryStore(config=zep_config, tenant_id="tenant-a")

    with pytest.raises(ValueError, match="subject_id"):
        await store.put_memory(
            MemoryRecord(memory_id="mem-1", tenant_id="tenant-a", subject_id="", text="x")
        )
    with pytest.raises(ValueError, match="subject_id"):
        await store.search_memory("x", tenant_id="tenant-a", top_k=1)


def test_zep_provider_factory_wires_runtime_store_without_network(zep_config: RAGConfig) -> None:
    client = MagicMock()
    store = create_memory_store(
        provider_name="zep",
        registry=build_default_provider_registry(),
        config=zep_config,
        tenant_id="tenant-a",
        no_network=False,
        metadata={"client": client, "subject_id": "subject-a"},
    )

    assert isinstance(store, ZepMemoryStore)
    assert store.tenant_id == "tenant-a"
    assert store.subject_id == "subject-a"


def test_zep_provider_factory_is_registered_and_not_default_memory_backend() -> None:
    registry = build_default_provider_registry()
    config = RAGConfig(_env_file=None)

    assert "zep" in registry.allowed_values("memory_store")
    assert config.rag_memory_store_provider == "postgres"


def _memory_evidence_link(memory_id: str = "mem-export") -> EvidenceLink:
    return EvidenceLink(
        evidence_id=f"evidence-{memory_id}",
        tenant_id="tenant-a",
        owner_type=ArtifactKind.MEMORY,
        owner_id=memory_id,
        document_id="doc-1",
        chunk_id="chunk-1",
        span_offsets=SpanOffsets(char_start=5, char_end=17),
        weight=0.8,
        extractor_id="memory-extractor",
        model_id="model-local",
        provider="synthetic",
        provider_version="1",
        citation_label="[1]",
        metadata={"page": 2, "source_uri": "file://doc-1"},
    )


def _zep_episode_for_memory(
    adapter: ZepAdapter,
    *,
    memory_id: str,
    subject_id: str = "subject-a",
    status: MemoryStatus = MemoryStatus.ACTIVE,
    scope: MemoryScope = MemoryScope.USER,
    created_at: datetime | None = None,
    updated_at: datetime | None = None,
    expires_at: datetime | None = None,
    deleted_at: datetime | None = None,
    evidence_links: list[EvidenceLink] | None = None,
    tenant_id: str = "tenant-a",
    episode_uuid: str | None = None,
) -> SimpleNamespace:
    created = created_at or datetime(2026, 9, 8, 12, 0, 0)
    updated = updated_at or created
    thread_id = adapter.provider_thread_id(memory_id, subject_id)
    metadata = {
        "provider_namespace_version": "thr-zep-v1",
        "tenant_id": tenant_id,
        "subject_id": subject_id,
        "user_id": subject_id,
        "session_id": memory_id,
        "provider_user_id": adapter.provider_user_id(subject_id),
        "provider_thread_id": thread_id,
        "memory_provider": "zep",
        "memory_namespace": "zep_thread",
        "memory_id": memory_id,
        "scope": scope.value,
        "status": status.value,
        "fact_key": f"fact.{memory_id}",
        "fact_value": f"value-{memory_id}",
        "agent_id": "agent-1",
        "source_trace_id": "trace-1",
        "confidence": 0.82,
        "evidence_links": [link.to_dict() for link in (evidence_links or [])],
        "compression": {"source_memory_ids": [memory_id]},
        "contradiction": {"checked": True},
        "retention": {"expires_after_days": 1},
        "created_at": created.isoformat(),
        "updated_at": updated.isoformat(),
        "expires_at": expires_at.isoformat() if expires_at else None,
        "deleted_at": deleted_at.isoformat() if deleted_at else None,
    }
    return SimpleNamespace(
        uuid=episode_uuid or f"episode-{memory_id}",
        thread_id=thread_id,
        content=f"text for {memory_id}",
        score=0.82,
        metadata=metadata,
    )


async def test_zep_memory_store_export_paginates_and_preserves_citation_metadata(
    zep_config: RAGConfig,
    mock_async_zep: MagicMock,
) -> None:
    store = ZepMemoryStore(config=zep_config, tenant_id="tenant-a", subject_id="subject-a")
    adapter = store._adapter_for("tenant-a", "subject-a")  # noqa: SLF001
    evidence = _memory_evidence_link("mem-page-b")
    page_a = [
        _zep_episode_for_memory(adapter, memory_id=f"mem-page-a-{idx:02d}") for idx in range(50)
    ]
    page_b = [_zep_episode_for_memory(adapter, memory_id="mem-page-b", evidence_links=[evidence])]
    mock_async_zep.graph.episode.list_by_user_id.side_effect = [page_a, page_b]

    exported = await store.export_memory(tenant_id="tenant-a", subject_id="subject-a")

    assert len(exported) == 51
    preserved = next(record for record in exported if record.memory_id == "mem-page-b")
    assert preserved.evidence_links == [evidence]
    assert preserved.metadata["evidence_links"] == [evidence.to_dict()]
    assert preserved.compression == {"source_memory_ids": ["mem-page-b"]}
    first_call, second_call = mock_async_zep.graph.episode.list_by_user_id.await_args_list
    assert first_call.args == (adapter.provider_user_id("subject-a"),)
    assert first_call.kwargs["cursor"] is None
    assert second_call.kwargs["cursor"] == "episode-mem-page-a-49"


async def test_zep_memory_store_export_filters_deleted_and_expired_by_default(
    zep_config: RAGConfig,
    mock_async_zep: MagicMock,
) -> None:
    store = ZepMemoryStore(config=zep_config, tenant_id="tenant-a", subject_id="subject-a")
    adapter = store._adapter_for("tenant-a", "subject-a")  # noqa: SLF001
    mock_async_zep.graph.episode.list_by_user_id.return_value = [
        _zep_episode_for_memory(adapter, memory_id="mem-active"),
        _zep_episode_for_memory(adapter, memory_id="mem-deleted", status=MemoryStatus.DELETED),
        _zep_episode_for_memory(adapter, memory_id="mem-expired", status=MemoryStatus.EXPIRED),
    ]

    active_only = await store.export_memory(tenant_id="tenant-a", subject_id="subject-a")
    all_records = await store.export_memory(
        tenant_id="tenant-a", subject_id="subject-a", include_deleted=True
    )

    assert [record.memory_id for record in active_only] == ["mem-active"]
    assert {record.memory_id for record in all_records} == {
        "mem-active",
        "mem-deleted",
        "mem-expired",
    }


async def test_zep_memory_store_delete_requires_explicit_ids_and_deletes_matching_episodes_only(
    zep_config: RAGConfig,
    mock_async_zep: MagicMock,
) -> None:
    store = ZepMemoryStore(config=zep_config, tenant_id="tenant-a", subject_id="subject-a")
    adapter = store._adapter_for("tenant-a", "subject-a")  # noqa: SLF001
    mock_async_zep.graph.episode.list_by_user_id.return_value = [
        _zep_episode_for_memory(adapter, memory_id="mem-delete", scope=MemoryScope.USER),
        _zep_episode_for_memory(adapter, memory_id="mem-keep", scope=MemoryScope.USER),
        _zep_episode_for_memory(adapter, memory_id="mem-session", scope=MemoryScope.SESSION),
    ]

    with pytest.raises(MemoryStoreError, match="explicit memory_ids"):
        await store.delete_memory(tenant_id="tenant-a", subject_id="subject-a")

    deleted = await store.delete_memory(
        tenant_id="tenant-a",
        subject_id="subject-a",
        memory_ids=["mem-delete", "mem-session"],
        scopes=[MemoryScope.USER],
    )

    assert deleted == 1
    mock_async_zep.graph.episode.delete.assert_awaited_once_with("episode-mem-delete")
    mock_async_zep.thread.delete.assert_not_awaited()


async def test_zep_memory_store_apply_retention_marks_expired_with_audit_metadata(
    zep_config: RAGConfig,
    mock_async_zep: MagicMock,
) -> None:
    store = ZepMemoryStore(config=zep_config, tenant_id="tenant-a", subject_id="subject-a")
    adapter = store._adapter_for("tenant-a", "subject-a")  # noqa: SLF001
    now = datetime(2026, 9, 8, 12, 0, 0)
    mock_async_zep.graph.episode.list_by_user_id.return_value = [
        _zep_episode_for_memory(
            adapter,
            memory_id="mem-expired-active",
            expires_at=now - timedelta(seconds=1),
        ),
        _zep_episode_for_memory(
            adapter,
            memory_id="mem-future",
            expires_at=now + timedelta(seconds=1),
        ),
        _zep_episode_for_memory(
            adapter,
            memory_id="mem-already-expired",
            status=MemoryStatus.EXPIRED,
            expires_at=now - timedelta(days=1),
        ),
    ]

    changed = await store.apply_retention(tenant_id="tenant-a", subject_id="subject-a", now=now)

    assert changed == 1
    mock_async_zep.graph.episode.update.assert_awaited_once()
    call = mock_async_zep.graph.episode.update.await_args
    assert call.args == ("episode-mem-expired-active",)
    metadata = call.kwargs["metadata"]
    assert metadata["status"] == "expired"
    assert metadata["deleted_at"] == now.isoformat()
    assert metadata["retention_applied_at"] == now.isoformat()
    assert metadata["retention_reason"] == "expires_at_elapsed"

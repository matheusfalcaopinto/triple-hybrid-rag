"""Real zep-cloud SDK contract test against a local HTTP collector."""

from __future__ import annotations

import json
from typing import Any

import httpx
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
from triple_hybrid_rag.memory.zep_adapter import ZepAdapter, ZepMemoryStore

zep_cloud = pytest.importorskip("zep_cloud")


@pytest.mark.asyncio
async def test_real_zep_sdk_memory_store_round_trips_records_with_scoped_metadata() -> None:
    requests: list[dict[str, Any]] = []
    stored_message_metadata: dict[str, Any] | None = None

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal stored_message_metadata
        body = json.loads(request.content.decode() or "{}")
        requests.append({"method": request.method, "path": request.url.path, "body": body})
        if request.url.path == "/users":
            return httpx.Response(
                200,
                json={
                    "uuid": "user-memory-store",
                    "user_id": body["user_id"],
                    "metadata": body.get("metadata") or {},
                    "created_at": "2026-09-12T00:00:00Z",
                    "updated_at": "2026-09-12T00:00:00Z",
                },
            )
        if request.url.path == "/threads":
            return httpx.Response(
                200,
                json={
                    "uuid": "thread-memory-store",
                    "thread_id": body["thread_id"],
                    "user_id": body["user_id"],
                    "metadata": body.get("metadata") or {},
                    "created_at": "2026-09-12T00:00:00Z",
                    "updated_at": "2026-09-12T00:00:00Z",
                },
            )
        if request.url.path.startswith("/threads/") and request.url.path.endswith("/messages"):
            message = body["messages"][0]
            stored_message_metadata = dict(message["metadata"])
            assert request.url.path == (
                f"/threads/{stored_message_metadata['provider_thread_id']}/messages"
            )
            assert message["content"] == "Customer prefers short refund summaries."
            assert message["role"] == "user"
            return httpx.Response(200, json={"messages": body["messages"]})
        if request.url.path == "/graph/search":
            assert stored_message_metadata is not None
            assert body == {
                "query": "refund preference",
                "user_id": stored_message_metadata["provider_user_id"],
                "scope": "episodes",
                "limit": 5,
            }
            accepted = {
                "uuid": "episode-memory-store",
                "created_at": "2026-09-12T00:00:00Z",
                "updated_at": "2026-09-12T00:00:00Z",
                "content": "Customer prefers short refund summaries.",
                "role": "user",
                "thread_id": stored_message_metadata["provider_thread_id"],
                "metadata": stored_message_metadata,
                "valid_at": "2026-09-12T00:00:00Z",
            }
            wrong_tenant = {
                **accepted,
                "uuid": "episode-wrong-tenant",
                "metadata": {**stored_message_metadata, "tenant_id": "tenant_other"},
            }
            wrong_thread = {
                **accepted,
                "uuid": "episode-wrong-thread",
                "thread_id": "thr-zep-v1:thread:wrong_subject",
            }
            return httpx.Response(200, json={"episodes": [wrong_tenant, wrong_thread, accepted]})
        return httpx.Response(404, json={"error": request.url.path})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as httpx_client:
        client = zep_cloud.AsyncZep(
            api_key="local-test-key",
            base_url="http://zep.local",
            httpx_client=httpx_client,
        )
        store = ZepMemoryStore(
            config=RAGConfig(
                _env_file=None,
                rag_zep_enabled=True,
                rag_zep_api_key="local-test-key",
                rag_zep_api_url="http://zep.local",
            ),
            tenant_id="tenant_real_sdk",
            subject_id="subject_real_sdk",
            client_factory=lambda: client,
        )
        record = MemoryRecord(
            memory_id="mem-real-sdk-store",
            tenant_id="tenant_real_sdk",
            subject_id="subject_real_sdk",
            text="Customer prefers short refund summaries.",
            scope=MemoryScope.USER,
            status=MemoryStatus.TRUSTED,
            fact_key="communication.refund.summary_style",
            fact_value="short",
            confidence=0.83,
            evidence_links=[
                EvidenceLink(
                    evidence_id="ev-real-sdk",
                    tenant_id="tenant_real_sdk",
                    owner_type=ArtifactKind.MEMORY,
                    owner_id="mem-real-sdk-store",
                    document_id="doc-real-sdk",
                    chunk_id="chunk-real-sdk",
                    span_offsets=SpanOffsets(char_start=17, char_end=39),
                    weight=1.0,
                    extractor_id="zep-real-sdk-test",
                    model_id="local-test",
                    provider="zep",
                    provider_version="3.28.0",
                    citation_label="doc-real-sdk#chunk-real-sdk",
                    occurrence_id="occ-real-sdk",
                )
            ],
            source_trace_id="trace-real-sdk",
            retention={"policy": "standard"},
            metadata={"fixture": "real-sdk"},
        )

        stored = await store.put_memory(record)
        found = await store.search_memory(
            "refund preference",
            tenant_id="tenant_real_sdk",
            subject_id="subject_real_sdk",
            top_k=5,
        )
        await store.close()

    assert stored.metadata["memory_provider"] == "zep"
    assert "provider_user_id" not in stored.metadata
    assert "provider_thread_id" not in stored.metadata

    add_messages = next(req for req in requests if req["path"].endswith("/messages"))
    message_metadata = add_messages["body"]["messages"][0]["metadata"]
    assert message_metadata["provider_user_id"].startswith("thr-zep-v1:user:")
    assert message_metadata["provider_thread_id"].startswith("thr-zep-v1:thread:")
    assert message_metadata["tenant_id"] == "tenant_real_sdk"
    assert message_metadata["subject_id"] == "subject_real_sdk"
    assert message_metadata["memory_id"] == "mem-real-sdk-store"
    assert message_metadata["scope"] == MemoryScope.USER.value
    assert message_metadata["status"] == MemoryStatus.TRUSTED.value
    assert message_metadata["evidence_links"][0]["document_id"] == "doc-real-sdk"
    assert message_metadata["source_trace_id"] == "trace-real-sdk"
    assert message_metadata["retention"] == {"policy": "standard"}

    assert len(found) == 1
    result = found[0]
    assert result.memory_id == "mem-real-sdk-store"
    assert result.tenant_id == "tenant_real_sdk"
    assert result.subject_id == "subject_real_sdk"
    assert result.scope is MemoryScope.USER
    assert result.status is MemoryStatus.TRUSTED
    assert result.fact_key == "communication.refund.summary_style"
    assert result.fact_value == "short"
    assert result.confidence == 0.83
    assert result.evidence_links[0].document_id == "doc-real-sdk"
    assert result.evidence_links[0].occurrence_id == "occ-real-sdk"
    assert result.metadata["provider_user_id"] == message_metadata["provider_user_id"]
    assert result.metadata["provider_thread_id"] == message_metadata["provider_thread_id"]


@pytest.mark.asyncio
async def test_real_zep_sdk_uses_v3_scoped_user_thread_and_episode_search() -> None:
    requests: list[dict[str, Any]] = []
    adapter_ref: dict[str, ZepAdapter] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode() or "{}")
        requests.append({"method": request.method, "path": request.url.path, "body": body})

        if request.url.path.endswith("/users"):
            return httpx.Response(
                200, json={"user_id": body["user_id"], "metadata": body.get("metadata", {})}
            )
        if request.url.path.endswith("/threads"):
            return httpx.Response(
                200,
                json={"thread_id": body["thread_id"], "user_id": body["user_id"]},
            )
        if "/messages" in request.url.path:
            return httpx.Response(200, json={"message_uuids": ["message-1"]})
        if request.url.path.endswith("/graph/search"):
            adapter = adapter_ref["adapter"]
            thread_id = adapter.provider_thread_id("session-real", "subject-real")
            metadata = {
                "provider_namespace_version": "thr-zep-v1",
                "tenant_id": "tenant-real",
                "subject_id": "subject-real",
                "user_id": "subject-real",
                "session_id": "session-real",
                "provider_user_id": adapter.provider_user_id("subject-real"),
                "provider_thread_id": thread_id,
            }
            return httpx.Response(
                200,
                json={
                    "episodes": [
                        {
                            "uuid": "episode-1",
                            "thread_id": thread_id,
                            "content": "Real SDK local collector content",
                            "metadata": metadata,
                            "score": 0.87,
                            "created_at": "2026-09-08T00:00:00Z",
                            "processed": True,
                            "role": "user",
                            "role_type": "user",
                            "source": "message",
                        }
                    ],
                    "edges": [],
                    "nodes": [],
                },
            )
        return httpx.Response(404, json={"error": request.url.path})

    transport = httpx.MockTransport(handler)
    httpx_client = httpx.AsyncClient(transport=transport)
    try:
        config = RAGConfig(
            _env_file=None,
            rag_zep_enabled=True,
            rag_zep_api_key="local-test-key",
            rag_zep_api_url="http://zep.local",
        )
        adapter = ZepAdapter(
            config=config,
            tenant_id="tenant-real",
            subject_id="subject-real",
            client_factory=lambda: zep_cloud.AsyncZep(
                base_url="http://zep.local",
                api_key="local-test-key",
                httpx_client=httpx_client,
            ),
        )
        adapter_ref["adapter"] = adapter

        stored = await adapter.store_episode(
            "session-real",
            [{"role": "user", "content": "Real SDK local collector content"}],
        )
        found = await adapter.search_episodes("collector", limit=3)

        assert stored["session_id"] == "session-real"
        assert len(found) == 1
        assert found[0]["session_id"] == "session-real"
        assert found[0]["user_id"] == "subject-real"
        assert found[0]["content"] == "Real SDK local collector content"
        assert found[0]["score"] == 0.87
        assert found[0]["provider_thread_id"] == adapter.provider_thread_id(
            "session-real", "subject-real"
        )
        assert found[0]["metadata"]["tenant_id"] == "tenant-real"
        assert any(req["path"].endswith("/users") for req in requests)
        assert any(req["path"].endswith("/threads") for req in requests)
        search_request = next(req for req in requests if req["path"].endswith("/graph/search"))
        assert search_request["body"]["scope"] == "episodes"
        assert search_request["body"]["user_id"] == adapter.provider_user_id("subject-real")
    finally:
        await httpx_client.aclose()


@pytest.mark.asyncio
async def test_real_zep_sdk_mocktransport_paginates_exports_deletes_and_updates_retention() -> None:
    requests: list[dict[str, Any]] = []
    config = RAGConfig(
        _env_file=None,
        rag_zep_enabled=True,
        rag_zep_api_key="local-test-key",
        rag_zep_api_url="http://zep.local",
    )
    probe_adapter = ZepAdapter(config=config, tenant_id="tenant-real", subject_id="subject-real")
    provider_user_id = probe_adapter.provider_user_id("subject-real")
    now = "2026-09-08T00:00:00"

    def episode_payload(memory_id: str, *, uuid: str, status: str = "active") -> dict[str, Any]:
        thread_id = probe_adapter.provider_thread_id(memory_id, "subject-real")
        return {
            "uuid": uuid,
            "thread_id": thread_id,
            "content": f"Memory {memory_id}",
            "created_at": "2026-09-08T00:00:00Z",
            "metadata": {
                "provider_namespace_version": "thr-zep-v1",
                "tenant_id": "tenant-real",
                "subject_id": "subject-real",
                "user_id": "subject-real",
                "session_id": memory_id,
                "provider_user_id": provider_user_id,
                "provider_thread_id": thread_id,
                "memory_provider": "zep",
                "memory_namespace": "zep_thread",
                "memory_id": memory_id,
                "scope": "user",
                "status": status,
                "confidence": 0.7,
                "evidence_links": [],
                "compression": {},
                "contradiction": {},
                "retention": {"policy": "test"},
                "created_at": now,
                "updated_at": now,
                "expires_at": "2026-09-07T00:00:00" if memory_id == "mem-retain" else None,
                "deleted_at": None,
            },
        }

    page_a = [
        episode_payload(f"mem-page-a-{idx:02d}", uuid=f"episode-page-a-{idx:02d}")
        for idx in range(50)
    ]
    page_b = [
        episode_payload("mem-delete", uuid="episode-delete"),
        episode_payload("mem-retain", uuid="episode-retain"),
    ]

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode() or "{}") if request.content else None
        requests.append({"method": request.method, "path": request.url.path, "body": body})
        if (
            request.method == "POST"
            and request.url.path == f"/graph/episodes/user/{provider_user_id}"
        ):
            assert body is not None
            if body.get("cursor") == "episode-page-a-49":
                return httpx.Response(200, json=page_b)
            return httpx.Response(200, json=page_a)
        if request.method == "DELETE" and request.url.path == "/graph/episodes/episode-delete":
            return httpx.Response(200, json={"message": "deleted"})
        if request.method == "PATCH" and request.url.path == "/graph/episodes/episode-retain":
            assert body is not None
            updated = episode_payload("mem-retain", uuid="episode-retain", status="expired")
            updated["metadata"] = body["metadata"]
            return httpx.Response(200, json=updated)
        return httpx.Response(404, json={"error": request.url.path})

    transport = httpx.MockTransport(handler)
    httpx_client = httpx.AsyncClient(transport=transport)
    try:
        store = ZepMemoryStore(
            config=config,
            tenant_id="tenant-real",
            subject_id="subject-real",
            client_factory=lambda: zep_cloud.AsyncZep(
                base_url="http://zep.local",
                api_key="local-test-key",
                httpx_client=httpx_client,
            ),
        )

        exported = await store.export_memory(tenant_id="tenant-real", subject_id="subject-real")
        deleted = await store.delete_memory(
            tenant_id="tenant-real",
            subject_id="subject-real",
            memory_ids=["mem-delete"],
        )
        retained = await store.apply_retention(
            tenant_id="tenant-real",
            subject_id="subject-real",
        )

        assert len(exported) == 52
        assert deleted == 1
        assert retained == 1
        list_requests = [
            req
            for req in requests
            if req["method"] == "POST" and "/graph/episodes/user/" in req["path"]
        ]
        assert list_requests[0]["body"] == {
            "cursor": None,
            "direction": "desc",
            "limit": 50,
            "order_by": "created_at",
        }
        assert any(req["body"].get("cursor") == "episode-page-a-49" for req in list_requests)
        assert any(
            req["method"] == "DELETE" and req["path"] == "/graph/episodes/episode-delete"
            for req in requests
        )
        patch_request = next(req for req in requests if req["method"] == "PATCH")
        assert patch_request["body"]["metadata"]["status"] == "expired"
        assert patch_request["body"]["metadata"]["retention_reason"] == "expires_at_elapsed"
    finally:
        await httpx_client.aclose()

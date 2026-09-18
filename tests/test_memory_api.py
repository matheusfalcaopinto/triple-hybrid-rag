from __future__ import annotations

import asyncio
import os
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from triple_hybrid_rag.api.memory import AuthorizedMemoryContext, build_memory_router
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.contracts import MemoryStatus
from triple_hybrid_rag.memory import (
    InMemoryTemporalMemoryStore,
    MemoryStoreError,
    PostgresMemoryStore,
)
from triple_hybrid_rag.memory.selective_forgetting import SelectiveForgettingManager


class FailingStoreFactory:
    def __call__(self, **_: Any) -> object:
        raise MemoryStoreError("configured memory provider is unavailable")


class FailingArchiveMemoryStore(InMemoryTemporalMemoryStore):
    def __init__(self) -> None:
        super().__init__()
        self.apply_retention_called = False

    async def put_memory(self, memory: Any) -> Any:
        if memory.status == MemoryStatus.EXPIRED:
            raise MemoryStoreError("archive write failed before retention delete")
        return await super().put_memory(memory)

    async def apply_retention(self, **kwargs: Any) -> int:
        self.apply_retention_called = True
        return await super().apply_retention(**kwargs)


def _client(
    *,
    tenant_id: str = "tenant-a",
    subject_id: str = "user-a",
    store: Any | None = None,
    config: RAGConfig | None = None,
    store_factory: Any | None = None,
    provider_name: str | None = None,
    no_network: bool | None = None,
) -> tuple[TestClient, Any]:
    memory_store = store or InMemoryTemporalMemoryStore()
    cfg = config or RAGConfig(_env_file=None, rag_temporal_memory_enabled=True)

    async def authorize(_: Any) -> AuthorizedMemoryContext:
        return AuthorizedMemoryContext(
            config=cfg,
            tenant_id=tenant_id,
            subject_id=subject_id,
            provider_name=provider_name,
            store=memory_store if store_factory is None else None,
            no_network=no_network,
        )

    app = FastAPI()
    app.include_router(
        build_memory_router(authorize, store_factory=store_factory or (lambda **__: memory_store))
    )
    return TestClient(app), memory_store


def test_memory_api_crud_search_export_delete_and_retention_preserve_source_fields() -> None:
    client, _store = _client(
        config=RAGConfig(
            _env_file=None, rag_temporal_memory_enabled=True, rag_memory_compression_enabled=True
        )
    )
    expires_at = (datetime.utcnow() - timedelta(seconds=1)).isoformat()

    created = client.post(
        "/v1/memory",
        json={
            "memory_id": "mem-api-1",
            "text": "prefers deterministic citations",
            "scope": "user",
            "fact_key": "preference",
            "fact_value": "citations",
            "confidence": 0.82,
            "source_trace_id": "trace-1",
            "evidence_links": [{"evidence_id": "ev-1", "document_id": "doc-1"}],
            "metadata": {"source": "chat"},
            "compression": {"algorithm": "summary-v1", "source_memory_ids": ["old-1"]},
            "retention": {"policy": "ttl"},
            "expires_at": expires_at,
        },
    )
    assert created.status_code == 201, created.text
    memory = created.json()["memory"]
    assert memory["tenant_id"] == "tenant-a"
    assert memory["subject_id"] == "user-a"
    assert memory["source_trace_id"] == "trace-1"
    assert memory["evidence_links"] == [{"evidence_id": "ev-1", "document_id": "doc-1"}]
    assert memory["compression"]["source_memory_ids"] == ["old-1"]

    search = client.post("/v1/memory/search", json={"query": "citations", "top_k": 5})
    assert search.status_code == 200
    assert [item["memory_id"] for item in search.json()["memories"]] == ["mem-api-1"]

    patched = client.patch(
        "/v1/memory/mem-api-1",
        json={
            "text": "prefers deterministic citations and provenance",
            "metadata": {"source": "review"},
        },
    )
    assert patched.status_code == 200, patched.text
    assert patched.json()["memory"]["metadata"] == {"source": "review"}

    fetched = client.get("/v1/memory/mem-api-1")
    assert fetched.status_code == 200
    assert fetched.json()["memory"]["text"].endswith("provenance")

    exported = client.get("/v1/memory/export")
    assert exported.status_code == 200
    assert [item["memory_id"] for item in exported.json()["memories"]] == ["mem-api-1"]

    retained = client.post("/v1/memory/retention", json={})
    assert retained.status_code == 200
    assert retained.json()["expired"] == 1

    hidden_after_retention = client.get("/v1/memory/export")
    assert hidden_after_retention.json()["memories"] == []

    deleted = client.delete("/v1/memory/mem-api-1")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] == 1

    exported_deleted = client.get("/v1/memory/export?include_deleted=true")
    assert exported_deleted.status_code == 200
    assert exported_deleted.json()["memories"][0]["status"] == "deleted"


@pytest.mark.parametrize(
    "field,value",
    [
        ("text", None),
        ("evidence_links", None),
        ("metadata", None),
        ("scope", None),
        ("status", None),
        ("confidence", None),
        ("compression", None),
        ("contradiction", None),
        ("retention", None),
    ],
)
def test_memory_api_patch_rejects_null_for_required_record_fields_without_mutating(
    field: str, value: Any
) -> None:
    client, _store = _client(
        config=RAGConfig(
            _env_file=None,
            rag_temporal_memory_enabled=True,
            rag_memory_compression_enabled=True,
        )
    )
    created = client.post(
        "/v1/memory",
        json={
            "memory_id": "patch-null-required",
            "text": "stable required fields",
            "evidence_links": [{"evidence_id": "ev-1"}],
            "metadata": {"source": "before"},
            "scope": "user",
            "status": "active",
            "confidence": 0.77,
            "compression": {"algorithm": "none"},
            "contradiction": {"state": "none"},
            "retention": {"policy": "manual"},
        },
    )
    assert created.status_code == 201, created.text
    before = client.get("/v1/memory/patch-null-required").json()["memory"]

    response = client.patch("/v1/memory/patch-null-required", json={field: value})

    assert response.status_code == 422, response.text
    after = client.get("/v1/memory/patch-null-required")
    assert after.status_code == 200
    assert after.json()["memory"] == before


def test_memory_api_patch_allows_null_for_nullable_record_fields() -> None:
    client, _store = _client()
    created = client.post(
        "/v1/memory",
        json={
            "memory_id": "patch-null-nullable",
            "text": "nullable fields",
            "fact_key": "preference",
            "fact_value": "citations",
            "session_id": "session-1",
            "agent_id": "agent-1",
            "source_trace_id": "trace-1",
        },
    )
    assert created.status_code == 201, created.text

    response = client.patch(
        "/v1/memory/patch-null-nullable",
        json={
            "fact_key": None,
            "fact_value": None,
            "session_id": None,
            "agent_id": None,
            "source_trace_id": None,
            "expires_at": None,
        },
    )

    assert response.status_code == 200, response.text
    memory = response.json()["memory"]
    assert memory["fact_key"] is None
    assert memory["fact_value"] is None
    assert memory["session_id"] is None
    assert memory["agent_id"] is None
    assert memory["source_trace_id"] is None
    assert memory["expires_at"] is None
    assert memory["text"] == "nullable fields"


def test_memory_api_blocks_network_bound_provider_when_no_network_policy_is_active() -> None:
    calls: list[dict[str, Any]] = []

    def factory(**kwargs: Any) -> object:
        calls.append(kwargs)
        return InMemoryTemporalMemoryStore()

    client, _ = _client(
        config=RAGConfig(
            _env_file=None, rag_temporal_memory_enabled=True, rag_memory_store_provider="zep"
        ),
        store_factory=factory,
        no_network=True,
    )

    response = client.post("/v1/memory", json={"text": "should not instantiate zep"})

    assert response.status_code == 403
    assert response.json()["detail"] == {
        "reason": "memory_provider_network_disabled",
        "provider": "zep",
    }
    assert calls == []


def test_memory_api_reports_effective_provider_and_no_network_policy() -> None:
    client, _store = _client(provider_name="  POSTGRES  ", no_network=True)

    response = client.post("/v1/memory", json={"memory_id": "local-1", "text": "local"})

    assert response.status_code == 201
    payload = response.json()
    assert payload["provider"] == "postgres"
    assert payload["no_network"] is True


def test_memory_api_uses_configured_provider_factory_and_bulk_delete() -> None:
    store = InMemoryTemporalMemoryStore()
    calls: list[dict[str, Any]] = []

    def factory(**kwargs: Any) -> object:
        calls.append(kwargs)
        return store

    config = RAGConfig(
        _env_file=None, rag_temporal_memory_enabled=True, rag_memory_store_provider="graphiti"
    )
    client, _ = _client(
        tenant_id="tenant-factory",
        subject_id="subject-factory",
        store_factory=factory,
        config=config,
    )

    assert client.post("/v1/memory", json={"memory_id": "bulk-1", "text": "one"}).status_code == 201
    assert client.post("/v1/memory", json={"memory_id": "bulk-2", "text": "two"}).status_code == 201
    assert calls[0]["provider_name"] == "graphiti"
    assert calls[0]["tenant_id"] == "tenant-factory"

    deleted = client.request("DELETE", "/v1/memory", json={"memory_ids": ["bulk-1"]})
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] == 1
    exported = client.get("/v1/memory/export")
    assert [item["memory_id"] for item in exported.json()["memories"]] == ["bulk-2"]


def test_memory_api_rejects_tenant_and_subject_spoofing_in_body() -> None:
    client, _store = _client()

    subject_spoof = client.post(
        "/v1/memory",
        json={"text": "hello", "tenant_id": "tenant-b", "subject_id": "user-b"},
    )
    assert subject_spoof.status_code == 422

    search_spoof = client.post(
        "/v1/memory/search",
        json={"query": "hello", "subject_id": "user-b"},
    )
    assert search_spoof.status_code == 422


def test_memory_api_enforces_server_resolved_tenant_subject_isolation() -> None:
    store = InMemoryTemporalMemoryStore()
    client_a, _ = _client(tenant_id="tenant-a", subject_id="user-a", store=store)
    client_b, _ = _client(tenant_id="tenant-b", subject_id="user-a", store=store)
    client_other_subject, _ = _client(tenant_id="tenant-a", subject_id="user-b", store=store)

    assert (
        client_a.post("/v1/memory", json={"memory_id": "mem-a", "text": "alpha secret"}).status_code
        == 201
    )
    assert (
        client_b.post("/v1/memory/search", json={"query": "alpha", "top_k": 10}).json()["memories"]
        == []
    )
    assert (
        client_other_subject.post("/v1/memory/search", json={"query": "alpha", "top_k": 10}).json()[
            "memories"
        ]
        == []
    )


def test_memory_api_retention_fails_before_mutating_when_archive_persist_fails() -> None:
    store = FailingArchiveMemoryStore()
    client, _ = _client(store=store)
    expired_at = (datetime.utcnow() - timedelta(seconds=1)).isoformat()

    created = client.post(
        "/v1/memory",
        json={"memory_id": "must-stay-active", "text": "archive first", "expires_at": expired_at},
    )
    assert created.status_code == 201, created.text

    retained = client.post("/v1/memory/retention", json={})

    assert retained.status_code == 503
    assert "archive write failed" in retained.json()["detail"]
    assert store.apply_retention_called is False
    exported = client.get("/v1/memory/export?include_deleted=true")
    assert exported.status_code == 200
    assert exported.json()["memories"][0]["status"] == "active"


def test_memory_api_retention_archives_in_store_and_restart_reads_durable_archive() -> None:
    store = InMemoryTemporalMemoryStore()
    expires_at = (datetime.utcnow() - timedelta(seconds=1)).isoformat()
    tenant_a, _ = _client(tenant_id="tenant-a", subject_id="subject-1", store=store)
    tenant_b, _ = _client(tenant_id="tenant-b", subject_id="subject-1", store=store)

    for client in (tenant_a, tenant_b):
        created = client.post(
            "/v1/memory",
            json={"memory_id": "same-public-id", "text": "tenant scoped", "expires_at": expires_at},
        )
        assert created.status_code == 201, created.text

    retained_a = tenant_a.post("/v1/memory/retention", json={})

    assert retained_a.status_code == 200
    assert retained_a.json()["expired"] == 1
    assert tenant_a.get("/v1/memory/export").json()["memories"] == []
    assert [m["memory_id"] for m in tenant_b.get("/v1/memory/export").json()["memories"]] == [
        "same-public-id"
    ]

    restarted_manager = SelectiveForgettingManager(
        config=RAGConfig(_env_file=None, rag_temporal_memory_enabled=True),
        archive_store=store,
    )
    archived_a = asyncio.run(
        restarted_manager.export_archived(tenant_id="tenant-a", subject_id="subject-1")
    )
    archived_b = asyncio.run(
        restarted_manager.export_archived(tenant_id="tenant-b", subject_id="subject-1")
    )
    assert [record.memory_id for record in archived_a] == ["same-public-id"]
    assert archived_a[0].retention["archived_by"] == "selective_forgetting"
    assert archived_b == []


def test_memory_api_reports_missing_authorization_dependency() -> None:
    app = FastAPI()
    app.include_router(build_memory_router())
    response = TestClient(app).post("/v1/memory", json={"text": "hello"})
    assert response.status_code == 503
    assert "authorization dependency" in response.json()["detail"]


def test_memory_api_reports_provider_configuration_failures() -> None:
    client, _store = _client(store_factory=FailingStoreFactory())
    response = client.post("/v1/memory", json={"text": "hello"})
    assert response.status_code == 503
    assert "unavailable" in response.json()["detail"]


def test_memory_api_honors_memory_and_compression_flags() -> None:
    disabled_config = RAGConfig(_env_file=None, rag_temporal_memory_enabled=True)
    object.__setattr__(disabled_config, "rag_temporal_memory_enabled", False)
    disabled_client, _ = _client(config=disabled_config)
    assert disabled_client.post("/v1/memory", json={"text": "hello"}).status_code == 403

    compression_off_client, _ = _client(
        config=RAGConfig(
            _env_file=None, rag_temporal_memory_enabled=True, rag_memory_compression_enabled=False
        )
    )
    compression = compression_off_client.post(
        "/v1/memory",
        json={"text": "compressed", "scope": "compression", "compression": {"algorithm": "x"}},
    )
    assert compression.status_code == 403


@pytest.fixture
def live_memory_dsn() -> Iterator[str]:
    dsn = os.getenv("THR_MEMORY_API_LIVE_DSN")
    if not dsn:
        pytest.skip("THR_MEMORY_API_LIVE_DSN is not set")
    if ":55439/" not in dsn:
        pytest.skip("memory API live test only runs against the synthetic 55439 database")
    yield dsn


@pytest.mark.asyncio
async def test_memory_api_live_postgres_retention_archives_before_restart_readback_and_isolates_tenants(
    live_memory_dsn: str,
) -> None:
    import asyncpg
    from httpx import ASGITransport, AsyncClient

    from triple_hybrid_rag.tenant import TenantScopedPool

    raw_pool = await asyncpg.create_pool(live_memory_dsn, min_size=1, max_size=2)
    tenant_id = f"memory-retention-live-{uuid.uuid4().hex[:10]}"
    other_tenant_id = f"{tenant_id}-other"
    subject_id = "subject-live"
    memory_id = "shared-memory-id"
    expired_at = (datetime.now(UTC) - timedelta(seconds=1)).isoformat()
    scoped_pool = TenantScopedPool(raw_pool, tenant_id)
    other_scoped_pool = TenantScopedPool(raw_pool, other_tenant_id)

    async def authorize(_: Any) -> AuthorizedMemoryContext:
        return AuthorizedMemoryContext(
            config=RAGConfig(_env_file=None, rag_temporal_memory_enabled=True),
            tenant_id=tenant_id,
            subject_id=subject_id,
            pool=scoped_pool,
            provider_name="postgres",
        )

    async def authorize_other(_: Any) -> AuthorizedMemoryContext:
        return AuthorizedMemoryContext(
            config=RAGConfig(_env_file=None, rag_temporal_memory_enabled=True),
            tenant_id=other_tenant_id,
            subject_id=subject_id,
            pool=other_scoped_pool,
            provider_name="postgres",
        )

    app = FastAPI()
    app.include_router(build_memory_router(authorize))
    other_app = FastAPI()
    other_app.include_router(build_memory_router(authorize_other))
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            created = await client.post(
                "/v1/memory",
                json={"memory_id": memory_id, "text": "expired tenant a", "expires_at": expired_at},
            )
            assert created.status_code == 201, created.text
            async with AsyncClient(
                transport=ASGITransport(app=other_app), base_url="http://test"
            ) as other_client:
                other_created = await other_client.post(
                    "/v1/memory",
                    json={
                        "memory_id": memory_id,
                        "text": "expired tenant b",
                        "expires_at": expired_at,
                    },
                )
                assert other_created.status_code == 201, other_created.text

            retained = await client.post("/v1/memory/retention", json={})
            assert retained.status_code == 200, retained.text
            assert retained.json()["expired"] == 1

            hidden = await client.get("/v1/memory/export")
            assert hidden.status_code == 200, hidden.text
            assert hidden.json()["memories"] == []

        restarted_manager = SelectiveForgettingManager(
            config=RAGConfig(_env_file=None, rag_temporal_memory_enabled=True),
            archive_store=PostgresMemoryStore(scoped_pool),
        )
        archived = await restarted_manager.export_archived(
            tenant_id=tenant_id, subject_id=subject_id
        )
        other_archived = await restarted_manager.export_archived(
            tenant_id=other_tenant_id, subject_id=subject_id
        )
        assert [record.memory_id for record in archived] == [memory_id]
        assert archived[0].retention["archived_by"] == "selective_forgetting"
        assert archived[0].tenant_id == tenant_id
        assert other_archived == []
    finally:
        async with scoped_pool.acquire() as connection:
            await connection.execute(
                "DELETE FROM rag_temporal_memory WHERE tenant_id = ANY($1::text[])",
                [tenant_id, other_tenant_id],
            )
        await raw_pool.close()


@pytest.mark.asyncio
async def test_memory_api_live_postgres_provider_round_trips_ephemeral_record(
    live_memory_dsn: str,
) -> None:
    import asyncpg
    from httpx import ASGITransport, AsyncClient

    from triple_hybrid_rag.tenant import TenantScopedPool

    raw_pool = await asyncpg.create_pool(live_memory_dsn, min_size=1, max_size=2)
    tenant_id = f"memory-api-live-{uuid.uuid4().hex[:10]}"
    subject_id = "subject-live"

    scoped_pool = TenantScopedPool(raw_pool, tenant_id)
    other_tenant_id = f"{tenant_id}-other"
    other_scoped_pool = TenantScopedPool(raw_pool, other_tenant_id)

    async def authorize(_: Any) -> AuthorizedMemoryContext:
        return AuthorizedMemoryContext(
            config=RAGConfig(_env_file=None, rag_temporal_memory_enabled=True),
            tenant_id=tenant_id,
            subject_id=subject_id,
            pool=scoped_pool,
            provider_name="postgres",
        )

    async def authorize_other(_: Any) -> AuthorizedMemoryContext:
        return AuthorizedMemoryContext(
            config=RAGConfig(_env_file=None, rag_temporal_memory_enabled=True),
            tenant_id=other_tenant_id,
            subject_id=subject_id,
            pool=other_scoped_pool,
            provider_name="postgres",
        )

    app = FastAPI()
    app.include_router(build_memory_router(authorize))
    other_app = FastAPI()
    other_app.include_router(build_memory_router(authorize_other))
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            created = await client.post(
                "/v1/memory",
                json={"memory_id": "live-mem-1", "text": "live postgres memory api"},
            )
            assert created.status_code == 201, created.text
            found = await client.post("/v1/memory/search", json={"query": "postgres", "top_k": 3})
            assert found.status_code == 200, found.text
            assert [item["memory_id"] for item in found.json()["memories"]] == ["live-mem-1"]
            assert found.json()["tenant_id"] == tenant_id
            async with AsyncClient(
                transport=ASGITransport(app=other_app), base_url="http://test"
            ) as other_client:
                missing = await other_client.post(
                    "/v1/memory/search", json={"query": "postgres", "top_k": 3}
                )
                assert missing.status_code == 200, missing.text
                assert missing.json()["tenant_id"] == other_tenant_id
                assert missing.json()["memories"] == []
            deleted = await client.delete("/v1/memory/live-mem-1")
            assert deleted.status_code == 200, deleted.text
    finally:
        async with scoped_pool.acquire() as connection:
            await connection.execute(
                "DELETE FROM rag_temporal_memory WHERE tenant_id = $1", tenant_id
            )
        async with other_scoped_pool.acquire() as connection:
            await connection.execute(
                "DELETE FROM rag_temporal_memory WHERE tenant_id = $1", other_tenant_id
            )
        await raw_pool.close()

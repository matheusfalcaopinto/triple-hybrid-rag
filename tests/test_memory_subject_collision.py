from __future__ import annotations

import asyncio
import os
import re
import uuid
from typing import Any
from urllib.parse import urlparse

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from triple_hybrid_rag.api.memory import AuthorizedMemoryContext, build_memory_router
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.contracts import MemoryRecord
from triple_hybrid_rag.memory import (
    InMemoryTemporalMemoryStore,
    MemoryStoreError,
    PostgresMemoryStore,
)


def _client(
    *,
    tenant_id: str = "tenant-a",
    subject_id: str = "user-a",
    store: Any | None = None,
    provider_name: str | None = None,
    pool: Any | None = None,
) -> tuple[TestClient, Any]:
    memory_store = store or InMemoryTemporalMemoryStore()
    cfg = RAGConfig(_env_file=None, rag_temporal_memory_enabled=True)  # type: ignore[call-arg]

    async def authorize(_: Any) -> AuthorizedMemoryContext:
        return AuthorizedMemoryContext(
            config=cfg,
            tenant_id=tenant_id,
            subject_id=subject_id,
            store=memory_store if provider_name is None else None,
            pool=pool,
            provider_name=provider_name,
        )

    app = FastAPI()
    app.include_router(build_memory_router(authorize, store_factory=lambda **__: memory_store))
    return TestClient(app), memory_store


def test_memory_api_rejects_same_tenant_cross_subject_memory_id_collision() -> None:
    store = InMemoryTemporalMemoryStore()
    client_a, _ = _client(tenant_id="tenant-a", subject_id="user-a", store=store)
    client_b, _ = _client(tenant_id="tenant-a", subject_id="user-b", store=store)

    created = client_a.post(
        "/v1/memory", json={"memory_id": "shared-public-id", "text": "alpha owner text"}
    )
    assert created.status_code == 201, created.text

    original = client_a.get("/v1/memory/shared-public-id").json()["memory"]
    conflict = client_b.post(
        "/v1/memory", json={"memory_id": "shared-public-id", "text": "beta overwrite"}
    )
    assert conflict.status_code == 409, conflict.text
    assert (
        conflict.json()["detail"] == "memory_id already exists for another subject in this tenant"
    )

    assert client_a.get("/v1/memory/shared-public-id").json()["memory"] == original
    assert client_b.get("/v1/memory/shared-public-id").status_code == 404
    assert [m["memory_id"] for m in client_a.get("/v1/memory/export").json()["memories"]] == [
        "shared-public-id"
    ]
    assert client_b.get("/v1/memory/export").json()["memories"] == []

    deleted = client_a.delete("/v1/memory/shared-public-id")
    assert deleted.status_code == 200, deleted.text
    assert deleted.json()["deleted"] == 1
    conflict_after_delete = client_b.post(
        "/v1/memory", json={"memory_id": "shared-public-id", "text": "beta after delete"}
    )
    assert conflict_after_delete.status_code == 409, conflict_after_delete.text
    deleted_owner_rows = client_a.get("/v1/memory/export?include_deleted=true").json()["memories"]
    assert len(deleted_owner_rows) == 1
    assert deleted_owner_rows[0]["memory_id"] == "shared-public-id"
    assert deleted_owner_rows[0]["text"] == "alpha owner text"
    assert deleted_owner_rows[0]["status"] == "deleted"


def test_memory_store_keeps_same_subject_update_and_cross_tenant_id_reuse() -> None:
    store = InMemoryTemporalMemoryStore()
    tenant_a, _ = _client(tenant_id="tenant-a", subject_id="user-a", store=store)
    tenant_b, _ = _client(tenant_id="tenant-b", subject_id="user-b", store=store)

    assert (
        tenant_a.post("/v1/memory", json={"memory_id": "same-id", "text": "before"}).status_code
        == 201
    )
    updated = tenant_a.post("/v1/memory", json={"memory_id": "same-id", "text": "after"})
    assert updated.status_code == 201, updated.text
    assert tenant_a.get("/v1/memory/same-id").json()["memory"]["text"] == "after"

    reused_by_tenant_b = tenant_b.post(
        "/v1/memory", json={"memory_id": "same-id", "text": "other tenant"}
    )
    assert reused_by_tenant_b.status_code == 201, reused_by_tenant_b.text
    assert tenant_b.get("/v1/memory/same-id").json()["memory"]["text"] == "other tenant"
    assert tenant_a.get("/v1/memory/same-id").json()["memory"]["text"] == "after"


@pytest.mark.asyncio
async def test_in_memory_concurrent_same_tenant_subject_collision_allows_one_writer() -> None:
    store = InMemoryTemporalMemoryStore()
    memory_a = MemoryRecord(
        memory_id="concurrent-public-id",
        tenant_id="tenant-a",
        subject_id="user-a",
        text="writer a",
    )
    memory_b = MemoryRecord(
        memory_id="concurrent-public-id",
        tenant_id="tenant-a",
        subject_id="user-b",
        text="writer b",
    )

    outcomes = await asyncio.gather(
        store.put_memory(memory_a),
        store.put_memory(memory_b),
        return_exceptions=True,
    )

    successes = [item for item in outcomes if isinstance(item, MemoryRecord)]
    conflicts = [item for item in outcomes if isinstance(item, MemoryStoreError)]
    assert len(successes) == 1
    assert len(conflicts) == 1
    assert len(store.records) == 1
    assert store.records[0].tenant_id == "tenant-a"
    assert store.records[0].memory_id == "concurrent-public-id"
    assert store.records[0].subject_id in {"user-a", "user-b"}


class _RecordingConnection:
    def __init__(self, result: str) -> None:
        self.result = result
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    async def execute(self, sql: str, *args: Any) -> str:
        self.calls.append((sql, args))
        return self.result


class _AcquireContext:
    def __init__(self, connection: _RecordingConnection) -> None:
        self.connection = connection

    async def __aenter__(self) -> _RecordingConnection:
        return self.connection

    async def __aexit__(self, *_exc: object) -> None:
        return None


class _RecordingPool:
    def __init__(self, result: str = "INSERT 0 1") -> None:
        self.connection = _RecordingConnection(result)

    def acquire(self) -> _AcquireContext:
        return _AcquireContext(self.connection)


@pytest.mark.asyncio
async def test_postgres_memory_upsert_is_atomic_and_rejects_cross_subject_insert_zero() -> None:
    pool = _RecordingPool(result="INSERT 0 0")
    store = PostgresMemoryStore(pool)

    with pytest.raises(MemoryStoreError, match="memory_id already exists for another subject"):
        await store.put_memory(
            MemoryRecord(
                memory_id="same-id",
                tenant_id="tenant-a",
                subject_id="user-b",
                text="must not overwrite",
            )
        )

    sql = pool.connection.calls[0][0]
    assert "ON CONFLICT (tenant_id, memory_id) DO UPDATE" in sql
    assert "WHERE rag_temporal_memory.subject_id = EXCLUDED.subject_id" in sql


_LIVE_DSN_ENV = "THR_MEMORY_SUBJECT_COLLISION_LIVE_DSN"
_EXPECTED_LIVE_DB = "thr_completion"
_EXPECTED_LIVE_HOST = "127.0.0.1"
_EXPECTED_LIVE_PORT = 55439
_NAMESPACE_RE = re.compile(r"memory-subject-r28-[0-9a-f]{12}-(a|b)")
_CLEANUP_TABLES = (
    "public.rag_answer_citations",
    "public.rag_claim_links",
    "public.rag_claim_chains",
    "public.rag_candidate_facts",
    "public.rag_claims",
    "public.rag_entity_mentions",
    "public.rag_relations",
    "public.rag_entities",
    "public.rag_evidence_links",
    "public.rag_embedding_artifacts",
    "public.rag_chunk_artifacts",
    "public.rag_page_artifacts",
    "public.rag_chunk_occurrences",
    "public.rag_child_chunks",
    "public.rag_parent_chunks",
    "public.rag_document_receipts",
    "public.rag_document_collections",
    "public.rag_document_sources",
    "public.rag_documents",
    "public.rag_query_traces",
    "public.rag_audit_events",
    "public.rag_runtime_config_overrides",
    "public.rag_provider_readiness_snapshots",
    "public.rag_llm_provider_profiles",
    "public.rag_eval_gates",
    "public.rag_eval_runs",
    "public.rag_workflow_jobs",
    "public.rag_session_state",
    "public.rag_dashboard_feedback",
    "public.rag_ontology_suggestions",
    "public.rag_temporal_memory",
    "public.rag_corpus_revisions",
    "public.rag_code_edges",
    "public.rag_code_symbols",
    "public.rag_code_modules",
    "public.rag_code_files",
    "public.rag_analytics_runs",
    "public.rag_rate_limit_buckets",
    "public.graph_write_queue",
    "thr_langgraph.checkpoint_writes",
    "thr_langgraph.checkpoint_blobs",
    "thr_langgraph.checkpoints",
)


def _guarded_live_dsn() -> str:
    dsn = os.getenv(_LIVE_DSN_ENV)
    if not dsn:
        pytest.skip(f"{_LIVE_DSN_ENV} is not set")
    parsed = urlparse(dsn)
    if parsed.scheme not in {"postgresql", "postgres"}:
        pytest.fail(f"{_LIVE_DSN_ENV} must use postgresql:// or postgres://")
    if parsed.hostname != _EXPECTED_LIVE_HOST or parsed.port != _EXPECTED_LIVE_PORT:
        pytest.fail(f"{_LIVE_DSN_ENV} must target {_EXPECTED_LIVE_HOST}:{_EXPECTED_LIVE_PORT}")
    if parsed.path.lstrip("/") != _EXPECTED_LIVE_DB:
        pytest.fail(f"{_LIVE_DSN_ENV} must target database {_EXPECTED_LIVE_DB!r}")
    if parsed.query or parsed.fragment:
        pytest.fail(f"{_LIVE_DSN_ENV} must not include query or fragment components")
    return dsn


async def _assert_limited_role(conn: Any) -> None:
    row = await conn.fetchrow(
        """
        SELECT r.rolsuper, r.rolbypassrls, r.rolcreatedb, r.rolcreaterole, r.rolreplication
        FROM pg_roles r
        WHERE r.rolname = current_user
        """
    )
    assert row is not None
    assert not any(bool(row[key]) for key in row.keys())


async def _set_tenant(conn: Any, tenant_id: str) -> None:
    await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)


def _validate_generated_tenants(tenants: list[str]) -> None:
    if len(tenants) != 2:
        raise AssertionError("live fixture must own exactly two generated tenants")
    if any(_NAMESPACE_RE.fullmatch(tenant) is None for tenant in tenants):
        raise AssertionError("live fixture requires exact generated memory-subject-r28 tenants")
    prefixes = {tenant.rsplit("-", 1)[0] for tenant in tenants}
    suffixes = {tenant.rsplit("-", 1)[1] for tenant in tenants}
    if len(prefixes) != 1 or suffixes != {"a", "b"}:
        raise AssertionError("live fixture tenants must be the generated a/b pair")


async def _assert_cleanup_tables_have_tenant_id(raw_pool: Any) -> None:
    table_refs = [tuple(table.split(".", 1)) for table in _CLEANUP_TABLES]
    async with raw_pool.acquire() as conn:
        await _assert_limited_role(conn)
        rows = await conn.fetch(
            """
            SELECT table_schema, table_name
            FROM information_schema.columns
            WHERE column_name = 'tenant_id'
            """
        )
    available = {(str(row["table_schema"]), str(row["table_name"])) for row in rows}
    expected = set(table_refs)
    missing = sorted(expected - available)
    if missing:
        raise AssertionError(f"cleanup tables without tenant_id: {missing!r}")
    if len(expected) != len(_CLEANUP_TABLES):
        raise AssertionError("cleanup table list must not contain duplicates")
    if len(_CLEANUP_TABLES) != 42:
        raise AssertionError("cleanup table list must contain the expected 42 tenant tables")


async def _cleanup_tenants(raw_pool: Any, tenants: list[str]) -> None:
    _validate_generated_tenants(tenants)
    async with raw_pool.acquire() as conn:
        await _assert_limited_role(conn)
        for tenant in tenants:
            async with conn.transaction():
                await _set_tenant(conn, tenant)
                for table in _CLEANUP_TABLES:
                    await conn.execute(f"DELETE FROM {table} WHERE tenant_id = $1", tenant)


async def _tenant_table_counts(raw_pool: Any, tenants: list[str]) -> dict[str, dict[str, int]]:
    _validate_generated_tenants(tenants)
    counts: dict[str, dict[str, int]] = {}
    async with raw_pool.acquire() as conn:
        await _assert_limited_role(conn)
        for tenant in tenants:
            tenant_counts: dict[str, int] = {}
            async with conn.transaction():
                await _set_tenant(conn, tenant)
                for table in _CLEANUP_TABLES:
                    tenant_counts[table] = int(
                        await conn.fetchval(
                            f"SELECT count(*) FROM {table} WHERE tenant_id = $1", tenant
                        )
                        or 0
                    )
            counts[tenant] = tenant_counts
    return counts


def _nonzero_counts(counts: dict[str, dict[str, int]]) -> dict[str, dict[str, int]]:
    return {
        tenant: {table: count for table, count in table_counts.items() if count}
        for tenant, table_counts in counts.items()
        if any(table_counts.values())
    }


async def _assert_all42_zero(raw_pool: Any, tenants: list[str]) -> None:
    nonzero = _nonzero_counts(await _tenant_table_counts(raw_pool, tenants))
    if nonzero:
        raise AssertionError(
            f"expected zero owned tenant rows before writes/after cleanup: {nonzero!r}"
        )


@pytest.mark.asyncio
async def test_memory_api_live_postgres_rejects_cross_subject_id_collision_and_preserves_scope() -> (
    None
):
    asyncpg = pytest.importorskip("asyncpg")
    from httpx import ASGITransport, AsyncClient

    from triple_hybrid_rag.tenant import TenantScopedPool

    dsn = _guarded_live_dsn()
    unique = f"memory-subject-r28-{uuid.uuid4().hex[:12]}"
    tenant_a = f"{unique}-a"
    tenant_b = f"{unique}-b"
    tenants = [tenant_a, tenant_b]
    memory_id = "shared-public-id"
    concurrent_id = "concurrent-public-id"
    raw_pool: Any | None = None
    fixture_owned = False

    try:
        raw_pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)
        await _assert_cleanup_tables_have_tenant_id(raw_pool)
        await _assert_all42_zero(raw_pool, tenants)
        fixture_owned = True

        async def app_for(tenant_id: str, subject_id: str) -> FastAPI:
            scoped_pool = TenantScopedPool(raw_pool, tenant_id)

            async def authorize(_: Any) -> AuthorizedMemoryContext:
                return AuthorizedMemoryContext(
                    config=RAGConfig(
                        _env_file=None,
                        rag_temporal_memory_enabled=True,
                    ),  # type: ignore[call-arg]
                    tenant_id=tenant_id,
                    subject_id=subject_id,
                    pool=scoped_pool,
                    provider_name="postgres",
                )

            app = FastAPI()
            app.include_router(build_memory_router(authorize))
            return app

        app_a = await app_for(tenant_a, "user-a")
        app_a_other_subject = await app_for(tenant_a, "user-b")
        app_a_third_subject = await app_for(tenant_a, "user-c")
        app_a_fourth_subject = await app_for(tenant_a, "user-d")
        app_b = await app_for(tenant_b, "user-b")
        async with AsyncClient(transport=ASGITransport(app=app_a), base_url="http://test") as a:
            created = await a.post("/v1/memory", json={"memory_id": memory_id, "text": "owner a"})
            assert created.status_code == 201, created.text
            updated = await a.post(
                "/v1/memory", json={"memory_id": memory_id, "text": "owner a updated"}
            )
            assert updated.status_code == 201, updated.text
            original = (await a.get(f"/v1/memory/{memory_id}")).json()["memory"]
            assert original["text"] == "owner a updated"
            assert original["tenant_id"] == tenant_a
            assert original["subject_id"] == "user-a"

            async with AsyncClient(
                transport=ASGITransport(app=app_a_other_subject), base_url="http://test"
            ) as other_subject:
                conflict = await other_subject.post(
                    "/v1/memory", json={"memory_id": memory_id, "text": "must fail"}
                )
                assert conflict.status_code == 409, conflict.text
                assert (await other_subject.get(f"/v1/memory/{memory_id}")).status_code == 404

            assert (await a.get(f"/v1/memory/{memory_id}")).json()["memory"] == original
            deleted = await a.delete(f"/v1/memory/{memory_id}")
            assert deleted.status_code == 200, deleted.text
            assert deleted.json()["deleted"] == 1

            async with AsyncClient(
                transport=ASGITransport(app=app_a_other_subject), base_url="http://test"
            ) as other_subject:
                conflict_after_delete = await other_subject.post(
                    "/v1/memory", json={"memory_id": memory_id, "text": "still must fail"}
                )
                assert conflict_after_delete.status_code == 409, conflict_after_delete.text
                assert (await other_subject.get(f"/v1/memory/{memory_id}")).status_code == 404

            deleted_rows = (await a.get("/v1/memory/export?include_deleted=true")).json()[
                "memories"
            ]
            assert len(deleted_rows) == 1
            assert deleted_rows[0]["memory_id"] == memory_id
            assert deleted_rows[0]["text"] == "owner a updated"
            assert deleted_rows[0]["status"] == "deleted"

        async with AsyncClient(transport=ASGITransport(app=app_b), base_url="http://test") as b:
            created_b = await b.post(
                "/v1/memory", json={"memory_id": memory_id, "text": "tenant b"}
            )
            assert created_b.status_code == 201, created_b.text
            tenant_b_memory = (await b.get(f"/v1/memory/{memory_id}")).json()["memory"]
            assert tenant_b_memory["tenant_id"] == tenant_b
            assert tenant_b_memory["subject_id"] == "user-b"
            assert tenant_b_memory["text"] == "tenant b"

        async with (
            AsyncClient(
                transport=ASGITransport(app=app_a_third_subject), base_url="http://test"
            ) as third_subject,
            AsyncClient(
                transport=ASGITransport(app=app_a_fourth_subject), base_url="http://test"
            ) as fourth_subject,
        ):
            concurrent_results = await asyncio.gather(
                third_subject.post(
                    "/v1/memory", json={"memory_id": concurrent_id, "text": "writer c"}
                ),
                fourth_subject.post(
                    "/v1/memory", json={"memory_id": concurrent_id, "text": "writer d"}
                ),
            )
            statuses = sorted(response.status_code for response in concurrent_results)
            assert statuses == [201, 409]

        live_counts = await _tenant_table_counts(raw_pool, tenants)
        assert live_counts[tenant_a]["public.rag_temporal_memory"] == 2
        assert live_counts[tenant_b]["public.rag_temporal_memory"] == 1
        non_memory_counts = {
            tenant: {
                table: count
                for table, count in table_counts.items()
                if count and table != "public.rag_temporal_memory"
            }
            for tenant, table_counts in live_counts.items()
        }
        assert non_memory_counts == {tenant_a: {}, tenant_b: {}}
    finally:
        if raw_pool is not None:
            try:
                if fixture_owned:
                    await _cleanup_tenants(raw_pool, tenants)
                    await _assert_all42_zero(raw_pool, tenants)
            finally:
                await raw_pool.close()

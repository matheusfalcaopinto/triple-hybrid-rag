from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import pytest

from dashboard.backend.ingestion_batches import (
    BATCH_WORKFLOW_NAME,
    FILE_WORKFLOW_NAME,
    IngestionBatchConflictError,
    IngestionBatchCreateRequest,
    IngestionBatchError,
    admit_batch_file_upload,
    create_ingestion_batch,
    get_ingestion_batch,
    sha256_bytes,
    status_payload,
)
from triple_hybrid_rag.workflows import WorkflowJobState, WorkflowJobStore


class MemoryWorkflowStore(WorkflowJobStore):
    def __init__(self) -> None:
        self.states: dict[tuple[str, str], WorkflowJobState] = {}
        self.idempotency: dict[tuple[str, str, str], tuple[str, str]] = {}

    async def get(self, job_id: str, *, tenant_id: str | None = None) -> WorkflowJobState | None:
        if tenant_id is not None:
            return self.states.get((tenant_id, job_id))
        for (_tenant_id, existing_id), state in self.states.items():
            if existing_id == job_id:
                return state
        return None

    async def save(self, state: WorkflowJobState) -> None:
        self.states[(state.tenant_id, state.job_id)] = state
        key = state.metadata.get("idempotency_key")
        if key:
            self.idempotency[(state.tenant_id, state.workflow_name, str(key))] = (
                state.tenant_id,
                state.job_id,
            )

    async def find_by_idempotency_key(
        self, *, tenant_id: str, workflow_name: str, idempotency_key: str
    ) -> WorkflowJobState | None:
        pointer = self.idempotency.get((tenant_id, workflow_name, idempotency_key))
        if pointer is None:
            return None
        return self.states.get(pointer)

    async def claim_or_get_submission(
        self, state: WorkflowJobState, *, idempotency_key: str | None = None
    ) -> WorkflowJobState:
        if idempotency_key:
            existing = await self.find_by_idempotency_key(
                tenant_id=state.tenant_id,
                workflow_name=state.workflow_name,
                idempotency_key=idempotency_key,
            )
            if existing is not None:
                existing.claimed_existing = True
                return existing
            state.metadata.setdefault("idempotency_key", idempotency_key)
        existing = await self.get(state.job_id, tenant_id=state.tenant_id)
        if existing is not None:
            existing.claimed_existing = True
            return existing
        await self.save(state)
        return state


class FakeConn:
    def __init__(self, store: MemoryWorkflowStore) -> None:
        self.store = store
        self.executed: list[tuple[str, tuple[Any, ...]]] = []

    async def execute(self, query: str, *args: Any) -> None:
        self.executed.append((query, args))

    def transaction(self) -> Any:
        @asynccontextmanager
        async def tx() -> AsyncIterator[None]:
            yield

        return tx()

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        tenant_id, workflow_name, batch_id = map(str, args[:3])
        rows = []
        for (tenant, _job_id), state in self.store.states.items():
            if tenant != tenant_id or state.workflow_name != workflow_name:
                continue
            if str(state.payload.get("batch_id") or state.metadata.get("batch_id")) != batch_id:
                continue
            rows.append(_row(state))
        return rows

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        tenant_id, workflow_name, batch_id, client_file_id = map(str, args[:4])
        for (tenant, _job_id), state in self.store.states.items():
            if tenant != tenant_id or state.workflow_name != workflow_name:
                continue
            if str(state.payload.get("batch_id") or state.metadata.get("batch_id")) != batch_id:
                continue
            if (
                str(state.payload.get("client_file_id") or state.metadata.get("client_file_id"))
                != client_file_id
            ):
                continue
            return _row(state)
        return None


class FakePool:
    def __init__(self, store: MemoryWorkflowStore) -> None:
        self.store = store
        self.connections: list[FakeConn] = []

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[FakeConn]:
        conn = FakeConn(self.store)
        self.connections.append(conn)
        yield conn


def _row(state: WorkflowJobState) -> dict[str, Any]:
    return {
        "job_id": state.job_id,
        "tenant_id": state.tenant_id,
        "workflow_name": state.workflow_name,
        "status": state.status,
        "active_step": state.active_step,
        "completed_steps": json.dumps(state.completed_steps),
        "payload": json.dumps(state.payload),
        "metadata": json.dumps(state.metadata),
        "attempts": json.dumps(state.attempts),
        "error": state.error,
        "max_attempts": state.max_attempts,
        "idempotency_key": state.metadata.get("idempotency_key"),
        "lease_owner": state.lease_owner,
        "lease_expires_at": state.lease_expires_at,
        "last_heartbeat_at": state.last_heartbeat_at,
        "checkpoint_version": state.checkpoint_version,
        "updated_at": datetime.now(UTC),
    }


def _request(batch_id: str = "batch-1") -> IngestionBatchCreateRequest:
    return IngestionBatchCreateRequest(
        tenant_id="tenant-a",
        collection="docs",
        batch_id=batch_id,
        files=[
            {
                "client_file_id": "file-1",
                "relative_path": "folder/a.txt",
                "name": "a.txt",
                "size": 5,
            },
            {
                "client_file_id": "file-2",
                "relative_path": "folder/sub/a.txt",
                "name": "a.txt",
                "size": 7,
            },
        ],
    )


@pytest.mark.asyncio
async def test_create_batch_persists_manifest_and_is_retry_compatible() -> None:
    store = MemoryWorkflowStore()
    pool = FakePool(store)

    first = await create_ingestion_batch(pool, _request(), store=store)
    second = await create_ingestion_batch(pool, _request(), store=store)

    assert first.batch_id == "batch-1"
    assert second.total_files == 2
    assert second.total_bytes == 12
    state = await store.get("batch-1", tenant_id="tenant-a")
    assert state is not None
    assert state.workflow_name == BATCH_WORKFLOW_NAME
    assert state.payload["files"][0]["relative_path"] == "folder/a.txt"


@pytest.mark.asyncio
async def test_create_batch_rejects_invalid_paths_duplicates_and_limits() -> None:
    store = MemoryWorkflowStore()
    pool = FakePool(store)

    with pytest.raises(IngestionBatchError, match="duplicate"):
        await create_ingestion_batch(
            pool,
            IngestionBatchCreateRequest(
                tenant_id="tenant-a",
                collection="docs",
                files=[
                    {
                        "client_file_id": "same",
                        "relative_path": "a.txt",
                        "name": "a.txt",
                        "size": 1,
                    },
                    {
                        "client_file_id": "same",
                        "relative_path": "b.txt",
                        "name": "b.txt",
                        "size": 1,
                    },
                ],
            ),
            store=store,
        )
    with pytest.raises(IngestionBatchError, match="relative path"):
        await create_ingestion_batch(
            pool,
            IngestionBatchCreateRequest(
                tenant_id="tenant-a",
                collection="docs",
                files=[
                    {"client_file_id": "f", "relative_path": "../x.txt", "name": "x.txt", "size": 1}
                ],
            ),
            store=store,
        )
    with pytest.raises(IngestionBatchError, match="byte limit"):
        await create_ingestion_batch(
            pool,
            IngestionBatchCreateRequest(
                tenant_id="tenant-a",
                collection="docs",
                files=[
                    {"client_file_id": "f", "relative_path": "x.txt", "name": "x.txt", "size": 9}
                ],
            ),
            config=type(
                "Cfg", (), {"rag_ingest_max_batch_files": 10, "rag_ingest_max_batch_bytes": 8}
            )(),
            store=store,
        )


@pytest.mark.asyncio
async def test_admit_file_is_idempotent_and_conflicts_on_changed_content() -> None:
    store = MemoryWorkflowStore()
    pool = FakePool(store)
    await create_ingestion_batch(pool, _request(), store=store)
    sha = sha256_bytes(b"hello")

    first = await admit_batch_file_upload(
        pool,
        tenant_id="tenant-a",
        batch_id="batch-1",
        client_file_id="file-1",
        file_sha256=sha,
        size=5,
        name="a.txt",
        relative_path="folder/a.txt",
        store=store,
    )
    second = await admit_batch_file_upload(
        pool,
        tenant_id="tenant-a",
        batch_id="batch-1",
        client_file_id="file-1",
        file_sha256=sha,
        size=5,
        name="a.txt",
        relative_path="folder/a.txt",
        store=store,
    )

    assert first.job_id == second.job_id
    assert first.existing is False
    assert second.existing is True
    assert (await store.get(first.job_id, tenant_id="tenant-a")) is not None
    with pytest.raises(IngestionBatchConflictError) as exc_info:
        await admit_batch_file_upload(
            pool,
            tenant_id="tenant-a",
            batch_id="batch-1",
            client_file_id="file-1",
            file_sha256=sha256_bytes(b"other"),
            size=5,
            name="a.txt",
            relative_path="folder/a.txt",
            store=store,
        )
    assert exc_info.value.status_code == 409


@pytest.mark.asyncio
async def test_admit_existing_file_survives_dashboard_payload_projection() -> None:
    store = MemoryWorkflowStore()
    pool = FakePool(store)
    await create_ingestion_batch(pool, _request(), store=store)
    sha = sha256_bytes(b"hello")
    first = await admit_batch_file_upload(
        pool,
        tenant_id="tenant-a",
        batch_id="batch-1",
        client_file_id="file-1",
        file_sha256=sha,
        size=5,
        name="a.txt",
        relative_path="folder/a.txt",
        dashboard_payload={"file_name": "stored-a.txt", "file_type": "text/plain"},
        dashboard_metadata={
            "accepted_metadata": {
                "original_filename": "a.txt",
                "relative_path": "folder/a.txt",
                "file_sha256": sha,
                "collection": "docs",
            },
            "result": {"file_name": "a.txt"},
        },
        store=store,
    )
    projected = await store.get(first.job_id, tenant_id="tenant-a")
    assert projected is not None
    projected.payload = {
        "file_name": "stored-a.txt",
        "file_type": "text/plain",
        "batch_id": "batch-1",
        "client_file_id": "file-1",
        "relative_path": "folder/a.txt",
        "file_sha256": sha,
        "collection": "docs",
    }
    await store.save(projected)

    second = await admit_batch_file_upload(
        pool,
        tenant_id="tenant-a",
        batch_id="batch-1",
        client_file_id="file-1",
        file_sha256=sha,
        size=5,
        name="a.txt",
        relative_path="folder/a.txt",
        store=store,
    )

    assert second.existing is True
    assert second.job_id == first.job_id
    assert second.name == "stored-a.txt"
    assert second.relative_path == "folder/a.txt"
    assert second.collection == "docs"


@pytest.mark.asyncio
async def test_get_batch_aggregates_file_job_statuses() -> None:
    store = MemoryWorkflowStore()
    pool = FakePool(store)
    await create_ingestion_batch(pool, _request(), store=store)
    admission = await admit_batch_file_upload(
        pool,
        tenant_id="tenant-a",
        batch_id="batch-1",
        client_file_id="file-1",
        file_sha256=sha256_bytes(b"hello"),
        size=5,
        store=store,
    )
    job = await store.get(admission.job_id, tenant_id="tenant-a")
    assert job is not None
    job.status = "completed"
    await store.save(job)

    status = await get_ingestion_batch(pool, tenant_id="tenant-a", batch_id="batch-1", store=store)
    payload = status_payload(status)

    assert payload["accepted_files"] == 1
    assert payload["completed_files"] == 1
    assert payload["pending_files"] == 1
    assert payload["files"][0]["job_id"] == admission.job_id
    assert payload["files"][0]["status"] == "completed"
    assert payload["files"][1]["status"] == "not_uploaded"
    assert job.workflow_name == FILE_WORKFLOW_NAME


@pytest.mark.asyncio
async def test_client_file_id_is_opaque_and_dashboard_snapshot_is_atomic() -> None:
    store = MemoryWorkflowStore()
    pool = FakePool(store)
    request = IngestionBatchCreateRequest(
        tenant_id="tenant-a",
        collection="docs",
        batch_id="batch-opaque",
        files=[
            {
                "client_file_id": "relative/path.txt:14:1",
                "relative_path": "relative/path.txt",
                "name": "path.txt",
                "size": 5,
            }
        ],
    )
    await create_ingestion_batch(pool, request, store=store)
    sha = sha256_bytes(b"hello")

    first = await admit_batch_file_upload(
        pool,
        tenant_id="tenant-a",
        batch_id="batch-opaque",
        client_file_id="relative/path.txt:14:1",
        file_sha256=sha,
        size=5,
        name="path.txt",
        relative_path="relative/path.txt",
        dashboard_payload={
            "file_name": "stored-name.txt",
            "file_type": "text/plain",
            "batch_id": "malicious",
            "relative_path": "wrong.txt",
        },
        dashboard_metadata={
            "accepted_metadata": {"durable_file_path": "/tmp/stored-name.txt", "file_sha256": sha},
            "result": {"file_name": "path.txt"},
            "progress": 0,
            "current_stage": "received",
            "content_status": "pending",
            "batch_id": "malicious",
        },
        store=store,
    )
    state = await store.get(first.job_id, tenant_id="tenant-a")
    assert state is not None
    assert state.payload["batch_id"] == "batch-opaque"
    assert state.payload["relative_path"] == "relative/path.txt"
    assert state.payload["file_name"] == "stored-name.txt"
    assert state.metadata["batch_id"] == "batch-opaque"
    assert state.metadata["accepted_metadata"]["durable_file_path"] == "/tmp/stored-name.txt"
    assert state.active_step == "queued"

    second = await admit_batch_file_upload(
        pool,
        tenant_id="tenant-a",
        batch_id="batch-opaque",
        client_file_id="relative/path.txt:14:1",
        file_sha256=sha,
        size=5,
        name="path.txt",
        relative_path="relative/path.txt",
        dashboard_payload={"file_name": "new-name.txt"},
        dashboard_metadata={"accepted_metadata": {"durable_file_path": "/tmp/new-name.txt"}},
        store=store,
    )
    unchanged = await store.get(first.job_id, tenant_id="tenant-a")
    assert second.existing is True
    assert unchanged is not None
    assert unchanged.payload["file_name"] == "stored-name.txt"
    assert unchanged.metadata["accepted_metadata"]["durable_file_path"] == "/tmp/stored-name.txt"


@pytest.mark.asyncio
async def test_batch_helpers_reuse_lock_connection_without_nested_pool_acquire(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryWorkflowStore()

    class SingleConnectionPool(FakePool):
        def __init__(self, store: MemoryWorkflowStore) -> None:
            super().__init__(store)
            self.in_use = False
            self.max_depth = 0

        @asynccontextmanager
        async def acquire(self) -> AsyncIterator[FakeConn]:
            assert not self.in_use, "nested pool acquire would deadlock a max-size-1 pool"
            self.in_use = True
            self.max_depth += 1
            try:
                conn = FakeConn(self.store)
                self.connections.append(conn)
                yield conn
            finally:
                self.in_use = False

    constructed_with: list[Any] = []

    def store_factory(pool_or_conn: Any) -> MemoryWorkflowStore:
        constructed_with.append(pool_or_conn)
        assert isinstance(pool_or_conn, FakeConn)
        return store

    import dashboard.backend.ingestion_batches as batches

    monkeypatch.setattr(batches, "AsyncDBWorkflowJobStore", store_factory)
    pool = SingleConnectionPool(store)

    await create_ingestion_batch(pool, _request(batch_id="batch-lock"))
    await admit_batch_file_upload(
        pool,
        tenant_id="tenant-a",
        batch_id="batch-lock",
        client_file_id="file-1",
        file_sha256=sha256_bytes(b"hello"),
        size=5,
    )

    assert len(constructed_with) >= 2
    assert pool.max_depth >= 2


@pytest.mark.asyncio
async def test_batch_status_is_derived_from_file_jobs() -> None:
    store = MemoryWorkflowStore()
    pool = FakePool(store)
    await create_ingestion_batch(pool, _request(batch_id="batch-status"), store=store)
    first = await admit_batch_file_upload(
        pool,
        tenant_id="tenant-a",
        batch_id="batch-status",
        client_file_id="file-1",
        file_sha256=sha256_bytes(b"hello"),
        size=5,
        store=store,
    )
    processing = await get_ingestion_batch(
        pool, tenant_id="tenant-a", batch_id="batch-status", store=store
    )
    assert processing.status == "processing"

    state1 = await store.get(first.job_id, tenant_id="tenant-a")
    assert state1 is not None
    state1.status = "completed"
    await store.save(state1)
    second = await admit_batch_file_upload(
        pool,
        tenant_id="tenant-a",
        batch_id="batch-status",
        client_file_id="file-2",
        file_sha256=sha256_bytes(b"goodbye"),
        size=7,
        store=store,
    )
    state2 = await store.get(second.job_id, tenant_id="tenant-a")
    assert state2 is not None
    state2.status = "completed"
    await store.save(state2)
    completed = await get_ingestion_batch(
        pool, tenant_id="tenant-a", batch_id="batch-status", store=store
    )
    assert completed.status == "completed"

    state2.status = "failed"
    state2.error = "boom"
    await store.save(state2)
    failed = await get_ingestion_batch(
        pool, tenant_id="tenant-a", batch_id="batch-status", store=store
    )
    assert failed.status == "failed"
    assert failed.failed_files == 1

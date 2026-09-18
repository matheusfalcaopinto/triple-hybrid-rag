from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from dashboard.backend import ingestion_runtime
from triple_hybrid_rag.workflows import WorkflowJobState


class _Logger:
    def __init__(self) -> None:
        self.warnings: list[tuple[str, tuple[Any, ...]]] = []

    def warning(self, message: str, *args: Any) -> None:
        self.warnings.append((message, args))


class _Store:
    def __init__(self, state: WorkflowJobState) -> None:
        self.state = state
        self.renewed = 0
        self.released = 0

    async def get(self, job_id: str, *, tenant_id: str) -> WorkflowJobState | None:
        assert job_id == self.state.job_id
        assert tenant_id == self.state.tenant_id
        return self.state

    async def renew_lease(
        self, state: WorkflowJobState, *, lease_owner: str, lease_ttl: timedelta
    ) -> WorkflowJobState:
        self.renewed += 1
        assert state is self.state
        assert lease_owner == self.state.lease_owner
        self.state.lease_expires_at = datetime.now(UTC) + lease_ttl
        return self.state

    async def release_lease(self, state: WorkflowJobState, *, lease_owner: str) -> WorkflowJobState:
        self.released += 1
        assert state is self.state
        assert lease_owner == self.state.lease_owner
        self.state.lease_owner = None
        self.state.lease_expires_at = None
        return self.state


class _MultiStore:
    def __init__(self, states: list[WorkflowJobState]) -> None:
        self.states = {state.job_id: state for state in states}

    async def get(self, job_id: str, *, tenant_id: str) -> WorkflowJobState | None:
        state = self.states.get(job_id)
        if state is None or state.tenant_id != tenant_id:
            return None
        return state

    async def renew_lease(
        self, state: WorkflowJobState, *, lease_owner: str, lease_ttl: timedelta
    ) -> WorkflowJobState:
        assert lease_owner == state.lease_owner
        state.lease_expires_at = datetime.now(UTC) + lease_ttl
        state.last_heartbeat_at = datetime.now(UTC)
        return state

    async def release_lease(self, state: WorkflowJobState, *, lease_owner: str) -> WorkflowJobState:
        assert lease_owner == state.lease_owner
        state.lease_owner = None
        state.lease_expires_at = None
        return state


@pytest.mark.asyncio
async def test_terminal_cancel_status_stops_worker_without_completion_persist(
    tmp_path: Path,
) -> None:
    owner = "dashboard-runtime-owner"
    state = WorkflowJobState(
        job_id="job-terminal-cancel",
        tenant_id="tenant-runtime",
        workflow_name=ingestion_runtime.DASHBOARD_INGESTION_WORKFLOW_NAME,
        status="cancelled",
        lease_owner=owner,
        lease_expires_at=datetime.now(UTC) + timedelta(seconds=30),
    )
    store = _Store(state)
    logger = _Logger()
    cancelled = asyncio.Event()
    persist_calls: list[tuple[str, str | None]] = []

    async def run_ingestion(*args: Any, **kwargs: Any) -> None:
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    async def persist_job(
        tenant_id: str, job: Any, *, expected_lease_owner: str | None = None
    ) -> None:
        persist_calls.append((tenant_id, expected_lease_owner))

    deps = ingestion_runtime.DashboardIngestionRuntimeDeps(
        app=SimpleNamespace(
            state=SimpleNamespace(
                dashboard_ingestion_workflow_store_factory=lambda pool: store,
                dashboard_ingestion_heartbeat_interval_seconds=0.01,
            )
        ),
        logger=logger,
        document_storage_dir=tmp_path,
        ingestion_jobs={},
        db_pool_getter=lambda: object(),
        run_ingestion=run_ingestion,
        content_pool_for_tenant=lambda pool, tenant_id: pool,
        row_get=lambda row, key, default=None: default,
        row_to_job=lambda row: row,
        persist_job=persist_job,
    )

    await ingestion_runtime.run_dashboard_ingestion_job_with_parent_lease(
        deps,
        state.job_id,
        tmp_path / "input.txt",
        tenant_id=state.tenant_id,
        source_uri=None,
        lease_owner=owner,
        lease_ttl=timedelta(seconds=30),
    )

    assert cancelled.is_set()
    assert persist_calls == []
    assert store.renewed == 0
    assert store.released == 1
    assert logger.warnings
    assert "terminal status cancelled" in str(logger.warnings[0][1][0])


@pytest.mark.asyncio
async def test_own_completed_status_seen_by_heartbeat_is_not_cancelled(tmp_path: Path) -> None:
    owner = "dashboard-runtime-owner"
    state = WorkflowJobState(
        job_id="job-own-completed",
        tenant_id="tenant-runtime",
        workflow_name=ingestion_runtime.DASHBOARD_INGESTION_WORKFLOW_NAME,
        status="running",
        lease_owner=owner,
        lease_expires_at=datetime.now(UTC) + timedelta(seconds=30),
    )
    store = _Store(state)
    logger = _Logger()
    cancelled = asyncio.Event()

    async def run_ingestion(*args: Any, **kwargs: Any) -> None:
        state.status = "completed"
        await asyncio.sleep(0.03)
        current = asyncio.current_task()
        if current is not None and current.cancelled():
            cancelled.set()

    async def persist_job(
        tenant_id: str, job: Any, *, expected_lease_owner: str | None = None
    ) -> None:
        raise AssertionError("own completed heartbeat race must not force failure persistence")

    deps = ingestion_runtime.DashboardIngestionRuntimeDeps(
        app=SimpleNamespace(
            state=SimpleNamespace(
                dashboard_ingestion_workflow_store_factory=lambda pool: store,
                dashboard_ingestion_heartbeat_interval_seconds=0.01,
            )
        ),
        logger=logger,
        document_storage_dir=tmp_path,
        ingestion_jobs={},
        db_pool_getter=lambda: object(),
        run_ingestion=run_ingestion,
        content_pool_for_tenant=lambda pool, tenant_id: pool,
        row_get=lambda row, key, default=None: default,
        row_to_job=lambda row: row,
        persist_job=persist_job,
    )

    await ingestion_runtime.run_dashboard_ingestion_job_with_parent_lease(
        deps,
        state.job_id,
        tmp_path / "input.txt",
        tenant_id=state.tenant_id,
        source_uri=None,
        lease_owner=owner,
        lease_ttl=timedelta(seconds=30),
    )

    assert not cancelled.is_set()
    assert store.released == 1
    assert logger.warnings == []


@pytest.mark.asyncio
async def test_legacy_processing_dashboard_rows_are_recoverable() -> None:
    queries: list[tuple[str, tuple[Any, ...]]] = []

    class Conn:
        async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
            queries.append((query, args))
            if "FROM rag_tenants" in query:
                return [{"id": "tenant-a"}]
            return []

    class Pool:
        @asynccontextmanager
        async def acquire(self) -> AsyncIterator[Conn]:
            yield Conn()

    deps = ingestion_runtime.DashboardIngestionRuntimeDeps(
        app=SimpleNamespace(state=SimpleNamespace()),
        logger=_Logger(),
        document_storage_dir=Path("/tmp"),
        ingestion_jobs={},
        db_pool_getter=lambda: object(),
        run_ingestion=lambda *_args, **_kwargs: asyncio.sleep(0),
        content_pool_for_tenant=lambda pool, _tenant_id: pool,
        row_get=lambda row, key, default=None: row.get(key, default),
        row_to_job=lambda row: row,
        persist_job=lambda *_args, **_kwargs: asyncio.sleep(0),
    )

    await ingestion_runtime.dashboard_ingestion_recoverable_rows(deps, Pool(), limit=10)

    workflow_query = queries[1]
    assert workflow_query[1][1] == ingestion_runtime.DASHBOARD_INGESTION_WORKFLOW_NAME
    assert workflow_query[1][2] == ["pending", "running", "processing"]


def test_blank_recovery_tenant_env_uses_active_tenant_discovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("THR_DASHBOARD_INGESTION_RECOVERY_TENANTS", "  ")
    deps = ingestion_runtime.DashboardIngestionRuntimeDeps(
        app=SimpleNamespace(state=SimpleNamespace()),
        logger=_Logger(),
        document_storage_dir=Path("/tmp"),
        ingestion_jobs={},
        db_pool_getter=lambda: object(),
        run_ingestion=lambda *_args, **_kwargs: asyncio.sleep(0),
        content_pool_for_tenant=lambda pool, _tenant_id: pool,
        row_get=lambda row, key, default=None: row.get(key, default),
        row_to_job=lambda row: row,
        persist_job=lambda *_args, **_kwargs: asyncio.sleep(0),
    )

    assert ingestion_runtime.dashboard_ingestion_recovery_tenant_filter(deps) is None


def test_canonical_state_snapshot_marks_active_entity_extraction_processing() -> None:
    state = SimpleNamespace(
        status="processing",
        active_stage="entity_extraction",
        completed_stages=["receipt", "storage", "evidence"],
        attempts={"entity_extraction": 1},
        content_status="ready",
        extraction_status="pending",
        graph_status="pending",
        entity_extraction_status=None,
        entity_extraction_result=None,
        entity_extraction_error=None,
        result={},
        metadata={"workflow_stages": ["receipt", "storage", "evidence", "entity_extraction"]},
        terminal_result_available=lambda: False,
    )

    snapshot = ingestion_runtime.dashboard_ingestion_canonical_state_snapshot(state)

    assert snapshot["current_stage"] == "entity_extraction"
    assert snapshot["extraction_status"] == "processing"
    assert snapshot["graph_status"] == "pending"


def test_canonical_state_snapshot_projects_substatus_and_terminal_result() -> None:
    state = SimpleNamespace(
        status="completed",
        active_stage=None,
        completed_stages=["receipt", "storage"],
        attempts={"receipt": 1, "storage": 1},
        content_status="ready",
        extraction_status="completed",
        graph_status="awaiting_review",
        entity_extraction_status="completed",
        entity_extraction_result={"candidate_facts": 1},
        entity_extraction_error=None,
        result={"document_id": "doc-1"},
        metadata={
            "workflow_stages": ["receipt", "storage"],
            "stage_status": {
                "storage": {
                    "status": "completed",
                    "attempt": 1,
                    "counters": {"chunks_stored": 2},
                    "updated_at": "2026-09-15T12:00:00",
                }
            },
        },
        terminal_result_available=lambda: True,
    )

    snapshot = ingestion_runtime.dashboard_ingestion_canonical_state_snapshot(state)

    assert snapshot["current_stage"] is None
    assert snapshot["content_status"] == "ready"
    assert snapshot["graph_status"] == "awaiting_review"
    assert snapshot["terminal_result"] == {"document_id": "doc-1"}
    assert snapshot["stages"][0]["status"] == "completed"
    assert snapshot["stages"][1]["counters"] == {"chunks_stored": 2}


@pytest.mark.asyncio
async def test_dashboard_ingestion_worker_semaphore_serializes_run_ingestion(
    tmp_path: Path,
) -> None:
    owner = "dashboard-runtime-owner"
    states = [
        WorkflowJobState(
            job_id=f"job-{idx}",
            tenant_id="tenant-runtime",
            workflow_name=ingestion_runtime.DASHBOARD_INGESTION_WORKFLOW_NAME,
            status="running",
            lease_owner=owner,
            lease_expires_at=datetime.now(UTC) + timedelta(seconds=30),
        )
        for idx in range(2)
    ]
    store = _MultiStore(states)
    concurrent = 0
    max_concurrent = 0

    async def run_ingestion(job_id: str, *_args: Any, **_kwargs: Any) -> None:
        nonlocal concurrent, max_concurrent
        concurrent += 1
        max_concurrent = max(max_concurrent, concurrent)
        await asyncio.sleep(0.02)
        store.states[job_id].status = "completed"
        concurrent -= 1

    async def persist_job(
        _tenant_id: str, _job: Any, *, expected_lease_owner: str | None = None
    ) -> None:
        assert expected_lease_owner == owner

    deps = ingestion_runtime.DashboardIngestionRuntimeDeps(
        app=SimpleNamespace(
            state=SimpleNamespace(
                dashboard_ingestion_workflow_store_factory=lambda _pool: store,
                dashboard_ingestion_heartbeat_interval_seconds=0.005,
                dashboard_ingestion_max_active_jobs=1,
            )
        ),
        logger=_Logger(),
        document_storage_dir=tmp_path,
        ingestion_jobs={},
        db_pool_getter=lambda: object(),
        run_ingestion=run_ingestion,
        content_pool_for_tenant=lambda pool, tenant_id: pool,
        row_get=lambda row, key, default=None: default,
        row_to_job=lambda row: row,
        persist_job=persist_job,
    )

    await asyncio.gather(
        *[
            ingestion_runtime.run_dashboard_ingestion_job_with_parent_lease(
                deps,
                state.job_id,
                tmp_path / f"{state.job_id}.txt",
                tenant_id=state.tenant_id,
                source_uri=None,
                lease_owner=owner,
                lease_ttl=timedelta(seconds=30),
            )
            for state in states
        ]
    )

    assert max_concurrent == 1


@pytest.mark.asyncio
async def test_dashboard_ingestion_global_advisory_lock_uses_pool_connection() -> None:
    calls: list[tuple[str, tuple[Any, ...]]] = []

    class Conn:
        async def execute(self, query: str, *args: Any) -> None:
            calls.append((query, args))

    class Pool:
        @asynccontextmanager
        async def acquire(self) -> AsyncIterator[Conn]:
            yield Conn()

    async with ingestion_runtime.dashboard_ingestion_global_advisory_lock(Pool()):
        calls.append(("inside", ()))

    assert calls[0][0].startswith("SELECT pg_advisory_lock")
    assert calls[1] == ("inside", ())
    assert calls[2][0].startswith("SELECT pg_advisory_unlock")


@pytest.mark.asyncio
async def test_recovery_file_path_prefers_accepted_metadata_over_client_relative_path(
    tmp_path: Path,
) -> None:
    data = b"durable bytes"
    durable = tmp_path / "stored.bin"
    durable.write_bytes(data)
    sha = __import__("hashlib").sha256(data).hexdigest()
    job = SimpleNamespace(
        job_id="job-parent",
        tenant_id="tenant-runtime",
        result={"relative_path": "client/only.txt"},
        metadata={
            "accepted_metadata": {
                "durable_file_path": str(durable),
                "relative_path": "client/only.txt",
                "file_sha256": sha,
            }
        },
        payload={"relative_path": "client/only.txt"},
    )
    child = WorkflowJobState(
        job_id=ingestion_runtime.dashboard_ingestion_canonical_job_id(job.job_id),
        tenant_id=job.tenant_id,
        workflow_name=ingestion_runtime.DASHBOARD_INGESTION_WORKFLOW_NAME,
    )
    deps = ingestion_runtime.DashboardIngestionRuntimeDeps(
        app=SimpleNamespace(state=SimpleNamespace()),
        logger=_Logger(),
        document_storage_dir=tmp_path,
        ingestion_jobs={},
        db_pool_getter=lambda: object(),
        run_ingestion=lambda *_args, **_kwargs: asyncio.sleep(0),
        content_pool_for_tenant=lambda pool, _tenant_id: pool,
        row_get=lambda row, key, default=None: row.get(key, default),
        row_to_job=lambda row: row,
        persist_job=lambda *_args, **_kwargs: asyncio.sleep(0),
    )

    assert (
        await ingestion_runtime.dashboard_ingestion_recovery_file_path(
            deps,
            job,
            _MultiStore([child]),  # type: ignore[arg-type]
        )
        == durable
    )


@pytest.mark.asyncio
async def test_recovery_file_path_never_uses_client_relative_path_as_storage(
    tmp_path: Path,
) -> None:
    client_named = tmp_path / "only.txt"
    client_named.write_bytes(b"should not be used")
    job = SimpleNamespace(
        job_id="job-parent",
        tenant_id="tenant-runtime",
        result={
            "relative_path": "client/only.txt",
            "file_sha256": __import__("hashlib").sha256(b"should not be used").hexdigest(),
        },
        metadata={},
        payload={},
    )
    child = WorkflowJobState(
        job_id=ingestion_runtime.dashboard_ingestion_canonical_job_id(job.job_id),
        tenant_id=job.tenant_id,
        workflow_name=ingestion_runtime.DASHBOARD_INGESTION_WORKFLOW_NAME,
    )
    deps = ingestion_runtime.DashboardIngestionRuntimeDeps(
        app=SimpleNamespace(state=SimpleNamespace()),
        logger=_Logger(),
        document_storage_dir=tmp_path,
        ingestion_jobs={},
        db_pool_getter=lambda: object(),
        run_ingestion=lambda *_args, **_kwargs: asyncio.sleep(0),
        content_pool_for_tenant=lambda pool, _tenant_id: pool,
        row_get=lambda row, key, default=None: row.get(key, default),
        row_to_job=lambda row: row,
        persist_job=lambda *_args, **_kwargs: asyncio.sleep(0),
    )

    assert (
        await ingestion_runtime.dashboard_ingestion_recovery_file_path(
            deps,
            job,
            _MultiStore([child]),  # type: ignore[arg-type]
        )
        is None
    )


@pytest.mark.asyncio
async def test_source_uri_prefers_accepted_metadata() -> None:
    job = SimpleNamespace(
        job_id="job-parent",
        tenant_id="tenant-runtime",
        result={"source_uri": "legacy://source"},
        metadata={"accepted_metadata": {"canonical_source_uri": "batch://canonical"}},
        payload={},
    )
    source = await ingestion_runtime.dashboard_ingestion_source_uri(job, Path("/tmp/file.txt"))
    assert source == "batch://canonical"


class _DocumentConn:
    def __init__(self, existing: set[tuple[str, str]], calls: list[tuple[str, str]]) -> None:
        self.existing = existing
        self.calls = calls

    async def fetchval(self, query: str, tenant_id: str, document_id: str) -> bool | None:
        assert "FROM rag_documents" in query
        self.calls.append((tenant_id, document_id))
        return True if (tenant_id, document_id) in self.existing else None


class _DocumentPool:
    def __init__(self, existing: set[tuple[str, str]], calls: list[tuple[str, str]]) -> None:
        self.existing = existing
        self.calls = calls

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[_DocumentConn]:
        yield _DocumentConn(self.existing, self.calls)


def _entity_extraction_deps(
    tmp_path: Path, *, existing: set[tuple[str, str]]
) -> tuple[ingestion_runtime.DashboardIngestionRuntimeDeps, list[tuple[str, str]]]:
    calls: list[tuple[str, str]] = []
    pool = _DocumentPool(existing, calls)
    deps = ingestion_runtime.DashboardIngestionRuntimeDeps(
        app=SimpleNamespace(state=SimpleNamespace()),
        logger=_Logger(),
        document_storage_dir=tmp_path,
        ingestion_jobs={},
        db_pool_getter=lambda: pool,
        run_ingestion=lambda *_args, **_kwargs: asyncio.sleep(0),
        content_pool_for_tenant=lambda selected_pool, _tenant_id: selected_pool,
        row_get=lambda row, key, default=None: row.get(key, default),
        row_to_job=lambda row: row,
        persist_job=lambda *_args, **_kwargs: asyncio.sleep(0),
    )
    return deps, calls


@pytest.mark.asyncio
async def test_entity_extraction_recovery_returns_sentinel_for_existing_tenant_document(
    tmp_path: Path,
) -> None:
    document_id = "11111111-1111-4111-8111-111111111111"
    chunk_id = "22222222-2222-4222-8222-222222222222"
    deps, calls = _entity_extraction_deps(tmp_path, existing={("tenant-runtime", document_id)})
    job = SimpleNamespace(
        job_id="job-graph-repair",
        tenant_id="tenant-runtime",
        result={},
        metadata={
            "accepted_metadata": {
                "operation": "entity_extraction",
                "document_id": document_id,
                "chunk_ids": [chunk_id],
                "relative_path": "must/not/be/used.txt",
            }
        },
        payload={},
    )
    child = WorkflowJobState(
        job_id=ingestion_runtime.dashboard_ingestion_canonical_job_id(job.job_id),
        tenant_id=job.tenant_id,
        workflow_name=ingestion_runtime.DASHBOARD_INGESTION_WORKFLOW_NAME,
    )

    path = await ingestion_runtime.dashboard_ingestion_recovery_file_path(
        deps,
        job,
        _MultiStore([child]),  # type: ignore[arg-type]
    )

    assert path == tmp_path / "__entity_extraction__"
    assert calls == [("tenant-runtime", document_id)]


@pytest.mark.asyncio
async def test_entity_extraction_recovery_rejects_missing_or_invalid_document(
    tmp_path: Path,
) -> None:
    missing_document_id = "33333333-3333-4333-8333-333333333333"
    deps, calls = _entity_extraction_deps(tmp_path, existing=set())
    child = WorkflowJobState(
        job_id=ingestion_runtime.dashboard_ingestion_canonical_job_id("job-graph-repair"),
        tenant_id="tenant-runtime",
        workflow_name=ingestion_runtime.DASHBOARD_INGESTION_WORKFLOW_NAME,
    )
    missing_job = SimpleNamespace(
        job_id="job-graph-repair",
        tenant_id="tenant-runtime",
        result={},
        metadata={
            "accepted_metadata": {
                "operation": "entity_extraction",
                "document_id": missing_document_id,
            }
        },
        payload={},
    )
    invalid_job = SimpleNamespace(
        job_id="job-graph-repair",
        tenant_id="tenant-runtime",
        result={},
        metadata={"accepted_metadata": {"operation": "entity_extraction", "document_id": "bad"}},
        payload={},
    )
    invalid_chunk_job = SimpleNamespace(
        job_id="job-graph-repair",
        tenant_id="tenant-runtime",
        result={},
        metadata={
            "accepted_metadata": {
                "operation": "entity_extraction",
                "document_id": missing_document_id,
                "chunk_ids": ["bad"],
            }
        },
        payload={},
    )

    assert (
        await ingestion_runtime.dashboard_ingestion_recovery_file_path(
            deps,
            missing_job,
            _MultiStore([child]),  # type: ignore[arg-type]
        )
        is None
    )
    assert calls == [("tenant-runtime", missing_document_id)]
    assert (
        await ingestion_runtime.dashboard_ingestion_recovery_file_path(
            deps,
            invalid_job,
            _MultiStore([child]),  # type: ignore[arg-type]
        )
        is None
    )
    assert (
        await ingestion_runtime.dashboard_ingestion_recovery_file_path(
            deps,
            invalid_chunk_job,
            _MultiStore([child]),  # type: ignore[arg-type]
        )
        is None
    )
    assert calls == [("tenant-runtime", missing_document_id)]


@pytest.mark.asyncio
async def test_entity_extraction_source_uri_uses_document_identifier() -> None:
    document_id = "44444444-4444-4444-8444-444444444444"
    job = SimpleNamespace(
        job_id="job-graph-repair",
        tenant_id="tenant-runtime",
        result={"source_uri": "legacy://wrong"},
        metadata={
            "accepted_metadata": {
                "operation": "entity_extraction",
                "document_id": document_id,
            }
        },
        payload={},
    )

    assert (
        await ingestion_runtime.dashboard_ingestion_source_uri(
            job, Path("/tmp/__entity_extraction__")
        )
        == f"thr:document:{document_id}"
    )

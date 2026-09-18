# ruff: noqa: E402

"""Tests for durable workflow job contracts and local DB runner."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any, cast
from uuid import UUID

import pytest

pytestmark = pytest.mark.slow

from triple_hybrid_rag.core.entity_extractor import GraphExtractionResult
from triple_hybrid_rag.tenant import TenantScopedPool
from triple_hybrid_rag.types import ChildChunk
from triple_hybrid_rag.workflows import (
    COLD_PATH_JOB_STEPS,
    AsyncDBWorkflowJobStore,
    LocalDBWorkflowRunner,
    TemporalWorkflowAdapter,
    WorkflowDefinition,
    WorkflowJobState,
    WorkflowJobStore,
    WorkflowStep,
    default_cold_path_workflow_definition,
)


def _load_dashboard_main() -> ModuleType:
    if "python_multipart" not in sys.modules:
        fake_python_multipart = ModuleType("python_multipart")
        cast(Any, fake_python_multipart).__version__ = "0.0.13"
        sys.modules["python_multipart"] = fake_python_multipart
    module_path = Path(__file__).resolve().parents[1] / "dashboard" / "backend" / "main.py"
    spec = importlib.util.spec_from_file_location("dashboard_backend_task4_under_test", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


dashboard_main = _load_dashboard_main()
IngestionJob = cast(Any, dashboard_main).IngestionJob
IngestionStage = cast(Any, dashboard_main).IngestionStage
_list_dashboard_ingestion_jobs = cast(Any, dashboard_main)._list_dashboard_ingestion_jobs
_load_dashboard_ingestion_job = cast(Any, dashboard_main)._load_dashboard_ingestion_job
_persist_dashboard_ingestion_job = cast(Any, dashboard_main)._persist_dashboard_ingestion_job
_ensure_dashboard_schema = cast(Any, dashboard_main)._ensure_dashboard_schema
_ensure_default_eval_gates = cast(Any, dashboard_main)._ensure_default_eval_gates
_latest_provider_readiness_snapshot = cast(Any, dashboard_main)._latest_provider_readiness_snapshot
_list_eval_gates = cast(Any, dashboard_main)._list_eval_gates
_load_runtime_config_overrides = cast(Any, dashboard_main)._load_runtime_config_overrides
_persist_provider_readiness_snapshot = cast(
    Any, dashboard_main
)._persist_provider_readiness_snapshot
_persist_runtime_config_overrides = cast(Any, dashboard_main)._persist_runtime_config_overrides
_run_entity_extraction = cast(Any, dashboard_main)._run_entity_extraction


class FakeWorkflowConn:
    """Fake async DB connection for workflow job rows."""

    def __init__(self) -> None:
        self.rows: dict[str, dict[str, Any]] = {}
        self.execute_calls: list[tuple[Any, ...]] = []

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        normalized = " ".join(query.lower().split())
        if normalized.startswith("update rag_workflow_jobs"):
            tenant_id, job_id, lease_owner = map(str, args[:3])
            row = self.rows.get(job_id)
            if row is None or row["tenant_id"] != tenant_id:
                return None
            now = datetime.now(UTC)
            if "set lease_owner = $3" in normalized:
                expires_at = row.get("lease_expires_at")
                active_foreign = (
                    row.get("lease_owner") not in {None, lease_owner}
                    and expires_at is not None
                    and expires_at > now
                )
                dashboard_processing_clause = (
                    "workflow_name = 'dashboard_ingestion' and status = 'processing'" in normalized
                )
                status_claimable = row["status"] in {"pending", "running", "failed"} or (
                    dashboard_processing_clause
                    and row.get("workflow_name") == "dashboard_ingestion"
                    and row["status"] == "processing"
                )
                if active_foreign or not status_claimable:
                    return None
                row["lease_owner"] = lease_owner
                row["lease_expires_at"] = now + cast(timedelta, args[3])
            elif "set lease_expires_at" in normalized:
                expires_at = row.get("lease_expires_at")
                if row.get("lease_owner") != lease_owner or expires_at is None or expires_at <= now:
                    return None
                row["lease_expires_at"] = now + cast(timedelta, args[3])
            elif "set lease_owner = null" in normalized:
                if row.get("lease_owner") not in {None, lease_owner}:
                    return None
                row["lease_owner"] = None
                row["lease_expires_at"] = None
            row["last_heartbeat_at"] = now
            row["checkpoint_version"] = int(row.get("checkpoint_version") or 0) + 1
            return dict(row)
        if normalized.startswith("insert into rag_workflow_jobs") and "returning" in normalized:
            tenant_id, workflow_name, idempotency_key = map(str, (args[1], args[2], args[11]))
            if (
                "on conflict (tenant_id, workflow_name, idempotency_key)" in normalized
                and idempotency_key
            ):
                for row in self.rows.values():
                    if (
                        row["tenant_id"] == tenant_id
                        and row["workflow_name"] == workflow_name
                        and row.get("idempotency_key") == idempotency_key
                    ):
                        return None
            existing = self.rows.get(str(args[0]))
            if existing is not None and "on conflict (tenant_id, job_id)" in normalized:
                incoming_owner = args[12] if len(args) > 12 else None
                existing_owner = existing.get("lease_owner")
                expires_at = existing.get("lease_expires_at")
                now = datetime.now(UTC)
                incoming_unowned_allowed = incoming_owner is None and (
                    existing_owner is None or (expires_at is not None and expires_at <= now)
                )
                incoming_owned_allowed = (
                    incoming_owner is not None
                    and existing_owner == incoming_owner
                    and expires_at is not None
                    and expires_at > now
                )
                if not (incoming_unowned_allowed or incoming_owned_allowed):
                    return None
            await self.execute(query, *args)
            return dict(self.rows[str(args[0])])
        if (
            "idempotency_key = $3" in normalized
            and "metadata->>'idempotency_key'" not in normalized
        ):
            tenant_id, workflow_name, idempotency_key = map(str, args[:3])
            for row in reversed(list(self.rows.values())):
                if (
                    row["tenant_id"] == tenant_id
                    and row["workflow_name"] == workflow_name
                    and row.get("idempotency_key") == idempotency_key
                ):
                    return dict(row)
            return None
        if "metadata->>'idempotency_key'" in normalized:
            rows = await self.fetch(query, *args)
            return dict(rows[0]) if rows else None
        if "where tenant_id = $1 and job_id = $2" in normalized:
            tenant_id, job_id = map(str, args[:2])
            row = self.rows.get(job_id)
            if row is None or row["tenant_id"] != tenant_id:
                return None
            return dict(row)
        row = self.rows.get(str(args[0]))
        return dict(row) if row is not None else None

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        normalized = " ".join(query.lower().split())
        if "metadata->>'idempotency_key'" not in normalized:
            return []
        tenant_id, workflow_name, idempotency_key = map(str, args[:3])
        matches = []
        for row in reversed(list(self.rows.values())):
            metadata = row.get("metadata")
            if (
                isinstance(metadata, str)
                and f'"idempotency_key":"{idempotency_key}"' not in metadata
            ):
                continue
            if (
                row["tenant_id"] == tenant_id
                and row["workflow_name"] == workflow_name
                and row.get("idempotency_key") is None
            ):
                matches.append(dict(row))
        return matches[:2]

    async def execute(self, _query: str, *args: Any) -> None:
        self.execute_calls.append(args)
        self.rows[str(args[0])] = {
            "job_id": args[0],
            "tenant_id": args[1],
            "workflow_name": args[2],
            "status": args[3],
            "active_step": args[4],
            "completed_steps": args[5],
            "payload": args[6],
            "metadata": args[7],
            "attempts": args[8],
            "error": args[9],
            "max_attempts": args[10],
            "idempotency_key": args[11] if len(args) > 11 else None,
            "lease_owner": args[12] if len(args) > 12 else None,
            "lease_expires_at": args[13] if len(args) > 13 else None,
            "last_heartbeat_at": args[14] if len(args) > 14 else None,
            "checkpoint_version": int(args[15]) if len(args) > 15 else 0,
        }


class FakeDashboardJobConn:
    """Fake async DB connection for dashboard ingestion job rows."""

    def __init__(self) -> None:
        self.rows: dict[str, dict[str, Any]] = {}

    async def execute(self, _query: str, *args: Any) -> None:
        self.rows[str(args[0])] = {
            "job_id": args[0],
            "tenant_id": args[1],
            "workflow_name": args[2],
            "status": args[3],
            "active_step": args[4],
            "completed_steps": args[5],
            "payload": args[6],
            "metadata": args[7],
            "error": args[8],
            "created_at": "2026-04-30T12:00:00",
            "updated_at": "2026-04-30T12:01:00",
        }

    async def fetchrow(
        self, _query: str, tenant_id: str, job_id: str, workflow_name: str
    ) -> dict[str, Any] | None:
        row = self.rows.get(job_id)
        if row and row["tenant_id"] == tenant_id and row["workflow_name"] == workflow_name:
            return dict(row)
        return None

    async def fetch(self, _query: str, tenant_id: str, workflow_name: str) -> list[dict[str, Any]]:
        return [
            dict(row)
            for row in self.rows.values()
            if row["tenant_id"] == tenant_id and row["workflow_name"] == workflow_name
        ]


class FakeDashboardJobPool:
    """Fake async pool for dashboard ingestion job persistence."""

    def __init__(self) -> None:
        self.conn = FakeDashboardJobConn()

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[FakeDashboardJobConn]:
        yield self.conn


class FakeEntityStore:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args = args
        self.kwargs = kwargs

    async def store(
        self,
        result: GraphExtractionResult,
        chunks: list[ChildChunk],
        tenant_id: str,
        document_id: Any,
    ) -> dict[str, int]:
        return {
            "entities": len(result.entities),
            "mentions": len(result.entities),
            "relations": len(result.relations),
            "candidate_facts": len(result.relations),
        }

    async def close(self) -> None:
        return None


class FakeTask4DurableConn:
    """Fake async connection for Task 4 dashboard durable state."""

    def __init__(self) -> None:
        self.execute_sql: list[str] = []
        self.readiness_rows: list[dict[str, Any]] = []
        self.config_rows: dict[tuple[str, str], dict[str, Any]] = {}
        self.eval_gate_rows: dict[tuple[str, str], dict[str, Any]] = {}

    async def execute(self, query: str, *args: Any) -> None:
        self.execute_sql.append(query)
        normalized = " ".join(query.lower().split())
        if "insert into rag_provider_readiness_snapshots" in normalized:
            self.readiness_rows.append(
                {
                    "snapshot_id": args[0],
                    "tenant_id": args[1],
                    "provider_kind": args[2],
                    "provider_name": args[3],
                    "collection": args[4],
                    "ready": args[5],
                    "status": args[6],
                    "endpoint_url": args[7],
                    "payload": args[8],
                    "metadata": args[9],
                    "created_at": "2026-04-30T12:02:00",
                }
            )
        elif "insert into rag_runtime_config_overrides" in normalized:
            self.config_rows[(str(args[0]), str(args[1]))] = {
                "tenant_id": args[0],
                "config_key": args[1],
                "value_json": args[2],
                "metadata": args[3],
            }
        elif "insert into rag_eval_gates" in normalized:
            self.eval_gate_rows.setdefault(
                (str(args[1]), str(args[2])),
                {
                    "gate_id": args[0],
                    "tenant_id": args[1],
                    "name": args[2],
                    "status": args[3],
                    "required_for": args[4],
                    "latest_run_id": None,
                    "metrics": "{}",
                    "metadata": "{}",
                    "updated_at": "2026-04-30T12:03:00",
                },
            )

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        normalized = " ".join(query.lower().split())
        if "from rag_runtime_config_overrides" in normalized:
            tenant_id = str(args[0])
            return [
                dict(row)
                for (row_tenant_id, _key), row in self.config_rows.items()
                if row_tenant_id == tenant_id
            ]
        if "from rag_eval_gates" in normalized:
            tenant_id = str(args[0])
            return [
                dict(row)
                for (row_tenant_id, _name), row in self.eval_gate_rows.items()
                if row_tenant_id == tenant_id
            ]
        return []

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        normalized = " ".join(query.lower().split())
        if "from rag_provider_readiness_snapshots" in normalized:
            tenant_id, provider_kind, provider_name = map(str, args[:3])
            for row in reversed(self.readiness_rows):
                if (
                    row["tenant_id"] == tenant_id
                    and row["provider_kind"] == provider_kind
                    and row["provider_name"] == provider_name
                ):
                    return dict(row)
        return None


class FakeTask4DurablePool:
    """Fake async pool for Task 4 durable state helpers."""

    def __init__(self, conn: FakeTask4DurableConn | None = None) -> None:
        self.conn = conn or FakeTask4DurableConn()

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[FakeTask4DurableConn]:
        yield self.conn


class FakeWorkflowPool:
    """Fake async pool with an asyncpg-like acquire context."""

    def __init__(self) -> None:
        self.conn = FakeWorkflowConn()

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[FakeWorkflowConn]:
        yield self.conn


class InMemoryWorkflowJobStore(WorkflowJobStore):
    def __init__(self) -> None:
        self.rows: dict[str, WorkflowJobState] = {}

    async def get(
        self,
        job_id: str,
        *,
        tenant_id: str | None = None,
    ) -> WorkflowJobState | None:
        state = self.rows.get(job_id)
        if state is None:
            return None
        if tenant_id is not None and state.tenant_id != tenant_id:
            return None
        return _copy_state(state)

    async def save(self, state: WorkflowJobState) -> None:
        self.rows[state.job_id] = _copy_state(state)

    async def find_by_idempotency_key(
        self,
        *,
        tenant_id: str,
        workflow_name: str,
        idempotency_key: str,
    ) -> WorkflowJobState | None:
        for state in self.rows.values():
            if (
                state.tenant_id == tenant_id
                and state.workflow_name == workflow_name
                and state.metadata.get("idempotency_key") == idempotency_key
            ):
                return _copy_state(state)
        return None


class FakeTemporalStatus:
    def __init__(self, name: str) -> None:
        self.name = name


class FakeTemporalDescription:
    def __init__(self, status: str) -> None:
        self.status = FakeTemporalStatus(status)


class FakeTemporalHandle:
    def __init__(self, workflow_id: str, run_id: str, client: FakeTemporalClient) -> None:
        self.workflow_id = workflow_id
        self.run_id = run_id
        self.client = client

    async def describe(self) -> FakeTemporalDescription:
        return FakeTemporalDescription(
            self.client.status_by_workflow_id.get(self.workflow_id, "RUNNING")
        )

    async def cancel(self) -> None:
        self.client.cancelled.append(self.workflow_id)
        self.client.status_by_workflow_id[self.workflow_id] = "CANCELED"


class FakeTemporalClient:
    def __init__(self) -> None:
        self.started: list[dict[str, Any]] = []
        self.cancelled: list[str] = []
        self.status_by_workflow_id: dict[str, str] = {}

    async def start_workflow(
        self, workflow_name: Any, payload: dict[str, Any], **kwargs: Any
    ) -> Any:
        workflow_id = str(kwargs["id"])
        run_id = f"run-{len(self.started) + 1}"
        self.started.append({"workflow_name": workflow_name, "payload": payload, "kwargs": kwargs})
        self.status_by_workflow_id[workflow_id] = "RUNNING"
        return FakeTemporalHandle(workflow_id, run_id, self)

    def get_workflow_handle(self, workflow_id: str) -> FakeTemporalHandle:
        return FakeTemporalHandle(workflow_id, "existing-run", self)


def _copy_state(state: WorkflowJobState | None) -> WorkflowJobState:
    if state is None:
        raise ValueError("state is required")
    return WorkflowJobState(
        job_id=state.job_id,
        tenant_id=state.tenant_id,
        workflow_name=state.workflow_name,
        payload=dict(state.payload),
        metadata=dict(state.metadata),
        status=state.status,
        active_step=state.active_step,
        completed_steps=list(state.completed_steps),
        attempts=dict(state.attempts),
        error=state.error,
        max_attempts=state.max_attempts,
        lease_owner=state.lease_owner,
        lease_expires_at=state.lease_expires_at,
        last_heartbeat_at=state.last_heartbeat_at,
        checkpoint_version=state.checkpoint_version,
    )


@pytest.mark.asyncio
async def test_workflow_job_store_rejects_save_after_same_owner_lease_expired() -> None:
    pool = FakeWorkflowPool()
    store = AsyncDBWorkflowJobStore(pool)
    expired_at = datetime.now(UTC) - timedelta(seconds=5)
    original = WorkflowJobState(
        job_id="expired-same-owner-save-job",
        tenant_id="tenant-a",
        workflow_name="doc_ingest",
        status="running",
        active_step="parse",
        lease_owner="worker-a",
        lease_expires_at=expired_at,
        last_heartbeat_at=expired_at,
    )
    await store.save(original)
    before = dict(pool.conn.rows[original.job_id])

    stale = WorkflowJobState(
        job_id=original.job_id,
        tenant_id=original.tenant_id,
        workflow_name=original.workflow_name,
        status="completed",
        completed_steps=["parse"],
        lease_owner="worker-a",
        lease_expires_at=expired_at,
        last_heartbeat_at=expired_at,
    )

    with pytest.raises(RuntimeError, match="lease was lost"):
        await store.save(stale)

    assert pool.conn.rows[original.job_id] == before


@pytest.mark.asyncio
async def test_workflow_job_store_rejects_renew_after_same_owner_lease_expired() -> None:
    pool = FakeWorkflowPool()
    store = AsyncDBWorkflowJobStore(pool)
    expired_at = datetime.now(UTC) - timedelta(seconds=5)
    state = WorkflowJobState(
        job_id="expired-same-owner-renew-job",
        tenant_id="tenant-a",
        workflow_name="doc_ingest",
        status="running",
        active_step="parse",
        lease_owner="worker-a",
        lease_expires_at=expired_at,
        last_heartbeat_at=expired_at,
    )
    await store.save(state)
    before = dict(pool.conn.rows[state.job_id])

    with pytest.raises(RuntimeError, match="lease was lost"):
        await store.renew_lease(
            state,
            lease_owner="worker-a",
            lease_ttl=timedelta(seconds=30),
        )

    assert pool.conn.rows[state.job_id] == before


@pytest.mark.asyncio
async def test_workflow_job_store_allows_save_and_renew_with_same_owner_current_lease() -> None:
    pool = FakeWorkflowPool()
    store = AsyncDBWorkflowJobStore(pool)
    current_expiry = datetime.now(UTC) + timedelta(seconds=30)
    state = WorkflowJobState(
        job_id="current-same-owner-save-job",
        tenant_id="tenant-a",
        workflow_name="doc_ingest",
        status="running",
        active_step="parse",
        lease_owner="worker-a",
        lease_expires_at=current_expiry,
        last_heartbeat_at=datetime.now(UTC),
    )
    await store.save(state)

    renewed = await store.renew_lease(
        state,
        lease_owner="worker-a",
        lease_ttl=timedelta(seconds=30),
    )
    state.lease_expires_at = renewed.lease_expires_at
    state.last_heartbeat_at = renewed.last_heartbeat_at
    state.checkpoint_version = renewed.checkpoint_version
    state.status = "completed"
    state.active_step = None
    state.completed_steps = ["parse"]
    await store.save(state)

    row = pool.conn.rows[state.job_id]
    assert row["status"] == "completed"
    assert row["lease_owner"] == "worker-a"


@pytest.mark.asyncio
async def test_workflow_claim_lease_accepts_only_dashboard_processing_legacy_status() -> None:
    store = InMemoryWorkflowJobStore()
    now = datetime.now(UTC)
    dashboard_state = WorkflowJobState(
        job_id="dashboard-processing",
        tenant_id="tenant-a",
        workflow_name="dashboard_ingestion",
        status="processing",
        lease_owner="dead-worker",
        lease_expires_at=now - timedelta(seconds=5),
    )
    await store.save(dashboard_state)

    claimed = await store.claim_lease(
        dashboard_state,
        lease_owner="recovery-worker",
        lease_ttl=timedelta(seconds=30),
    )

    assert claimed is not None
    assert claimed.status == "processing"
    assert claimed.lease_owner == "recovery-worker"
    assert claimed.checkpoint_version == 1

    rejected_statuses = [
        ("other-processing", "doc_ingest", "processing"),
        ("dashboard-completed", "dashboard_ingestion", "completed"),
        ("dashboard-cancelled", "dashboard_ingestion", "cancelled"),
    ]
    for job_id, workflow_name, status in rejected_statuses:
        state = WorkflowJobState(
            job_id=job_id,
            tenant_id="tenant-a",
            workflow_name=workflow_name,
            status=status,
            lease_owner="dead-worker",
            lease_expires_at=now - timedelta(seconds=5),
        )
        await store.save(state)
        assert (
            await store.claim_lease(
                state,
                lease_owner="recovery-worker",
                lease_ttl=timedelta(seconds=30),
            )
            is None
        )


@pytest.mark.asyncio
async def test_asyncdb_claim_lease_accepts_only_dashboard_processing_legacy_status() -> None:
    pool = FakeWorkflowPool()
    store = AsyncDBWorkflowJobStore(pool)
    expired_at = datetime.now(UTC) - timedelta(seconds=5)
    dashboard_state = WorkflowJobState(
        job_id="dashboard-processing-db",
        tenant_id="tenant-a",
        workflow_name="dashboard_ingestion",
        status="processing",
        lease_owner="dead-worker",
        lease_expires_at=expired_at,
    )
    await store.save(dashboard_state)

    claimed = await store.claim_lease(
        dashboard_state,
        lease_owner="recovery-worker",
        lease_ttl=timedelta(seconds=30),
    )

    assert claimed is not None
    assert claimed.workflow_name == "dashboard_ingestion"
    assert claimed.status == "processing"
    assert claimed.lease_owner == "recovery-worker"

    other_state = WorkflowJobState(
        job_id="other-processing-db",
        tenant_id="tenant-a",
        workflow_name="doc_ingest",
        status="processing",
        lease_owner="dead-worker",
        lease_expires_at=expired_at,
    )
    await store.save(other_state)

    assert (
        await store.claim_lease(
            other_state,
            lease_owner="recovery-worker",
            lease_ttl=timedelta(seconds=30),
        )
        is None
    )

    completed_state = WorkflowJobState(
        job_id="dashboard-completed-db",
        tenant_id="tenant-a",
        workflow_name="dashboard_ingestion",
        status="completed",
        lease_owner="dead-worker",
        lease_expires_at=expired_at,
    )
    await store.save(completed_state)

    assert (
        await store.claim_lease(
            completed_state,
            lease_owner="recovery-worker",
            lease_ttl=timedelta(seconds=30),
        )
        is None
    )


@pytest.mark.asyncio
async def test_workflow_store_serializes_datetime_json_payloads() -> None:
    """Workflow JSONB persistence accepts ingestion stats with datetimes."""

    pool = FakeWorkflowPool()
    store = AsyncDBWorkflowJobStore(pool)
    started_at = datetime(2026, 5, 7, 12, 0, tzinfo=UTC)
    completed_at = datetime(2026, 5, 7, 12, 1, tzinfo=UTC)

    await store.save(
        WorkflowJobState(
            job_id="datetime-job",
            tenant_id="tenant-a",
            workflow_name="canonical_ingestion",
            completed_steps=["storage"],
            payload={"source_uri": "doc.txt", "created_at": started_at},
            metadata={"result": {"stats": {"start_time": started_at, "end_time": completed_at}}},
            attempts={"storage": 1},
        )
    )

    row = pool.conn.rows["datetime-job"]
    assert json.loads(row["payload"])["created_at"] == "2026-05-07T12:00:00+00:00"
    assert json.loads(row["metadata"])["result"]["stats"] == {
        "start_time": "2026-05-07T12:00:00+00:00",
        "end_time": "2026-05-07T12:01:00+00:00",
    }


@pytest.mark.asyncio
async def test_job_resume_after_mid_ingestion_crash() -> None:
    """A crashed job resumes at the failed step without duplicating prior outputs."""

    pool = FakeWorkflowPool()
    store = AsyncDBWorkflowJobStore(pool)
    workflow_steps: tuple[str, ...] = ("parse", "ocr", "chunk", "embed", "store")
    definition = WorkflowDefinition(
        name="ingestion-test",
        steps=tuple(WorkflowStep(name=step) for step in workflow_steps),
    )
    runner = LocalDBWorkflowRunner(job_store=store, definitions=[definition])
    calls: dict[str, int] = dict.fromkeys(workflow_steps, 0)
    artifacts = {"chunks": list[str](), "embeddings": list[str](), "evidence": list[str]()}
    fail_embed = True

    async def handler(state: WorkflowJobState, step: str) -> dict[str, Any]:
        nonlocal fail_embed
        _ = state
        calls[step] += 1
        if step == "chunk":
            artifacts["chunks"].append("chunk-1")
        if step == "embed":
            if fail_embed:
                raise RuntimeError("simulated worker crash during embed")
            artifacts["embeddings"].append("embedding-1")
        if step == "store":
            artifacts["evidence"].append("evidence-1")
        return {"calls": calls[step]}

    handlers = dict.fromkeys(calls, handler)

    failed = await runner.run_workflow(
        "ingestion-test",
        {"source_uri": "doc.md"},
        tenant_id="tenant-a",
        job_id="workflow-crash-job",
        handlers=handlers,
    )

    assert not failed.success
    assert failed.error == "simulated worker crash during embed"
    assert failed.state.completed_steps == ["parse", "ocr", "chunk"]
    assert failed.state.active_step == "embed"
    assert failed.state.attempts == {"parse": 1, "ocr": 1, "chunk": 1, "embed": 1}
    assert artifacts == {"chunks": ["chunk-1"], "embeddings": [], "evidence": []}

    fail_embed = False
    resumed_runner = LocalDBWorkflowRunner(job_store=store, definitions=[definition])
    resumed_calls: dict[str, int] = dict.fromkeys(workflow_steps, 0)

    async def resumed_handler(state: WorkflowJobState, step: str) -> dict[str, Any]:
        _ = state
        resumed_calls[step] += 1
        if step == "chunk":
            artifacts["chunks"].append("chunk-1")
        if step == "embed":
            artifacts["embeddings"].append("embedding-1")
        if step == "store":
            artifacts["evidence"].append("evidence-1")
        return {"resumed_calls": resumed_calls[step]}

    resumed = await resumed_runner.run_workflow(
        "ingestion-test",
        {"source_uri": "doc.md"},
        tenant_id="tenant-a",
        job_id="workflow-crash-job",
        handlers=dict.fromkeys(resumed_calls, resumed_handler),
    )

    assert resumed.success
    assert resumed.state.completed_steps == ["parse", "ocr", "chunk", "embed", "store"]
    assert resumed.state.attempts == {
        "parse": 1,
        "ocr": 1,
        "chunk": 1,
        "embed": 2,
        "store": 1,
    }
    assert calls == {"parse": 1, "ocr": 1, "chunk": 1, "embed": 1, "store": 0}
    assert resumed_calls == {"parse": 0, "ocr": 0, "chunk": 0, "embed": 1, "store": 1}
    assert artifacts == {
        "chunks": ["chunk-1"],
        "embeddings": ["embedding-1"],
        "evidence": ["evidence-1"],
    }


@pytest.mark.asyncio
async def test_failed_step_persists_retry_state() -> None:
    """Failure state includes active step, error, and durable attempts."""

    pool = FakeWorkflowPool()
    runner = LocalDBWorkflowRunner(
        job_store=AsyncDBWorkflowJobStore(pool),
        definitions=[WorkflowDefinition(name="retry-test", steps=(WorkflowStep("repair"),))],
    )

    async def fail_handler(_state: WorkflowJobState, _step: str) -> None:
        raise RuntimeError("repair unavailable")

    result = await runner.run_workflow(
        "retry-test",
        {"document_id": "doc-1"},
        tenant_id="tenant-a",
        job_id="retry-job",
        handlers={"repair": fail_handler},
    )
    persisted = await runner.job_store.get("retry-job")

    assert not result.success
    assert persisted is not None
    assert persisted.status == "failed"
    assert persisted.active_step == "repair"
    assert persisted.error == "repair unavailable"
    assert persisted.attempts == {"repair": 1}
    assert persisted.payload == {"document_id": "doc-1"}


@pytest.mark.asyncio
async def test_local_runner_default_without_temporal() -> None:
    """The local runner executes without importing Temporal or requiring a service."""

    sys.modules.pop("temporalio", None)
    pool = FakeWorkflowPool()
    runner = LocalDBWorkflowRunner(job_store=AsyncDBWorkflowJobStore(pool))

    result = await runner.run_workflow(
        "cold_path",
        {"document_id": "doc-1"},
        tenant_id="tenant-a",
        job_id="local-default-job",
    )

    assert result.success
    assert result.state.completed_steps == list(COLD_PATH_JOB_STEPS)
    assert "temporalio" not in sys.modules


@pytest.mark.asyncio
async def test_temporal_adapter_is_not_required_by_default() -> None:
    """Temporal is only a scaffold and is not used by the local default runner."""

    adapter = TemporalWorkflowAdapter()
    with pytest.raises(RuntimeError, match="durable job store"):
        await adapter.run_workflow("cold_path", {}, tenant_id="tenant-a")


@pytest.mark.asyncio
async def test_temporal_submit_stores_durable_job_before_starting_workflow() -> None:
    """Temporal submission uses the durable job id as the Temporal workflow id."""

    store = InMemoryWorkflowJobStore()
    client = FakeTemporalClient()
    adapter = TemporalWorkflowAdapter(
        job_store=store,
        client=client,
        address="temporal.example.test:7233",
        namespace="rag-tests",
        task_queue="rag-workflows",
    )

    state = await adapter.submit_workflow(
        "cold_path",
        {"document_id": "doc-1"},
        tenant_id="tenant-a",
        job_id="temporal-job-1",
        idempotency_key="idem-1",
    )

    assert state.job_id == "temporal-job-1"
    assert state.status == "running"
    assert state.metadata["idempotency_key"] == "idem-1"
    assert state.metadata["temporal"] == {
        "namespace": "rag-tests",
        "task_queue": "rag-workflows",
        "workflow_id": "temporal-job-1",
        "workflow_name": "cold_path",
        "run_id": "run-1",
    }
    assert len(client.started) == 1
    start = client.started[0]
    assert getattr(start["workflow_name"], "__name__", start["workflow_name"]) in {
        "cold_path",
        "run",
    }
    assert start["payload"]["workflow_name"] == "cold_path"
    assert start["payload"]["payload"] == {"document_id": "doc-1"}
    assert start["kwargs"]["id"] == "temporal-job-1"
    assert start["kwargs"]["task_queue"] == "rag-workflows"
    assert start["kwargs"]["memo"]["job_id"] == "temporal-job-1"


@pytest.mark.asyncio
async def test_temporal_submit_is_idempotent_by_key() -> None:
    """Submitting the same idempotency key returns the durable job without a new run."""

    store = InMemoryWorkflowJobStore()
    client = FakeTemporalClient()
    adapter = TemporalWorkflowAdapter(job_store=store, client=client, address="temporal:7233")

    first = await adapter.submit_workflow(
        "cold_path",
        {"document_id": "doc-1"},
        tenant_id="tenant-a",
        job_id="temporal-job-1",
        idempotency_key="idem-1",
    )
    second = await adapter.submit_workflow(
        "cold_path",
        {"document_id": "doc-1"},
        tenant_id="tenant-a",
        job_id="temporal-job-2",
        idempotency_key="idem-1",
    )

    assert second.job_id == first.job_id == "temporal-job-1"
    assert len(client.started) == 1


@pytest.mark.asyncio
async def test_temporal_status_cancel_and_retry_update_durable_job() -> None:
    """Status, cancel, and retry operations stay mapped to the durable job row."""

    store = InMemoryWorkflowJobStore()
    client = FakeTemporalClient()
    adapter = TemporalWorkflowAdapter(job_store=store, client=client, address="temporal:7233")
    state = await adapter.submit_workflow(
        "cold_path",
        {"document_id": "doc-1"},
        tenant_id="tenant-a",
        job_id="temporal-job-1",
    )

    client.status_by_workflow_id[state.job_id] = "COMPLETED"
    completed = await adapter.get_status(state.job_id)
    assert completed is not None
    assert completed.status == "completed"

    cancelled = await adapter.cancel_workflow(state.job_id, reason="user requested")
    assert cancelled.status == "cancelled"
    assert cancelled.error == "user requested"
    assert client.cancelled == [state.job_id]

    retried = await adapter.retry_workflow(state.job_id)
    assert retried.status == "running"
    assert retried.metadata["retry_count"] == 1
    assert retried.metadata["temporal"]["retry_count"] == 1
    assert len(client.started) == 2
    assert client.started[1]["kwargs"]["id"] == state.job_id


def test_temporal_provider_factory_requires_durable_pool_and_accepts_injected_client() -> None:
    """Runtime registry exposes Temporal without making it the default workflow provider."""

    from triple_hybrid_rag.config import RAGConfig
    from triple_hybrid_rag.providers import (
        FACTORY_WORKFLOW,
        build_default_provider_registry,
        create_workflow_provider,
    )

    registry = build_default_provider_registry()
    assert "temporal" in registry.allowed_values(FACTORY_WORKFLOW)
    assert RAGConfig().rag_workflow_provider == "db"

    provider = create_workflow_provider(
        provider_name="temporal",
        config=RAGConfig(rag_workflow_provider="temporal"),
        tenant_id="tenant-a",
        metadata={"pool": FakeWorkflowPool(), "client": FakeTemporalClient()},
    )

    assert isinstance(provider, TemporalWorkflowAdapter)
    assert isinstance(provider.job_store.pool, TenantScopedPool)
    assert provider.job_store.pool.tenant_id == "tenant-a"


@pytest.mark.asyncio
async def test_dashboard_ingestion_temporal_failure_keeps_db_fallback(monkeypatch: Any) -> None:
    """Dashboard upload helpers keep the durable DB job if Temporal submission fails."""

    pool = FakeDashboardJobPool()
    job = IngestionJob(
        job_id="dashboard-temporal-job",
        tenant_id="tenant-a",
        status="pending",
        file_name="policy.txt",
        file_type="txt",
        progress=0.0,
        stages=[],
        created_at="2026-04-30T12:00:00",
        updated_at="2026-04-30T12:00:00",
    )
    config = cast(Any, dashboard_main).RAGConfig(rag_workflow_provider="temporal")
    monkeypatch.setattr(dashboard_main, "_get_runtime_settings", lambda: config)

    import triple_hybrid_rag.providers as providers

    def fail_create_workflow_provider(**_kwargs: Any) -> object:
        raise RuntimeError("temporal unavailable")

    monkeypatch.setattr(providers, "create_workflow_provider", fail_create_workflow_provider)

    await _persist_dashboard_ingestion_job(pool, tenant_id="tenant-a", job=job)
    await cast(Any, dashboard_main)._submit_dashboard_ingestion_workflow(
        pool, tenant_id="tenant-a", job=job
    )
    loaded = await _load_dashboard_ingestion_job(
        pool, tenant_id="tenant-a", job_id="dashboard-temporal-job"
    )

    assert loaded is not None
    assert loaded.job_id == "dashboard-temporal-job"
    assert loaded.status == "pending"


@pytest.mark.asyncio
async def test_live_temporal_smoke_is_env_gated() -> None:
    """Live Temporal smoke is skipped unless a service address is configured."""

    address = os.getenv("TEMPORAL_ADDRESS", "").strip()
    if not address:
        pytest.skip("TEMPORAL_ADDRESS is not configured; skipping live Temporal smoke")
    adapter = TemporalWorkflowAdapter(address=address, job_store=InMemoryWorkflowJobStore())
    readiness = await adapter.readiness()
    assert readiness["configured"] is True


@pytest.mark.asyncio
async def test_dashboard_ingestion_job_status_survives_backend_reconstruction() -> None:
    """Dashboard-visible ingestion jobs load from durable workflow rows after memory loss."""

    pool = FakeDashboardJobPool()
    job = IngestionJob(
        job_id="dashboard-job-1",
        tenant_id="tenant-a",
        status="completed",
        file_name="policy.pdf",
        file_type="pdf",
        progress=1.0,
        stages=[
            IngestionStage(name="Receipt", status="completed", items_processed=1),
            IngestionStage(
                name="Evidence", status="completed", details={"canonical_stage": "evidence"}
            ),
        ],
        result={"document_id": "doc-1", "chunks_stored": 2},
        created_at="2026-04-30T12:00:00",
        updated_at="2026-04-30T12:01:00",
    )

    await _persist_dashboard_ingestion_job(pool, tenant_id="tenant-a", job=job)

    reconstructed = await _load_dashboard_ingestion_job(
        pool, tenant_id="tenant-a", job_id="dashboard-job-1"
    )
    listed = await _list_dashboard_ingestion_jobs(pool, tenant_id="tenant-a")

    assert reconstructed is not None
    assert reconstructed.job_id == "dashboard-job-1"
    assert reconstructed.status == "completed"
    assert reconstructed.result == {"document_id": "doc-1", "chunks_stored": 2}
    assert [stage.name for stage in reconstructed.stages] == ["Receipt", "Evidence"]
    assert [job.job_id for job in listed] == ["dashboard-job-1"]


@pytest.mark.asyncio
async def test_dashboard_ingestion_status_route_prefers_durable_row_after_memory_clear() -> None:
    pool = FakeDashboardJobPool()
    job = IngestionJob(
        job_id="dashboard-job-route",
        tenant_id="tenant-a",
        status="completed",
        file_name="restart.txt",
        file_type="txt",
        progress=1.0,
        stages=[IngestionStage(name="Legacy ingestion", status="completed")],
        result={"document_id": "doc-restart"},
        created_at="2026-04-30T12:00:00",
        updated_at="2026-04-30T12:01:00",
    )
    await _persist_dashboard_ingestion_job(pool, tenant_id="tenant-a", job=job)
    cast(Any, dashboard_main).ingestion_jobs.clear()

    response = await cast(Any, dashboard_main).get_ingestion_status_payload(
        "dashboard-job-route",
        tenant_id="tenant-a",
        pool=pool,
    )

    assert response["job_id"] == "dashboard-job-route"
    assert response["status"] == "completed"
    assert response["result"] == {"document_id": "doc-restart"}
    assert response["stages"][0]["name"] == "Legacy ingestion"


@pytest.mark.asyncio
async def test_provider_readiness_snapshot_survives_backend_reconstruction() -> None:
    """Provider readiness snapshots persist redacted payloads outside process memory."""

    conn = FakeTask4DurableConn()
    writer_pool = FakeTask4DurablePool(conn)
    reader_pool = FakeTask4DurablePool(conn)
    readiness = {
        "provider_kind": "embedding",
        "provider_name": "jina",
        "ready": False,
        "status": "warning",
        "endpoint_url": "https://api.jina.ai",
        "policy": {"collection": "general", "decision": "allow"},
        "secrets": {"api_key": "jina-secret-value"},
        "connection_attempted": False,
    }

    persisted = await _persist_provider_readiness_snapshot(
        writer_pool, tenant_id="tenant-a", readiness=readiness
    )
    loaded = await _latest_provider_readiness_snapshot(
        reader_pool,
        tenant_id="tenant-a",
        provider_kind="embedding",
        provider_name="jina",
        collection=None,
    )

    assert loaded is not None
    assert loaded["snapshot_id"] == persisted["snapshot_id"]
    assert loaded["provider_name"] == "jina"
    assert loaded["ready"] is False
    assert loaded["secrets"] != "jina-secret-value"
    assert "jina-secret-value" not in str(conn.readiness_rows)


@pytest.mark.asyncio
async def test_runtime_config_overrides_survive_reconstruction_without_secrets() -> None:
    """Runtime overrides reload from durable storage while secret-like keys are filtered."""

    conn = FakeTask4DurableConn()
    writer_pool = FakeTask4DurablePool(conn)
    reader_pool = FakeTask4DurablePool(conn)

    await _persist_runtime_config_overrides(
        writer_pool,
        tenant_id="default",
        overrides={"rag_embed_provider": "jina", "jina_api_key": "raw-secret"},
    )
    loaded = await _load_runtime_config_overrides(reader_pool, tenant_id="default")

    assert loaded == {"rag_embed_provider": "jina"}
    assert all(key[1] != "jina_api_key" for key in conn.config_rows)
    assert "raw-secret" not in str(conn.config_rows)


@pytest.mark.asyncio
async def test_eval_gates_survive_backend_reconstruction() -> None:
    """Eval gate rows are stored durably instead of returned as route-local constants."""

    conn = FakeTask4DurableConn()
    writer_pool = FakeTask4DurablePool(conn)
    reader_pool = FakeTask4DurablePool(conn)

    await _ensure_default_eval_gates(writer_pool, tenant_id="tenant-a")
    gates = await _list_eval_gates(reader_pool, tenant_id="tenant-a")

    assert {gate["name"] for gate in gates} == {"retrieval_quality", "grounding"}
    assert all(gate["status"] == "not_configured" for gate in gates)
    assert next(gate for gate in gates if gate["name"] == "retrieval_quality")["required_for"] == [
        "query"
    ]


@pytest.mark.asyncio
async def test_entity_extraction_fallback_status_is_persisted_to_dashboard_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeCanonicalIngestionService:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        async def repair_entity_extraction(self, **kwargs: Any) -> dict[str, Any]:
            assert kwargs["tenant_id"] == "tenant-a"
            assert kwargs["document_id"] == "33333333-3333-4333-8333-333333333333"
            return {
                "status": "fallback",
                "result": {
                    "entities": 1,
                    "mentions": 1,
                    "relations": 0,
                    "candidate_facts": 0,
                    "status": "fallback",
                    "fallback": True,
                    "provider": "local-heuristic",
                    "extractor_id": "deterministic-heuristic-entity-extractor",
                    "model_id": "deterministic-heuristic",
                    "warnings": ["NER provider failed: forced provider failure"],
                },
                "error": "NER provider failed: forced provider failure",
            }

        async def close(self) -> None:
            return None

    pool = FakeDashboardJobPool()
    job = IngestionJob(
        job_id="entity-fallback-job",
        tenant_id="tenant-a",
        status="completed",
        file_name="source.txt",
        file_type="txt",
        progress=1.0,
        stages=[],
        created_at="2026-04-30T12:00:00",
        updated_at="2026-04-30T12:00:00",
    )
    chunk = ChildChunk(
        id=UUID("11111111-1111-4111-8111-111111111111"),
        parent_id=UUID("22222222-2222-4222-8222-222222222222"),
        document_id=UUID("33333333-3333-4333-8333-333333333333"),
        tenant_id="tenant-a",
        text="Acme Corp supports Project Atlas.",
    )

    dashboard_main.ingestion_jobs[job.job_id] = job
    monkeypatch.setattr(
        dashboard_main.ingestion_service,
        "CanonicalIngestionService",
        FakeCanonicalIngestionService,
    )
    monkeypatch.setattr(dashboard_main, "get_db_pool", lambda: pool)
    monkeypatch.setattr(dashboard_main, "_db_pool", pool)

    await _run_entity_extraction(
        job.job_id,
        [chunk],
        "tenant-a",
        "33333333-3333-4333-8333-333333333333",
        cast(Any, object()),
    )
    persisted = await _load_dashboard_ingestion_job(pool, tenant_id="tenant-a", job_id=job.job_id)
    assert persisted is not None
    metadata = json.loads(pool.conn.rows[job.job_id]["metadata"])
    dashboard_job = metadata["dashboard_job"]

    assert persisted.entity_extraction_status == "fallback"
    assert dashboard_job["entity_extraction_status"] == "fallback"
    assert dashboard_job["entity_extraction_result"]["fallback"] is True
    assert dashboard_job["entity_extraction_result"]["provider"] == "local-heuristic"
    assert dashboard_job["entity_extraction_result"]["extractor_id"] == (
        "deterministic-heuristic-entity-extractor"
    )
    assert "forced provider failure" in dashboard_job["entity_extraction_result"]["warnings"][0]


@pytest.mark.asyncio
async def test_dashboard_schema_hook_is_idempotent_and_never_runs_ddl() -> None:
    """The Beta dashboard leaves versioned schema management to operators."""

    conn = FakeTask4DurableConn()
    pool = FakeTask4DurablePool(conn)

    await _ensure_dashboard_schema(pool)
    await _ensure_dashboard_schema(pool)
    assert conn.execute_sql == []


def test_cold_path_contract_lists_required_job_steps() -> None:
    """The workflow contract covers all Task-13 cold-path operation names."""

    definition = default_cold_path_workflow_definition()
    assert [step.name for step in definition.steps] == list(COLD_PATH_JOB_STEPS)
    assert set(COLD_PATH_JOB_STEPS) == {
        "parse",
        "ocr",
        "chunk",
        "embed",
        "store",
        "extract",
        "resolve",
        "promote",
        "summarize",
        "reindex",
        "repair",
        "delete",
    }


def test_schema_includes_approved_durable_workflow_jobs_table() -> None:
    """Workflow jobs are now an approved durable baseline table."""

    schema_path = Path(__file__).resolve().parents[1] / "database" / "schema.sql"
    schema = schema_path.read_text(encoding="utf-8")
    table_definition = _schema_table_definition(schema, "rag_workflow_jobs")

    assert "CREATE TABLE IF NOT EXISTS rag_workflow_jobs" in schema
    assert "job_id TEXT NOT NULL" in table_definition
    assert "tenant_id TEXT NOT NULL" in table_definition
    assert "completed_steps JSONB NOT NULL DEFAULT '[]'" in table_definition


def test_schema_includes_approved_durable_ontology_suggestions_table() -> None:
    """Ontology suggestions are now an approved tenant-safe durable table."""

    schema_path = Path(__file__).resolve().parents[1] / "database" / "schema.sql"
    schema = schema_path.read_text(encoding="utf-8")
    table_definition = _schema_table_definition(schema, "rag_ontology_suggestions")

    assert "CREATE TABLE IF NOT EXISTS rag_ontology_suggestions" in schema
    assert "tenant_id TEXT NOT NULL" in table_definition
    assert "UNIQUE(tenant_id,label_kind,normalized_label)" in table_definition


def _schema_table_definition(schema: str, table_name: str) -> str:
    start = schema.index(f"CREATE TABLE IF NOT EXISTS {table_name}")
    end = schema.index(");", start) + 2
    return schema[start:end]

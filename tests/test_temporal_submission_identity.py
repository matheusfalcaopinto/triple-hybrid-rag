"""Focused Temporal submission identity tests."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Mapping
from typing import Any
from uuid import uuid4

import pytest

from triple_hybrid_rag.tenant import TenantScopedPool
from triple_hybrid_rag.workflows import (
    WORKFLOW_STATUS_CANCELLED,
    WORKFLOW_STATUS_COMPLETED,
    WORKFLOW_STATUS_FAILED,
    WORKFLOW_STATUS_RUNNING,
    AsyncDBWorkflowJobStore,
    TemporalWorkflowAdapter,
    WorkflowConflictError,
    WorkflowJobState,
    WorkflowJobStore,
)

_DEFAULT_RUN_ID = object()


class MemorySubmissionStore(WorkflowJobStore):
    def __init__(self) -> None:
        self.rows: dict[tuple[str, str], WorkflowJobState] = {}
        self._lock = asyncio.Lock()

    async def get(
        self,
        job_id: str,
        *,
        tenant_id: str | None = None,
    ) -> WorkflowJobState | None:
        for (row_tenant_id, row_job_id), state in self.rows.items():
            if row_job_id == job_id and (tenant_id is None or row_tenant_id == tenant_id):
                return _copy_state(state)
        return None

    async def save(self, state: WorkflowJobState) -> None:
        async with self._lock:
            self.rows[(state.tenant_id, state.job_id)] = _copy_state(state)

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

    async def claim_or_get_submission(
        self,
        state: WorkflowJobState,
        *,
        idempotency_key: str | None = None,
    ) -> WorkflowJobState:
        async with self._lock:
            if idempotency_key:
                for existing in self.rows.values():
                    if (
                        existing.tenant_id == state.tenant_id
                        and existing.workflow_name == state.workflow_name
                        and existing.metadata.get("idempotency_key") == idempotency_key
                    ):
                        claimed = _copy_state(existing)
                        claimed.claimed_existing = True
                        return claimed
            existing_job = self.rows.get((state.tenant_id, state.job_id))
            if existing_job is not None:
                claimed = _copy_state(existing_job)
                claimed.claimed_existing = True
                return claimed
            self.rows[(state.tenant_id, state.job_id)] = _copy_state(state)
            return _copy_state(state)


class FakeTemporalHandle:
    def __init__(
        self,
        workflow_id: str,
        *,
        run_id: Any = _DEFAULT_RUN_ID,
        first_execution_run_id: str | None = None,
        result_run_id: str | None = None,
        result_payload: Mapping[str, Any] | None = None,
        result_hook: Any | None = None,
        result_error: Exception | None = None,
        status_name: str = "RUNNING",
        describe_hook: Any | None = None,
        describe_error: Exception | None = None,
        cancel_hook: Any | None = None,
    ) -> None:
        self.workflow_id = workflow_id
        self.run_id = "run-" + workflow_id if run_id is _DEFAULT_RUN_ID else run_id
        self.first_execution_run_id = first_execution_run_id
        self.result_run_id = result_run_id
        self.cancelled = False
        self.result_payload = dict(result_payload or {"ok": True})
        self.result_hook = result_hook
        self.result_error = result_error
        self.status_name = status_name
        self.describe_hook = describe_hook
        self.describe_error = describe_error
        self.cancel_hook = cancel_hook

    async def cancel(self) -> None:
        if self.cancel_hook is not None:
            await self.cancel_hook(self.workflow_id)
        self.cancelled = True

    async def describe(self) -> Any:
        if self.describe_hook is not None:
            await self.describe_hook(self.workflow_id)
        if self.describe_error is not None:
            raise self.describe_error
        return type(
            "Description", (), {"status": type("Status", (), {"name": self.status_name})()}
        )()

    async def result(self) -> dict[str, Any]:
        if self.result_hook is not None:
            await self.result_hook(self.workflow_id)
        if self.result_error is not None:
            raise self.result_error
        return dict(self.result_payload)


class FakeTemporalClient:
    def __init__(
        self,
        *,
        start_delay: float = 0.0,
        health_error: Exception | None = None,
        handle_run_id: Any = _DEFAULT_RUN_ID,
        handle_first_execution_run_id: str | None = None,
        handle_result_run_id: str | None = None,
        result_payload: Mapping[str, Any] | None = None,
        result_hook: Any | None = None,
        result_error: Exception | None = None,
        start_hook: Any | None = None,
        start_error: Exception | None = None,
        status_name: str = "RUNNING",
        describe_hook: Any | None = None,
        describe_error: Exception | None = None,
        cancel_hook: Any | None = None,
        health_result: Any = None,
    ) -> None:
        self.start_delay = start_delay
        self.health_error = health_error
        self.handle_run_id = handle_run_id
        self.handle_first_execution_run_id = handle_first_execution_run_id
        self.handle_result_run_id = handle_result_run_id
        self.result_payload = result_payload
        self.result_hook = result_hook
        self.result_error = result_error
        self.start_hook = start_hook
        self.start_error = start_error
        self.status_name = status_name
        self.describe_hook = describe_hook
        self.describe_error = describe_error
        self.cancel_hook = cancel_hook
        self.health_result = health_result
        self.started: list[dict[str, Any]] = []
        self.handles: dict[str, FakeTemporalHandle] = {}

    async def start_workflow(
        self, workflow_name: Any, payload: Mapping[str, Any], **kwargs: Any
    ) -> FakeTemporalHandle:
        if self.start_delay:
            await asyncio.sleep(self.start_delay)
        workflow_id = str(kwargs["id"])
        if self.start_hook is not None:
            await self.start_hook(workflow_id)
        if self.start_error is not None:
            raise self.start_error
        handle = FakeTemporalHandle(
            workflow_id,
            run_id=self.handle_run_id,
            first_execution_run_id=self.handle_first_execution_run_id,
            result_run_id=self.handle_result_run_id,
            result_payload=self.result_payload,
            result_hook=self.result_hook,
            result_error=self.result_error,
            status_name=self.status_name,
            describe_hook=self.describe_hook,
            describe_error=self.describe_error,
            cancel_hook=self.cancel_hook,
        )
        self.handles[workflow_id] = handle
        self.started.append(
            {
                "workflow_name": workflow_name,
                "payload": dict(payload),
                "kwargs": dict(kwargs),
            }
        )
        return handle

    def get_workflow_handle(self, workflow_id: str) -> FakeTemporalHandle:
        handle = self.handles.get(workflow_id)
        if handle is not None:
            return handle
        return FakeTemporalHandle(
            workflow_id,
            run_id=self.handle_run_id,
            first_execution_run_id=self.handle_first_execution_run_id,
            result_run_id=self.handle_result_run_id,
            result_payload=self.result_payload,
            result_hook=self.result_hook,
            result_error=self.result_error,
            status_name=self.status_name,
            describe_hook=self.describe_hook,
            describe_error=self.describe_error,
            cancel_hook=self.cancel_hook,
        )

    async def check_health(self) -> Any:
        if self.health_error is not None:
            raise self.health_error
        return self.health_result


def _copy_state(state: WorkflowJobState) -> WorkflowJobState:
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


def _adapter(store: WorkflowJobStore, client: FakeTemporalClient) -> TemporalWorkflowAdapter:
    return TemporalWorkflowAdapter(
        job_store=store,
        client=client,
        address="temporal.example.test:7233",
        namespace="tenant-workflows",
        task_queue="rag-workflows",
    )


@pytest.mark.asyncio
async def test_temporal_repeated_same_job_returns_existing_without_overwrite_or_restart() -> None:
    store = MemorySubmissionStore()
    client = FakeTemporalClient()
    adapter = _adapter(store, client)

    first = await adapter.submit_workflow(
        "cold_path",
        {"document_id": "first"},
        tenant_id="tenant-a",
        job_id="temporal-shared",
        metadata={"source": "api"},
    )
    second = await adapter.submit_workflow(
        "cold_path",
        {"document_id": "first"},
        tenant_id="tenant-a",
        job_id="temporal-shared",
        metadata={"source": "api"},
    )
    persisted = await store.get("temporal-shared", tenant_id="tenant-a")

    assert second.job_id == first.job_id
    assert second.payload == {"document_id": "first"}
    assert persisted is not None
    assert persisted.payload == {"document_id": "first"}
    assert len(client.started) == 1


@pytest.mark.asyncio
async def test_temporal_same_job_changed_payload_conflicts_without_restart() -> None:
    store = MemorySubmissionStore()
    client = FakeTemporalClient()
    adapter = _adapter(store, client)

    await adapter.submit_workflow(
        "cold_path",
        {"document_id": "first"},
        tenant_id="tenant-a",
        job_id="temporal-shared",
    )

    with pytest.raises(WorkflowConflictError) as exc_info:
        await adapter.submit_workflow(
            "cold_path",
            {"document_id": "second"},
            tenant_id="tenant-a",
            job_id="temporal-shared",
        )

    assert exc_info.value.reason == "job_id_identity_conflict"
    assert len(client.started) == 1
    persisted = await store.get("temporal-shared", tenant_id="tenant-a")
    assert persisted is not None
    assert persisted.payload == {"document_id": "first"}


@pytest.mark.asyncio
async def test_temporal_same_job_changed_metadata_conflicts_without_restart() -> None:
    store = MemorySubmissionStore()
    client = FakeTemporalClient()
    adapter = _adapter(store, client)

    await adapter.submit_workflow(
        "cold_path",
        {"document_id": "first"},
        tenant_id="tenant-a",
        job_id="temporal-shared",
        metadata={"source": "first"},
    )

    with pytest.raises(WorkflowConflictError) as exc_info:
        await adapter.submit_workflow(
            "cold_path",
            {"document_id": "first"},
            tenant_id="tenant-a",
            job_id="temporal-shared",
            metadata={"source": "second"},
        )

    assert exc_info.value.reason == "job_id_identity_conflict"
    assert len(client.started) == 1


@pytest.mark.asyncio
async def test_temporal_same_idempotency_changed_payload_conflicts() -> None:
    store = MemorySubmissionStore()
    client = FakeTemporalClient()
    adapter = _adapter(store, client)

    await adapter.submit_workflow(
        "cold_path",
        {"document_id": "first"},
        tenant_id="tenant-a",
        job_id="temporal-first",
        idempotency_key="same-key",
    )

    with pytest.raises(WorkflowConflictError) as exc_info:
        await adapter.submit_workflow(
            "cold_path",
            {"document_id": "second"},
            tenant_id="tenant-a",
            job_id="temporal-second",
            idempotency_key="same-key",
        )

    assert exc_info.value.reason == "idempotency_key_conflict"
    assert len(client.started) == 1
    assert await store.get("temporal-second", tenant_id="tenant-a") is None


@pytest.mark.asyncio
async def test_temporal_submit_uses_first_execution_run_id_when_run_id_is_absent() -> None:
    store = MemorySubmissionStore()
    client = FakeTemporalClient(
        handle_run_id=None,
        handle_first_execution_run_id="first-execution-run",
    )
    adapter = _adapter(store, client)

    state = await adapter.submit_workflow(
        "cold_path",
        {"document_id": "first"},
        tenant_id="tenant-a",
        job_id="temporal-run-id",
    )
    persisted = await store.get("temporal-run-id", tenant_id="tenant-a")

    assert state.metadata["temporal"]["run_id"] == "first-execution-run"
    assert persisted is not None
    assert persisted.metadata["temporal"]["run_id"] == "first-execution-run"
    assert "None" not in str(persisted.metadata["temporal"])


@pytest.mark.asyncio
async def test_temporal_readiness_checks_injected_client_without_address() -> None:
    adapter = _adapter(MemorySubmissionStore(), FakeTemporalClient())

    readiness = await adapter.readiness()

    assert readiness == {"ready": True, "status": "ready", "configured": True}


@pytest.mark.asyncio
async def test_temporal_readiness_reports_injected_client_health_failure() -> None:
    adapter = _adapter(
        MemorySubmissionStore(),
        FakeTemporalClient(health_error=RuntimeError("temporal unavailable")),
    )

    readiness = await adapter.readiness()

    assert readiness["ready"] is False
    assert readiness["status"] == "unreachable"
    assert readiness["configured"] is True
    assert readiness["error"] == "temporal unavailable"


@pytest.mark.asyncio
async def test_temporal_retry_workflow_still_restarts_same_job() -> None:
    store = MemorySubmissionStore()
    client = FakeTemporalClient()
    adapter = _adapter(store, client)

    state = await adapter.submit_workflow(
        "cold_path",
        {"document_id": "first"},
        tenant_id="tenant-a",
        job_id="temporal-retry",
    )
    state.status = WORKFLOW_STATUS_CANCELLED
    await store.save(state)

    retried = await adapter.retry_workflow("temporal-retry", tenant_id="tenant-a")

    assert retried.job_id == "temporal-retry"
    assert retried.status == "running"
    assert len(client.started) == 2


@pytest.mark.asyncio
async def test_temporal_run_workflow_preserves_worker_persisted_state_on_completion() -> None:
    store = MemorySubmissionStore()

    async def persist_worker_state(workflow_id: str) -> None:
        state = await store.get(workflow_id, tenant_id="tenant-a")
        assert state is not None
        state.active_step = "store"
        state.completed_steps = ["parse", "store"]
        state.attempts = {"parse": 1, "store": 2}
        state.metadata["worker_marker"] = "durable-progress"
        await store.save(state)

    client = FakeTemporalClient(
        result_payload={"document_id": "doc-1", "status": "indexed"},
        result_hook=persist_worker_state,
    )
    adapter = _adapter(store, client)

    result = await adapter.run_workflow(
        "cold_path",
        {"document_id": "doc-1"},
        tenant_id="tenant-a",
        job_id="temporal-complete-state",
    )
    persisted = await store.get("temporal-complete-state", tenant_id="tenant-a")

    assert result.success is True
    assert result.state.status == WORKFLOW_STATUS_COMPLETED
    assert result.state.completed_steps == ["parse", "store"]
    assert result.state.attempts == {"parse": 1, "store": 2}
    assert result.state.metadata["worker_marker"] == "durable-progress"
    assert persisted is not None
    assert persisted.completed_steps == ["parse", "store"]
    assert persisted.attempts == {"parse": 1, "store": 2}
    assert persisted.metadata["result"] == {"document_id": "doc-1", "status": "indexed"}


@pytest.mark.asyncio
async def test_temporal_run_workflow_preserves_worker_persisted_state_on_failure() -> None:
    store = MemorySubmissionStore()

    async def persist_worker_state(workflow_id: str) -> None:
        state = await store.get(workflow_id, tenant_id="tenant-a")
        assert state is not None
        state.active_step = "embed"
        state.completed_steps = ["parse"]
        state.attempts = {"parse": 1, "embed": 1}
        state.metadata["worker_marker"] = "failed-after-progress"
        await store.save(state)

    client = FakeTemporalClient(
        result_hook=persist_worker_state,
        result_error=RuntimeError("temporal worker failed"),
    )
    adapter = _adapter(store, client)

    result = await adapter.run_workflow(
        "cold_path",
        {"document_id": "doc-1"},
        tenant_id="tenant-a",
        job_id="temporal-failed-state",
    )
    persisted = await store.get("temporal-failed-state", tenant_id="tenant-a")

    assert result.success is False
    assert result.state.status == WORKFLOW_STATUS_FAILED
    assert result.state.completed_steps == ["parse"]
    assert result.state.attempts == {"parse": 1, "embed": 1}
    assert result.state.metadata["worker_marker"] == "failed-after-progress"
    assert persisted is not None
    assert persisted.status == WORKFLOW_STATUS_FAILED
    assert persisted.completed_steps == ["parse"]
    assert persisted.attempts == {"parse": 1, "embed": 1}


@pytest.mark.asyncio
async def test_temporal_retry_rejects_completed_job_without_restart() -> None:
    store = MemorySubmissionStore()
    client = FakeTemporalClient()
    adapter = _adapter(store, client)
    state = WorkflowJobState(
        job_id="temporal-completed-retry",
        tenant_id="tenant-a",
        workflow_name="cold_path",
        payload={"document_id": "first"},
        metadata={"result": {"success": True}},
        status=WORKFLOW_STATUS_COMPLETED,
    )
    await store.save(state)

    with pytest.raises(WorkflowConflictError) as exc_info:
        await adapter.retry_workflow("temporal-completed-retry", tenant_id="tenant-a")

    assert exc_info.value.reason == "workflow_retry_conflict"
    persisted = await store.get("temporal-completed-retry", tenant_id="tenant-a")
    assert persisted is not None
    assert persisted.status == WORKFLOW_STATUS_COMPLETED
    assert len(client.started) == 0


@pytest.mark.asyncio
async def test_temporal_run_workflow_respects_worker_failure_record() -> None:
    store = MemorySubmissionStore()
    client = FakeTemporalClient(
        result_payload={
            "success": False,
            "error": "activity failed",
            "state": {
                "status": WORKFLOW_STATUS_FAILED,
                "completed_steps": ["parse"],
                "attempts": {"parse": 1, "embed": 1},
                "metadata": {"worker_marker": "reported-failure"},
                "error": "activity failed",
            },
        }
    )
    adapter = _adapter(store, client)

    result = await adapter.run_workflow(
        "cold_path",
        {"document_id": "doc-1"},
        tenant_id="tenant-a",
        job_id="temporal-worker-failure-record",
    )
    persisted = await store.get("temporal-worker-failure-record", tenant_id="tenant-a")

    assert result.success is False
    assert result.error == "activity failed"
    assert result.state.status == WORKFLOW_STATUS_FAILED
    assert result.state.completed_steps == ["parse"]
    assert result.state.attempts == {"parse": 1, "embed": 1}
    assert result.state.metadata["worker_marker"] == "reported-failure"
    assert persisted is not None
    assert persisted.status == WORKFLOW_STATUS_FAILED
    assert persisted.metadata["result"]["success"] is False


@pytest.mark.asyncio
async def test_temporal_submit_preserves_worker_progress_persisted_before_start_returns() -> None:
    store = MemorySubmissionStore()

    async def persist_worker_state(workflow_id: str) -> None:
        state = await store.get(workflow_id, tenant_id="tenant-a")
        assert state is not None
        state.status = WORKFLOW_STATUS_COMPLETED
        state.active_step = None
        state.completed_steps = ["parse", "store"]
        state.attempts = {"parse": 1, "store": 1}
        state.metadata["worker_marker"] = "finished-before-submit-returned"
        await store.save(state)

    client = FakeTemporalClient(start_hook=persist_worker_state)
    adapter = _adapter(store, client)

    state = await adapter.submit_workflow(
        "cold_path",
        {"document_id": "doc-1"},
        tenant_id="tenant-a",
        job_id="temporal-fast-worker",
    )
    persisted = await store.get("temporal-fast-worker", tenant_id="tenant-a")

    assert state.status == WORKFLOW_STATUS_COMPLETED
    assert state.completed_steps == ["parse", "store"]
    assert state.metadata["worker_marker"] == "finished-before-submit-returned"
    assert persisted is not None
    assert persisted.status == WORKFLOW_STATUS_COMPLETED
    assert persisted.completed_steps == ["parse", "store"]
    assert persisted.metadata["temporal"]["run_id"] == "run-temporal-fast-worker"


@pytest.mark.asyncio
async def test_temporal_get_status_preserves_worker_progress_persisted_while_fetching_result() -> (
    None
):
    store = MemorySubmissionStore()
    await store.save(
        WorkflowJobState(
            job_id="temporal-status-race",
            tenant_id="tenant-a",
            workflow_name="cold_path",
            payload={"document_id": "doc-1"},
            metadata={},
            status=WORKFLOW_STATUS_RUNNING,
        )
    )

    async def persist_worker_state(workflow_id: str) -> None:
        state = await store.get(workflow_id, tenant_id="tenant-a")
        assert state is not None
        state.completed_steps = ["parse", "store"]
        state.attempts = {"parse": 1, "store": 1}
        state.metadata["worker_marker"] = "during-result-fetch"
        await store.save(state)

    client = FakeTemporalClient(
        status_name="COMPLETED",
        result_payload={"success": True, "state": {"status": WORKFLOW_STATUS_COMPLETED}},
        result_hook=persist_worker_state,
    )
    adapter = _adapter(store, client)

    state = await adapter.get_status("temporal-status-race", tenant_id="tenant-a")
    persisted = await store.get("temporal-status-race", tenant_id="tenant-a")

    assert state is not None
    assert state.status == WORKFLOW_STATUS_COMPLETED
    assert state.completed_steps == ["parse", "store"]
    assert state.metadata["worker_marker"] == "during-result-fetch"
    assert persisted is not None
    assert persisted.completed_steps == ["parse", "store"]
    assert persisted.metadata["result"]["success"] is True


@pytest.mark.asyncio
async def test_temporal_get_status_describe_error_preserves_concurrent_worker_progress() -> None:
    store = MemorySubmissionStore()
    await store.save(
        WorkflowJobState(
            job_id="temporal-describe-error-race",
            tenant_id="tenant-a",
            workflow_name="cold_path",
            payload={"document_id": "doc-1"},
            metadata={},
            status=WORKFLOW_STATUS_RUNNING,
        )
    )

    async def persist_worker_state(workflow_id: str) -> None:
        state = await store.get(workflow_id, tenant_id="tenant-a")
        assert state is not None
        state.completed_steps = ["parse"]
        state.attempts = {"parse": 1}
        state.metadata["worker_marker"] = "during-describe-error"
        await store.save(state)

    client = FakeTemporalClient(
        describe_hook=persist_worker_state,
        describe_error=RuntimeError("temporary describe outage"),
    )
    adapter = _adapter(store, client)

    state = await adapter.get_status("temporal-describe-error-race", tenant_id="tenant-a")
    persisted = await store.get("temporal-describe-error-race", tenant_id="tenant-a")

    assert state is not None
    assert state.status == WORKFLOW_STATUS_RUNNING
    assert state.completed_steps == ["parse"]
    assert state.attempts == {"parse": 1}
    assert state.metadata["worker_marker"] == "during-describe-error"
    assert state.metadata["temporal_status_error"] == "temporary describe outage"
    assert persisted is not None
    assert persisted.completed_steps == ["parse"]
    assert persisted.metadata["worker_marker"] == "during-describe-error"


@pytest.mark.asyncio
async def test_temporal_retry_prepare_does_not_overwrite_concurrent_terminal_update() -> None:
    class CompletingBeforeRetryClaimStore(MemorySubmissionStore):
        def __init__(self) -> None:
            super().__init__()
            self.get_calls = 0

        async def get(
            self,
            job_id: str,
            *,
            tenant_id: str | None = None,
        ) -> WorkflowJobState | None:
            self.get_calls += 1
            if self.get_calls == 2:
                state = self.rows.get((tenant_id or "tenant-a", job_id))
                if state is not None:
                    state.status = WORKFLOW_STATUS_COMPLETED
                    state.error = None
                    state.metadata["worker_marker"] = "completed-before-retry-claim"
            return await super().get(job_id, tenant_id=tenant_id)

    store = CompletingBeforeRetryClaimStore()
    await store.save(
        WorkflowJobState(
            job_id="temporal-retry-concurrent-terminal",
            tenant_id="tenant-a",
            workflow_name="cold_path",
            payload={"document_id": "doc-1"},
            metadata={},
            status=WORKFLOW_STATUS_FAILED,
            error="failed",
        )
    )
    client = FakeTemporalClient()
    adapter = _adapter(store, client)

    with pytest.raises(WorkflowConflictError) as exc_info:
        await adapter.retry_workflow("temporal-retry-concurrent-terminal", tenant_id="tenant-a")
    persisted = await store.get("temporal-retry-concurrent-terminal", tenant_id="tenant-a")

    assert exc_info.value.reason == "workflow_retry_conflict"
    assert persisted is not None
    assert persisted.status == WORKFLOW_STATUS_COMPLETED
    assert persisted.metadata["worker_marker"] == "completed-before-retry-claim"
    assert len(client.started) == 0


@pytest.mark.asyncio
async def test_temporal_retry_preserves_worker_progress_persisted_before_start_returns() -> None:
    store = MemorySubmissionStore()
    await store.save(
        WorkflowJobState(
            job_id="temporal-retry-fast-worker",
            tenant_id="tenant-a",
            workflow_name="cold_path",
            payload={"document_id": "doc-1"},
            metadata={},
            status=WORKFLOW_STATUS_CANCELLED,
            error="cancelled",
        )
    )

    async def persist_worker_state(workflow_id: str) -> None:
        state = await store.get(workflow_id, tenant_id="tenant-a")
        assert state is not None
        state.status = WORKFLOW_STATUS_COMPLETED
        state.error = None
        state.completed_steps = ["parse", "store"]
        state.attempts = {"parse": 1, "store": 1}
        state.metadata["worker_marker"] = "finished-before-retry-returned"
        await store.save(state)

    client = FakeTemporalClient(start_hook=persist_worker_state)
    adapter = _adapter(store, client)

    retried = await adapter.retry_workflow("temporal-retry-fast-worker", tenant_id="tenant-a")
    persisted = await store.get("temporal-retry-fast-worker", tenant_id="tenant-a")

    assert retried.status == WORKFLOW_STATUS_COMPLETED
    assert retried.completed_steps == ["parse", "store"]
    assert retried.metadata["worker_marker"] == "finished-before-retry-returned"
    assert retried.metadata["temporal"]["run_id"] == "run-temporal-retry-fast-worker"
    assert retried.metadata["temporal"]["retry_count"] == 1
    assert persisted is not None
    assert persisted.status == WORKFLOW_STATUS_COMPLETED
    assert persisted.completed_steps == ["parse", "store"]


@pytest.mark.asyncio
async def test_temporal_retry_marks_failed_when_start_rpc_fails_without_pending_left() -> None:
    store = MemorySubmissionStore()
    await store.save(
        WorkflowJobState(
            job_id="temporal-retry-start-failure",
            tenant_id="tenant-a",
            workflow_name="cold_path",
            payload={"document_id": "doc-1"},
            metadata={},
            status=WORKFLOW_STATUS_CANCELLED,
            error="cancelled",
        )
    )
    client = FakeTemporalClient(start_error=RuntimeError("start rpc unavailable"))
    adapter = _adapter(store, client)

    with pytest.raises(RuntimeError, match="start rpc unavailable"):
        await adapter.retry_workflow("temporal-retry-start-failure", tenant_id="tenant-a")
    persisted = await store.get("temporal-retry-start-failure", tenant_id="tenant-a")

    assert persisted is not None
    assert persisted.status == WORKFLOW_STATUS_FAILED
    assert persisted.error == "start rpc unavailable"
    assert persisted.metadata["retry_count"] == 1


@pytest.mark.asyncio
async def test_temporal_cancel_preserves_worker_progress_after_remote_cancel() -> None:
    store = MemorySubmissionStore()
    await store.save(
        WorkflowJobState(
            job_id="temporal-cancel-race",
            tenant_id="tenant-a",
            workflow_name="cold_path",
            payload={"document_id": "doc-1"},
            metadata={},
            status=WORKFLOW_STATUS_RUNNING,
        )
    )

    async def persist_worker_state(workflow_id: str) -> None:
        state = await store.get(workflow_id, tenant_id="tenant-a")
        assert state is not None
        state.completed_steps = ["parse"]
        state.attempts = {"parse": 1}
        state.metadata["worker_marker"] = "before-cancel-save"
        await store.save(state)

    client = FakeTemporalClient(cancel_hook=persist_worker_state)
    adapter = _adapter(store, client)

    cancelled = await adapter.cancel_workflow("temporal-cancel-race", tenant_id="tenant-a")
    persisted = await store.get("temporal-cancel-race", tenant_id="tenant-a")

    assert cancelled.status == WORKFLOW_STATUS_CANCELLED
    assert cancelled.completed_steps == ["parse"]
    assert cancelled.attempts == {"parse": 1}
    assert cancelled.metadata["worker_marker"] == "before-cancel-save"
    assert persisted is not None
    assert persisted.status == WORKFLOW_STATUS_CANCELLED
    assert persisted.completed_steps == ["parse"]


@pytest.mark.asyncio
async def test_temporal_worker_metadata_does_not_replace_adapter_temporal_run_id() -> None:
    store = MemorySubmissionStore()
    client = FakeTemporalClient(
        result_payload={
            "success": False,
            "error": "activity failed",
            "state": {
                "status": WORKFLOW_STATUS_FAILED,
                "metadata": {
                    "temporal": {"run_id": "worker-stale-run", "worker_note": "kept"},
                },
            },
        }
    )
    adapter = _adapter(store, client)

    result = await adapter.run_workflow(
        "cold_path",
        {"document_id": "doc-1"},
        tenant_id="tenant-a",
        job_id="temporal-worker-metadata",
    )
    persisted = await store.get("temporal-worker-metadata", tenant_id="tenant-a")

    assert result.state.status == WORKFLOW_STATUS_FAILED
    assert persisted is not None
    assert persisted.metadata["temporal"]["run_id"] == "run-temporal-worker-metadata"
    assert persisted.metadata["temporal"]["worker_note"] == "kept"


@pytest.mark.asyncio
async def test_temporal_readiness_treats_false_health_result_as_unready() -> None:
    adapter = _adapter(MemorySubmissionStore(), FakeTemporalClient(health_result=False))

    readiness = await adapter.readiness()

    assert readiness["ready"] is False
    assert readiness["status"] == "unreachable"
    assert readiness["configured"] is True
    assert "unhealthy" in readiness["error"]


@pytest.mark.asyncio
async def test_live_postgres_temporal_explicit_job_claim_is_atomic() -> None:
    dsn = os.getenv("THR_WORKFLOW_LIVE_DSN", "").strip()
    if not dsn:
        pytest.skip("THR_WORKFLOW_LIVE_DSN must point at an isolated migrated workflow database")

    import asyncpg

    tenant_id = "temporal_identity_" + uuid4().hex
    job_id = "temporal-shared-" + uuid4().hex
    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=4)
    scoped = TenantScopedPool(pool, tenant_id)
    store = AsyncDBWorkflowJobStore(scoped)
    first_client = FakeTemporalClient(start_delay=0.05)
    second_client = FakeTemporalClient()
    first = _adapter(store, first_client)
    second = _adapter(store, second_client)
    try:
        await scoped.execute("DELETE FROM rag_workflow_jobs WHERE tenant_id = $1", tenant_id)
        first_task = asyncio.create_task(
            first.submit_workflow(
                "cold_path",
                {"document_id": "first"},
                tenant_id=tenant_id,
                job_id=job_id,
                metadata={"source": "live"},
            )
        )
        second_state = await second.submit_workflow(
            "cold_path",
            {"document_id": "first"},
            tenant_id=tenant_id,
            job_id=job_id,
            metadata={"source": "live"},
        )
        first_state = await first_task
        persisted = await store.get(job_id, tenant_id=tenant_id)

        assert first_state.job_id == second_state.job_id == job_id
        assert persisted is not None
        assert persisted.payload == {"document_id": "first"}
        assert len(first_client.started) + len(second_client.started) == 1
    finally:
        await scoped.execute("DELETE FROM rag_workflow_jobs WHERE tenant_id = $1", tenant_id)
        await pool.close()


@pytest.mark.asyncio
async def test_live_postgres_temporal_update_merges_latest_row_under_lock() -> None:
    dsn = os.getenv("THR_WORKFLOW_LIVE_DSN", "").strip()
    if not dsn:
        pytest.skip("THR_WORKFLOW_LIVE_DSN must point at an isolated migrated workflow database")

    import asyncpg

    tenant_id = "temporal_update_" + uuid4().hex
    job_id = "temporal-update-" + uuid4().hex
    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)
    scoped = TenantScopedPool(pool, tenant_id)
    store = AsyncDBWorkflowJobStore(scoped)
    adapter = _adapter(store, FakeTemporalClient())
    try:
        await scoped.execute("DELETE FROM rag_workflow_jobs WHERE tenant_id = $1", tenant_id)
        await store.save(
            WorkflowJobState(
                job_id=job_id,
                tenant_id=tenant_id,
                workflow_name="cold_path",
                payload={"document_id": "doc-1"},
                metadata={"temporal": {"run_id": "old-run"}, "worker_marker": "latest-db"},
                status=WORKFLOW_STATUS_RUNNING,
                completed_steps=["parse"],
                attempts={"parse": 1},
            )
        )
        stale_state = WorkflowJobState(
            job_id=job_id,
            tenant_id=tenant_id,
            workflow_name="cold_path",
            payload={"document_id": "doc-1"},
            metadata={"temporal": {"run_id": "stale-run"}},
            status=WORKFLOW_STATUS_RUNNING,
        )

        merged = await store.save_temporal_update(
            stale_state,
            merge=lambda latest: adapter._merge_temporal_state(
                latest,
                requested_status=WORKFLOW_STATUS_CANCELLED,
                error="cancelled",
                temporal_metadata={"run_id": "new-run", "retry_count": 2},
                result=None,
                worker_state=None,
            ),
        )
        persisted = await store.get(job_id, tenant_id=tenant_id)

        assert merged.completed_steps == ["parse"]
        assert merged.attempts == {"parse": 1}
        assert merged.metadata["worker_marker"] == "latest-db"
        assert merged.metadata["temporal"] == {"run_id": "new-run", "retry_count": 2}
        assert persisted is not None
        assert persisted.completed_steps == ["parse"]
        assert persisted.metadata["worker_marker"] == "latest-db"
    finally:
        await scoped.execute("DELETE FROM rag_workflow_jobs WHERE tenant_id = $1", tenant_id)
        await pool.close()

"""Durable cold-path workflow contracts and local DB-backed runner.

The module defines a lightweight workflow seam for long-running ingestion and
maintenance jobs. The default runner persists all job state through an async DB
pool so tests and development can resume work without Temporal or an external
worker service.
"""

from __future__ import annotations

import asyncio
import importlib
import inspect
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

from triple_hybrid_rag.policy import RuntimeBudget

COLD_PATH_JOB_STEPS: tuple[str, ...] = (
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
)

WORKFLOW_STATUS_PENDING = "pending"
WORKFLOW_STATUS_RUNNING = "running"
WORKFLOW_STATUS_COMPLETED = "completed"
WORKFLOW_STATUS_FAILED = "failed"
WORKFLOW_STATUS_CANCELLED = "cancelled"

WorkflowStepHandler = Callable[["WorkflowJobState", str], Awaitable[Mapping[str, Any] | None]]


@dataclass(frozen=True)
class WorkflowStep:
    """One durable step in a cold-path workflow."""

    name: str
    max_attempts: int | None = None
    handler: WorkflowStepHandler | None = None


@dataclass(frozen=True)
class WorkflowDefinition:
    """Contract describing an executable workflow and its ordered steps."""

    name: str
    steps: tuple[WorkflowStep, ...]
    description: str = ""


@dataclass
class WorkflowJobState:
    """Persisted state for one workflow job."""

    job_id: str
    tenant_id: str
    workflow_name: str
    payload: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    status: str = WORKFLOW_STATUS_PENDING
    active_step: str | None = None
    completed_steps: list[str] = field(default_factory=list)
    attempts: dict[str, int] = field(default_factory=dict)
    error: str | None = None
    max_attempts: int = 3

    def mark_completed(self, step: str) -> None:
        """Record a completed step once, preserving first-completion order."""

        if step not in self.completed_steps:
            self.completed_steps.append(step)

    def next_attempt(self, step: str) -> int:
        """Increment and return the durable attempt counter for a step."""

        attempt = self.attempts.get(step, 0) + 1
        self.attempts[step] = attempt
        return attempt


@dataclass(frozen=True)
class WorkflowJobResult:
    """Result returned by a workflow runner."""

    success: bool
    state: WorkflowJobState
    error: str | None = None


class WorkflowJobStore:
    """Async persistence seam for workflow job state."""

    async def get(self, job_id: str) -> WorkflowJobState | None:
        """Return stored state for a job."""

        raise RuntimeError(f"WorkflowJobStore.get is not implemented for {type(self).__name__}")

    async def save(self, state: WorkflowJobState) -> None:
        """Persist a complete job-state snapshot."""

        raise RuntimeError(f"WorkflowJobStore.save is not implemented for {type(self).__name__}")

    async def find_by_idempotency_key(
        self,
        *,
        tenant_id: str,
        workflow_name: str,
        idempotency_key: str,
    ) -> WorkflowJobState | None:
        """Return an existing job for an idempotent workflow submission."""

        _ = (tenant_id, workflow_name, idempotency_key)
        return None


def _json_default(value: object) -> object:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, UUID):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _json_payload(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=_json_default)


class AsyncDBWorkflowJobStore(WorkflowJobStore):
    """Workflow job store backed by an async DB pool or connection."""

    def __init__(self, pool: Any) -> None:
        self.pool = pool

    async def get(self, job_id: str) -> WorkflowJobState | None:
        """Load one workflow job state by id."""

        async with _acquire_connection(self.pool) as conn:
            row = await conn.fetchrow(
                """
                SELECT job_id, tenant_id, workflow_name, status, active_step,
                       completed_steps, payload, metadata, attempts, error, max_attempts
                FROM rag_workflow_jobs
                WHERE job_id = $1
                """,
                job_id,
            )
        if row is None:
            return None
        return workflow_state_from_row(row)

    async def save(self, state: WorkflowJobState) -> None:
        """Upsert one complete workflow job-state snapshot."""

        async with _acquire_connection(self.pool) as conn:
            await conn.execute(
                """
                INSERT INTO rag_workflow_jobs (
                    job_id, tenant_id, workflow_name, status, active_step,
                    completed_steps, payload, metadata, attempts, error,
                    max_attempts, updated_at
                )
                VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7::jsonb, $8::jsonb,
                        $9::jsonb, $10, $11, TIMEZONE('utc', NOW()))
                ON CONFLICT (job_id) DO UPDATE SET
                    tenant_id = EXCLUDED.tenant_id,
                    workflow_name = EXCLUDED.workflow_name,
                    status = EXCLUDED.status,
                    active_step = EXCLUDED.active_step,
                    completed_steps = EXCLUDED.completed_steps,
                    payload = EXCLUDED.payload,
                    metadata = EXCLUDED.metadata,
                    attempts = EXCLUDED.attempts,
                    error = EXCLUDED.error,
                    max_attempts = EXCLUDED.max_attempts,
                    updated_at = EXCLUDED.updated_at
                """,
                state.job_id,
                state.tenant_id,
                state.workflow_name,
                state.status,
                state.active_step,
                _json_payload(state.completed_steps),
                _json_payload(state.payload),
                _json_payload(state.metadata),
                _json_payload(state.attempts),
                state.error,
                state.max_attempts,
            )

    async def find_by_idempotency_key(
        self,
        *,
        tenant_id: str,
        workflow_name: str,
        idempotency_key: str,
    ) -> WorkflowJobState | None:
        """Load a workflow job by tenant, name, and stored idempotency key."""

        async with _acquire_connection(self.pool) as conn:
            row = await conn.fetchrow(
                """
                SELECT job_id, tenant_id, workflow_name, status, active_step,
                       completed_steps, payload, metadata, attempts, error, max_attempts
                FROM rag_workflow_jobs
                WHERE tenant_id = $1
                  AND workflow_name = $2
                  AND metadata->>'idempotency_key' = $3
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                tenant_id,
                workflow_name,
                idempotency_key,
            )
        if row is None:
            return None
        return workflow_state_from_row(row)


class LocalDBWorkflowRunner:
    """Local durable workflow runner that resumes from persisted job state."""

    def __init__(
        self,
        *,
        job_store: WorkflowJobStore,
        definitions: Sequence[WorkflowDefinition] | None = None,
        default_max_attempts: int = 3,
        runtime_budget: RuntimeBudget | None = None,
    ) -> None:
        self.job_store = job_store
        self.definitions = {
            definition.name: definition
            for definition in (definitions or [default_cold_path_workflow_definition()])
        }
        self.default_max_attempts = default_max_attempts
        self.runtime_budget = runtime_budget or RuntimeBudget()
        self._semaphore = asyncio.Semaphore(self.runtime_budget.max_workflow_concurrency)

    async def run_workflow(
        self,
        workflow_name: str,
        payload: Mapping[str, Any],
        *,
        tenant_id: str,
        job_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        handlers: Mapping[str, WorkflowStepHandler] | None = None,
        resume: bool = True,
    ) -> WorkflowJobResult:
        """Run or resume a workflow using durable completed-step checkpoints."""

        async with self._semaphore:
            return await self._run_workflow_locked(
                workflow_name,
                payload,
                tenant_id=tenant_id,
                job_id=job_id,
                metadata=metadata,
                handlers=handlers,
                resume=resume,
            )

    async def submit_workflow(
        self,
        workflow_name: str,
        payload: Mapping[str, Any],
        *,
        tenant_id: str,
        job_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> WorkflowJobState:
        """Persist a pending local workflow job without starting external work."""

        existing = await self._existing_idempotent_job(
            tenant_id=tenant_id,
            workflow_name=workflow_name,
            idempotency_key=idempotency_key,
        )
        if existing is not None:
            return existing
        state_metadata = dict(metadata or {})
        if idempotency_key:
            state_metadata["idempotency_key"] = idempotency_key
        state = await self._load_or_create_state(
            job_id=job_id,
            tenant_id=tenant_id,
            workflow_name=workflow_name,
            payload=payload,
            metadata=state_metadata,
            resume=False,
        )
        return state

    async def get_status(self, job_id: str) -> WorkflowJobState | None:
        """Return durable local workflow status."""

        return await self.job_store.get(job_id)

    async def cancel_workflow(self, job_id: str, *, reason: str = "cancelled") -> WorkflowJobState:
        """Mark a local workflow job as cancelled."""

        state = await self._require_state(job_id)
        state.status = WORKFLOW_STATUS_CANCELLED
        state.active_step = None
        state.error = reason
        await self.job_store.save(state)
        return state

    async def retry_workflow(self, job_id: str) -> WorkflowJobState:
        """Reset a failed local workflow job to pending for a later run."""

        state = await self._require_state(job_id)
        state.status = WORKFLOW_STATUS_PENDING
        state.active_step = None
        state.error = None
        await self.job_store.save(state)
        return state

    async def _run_workflow_locked(
        self,
        workflow_name: str,
        payload: Mapping[str, Any],
        *,
        tenant_id: str,
        job_id: str | None,
        metadata: Mapping[str, Any] | None,
        handlers: Mapping[str, WorkflowStepHandler] | None,
        resume: bool,
    ) -> WorkflowJobResult:
        definition = self._definition(workflow_name)
        state = await self._load_or_create_state(
            job_id=job_id,
            tenant_id=tenant_id,
            workflow_name=workflow_name,
            payload=payload,
            metadata=metadata,
            resume=resume,
        )
        if resume and state.status == WORKFLOW_STATUS_COMPLETED:
            return WorkflowJobResult(success=True, state=state)

        active_handlers = dict(handlers or {})
        state.status = WORKFLOW_STATUS_RUNNING
        state.error = None
        await self.job_store.save(state)

        for step in definition.steps:
            if resume and step.name in state.completed_steps:
                continue
            error = await self._run_step(state, step, active_handlers)
            if error is not None:
                return WorkflowJobResult(success=False, state=state, error=error)

        state.status = WORKFLOW_STATUS_COMPLETED
        state.active_step = None
        state.error = None
        await self.job_store.save(state)
        return WorkflowJobResult(success=True, state=state)

    async def _load_or_create_state(
        self,
        *,
        job_id: str | None,
        tenant_id: str,
        workflow_name: str,
        payload: Mapping[str, Any],
        metadata: Mapping[str, Any] | None,
        resume: bool,
    ) -> WorkflowJobState:
        active_job_id = job_id or str(uuid4())
        existing = await self.job_store.get(active_job_id)
        if existing is not None and resume:
            return existing
        state = WorkflowJobState(
            job_id=active_job_id,
            tenant_id=tenant_id,
            workflow_name=workflow_name,
            payload=dict(payload),
            metadata=dict(metadata or {}),
            max_attempts=self.default_max_attempts,
        )
        await self.job_store.save(state)
        return state

    async def _run_step(
        self,
        state: WorkflowJobState,
        step: WorkflowStep,
        handlers: Mapping[str, WorkflowStepHandler],
    ) -> str | None:
        max_attempts = step.max_attempts or state.max_attempts
        attempt = state.next_attempt(step.name)
        state.status = WORKFLOW_STATUS_RUNNING
        state.active_step = step.name
        state.error = None
        await self.job_store.save(state)
        if attempt > max_attempts:
            error = f"workflow step {step.name} exceeded {max_attempts} attempts"
            await self._mark_failed(state, error)
            return error

        handler = handlers.get(step.name) or step.handler or _noop_step_handler
        try:
            output = await handler(state, step.name)
        except Exception as exc:
            error = str(exc)
            await self._mark_failed(state, error)
            return error

        if output:
            step_outputs = dict(state.metadata.get("step_outputs", {}))
            step_outputs[step.name] = dict(output)
            state.metadata["step_outputs"] = step_outputs
        state.mark_completed(step.name)
        state.active_step = None
        state.error = None
        await self.job_store.save(state)
        return None

    async def _mark_failed(self, state: WorkflowJobState, error: str) -> None:
        state.status = WORKFLOW_STATUS_FAILED
        state.error = error
        await self.job_store.save(state)

    def _definition(self, workflow_name: str) -> WorkflowDefinition:
        definition = self.definitions.get(workflow_name)
        if definition is None:
            raise ValueError(f"Unknown workflow definition: {workflow_name}")
        return definition

    async def _existing_idempotent_job(
        self,
        *,
        tenant_id: str,
        workflow_name: str,
        idempotency_key: str | None,
    ) -> WorkflowJobState | None:
        if not idempotency_key:
            return None
        return await self.job_store.find_by_idempotency_key(
            tenant_id=tenant_id,
            workflow_name=workflow_name,
            idempotency_key=idempotency_key,
        )

    async def _require_state(self, job_id: str) -> WorkflowJobState:
        state = await self.job_store.get(job_id)
        if state is None:
            raise ValueError(f"Unknown workflow job: {job_id}")
        return state


class TemporalWorkflowAdapter:
    """Optional Temporal adapter backed by durable ``rag_workflow_jobs`` state."""

    def __init__(
        self,
        *,
        job_store: WorkflowJobStore | None = None,
        client: Any | None = None,
        client_factory: Callable[[], Awaitable[Any]] | None = None,
        address: str = "",
        namespace: str = "default",
        task_queue: str = "triple-hybrid-rag",
        api_key: str = "",
        tls: bool = False,
        connect_timeout: float = 5.0,
        start_timeout: float = 5.0,
        workflow_run_timeout: float = 3600.0,
        workflow_execution_timeout: float = 86400.0,
    ) -> None:
        self.job_store = job_store
        self._client = client
        self._client_factory = client_factory
        self.address = address
        self.namespace = namespace
        self.task_queue = task_queue
        self.api_key = api_key
        self.tls = tls
        self.connect_timeout = connect_timeout
        self.start_timeout = start_timeout
        self.workflow_run_timeout = workflow_run_timeout
        self.workflow_execution_timeout = workflow_execution_timeout

    async def run_workflow(
        self,
        workflow_name: str,
        payload: Mapping[str, Any],
        *,
        tenant_id: str,
        job_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> WorkflowJobResult:
        """Submit a Temporal workflow, wait for completion, and persist the result."""

        state = await self.submit_workflow(
            workflow_name,
            payload,
            tenant_id=tenant_id,
            job_id=job_id,
            metadata=metadata,
            idempotency_key=idempotency_key,
        )
        return await self._wait_for_completion(state)

    async def submit_workflow(
        self,
        workflow_name: str,
        payload: Mapping[str, Any],
        *,
        tenant_id: str,
        job_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> WorkflowJobState:
        """Create a durable job before starting Temporal with the job id as workflow id."""

        store = self._require_store()
        existing = await self._existing_idempotent_job(
            tenant_id=tenant_id,
            workflow_name=workflow_name,
            idempotency_key=idempotency_key,
        )
        if existing is not None:
            return existing

        active_job_id = job_id or str(uuid4())
        state_metadata = dict(metadata or {})
        if idempotency_key:
            state_metadata["idempotency_key"] = idempotency_key
        state_metadata["temporal"] = {
            "namespace": self.namespace,
            "task_queue": self.task_queue,
            "workflow_id": active_job_id,
        }
        safe_payload = self._safe_payload(payload)
        state = WorkflowJobState(
            job_id=active_job_id,
            tenant_id=tenant_id,
            workflow_name=workflow_name,
            payload=safe_payload,
            metadata=state_metadata,
            status=WORKFLOW_STATUS_PENDING,
        )
        await store.save(state)

        try:
            client = await self._get_client()
            handle = await asyncio.wait_for(
                client.start_workflow(
                    workflow_name,
                    safe_payload,
                    id=active_job_id,
                    task_queue=self.task_queue,
                    retry_policy=self._retry_policy(),
                    run_timeout=timedelta(seconds=self.workflow_run_timeout),
                    execution_timeout=timedelta(seconds=self.workflow_execution_timeout),
                    memo={
                        "tenant_id": tenant_id,
                        "job_id": active_job_id,
                        "idempotency_key": idempotency_key or "",
                    },
                    search_attributes={"TenantId": [tenant_id], "WorkflowJobId": [active_job_id]},
                ),
                timeout=self.start_timeout,
            )
        except Exception as exc:
            await self._mark_failed(state, exc)
            raise RuntimeError(state.error or "Temporal workflow start failed") from exc
        temporal_metadata = dict(state.metadata.get("temporal", {}))
        temporal_metadata["run_id"] = str(getattr(handle, "run_id", ""))
        state.metadata["temporal"] = temporal_metadata
        state.status = WORKFLOW_STATUS_RUNNING
        await store.save(state)
        return state

    async def get_status(self, job_id: str) -> WorkflowJobState | None:
        """Return durable status, refreshing terminal state from Temporal when available."""

        store = self._require_store()
        state = await store.get(job_id)
        if state is None:
            return None
        if state.status in {
            WORKFLOW_STATUS_COMPLETED,
            WORKFLOW_STATUS_FAILED,
            WORKFLOW_STATUS_CANCELLED,
        }:
            return state
        try:
            description = await self._describe(job_id)
        except Exception as exc:
            state.metadata["temporal_status_error"] = self._safe_error(exc)
            await store.save(state)
            return state
        status_name = str(getattr(getattr(description, "status", None), "name", "")).lower()
        if status_name == "completed":
            state.status = WORKFLOW_STATUS_COMPLETED
            result = await self._workflow_result(job_id)
            if result is not None:
                state.metadata["result"] = result
        elif status_name in {"failed", "terminated", "timed_out"}:
            state.status = WORKFLOW_STATUS_FAILED
            state.error = status_name
        elif status_name == "canceled":
            state.status = WORKFLOW_STATUS_CANCELLED
            state.error = "cancelled"
        await store.save(state)
        return state

    async def cancel_workflow(self, job_id: str, *, reason: str = "cancelled") -> WorkflowJobState:
        """Cancel the Temporal run and persist the cancelled durable state."""

        store = self._require_store()
        state = await self._require_state(job_id)
        handle = await self._workflow_handle(job_id)
        await handle.cancel()
        state.status = WORKFLOW_STATUS_CANCELLED
        state.active_step = None
        state.error = reason
        await store.save(state)
        return state

    async def retry_workflow(self, job_id: str) -> WorkflowJobState:
        """Restart a failed/cancelled durable job with Temporal reuse policy if available."""

        store = self._require_store()
        state = await self._require_state(job_id)
        retry_count = int(state.metadata.get("retry_count") or 0) + 1
        state.metadata["retry_count"] = retry_count
        state.status = WORKFLOW_STATUS_PENDING
        state.active_step = None
        state.error = None
        await store.save(state)
        client = await self._get_client()
        handle = await client.start_workflow(
            state.workflow_name,
            self._safe_payload(state.payload),
            id=state.job_id,
            task_queue=self.task_queue,
            retry_policy=self._retry_policy(),
            id_reuse_policy=self._workflow_id_reuse_policy(),
            memo={"tenant_id": state.tenant_id, "job_id": state.job_id, "retry_count": retry_count},
        )
        temporal_metadata = dict(state.metadata.get("temporal", {}))
        temporal_metadata["run_id"] = str(getattr(handle, "run_id", ""))
        temporal_metadata["retry_count"] = retry_count
        state.metadata["temporal"] = temporal_metadata
        state.status = WORKFLOW_STATUS_RUNNING
        await store.save(state)
        return state

    async def readiness(self) -> dict[str, Any]:
        """Return timeout-bounded Temporal connectivity readiness."""

        configured = bool(self.address and self.namespace and self.task_queue)
        if not configured:
            return {"ready": False, "status": "not_configured", "configured": False}
        try:
            await self._get_client()
        except Exception as exc:
            return {
                "ready": False,
                "status": "unreachable",
                "configured": True,
                "error": self._safe_error(exc),
            }
        return {"ready": True, "status": "ready", "configured": True}

    async def _wait_for_completion(self, state: WorkflowJobState) -> WorkflowJobResult:
        store = self._require_store()
        try:
            result = await asyncio.wait_for(
                self._workflow_result(state.job_id),
                timeout=self.workflow_execution_timeout,
            )
        except Exception as exc:
            await self._mark_failed(state, exc)
            return WorkflowJobResult(success=False, state=state, error=state.error)

        state.status = WORKFLOW_STATUS_COMPLETED
        state.active_step = None
        state.error = None
        if result is not None:
            state.metadata["result"] = result
        await store.save(state)
        return WorkflowJobResult(success=True, state=state)

    async def _mark_failed(self, state: WorkflowJobState, exc: Exception) -> None:
        state.status = WORKFLOW_STATUS_FAILED
        state.active_step = None
        state.error = self._safe_error(exc)
        await self._require_store().save(state)

    def _require_store(self) -> WorkflowJobStore:
        if self.job_store is None:
            raise RuntimeError("Temporal workflow adapter requires a durable job store")
        return self.job_store

    async def _require_state(self, job_id: str) -> WorkflowJobState:
        state = await self._require_store().get(job_id)
        if state is None:
            raise ValueError(f"Unknown workflow job: {job_id}")
        return state

    async def _existing_idempotent_job(
        self,
        *,
        tenant_id: str,
        workflow_name: str,
        idempotency_key: str | None,
    ) -> WorkflowJobState | None:
        if not idempotency_key:
            return None
        return await self._require_store().find_by_idempotency_key(
            tenant_id=tenant_id,
            workflow_name=workflow_name,
            idempotency_key=idempotency_key,
        )

    async def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if self._client_factory is not None:
            self._client = await asyncio.wait_for(
                self._client_factory(), timeout=self.connect_timeout
            )
            return self._client
        if not self.address:
            raise RuntimeError("Temporal workflow adapter requires temporal_address")
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else None
        try:
            client_module = importlib.import_module("temporalio.client")
        except ImportError as exc:
            raise RuntimeError(
                "Temporal SDK is not installed; install temporalio or inject a client/client_factory"
            ) from exc
        self._client = await asyncio.wait_for(
            client_module.Client.connect(
                self.address,
                namespace=self.namespace,
                tls=self.tls,
                rpc_metadata=headers,
            ),
            timeout=self.connect_timeout,
        )
        return self._client

    async def _workflow_handle(self, job_id: str) -> Any:
        client = await self._get_client()
        return client.get_workflow_handle(job_id)

    async def _describe(self, job_id: str) -> Any:
        handle = await self._workflow_handle(job_id)
        return await handle.describe()

    async def _workflow_result(self, job_id: str) -> Any:
        handle = await self._workflow_handle(job_id)
        result_method = getattr(handle, "result", None)
        if result_method is None:
            return None
        result = result_method()
        if inspect.isawaitable(result):
            result = await result
        return self._safe_value(result)

    def _retry_policy(self) -> Any:
        try:
            common_module = importlib.import_module("temporalio.common")
        except ImportError:
            return None
        return common_module.RetryPolicy(maximum_attempts=3)

    def _workflow_id_reuse_policy(self) -> Any:
        try:
            common_module = importlib.import_module("temporalio.common")
        except ImportError:
            return None
        return common_module.WorkflowIDReusePolicy.ALLOW_DUPLICATE_FAILED_ONLY

    def _safe_payload(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return dict(self._safe_value(dict(payload)))

    def _safe_value(self, value: Any) -> Any:
        if isinstance(value, Mapping):
            return {
                str(key): self._redacted_value(str(key), nested_value)
                for key, nested_value in value.items()
            }
        if isinstance(value, list):
            return [self._safe_value(item) for item in value]
        if isinstance(value, tuple):
            return [self._safe_value(item) for item in value]
        if isinstance(value, str) and self.api_key and value == self.api_key:
            return "[REDACTED]"
        return value

    def _redacted_value(self, key: str, value: Any) -> Any:
        secret_markers = ("api_key", "apikey", "authorization", "bearer", "password", "secret", "token")
        if any(marker in key.lower() for marker in secret_markers):
            return "[REDACTED]"
        return self._safe_value(value)

    def _safe_error(self, exc: Exception) -> str:
        message = str(exc)
        if self.api_key:
            message = message.replace(self.api_key, "[REDACTED]")
        return message


def default_cold_path_workflow_definition() -> WorkflowDefinition:
    """Return the contract-level cold-path workflow definition."""

    return WorkflowDefinition(
        name="cold_path",
        description="Parse, OCR, chunk, embed, store, extract, resolve, promote, summarize, reindex, repair, and delete.",
        steps=tuple(WorkflowStep(name=step) for step in COLD_PATH_JOB_STEPS),
    )


def workflow_state_from_row(row: Mapping[str, Any]) -> WorkflowJobState:
    """Build ``WorkflowJobState`` from an async DB row."""

    return WorkflowJobState(
        job_id=str(row["job_id"]),
        tenant_id=str(row["tenant_id"]),
        workflow_name=str(row["workflow_name"]),
        status=str(_row_get(row, "status") or WORKFLOW_STATUS_PENDING),
        active_step=_row_get(row, "active_step"),
        completed_steps=list(_decode_json(_row_get(row, "completed_steps"), [])),
        payload=dict(_decode_json(_row_get(row, "payload"), {})),
        metadata=dict(_decode_json(_row_get(row, "metadata"), {})),
        attempts={
            str(key): int(value)
            for key, value in _decode_json(_row_get(row, "attempts"), {}).items()
        },
        error=_row_get(row, "error"),
        max_attempts=int(_row_get(row, "max_attempts") or 3),
    )


async def _noop_step_handler(
    state: WorkflowJobState,
    step: str,
) -> Mapping[str, Any] | None:
    _ = (state, step)
    return None


def _decode_json(value: Any, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, str):
        return json.loads(value)
    return value


def _row_get(row: Mapping[str, Any], key: str) -> Any:
    try:
        return row[key]
    except KeyError:
        return None


@asynccontextmanager
async def _acquire_connection(pool: Any) -> AsyncIterator[Any]:
    if hasattr(pool, "acquire"):
        async with pool.acquire() as conn:
            yield conn
        return
    yield pool

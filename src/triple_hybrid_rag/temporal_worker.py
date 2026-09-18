"""Optional Temporal worker for durable database-backed workflows."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from typing import TYPE_CHECKING, Any, NoReturn, cast
from uuid import uuid4

import asyncpg

from triple_hybrid_rag.tenant import TenantScopedPool
from triple_hybrid_rag.workflows import (
    AsyncDBWorkflowJobStore,
    LocalDBWorkflowRunner,
    WorkflowDefinition,
    WorkflowJobResult,
    default_cold_path_workflow_definition,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from temporalio.client import Client
    from temporalio.worker import Worker

_TEMPORAL_SDK_IMPORT_ERROR: ImportError | None = None
_temporal_activity: Any | None
_temporal_workflow: Any | None
_temporal_retry_policy: Any | None
_temporal_application_error: Any | None
try:
    from temporalio import activity, workflow
    from temporalio.common import RetryPolicy
    from temporalio.exceptions import ApplicationError

    _temporal_activity = activity
    _temporal_workflow = workflow
    _temporal_retry_policy = RetryPolicy
    _temporal_application_error = ApplicationError
except ImportError as exc:  # pragma: no cover - exercised in base-install tests
    _TEMPORAL_SDK_IMPORT_ERROR = exc
    _temporal_activity = None
    _temporal_workflow = None
    _temporal_retry_policy = None
    _temporal_application_error = None

_TEMPORAL_SDK_MISSING_MESSAGE = (
    "Temporal SDK is not installed; install the optional agents extra "
    "or install temporalio to create a Temporal worker"
)


def _raise_missing_temporal_sdk() -> NoReturn:
    raise RuntimeError(_TEMPORAL_SDK_MISSING_MESSAGE) from None


RUN_DB_WORKFLOW_ACTIVITY = "triple_hybrid_rag.run_db_workflow"


@dataclass(frozen=True)
class TemporalDBWorkflowInput:
    """Serializable input passed from Temporal workflow history to DB activities."""

    job_id: str
    tenant_id: str
    workflow_name: str
    payload: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    idempotency_key: str = ""

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> TemporalDBWorkflowInput:
        return cls(
            job_id=str(raw["job_id"]),
            tenant_id=str(raw["tenant_id"]),
            workflow_name=str(raw["workflow_name"]),
            payload=dict(raw.get("payload") or {}),
            metadata=dict(raw.get("metadata") or {}),
            idempotency_key=str(raw.get("idempotency_key") or ""),
        )


class ColdPathTemporalWorkflow:
    """Deterministic Temporal workflow that delegates database work to an activity."""

    async def run(self, raw: Mapping[str, Any]) -> dict[str, Any]:
        activity_timeout_seconds = float(raw.get("activity_start_to_close_seconds", 1800.0))
        retry_initial_interval_seconds = float(raw.get("activity_retry_initial_seconds", 1.0))
        retry_maximum_interval_seconds = float(raw.get("activity_retry_maximum_seconds", 60.0))
        retry_maximum_attempts = int(raw.get("activity_max_attempts", 3))
        if (
            _temporal_workflow is None
            or _temporal_retry_policy is None
            or _temporal_application_error is None
        ):
            _raise_missing_temporal_sdk()
        temporal_workflow = _temporal_workflow
        retry_policy_type = _temporal_retry_policy
        result = await temporal_workflow.execute_activity(
            RUN_DB_WORKFLOW_ACTIVITY,
            dict(raw),
            start_to_close_timeout=timedelta(seconds=activity_timeout_seconds),
            retry_policy=retry_policy_type(
                initial_interval=timedelta(seconds=retry_initial_interval_seconds),
                maximum_interval=timedelta(seconds=retry_maximum_interval_seconds),
                maximum_attempts=retry_maximum_attempts,
            ),
        )
        result_dict = cast(dict[str, Any], result)
        if result_dict.get("success") is False:
            raise _temporal_application_error(
                str(result_dict.get("error") or "Temporal DB workflow failed"),
                result_dict,
                type="TripleHybridRAGWorkflowFailed",
                non_retryable=True,
            )
        return result_dict


class TemporalDBWorkflowActivities:
    """Temporal activities that execute durable workflow steps through PostgreSQL."""

    def __init__(
        self,
        *,
        dsn: str | None = None,
        pool: asyncpg.Pool | None = None,
        definitions: Sequence[WorkflowDefinition] | None = None,
        lease_owner: str = "temporal-worker",
        lease_ttl: timedelta = timedelta(minutes=5),
    ) -> None:
        if pool is None and not dsn:
            raise ValueError("TemporalDBWorkflowActivities requires a pool or dsn")
        self._dsn = dsn
        self._pool = pool
        self._owns_pool = False
        self._definitions = tuple(definitions or (default_cold_path_workflow_definition(),))
        self._lease_owner = lease_owner
        self._lease_ttl = lease_ttl

    async def run_db_workflow(self, raw: Mapping[str, Any]) -> dict[str, Any]:
        request = TemporalDBWorkflowInput.from_mapping(raw)
        pool = await self._pool_or_connect()
        runner = LocalDBWorkflowRunner(
            job_store=AsyncDBWorkflowJobStore(TenantScopedPool(pool, request.tenant_id)),
            definitions=self._definitions,
            lease_owner=f"{self._lease_owner}:{uuid4()}",
            lease_ttl=self._lease_ttl,
        )
        result = await runner.run_workflow(
            request.workflow_name,
            request.payload,
            tenant_id=request.tenant_id,
            job_id=request.job_id,
            metadata=request.metadata,
            idempotency_key=request.idempotency_key or None,
        )
        return workflow_result_to_record(result)

    async def close(self) -> None:
        if self._pool is not None and self._owns_pool:
            await self._pool.close()
            self._pool = None
            self._owns_pool = False

    async def _pool_or_connect(self) -> asyncpg.Pool:
        if self._pool is not None:
            return self._pool
        if not self._dsn:
            raise RuntimeError("Temporal activity database DSN is not configured")
        self._pool = await asyncpg.create_pool(self._dsn, min_size=1, max_size=2)
        self._owns_pool = True
        return self._pool


if _temporal_workflow is not None:
    ColdPathTemporalWorkflow.run = _temporal_workflow.run(  # type: ignore[method-assign]
        ColdPathTemporalWorkflow.run
    )
    ColdPathTemporalWorkflow = cast(  # type: ignore[misc]
        Any, _temporal_workflow.defn(name="cold_path")(ColdPathTemporalWorkflow)
    )

if _temporal_activity is not None:
    TemporalDBWorkflowActivities.run_db_workflow = _temporal_activity.defn(  # type: ignore[method-assign]
        name=RUN_DB_WORKFLOW_ACTIVITY
    )(TemporalDBWorkflowActivities.run_db_workflow)


def workflow_result_to_record(result: WorkflowJobResult) -> dict[str, Any]:
    state = result.state
    return {
        "success": result.success,
        "error": result.error,
        "state": {
            "job_id": state.job_id,
            "tenant_id": state.tenant_id,
            "workflow_name": state.workflow_name,
            "status": state.status,
            "active_step": state.active_step,
            "completed_steps": list(state.completed_steps),
            "attempts": dict(state.attempts),
            "metadata": dict(state.metadata),
            "error": state.error,
            "checkpoint_version": state.checkpoint_version,
        },
    }


def create_temporal_db_worker(
    client: Client,
    *,
    task_queue: str,
    activities: TemporalDBWorkflowActivities,
    graceful_shutdown_timeout: timedelta = timedelta(0),
) -> Worker:
    """Build the optional SDK worker without importing it from normal workflow paths."""

    if _TEMPORAL_SDK_IMPORT_ERROR is not None:
        _raise_missing_temporal_sdk()
    try:
        from temporalio.worker import Worker as TemporalWorker
        from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner
    except ImportError:
        _raise_missing_temporal_sdk()

    default_runner = SandboxedWorkflowRunner()
    workflow_runner = SandboxedWorkflowRunner(
        restrictions=default_runner.restrictions.with_passthrough_modules(
            "triple_hybrid_rag",
            "triple_hybrid_rag.temporal_worker",
        )
    )
    return TemporalWorker(
        client,
        task_queue=task_queue,
        workflows=[ColdPathTemporalWorkflow],
        activities=[activities.run_db_workflow],
        workflow_runner=workflow_runner,
        graceful_shutdown_timeout=graceful_shutdown_timeout,
    )


__all__ = [
    "ColdPathTemporalWorkflow",
    "RUN_DB_WORKFLOW_ACTIVITY",
    "TemporalDBWorkflowActivities",
    "TemporalDBWorkflowInput",
    "create_temporal_db_worker",
    "workflow_result_to_record",
]

"""Authenticated durable workforce API router."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import math
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol, cast

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field, field_validator

from triple_hybrid_rag.agents.execution_binding import (
    configuration_fingerprint,
    interrupted_elapsed_ms,
)
from triple_hybrid_rag.agents.workforce import (
    WorkforceAgentResult,
    WorkforceRunResult,
    WorkforceTask,
    WorkforceTaskType,
)
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.policy import RuntimeBudget
from triple_hybrid_rag.tenant import TenantScopedPool
from triple_hybrid_rag.workflows import (
    AsyncDBWorkflowJobStore,
    LocalDBWorkflowRunner,
    WorkflowConflictError,
    WorkflowDefinition,
    WorkflowJobState,
    WorkflowStep,
)

WORKFORCE_WORKFLOW_NAME = "agent_workforce"
WORKFORCE_EXECUTE_STEP = "execute_workforce"


class WorkforceExecutorProtocol(Protocol):
    async def run(
        self,
        tasks: Sequence[WorkforceTask],
        *,
        run_id: str,
        completed_results: Mapping[str, Mapping[str, object]] | None = None,
        on_task_result: Callable[[WorkforceAgentResult], None | Awaitable[None]] | None = None,
        budget_state: Mapping[str, int] | None = None,
        on_budget_update: Callable[[Mapping[str, int]], None | Awaitable[None]] | None = None,
    ) -> WorkforceRunResult: ...


WorkforceExecutorFactory = Callable[
    ..., WorkforceExecutorProtocol | Awaitable[WorkforceExecutorProtocol]
]


@dataclass(frozen=True)
class AuthorizedWorkforceContext:
    """Server-resolved workforce request context."""

    config: RAGConfig
    tenant_id: str
    subject_id: str
    pool: Any | None = None
    workflow_pool: Any | None = None
    collection: str = "general"
    executor: WorkforceExecutorProtocol | None = None
    executor_factory: WorkforceExecutorFactory | None = None
    runner: LocalDBWorkflowRunner | None = None
    provider_metadata: Mapping[str, Any] | None = None


AuthorizeWorkforceRequest = Callable[
    [Request], AuthorizedWorkforceContext | Awaitable[AuthorizedWorkforceContext]
]


class WorkforceTaskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(min_length=1, max_length=120)
    task_type: WorkforceTaskType
    objective: str = Field(min_length=1, max_length=2000)
    content: str = Field(default="", max_length=20_000)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("task_id")
    @classmethod
    def _task_id_safe(cls, value: str) -> str:
        task_id = value.strip()
        if not task_id:
            raise ValueError("task_id is required")
        if not all(char.isalnum() or char in "_.:-" for char in task_id):
            raise ValueError(
                "task_id may only contain letters, digits, underscore, dot, colon, or dash"
            )
        return task_id


class WorkforceRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tasks: list[WorkforceTaskRequest] = Field(min_length=1, max_length=16)
    collection: str = Field(default="general", min_length=1, max_length=120)
    job_id: str | None = Field(default=None, min_length=1, max_length=160)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=240)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("tasks")
    @classmethod
    def _unique_tasks(cls, tasks: list[WorkforceTaskRequest]) -> list[WorkforceTaskRequest]:
        if len({task.task_id for task in tasks}) != len(tasks):
            raise ValueError("task IDs must be unique")
        return tasks

    @field_validator("job_id", "idempotency_key")
    @classmethod
    def _id_values_safe(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            return None
        if not all(char.isalnum() or char in "_.:-" for char in stripped):
            raise ValueError(
                "identifier may only contain letters, digits, underscore, dot, colon, or dash"
            )
        return stripped


def build_workforce_router(
    authorize_request: AuthorizeWorkforceRequest | None = None,
    *,
    executor_factory: WorkforceExecutorFactory | None = None,
) -> APIRouter:
    """Build the public ``/v1/agents/workforce`` router."""

    api = APIRouter(prefix="/v1/agents/workforce", tags=["agents", "workforce"])

    async def context_dependency(request: Request) -> AuthorizedWorkforceContext:
        callback = authorize_request or getattr(
            request.app.state, "workforce_authorize_request", None
        )
        if callback is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Workforce API is not mounted with an authorization dependency",
            )
        raw = callback(request)
        context = await raw if inspect.isawaitable(raw) else raw
        if not isinstance(context, AuthorizedWorkforceContext):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Workforce authorization dependency returned an invalid context",
            )
        _validate_context(context)
        return context

    @api.post("", status_code=status.HTTP_201_CREATED)
    async def run_workforce_endpoint(body: WorkforceRunRequest, request: Request) -> dict[str, Any]:
        context = await context_dependency(request)
        context = _context_with_collection(context, body.collection)
        _ensure_workforce_enabled(context)
        payload = _workflow_payload(body, context)
        runner = _runner_for_context(context)
        job_id = body.job_id or _stable_job_id(context, payload)
        payload_hash = _payload_hash(payload)
        await _reject_conflicting_submission(
            runner,
            tenant_id=context.tenant_id,
            job_id=job_id,
            idempotency_key=body.idempotency_key,
            payload_hash=payload_hash,
        )
        try:
            result = await runner.run_workflow(
                WORKFORCE_WORKFLOW_NAME,
                payload,
                tenant_id=context.tenant_id,
                job_id=job_id,
                metadata={
                    "subject_id": context.subject_id,
                    "collection": context.collection,
                    "request_metadata": _json_safe(body.metadata),
                    "payload_hash": payload_hash,
                },
                handlers={
                    WORKFORCE_EXECUTE_STEP: _handler_for_context(
                        context, executor_factory, runner=runner
                    )
                },
                resume=True,
                idempotency_key=body.idempotency_key or _stable_idempotency_key(context, payload),
            )
        except WorkflowConflictError as exc:
            raise _workflow_conflict_http_exception(exc) from exc
        if result.success:
            return _response_from_state(result.state)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=_response_from_state(result.state, reason="workforce_execution_failed"),
        )

    @api.get("/{job_id}")
    async def get_workforce_job_endpoint(job_id: str, request: Request) -> dict[str, Any]:
        context = await context_dependency(request)
        _ensure_workforce_enabled(context)
        state = await _load_workforce_state(_runner_for_context(context), context, job_id)
        return _response_from_state(state)

    @api.post("/{job_id}/resume")
    async def resume_workforce_job_endpoint(job_id: str, request: Request) -> dict[str, Any]:
        context = await context_dependency(request)
        _ensure_workforce_enabled(context)
        runner = _runner_for_context(context)
        state = await _load_workforce_state(runner, context, job_id)
        if state.status in {"completed", "cancelled"}:
            return _response_from_state(state)
        resumed_context = _context_with_collection(
            context, str(state.payload.get("collection") or context.collection)
        )
        try:
            result = await runner.run_workflow(
                WORKFORCE_WORKFLOW_NAME,
                state.payload,
                tenant_id=context.tenant_id,
                job_id=state.job_id,
                metadata=state.metadata,
                handlers={
                    WORKFORCE_EXECUTE_STEP: _handler_for_context(
                        resumed_context, executor_factory, runner=runner
                    )
                },
                resume=True,
                idempotency_key=None,
            )
        except WorkflowConflictError as exc:
            raise _workflow_conflict_http_exception(exc) from exc
        if result.success:
            return _response_from_state(result.state)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=_response_from_state(result.state, reason="workforce_execution_failed"),
        )

    return api


router = build_workforce_router()


def _validate_context(context: AuthorizedWorkforceContext) -> None:
    if not context.tenant_id.strip():
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Tenant is required")
    if not context.subject_id.strip():
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Subject is required")
    if context.pool is None and context.runner is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Workforce API requires a durable workflow store",
        )


def _ensure_workforce_enabled(context: AuthorizedWorkforceContext) -> None:
    if not bool(getattr(context.config, "rag_agentic_rag_enabled", False)):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Workforce API requires rag_agentic_rag_enabled",
        )


def _payload_hash(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()


async def _load_workforce_state(
    runner: LocalDBWorkflowRunner, context: AuthorizedWorkforceContext, job_id: str
) -> WorkflowJobState:
    state = await runner.get_status(job_id, tenant_id=context.tenant_id)
    if state is None or state.workflow_name != WORKFORCE_WORKFLOW_NAME:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Workforce job not found")
    return state


async def _reject_conflicting_submission(
    runner: LocalDBWorkflowRunner,
    *,
    tenant_id: str,
    job_id: str,
    idempotency_key: str | None,
    payload_hash: str,
) -> None:
    existing = await runner.get_status(job_id, tenant_id=tenant_id)
    if existing is not None and existing.workflow_name != WORKFORCE_WORKFLOW_NAME:
        raise _workflow_conflict_http_exception(
            WorkflowConflictError(
                reason="job_id_conflict",
                job_id=existing.job_id,
                existing_workflow_name=existing.workflow_name,
                requested_workflow_name=WORKFORCE_WORKFLOW_NAME,
            )
        )
    if existing is not None:
        _reject_if_payload_hash_differs(existing, payload_hash, conflict="job_id_conflict")
    if idempotency_key:
        existing_for_key = await runner.job_store.find_by_idempotency_key(
            tenant_id=tenant_id,
            workflow_name=WORKFORCE_WORKFLOW_NAME,
            idempotency_key=idempotency_key,
        )
        if existing_for_key is not None:
            _reject_if_payload_hash_differs(
                existing_for_key, payload_hash, conflict="idempotency_key_conflict"
            )


def _workflow_conflict_http_exception(exc: WorkflowConflictError) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail={
            "reason": exc.reason,
            "job_id": exc.job_id,
            "workflow_name": exc.existing_workflow_name,
        },
    )


def _reject_if_payload_hash_differs(
    state: WorkflowJobState, payload_hash: str, *, conflict: str
) -> None:
    existing_hash = state.metadata.get("payload_hash") or _payload_hash(state.payload)
    if existing_hash != payload_hash:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "reason": conflict,
                "job_id": state.job_id,
                "status": state.status,
            },
        )


def _context_with_collection(
    context: AuthorizedWorkforceContext, collection: str
) -> AuthorizedWorkforceContext:
    if collection == context.collection:
        return context
    return AuthorizedWorkforceContext(
        config=context.config,
        tenant_id=context.tenant_id,
        subject_id=context.subject_id,
        pool=context.pool,
        workflow_pool=context.workflow_pool,
        collection=collection,
        executor=context.executor,
        executor_factory=context.executor_factory,
        runner=context.runner,
        provider_metadata=context.provider_metadata,
    )


def _runner_for_context(context: AuthorizedWorkforceContext) -> LocalDBWorkflowRunner:
    if context.runner is not None:
        return context.runner
    workflow_pool = context.workflow_pool or context.pool
    if workflow_pool is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Workforce API requires a durable workflow store",
        )
    if hasattr(workflow_pool, "acquire") and not hasattr(workflow_pool, "for_tenant"):
        workflow_pool = TenantScopedPool(workflow_pool, context.tenant_id)
    return LocalDBWorkflowRunner(
        job_store=AsyncDBWorkflowJobStore(workflow_pool),
        definitions=[
            WorkflowDefinition(
                name=WORKFORCE_WORKFLOW_NAME,
                steps=(WorkflowStep(WORKFORCE_EXECUTE_STEP),),
                description="Durable tenant-scoped workforce execution.",
            )
        ],
    )


def _handler_for_context(
    context: AuthorizedWorkforceContext,
    router_executor_factory: WorkforceExecutorFactory | None,
    *,
    runner: LocalDBWorkflowRunner,
) -> Callable[[WorkflowJobState, str], Awaitable[Mapping[str, Any]]]:
    async def execute(state: WorkflowJobState, _step: str) -> Mapping[str, Any]:
        if state.payload.get("subject_id") != context.subject_id:
            raise RuntimeError("workforce resume subject does not match original execution")
        binding = configuration_fingerprint(context.config)
        stored_binding = state.metadata.get("configuration_fingerprint")
        if stored_binding is None and (
            sum(state.attempts.values()) > 1
            or state.completed_steps
            or state.metadata.get("workforce_task_results")
        ):
            raise RuntimeError(
                "workforce legacy execution has no configuration binding; submit a new execution"
            )
        if stored_binding is not None and stored_binding != binding:
            raise RuntimeError("workforce configuration changed; submit a new execution")
        state.metadata["configuration_fingerprint"] = binding
        resumed = bool(
            sum(state.attempts.values()) > 1
            or state.completed_steps
            or state.metadata.get("workforce_task_results")
            or state.metadata.get("workforce_started_at")
        )
        budget_state = _budget_from_state(state)
        if resumed and set(budget_state) != {"llm_calls", "tool_calls", "elapsed_ms"}:
            raise RuntimeError("workforce durable budget is incomplete; submit a new execution")
        budget_state = {
            key: budget_state.get(key, 0) for key in ("llm_calls", "tool_calls", "elapsed_ms")
        }
        prior_start = state.metadata.get("workforce_started_at")
        if prior_start is not None:
            budget_state["elapsed_ms"] = max(
                budget_state.get("elapsed_ms", 0),
                interrupted_elapsed_ms(
                    prior_start, state.metadata.get("workforce_started_elapsed_ms")
                ),
            )
        elapsed_ms = budget_state.get("elapsed_ms", 0)
        remaining_ms = RuntimeBudget.from_config(context.config).max_latency_ms - elapsed_ms
        if remaining_ms <= 0:
            raise RuntimeError("workforce latency budget exhausted")
        state.metadata["workforce_budget_state"] = budget_state
        state.metadata["workforce_started_at"] = datetime.now(UTC).isoformat()
        state.metadata["workforce_started_elapsed_ms"] = elapsed_ms
        await runner.job_store.save(state)
        started = time.monotonic()
        tasks = _tasks_from_payload(state.payload)
        executor = await _executor_for_context(context, router_executor_factory)
        task_results = _task_results_from_state(state)
        save_lock = asyncio.Lock()

        async def persist_budget(update: Mapping[str, int]) -> None:
            async with save_lock:
                previous = _budget_from_state(state)
                validated = _validated_budget(update)
                state.metadata["workforce_budget_state"] = {
                    key: max(previous.get(key, 0), validated.get(key, 0))
                    for key in {"llm_calls", "tool_calls", "elapsed_ms"}
                }
                await runner.job_store.save(state)

        async def persist_task_result(result: WorkforceAgentResult) -> None:
            async with save_lock:
                task_results[result.task_id] = result.to_dict()
                state.metadata["workforce_task_results"] = task_results
                await runner.job_store.save(state)

        try:
            async with asyncio.timeout(remaining_ms / 1000):
                result = await executor.run(
                    tasks,
                    run_id=state.job_id,
                    completed_results=task_results,
                    on_task_result=persist_task_result,
                    budget_state=budget_state,
                    on_budget_update=persist_budget,
                )
        finally:
            async with save_lock:
                current = _budget_from_state(state)
                current["elapsed_ms"] = max(
                    current.get("elapsed_ms", 0),
                    elapsed_ms + math.ceil((time.monotonic() - started) * 1000),
                )
                state.metadata["workforce_budget_state"] = current
                state.metadata.pop("workforce_started_at", None)
                state.metadata.pop("workforce_started_elapsed_ms", None)
                await runner.job_store.save(state)
        payload = result.to_dict()
        for item in payload.get("results", []):
            if isinstance(item, Mapping):
                task_results[str(item.get("task_id") or "")] = dict(item)
        state.metadata["workforce_task_results"] = task_results
        state.metadata["workforce_result_metadata"] = dict(payload.get("metadata") or {})
        await persist_budget(
            {
                key: payload.get("metadata", {}).get(key, 0)
                for key in {"llm_calls", "tool_calls", "elapsed_ms"}
            }
        )
        await runner.job_store.save(state)
        if not payload.get("success"):
            raise RuntimeError(_first_error(payload) or "workforce execution failed")
        return {"result": _aggregate_task_results(state, tasks)}

    return execute


async def _executor_for_context(
    context: AuthorizedWorkforceContext,
    router_executor_factory: WorkforceExecutorFactory | None,
) -> WorkforceExecutorProtocol:
    if context.executor is not None:
        return context.executor
    factory = context.executor_factory or router_executor_factory
    if factory is None:
        raise RuntimeError("dependency_unavailable: workforce executor is not configured")
    raw = factory(
        config=context.config,
        tenant_id=context.tenant_id,
        collection=context.collection,
        pool=context.pool,
        subject_id=context.subject_id,
        metadata=dict(context.provider_metadata or {}),
    )
    return await raw if inspect.isawaitable(raw) else raw


def _workflow_payload(
    body: WorkforceRunRequest, context: AuthorizedWorkforceContext
) -> dict[str, Any]:
    return {
        "tenant_id": context.tenant_id,
        "subject_id": context.subject_id,
        "collection": body.collection,
        "tasks": [task.model_dump(mode="json") for task in body.tasks],
        "metadata": _json_safe(body.metadata),
    }


def _tasks_from_payload(payload: Mapping[str, Any]) -> tuple[WorkforceTask, ...]:
    tasks = payload.get("tasks")
    if not isinstance(tasks, Sequence) or isinstance(tasks, (str, bytes)):
        raise ValueError("workforce workflow payload is missing tasks")
    if not all(isinstance(item, Mapping) for item in tasks):
        raise ValueError("workforce workflow payload contains malformed tasks")
    parsed = tuple(
        WorkforceTask(
            task_id=str(cast(Mapping[str, Any], item).get("task_id") or ""),
            task_type=str(cast(Mapping[str, Any], item).get("task_type") or ""),
            objective=str(cast(Mapping[str, Any], item).get("objective") or ""),
            content=str(cast(Mapping[str, Any], item).get("content") or ""),
            metadata=dict(cast(Mapping[str, Any], item).get("metadata") or {}),
        )
        for item in tasks
    )
    if not parsed:
        raise ValueError("workforce workflow payload is missing tasks")
    return parsed


def _task_results_from_state(state: WorkflowJobState) -> dict[str, Any]:
    value = state.metadata.get("workforce_task_results")
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError("workforce task checkpoint is malformed")
    return dict(value)


def _validated_budget(value: object) -> dict[str, int]:
    if not isinstance(value, Mapping) or any(
        key not in {"llm_calls", "tool_calls", "elapsed_ms"} or type(count) is not int or count < 0
        for key, count in value.items()
    ):
        raise ValueError("workforce checkpoint budget must contain nonnegative integers")
    return dict(value)


def _budget_from_state(state: WorkflowJobState) -> dict[str, int]:
    return _validated_budget(state.metadata.get("workforce_budget_state", {}))


def _aggregate_task_results(
    state: WorkflowJobState, tasks: Sequence[WorkforceTask]
) -> dict[str, Any]:
    task_results = _task_results_from_state(state)
    ordered_results = [
        dict(result)
        for task in tasks
        if isinstance((result := task_results.get(task.normalized_task_id)), Mapping)
    ]
    return {
        "success": len(ordered_results) == len(tasks)
        and all(result.get("success") is True for result in ordered_results),
        "results": ordered_results,
        "metadata": {
            **dict(state.metadata.get("workforce_result_metadata") or {}),
            "completed_task_ids": [
                str(result.get("task_id"))
                for result in ordered_results
                if result.get("success") is True
            ],
            "task_count": len(tasks),
        },
    }


def _stable_idempotency_key(context: AuthorizedWorkforceContext, payload: Mapping[str, Any]) -> str:
    digest = hashlib.sha256(
        json.dumps(
            {"tenant_id": context.tenant_id, "payload": payload},
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
    ).hexdigest()
    return f"workforce:{digest}"


def _stable_job_id(context: AuthorizedWorkforceContext, payload: Mapping[str, Any]) -> str:
    return "workforce-" + _stable_idempotency_key(context, payload).rsplit(":", 1)[-1][:24]


def _response_from_state(state: WorkflowJobState, *, reason: str | None = None) -> dict[str, Any]:
    step_outputs = dict(state.metadata.get("step_outputs", {}) or {})
    result = dict(step_outputs.get(WORKFORCE_EXECUTE_STEP, {}) or {}).get("result")
    if not result and _task_results_from_state(state):
        try:
            result = _aggregate_task_results(state, _tasks_from_payload(state.payload))
        except ValueError:
            result = {}
    response: dict[str, Any] = {
        "api_version": "v1",
        "tenant_id": state.tenant_id,
        "job": {
            "job_id": state.job_id,
            "tenant_id": state.tenant_id,
            "workflow_name": state.workflow_name,
            "status": state.status,
            "active_step": state.active_step,
            "completed_steps": list(state.completed_steps),
        },
        "result": result or {},
        "metadata": {
            "subject_id": state.metadata.get("subject_id") or state.payload.get("subject_id"),
            "collection": state.metadata.get("collection") or state.payload.get("collection"),
            "idempotency_key": state.metadata.get("idempotency_key"),
        },
        "error": state.error,
    }
    if reason:
        response["reason"] = reason
    return response


def _first_error(payload: Mapping[str, Any]) -> str | None:
    results = payload.get("results")
    if isinstance(results, Sequence) and not isinstance(results, (str, bytes)):
        for item in results:
            if isinstance(item, Mapping) and item.get("error"):
                return str(item["error"])
    return None


def _json_safe(value: Any) -> Any:
    return json.loads(json.dumps(value, sort_keys=True, default=str))


__all__ = [
    "AuthorizedWorkforceContext",
    "WORKFORCE_WORKFLOW_NAME",
    "WorkforceRunRequest",
    "WorkforceTaskRequest",
    "build_workforce_router",
    "router",
]

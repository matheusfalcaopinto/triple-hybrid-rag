"""Authenticated durable autonomous orchestration-loop API router."""

from __future__ import annotations

import hashlib
import inspect
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, cast

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field, field_validator

from triple_hybrid_rag.agents.execution_binding import configuration_fingerprint
from triple_hybrid_rag.agents.orchestration_runtime import (
    DurableOrchestrationRuntime,
    OrchestrationRuntimeRequest,
    initial_orchestration_queue,
)
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.workflows import (
    WORKFLOW_STATUS_CANCELLED,
    WORKFLOW_STATUS_COMPLETED,
    WORKFLOW_STATUS_FAILED,
    AsyncDBWorkflowJobStore,
    LocalDBWorkflowRunner,
    WorkflowConflictError,
    WorkflowDefinition,
    WorkflowJobState,
    WorkflowStep,
)

ORCHESTRATION_WORKFLOW_NAME = "autonomous_orchestration_loop"
ORCHESTRATION_STEP_PREFIX = "loop_iteration_"
_TERMINAL_WORKFLOW_STATUSES = {
    WORKFLOW_STATUS_CANCELLED,
    WORKFLOW_STATUS_COMPLETED,
    WORKFLOW_STATUS_FAILED,
}


OrchestrationRuntimeFactory = Callable[..., DurableOrchestrationRuntime]
OrchestrationProviderFactory = Callable[..., object]


@dataclass(frozen=True)
class AuthorizedOrchestrationContext:
    """Server-resolved context for autonomous loop requests."""

    config: RAGConfig
    tenant_id: str
    subject_id: str
    pool: Any | None = None
    workflow_pool: Any | None = None
    collection: str = "general"
    runner: LocalDBWorkflowRunner | None = None
    runtime_factory: OrchestrationRuntimeFactory | None = None
    provider_factory: OrchestrationProviderFactory | None = None
    policy_service: Any | None = None
    provider_metadata: Mapping[str, Any] | None = None


AuthorizeOrchestrationRequest = Callable[
    [Request], AuthorizedOrchestrationContext | Awaitable[AuthorizedOrchestrationContext]
]
PrepareOrchestrationExecution = Callable[
    [Request, AuthorizedOrchestrationContext],
    AuthorizedOrchestrationContext | Awaitable[AuthorizedOrchestrationContext],
]


class OrchestrationLoopRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    objectives: list[str] = Field(min_length=1, max_length=16)
    collection: str = Field(default="general", min_length=1, max_length=120)
    job_id: str | None = Field(default=None, min_length=1, max_length=160)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=240)
    max_iterations: int = Field(default=1, ge=1, le=50)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("objectives")
    @classmethod
    def _objectives_safe(cls, values: list[str]) -> list[str]:
        stripped = [value.strip() for value in values if value.strip()]
        if not stripped:
            raise ValueError("at least one objective is required")
        return stripped

    @field_validator("collection")
    @classmethod
    def _collection_safe(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("collection is required")
        return stripped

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


def build_orchestration_router(
    authorize_request: AuthorizeOrchestrationRequest | None = None,
    *,
    runtime_factory: OrchestrationRuntimeFactory | None = None,
    prepare_execution: PrepareOrchestrationExecution | None = None,
) -> APIRouter:
    """Build the public ``/v1/agents/loop`` router."""

    api = APIRouter(prefix="/v1/agents/loop", tags=["agents", "orchestration"])

    async def context_dependency(request: Request) -> AuthorizedOrchestrationContext:
        callback = authorize_request or getattr(
            request.app.state, "orchestration_authorize_request", None
        )
        if callback is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Orchestration API is not mounted with an authorization dependency",
            )
        raw = callback(request)
        context = await raw if inspect.isawaitable(raw) else raw
        if not isinstance(context, AuthorizedOrchestrationContext):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Orchestration authorization dependency returned an invalid context",
            )
        _validate_context(context)
        return context

    async def execution_context(
        request: Request, context: AuthorizedOrchestrationContext
    ) -> AuthorizedOrchestrationContext:
        if prepare_execution is None:
            return context
        raw = prepare_execution(request, context)
        prepared = await raw if inspect.isawaitable(raw) else raw
        if not isinstance(prepared, AuthorizedOrchestrationContext):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Orchestration execution dependency returned an invalid context",
            )
        _validate_context(prepared)
        if (
            prepared.tenant_id != context.tenant_id
            or prepared.subject_id != context.subject_id
            or prepared.collection != context.collection
        ):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Orchestration execution context changed during preparation",
            )
        return prepared

    @api.post("", status_code=status.HTTP_201_CREATED)
    async def run_orchestration_endpoint(
        body: OrchestrationLoopRequest, request: Request
    ) -> dict[str, Any]:
        context = _context_with_collection(await context_dependency(request), body.collection)
        _ensure_loop_enabled(context)
        runtime_request = OrchestrationRuntimeRequest(
            objectives=tuple(body.objectives),
            tenant_id=context.tenant_id,
            subject_id=context.subject_id,
            collection=context.collection,
            metadata=body.metadata,
        )
        queue = initial_orchestration_queue(runtime_request)
        payload = {
            "tenant_id": context.tenant_id,
            "subject_id": context.subject_id,
            "collection": context.collection,
            "objectives": list(runtime_request.objectives),
            "max_iterations": body.max_iterations,
            "initial_queue": [item.to_dict() for item in queue],
            "metadata": _json_safe(body.metadata),
        }
        runner = _runner_for_context(context, max_iterations=body.max_iterations)
        job_id = body.job_id or _stable_job_id(context, payload)
        payload_hash = _payload_hash(payload)
        existing_terminal = await _validated_existing_terminal_submission(
            runner,
            tenant_id=context.tenant_id,
            job_id=job_id,
            idempotency_key=body.idempotency_key,
            payload_hash=payload_hash,
        )
        if existing_terminal is not None:
            return _response_from_state(existing_terminal)
        context = await execution_context(request, context)
        _ensure_loop_enabled(context)
        runner = _runner_for_context(context, max_iterations=body.max_iterations)
        submission_metadata = {
            "subject_id": context.subject_id,
            "collection": context.collection,
            "request_metadata": _json_safe(body.metadata),
            "payload_hash": payload_hash,
            "orchestration_queue": [item.to_dict() for item in queue],
            "execution_binding": _execution_binding_for_context(context),
            "require_human_review": bool(body.metadata.get("require_human_review")),
        }
        try:
            result = await runner.run_workflow(
                ORCHESTRATION_WORKFLOW_NAME,
                payload,
                tenant_id=context.tenant_id,
                job_id=job_id,
                metadata=submission_metadata,
                handlers=_handlers_for_context(
                    context,
                    runtime_factory=runtime_factory,
                    max_iterations=body.max_iterations,
                ),
                resume=True,
                idempotency_key=body.idempotency_key or _stable_idempotency_key(context, payload),
            )
        except WorkflowConflictError as exc:
            raise _workflow_conflict_http_exception(exc) from exc
        if result.success:
            return _response_from_state(result.state)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=_response_from_state(result.state, reason="orchestration_execution_failed"),
        )

    @api.get("/{job_id}")
    async def get_orchestration_job_endpoint(job_id: str, request: Request) -> dict[str, Any]:
        context = await context_dependency(request)
        _ensure_loop_enabled(context)
        state = await _load_orchestration_state(_runner_for_context(context), context, job_id)
        return _response_from_state(state)

    @api.post("/{job_id}/resume")
    async def resume_orchestration_job_endpoint(job_id: str, request: Request) -> dict[str, Any]:
        context = await context_dependency(request)
        _ensure_loop_enabled(context)
        runner = _runner_for_context(context)
        state = await _load_orchestration_state(runner, context, job_id)
        if state.status in {"completed", "cancelled"}:
            return _response_from_state(state)
        max_iterations = _state_max_iterations(state)
        resumed_context = _context_with_collection(
            context, str(state.payload.get("collection") or context.collection)
        )
        resumed_context = await execution_context(request, resumed_context)
        _ensure_loop_enabled(resumed_context)
        try:
            result = await _runner_for_context(
                resumed_context, max_iterations=max_iterations
            ).run_workflow(
                ORCHESTRATION_WORKFLOW_NAME,
                state.payload,
                tenant_id=context.tenant_id,
                job_id=state.job_id,
                metadata=state.metadata,
                handlers=_handlers_for_context(
                    resumed_context,
                    runtime_factory=runtime_factory,
                    max_iterations=max_iterations,
                ),
                resume=True,
                idempotency_key=None,
            )
        except WorkflowConflictError as exc:
            raise _workflow_conflict_http_exception(exc) from exc
        if result.success:
            return _response_from_state(result.state)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=_response_from_state(result.state, reason="orchestration_execution_failed"),
        )

    @api.post("/{job_id}/stop")
    async def stop_orchestration_job_endpoint(job_id: str, request: Request) -> dict[str, Any]:
        context = await context_dependency(request)
        _ensure_loop_enabled(context)
        runner = _runner_for_context(context)
        state = await _load_orchestration_state(runner, context, job_id)
        if state.status == "completed":
            return _response_from_state(state, reason="already_completed")
        if state.status != "cancelled":
            state = await runner.cancel_workflow(
                state.job_id,
                tenant_id=context.tenant_id,
                reason="stopped_by_request",
            )
        return _response_from_state(state, reason="stopped")

    return api


router = build_orchestration_router()


class _TenantScopedPool:
    def __init__(self, pool: Any, tenant_id: str | None = None) -> None:
        self._pool = pool
        self._tenant_id = tenant_id

    def for_tenant(self, tenant_id: str) -> _TenantScopedPool:
        if hasattr(self._pool, "for_tenant"):
            return cast(_TenantScopedPool, self._pool.for_tenant(tenant_id))
        return _TenantScopedPool(self._pool, tenant_id)

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[Any]:
        acquire = self._pool.acquire()
        async with acquire as conn:
            if self._tenant_id is None or not hasattr(conn, "transaction"):
                yield conn
                return
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", self._tenant_id)
                yield conn


def _tenant_scoped_pool(pool: Any | None) -> Any | None:
    if pool is None or hasattr(pool, "for_tenant"):
        return pool
    return _TenantScopedPool(pool)


def _validate_context(context: AuthorizedOrchestrationContext) -> None:
    if not context.tenant_id.strip():
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Tenant is required")
    if not context.subject_id.strip():
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Subject is required")
    if context.pool is None and context.workflow_pool is None and context.runner is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Orchestration API requires a durable workflow store",
        )


def _ensure_loop_enabled(context: AuthorizedOrchestrationContext) -> None:
    if not bool(getattr(context.config, "rag_loop_enabled", False)):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Orchestration API requires rag_loop_enabled",
        )


def _runner_for_context(
    context: AuthorizedOrchestrationContext, *, max_iterations: int = 1
) -> LocalDBWorkflowRunner:
    if context.runner is not None:
        return context.runner
    workflow_pool = context.workflow_pool or context.pool
    if workflow_pool is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Orchestration API requires a durable workflow store",
        )
    return LocalDBWorkflowRunner(
        job_store=AsyncDBWorkflowJobStore(_tenant_scoped_pool(workflow_pool)),
        definitions=[_workflow_definition(max_iterations=max_iterations)],
    )


def _workflow_definition(*, max_iterations: int) -> WorkflowDefinition:
    return WorkflowDefinition(
        name=ORCHESTRATION_WORKFLOW_NAME,
        steps=tuple(
            WorkflowStep(f"{ORCHESTRATION_STEP_PREFIX}{index}")
            for index in range(1, max_iterations + 1)
        ),
        description="Durable tenant-scoped autonomous orchestration loop.",
    )


async def _load_orchestration_state(
    runner: LocalDBWorkflowRunner, context: AuthorizedOrchestrationContext, job_id: str
) -> WorkflowJobState:
    state = await runner.get_status(job_id, tenant_id=context.tenant_id)
    if state is None or state.workflow_name != ORCHESTRATION_WORKFLOW_NAME:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Orchestration job not found"
        )
    return state


async def _validated_existing_terminal_submission(
    runner: LocalDBWorkflowRunner,
    *,
    tenant_id: str,
    job_id: str,
    idempotency_key: str | None,
    payload_hash: str,
) -> WorkflowJobState | None:
    matched: WorkflowJobState | None = None
    existing = await runner.get_status(job_id, tenant_id=tenant_id)
    if existing is not None:
        if existing.workflow_name != ORCHESTRATION_WORKFLOW_NAME:
            raise _workflow_conflict_http_exception(
                WorkflowConflictError(
                    reason="job_id_conflict",
                    job_id=existing.job_id,
                    existing_workflow_name=existing.workflow_name,
                    requested_workflow_name=ORCHESTRATION_WORKFLOW_NAME,
                )
            )
        _reject_if_payload_hash_differs(existing, payload_hash, conflict="job_id_conflict")
        matched = existing
    if idempotency_key:
        existing_for_key = await runner.job_store.find_by_idempotency_key(
            tenant_id=tenant_id,
            workflow_name=ORCHESTRATION_WORKFLOW_NAME,
            idempotency_key=idempotency_key,
        )
        if existing_for_key is not None:
            _reject_if_payload_hash_differs(
                existing_for_key, payload_hash, conflict="idempotency_key_conflict"
            )
            if matched is not None and existing_for_key.job_id != matched.job_id:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail={
                        "reason": "idempotency_key_conflict",
                        "job_id": existing_for_key.job_id,
                        "status": existing_for_key.status,
                    },
                )
            matched = existing_for_key
    if matched is not None and matched.status in {"completed", "cancelled"}:
        return matched
    return None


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
            detail={"reason": conflict, "job_id": state.job_id, "status": state.status},
        )


def _handlers_for_context(
    context: AuthorizedOrchestrationContext,
    *,
    runtime_factory: OrchestrationRuntimeFactory | None,
    max_iterations: int,
) -> dict[str, Callable[[WorkflowJobState, str], Awaitable[Mapping[str, Any]]]]:
    return {
        f"{ORCHESTRATION_STEP_PREFIX}{index}": _handler_for_iteration(
            context,
            runtime_factory=runtime_factory,
            iteration_index=index,
        )
        for index in range(1, max_iterations + 1)
    }


def _handler_for_iteration(
    context: AuthorizedOrchestrationContext,
    *,
    runtime_factory: OrchestrationRuntimeFactory | None,
    iteration_index: int,
) -> Callable[[WorkflowJobState, str], Awaitable[Mapping[str, Any]]]:
    async def execute(state: WorkflowJobState, _step: str) -> Mapping[str, Any]:
        if state.metadata.get("execution_binding") != _execution_binding_for_context(context):
            raise RuntimeError(
                "orchestration execution binding is missing or incompatible; submit a new job"
            )
        runtime = _runtime_for_context(context, runtime_factory)
        return await runtime.run_iteration(state, iteration_index=iteration_index)

    return execute


def _runtime_for_context(
    context: AuthorizedOrchestrationContext,
    router_runtime_factory: OrchestrationRuntimeFactory | None,
) -> DurableOrchestrationRuntime:
    factory = context.runtime_factory or router_runtime_factory or DurableOrchestrationRuntime
    return factory(
        config=context.config,
        tenant_id=context.tenant_id,
        subject_id=context.subject_id,
        collection=context.collection,
        pool=_tenant_scoped_pool(context.pool),
        policy_service=context.policy_service,
        llm_provider_factory=context.provider_factory,
        workflow_pool=_tenant_scoped_pool(context.workflow_pool)
        if context.workflow_pool is not None
        else None,
    )


def _context_with_collection(
    context: AuthorizedOrchestrationContext, collection: str
) -> AuthorizedOrchestrationContext:
    if collection == context.collection:
        return context
    return AuthorizedOrchestrationContext(
        config=context.config,
        tenant_id=context.tenant_id,
        subject_id=context.subject_id,
        pool=context.pool,
        workflow_pool=context.workflow_pool,
        collection=collection,
        runner=context.runner,
        runtime_factory=context.runtime_factory,
        provider_factory=context.provider_factory,
        policy_service=context.policy_service,
        provider_metadata=context.provider_metadata,
    )


def _execution_binding_for_context(context: AuthorizedOrchestrationContext) -> str:
    payload = {
        "configuration_fingerprint": configuration_fingerprint(context.config),
        "tenant_id": context.tenant_id,
        "subject_id": context.subject_id,
        "collection": context.collection,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _state_max_iterations(state: WorkflowJobState) -> int:
    value = state.payload.get("max_iterations", 1)
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return 1
    return max(1, min(50, parsed))


def _response_from_state(state: WorkflowJobState, *, reason: str | None = None) -> dict[str, Any]:
    results = _result_list(state)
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
        "result": {
            "success": state.status == "completed",
            "results": results,
            "queue": list(state.metadata.get("orchestration_queue") or []),
            "status": _loop_status_from_state(state),
        },
        "metadata": {
            "subject_id": state.metadata.get("subject_id") or state.payload.get("subject_id"),
            "collection": state.metadata.get("collection") or state.payload.get("collection"),
            "idempotency_key": state.metadata.get("idempotency_key"),
            "checkpoint_count": len(results),
            "max_iterations": _state_max_iterations(state),
        },
        "error": state.error,
    }
    if reason:
        response["reason"] = reason
    return response


def _loop_status_from_state(state: WorkflowJobState) -> dict[str, Any]:
    raw_status = state.metadata.get("orchestration_status")
    loop_status = dict(raw_status) if isinstance(raw_status, Mapping) else {}
    if state.status in _TERMINAL_WORKFLOW_STATUSES and loop_status.get("state") == "running":
        loop_status["state"] = "stopped"
    return loop_status


def _result_list(state: WorkflowJobState) -> list[dict[str, Any]]:
    value = state.metadata.get("orchestration_results")
    if not isinstance(value, list):
        return []
    return [dict(item) for item in value if isinstance(item, Mapping)]


def _stable_idempotency_key(
    context: AuthorizedOrchestrationContext, payload: Mapping[str, Any]
) -> str:
    digest = hashlib.sha256(
        json.dumps(
            {"tenant_id": context.tenant_id, "payload": _json_safe(payload)},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return f"orchestration:{digest}"


def _stable_job_id(context: AuthorizedOrchestrationContext, payload: Mapping[str, Any]) -> str:
    return "loop-" + _stable_idempotency_key(context, payload).rsplit(":", 1)[-1][:24]


def _payload_hash(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(_json_safe(payload), sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _json_safe(value: Any) -> Any:
    return json.loads(json.dumps(value, sort_keys=True, default=str))


__all__ = [
    "AuthorizedOrchestrationContext",
    "ORCHESTRATION_WORKFLOW_NAME",
    "OrchestrationLoopRequest",
    "PrepareOrchestrationExecution",
    "build_orchestration_router",
    "router",
]

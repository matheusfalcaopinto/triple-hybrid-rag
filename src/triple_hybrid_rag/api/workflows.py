"""Authenticated controls for durable workflow jobs and backend status."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field, field_validator

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.workflow_controls import (
    cancel_workflow_job,
    get_workflow_job,
    list_workflow_jobs,
    retry_workflow_job,
    submit_workflow_job,
    workflow_backend_status,
    workflow_state_public,
)
from triple_hybrid_rag.workflows import WorkflowConflictError


@dataclass(frozen=True)
class AuthorizedWorkflowControlContext:
    """Trusted server-resolved context for workflow controls."""

    config: RAGConfig
    tenant_id: str
    subject_id: str
    pool: Any | None = None
    roles: tuple[str, ...] = field(default_factory=tuple)
    is_admin: bool = False


AuthorizeWorkflowControlRequest = Callable[
    [Request], AuthorizedWorkflowControlContext | Awaitable[AuthorizedWorkflowControlContext]
]


class WorkflowSubmitRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    workflow_name: str = Field(default="cold_path", min_length=1, max_length=120)
    payload: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    steps: list[str] = Field(default_factory=lambda: ["execute"], min_length=1, max_length=32)
    job_id: str | None = Field(default=None, min_length=1, max_length=160)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=240)

    @field_validator("workflow_name", "job_id", "idempotency_key")
    @classmethod
    def _identifier_safe(cls, value: str | None) -> str | None:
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

    @field_validator("steps")
    @classmethod
    def _steps_safe(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for step in value:
            stripped = str(step or "").strip()
            if not stripped:
                raise ValueError("step is required")
            if not all(char.isalnum() or char in "_.:-" for char in stripped):
                raise ValueError(
                    "step may only contain letters, digits, underscore, dot, colon, or dash"
                )
            cleaned.append(stripped)
        return cleaned


class WorkflowDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str = Field(default="operator request", max_length=500)


def build_workflows_router(
    authorize_request: AuthorizeWorkflowControlRequest | None = None,
) -> APIRouter:
    """Build ``/v1/workflows`` backend status and job-control routes."""

    api = APIRouter(prefix="/v1/workflows", tags=["workflows"])

    async def context_dependency(request: Request) -> AuthorizedWorkflowControlContext:
        callback = authorize_request or getattr(
            request.app.state, "workflows_authorize_request", None
        )
        if callback is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Workflow controls are not mounted with an authorization dependency",
            )
        raw = callback(request)
        context = await raw if inspect.isawaitable(raw) else raw
        if not isinstance(context, AuthorizedWorkflowControlContext):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Workflow authorization dependency returned an invalid context",
            )
        _validate_context(context)
        return context

    @api.get("/status")
    async def status_endpoint(request: Request, verify: bool = False) -> dict[str, Any]:
        context = await context_dependency(request)
        backend = await workflow_backend_status(
            context.config,
            pool=context.pool,
            tenant_id=context.tenant_id,
            verify=verify,
        )
        return _response(context, status=backend.public_dict())

    @api.get("/jobs")
    async def list_jobs_endpoint(request: Request, limit: int = 50) -> dict[str, Any]:
        context = await context_dependency(request)
        pool = _require_pool(context)
        jobs = await list_workflow_jobs(pool, tenant_id=context.tenant_id, limit=limit)
        return _response(context, jobs=[workflow_state_public(job) for job in jobs])

    @api.post("/jobs", status_code=status.HTTP_201_CREATED)
    async def submit_endpoint(body: WorkflowSubmitRequest, request: Request) -> dict[str, Any]:
        context = await context_dependency(request)
        _require_operator(context)
        pool = _require_pool(context)
        try:
            state = await submit_workflow_job(
                pool,
                tenant_id=context.tenant_id,
                workflow_name=body.workflow_name,
                payload=body.payload,
                metadata={
                    **body.metadata,
                    "subject_id": context.subject_id,
                    "submitted_via": "api",
                },
                job_id=body.job_id,
                idempotency_key=body.idempotency_key,
                steps=tuple(body.steps),
            )
        except WorkflowConflictError as exc:
            raise _workflow_conflict_http_exception(exc) from exc
        return _response(context, job=workflow_state_public(state))

    @api.get("/jobs/{job_id}")
    async def get_job_endpoint(job_id: str, request: Request) -> dict[str, Any]:
        context = await context_dependency(request)
        pool = _require_pool(context)
        state = await get_workflow_job(pool, tenant_id=context.tenant_id, job_id=job_id)
        if state is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Workflow job not found"
            )
        return _response(context, job=workflow_state_public(state))

    @api.post("/jobs/{job_id}/cancel")
    async def cancel_endpoint(
        job_id: str, body: WorkflowDecisionRequest, request: Request
    ) -> dict[str, Any]:
        context = await context_dependency(request)
        _require_operator(context)
        state = await cancel_workflow_job(
            _require_pool(context), tenant_id=context.tenant_id, job_id=job_id, reason=body.reason
        )
        return _response(context, job=workflow_state_public(state))

    @api.post("/jobs/{job_id}/retry")
    async def retry_endpoint(job_id: str, request: Request) -> dict[str, Any]:
        context = await context_dependency(request)
        _require_operator(context)
        state = await retry_workflow_job(
            _require_pool(context), tenant_id=context.tenant_id, job_id=job_id
        )
        return _response(context, job=workflow_state_public(state))

    return api


def _validate_context(context: AuthorizedWorkflowControlContext) -> None:
    if not str(context.tenant_id or "").strip() or not str(context.subject_id or "").strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authenticated tenant and subject are required",
        )


def _require_pool(context: AuthorizedWorkflowControlContext) -> Any:
    if context.pool is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Workflow controls require a durable workflow database pool",
        )
    return context.pool


def _require_operator(context: AuthorizedWorkflowControlContext) -> None:
    roles = {role.lower() for role in context.roles}
    if not (context.is_admin or roles.intersection({"admin", "operator", "reviewer"})):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="Workflow operator role is required"
        )


def _response(context: AuthorizedWorkflowControlContext, **payload: Any) -> dict[str, Any]:
    return {
        "tenant_id": context.tenant_id,
        "subject_id": context.subject_id,
        **payload,
    }


def _workflow_conflict_http_exception(exc: WorkflowConflictError) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail={
            "reason": exc.reason,
            "job_id": exc.job_id,
            "workflow_name": exc.existing_workflow_name,
        },
    )


router = build_workflows_router()

__all__ = [
    "AuthorizedWorkflowControlContext",
    "WorkflowDecisionRequest",
    "WorkflowSubmitRequest",
    "build_workflows_router",
    "router",
]

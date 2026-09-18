"""Authorized API for deterministic dual-platform agent execution."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field, field_validator

from triple_hybrid_rag.agents.dual_platform import (
    DualPlatformExecutor,
    PlatformTask,
)
from triple_hybrid_rag.config import RAGConfig


class DualPlatformExecutorProtocol(Protocol):
    def platforms(self) -> tuple[str, ...]: ...

    async def run(self, tasks: tuple[PlatformTask, ...]) -> Any: ...


DualPlatformExecutorFactory = Callable[
    ..., DualPlatformExecutorProtocol | Awaitable[DualPlatformExecutorProtocol]
]


@dataclass(frozen=True)
class AuthorizedDualPlatformContext:
    """Trusted server-resolved context for dual-platform execution."""

    config: RAGConfig
    tenant_id: str
    subject_id: str
    pool: Any | None = None
    collection: str = "general"
    policy_service: Any | None = None
    executor: DualPlatformExecutorProtocol | None = None
    executor_factory: DualPlatformExecutorFactory | None = None
    metadata: Mapping[str, Any] | None = None


AuthorizeDualPlatformRequest = Callable[
    [Request], AuthorizedDualPlatformContext | Awaitable[AuthorizedDualPlatformContext]
]


class DualPlatformTaskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(min_length=1, max_length=120)
    platform: str = Field(min_length=1, max_length=80)
    objective: str = Field(min_length=1, max_length=2000)
    payload: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("task_id", "platform")
    @classmethod
    def _safe_identifier(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("identifier is required")
        if not all(char.isalnum() or char in "_.:-" for char in stripped):
            raise ValueError(
                "identifier may only contain letters, digits, underscore, dot, colon, or dash"
            )
        return stripped


class DualPlatformRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tasks: list[DualPlatformTaskRequest] = Field(min_length=1, max_length=16)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("tasks")
    @classmethod
    def _unique_task_ids(
        cls, tasks: list[DualPlatformTaskRequest]
    ) -> list[DualPlatformTaskRequest]:
        task_ids = [task.task_id for task in tasks]
        if len(set(task_ids)) != len(task_ids):
            raise ValueError("task IDs must be unique")
        return tasks


def build_dual_platform_router(
    authorize_request: AuthorizeDualPlatformRequest | None = None,
    *,
    executor_factory: DualPlatformExecutorFactory | None = None,
) -> APIRouter:
    """Build the public ``/v1/agents/dual-platform`` router."""

    api = APIRouter(prefix="/v1/agents/dual-platform", tags=["agents", "dual-platform"])

    async def context_dependency(request: Request) -> AuthorizedDualPlatformContext:
        callback = authorize_request or getattr(
            request.app.state, "dual_platform_authorize_request", None
        )
        if callback is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Dual-platform API is not mounted with an authorization dependency",
            )
        raw = callback(request)
        context = await raw if inspect.isawaitable(raw) else raw
        if not isinstance(context, AuthorizedDualPlatformContext):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Dual-platform authorization dependency returned an invalid context",
            )
        _validate_context(context)
        return context

    @api.get("/platforms")
    async def platforms_endpoint(request: Request) -> dict[str, Any]:
        context = await context_dependency(request)
        executor = await _executor_for_context(context, executor_factory, request_metadata=None)
        return {
            "tenant_id": context.tenant_id,
            "subject_id": context.subject_id,
            "enabled": bool(context.config.rag_agentic_rag_enabled),
            "platforms": list(executor.platforms()),
        }

    @api.post("/runs", status_code=status.HTTP_201_CREATED)
    async def run_endpoint(body: DualPlatformRunRequest, request: Request) -> dict[str, Any]:
        context = await context_dependency(request)
        if not context.config.rag_agentic_rag_enabled:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={"reason": "agentic_runtime_disabled"},
            )
        executor = await _executor_for_context(context, executor_factory, body.metadata)
        registered_platforms = set(executor.platforms())
        if not registered_platforms:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={"reason": "dual_platform_handlers_unavailable"},
            )
        requested_platforms = {task.platform for task in body.tasks}
        unknown = sorted(requested_platforms - registered_platforms)
        if unknown:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={
                    "reason": "unknown_platform",
                    "unknown_platforms": unknown,
                    "available_platforms": sorted(registered_platforms),
                },
            )
        tasks = tuple(
            PlatformTask(
                task_id=task.task_id,
                platform=task.platform,
                objective=task.objective,
                tenant_id=context.tenant_id,
                payload=task.payload,
                metadata={
                    **task.metadata,
                    "subject_id": context.subject_id,
                    "api_metadata": body.metadata,
                },
            )
            for task in body.tasks
        )
        result = await executor.run(tasks)
        payload = result.to_dict() if hasattr(result, "to_dict") else result
        return {
            "tenant_id": context.tenant_id,
            "subject_id": context.subject_id,
            "result": payload,
        }

    return api


async def _executor_for_context(
    context: AuthorizedDualPlatformContext,
    fallback_factory: DualPlatformExecutorFactory | None,
    request_metadata: Mapping[str, Any] | None,
) -> DualPlatformExecutorProtocol:
    executor = context.executor
    factory = context.executor_factory or fallback_factory
    if executor is None and factory is not None:
        raw_executor = factory(
            config=context.config,
            tenant_id=context.tenant_id,
            subject_id=context.subject_id,
            collection=context.collection,
            pool=context.pool,
            policy_service=context.policy_service,
            metadata={
                **dict(context.metadata or {}),
                "request_metadata": dict(request_metadata or {}),
            },
        )
        executor = await raw_executor if inspect.isawaitable(raw_executor) else raw_executor
    if executor is None:
        executor = DualPlatformExecutor()
    if not hasattr(executor, "platforms") or not hasattr(executor, "run"):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Dual-platform executor does not implement the required contract",
        )
    return executor


def _validate_context(context: AuthorizedDualPlatformContext) -> None:
    if not isinstance(context.tenant_id, str) or not context.tenant_id.strip():
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Tenant is required")
    if not isinstance(context.subject_id, str) or not context.subject_id.strip():
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Not authenticated")


__all__ = [
    "AuthorizedDualPlatformContext",
    "DualPlatformRunRequest",
    "DualPlatformTaskRequest",
    "build_dual_platform_router",
]

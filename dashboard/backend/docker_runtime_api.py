"""Admin API for managed Docker worker runtime operations."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, field_validator

from triple_hybrid_rag.infrastructure.docker_runtime import (
    DockerRuntimeManager,
    DockerRuntimeOperationError,
    WorkerRole,
)

RequireAdmin = Callable[[Request], None | Awaitable[None]]
ManagerFactory = Callable[[], DockerRuntimeManager]

_ALLOWED_WORKER_ROLES = frozenset(role.value for role in WorkerRole)


class DockerWorkerControlRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str | None = None

    @field_validator("role")
    @classmethod
    def _role_allowlisted(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip().lower().replace("-", "_")
        if normalized not in _ALLOWED_WORKER_ROLES:
            allowed = ", ".join(sorted(_ALLOWED_WORKER_ROLES))
            raise ValueError(f"role must be one of: {allowed}")
        return normalized


def build_docker_runtime_router(
    *,
    require_admin: RequireAdmin,
    manager_factory: ManagerFactory,
) -> APIRouter:
    router = APIRouter(prefix="/v1/admin/docker", tags=["admin", "docker-runtime"])

    @router.get("/status")
    async def docker_runtime_status(request: Request) -> dict[str, Any]:
        await _maybe_await(require_admin(request))
        runtime = await asyncio.to_thread(manager_factory().status)
        return _payload(runtime.to_dict())

    @router.post("/drain")
    async def docker_runtime_drain(
        body: DockerWorkerControlRequest, request: Request
    ) -> dict[str, Any]:
        await _maybe_await(require_admin(request))
        try:
            runtime = await asyncio.to_thread(manager_factory().drain, body.role)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
            ) from exc
        except DockerRuntimeOperationError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=_operation_error_detail(exc),
            ) from exc
        return _payload(runtime.to_dict())

    @router.post("/resume")
    async def docker_runtime_resume(
        body: DockerWorkerControlRequest, request: Request
    ) -> dict[str, Any]:
        await _maybe_await(require_admin(request))
        try:
            runtime = await asyncio.to_thread(manager_factory().resume, body.role)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
            ) from exc
        except DockerRuntimeOperationError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=_operation_error_detail(exc),
            ) from exc
        return _payload(runtime.to_dict())

    return router


def _operation_error_detail(exc: DockerRuntimeOperationError) -> dict[str, Any]:
    return {
        "reason": "docker_runtime_operation_failed",
        "operation": exc.operation,
        "role": exc.role.value,
        "retryable": exc.retryable,
    }


def _payload(runtime: dict[str, Any]) -> dict[str, Any]:
    return {
        "api_version": "v1",
        "managed": True,
        "allowed_operations": ["status", "drain", "resume"],
        "managed_roles": sorted(_ALLOWED_WORKER_ROLES),
        "docker_runtime": runtime,
    }


async def _maybe_await(value: Any) -> Any:
    if hasattr(value, "__await__"):
        return await value
    return value


__all__ = ["DockerWorkerControlRequest", "build_docker_runtime_router"]

"""Read-only/admin API surface for durable agent session budgets."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field

from triple_hybrid_rag.agents.session_budget import SessionBudgetError, SessionBudgetService
from triple_hybrid_rag.config import RAGConfig


@dataclass(frozen=True)
class AuthorizedAgentBudgetContext:
    """Trusted server-resolved budget API context."""

    config: RAGConfig
    tenant_id: str
    subject_id: str
    pool: Any
    actor: str
    roles: tuple[str, ...] = field(default_factory=tuple)
    is_admin: bool = False
    budget_session_id: str | None = None


AuthorizeAgentBudgetRequest = Callable[
    [Request], AuthorizedAgentBudgetContext | Awaitable[AuthorizedAgentBudgetContext]
]


class AgentBudgetResetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str | None = Field(default=None, max_length=500)


class AgentBudgetResponse(BaseModel):
    session_id: str
    tenant_id: str
    subject_id: str
    enabled: bool
    max_tokens_per_session: int | None
    max_cost_per_session: float | None
    used_tokens: int
    reserved_tokens: int
    used_cost: float
    reserved_cost: float
    remaining_tokens: int | None
    remaining_cost: float | None
    reservations: list[dict[str, Any]]


_ERROR_STATUS = {
    "invalid_input": status.HTTP_422_UNPROCESSABLE_ENTITY,
    "invalid_config": status.HTTP_503_SERVICE_UNAVAILABLE,
    "invalid_budget_state": status.HTTP_500_INTERNAL_SERVER_ERROR,
    "missing_cost_estimate": status.HTTP_422_UNPROCESSABLE_ENTITY,
    "missing_cost_actual": status.HTTP_422_UNPROCESSABLE_ENTITY,
    "budget_exceeded": status.HTTP_409_CONFLICT,
    "reservation_conflict": status.HTTP_409_CONFLICT,
    "reservation_not_found": status.HTTP_409_CONFLICT,
    "session_not_found": status.HTTP_404_NOT_FOUND,
    "auth_session_not_found": status.HTTP_401_UNAUTHORIZED,
    "auth_session_expired": status.HTTP_401_UNAUTHORIZED,
    "auth_session_owner_conflict": status.HTTP_403_FORBIDDEN,
    "budget_session_not_found": status.HTTP_404_NOT_FOUND,
    "budget_session_expired": status.HTTP_401_UNAUTHORIZED,
    "budget_session_owner_conflict": status.HTTP_409_CONFLICT,
    "unreserved_usage": status.HTTP_409_CONFLICT,
}


def build_agent_budget_router(
    authorize_request: AuthorizeAgentBudgetRequest | None = None,
) -> APIRouter:
    """Build the ``/v1/agents/budget`` router.

    The router exposes usage readback and admin reset only. Reservation and
    finalization are intentionally service-only so clients cannot forge usage.
    """

    api = APIRouter(prefix="/v1/agents/budget", tags=["agents", "budget"])

    async def context_dependency(request: Request) -> AuthorizedAgentBudgetContext:
        callback = authorize_request or getattr(
            request.app.state, "agent_budget_authorize_request", None
        )
        if callback is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Agent budget API is not mounted with an authorization dependency",
            )
        raw = callback(request)
        context = await raw if inspect.isawaitable(raw) else raw
        if not isinstance(context, AuthorizedAgentBudgetContext):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Agent budget authorization dependency returned an invalid context",
            )
        _validate_context(context)
        return context

    @api.get("/current", response_model=AgentBudgetResponse)
    async def get_current_budget_endpoint(request: Request) -> dict[str, Any]:
        context = await context_dependency(request)
        if not context.budget_session_id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Current budget session has not been resolved for this request",
            )
        return await _read_budget(context, context.budget_session_id)

    @api.get("/sessions/{session_id}", response_model=AgentBudgetResponse)
    async def get_budget_endpoint(session_id: str, request: Request) -> dict[str, Any]:
        context = await context_dependency(request)
        return await _read_budget(context, session_id)

    @api.post("/sessions/{session_id}/reset", response_model=AgentBudgetResponse)
    async def reset_budget_endpoint(
        session_id: str, body: AgentBudgetResetRequest, request: Request
    ) -> dict[str, Any]:
        context = await context_dependency(request)
        if not _context_is_admin(context):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN, detail="Admin role is required"
            )
        service = SessionBudgetService(context.pool, context.config)
        try:
            budget = await service.reset_admin(
                session_id=session_id,
                tenant_id=context.tenant_id,
                subject_id=context.subject_id,
                actor=context.actor,
                reason=body.reason,
            )
        except SessionBudgetError as exc:
            raise _http_error(exc) from exc
        return budget.to_dict()

    return api


async def _read_budget(context: AuthorizedAgentBudgetContext, session_id: str) -> dict[str, Any]:
    service = SessionBudgetService(context.pool, context.config)
    try:
        budget = await service.status(
            session_id=session_id,
            tenant_id=context.tenant_id,
            subject_id=context.subject_id,
        )
    except SessionBudgetError as exc:
        raise _http_error(exc) from exc
    return budget.to_dict()


def _validate_context(context: AuthorizedAgentBudgetContext) -> None:
    if not isinstance(context.tenant_id, str) or not context.tenant_id.strip():
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Tenant is required")
    if not isinstance(context.subject_id, str) or not context.subject_id.strip():
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Not authenticated")
    if not isinstance(context.actor, str) or not context.actor.strip():
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Actor is required")
    if context.pool is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent budget persistence is unavailable",
        )


def _context_is_admin(context: AuthorizedAgentBudgetContext) -> bool:
    return context.is_admin or any(role in {"admin", "owner"} for role in context.roles)


def _http_error(exc: SessionBudgetError) -> HTTPException:
    return HTTPException(
        status_code=_ERROR_STATUS.get(exc.code, status.HTTP_400_BAD_REQUEST),
        detail={"code": exc.code, "message": str(exc)},
    )


__all__ = [
    "AgentBudgetResponse",
    "AgentBudgetResetRequest",
    "AuthorizedAgentBudgetContext",
    "build_agent_budget_router",
]

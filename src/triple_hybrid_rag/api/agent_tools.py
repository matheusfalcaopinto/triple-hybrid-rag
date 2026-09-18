"""Read-only discovery of the tools wired into the tenant's agent runtime."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from triple_hybrid_rag.agents.tool_registry import CapabilityGate, ToolRegistry


@dataclass(frozen=True)
class AuthorizedToolRegistryContext:
    tenant_id: str
    subject_id: str
    registry: ToolRegistry
    enabled: bool
    capability_gate: CapabilityGate = None


class ToolRuntimePolicy(BaseModel):
    enabled: bool
    requires_confirmation: bool = False


class AgentToolDescription(BaseModel):
    name: str
    description: str
    schema_: dict[str, Any] = Field(serialization_alias="schema")
    policy: ToolRuntimePolicy
    available: bool
    unavailable_reason: str | None = None


class AgentToolsResponse(BaseModel):
    tenant_id: str
    tools: list[AgentToolDescription]


AuthorizeTools = Callable[
    [Request, str], AuthorizedToolRegistryContext | Awaitable[AuthorizedToolRegistryContext]
]


def build_agent_tools_router(authorize_request: AuthorizeTools) -> APIRouter:
    """Expose schemas only; handlers and arbitrary metadata never cross this boundary."""

    api = APIRouter(prefix="/v1/agents/tools", tags=["agents", "tools"])

    @api.get("", response_model=AgentToolsResponse)
    async def list_agent_tools(
        request: Request,
        collection: str = Query(default="general", min_length=1, max_length=120),
        agent_id: str | None = Query(default=None, max_length=120),
    ) -> AgentToolsResponse:
        raw = authorize_request(request, collection)
        context = await raw if inspect.isawaitable(raw) else raw
        if not isinstance(context, AuthorizedToolRegistryContext):
            raise HTTPException(status_code=503, detail="Tool registry is unavailable")
        if not context.subject_id.strip():
            raise HTTPException(status_code=401, detail="Not authenticated")
        if not context.tenant_id.strip():
            raise HTTPException(status_code=403, detail="Tenant is required")
        visible = context.registry.visible_tools(
            agent_id or "", capability_gate=context.capability_gate
        )
        tools: list[AgentToolDescription] = []
        for tool in visible:
            metadata = tool.schema.metadata
            available = context.enabled and metadata.get("available", True) is True
            reason = None
            if not context.enabled:
                reason = "agent_disabled"
            elif not available:
                reason = str(metadata.get("unavailable_reason") or "dependency_unavailable")
            tools.append(
                AgentToolDescription(
                    name=tool.schema.name,
                    description=tool.schema.description,
                    schema_=dict(tool.schema.parameters_schema),
                    policy=ToolRuntimePolicy(
                        enabled=available,
                        requires_confirmation=metadata.get("requires_confirmation") is True,
                    ),
                    available=available,
                    unavailable_reason=reason,
                )
            )
        return AgentToolsResponse(tenant_id=context.tenant_id, tools=tools)

    return api

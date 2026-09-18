"""Operational status endpoints for MCP, TLS, and rate limiting."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, cast

from fastapi import APIRouter, Request

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.core.rate_limiter import RateLimitPolicy, RateLimitScope
from triple_hybrid_rag.mcp_contract import get_mcp_contract

AuthorizeTenant = Callable[[Request], str | Awaitable[str]]
EffectiveConfig = Callable[[Request, str], RAGConfig | Awaitable[RAGConfig]]
RequireAdmin = Callable[[Request], None | Awaitable[None]]
MountedStatus = Callable[[], bool]
TLSStatus = Callable[[Request], Mapping[str, Any]]
RateLimiterGetter = Callable[[], Any | None]
RateLimitMiddlewareStatus = Callable[[], Mapping[str, Any]]


def build_operational_status_router(
    *,
    authorize_tenant: AuthorizeTenant,
    effective_config: EffectiveConfig,
    require_admin: RequireAdmin,
    mcp_mounted: MountedStatus,
    tls_status: TLSStatus,
    rate_limiter: RateLimiterGetter,
    rate_limit_middleware_status: RateLimitMiddlewareStatus | None = None,
) -> APIRouter:
    router = APIRouter(prefix="/v1", tags=["operational-status"])

    @router.get("/mcp/status")
    async def mcp_status(request: Request) -> dict[str, Any]:
        tenant_id = await _maybe_await(authorize_tenant(request))
        config = await _maybe_await(effective_config(request, tenant_id))
        contract = get_mcp_contract(config)
        raw_tools = cast(list[Any], contract.get("tools", []))
        tools = [dict(cast(Mapping[str, Any], item)) for item in raw_tools]
        mutable_tools = [tool.get("name") for tool in tools if tool.get("read_only") is not True]
        selection = dict(cast(Mapping[str, Any], contract.get("transport_selection") or {}))
        configured_mounted = bool(selection.get("mounted"))
        actual_mounted = bool(mcp_mounted())
        return {
            "api_version": "v1",
            "tenant_id": tenant_id,
            "status": "ok"
            if bool(selection.get("enabled")) and (not configured_mounted or actual_mounted)
            else "disabled",
            "enabled": bool(selection.get("enabled")),
            "transport": selection.get("transport"),
            "http": {
                "enabled": bool(getattr(config, "rag_mcp_http_enabled", False)),
                "configured_path": selection.get("mount_path")
                if bool(getattr(config, "rag_mcp_http_enabled", False))
                else None,
                "mounted": actual_mounted,
            },
            "read_only": not mutable_tools,
            "tool_count": len(tools),
            "tools": [
                {"name": str(tool.get("name") or ""), "read_only": tool.get("read_only") is True}
                for tool in tools
            ],
            "mutable_tools": mutable_tools,
            "limits": dict(cast(Mapping[str, Any], contract.get("caps") or {})),
            "reason": selection.get("reason"),
        }

    @router.get("/security/tls/status")
    async def tls_status_endpoint(request: Request) -> dict[str, Any]:
        await _maybe_await(require_admin(request))
        tenant_id = await _maybe_await(authorize_tenant(request))
        status = dict(tls_status(request))
        certificate_present = bool(status.get("certificate_present"))
        private_key_present = bool(status.get("private_key_present"))
        configured = certificate_present and private_key_present
        active = str(status.get("request_scheme") or request.url.scheme).lower() == "https"
        return {
            "api_version": "v1",
            "tenant_id": tenant_id,
            "status": "active" if active else "configured" if configured else "not_configured",
            "request_scheme": str(status.get("request_scheme") or request.url.scheme),
            "active": active,
            "configured": configured,
            "certificate_present": certificate_present,
            "private_key_present": private_key_present,
            "missing": [
                name
                for name, present in (
                    ("certificate", certificate_present),
                    ("private_key", private_key_present),
                )
                if not present
            ],
        }

    @router.get("/admin/rate-limit/status")
    async def rate_limit_status(request: Request) -> dict[str, Any]:
        await _maybe_await(require_admin(request))
        tenant_id = await _maybe_await(authorize_tenant(request))
        config = await _maybe_await(effective_config(request, tenant_id))
        limiter = rate_limiter()
        default_policy = getattr(limiter, "default_policy", RateLimitPolicy())
        provider_policies = getattr(limiter, "provider_policies", {}) or {}
        counters_available = limiter is not None and (
            hasattr(limiter, "usage_for_scope_async")
            or hasattr(limiter, "usage_for_scope")
            or hasattr(limiter, "usage")
        )
        scope = RateLimitScope(
            tenant_id=tenant_id,
            subject_id=_subject_id_from_request(request),
        )
        if limiter is not None and hasattr(limiter, "usage_for_scope_async"):
            usage = dict(await limiter.usage_for_scope_async(scope))
        elif limiter is not None and hasattr(limiter, "usage_for_scope"):
            usage = dict(limiter.usage_for_scope(scope))
        elif counters_available:
            usage = dict(getattr(limiter, "usage", {}) or {})
        else:
            usage = None
        middleware_status = (
            dict(rate_limit_middleware_status()) if rate_limit_middleware_status else {}
        )
        return {
            "api_version": "v1",
            "tenant_id": tenant_id,
            "status": "ok"
            if counters_available and bool(middleware_status.get("attached", False))
            else "not_configured",
            "enforcement": {
                "middleware_configured": bool(middleware_status.get("attached", False)),
                "counters_available": counters_available,
                "durable": bool(middleware_status.get("durable", False)),
                "scope": middleware_status.get("scope", "tenant_subject_endpoint"),
                "budget_enforcer_enabled": bool(
                    getattr(config, "rag_budget_enforcer_enabled", False)
                ),
            },
            "limits": {
                "default": _policy_payload(default_policy),
                "providers": {
                    str(name): _policy_payload(policy)
                    for name, policy in sorted(provider_policies.items())
                },
            },
            "usage": usage,
        }

    return router


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


def _policy_payload(policy: Any) -> dict[str, Any]:
    return {
        "name": str(getattr(policy, "name", "default")),
        "rpm_limit": int(getattr(policy, "rpm_limit", 0) or 0),
        "tpm_limit": int(getattr(policy, "tpm_limit", 0) or 0),
        "window_seconds": int(getattr(policy, "window_seconds", 0) or 0),
    }


def _subject_id_from_request(request: Request) -> str:
    user = getattr(getattr(request, "state", None), "auth_user", None)
    subject = getattr(user, "subject_id", None) or getattr(user, "user_id", None)
    if subject:
        return str(subject)
    return request.headers.get("X-Subject-ID") or "anonymous"


__all__ = ["build_operational_status_router"]

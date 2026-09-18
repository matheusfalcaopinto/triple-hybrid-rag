"""Operational status API tests."""

from __future__ import annotations

from typing import Any, cast

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

from dashboard.backend.operational_status import build_operational_status_router
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.core.rate_limiter import RateLimiter, RateLimitScope


def _app(
    *,
    config: RAGConfig | None = None,
    mounted: bool = False,
    tls: dict[str, Any] | None = None,
    limiter: Any | None = None,
    rate_limit_attached: bool = False,
) -> FastAPI:
    app = FastAPI()
    resolved_config = config or cast(Any, RAGConfig)(_env_file=None)

    async def authorize_tenant(request: Request) -> str:
        tenant_id = request.headers.get("X-Tenant-ID")
        allowed = {
            item.strip()
            for item in (request.headers.get("X-Subject-Tenants") or "").split(",")
            if item.strip()
        }
        if not tenant_id or tenant_id not in allowed:
            raise HTTPException(status_code=403, detail={"reason": "tenant_membership_required"})
        return tenant_id

    async def effective_config(_request: Request, _tenant_id: str) -> RAGConfig:
        return resolved_config

    async def require_admin(request: Request) -> None:
        roles = {
            item.strip().lower()
            for item in (request.headers.get("X-Subject-Roles") or "").split(",")
            if item.strip()
        }
        if "admin" not in roles:
            raise HTTPException(status_code=403, detail={"reason": "admin_role_required"})

    def tls_status(request: Request) -> dict[str, Any]:
        return {"request_scheme": request.url.scheme, **(tls or {})}

    app.include_router(
        build_operational_status_router(
            authorize_tenant=authorize_tenant,
            effective_config=effective_config,
            require_admin=require_admin,
            mcp_mounted=lambda: mounted,
            tls_status=tls_status,
            rate_limiter=lambda: limiter,
            rate_limit_middleware_status=lambda: {
                "attached": rate_limit_attached,
                "durable": False,
                "scope": "tenant_subject_endpoint",
            },
        )
    )
    return app


def _headers(*, admin: bool = False) -> dict[str, str]:
    roles = "admin" if admin else "member"
    return {
        "X-Tenant-ID": "tenant-a",
        "X-Subject-ID": "alice",
        "X-Subject-Tenants": "tenant-a",
        "X-Subject-Roles": roles,
    }


def test_mcp_status_reports_actual_mount_and_read_only_tools() -> None:
    config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_mcp_enabled=True,
        rag_mcp_transport="http",
        rag_mcp_http_enabled=True,
        rag_mcp_http_path="/mcp",
    )
    client = TestClient(_app(config=config, mounted=True))

    response = client.get("/v1/mcp/status", headers=_headers())

    assert response.status_code == 200
    payload = response.json()
    assert payload["tenant_id"] == "tenant-a"
    assert payload["enabled"] is True
    assert payload["http"] == {"enabled": True, "configured_path": "/mcp", "mounted": True}
    assert payload["read_only"] is True
    assert payload["tool_count"] > 0
    assert payload["mutable_tools"] == []


def test_mcp_status_requires_tenant_membership() -> None:
    client = TestClient(_app())

    response = client.get("/v1/mcp/status", headers={"X-Tenant-ID": "tenant-b"})

    assert response.status_code == 403


def test_tls_status_requires_admin_and_does_not_expose_paths() -> None:
    client = TestClient(
        _app(tls={"certificate_present": True, "private_key_present": False}),
        base_url="https://testserver",
    )

    denied = client.get("/v1/security/tls/status", headers=_headers())
    response = client.get("/v1/security/tls/status", headers=_headers(admin=True))

    assert denied.status_code == 403
    assert response.status_code == 200
    payload = response.json()
    assert payload["active"] is True
    assert payload["configured"] is False
    assert payload["missing"] == ["private_key"]
    serialized = str(payload).lower()
    assert "key.pem" not in serialized
    assert "cert.pem" not in serialized
    assert "/" not in serialized.replace("https", "")


@pytest.mark.asyncio
async def test_rate_limit_status_reports_effective_limits_and_real_counters() -> None:
    limiter = RateLimiter(rpm_limit=3, tpm_limit=11, window_size=60)
    await limiter.check_rate_limit(
        tokens=5,
        scope=RateLimitScope(tenant_id="tenant-a", subject_id="alice", endpoint="/v1/query"),
    )
    await limiter.check_rate_limit(
        tokens=7,
        scope=RateLimitScope(tenant_id="tenant-b", subject_id="alice", endpoint="/v1/query"),
    )
    client = TestClient(_app(limiter=limiter, rate_limit_attached=True))

    response = client.get("/v1/admin/rate-limit/status", headers=_headers(admin=True))

    assert response.status_code == 200
    payload = response.json()
    assert payload["tenant_id"] == "tenant-a"
    assert payload["status"] == "ok"
    assert payload["enforcement"]["middleware_configured"] is True
    assert payload["enforcement"]["durable"] is False
    assert payload["enforcement"]["counters_available"] is True
    assert payload["limits"]["default"]["rpm_limit"] == 3
    assert payload["limits"]["default"]["tpm_limit"] == 11
    assert payload["usage"]["rpm"] == 1
    assert payload["usage"]["tpm"] == 5


def test_rate_limit_status_without_limiter_is_explicitly_not_configured() -> None:
    client = TestClient(_app())

    response = client.get("/v1/admin/rate-limit/status", headers=_headers(admin=True))

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "not_configured"
    assert payload["enforcement"]["counters_available"] is False
    assert payload["usage"] is None

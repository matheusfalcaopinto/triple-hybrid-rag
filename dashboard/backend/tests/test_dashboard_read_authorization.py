"""Dashboard exports and telemetry require a verified tenant, even without a pool."""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any, cast

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from starlette.requests import Request

from dashboard.backend.tests.test_pipeline_wizard_actions import (
    _clear_app,
    _load_dashboard_main,
    _pipeline_payload,
)
from triple_hybrid_rag.config import RAGConfig


@pytest.fixture
def main() -> Iterator[Any]:
    module = cast(Any, _load_dashboard_main())
    module.app.state.allow_header_auth_fallback = False
    module._db_pool = None
    try:
        yield module
    finally:
        _clear_app(module)


@pytest.mark.parametrize("path", ["/v1/telemetry/gpu", "/v1/pipelines/export", "/v1/history"])
def test_tenant_headers_cannot_authorize_without_database_pool(main: Any, path: str) -> None:
    client = TestClient(main.app)
    headers = {"X-Tenant-ID": "tenant-a", "X-Subject-Tenants": "*", "X-Subject-Roles": "admin"}
    response = (
        client.post(path, headers=headers, json=_pipeline_payload())
        if path.endswith("export")
        else client.get(path, headers=headers)
    )
    assert response.status_code == 401


async def test_missing_content_pool_does_not_bypass_shared_tenant_authorization(main: Any) -> None:
    request = Request(
        {"type": "http", "headers": [(b"x-tenant-id", b"tenant-a")], "query_string": b""}
    )
    with pytest.raises(HTTPException) as caught:
        await main._authorized_route_tenant(request, pool=None)
    assert caught.value.status_code == 401


def _authenticate_member(monkeypatch: Any, main: Any) -> list[str]:
    checked: list[str] = []

    async def authenticated(_request: Any) -> Any:
        return SimpleNamespace(tenant_id="tenant-a", user_id="member")

    async def membership(tenant_id: str, user: Any) -> Any:
        checked.append(tenant_id)
        if tenant_id not in {"tenant-a", "tenant-b"}:
            raise HTTPException(status_code=403, detail="Access denied to this tenant")
        user.tenant_id = tenant_id
        return user

    monkeypatch.setattr(main, "get_current_user", authenticated)
    monkeypatch.setattr(main, "verify_tenant_access", membership)
    monkeypatch.setattr(main, "_dashboard_rate_limiter", lambda: main.RateLimiter())
    return checked


def test_export_validates_membership_and_preserves_content_identifier(
    main: Any, monkeypatch: Any
) -> None:
    checked = _authenticate_member(monkeypatch, main)
    client = TestClient(main.app, cookies={"thr_session_id": "test-session"})
    responses = [
        client.post(
            "/v1/pipelines/export", headers={"X-Tenant-ID": tenant}, json=_pipeline_payload()
        )
        for tenant in ("tenant-a", "tenant-b", "unowned")
    ]
    assert [response.status_code for response in responses] == [200, 200, 403]
    assert checked == ["tenant-a", "tenant-a", "tenant-b", "tenant-b", "unowned"]
    assert responses[0].json()["tenant_id"] == "tenant-a"
    assert responses[1].json()["tenant_id"] == "tenant-b"
    assert responses[0].json()["artifact_id"] == responses[1].json()["artifact_id"]


def test_gpu_telemetry_uses_effective_tenant_configuration(main: Any, monkeypatch: Any) -> None:
    checked = _authenticate_member(monkeypatch, main)
    configured: list[str] = []

    async def effective(_pool: Any, tenant_id: str) -> RAGConfig:
        configured.append(tenant_id)
        return RAGConfig(_env_file=None, rag_gpu_telemetry_enabled=tenant_id == "tenant-b")  # type: ignore[call-arg]

    original_find_spec = main.importlib.util.find_spec
    monkeypatch.setattr(main, "_effective_tenant_config", effective)
    monkeypatch.setattr(
        main.importlib.util,
        "find_spec",
        lambda name, *args: None if name == "pynvml" else original_find_spec(name, *args),
    )
    client = TestClient(main.app, cookies={"thr_session_id": "test-session"})
    a = client.get("/v1/telemetry/gpu", headers={"X-Tenant-ID": "tenant-a"})
    b = client.get("/v1/telemetry/gpu", headers={"X-Tenant-ID": "tenant-b"})
    denied = client.get("/v1/telemetry/gpu", headers={"X-Tenant-ID": "unowned"})
    assert a.status_code == b.status_code == 200
    assert "disabled in config" in a.text
    assert "pynvml not installed" in b.text
    assert denied.status_code == 403
    assert checked == ["tenant-a", "tenant-a", "tenant-b", "tenant-b", "unowned"]
    assert configured == ["tenant-a", "tenant-b"]

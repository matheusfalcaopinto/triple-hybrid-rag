from __future__ import annotations

import importlib.machinery
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, cast

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from triple_hybrid_rag.api.observability import (
    AuthorizedObservabilityContext,
    build_observability_router,
)
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.observability import reset_trace_report, trace_span


def _client(config: RAGConfig, *, tenant_id: str = "tenant-a") -> TestClient:
    app = FastAPI()

    def authorize(_request: Request) -> AuthorizedObservabilityContext:
        return AuthorizedObservabilityContext(
            config=config,
            tenant_id=tenant_id,
            subject_id="subject-a",
            roles=("member",),
        )

    app.include_router(build_observability_router(authorize))
    return TestClient(app)


def _config(**updates: Any) -> RAGConfig:
    return cast(Any, RAGConfig)(_env_file=None, rag_config_toml_path="", **updates)


def test_langfuse_status_reports_disabled_without_fake_readiness(monkeypatch: Any) -> None:
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name: None if name == "langfuse" else None
    )

    response = _client(_config()).get("/v1/observability/langfuse/status")

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["enabled"] is False
    assert payload["selected_provider"] == "db_otel"
    assert payload["langfuse"]["configured"] is False
    assert payload["langfuse"]["sdk_available"] is False
    assert payload["readiness"] == {
        "status": "disabled",
        "ready": False,
        "delivery_verified": False,
        "reason": "Langfuse is not selected as the observability provider or export sink.",
    }
    assert payload["network_checked"] is False
    assert payload["external_export_attempted"] is False


def test_langfuse_status_reports_configured_without_delivery_probe(monkeypatch: Any) -> None:
    def fake_find_spec(name: str) -> importlib.machinery.ModuleSpec | None:
        if name == "langfuse":
            return importlib.machinery.ModuleSpec("langfuse", loader=None)
        return None

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    response = _client(
        _config(
            rag_observability_provider="langfuse",
            langfuse_host="https://langfuse.example.test",
            langfuse_public_key="pk-test",
            langfuse_secret_key="sk-test-langfuse-secret-123456789",
        )
    ).get("/v1/observability/langfuse/status")

    assert response.status_code == 200, response.text
    text = response.text
    assert "sk-test-langfuse-secret" not in text
    payload = response.json()
    assert payload["enabled"] is True
    assert payload["langfuse"]["configured"] is True
    assert payload["langfuse"]["available"] is True
    assert payload["readiness"]["status"] == "configured_no_delivery_probe"
    assert payload["readiness"]["ready"] is False
    assert payload["readiness"]["delivery_verified"] is False
    assert payload["network_checked"] is False
    assert payload["external_export_attempted"] is False


def test_langfuse_report_filters_local_trace_spans_by_tenant() -> None:
    reset_trace_report()
    with trace_span("tenant-a-span", tenant_id="tenant-a", attributes={"prompt": "secret text"}):
        pass
    with trace_span("tenant-b-span", tenant_id="tenant-b"):
        pass

    response = _client(_config(), tenant_id="tenant-a").get(
        "/v1/observability/langfuse/report?limit=10"
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["report"]["total_spans"] == 1
    assert payload["report"]["spans_by_name"] == {"tenant-a-span": 1}
    assert payload["report"]["recent_spans"][0]["tenant_id"] == "tenant-a"
    assert "tenant-b-span" not in response.text
    assert "secret text" not in response.text


def test_langfuse_export_preview_redacts_and_never_delivers(monkeypatch: Any) -> None:
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: importlib.machinery.ModuleSpec("langfuse", loader=None)
        if name == "langfuse"
        else None,
    )
    response = _client(
        _config(
            rag_observability_provider="langfuse",
            langfuse_host="https://langfuse.example.test",
            langfuse_public_key="pk-test",
            langfuse_secret_key="sk-test-langfuse-secret-123456789",
        )
    ).post(
        "/v1/observability/langfuse/export-preview",
        json={
            "payload_type": "trace",
            "payload": {
                "trace_id": "trace-a",
                "query": "private patient text",
                "api_key": "sk-preview-secret-123456789",
            },
        },
    )

    assert response.status_code == 200, response.text
    assert "sk-preview-secret" not in response.text
    assert "private patient text" not in response.text
    payload = response.json()
    assert payload["would_export"] is True
    assert payload["delivery_verified"] is False
    assert payload["network_checked"] is False
    assert payload["external_export_attempted"] is False
    assert payload["payload_hash"].startswith("sha256:")


def test_langfuse_export_preview_validation_does_not_echo_secret() -> None:
    response = _client(_config()).post(
        "/v1/observability/langfuse/export-preview",
        json={"payload_type": "trace", "payload": {"token": "sk-too-large-" + "x" * 70_000}},
    )

    assert response.status_code == 422
    assert "sk-too-large" not in response.text
    assert "input" not in response.json()["detail"][0]


def _load_dashboard_main() -> ModuleType:
    module_path = Path(__file__).resolve().parents[1] / "dashboard" / "backend" / "main.py"
    module_name = "dashboard_backend_langfuse_observability_under_test"
    sys.modules.pop(module_name, None)
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_dashboard_main_mounts_langfuse_observability_api_with_membership_auth(
    monkeypatch: Any,
) -> None:
    dashboard_main = _load_dashboard_main()

    async def get_current_user(request: Request) -> object | None:
        if request.headers.get("Authorization") != "Bearer member-a":
            return None
        return type(
            "User",
            (),
            {"user_id": "subject-a", "roles": ("member",), "is_admin": False},
        )()

    async def resolve_db_pool() -> None:
        return None

    async def effective_config(_pool: object, _tenant_id: str, **_kwargs: object) -> RAGConfig:
        return _config(rag_observability_provider="db_otel")

    monkeypatch.setattr(dashboard_main, "get_current_user", get_current_user)

    async def verify_tenant_access(tenant_id: str, user: object) -> object:
        if tenant_id != "tenant-a":
            raise dashboard_main.HTTPException(status_code=403, detail="Access denied")
        return user

    monkeypatch.setattr(dashboard_main, "verify_tenant_access", verify_tenant_access)

    async def rate_limit_authorized_tenant(request: Request) -> str:
        if request.headers.get("Authorization") != "Bearer member-a":
            raise dashboard_main.HTTPException(status_code=401, detail="Not authenticated")
        return "tenant-a"

    monkeypatch.setattr(
        dashboard_main, "_rate_limit_authorized_tenant", rate_limit_authorized_tenant
    )
    monkeypatch.setattr(
        dashboard_main, "_dashboard_rate_limiter", lambda: dashboard_main.RateLimiter()
    )
    monkeypatch.setattr(dashboard_main, "_resolve_db_pool", resolve_db_pool)
    monkeypatch.setattr(dashboard_main, "_effective_tenant_config", effective_config)
    dashboard_main.app.openapi_schema = None
    schema = dashboard_main.app.openapi()
    assert "/v1/observability/langfuse/status" in schema["paths"]
    assert "/v1/observability/langfuse/report" in schema["paths"]
    assert "/v1/observability/langfuse/export-preview" in schema["paths"]

    client = TestClient(dashboard_main.app)
    assert client.get("/v1/observability/langfuse/status").status_code == 401
    response = client.get(
        "/v1/observability/langfuse/status",
        headers={"Authorization": "Bearer member-a", "X-Tenant-ID": "tenant-a"},
    )
    assert response.status_code == 200, response.text
    assert response.json()["tenant_id"] == "tenant-a"
    assert (
        client.get(
            "/v1/observability/langfuse/status",
            headers={"Authorization": "Bearer member-a", "X-Tenant-ID": "tenant-b"},
        ).status_code
        == 403
    )

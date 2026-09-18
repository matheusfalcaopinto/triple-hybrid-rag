from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from triple_hybrid_rag.api.redaction import AuthorizedRedactionContext, build_redaction_router


def _client(*, tenant_id: str = "tenant-a", subject_id: str = "subject-a") -> TestClient:
    app = FastAPI()

    def authorize(_request: Request) -> AuthorizedRedactionContext:
        return AuthorizedRedactionContext(tenant_id=tenant_id, subject_id=subject_id)

    app.include_router(build_redaction_router(authorize))
    return TestClient(app)


def test_redaction_api_redacts_secrets_paths_and_sensitive_text_with_server_context() -> None:
    response = _client(tenant_id="tenant-server").post(
        "/v1/security/redaction/preview",
        json={
            "payload": {
                "api_key": "sk-secret-1234567890abcdef",
                "message": "failed at /private/runtime/cache/token.txt with password=abc123",
                "prompt": "Use the private patient note exactly as written",
                "nested": {"path": "/mnt/nvme1tb/private/source.pdf"},
            }
        },
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["tenant_id"] == "tenant-server"
    assert body["subject_id"] == "subject-a"
    rendered = response.text
    assert "sk-secret" not in rendered
    assert "abc123" not in rendered
    assert "/private/runtime" not in rendered
    assert "/mnt/nvme1tb" not in rendered
    assert body["redacted"]["api_key"]["redacted"] is True
    assert body["redacted"]["nested"]["path"] == {
        "redacted": True,
        "type": "path",
        "basename": "source.pdf",
    }


def test_redaction_api_requires_authenticated_context_and_rejects_unknown_fields() -> None:
    assert (
        _client(subject_id="")
        .post("/v1/security/redaction/preview", json={"payload": {"safe": "value"}})
        .status_code
        == 401
    )

    extra = _client().post(
        "/v1/security/redaction/preview",
        json={"payload": {"safe": "value"}, "path": "/tmp/secret-token.txt"},
    )
    assert extra.status_code == 422
    assert "Extra inputs are not permitted" in extra.text
    assert "secret-token" not in extra.text
    assert "input" not in extra.json()["detail"][0]


def test_redaction_api_validation_errors_never_echo_large_secret_payload() -> None:
    secret = "sk-validation-secret-" + "x" * 70_000
    response = _client().post(
        "/v1/security/redaction/preview",
        json={"payload": {"api_key": secret}},
    )

    assert response.status_code == 422
    assert "payload is too large" in response.text
    assert "sk-validation-secret" not in response.text
    assert "input" not in response.json()["detail"][0]


def _load_dashboard_main() -> ModuleType:
    module_path = Path(__file__).resolve().parents[1] / "dashboard" / "backend" / "main.py"
    module_name = "dashboard_backend_redaction_under_test"
    sys.modules.pop(module_name, None)
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_dashboard_main_mounts_redaction_api_with_membership_authorization(
    monkeypatch: Any,
) -> None:
    dashboard_main = _load_dashboard_main()

    async def get_current_user(request: Request) -> object | None:
        if request.headers.get("Authorization") != "Bearer member-a":
            return None
        return type(
            "User",
            (),
            {
                "user_id": "subject-a",
                "roles": ("member",),
                "is_admin": False,
                "session_id": "session-a",
            },
        )()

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

    async def resolve_db_pool() -> None:
        return None

    monkeypatch.setattr(dashboard_main, "_resolve_db_pool", resolve_db_pool)
    dashboard_main.app.openapi_schema = None
    schema = dashboard_main.app.openapi()
    assert "/v1/security/redaction/preview" in schema["paths"]

    client = TestClient(dashboard_main.app)
    assert (
        client.post(
            "/v1/security/redaction/preview", json={"payload": {"api_key": "sk-secret"}}
        ).status_code
        == 401
    )
    response = client.post(
        "/v1/security/redaction/preview",
        headers={"Authorization": "Bearer member-a", "X-Tenant-ID": "tenant-a"},
        json={"payload": {"api_key": "sk-secret-1234567890"}},
    )
    assert response.status_code == 200, response.text
    assert "sk-secret" not in response.text
    assert (
        client.post(
            "/v1/security/redaction/preview",
            headers={"Authorization": "Bearer member-a", "X-Tenant-ID": "tenant-b"},
            json={"payload": {}},
        ).status_code
        == 403
    )

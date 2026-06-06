"""Dashboard session state API tests."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, cast
from uuid import uuid4

from fastapi.testclient import TestClient


class _FakeEncoding:
    def encode(self, text: str) -> list[str]:
        return text.split()


def _install_optional_dependency_stubs() -> None:
    if "tiktoken" not in sys.modules:
        fake_tiktoken = ModuleType("tiktoken")
        fake_tiktoken_any = cast(Any, fake_tiktoken)
        fake_tiktoken_any.encoding_for_model = lambda _model: _FakeEncoding()
        fake_tiktoken_any.get_encoding = lambda _encoding: _FakeEncoding()
        sys.modules["tiktoken"] = fake_tiktoken
    if "python_multipart" not in sys.modules:
        fake_python_multipart = ModuleType("python_multipart")
        cast(Any, fake_python_multipart).__version__ = "0.0.13"
        sys.modules["python_multipart"] = fake_python_multipart
    if "python_multipart.multipart" not in sys.modules:
        fake_multipart = ModuleType("python_multipart.multipart")
        cast(Any, fake_multipart).parse_options_header = lambda value: (value, {})
        sys.modules["python_multipart.multipart"] = fake_multipart
    if "openai" not in sys.modules:
        fake_openai = ModuleType("openai")
        cast(Any, fake_openai).AsyncOpenAI = object
        cast(Any, fake_openai).APIStatusError = Exception
        sys.modules["openai"] = fake_openai
    if "tenacity" not in sys.modules:
        fake_tenacity = ModuleType("tenacity")
        fake_tenacity_any = cast(Any, fake_tenacity)
        fake_tenacity_any.AsyncRetrying = object
        fake_tenacity_any.retry = lambda *args, **kwargs: (lambda func: func)
        fake_tenacity_any.retry_if_exception_type = lambda *_args, **_kwargs: None
        fake_tenacity_any.stop_after_attempt = lambda *_args, **_kwargs: None
        fake_tenacity_any.wait_exponential = lambda *_args, **_kwargs: None
        sys.modules["tenacity"] = fake_tenacity


def _load_dashboard_main() -> ModuleType:
    _install_optional_dependency_stubs()
    module_path = Path(__file__).resolve().parents[1] / "main.py"
    module_name = f"dashboard_backend_session_under_test_{uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    cast(Any, module)._db_pool = None
    cast(Any, module)._session_store = None
    return module


def _create_session(
    client: TestClient,
    *,
    session_id: str,
    tenant_id: str = "tenant-a",
    subject_id: str = "alice",
    state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    response = client.post(
        "/api/sessions",
        json={
            "session_id": session_id,
            "tenant_id": tenant_id,
            "subject_id": subject_id,
            "state": state or {"current_tenant": tenant_id},
            "metadata": {"source": "test"},
            "ttl_seconds": 3600,
        },
    )
    assert response.status_code == 201
    assert "thr_session_id" in response.headers["set-cookie"]
    return cast(dict[str, Any], response.json()["session"])


def test_session_crud_uses_no_infra_memory_fallback() -> None:
    main = _load_dashboard_main()
    client = TestClient(main.app)

    created = _create_session(client, session_id="session-crud")
    assert created["session_id"] == "session-crud"
    assert created["tenant_id"] == "tenant-a"
    assert created["subject_id"] == "alice"
    assert created["state"] == {"current_tenant": "tenant-a"}
    assert main.get_session_store().pool is None

    read_response = client.get("/api/sessions/session-crud", headers={"X-Tenant-ID": "tenant-a"})
    assert read_response.status_code == 200
    assert read_response.json()["session"]["metadata"] == {
        "source": "test",
        "persistence": "memory",
        "persistence_degraded": True,
    }

    update_response = client.patch(
        "/api/sessions/session-crud",
        headers={"X-Tenant-ID": "tenant-a"},
        json={
            "state": {"current_page": "graph"},
            "metadata": {"updated_by": "test"},
            "last_trace_id": "trace-1",
        },
    )
    assert update_response.status_code == 200
    updated = update_response.json()["session"]
    assert updated["state"] == {"current_tenant": "tenant-a", "current_page": "graph"}
    assert updated["metadata"] == {
        "source": "test",
        "persistence": "memory",
        "persistence_degraded": True,
        "updated_by": "test",
    }
    assert updated["last_trace_id"] == "trace-1"

    delete_response = client.delete(
        "/api/sessions/session-crud",
        headers={"X-Tenant-ID": "tenant-a"},
    )
    assert delete_response.status_code == 200
    assert delete_response.json() == {"status": "deleted", "session_id": "session-crud"}
    assert client.get("/api/sessions/session-crud", headers={"X-Tenant-ID": "tenant-a"}).status_code == 404


def test_session_expire_makes_session_unreadable() -> None:
    main = _load_dashboard_main()
    client = TestClient(main.app)
    _create_session(client, session_id="session-expire")

    expire_response = client.post(
        "/api/sessions/session-expire/expire",
        headers={"X-Tenant-ID": "tenant-a"},
    )
    assert expire_response.status_code == 200
    assert expire_response.json()["session"]["expires_at"] is not None

    read_response = client.get("/api/sessions/session-expire", headers={"X-Tenant-ID": "tenant-a"})
    assert read_response.status_code == 404
    sweep_response = client.post("/api/sessions/expire")
    assert sweep_response.status_code == 200
    assert sweep_response.json()["expired"] == 0


def test_session_middleware_loads_from_header_or_cookie() -> None:
    main = _load_dashboard_main()
    client = TestClient(main.app)
    _create_session(client, session_id="session-middleware", tenant_id="tenant-cookie")

    header_response = client.get(
        "/api/session/current",
        headers={"X-Session-ID": "session-middleware", "X-Tenant-ID": "tenant-cookie"},
    )
    assert header_response.status_code == 200
    assert header_response.json()["session"]["tenant_id"] == "tenant-cookie"

    cookie_response = client.get("/api/session/current")
    assert cookie_response.status_code == 200
    assert cookie_response.json()["session"]["session_id"] == "session-middleware"

    wrong_tenant_response = client.get(
        "/api/session/current",
        headers={"X-Session-ID": "session-middleware", "X-Tenant-ID": "tenant-b"},
    )
    assert wrong_tenant_response.status_code == 200
    assert wrong_tenant_response.json() == {"session": None}


def test_sessions_are_tenant_isolated() -> None:
    main = _load_dashboard_main()
    client = TestClient(main.app)
    _create_session(client, session_id="session-tenant-a", tenant_id="tenant-a")

    assert client.get(
        "/api/sessions/session-tenant-a",
        headers={"X-Tenant-ID": "tenant-b"},
    ).status_code == 404
    assert client.patch(
        "/api/sessions/session-tenant-a",
        headers={"X-Tenant-ID": "tenant-b"},
        json={"state": {"current_page": "database"}},
    ).status_code == 404
    assert client.delete(
        "/api/sessions/session-tenant-a",
        headers={"X-Tenant-ID": "tenant-b"},
    ).status_code == 404
    assert client.get(
        "/api/sessions/session-tenant-a",
        headers={"X-Tenant-ID": "tenant-a"},
    ).status_code == 200


def test_session_store_falls_back_when_db_pool_is_unavailable() -> None:
    main = _load_dashboard_main()

    class FailingPool:
        def acquire(self) -> None:
            raise RuntimeError("database unavailable")

    cast(Any, main)._session_store = main.SessionStore(pool=FailingPool())
    client = TestClient(main.app)

    created = _create_session(client, session_id="session-db-fallback", tenant_id="tenant-fallback")
    assert created["session_id"] == "session-db-fallback"
    assert created["metadata"]["persistence"] == "memory"
    assert created["metadata"]["persistence_degraded"] is True

    read_response = client.get(
        "/api/sessions/session-db-fallback",
        headers={"X-Tenant-ID": "tenant-fallback"},
    )
    assert read_response.status_code == 200
    assert read_response.json()["session"]["tenant_id"] == "tenant-fallback"

    blocked_response = client.patch(
        "/api/sessions/session-db-fallback",
        headers={"X-Tenant-ID": "tenant-other"},
        json={"state": {"leak": True}},
    )
    assert blocked_response.status_code == 404
    assert client.get(
        "/api/sessions/session-db-fallback",
        headers={"X-Tenant-ID": "tenant-fallback"},
    ).json()["session"]["state"] == {"current_tenant": "tenant-fallback"}

"""Dashboard session state API tests."""

from __future__ import annotations

import asyncio
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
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
    # Storage-adapter tests use the explicit test-only identity path.
    module.app.state.allow_header_auth_fallback = True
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
    assert (
        client.get("/api/sessions/session-crud", headers={"X-Tenant-ID": "tenant-a"}).status_code
        == 404
    )


def test_general_session_routes_require_authentication_without_content_pool() -> None:
    main = _load_dashboard_main()
    main.app.state.allow_header_auth_fallback = False
    client = TestClient(main.app)
    headers = {"X-Tenant-ID": "tenant-a", "X-Session-ID": "forged-content-session"}
    created = client.post(
        "/api/sessions",
        headers=headers,
        json={
            "session_id": "forged-content-session",
            "tenant_id": "tenant-a",
            "subject_id": "alice",
        },
    )
    assert created.status_code == 401
    assert client.get("/api/sessions/forged-content-session", headers=headers).status_code == 401
    assert (
        client.patch(
            "/api/sessions/forged-content-session",
            headers=headers,
            json={"state": {"page": "graph"}},
        ).status_code
        == 401
    )
    assert client.delete("/api/sessions/forged-content-session", headers=headers).status_code == 401
    assert (
        client.post("/api/sessions/forged-content-session/expire", headers=headers).status_code
        == 401
    )
    assert cast(Any, main)._session_store is None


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


def test_content_session_selector_does_not_authenticate_current_session() -> None:
    main = _load_dashboard_main()
    client = TestClient(main.app)
    _create_session(client, session_id="session-middleware", tenant_id="tenant-cookie")
    client.cookies.clear()

    read = client.get("/api/sessions/session-middleware", headers={"X-Tenant-ID": "tenant-cookie"})
    assert read.status_code == 200
    assert read.json()["session"]["tenant_id"] == "tenant-cookie"
    assert client.get("/api/session/current").status_code == 401
    assert (
        client.get(
            "/api/session/current",
            headers={"X-Session-ID": "session-middleware", "X-Tenant-ID": "tenant-cookie"},
        ).status_code
        == 401
    )
    assert (
        client.get(
            "/api/sessions/session-middleware", headers={"X-Tenant-ID": "tenant-b"}
        ).status_code
        == 404
    )


def test_current_session_uses_authenticated_cookie_identity_and_strict_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main = _load_dashboard_main()
    user = main.AuthSession(session_id="verified-login", user_id=str(uuid4()), tenant_id="default")
    main.app.dependency_overrides[main.get_current_user] = lambda: user
    record = main.SessionRecord(
        session_id=user.session_id,
        tenant_id="default",
        subject_id=user.user_id,
        state={"current_tenant": "tenant-a"},
        metadata={"persistence": "database", "persistence_degraded": False},
    )
    current = AsyncMock(return_value=record)
    monkeypatch.setattr(main, "current_dashboard_session", current)

    def forbidden_store() -> None:
        raise AssertionError("Current auth session must not use an unscoped content store")

    monkeypatch.setattr(main, "get_session_store", forbidden_store)
    client = TestClient(main.app)
    response = client.get(
        "/api/session/current?tenant_id=forged",
        headers={"X-Session-ID": "forged-session", "X-Tenant-ID": "forged"},
    )
    assert response.status_code == 200
    assert response.json()["session"]["session_id"] == "verified-login"
    current.assert_awaited_once_with(user)
    current.reset_mock()
    updated = client.patch("/api/session/current", json={"state": {"current_tenant": " tenant-b "}})
    assert updated.status_code == 200
    current.assert_awaited_once_with(user, selected_tenant="tenant-b")
    current.reset_mock()
    for payload in (
        {"state": {"current_tenant": " "}},
        {"state": {"current_tenant": "tenant-b", "role": "admin"}},
        {"state": {"current_tenant": "tenant-b"}, "subject_id": "another-user"},
        {"state": {"current_tenant": 12}},
    ):
        assert client.patch("/api/session/current", json=payload).status_code == 422
    current.assert_not_awaited()


def test_sessions_are_tenant_isolated() -> None:
    main = _load_dashboard_main()
    client = TestClient(main.app)
    _create_session(client, session_id="session-tenant-a", tenant_id="tenant-a")

    assert (
        client.get(
            "/api/sessions/session-tenant-a",
            headers={"X-Tenant-ID": "tenant-b"},
        ).status_code
        == 404
    )
    assert (
        client.patch(
            "/api/sessions/session-tenant-a",
            headers={"X-Tenant-ID": "tenant-b"},
            json={"state": {"current_page": "database"}},
        ).status_code
        == 404
    )
    assert (
        client.delete(
            "/api/sessions/session-tenant-a",
            headers={"X-Tenant-ID": "tenant-b"},
        ).status_code
        == 404
    )
    assert (
        client.get(
            "/api/sessions/session-tenant-a",
            headers={"X-Tenant-ID": "tenant-a"},
        ).status_code
        == 200
    )


def test_public_session_api_rejects_reserved_budget_session_creation() -> None:
    main = _load_dashboard_main()
    client = TestClient(main.app)

    by_id = client.post(
        "/api/sessions",
        json={
            "session_id": "budget:forged",
            "tenant_id": "tenant-a",
            "subject_id": "alice",
            "state": {},
            "metadata": {},
            "ttl_seconds": 3600,
        },
    )
    by_metadata = client.post(
        "/api/sessions",
        json={
            "session_id": "session-forged-budget",
            "tenant_id": "tenant-a",
            "subject_id": "alice",
            "state": {},
            "metadata": {"agent_budget_session": {"source": "attacker"}},
            "ttl_seconds": 3600,
        },
    )

    assert by_id.status_code == 403
    assert by_id.json()["detail"]["reason"] == "reserved_agent_budget_session"
    assert by_metadata.status_code == 403
    assert (
        client.get(
            "/api/sessions/session-forged-budget", headers={"X-Tenant-ID": "tenant-a"}
        ).status_code
        == 404
    )


def test_public_session_api_blocks_update_delete_and_expire_of_budget_session() -> None:
    main = _load_dashboard_main()
    client = TestClient(main.app)
    store = main.get_session_store()
    budget_id = "budget:server-created"
    asyncio.run(
        store.create(
            session_id=budget_id,
            tenant_id="tenant-a",
            subject_id="runtime-user",
            state={},
            metadata={
                "agent_budget_session": {
                    "schema_version": 1,
                    "source": "server_authenticated_session",
                },
                "agent_budget": {"used_tokens": 1},
            },
        )
    )

    read = client.get(f"/api/sessions/{budget_id}", headers={"X-Tenant-ID": "tenant-a"})
    current = client.get(
        "/api/session/current", headers={"X-Tenant-ID": "tenant-a", "X-Session-ID": budget_id}
    )
    update = client.patch(
        f"/api/sessions/{budget_id}",
        headers={"X-Tenant-ID": "tenant-a"},
        json={"state": {"attacker": True}},
    )
    delete = client.delete(f"/api/sessions/{budget_id}", headers={"X-Tenant-ID": "tenant-a"})
    expire = client.post(f"/api/sessions/{budget_id}/expire", headers={"X-Tenant-ID": "tenant-a"})

    assert read.status_code == 403
    assert current.status_code == 401
    assert "metadata" not in read.json()
    assert update.status_code == 403
    assert delete.status_code == 403
    assert expire.status_code == 403
    stored = asyncio.run(store.get(budget_id, tenant_id="tenant-a"))
    assert stored is not None
    assert stored.state == {}
    assert stored.metadata["agent_budget"]["used_tokens"] == 1


def test_public_session_api_rejects_reserved_budget_metadata_update() -> None:
    main = _load_dashboard_main()
    client = TestClient(main.app)
    _create_session(client, session_id="normal-session")

    response = client.patch(
        "/api/sessions/normal-session",
        headers={"X-Tenant-ID": "tenant-a"},
        json={"metadata": {"agent_budget": {"used_tokens": 0}}},
    )

    assert response.status_code == 403
    stored = client.get("/api/sessions/normal-session", headers={"X-Tenant-ID": "tenant-a"})
    assert "agent_budget" not in stored.json()["session"]["metadata"]


def test_public_session_mutation_rejects_other_authenticated_subject() -> None:
    main = _load_dashboard_main()
    request = SimpleNamespace(
        state=SimpleNamespace(
            auth_user=SimpleNamespace(
                user_id="user-a",
                email="alice@example.com",
                roles=("member",),
                is_admin=False,
            )
        )
    )
    record = main.SessionRecord(
        session_id="auth-session-other",
        tenant_id="tenant-a",
        subject_id="bob@example.com",
    )

    with pytest.raises(main.HTTPException) as exc:
        main._ensure_public_session_record_mutable(record, request=request, action="delete")

    assert exc.value.status_code == 403
    assert exc.value.detail["reason"] == "session_subject_not_allowed"


def test_session_store_falls_back_when_db_pool_is_unavailable() -> None:
    main = _load_dashboard_main()

    class FailingPool:
        def acquire(self) -> None:
            raise RuntimeError("database unavailable")

    cast(Any, main)._session_store = main.SessionStore(
        pool=FailingPool(), allow_memory_fallback=True
    )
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


def test_session_store_real_pool_failure_does_not_fall_back_to_memory() -> None:
    main = _load_dashboard_main()

    class FailingPool:
        def acquire(self) -> None:
            raise RuntimeError("database unavailable")

    store = main.SessionStore(pool=FailingPool(), allow_memory_fallback=False)
    with pytest.raises(RuntimeError, match="database unavailable"):
        asyncio.run(
            store.create(
                tenant_id="tenant-a",
                subject_id="subject-a",
                session_id="session-real-db-fails-closed",
            )
        )


def test_configured_sqlite_session_backend_survives_store_restart_and_is_tenant_scoped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main = _load_dashboard_main()
    sqlite_path = tmp_path / "sessions.sqlite3"
    config = main.RAGConfig(
        _env_file=None,
        rag_session_state_backend="sqlite",
        rag_session_state_sqlite_path=str(sqlite_path),
    )
    monkeypatch.setattr(main, "get_settings", lambda: config)
    client = TestClient(main.app)

    created = _create_session(
        client,
        session_id="sqlite-session-a",
        tenant_id="tenant-sqlite-a",
        state={"current_tenant": "tenant-sqlite-a", "page": "chat"},
    )
    assert created["metadata"]["persistence"] == "sqlite"
    assert created["metadata"]["persistence_degraded"] is False
    assert main.get_session_store().uses_configured_backend is True
    assert main.get_session_store().pool is None

    cast(Any, main)._session_store = None
    restarted_client = TestClient(main.app)

    cookie_without_tenant = restarted_client.get(
        "/api/session/current",
        headers={"X-Session-ID": "sqlite-session-a"},
    )
    assert cookie_without_tenant.status_code == 401

    read_response = restarted_client.get(
        "/api/sessions/sqlite-session-a",
        headers={"X-Tenant-ID": "tenant-sqlite-a"},
    )
    assert read_response.status_code == 200
    assert read_response.json()["session"]["state"] == {
        "current_tenant": "tenant-sqlite-a",
        "page": "chat",
    }

    wrong_tenant_response = restarted_client.get(
        "/api/sessions/sqlite-session-a",
        headers={"X-Tenant-ID": "tenant-sqlite-b"},
    )
    assert wrong_tenant_response.status_code == 404

    cookie_with_tenant = restarted_client.get(
        "/api/session/current",
        headers={"X-Tenant-ID": "tenant-sqlite-a", "X-Session-ID": "sqlite-session-a"},
    )
    assert cookie_with_tenant.status_code == 401


def test_configured_supabase_session_backend_fails_explicitly_without_sdk_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main = _load_dashboard_main()
    config = main.RAGConfig(
        _env_file=None,
        rag_session_state_backend="supabase",
        rag_session_state_supabase_url="",
        rag_session_state_supabase_key="",
    )
    monkeypatch.setattr(main, "get_settings", lambda: config)
    client = TestClient(main.app)

    response = client.post(
        "/api/sessions",
        json={
            "session_id": "supabase-misconfigured",
            "tenant_id": "tenant-a",
            "subject_id": "alice",
            "state": {},
            "metadata": {},
            "ttl_seconds": 3600,
        },
    )

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["reason"] == "session_backend_unavailable"
    assert detail["backend"] == "supabase"
    assert "Supabase session backend requires" in detail["message"]

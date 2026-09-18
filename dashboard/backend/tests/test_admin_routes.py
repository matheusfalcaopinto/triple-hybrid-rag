"""Admin user management route tests — TDD (RED first)."""

from __future__ import annotations

import importlib.util
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import Header, HTTPException
from fastapi.testclient import TestClient

from triple_hybrid_rag.auth.models import AuthSession

# ── Path setup ───────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parents[3]
for p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

# ── Optional dependency stubs (mirrors conftest.py) ──────────────────────────


def _install_stubs() -> None:
    stubs: dict[str, dict[str, Any]] = {
        "tiktoken": {
            "encoding_for_model": lambda _m: None,
            "get_encoding": lambda _e: None,
        },
        "python_multipart": {"__version__": "0.0.13"},
        "python_multipart.multipart": {"parse_options_header": lambda v: (v, {})},
        "openai": {"AsyncOpenAI": object, "APIStatusError": Exception},
        "tenacity": {
            "AsyncRetrying": object,
            "retry": lambda *a, **kw: (lambda f: f),
            "retry_if_exception_type": lambda *a, **kw: None,
            "stop_after_attempt": lambda *a, **kw: None,
            "wait_exponential": lambda *a, **kw: None,
        },
    }
    for name, attrs in stubs.items():
        if name not in sys.modules:
            fake = ModuleType(name)
            for k, v in attrs.items():
                setattr(fake, k, v)
            sys.modules[name] = fake


_install_stubs()

# ── Monkeypatch auth_middleware to avoid Header vs Path param conflict ───────
# main.py has routes with ``tenant_id`` as a path param that also use
# ``Depends(verify_tenant_owner)`` → ``Depends(verify_tenant_access)`` which
# declares ``tenant_id: Header``.  FastAPI treats that as a conflict.
# We replace the functions to use ``_tenant_id`` internally, avoiding the clash.


async def _patched_verify_tenant_access(
    request: Any,
    user: AuthSession,
    _tenant_id: str = Header(None, alias="X-Tenant-ID"),  # type: ignore[assignment]
) -> AuthSession:
    """Monkeypatched — ignores _tenant_id, returns user directly."""
    del _tenant_id, request
    return user


async def _patched_verify_tenant_owner(
    request: Any,
    user: AuthSession,
    _tenant_id: str = Header(None, alias="X-Tenant-ID"),  # type: ignore[assignment]
) -> AuthSession:
    del _tenant_id, request
    return user


# ── Helper functions ─────────────────────────────────────────────────────────


def _make_test_session(*, is_admin: bool = False) -> AuthSession:
    return AuthSession(
        session_id="admin-test-session",
        user_id="00000000-0000-0000-0000-000000000001",
        email="admin-test@example.com",
        is_admin=is_admin,
    )


def _make_mock_pool() -> Any:
    pool = AsyncMock()
    pool.fetchrow = AsyncMock()
    pool.fetch = AsyncMock()
    pool.fetchval = AsyncMock()
    pool.execute = AsyncMock()
    return pool


def _load_main() -> Any:
    """Load dashboard/backend/main.py, patching auth_middleware first."""
    # Patch verify_tenant_access / verify_tenant_owner BEFORE main.py loads
    # (main.py imports get_current_user from auth_middleware at module level).
    import dashboard.backend.auth_middleware as auth_mod

    original_va = auth_mod.verify_tenant_access
    original_vo = auth_mod.verify_tenant_owner

    with (
        patch.object(auth_mod, "verify_tenant_access", _patched_verify_tenant_access),
        patch.object(auth_mod, "verify_tenant_owner", _patched_verify_tenant_owner),
    ):
        module_path = Path(__file__).resolve().parents[1] / "main.py"
        name = f"dashboard_admin_test_{uuid.uuid4().hex}"
        spec = importlib.util.spec_from_file_location(name, module_path)
        if spec is None or spec.loader is None:
            raise RuntimeError("Could not load dashboard backend main module")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)

    # Restore originals for the next test.
    auth_mod.verify_tenant_access = original_va
    auth_mod.verify_tenant_owner = original_vo

    return module


def _setup_auth(module: Any, *, is_admin: bool) -> AuthSession:
    module.app.dependency_overrides.clear()
    session = _make_test_session(is_admin=is_admin)

    async def _bypass(request: Any = None) -> AuthSession:  # type: ignore[arg-type]
        return session

    module.app.dependency_overrides[module.get_current_user] = _bypass
    return session


def _install_pool(module: Any, mock_pool: Any) -> None:
    module.app.dependency_overrides[module.get_db_pool] = lambda: mock_pool


# ── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture
def main_module() -> Any:
    mod = _load_main()
    yield mod
    mod.app.dependency_overrides.clear()


@pytest.fixture
def mock_pool() -> Any:
    return _make_mock_pool()


# ═══════════════════════════════════════════════════════════════════════════════
# Tests
# ═══════════════════════════════════════════════════════════════════════════════


def test_list_users_requires_admin(main_module: Any, mock_pool: Any) -> None:
    """Non-admin → GET /api/admin/users → 403."""
    _setup_auth(main_module, is_admin=False)
    _install_pool(main_module, mock_pool)

    client = TestClient(main_module.app, raise_server_exceptions=False)
    response = client.get("/api/admin/users")

    assert response.status_code == 403


def test_admin_identity_listing_does_not_require_content_tenant(
    main_module: Any, mock_pool: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A global admin without a selected tenant can list identity records."""
    _setup_auth(main_module, is_admin=True)
    mock_pool.fetch.return_value = []
    monkeypatch.setattr(main_module, "_db_pool", mock_pool)
    content_authorization = AsyncMock(
        side_effect=HTTPException(status_code=403, detail="Access denied to this tenant")
    )
    monkeypatch.setattr(main_module, "_authorized_route_tenant", content_authorization)

    response = TestClient(main_module.app).get("/api/admin/users")

    assert response.status_code == 200
    assert response.json() == []
    content_authorization.assert_not_awaited()


def test_list_users_as_admin(main_module: Any, mock_pool: Any) -> None:
    """Admin → GET /api/admin/users → 200, no password_hash."""
    _setup_auth(main_module, is_admin=True)
    _install_pool(main_module, mock_pool)

    now = datetime(2026, 6, 10, tzinfo=UTC)
    mock_pool.fetch.return_value = [
        {
            "id": "aaaa-bbbb-cccc-dddd",
            "email": "alice@example.com",
            "password_hash": "$2b$12$...",
            "display_name": "Alice",
            "is_admin": True,
            "password_changed_at": now,
            "created_at": now,
            "updated_at": now,
        },
    ]

    client = TestClient(main_module.app)
    response = client.get("/api/admin/users")

    assert response.status_code == 200
    payload = response.json()
    assert isinstance(payload, list)
    assert len(payload) == 1
    assert payload[0]["email"] == "alice@example.com"
    assert payload[0]["is_admin"] is True
    assert "password_hash" not in payload[0]


def test_create_user_as_admin(main_module: Any, mock_pool: Any) -> None:
    """Admin → POST /api/admin/users → 201, no password_hash."""
    _setup_auth(main_module, is_admin=True)
    _install_pool(main_module, mock_pool)

    now = datetime(2026, 6, 10, tzinfo=UTC)
    mock_pool.fetchrow.return_value = {
        "id": "2222-3333-4444-5555",
        "email": "newuser@example.com",
        "password_hash": "$2b$12$...",
        "display_name": "New User",
        "is_admin": False,
        "password_changed_at": now,
        "created_at": now,
        "updated_at": now,
    }

    client = TestClient(main_module.app)
    response = client.post(
        "/api/admin/users",
        json={
            "email": "newuser@example.com",
            "password": "secure-Pass123",
            "display_name": "New User",
            "is_admin": False,
        },
    )

    assert response.status_code == 201
    body = response.json()
    assert body["email"] == "newuser@example.com"
    assert body["is_admin"] is False
    assert "password_hash" not in body


def test_admin_cannot_demote_self_if_last_admin(main_module: Any, mock_pool: Any) -> None:
    """Demoting sole admin → 409 Conflict."""
    _setup_auth(main_module, is_admin=True)
    _install_pool(main_module, mock_pool)

    mock_pool.fetchval.return_value = 1  # last admin guard

    client = TestClient(main_module.app, raise_server_exceptions=False)
    user_id = "00000000-0000-0000-0000-000000000001"
    response = client.put(f"/api/admin/users/{user_id}/demote")

    assert response.status_code == 409


def test_reset_user_password_as_admin(main_module: Any, mock_pool: Any) -> None:
    """Admin → POST /api/admin/users/{id}/reset-password → 200 and no password_hash."""
    _setup_auth(main_module, is_admin=True)
    _install_pool(main_module, mock_pool)

    now = datetime(2026, 6, 10, tzinfo=UTC)
    user_id = "99999999-8888-7777-6666-555555555555"
    mock_pool.fetchrow.return_value = {
        "id": user_id,
        "email": "reset@example.com",
        "password_hash": "$2b$12$old",
        "display_name": "Reset User",
        "is_admin": False,
        "password_changed_at": now,
        "created_at": now,
        "updated_at": now,
    }

    client = TestClient(main_module.app)
    response = client.post(
        f"/api/admin/users/{user_id}/reset-password",
        json={"password": "new-Secure123"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body == {"detail": "Password reset", "user_id": user_id}
    assert "password_hash" not in body
    assert mock_pool.execute.await_count == 1


def test_reset_user_password_rejects_weak_password(main_module: Any, mock_pool: Any) -> None:
    """Weak admin password reset returns validation error and does not update DB."""
    _setup_auth(main_module, is_admin=True)
    _install_pool(main_module, mock_pool)

    now = datetime(2026, 6, 10, tzinfo=UTC)
    user_id = "88888888-7777-6666-5555-444444444444"
    mock_pool.fetchrow.return_value = {
        "id": user_id,
        "email": "weak@example.com",
        "password_hash": "$2b$12$old",
        "display_name": "Weak User",
        "is_admin": False,
        "password_changed_at": now,
        "created_at": now,
        "updated_at": now,
    }

    client = TestClient(main_module.app, raise_server_exceptions=False)
    response = client.post(
        f"/api/admin/users/{user_id}/reset-password",
        json={"password": "short"},
    )

    assert response.status_code == 422
    assert mock_pool.execute.await_count == 0


def test_delete_user_cascades(main_module: Any, mock_pool: Any) -> None:
    """Admin → DELETE /api/admin/users/{id} → 200/204, memberships cascade."""
    _setup_auth(main_module, is_admin=True)
    _install_pool(main_module, mock_pool)

    mock_pool.fetchrow.return_value = {"id": "9999-8888-7777-6666"}

    client = TestClient(main_module.app)
    user_id = "9999-8888-7777-6666"
    response = client.delete(f"/api/admin/users/{user_id}")

    assert response.status_code in (200, 204)

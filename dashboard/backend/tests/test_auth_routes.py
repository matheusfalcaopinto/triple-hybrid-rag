"""TDD tests for auth routes — login, logout, me."""

from __future__ import annotations

import asyncio
import importlib.util
import sys
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any, cast
from unittest.mock import AsyncMock, patch

import asyncpg
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from triple_hybrid_rag.auth.hashing import hash_password

# ── Fake deps (same pattern as test_session_state.py) ────────────────────────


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


# ── Test fixtures ────────────────────────────────────────────────────────────

VALID_EMAIL = "alice@example.com"
VALID_PASSWORD = "test-password-123"
VALID_PASSWORD_HASH = hash_password(VALID_PASSWORD)
USER_ID = str(uuid.uuid4())
TENANT_OWNER_ID = "tenant-owner"
TENANT_MEMBER_ID = "tenant-member"


def _future_expiry() -> datetime:
    """Return a datetime 24 hours in the future for non-expired session mocks."""
    return datetime.now(UTC) + timedelta(hours=24)


_USER_ROW: dict[str, Any] = {
    "id": USER_ID,
    "email": VALID_EMAIL,
    "password_hash": VALID_PASSWORD_HASH,
    "display_name": "Alice",
    "is_admin": True,
    "password_changed_at": datetime(2025, 1, 1, tzinfo=UTC),
    "created_at": datetime(2025, 1, 1, tzinfo=UTC),
    "updated_at": datetime(2025, 1, 1, tzinfo=UTC),
}

_TENANT_OWNER_ROW: dict[str, Any] = {
    "id": TENANT_OWNER_ID,
    "display_name": "Acme Corp",
    "role": "owner",
}

_TENANT_MEMBER_ROW: dict[str, Any] = {
    "id": TENANT_MEMBER_ID,
    "display_name": "Startup Inc",
    "role": "member",
}


def _make_mock_row(fields: dict[str, Any]) -> Any:
    """Return a mock that supports both dict-style and attribute access like asyncpg.Record."""
    mock = AsyncMock()
    mock.__getitem__ = lambda self, key, _f=fields: _f[key]  # type: ignore[union-attr]
    mock.get = lambda self, key, default=None, _f=fields: _f.get(key, default)  # type: ignore[union-attr]
    for k, v in fields.items():
        setattr(mock, k, v)
    return mock


# ── Module loader ────────────────────────────────────────────────────────────


def _load_dashboard_main() -> ModuleType:
    _install_optional_dependency_stubs()
    module_path = Path(__file__).resolve().parents[1] / "main.py"
    module_name = f"dashboard_backend_auth_under_test_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    cast(Any, module)._db_pool = None
    cast(Any, module)._session_store = None
    return module


# ── Cookies helper ───────────────────────────────────────────────────────────


def _cookies_from_response(response: Any) -> dict[str, str]:
    """Extract cookies from Set-Cookie headers into a dict."""
    cookies: dict[str, str] = {}
    for header in response.headers.get_list("set-cookie"):
        parts = header.split(";")
        if "=" in parts[0]:
            key, val = parts[0].strip().split("=", 1)
            cookies[key] = val
    return cookies


# ── Tests ────────────────────────────────────────────────────────────────────


def test_login_success() -> None:
    """Correct email/password → 200, cookie set, returns user+tenants."""
    main = _load_dashboard_main()

    session_id = uuid.uuid4().hex
    now = datetime.now(UTC)
    _session_row = {
        "session_id": session_id,
        "tenant_id": "default",
        "user_id": USER_ID,
        "expires_at": now,
        "created_at": now,
    }

    mock_conn = AsyncMock()
    mock_conn.close = AsyncMock()

    async def _fetchrow(*args: Any, **_kwargs: Any) -> Any:
        query: str = args[0] if args else ""
        if "FROM rag_users WHERE email" in query:
            return _make_mock_row(_USER_ROW)
        if "FROM rag_session_state WHERE session_id" in query:
            return _make_mock_row(_session_row)
        if "FROM rag_users WHERE id" in query:
            return _make_mock_row(_USER_ROW)
        return None

    async def _fetch(*args: Any, **_kwargs: Any) -> list[Any]:
        query: str = args[0] if args else ""
        if "rag_user_tenant_memberships" in query:
            return [
                _make_mock_row(_TENANT_OWNER_ROW),
                _make_mock_row(_TENANT_MEMBER_ROW),
            ]
        return []

    async def _execute(*_args: Any, **_kwargs: Any) -> str:
        return "INSERT 0 1"

    mock_conn.fetchrow = _fetchrow
    mock_conn.fetch = _fetch
    mock_conn.execute = _execute

    mock_connect = AsyncMock(return_value=mock_conn)

    with patch.object(asyncpg, "connect", mock_connect):
        response = TestClient(main.app).post(
            "/api/auth/login",
            json={"email": VALID_EMAIL, "password": VALID_PASSWORD},
        )

    assert response.status_code == 200, f"Expected 200, got {response.status_code}: {response.text}"
    body = response.json()
    assert "session_id" in body
    assert body["session_id"]
    assert "user" in body
    assert body["user"]["email"] == VALID_EMAIL
    assert body["user"]["display_name"] == "Alice"
    assert "password_hash" not in body
    assert "password_hash" not in body.get("user", {})
    assert "tenants" in body
    assert len(body["tenants"]) == 2
    tenant_ids = [t["id"] for t in body["tenants"]]
    assert TENANT_OWNER_ID in tenant_ids
    assert TENANT_MEMBER_ID in tenant_ids

    cookies = _cookies_from_response(response)
    assert "thr_session_id" in cookies
    cookie_val = response.cookies.get("thr_session_id")
    assert cookie_val is not None
    assert len(cookie_val) == 32  # uuid4 hex


def test_login_wrong_password() -> None:
    """Wrong password → 401 with descriptive message."""
    main = _load_dashboard_main()

    mock_conn = AsyncMock()
    mock_conn.close = AsyncMock()

    async def _fetchrow(*args: Any, **_kwargs: Any) -> Any:
        query: str = args[0] if args else ""
        if "FROM rag_users WHERE email" in query:
            return _make_mock_row(_USER_ROW)
        return None

    mock_conn.fetchrow = _fetchrow
    mock_conn.fetch = AsyncMock(return_value=[])

    mock_connect = AsyncMock(return_value=mock_conn)

    with patch.object(asyncpg, "connect", mock_connect):
        response = TestClient(main.app).post(
            "/api/auth/login",
            json={"email": VALID_EMAIL, "password": "wrong-password"},
        )

    assert response.status_code == 401
    body = response.json()
    assert "detail" in body
    assert "thr_session_id" not in _cookies_from_response(response)


def test_login_nonexistent_email() -> None:
    """Nonexistent email → 401, same message as wrong password (no user enumeration)."""
    main = _load_dashboard_main()

    mock_conn = AsyncMock()
    mock_conn.close = AsyncMock()
    mock_conn.fetchrow = AsyncMock(return_value=None)  # No user found
    mock_conn.fetch = AsyncMock(return_value=[])

    mock_connect = AsyncMock(return_value=mock_conn)

    with patch.object(asyncpg, "connect", mock_connect):
        response = TestClient(main.app).post(
            "/api/auth/login",
            json={"email": "nonexistent@example.com", "password": VALID_PASSWORD},
        )

    assert response.status_code == 401
    body_wrong_email = response.json()

    # Verify same error message is used for wrong password
    mock_conn2 = AsyncMock()
    mock_conn2.close = AsyncMock()

    async def _fetchrow_user_wrong_pw(*args: Any, **_kwargs: Any) -> Any:
        return _make_mock_row(_USER_ROW)

    mock_conn2.fetchrow = _fetchrow_user_wrong_pw
    mock_conn2.fetch = AsyncMock(return_value=[])

    mock_connect2 = AsyncMock(return_value=mock_conn2)
    with patch.object(asyncpg, "connect", mock_connect2):
        resp2 = TestClient(main.app).post(
            "/api/auth/login",
            json={"email": VALID_EMAIL, "password": "wrong-password"},
        )
    body_wrong_pw = resp2.json()

    assert body_wrong_email["detail"] == body_wrong_pw["detail"]


def test_logout_invalidates_session() -> None:
    """Login → logout → subsequent me request returns 401."""
    main = _load_dashboard_main()

    session_id = uuid.uuid4().hex
    _session_row = {
        "session_id": session_id,
        "tenant_id": "default",
        "user_id": USER_ID,
        "expires_at": _future_expiry(),
        "created_at": datetime.now(UTC),
    }

    # Phase 1: Login
    mock_conn = AsyncMock()
    mock_conn.close = AsyncMock()

    async def _fetchrow(*args: Any, **_kwargs: Any) -> Any:
        query: str = args[0] if args else ""
        if "FROM rag_users WHERE email" in query:
            return _make_mock_row(_USER_ROW)
        if "FROM rag_session_state WHERE session_id" in query:
            return _make_mock_row(_session_row)
        if "FROM rag_users WHERE id" in query:
            return _make_mock_row(_USER_ROW)
        return None

    async def _fetch(*args: Any, **_kwargs: Any) -> list[Any]:
        query: str = args[0] if args else ""
        if "rag_user_tenant_memberships" in query:
            return [
                _make_mock_row(_TENANT_OWNER_ROW),
            ]
        return []

    mock_conn.fetchrow = _fetchrow
    mock_conn.fetch = _fetch
    mock_conn.execute = AsyncMock(return_value="INSERT 0 1")

    mock_connect = AsyncMock(return_value=mock_conn)

    with patch.object(asyncpg, "connect", mock_connect):
        login_resp = TestClient(main.app).post(
            "/api/auth/login",
            json={"email": VALID_EMAIL, "password": VALID_PASSWORD},
        )
    assert login_resp.status_code == 200
    session_cookie_key = login_resp.cookies.get("thr_session_id")
    assert session_cookie_key is not None

    # Phase 2: Logout (uses mocked get_current_user + DELETE)
    mock_conn2 = AsyncMock()
    mock_conn2.close = AsyncMock()

    async def _fetchrow_logout(*args: Any, **_kwargs: Any) -> Any:
        query: str = args[0] if args else ""
        if "FROM rag_session_state WHERE session_id" in query:
            return _make_mock_row(_session_row)
        if "FROM rag_users WHERE id" in query:
            return _make_mock_row(_USER_ROW)
        return None

    mock_conn2.fetchrow = _fetchrow_logout
    mock_conn2.execute = AsyncMock(return_value="DELETE 1")

    mock_connect2 = AsyncMock(return_value=mock_conn2)

    with patch.object(asyncpg, "connect", mock_connect2):
        logout_resp = TestClient(main.app).post(
            "/api/auth/logout",
            cookies={"thr_session_id": session_cookie_key},
        )
    assert logout_resp.status_code == 200

    # Phase 3: /me with deleted session → 401
    mock_conn3 = AsyncMock()
    mock_conn3.close = AsyncMock()
    mock_conn3.fetchrow = AsyncMock(return_value=None)  # session not found

    mock_connect3 = AsyncMock(return_value=mock_conn3)

    with patch.object(asyncpg, "connect", mock_connect3):
        me_resp = TestClient(main.app).get(
            "/api/auth/me",
            cookies={"thr_session_id": session_cookie_key},
        )
    assert me_resp.status_code == 401


def test_me_returns_current_user() -> None:
    """Authenticated me request returns correct email + tenants."""
    main = _load_dashboard_main()

    session_id = uuid.uuid4().hex
    _session_row = {
        "session_id": session_id,
        "tenant_id": "default",
        "user_id": USER_ID,
        "expires_at": _future_expiry(),
        "created_at": datetime.now(UTC),
    }

    mock_conn = AsyncMock()
    mock_conn.close = AsyncMock()

    async def _fetchrow(*args: Any, **_kwargs: Any) -> Any:
        query: str = args[0] if args else ""
        if "FROM rag_session_state WHERE session_id" in query:
            return _make_mock_row(_session_row)
        if "FROM rag_users WHERE id" in query:
            return _make_mock_row(_USER_ROW)
        return None

    async def _fetch(*args: Any, **_kwargs: Any) -> list[Any]:
        query: str = args[0] if args else ""
        if "rag_user_tenant_memberships" in query:
            return [
                _make_mock_row(_TENANT_OWNER_ROW),
                _make_mock_row(_TENANT_MEMBER_ROW),
            ]
        return []

    mock_conn.fetchrow = _fetchrow
    mock_conn.fetch = _fetch

    mock_connect = AsyncMock(return_value=mock_conn)

    with patch.object(asyncpg, "connect", mock_connect):
        response = TestClient(main.app).get(
            "/api/auth/me",
            cookies={"thr_session_id": session_id},
        )

    assert response.status_code == 200, f"Expected 200, got {response.status_code}: {response.text}"
    body = response.json()
    assert body["email"] == VALID_EMAIL
    assert body["display_name"] == "Alice"
    assert "password_hash" not in body
    assert "tenants" in body
    assert len(body["tenants"]) == 2


def test_me_unauthenticated() -> None:
    """No cookie → 401."""
    main = _load_dashboard_main()

    mock_conn = AsyncMock()
    mock_conn.close = AsyncMock()
    mock_conn.fetchrow = AsyncMock(return_value=None)

    mock_connect = AsyncMock(return_value=mock_conn)

    with patch.object(asyncpg, "connect", mock_connect):
        response = TestClient(main.app).get("/api/auth/me")

    assert response.status_code == 401
    body = response.json()
    assert "detail" in body


def test_auth_connection_pool_failure_does_not_fall_back_to_direct_connect(
    monkeypatch: Any,
) -> None:
    import dashboard.backend.auth_middleware as auth_middleware

    class FailingPool:
        async def acquire(self) -> None:
            raise RuntimeError("pool down")

    async def forbidden_connect(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("direct auth connection fallback attempted")

    monkeypatch.setattr(auth_middleware, "_pool", FailingPool())
    monkeypatch.setattr(auth_middleware.asyncpg, "connect", forbidden_connect)

    async def run() -> None:
        with pytest.raises(HTTPException) as exc_info:
            async with auth_middleware._connection():
                pass
        assert exc_info.value.status_code == 503

    asyncio.run(run())

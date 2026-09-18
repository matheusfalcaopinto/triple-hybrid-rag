# pyright: reportAny=false, reportExplicitAny=false, reportUnusedParameter=false, reportUnusedCallResult=false

"""TDD tests for tenant management routes.

RED phase — these tests will fail until the routes are implemented in main.py.
After implementation, they verify all six tenant management endpoints.
"""

from __future__ import annotations

import importlib.util
import sys
import uuid
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest
from fastapi import Request
from fastapi.testclient import TestClient

from dashboard.backend.tests.auth_bypass import make_test_session
from triple_hybrid_rag.auth.models import AuthSession

OWNER_USER_ID = "00000000-0000-0000-0000-000000000001"
MEMBER_USER_ID = "00000000-0000-0000-0000-000000000002"
TENANT_ID = "acme-corp"


# ── stub helpers ─────────────────────────────────────────────────────────────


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
    if "tenacity" not in sys.modules:
        fake_tenacity = ModuleType("tenacity")
        fake_tenacity_any = cast(Any, fake_tenacity)
        fake_tenacity_any.retry = lambda *a, **kw: (lambda func: func)
        fake_tenacity_any.stop_after_attempt = lambda *_a, **_kw: None
        fake_tenacity_any.wait_exponential = lambda *_a, **_kw: None
        sys.modules["tenacity"] = fake_tenacity


def _load_dashboard_main() -> ModuleType:
    _install_optional_dependency_stubs()
    module_path = Path(__file__).resolve().parents[1] / "main.py"
    module_name = f"dashboard_backend_tenant_routes_ut_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# ── fake pool & connection ────────────────────────────────────────────────────


class FakeConnection:
    """A fake asyncpg connection whose fetch/fetchrow/execute methods
    can be replaced per-test to return canned data."""

    def __init__(self) -> None:
        self.fetchval_calls: list[tuple[Any, ...]] = []
        self.fetchrow_calls: list[tuple[Any, ...]] = []
        self.fetch_calls: list[tuple[Any, ...]] = []
        self.execute_calls: list[tuple[Any, ...]] = []

    async def fetchval(self, *args: Any) -> int | None:
        self.fetchval_calls.append(args)
        return None

    async def fetchrow(self, *args: Any) -> dict[str, Any] | None:
        self.fetchrow_calls.append(args)
        return None

    async def fetch(self, *args: Any) -> list[dict[str, Any]]:
        self.fetch_calls.append(args)
        return []

    async def execute(self, *args: Any) -> str:
        self.execute_calls.append(args)
        return "DELETE 0"


class FakeAcquire(AbstractAsyncContextManager[FakeConnection]):
    def __init__(self, connection: FakeConnection) -> None:
        self.connection = connection

    async def __aenter__(self) -> FakeConnection:
        return self.connection

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        return None


class FakePool:
    def __init__(self) -> None:
        self.connection = FakeConnection()

    def acquire(self) -> FakeAcquire:
        return FakeAcquire(self.connection)


# ── canned-data helpers ──────────────────────────────────────────────────────


def _make_user_row(user_id: str, email: str, display_name: str) -> dict[str, Any]:
    return {
        "id": user_id,
        "email": email,
        "display_name": display_name,
        "is_admin": False,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# OVERRIDE HELPERS
# ═══════════════════════════════════════════════════════════════════════════════


def _override_get_current_user(main: ModuleType, session: AuthSession) -> None:
    async def _bypass(request: Request) -> AuthSession:  # noqa: ARG001
        return session

    main.app.dependency_overrides[main.get_current_user] = _bypass


def _clear_overrides(main: ModuleType) -> None:
    main.app.dependency_overrides.clear()


# ═══════════════════════════════════════════════════════════════════════════════
# TESTS
# ═══════════════════════════════════════════════════════════════════════════════


def test_list_tenants_for_user(monkeypatch: pytest.MonkeyPatch) -> None:
    main = _load_dashboard_main()
    pool = FakePool()

    monkeypatch.setattr(
        pool.connection,
        "fetch",
        _make_recording_fetch(
            pool.connection,
            [
                {"id": "acme-corp", "display_name": "Acme Corporation", "role": "owner"},
                {"id": "startup-inc", "display_name": "Startup Inc", "role": "member"},
            ],
        ),
    )

    mock_user = make_test_session(user_id=OWNER_USER_ID, email="owner@example.com")
    _override_get_current_user(main, mock_user)
    main.app.dependency_overrides[main.get_db_pool] = lambda: pool

    try:
        client = TestClient(main.app)
        response = client.get("/api/tenants", cookies={"thr_session_id": "test-session"})
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 2
        assert data[0] == {"id": "acme-corp", "display_name": "Acme Corporation", "role": "owner"}
        assert data[1] == {"id": "startup-inc", "display_name": "Startup Inc", "role": "member"}
    finally:
        _clear_overrides(main)


def test_create_tenant_auto_owner() -> None:
    main = _load_dashboard_main()
    pool = FakePool()

    mock_user = make_test_session(user_id=OWNER_USER_ID, email="owner@example.com")
    _override_get_current_user(main, mock_user)
    main.app.dependency_overrides[main.get_db_pool] = lambda: pool

    try:
        client = TestClient(main.app)
        response = client.post(
            "/api/tenants",
            json={"id": "new-tenant", "display_name": "New Tenant"},
            cookies={"thr_session_id": "test-session"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["id"] == "new-tenant"
        assert data["display_name"] == "New Tenant"
        assert data["role"] == "owner"

        # Verify inserts: (1) tenant creation, (2) ownership membership
        assert len(pool.connection.execute_calls) >= 2
        tenant_call = pool.connection.execute_calls[0]
        assert "rag_tenants" in str(tenant_call[0])
        assert tenant_call[1] == "new-tenant"
        assert tenant_call[2] == "New Tenant"
        assert tenant_call[3] == OWNER_USER_ID
        member_call = pool.connection.execute_calls[1]
        assert "rag_user_tenant_memberships" in str(member_call[0])
        assert member_call[1] == OWNER_USER_ID
        assert member_call[2] == "new-tenant"
        # role='owner' is hardcoded in the SQL VALUES clause, not a parameter
    finally:
        _clear_overrides(main)


def test_delete_tenant_as_owner(monkeypatch: pytest.MonkeyPatch) -> None:
    main = _load_dashboard_main()
    pool = FakePool()

    async def _fetchrow(*args: Any) -> dict[str, Any] | None:
        pool.connection.fetchrow_calls.append(args)
        sql = str(args[0]).lower()
        if "from rag_user_tenant_memberships" in sql:
            return {"role": "owner"}
        return None

    monkeypatch.setattr(pool.connection, "fetchrow", _fetchrow)
    monkeypatch.setattr(
        pool.connection, "execute", _make_recording_execute(pool.connection, "DELETE 1")
    )

    owner_session = make_test_session(user_id=OWNER_USER_ID, email="owner@example.com")
    _override_get_current_user(main, owner_session)
    main.app.dependency_overrides[main.get_db_pool] = lambda: pool

    try:
        client = TestClient(main.app)
        response = client.delete(
            f"/api/tenants/{TENANT_ID}",
            cookies={"thr_session_id": "test-session"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["deleted"] is True
        assert data["tenant_id"] == TENANT_ID

        delete_calls = [
            c for c in pool.connection.execute_calls if "DELETE FROM rag_tenants" in str(c[0])
        ]
        assert len(delete_calls) == 1
    finally:
        _clear_overrides(main)


def test_delete_tenant_as_non_owner(monkeypatch: pytest.MonkeyPatch) -> None:
    main = _load_dashboard_main()
    pool = FakePool()

    async def _fetchrow(*args: Any) -> dict[str, Any] | None:
        pool.connection.fetchrow_calls.append(args)
        sql = str(args[0]).lower()
        if "from rag_user_tenant_memberships" in sql:
            return {"role": "member"}
        return None

    monkeypatch.setattr(pool.connection, "fetchrow", _fetchrow)

    non_owner = make_test_session(user_id=MEMBER_USER_ID, email="member@example.com")
    _override_get_current_user(main, non_owner)
    main.app.dependency_overrides[main.get_db_pool] = lambda: pool

    try:
        client = TestClient(main.app)
        response = client.delete(
            f"/api/tenants/{TENANT_ID}",
            cookies={"thr_session_id": "test-session"},
        )
        assert response.status_code == 403
        data = response.json()
        assert "Owner access required" in data.get("detail", "")

        delete_calls = [
            c for c in pool.connection.execute_calls if "DELETE FROM rag_tenants" in str(c[0])
        ]
        assert len(delete_calls) == 0
    finally:
        _clear_overrides(main)


def test_invite_member(monkeypatch: pytest.MonkeyPatch) -> None:
    main = _load_dashboard_main()
    pool = FakePool()

    invited_user_id = MEMBER_USER_ID

    async def _fetchrow(*args: Any) -> dict[str, Any] | None:
        pool.connection.fetchrow_calls.append(args)
        sql = str(args[0]).lower()
        if "from rag_user_tenant_memberships" in sql:
            return {"role": "owner"}
        if "from rag_users" in sql:
            return _make_user_row(invited_user_id, "member@example.com", "Member")
        return None

    monkeypatch.setattr(pool.connection, "fetchrow", _fetchrow)
    monkeypatch.setattr(
        pool.connection, "execute", _make_recording_execute(pool.connection, "INSERT 0 1")
    )

    owner_session = make_test_session(user_id=OWNER_USER_ID, email="owner@example.com")
    _override_get_current_user(main, owner_session)
    main.app.dependency_overrides[main.get_db_pool] = lambda: pool

    try:
        client = TestClient(main.app)
        response = client.post(
            f"/api/tenants/{TENANT_ID}/members",
            json={"email": "member@example.com"},
            cookies={"thr_session_id": "test-session"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["user_id"] == invited_user_id
        assert data["tenant_id"] == TENANT_ID
        assert data["role"] == "member"

        insert_calls = [
            c for c in pool.connection.execute_calls if "rag_user_tenant_memberships" in str(c[0])
        ]
        assert len(insert_calls) == 1
    finally:
        _clear_overrides(main)


def test_remove_member(monkeypatch: pytest.MonkeyPatch) -> None:
    main = _load_dashboard_main()
    pool = FakePool()

    async def _fetchrow(*args: Any) -> dict[str, Any] | None:
        pool.connection.fetchrow_calls.append(args)
        sql = str(args[0]).lower()
        if "from rag_user_tenant_memberships" in sql:
            return {"role": "owner"}
        return None

    monkeypatch.setattr(pool.connection, "fetchrow", _fetchrow)
    monkeypatch.setattr(
        pool.connection, "execute", _make_recording_execute(pool.connection, "DELETE 1")
    )

    owner_session = make_test_session(user_id=OWNER_USER_ID, email="owner@example.com")
    _override_get_current_user(main, owner_session)
    main.app.dependency_overrides[main.get_db_pool] = lambda: pool

    try:
        client = TestClient(main.app)
        response = client.delete(
            f"/api/tenants/{TENANT_ID}/members/{MEMBER_USER_ID}",
            cookies={"thr_session_id": "test-session"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["removed"] is True
        assert data["user_id"] == MEMBER_USER_ID
        assert data["tenant_id"] == TENANT_ID

        delete_calls = [
            c
            for c in pool.connection.execute_calls
            if "DELETE FROM rag_user_tenant_memberships" in str(c[0])
        ]
        assert len(delete_calls) == 1
        assert delete_calls[0][1] == TENANT_ID
        assert delete_calls[0][2] == MEMBER_USER_ID
    finally:
        _clear_overrides(main)


# ── canned-return factories ──────────────────────────────────────────────────


def _make_recording_fetch(conn: FakeConnection, rows: list[dict[str, Any]]) -> Any:
    async def _fetch(*args: Any) -> list[dict[str, Any]]:
        conn.fetch_calls.append(args)
        return rows

    return _fetch


def _make_recording_execute(conn: FakeConnection, result: str) -> Any:
    async def _execute(*args: Any) -> str:
        conn.execute_calls.append(args)
        return result

    return _execute

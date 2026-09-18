"""Focused contracts for authenticated dashboard session selection."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi import HTTPException

from dashboard.backend import auth_middleware
from triple_hybrid_rag.auth.models import AuthSession

USER_ID = "11111111-1111-1111-1111-111111111111"
NOW = datetime(2026, 9, 11, 12, 0, tzinfo=UTC)


def _future_expiry() -> datetime:
    return datetime.now(UTC) + timedelta(hours=1)


class FakeTransaction:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *_args: object) -> None:
        return None


class FakeConnection:
    def __init__(
        self,
        *,
        session_row: dict[str, Any] | None,
        memberships: list[str],
        drop_row_on_update: bool = False,
    ) -> None:
        self.session_row = session_row
        self.memberships = memberships
        self.drop_row_on_update = drop_row_on_update
        self.fetchrow_calls: list[tuple[Any, ...]] = []
        self.fetch_calls: list[tuple[Any, ...]] = []
        self.execute_calls: list[tuple[Any, ...]] = []
        self.events: list[str] = []
        self.closed = False

    def transaction(self) -> FakeTransaction:
        return FakeTransaction()

    async def fetchrow(self, *args: Any) -> dict[str, Any] | None:
        self.fetchrow_calls.append(args)
        query = str(args[0]).lower()
        self.events.append(
            "fetchrow:update" if "update rag_session_state" in query else "fetchrow:select"
        )
        if "select session_id" in query and "from rag_session_state" in query:
            return self.session_row
        if "update rag_session_state" in query:
            if self.session_row is None or self.drop_row_on_update:
                self.session_row = None
                return None
            updated = dict(self.session_row)
            next_state = dict(updated.get("state") or {})
            next_state.update({"current_tenant": self._json_current_tenant(args[4])})
            updated["state"] = next_state
            updated["updated_at"] = NOW + timedelta(seconds=1)
            self.session_row = updated
            return updated
        raise AssertionError(f"unexpected fetchrow query: {args[0]}")

    async def fetch(self, *args: Any) -> list[dict[str, str]]:
        self.fetch_calls.append(args)
        self.events.append("fetch:memberships")
        query = str(args[0]).lower()
        assert "from rag_user_tenant_memberships" in query
        assert "join rag_tenants" in query
        assert "t.is_active = true" in query
        assert "order by t.id" in query
        return [{"tenant_id": tenant_id, "role": "member"} for tenant_id in self.memberships]

    async def execute(self, *args: Any) -> str:
        self.execute_calls.append(args)
        self.events.append(f"execute:{args[0]}")
        query = str(args[0]).lower()
        if "delete from rag_session_state" in query:
            if self.session_row is None:
                return "DELETE 0"
            if args[1:] == (
                self.session_row["session_id"],
                self.session_row["tenant_id"],
                self.session_row["user_id"],
            ):
                self.session_row = None
                return "DELETE 1"
            return "DELETE 0"
        return "SELECT 1"

    async def close(self) -> None:
        self.closed = True

    @staticmethod
    def _json_current_tenant(value: Any) -> str:
        import json

        decoded = json.loads(str(value))
        return str(decoded["current_tenant"])


def _session_row(
    *,
    current_tenant: str = "tenant-a",
    user_id: str = USER_ID,
    expires_at: datetime | None = None,
) -> dict[str, Any]:
    return {
        "session_id": "session-1",
        "tenant_id": "default",
        "user_id": user_id,
        "subject_id": "alice@example.com",
        "state": {"current_tenant": current_tenant, "panel": "chat"},
        "metadata": {"theme": "dark"},
        "last_trace_id": "trace-1",
        "expires_at": expires_at or _future_expiry(),
        "created_at": NOW,
        "updated_at": NOW,
    }


def _auth_user(*, user_id: str = USER_ID, tenant_id: str | None = "default") -> AuthSession:
    return AuthSession(
        session_id="session-1",
        user_id=user_id,
        tenant_id=tenant_id,
        email="alice@example.com",
        is_admin=True,
        expires_at=_future_expiry(),
    )


async def _install_connection(monkeypatch: pytest.MonkeyPatch, conn: FakeConnection) -> None:
    auth_middleware.set_pool(None)
    monkeypatch.setattr(auth_middleware, "_resolve_pool", lambda: None)

    async def fake_connect(_database_url: str) -> FakeConnection:
        return conn

    monkeypatch.setattr(auth_middleware.asyncpg, "connect", fake_connect)


@pytest.mark.asyncio
async def test_invalidate_dashboard_session_deletes_exact_physical_auth_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn = FakeConnection(session_row=_session_row(current_tenant="tenant-a"), memberships=[])
    await _install_connection(monkeypatch, conn)

    await auth_middleware.invalidate_dashboard_session(_auth_user())

    assert conn.session_row is None
    assert [call[0] for call in conn.execute_calls] == [
        "SELECT set_config('app.auth_session_id', $1, true)",
        "SELECT set_config('app.tenant_id', $1, true)",
        """
                DELETE FROM rag_session_state
                WHERE session_id = $1 AND tenant_id = $2 AND user_id = $3::uuid
                """,
    ]
    assert conn.execute_calls[1][1] == "default"
    delete_call = conn.execute_calls[2]
    assert delete_call[1:] == ("session-1", "default", USER_ID)
    assert "where session_id = $1 and tenant_id = $2 and user_id = $3::uuid" in " ".join(
        str(delete_call[0]).lower().split()
    )


@pytest.mark.asyncio
async def test_invalidate_dashboard_session_is_idempotent_for_absent_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn = FakeConnection(session_row=None, memberships=[])
    await _install_connection(monkeypatch, conn)

    await auth_middleware.invalidate_dashboard_session(_auth_user())

    assert conn.session_row is None
    delete_call = conn.execute_calls[2]
    assert delete_call[1:] == ("session-1", "default", USER_ID)


def test_invalidate_dashboard_session_rejects_invalid_verified_user() -> None:
    with pytest.raises(HTTPException) as empty_user_exc:
        awaitable = auth_middleware.invalidate_dashboard_session(_auth_user(user_id=""))
        awaitable.send(None)
    assert empty_user_exc.value.status_code == 401

    with pytest.raises(HTTPException) as empty_tenant_exc:
        awaitable = auth_middleware.invalidate_dashboard_session(_auth_user(tenant_id=""))
        awaitable.send(None)
    assert empty_tenant_exc.value.status_code == 401


@pytest.mark.asyncio
async def test_current_dashboard_session_returns_persisted_valid_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn = FakeConnection(
        session_row=_session_row(current_tenant="tenant-b"), memberships=["tenant-a", "tenant-b"]
    )
    await _install_connection(monkeypatch, conn)

    session = await auth_middleware.current_dashboard_session(_auth_user())

    assert session is not None
    assert session.session_id == "session-1"
    assert session.tenant_id == "default"
    assert session.subject_id == USER_ID
    assert session.state == {"current_tenant": "tenant-b", "panel": "chat"}
    assert session.metadata == {
        "theme": "dark",
        "persistence": "database",
        "persistence_degraded": False,
    }
    assert [call[0] for call in conn.execute_calls] == [
        "SELECT set_config('app.auth_session_id', $1, true)"
    ]
    assert not any("for update" in str(call[0]).lower() for call in conn.fetchrow_calls)
    assert not any(
        "update rag_session_state" in str(call[0]).lower() for call in conn.fetchrow_calls
    )
    assert conn.closed is True


@pytest.mark.asyncio
async def test_current_dashboard_session_falls_back_when_persisted_selection_revoked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn = FakeConnection(
        session_row=_session_row(current_tenant="revoked"), memberships=["tenant-a", "tenant-b"]
    )
    await _install_connection(monkeypatch, conn)

    session = await auth_middleware.current_dashboard_session(_auth_user())

    assert session is not None
    assert session.state["current_tenant"] == "tenant-a"
    assert session.state["panel"] == "chat"
    assert not any(
        "update rag_session_state" in str(call[0]).lower() for call in conn.fetchrow_calls
    )


@pytest.mark.asyncio
async def test_current_dashboard_session_rejects_expired_auth_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn = FakeConnection(
        session_row=_session_row(
            current_tenant="tenant-a", expires_at=datetime.now(UTC) - timedelta(minutes=1)
        ),
        memberships=["tenant-a"],
    )
    await _install_connection(monkeypatch, conn)

    with pytest.raises(HTTPException) as exc_info:
        await auth_middleware.current_dashboard_session(_auth_user())

    assert exc_info.value.status_code == 401
    assert conn.fetch_calls == []
    assert not any(
        "update rag_session_state" in str(call[0]).lower() for call in conn.fetchrow_calls
    )


@pytest.mark.asyncio
async def test_current_dashboard_session_returns_none_for_zero_memberships_on_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn = FakeConnection(session_row=_session_row(current_tenant="tenant-a"), memberships=[])
    await _install_connection(monkeypatch, conn)

    session = await auth_middleware.current_dashboard_session(_auth_user())

    assert session is None
    assert not any(
        "update rag_session_state" in str(call[0]).lower() for call in conn.fetchrow_calls
    )


@pytest.mark.asyncio
async def test_current_dashboard_session_rejects_update_for_zero_memberships(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn = FakeConnection(session_row=_session_row(current_tenant="tenant-a"), memberships=[])
    await _install_connection(monkeypatch, conn)

    with pytest.raises(HTTPException) as exc_info:
        await auth_middleware.current_dashboard_session(_auth_user(), selected_tenant="tenant-a")

    assert exc_info.value.status_code == 403
    assert not any(
        "update rag_session_state" in str(call[0]).lower() for call in conn.fetchrow_calls
    )


@pytest.mark.asyncio
async def test_current_dashboard_session_rejects_requested_tenant_without_membership(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn = FakeConnection(
        session_row=_session_row(current_tenant="tenant-a"), memberships=["tenant-a"]
    )
    await _install_connection(monkeypatch, conn)

    with pytest.raises(HTTPException) as exc_info:
        await auth_middleware.current_dashboard_session(_auth_user(), selected_tenant="tenant-b")

    assert exc_info.value.status_code == 403
    assert not any(
        "update rag_session_state" in str(call[0]).lower() for call in conn.fetchrow_calls
    )


@pytest.mark.asyncio
async def test_current_dashboard_session_requires_real_user_and_matching_auth_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(HTTPException) as exc_info:
        await auth_middleware.current_dashboard_session(_auth_user(user_id=""))
    assert exc_info.value.status_code == 401

    conn = FakeConnection(session_row=None, memberships=["tenant-a"])
    await _install_connection(monkeypatch, conn)

    with pytest.raises(HTTPException) as missing_exc_info:
        await auth_middleware.current_dashboard_session(_auth_user())
    assert missing_exc_info.value.status_code == 401
    select_call = conn.fetchrow_calls[0]
    assert "where session_id = $1 and tenant_id = $2 and user_id = $3::uuid" in " ".join(
        str(select_call[0]).lower().split()
    )
    assert select_call[1:] == ("session-1", "default", USER_ID)


@pytest.mark.asyncio
async def test_current_dashboard_session_rejects_update_when_locked_row_disappears(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn = FakeConnection(
        session_row=_session_row(current_tenant="tenant-a"),
        memberships=["tenant-a", "tenant-b"],
        drop_row_on_update=True,
    )
    await _install_connection(monkeypatch, conn)

    with pytest.raises(HTTPException) as exc_info:
        await auth_middleware.current_dashboard_session(_auth_user(), selected_tenant="tenant-b")

    assert exc_info.value.status_code == 401
    queries = [" ".join(str(call[0]).lower().split()) for call in conn.fetchrow_calls]
    assert any("for update" in query for query in queries)
    assert any("update rag_session_state" in query for query in queries)
    assert conn.session_row is None


@pytest.mark.asyncio
async def test_current_dashboard_session_updates_only_existing_physical_auth_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn = FakeConnection(
        session_row=_session_row(current_tenant="tenant-a"), memberships=["tenant-a", "tenant-b"]
    )
    await _install_connection(monkeypatch, conn)

    session = await auth_middleware.current_dashboard_session(
        _auth_user(), selected_tenant=" tenant-b "
    )

    assert session is not None
    assert session.tenant_id == "default"
    assert session.state == {"current_tenant": "tenant-b", "panel": "chat"}
    assert session.metadata == {
        "theme": "dark",
        "persistence": "database",
        "persistence_degraded": False,
    }
    assert [call[0] for call in conn.execute_calls] == [
        "SELECT set_config('app.auth_session_id', $1, true)",
        "SELECT set_config('app.tenant_id', $1, true)",
    ]
    assert conn.execute_calls[0][1] == "session-1"
    assert conn.execute_calls[1][1] == "default"
    assert conn.events[:3] == [
        "execute:SELECT set_config('app.auth_session_id', $1, true)",
        "execute:SELECT set_config('app.tenant_id', $1, true)",
        "fetchrow:select",
    ]

    queries = [" ".join(str(call[0]).lower().split()) for call in conn.fetchrow_calls]
    assert any(
        "from rag_session_state where session_id = $1 and tenant_id = $2 and user_id = $3::uuid for update"
        in query
        for query in queries
    )
    assert any(
        "update rag_session_state set state = coalesce(state, '{}'::jsonb) || $4::jsonb" in query
        and "where session_id = $1 and tenant_id = $2 and user_id = $3::uuid" in query
        for query in queries
    )
    assert not any("insert into rag_session_state" in query for query in queries)
    assert conn.session_row is not None
    assert conn.session_row["state"] == {"current_tenant": "tenant-b", "panel": "chat"}

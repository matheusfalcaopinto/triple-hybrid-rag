from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any, cast
from uuid import uuid4

import pytest

from triple_hybrid_rag.agents.session_budget import (
    BUDGET_METADATA_KEY,
    SessionBudgetError,
    SessionBudgetService,
    derive_budget_session_id,
    resolve_budget_session,
)
from triple_hybrid_rag.config import RAGConfig


class _Tx:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class _Acquire:
    def __init__(self, conn: _FakeConn) -> None:
        self._conn = conn

    async def __aenter__(self) -> _FakeConn:
        return self._conn

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class _FakeConn:
    def __init__(self) -> None:
        self.rows: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.audit_events: list[dict[str, Any]] = []
        self.update_count = 0
        self.app_tenant_id = ""
        self.app_auth_session_id = ""

    def transaction(self) -> _Tx:
        return _Tx()

    async def fetchrow(self, query: str, *args: object) -> Mapping[str, Any] | None:
        if "WHERE session_id = $1" in query and len(args) == 1:
            session_id = cast(str, args[0])
            for (tenant_id, row_session_id, subject_id), row in self.rows.items():
                if row_session_id == session_id:
                    return {
                        "metadata": row.get("metadata", {}),
                        "tenant_id": tenant_id,
                        "session_id": row_session_id,
                        "subject_id": subject_id,
                        "expires_at": row.get("expires_at"),
                    }
            return None
        if "WHERE tenant_id = $1 AND session_id = $2" in query and len(args) == 2:
            tenant_id, session_id = cast(tuple[str, str], args[:2])
            for (row_tenant_id, row_session_id, subject_id), row in self.rows.items():
                if row_tenant_id == tenant_id and row_session_id == session_id:
                    return {
                        "metadata": row.get("metadata", {}),
                        "tenant_id": row_tenant_id,
                        "session_id": row_session_id,
                        "subject_id": subject_id,
                        "expires_at": row.get("expires_at"),
                    }
            return None
        tenant_id, session_id, subject_id = cast(tuple[str, str, str], args[:3])
        scoped_row = self.rows.get((tenant_id, session_id, subject_id))
        if scoped_row is None:
            return None
        return {
            "metadata": scoped_row.get("metadata", {}),
            "tenant_id": tenant_id,
            "session_id": session_id,
            "subject_id": subject_id,
            "expires_at": scoped_row.get("expires_at"),
        }

    async def execute(self, query: str, *args: object) -> str:
        if "set_config('app.tenant_id'" in query:
            self.app_tenant_id = cast(str, args[0])
            return "SELECT 1"
        if "set_config('app.auth_session_id'" in query:
            self.app_auth_session_id = cast(str, args[0])
            return "SELECT 1"
        if "INSERT INTO rag_session_state" in query:
            session_id, tenant_id, subject_id, metadata_json, expires_at = cast(
                tuple[str, str, str, str, object], args[:5]
            )
            if not any(
                row_tenant == tenant_id and row_session == session_id
                for row_tenant, row_session, _ in self.rows
            ):
                self.rows[(tenant_id, session_id, subject_id)] = {
                    "metadata": json.loads(metadata_json),
                    "expires_at": expires_at,
                }
            return "INSERT 0 1"
        if "UPDATE rag_session_state" in query:
            tenant_id, session_id, subject_id, metadata_json = cast(
                tuple[str, str, str, str], args[:4]
            )
            key = (tenant_id, session_id, subject_id)
            if key not in self.rows:
                return "UPDATE 0"
            self.rows[key]["metadata"] = json.loads(metadata_json)
            self.update_count += 1
            return "UPDATE 1"
        if "INSERT INTO rag_audit_events" in query:
            self.audit_events.append(
                {
                    "tenant_id": args[0],
                    "event_id": args[1],
                    "action": args[2],
                    "resource_type": args[3],
                    "resource_id": args[4],
                    "outcome": args[5],
                    "actor": args[6],
                    "metadata": json.loads(cast(str, args[7])),
                }
            )
            return "INSERT 0 1"
        raise AssertionError(f"unexpected SQL: {query}")


class _FakePool:
    def __init__(self, conn: _FakeConn) -> None:
        self.conn = conn

    def acquire(self) -> _Acquire:
        return _Acquire(self.conn)


def _config(**overrides: Any) -> RAGConfig:
    values: dict[str, Any] = {
        "_env_file": None,
        "rag_config_toml_path": "",
        "rag_budget_enforcer_enabled": True,
        "rag_budget_max_tokens_per_session": 10,
        "rag_budget_max_cost_per_session": None,
    }
    values.update(overrides)
    return cast(RAGConfig, cast(Any, RAGConfig)(**values))


def _service(
    conn: _FakeConn | None = None, *, config: RAGConfig | None = None
) -> tuple[SessionBudgetService, _FakeConn]:
    fake_conn = conn or _FakeConn()
    fake_conn.rows[("tenant-a", "session-1", "subject-a")] = {"metadata": {}}
    return SessionBudgetService(_FakePool(fake_conn), config or _config()), fake_conn


@pytest.mark.asyncio
async def test_reserve_persists_pending_budget_and_survives_new_service_instance() -> None:
    service, conn = _service(config=_config(rag_budget_max_tokens_per_session=5))

    reservation = await service.reserve(
        session_id="session-1",
        tenant_id="tenant-a",
        subject_id="subject-a",
        reservation_id="reserve-1",
        model="local-model",
        max_tokens=4,
    )

    assert reservation.status == "pending"
    persisted = conn.rows[("tenant-a", "session-1", "subject-a")]["metadata"][BUDGET_METADATA_KEY]
    assert persisted["reserved_tokens"] == 4
    restarted = SessionBudgetService(_FakePool(conn), _config(rag_budget_max_tokens_per_session=5))
    status = await restarted.status(
        session_id="session-1", tenant_id="tenant-a", subject_id="subject-a"
    )
    assert status.used_tokens == 0
    assert status.reserved_tokens == 4
    assert status.remaining_tokens == 1


@pytest.mark.asyncio
async def test_pending_reservations_consume_limit_and_repeat_id_is_idempotent() -> None:
    service, conn = _service(config=_config(rag_budget_max_tokens_per_session=5))

    first = await service.reserve(
        session_id="session-1",
        tenant_id="tenant-a",
        subject_id="subject-a",
        reservation_id="reserve-1",
        model="local-model",
        max_tokens=4,
    )
    repeat = await service.reserve(
        session_id="session-1",
        tenant_id="tenant-a",
        subject_id="subject-a",
        reservation_id="reserve-1",
        model="local-model",
        max_tokens=4,
    )

    assert first.acquired is True
    assert repeat.acquired is False
    assert repeat.reservation_id == first.reservation_id
    assert repeat.status == "pending"
    assert conn.update_count == 1
    with pytest.raises(SessionBudgetError, match="token budget") as exc:
        await service.reserve(
            session_id="session-1",
            tenant_id="tenant-a",
            subject_id="subject-a",
            reservation_id="reserve-2",
            model="local-model",
            max_tokens=2,
        )
    assert exc.value.code == "budget_exceeded"


@pytest.mark.asyncio
async def test_repeat_id_with_different_parameters_is_rejected_without_effect() -> None:
    service, conn = _service()
    await service.reserve(
        session_id="session-1",
        tenant_id="tenant-a",
        subject_id="subject-a",
        reservation_id="reserve-1",
        model="model-a",
        max_tokens=4,
    )
    before = json.dumps(
        conn.rows[("tenant-a", "session-1", "subject-a")]["metadata"], sort_keys=True
    )

    with pytest.raises(SessionBudgetError) as exc:
        await service.reserve(
            session_id="session-1",
            tenant_id="tenant-a",
            subject_id="subject-a",
            reservation_id="reserve-1",
            model="model-b",
            max_tokens=4,
        )

    assert exc.value.code == "reservation_conflict"
    after = json.dumps(
        conn.rows[("tenant-a", "session-1", "subject-a")]["metadata"], sort_keys=True
    )
    assert after == before


@pytest.mark.asyncio
async def test_finalize_requires_persisted_reservation_and_is_idempotent() -> None:
    service, _conn = _service(config=_config(rag_budget_max_cost_per_session=1.0))

    with pytest.raises(SessionBudgetError) as missing:
        await service.finalize(
            session_id="session-1",
            tenant_id="tenant-a",
            subject_id="subject-a",
            reservation_id="missing",
            actual_tokens=1,
            actual_cost=0.1,
        )
    assert missing.value.code == "reservation_not_found"

    await service.reserve(
        session_id="session-1",
        tenant_id="tenant-a",
        subject_id="subject-a",
        reservation_id="reserve-1",
        model="local-model",
        max_tokens=4,
        max_cost=0.4,
    )
    finalized = await service.finalize(
        session_id="session-1",
        tenant_id="tenant-a",
        subject_id="subject-a",
        reservation_id="reserve-1",
        actual_tokens=3,
        actual_cost=0.3,
    )
    repeat = await service.finalize(
        session_id="session-1",
        tenant_id="tenant-a",
        subject_id="subject-a",
        reservation_id="reserve-1",
        actual_tokens=3,
        actual_cost=0.3,
    )

    assert finalized == repeat
    status = await service.status(
        session_id="session-1", tenant_id="tenant-a", subject_id="subject-a"
    )
    assert status.used_tokens == 3
    assert status.reserved_tokens == 0
    assert status.used_cost == pytest.approx(0.3)
    assert status.reserved_cost == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_finalize_rejects_usage_above_reservation_to_prevent_negative_refund() -> None:
    service, _conn = _service()
    await service.reserve(
        session_id="session-1",
        tenant_id="tenant-a",
        subject_id="subject-a",
        reservation_id="reserve-1",
        model="local-model",
        max_tokens=4,
    )

    with pytest.raises(SessionBudgetError) as exc:
        await service.finalize(
            session_id="session-1",
            tenant_id="tenant-a",
            subject_id="subject-a",
            reservation_id="reserve-1",
            actual_tokens=5,
        )

    assert exc.value.code == "unreserved_usage"
    status = await service.status(
        session_id="session-1", tenant_id="tenant-a", subject_id="subject-a"
    )
    assert status.used_tokens == 0
    assert status.reserved_tokens == 4


@pytest.mark.asyncio
async def test_cost_limit_requires_estimate_and_actual_cost() -> None:
    service, _conn = _service(config=_config(rag_budget_max_cost_per_session=1.0))

    with pytest.raises(SessionBudgetError) as estimate:
        await service.reserve(
            session_id="session-1",
            tenant_id="tenant-a",
            subject_id="subject-a",
            reservation_id="reserve-1",
            model="local-model",
            max_tokens=1,
        )
    assert estimate.value.code == "missing_cost_estimate"

    await service.reserve(
        session_id="session-1",
        tenant_id="tenant-a",
        subject_id="subject-a",
        reservation_id="reserve-1",
        model="local-model",
        max_tokens=1,
        max_cost=0.2,
    )
    with pytest.raises(SessionBudgetError) as actual:
        await service.finalize(
            session_id="session-1",
            tenant_id="tenant-a",
            subject_id="subject-a",
            reservation_id="reserve-1",
            actual_tokens=1,
        )
    assert actual.value.code == "missing_cost_actual"


@pytest.mark.asyncio
async def test_subject_scoping_blocks_same_tenant_other_subject() -> None:
    service, conn = _service()
    conn.rows[("tenant-a", "session-1", "subject-b")] = {"metadata": {}}

    await service.reserve(
        session_id="session-1",
        tenant_id="tenant-a",
        subject_id="subject-a",
        reservation_id="reserve-a",
        model="local-model",
        max_tokens=2,
    )
    other_status = await service.status(
        session_id="session-1", tenant_id="tenant-a", subject_id="subject-b"
    )

    assert other_status.used_tokens == 0
    assert other_status.reserved_tokens == 0
    with pytest.raises(SessionBudgetError) as missing:
        await service.status(session_id="session-1", tenant_id="tenant-b", subject_id="subject-a")
    assert missing.value.code == "session_not_found"


@pytest.mark.asyncio
async def test_invalid_inputs_have_no_persistence_effect() -> None:
    service, conn = _service()

    with pytest.raises(SessionBudgetError):
        await service.reserve(
            session_id="session-1",
            tenant_id="tenant-a",
            subject_id="subject-a",
            reservation_id="reserve-1",
            model="local-model",
            max_tokens=-1,
        )
    with pytest.raises(SessionBudgetError):
        await service.reserve(
            session_id="session-1",
            tenant_id="tenant-a",
            subject_id="subject-a",
            reservation_id="reserve-2",
            model="local-model",
            max_tokens=1,
            max_cost=float("nan"),
        )

    assert conn.rows[("tenant-a", "session-1", "subject-a")]["metadata"] == {}
    assert conn.update_count == 0


@pytest.mark.asyncio
async def test_flag_off_does_not_touch_persistence() -> None:
    service, conn = _service(config=_config(rag_budget_enforcer_enabled=False))

    reservation = await service.reserve(
        session_id="session-1",
        tenant_id="tenant-a",
        subject_id="subject-a",
        reservation_id="reserve-1",
        model="local-model",
        max_tokens=1000,
    )
    status = await service.status(
        session_id="session-1", tenant_id="tenant-a", subject_id="subject-a"
    )

    assert reservation.status == "disabled"
    assert not status.enabled
    assert conn.update_count == 0
    assert conn.rows[("tenant-a", "session-1", "subject-a")]["metadata"] == {}


@pytest.mark.asyncio
async def test_admin_reset_clears_budget_and_writes_audit() -> None:
    service, conn = _service()
    await service.reserve(
        session_id="session-1",
        tenant_id="tenant-a",
        subject_id="subject-a",
        reservation_id="reserve-1",
        model="local-model",
        max_tokens=4,
    )

    status = await service.reset_admin(
        session_id="session-1",
        tenant_id="tenant-a",
        subject_id="subject-a",
        actor="admin@example.com",
        reason="test reset",
    )

    assert status.reserved_tokens == 0
    assert BUDGET_METADATA_KEY not in conn.rows[("tenant-a", "session-1", "subject-a")]["metadata"]
    assert conn.audit_events[-1]["tenant_id"] == "tenant-a"
    assert conn.audit_events[-1]["action"] == "agent_budget.reset"
    assert conn.audit_events[-1]["actor"] == "admin@example.com"
    assert conn.audit_events[-1]["metadata"]["previous"]["reserved_tokens"] == 4


@pytest.mark.asyncio
async def test_resolve_budget_session_creates_opaque_tenant_subject_binding() -> None:
    _unused, conn = _service()
    auth_expires_at = datetime.now(UTC) + timedelta(hours=2)
    conn.rows[("tenant-login", "auth-session", "alice@example.com")] = {
        "metadata": {},
        "expires_at": auth_expires_at.isoformat(),
    }

    binding = await resolve_budget_session(
        _FakePool(conn),
        _config(),
        tenant_id="tenant-b",
        subject_id="user-uuid-a",
        auth_session_id="auth-session",
        authenticated_subject_id="alice@example.com",
        max_ttl_seconds=3600,
    )

    assert binding.budget_session_id.startswith("budget:")
    assert binding.budget_session_id != "auth-session"
    assert not hasattr(binding, "auth_session_id")
    assert binding.tenant_id == "tenant-b"
    assert binding.subject_id == "user-uuid-a"
    assert ("tenant-b", binding.budget_session_id, "user-uuid-a") in conn.rows
    metadata = conn.rows[("tenant-b", binding.budget_session_id, "user-uuid-a")]["metadata"]
    assert metadata["agent_budget_session"]["source"] == "server_authenticated_session"
    assert "auth-session" not in json.dumps(metadata)


@pytest.mark.asyncio
async def test_resolve_budget_session_is_deterministic_per_tenant_and_survives_restart() -> None:
    _unused, conn = _service()
    conn.rows[("tenant-login", "auth-session", "alice@example.com")] = {"metadata": {}}

    first = await resolve_budget_session(
        _FakePool(conn),
        _config(),
        tenant_id="tenant-a",
        subject_id="user-uuid-a",
        auth_session_id="auth-session",
    )
    restarted = await resolve_budget_session(
        _FakePool(conn),
        _config(),
        tenant_id="tenant-a",
        subject_id="user-uuid-a",
        auth_session_id="auth-session",
    )
    tenant_b = await resolve_budget_session(
        _FakePool(conn),
        _config(),
        tenant_id="tenant-b",
        subject_id="user-uuid-a",
        auth_session_id="auth-session",
    )

    assert restarted.budget_session_id == first.budget_session_id
    assert tenant_b.budget_session_id != first.budget_session_id
    assert first.budget_session_id == derive_budget_session_id(
        tenant_id="tenant-a", subject_id="user-uuid-a", auth_session_id="auth-session"
    )


@pytest.mark.asyncio
async def test_resolve_budget_session_rejects_conflicting_auth_owner_and_collision() -> None:
    _unused, conn = _service()
    conn.rows[("tenant-login", "auth-session", "alice@example.com")] = {"metadata": {}}

    with pytest.raises(SessionBudgetError) as auth_conflict:
        await resolve_budget_session(
            _FakePool(conn),
            _config(),
            tenant_id="tenant-a",
            subject_id="user-uuid-a",
            auth_session_id="auth-session",
            authenticated_subject_id="bob@example.com",
        )
    assert auth_conflict.value.code == "auth_session_owner_conflict"

    budget_session_id = derive_budget_session_id(
        tenant_id="tenant-a", subject_id="user-uuid-a", auth_session_id="auth-session"
    )
    conn.rows[("tenant-a", budget_session_id, "other-user")] = {"metadata": {}}
    with pytest.raises(SessionBudgetError) as budget_conflict:
        await resolve_budget_session(
            _FakePool(conn),
            _config(),
            tenant_id="tenant-a",
            subject_id="user-uuid-a",
            auth_session_id="auth-session",
        )
    assert budget_conflict.value.code == "budget_session_owner_conflict"


@pytest.mark.asyncio
async def test_resolve_budget_session_rejects_arbitrary_missing_auth_session() -> None:
    _unused, conn = _service()

    with pytest.raises(SessionBudgetError) as exc:
        await resolve_budget_session(
            _FakePool(conn),
            _config(),
            tenant_id="tenant-a",
            subject_id="user-uuid-a",
            auth_session_id="missing-header-session",
        )

    assert exc.value.code == "auth_session_not_found"
    assert not any(
        row_session.startswith("budget:") for _tenant, row_session, _subject in conn.rows
    )


@pytest.mark.asyncio
async def test_resolve_budget_session_rejects_legacy_budget_row_without_binding() -> None:
    _unused, conn = _service()
    conn.rows[("tenant-login", "auth-session", "alice@example.com")] = {"metadata": {}}
    budget_session_id = derive_budget_session_id(
        tenant_id="tenant-a", subject_id="user-uuid-a", auth_session_id="auth-session"
    )
    conn.rows[("tenant-a", budget_session_id, "user-uuid-a")] = {"metadata": {}}

    with pytest.raises(SessionBudgetError) as exc:
        await resolve_budget_session(
            _FakePool(conn),
            _config(),
            tenant_id="tenant-a",
            subject_id="user-uuid-a",
            auth_session_id="auth-session",
        )

    assert exc.value.code == "budget_session_owner_conflict"


@pytest.mark.asyncio
async def test_resolve_budget_session_rejects_expired_auth_and_budget_rows() -> None:
    _unused, conn = _service()
    conn.rows[("tenant-login", "auth-expired", "alice@example.com")] = {
        "metadata": {},
        "expires_at": "2020-01-01T00:00:00+00:00",
    }
    with pytest.raises(SessionBudgetError) as auth_expired:
        await resolve_budget_session(
            _FakePool(conn),
            _config(),
            tenant_id="tenant-a",
            subject_id="user-uuid-a",
            auth_session_id="auth-expired",
        )
    assert auth_expired.value.code == "auth_session_expired"

    conn.rows[("tenant-login", "auth-session", "alice@example.com")] = {"metadata": {}}
    created = await resolve_budget_session(
        _FakePool(conn),
        _config(),
        tenant_id="tenant-a",
        subject_id="user-uuid-a",
        auth_session_id="auth-session",
    )
    budget_session_id = created.budget_session_id
    conn.rows[("tenant-a", budget_session_id, "user-uuid-a")]["expires_at"] = (
        "2020-01-01T00:00:00+00:00"
    )
    with pytest.raises(SessionBudgetError) as budget_expired:
        await resolve_budget_session(
            _FakePool(conn),
            _config(),
            tenant_id="tenant-a",
            subject_id="user-uuid-a",
            auth_session_id="auth-session",
        )
    assert budget_expired.value.code == "budget_session_expired"


def test_derive_budget_session_id_uses_canonical_json_tuple_without_separator_collision() -> None:
    first = derive_budget_session_id(tenant_id="a", subject_id="b\x1fc", auth_session_id="d")
    second = derive_budget_session_id(tenant_id="a\x1fb", subject_id="c", auth_session_id="d")

    assert first != second


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_postgres_concurrent_reserves_lock_session_row() -> None:
    dsn = os.environ.get("THR_SESSION_BUDGET_DATABASE_URL")
    if not dsn:
        pytest.skip("set THR_SESSION_BUDGET_DATABASE_URL to run durable PostgreSQL budget test")
    if ":55439" not in dsn:
        pytest.skip(
            "this regression is intentionally scoped to the synthetic PostgreSQL runtime on 55439"
        )

    import asyncpg

    tenant_id = f"budget-{uuid4()}"
    session_id = f"session-{uuid4()}"
    subject_id = f"subject-{uuid4()}"
    pool = await asyncpg.create_pool(dsn, min_size=2, max_size=2)
    try:
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                await conn.execute("SELECT set_config('app.auth_session_id', $1, true)", session_id)
                await conn.execute(
                    """
                    INSERT INTO rag_session_state (session_id, tenant_id, subject_id, state, metadata)
                    VALUES ($1, $2, $3, '{}'::jsonb, '{}'::jsonb)
                    """,
                    session_id,
                    tenant_id,
                    subject_id,
                )
        service = SessionBudgetService(pool, _config(rag_budget_max_tokens_per_session=1))

        results = await asyncio.gather(
            service.reserve(
                session_id=session_id,
                tenant_id=tenant_id,
                subject_id=subject_id,
                reservation_id="reserve-a",
                model="local-model",
                max_tokens=1,
            ),
            service.reserve(
                session_id=session_id,
                tenant_id=tenant_id,
                subject_id=subject_id,
                reservation_id="reserve-b",
                model="local-model",
                max_tokens=1,
            ),
            return_exceptions=True,
        )

        successes = [result for result in results if not isinstance(result, Exception)]
        failures = [result for result in results if isinstance(result, SessionBudgetError)]
        assert len(successes) == 1
        assert len(failures) == 1
        assert failures[0].code == "budget_exceeded"
    finally:
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                await conn.execute("SELECT set_config('app.auth_session_id', $1, true)", session_id)
                await conn.execute(
                    "DELETE FROM rag_audit_events WHERE tenant_id = $1",
                    tenant_id,
                )
                await conn.execute(
                    "DELETE FROM rag_session_state WHERE tenant_id = $1 AND session_id = $2",
                    tenant_id,
                    session_id,
                )
        await pool.close()


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_postgres_resolve_budget_session_tenant_ab_restart_and_owner_conflict() -> None:
    dsn = os.environ.get("THR_SESSION_BUDGET_DATABASE_URL")
    if not dsn:
        pytest.skip("set THR_SESSION_BUDGET_DATABASE_URL to run durable PostgreSQL budget test")
    if ":55439" not in dsn:
        pytest.skip("budget session live test only runs against the synthetic 55439 database")

    import asyncpg

    login_tenant = f"login-{uuid4()}"
    tenant_a = f"budget-a-{uuid4()}"
    tenant_b = f"budget-b-{uuid4()}"
    auth_session_id = f"auth-{uuid4()}"
    auth_subject = "alice@example.com"
    runtime_subject = f"user-{uuid4()}"
    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)
    budget_a_id = derive_budget_session_id(
        tenant_id=tenant_a, subject_id=runtime_subject, auth_session_id=auth_session_id
    )
    try:
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", login_tenant)
                await conn.execute(
                    "SELECT set_config('app.auth_session_id', $1, true)", auth_session_id
                )
                await conn.execute(
                    """
                    INSERT INTO rag_session_state (session_id, tenant_id, subject_id, state, metadata)
                    VALUES ($1, $2, $3, '{}'::jsonb, '{}'::jsonb)
                    """,
                    auth_session_id,
                    login_tenant,
                    auth_subject,
                )
        first_a = await resolve_budget_session(
            pool,
            _config(),
            tenant_id=tenant_a,
            subject_id=runtime_subject,
            auth_session_id=auth_session_id,
            authenticated_subject_id=auth_subject,
        )
        restarted_a = await resolve_budget_session(
            pool,
            _config(),
            tenant_id=tenant_a,
            subject_id=runtime_subject,
            auth_session_id=auth_session_id,
            authenticated_subject_id=auth_subject,
        )
        first_b = await resolve_budget_session(
            pool,
            _config(),
            tenant_id=tenant_b,
            subject_id=runtime_subject,
            auth_session_id=auth_session_id,
            authenticated_subject_id=auth_subject,
        )

        assert restarted_a.budget_session_id == first_a.budget_session_id
        assert first_b.budget_session_id != first_a.budget_session_id
        assert first_a.budget_session_id != auth_session_id

        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_a)
                await conn.execute(
                    "SELECT set_config('app.auth_session_id', $1, true)", budget_a_id
                )
                await conn.execute(
                    "DELETE FROM rag_session_state WHERE tenant_id = $1 AND session_id = $2",
                    tenant_a,
                    budget_a_id,
                )
                await conn.execute(
                    """
                    INSERT INTO rag_session_state (session_id, tenant_id, subject_id, state, metadata)
                    VALUES ($1, $2, $3, '{}'::jsonb, '{}'::jsonb)
                    """,
                    budget_a_id,
                    tenant_a,
                    "other-runtime-subject",
                )
        with pytest.raises(SessionBudgetError) as conflict:
            await resolve_budget_session(
                pool,
                _config(),
                tenant_id=tenant_a,
                subject_id=runtime_subject,
                auth_session_id=auth_session_id,
                authenticated_subject_id=auth_subject,
            )
        assert conflict.value.code == "budget_session_owner_conflict"
    finally:
        async with pool.acquire() as conn:
            for tenant_id, session_id in (
                (tenant_a, budget_a_id),
                (
                    tenant_b,
                    derive_budget_session_id(
                        tenant_id=tenant_b,
                        subject_id=runtime_subject,
                        auth_session_id=auth_session_id,
                    ),
                ),
                (login_tenant, auth_session_id),
            ):
                async with conn.transaction():
                    await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                    await conn.execute(
                        "SELECT set_config('app.auth_session_id', $1, true)", session_id
                    )
                    await conn.execute(
                        "DELETE FROM rag_session_state WHERE tenant_id = $1 AND session_id = $2",
                        tenant_id,
                        session_id,
                    )
        await pool.close()

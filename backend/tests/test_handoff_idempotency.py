"""Local handoff idempotency acceptance tests."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid5

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy import event, func, select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from control_plane.api.routers import calls as calls_router
from control_plane.app import _migration_head, app
from control_plane.auth.jwt import create_access_token
from control_plane.config import settings
from control_plane.db.models.base import Base
from control_plane.db.models.call import Call, CallEvent, HandoffRequest
from control_plane.db.models.establishment import Establishment, EstablishmentTelephonyPolicy
from control_plane.db.models.user import EstablishmentUser, User
from control_plane.db.session import (
    ControlPlaneSession,
    close_db,
    get_engine,
    get_session,
    init_db,
)
from control_plane.events.tickets import handoff_media_tickets
from control_plane.services import handoff_fallback_service
from control_plane.services.call_engine import (
    FakeCallEngineClient,
    StartWarmHandoffCommand,
    WarmHandoffResult,
)

CONFLICT_DETAIL = {
    "code": "handoff_idempotency_conflict",
    "message": "Handoff idempotency key conflicts with an existing request",
}


@dataclass(frozen=True)
class SeededGraph:
    est_a: str
    est_b: str
    call_a1: str
    call_a2: str
    call_b1: str
    original_operator: str
    replay_operator: str
    assigned_operator: str
    viewer: str
    b_operator: str
    handoff_phone_a: str
    secret_reason: str


class RecordingBroker:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.events: list[tuple[str, str, str, dict[str, object]]] = []

    async def publish(
        self,
        establishment_id: str,
        channel: str,
        event_type: str,
        data: dict[str, object],
    ) -> int:
        self.events.append((establishment_id, channel, event_type, dict(data)))
        if self.fail:
            raise RuntimeError("synthetic broker outage")
        return 1


class CountingEngine(FakeCallEngineClient):
    def __init__(self) -> None:
        self.commands: list[StartWarmHandoffCommand] = []
        self.keys: list[str] = []

    async def start_warm_handoff(
        self,
        command: StartWarmHandoffCommand,
        *,
        idempotency_key: str,
    ) -> WarmHandoffResult:
        self.commands.append(command)
        self.keys.append(idempotency_key)
        return await super().start_warm_handoff(command, idempotency_key=idempotency_key)


class FailClosedEngine:
    def __init__(self) -> None:
        self.commands: list[StartWarmHandoffCommand] = []

    async def start_warm_handoff(
        self,
        command: StartWarmHandoffCommand,
        *,
        idempotency_key: str,
    ) -> WarmHandoffResult:
        self.commands.append(command)
        raise AssertionError("handoff creation/replay must not call the engine")


class CrmFactorySpy:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self) -> object:
        self.calls += 1
        raise AssertionError("handoff creation/replay must not create a CRM adapter")


class _FailingNestedTransaction:
    def __await__(self) -> Any:
        BeginNestedEntryFailingSession.injected_failures += 1
        raise IntegrityError("synthetic savepoint entry failure", None, None)
        yield

    async def __aenter__(self) -> None:
        BeginNestedEntryFailingSession.injected_failures += 1
        raise IntegrityError("synthetic savepoint entry failure", None, None)

    async def __aexit__(self, *args: object) -> None:
        return None


class BeginNestedEntryFailingSession(ControlPlaneSession):
    injected_failures = 0
    post_failure_execute_count = 0

    def begin_nested(self) -> _FailingNestedTransaction:  # type: ignore[override]
        return _FailingNestedTransaction()

    async def execute(self, *args: Any, **kwargs: Any) -> Any:
        if type(self).injected_failures:
            type(self).post_failure_execute_count += 1
        return await super().execute(*args, **kwargs)


class CommitThenRaiseBeforeCallbackDrainSession(ControlPlaneSession):
    failures_remaining = 1

    async def commit(self) -> None:
        if type(self).failures_remaining:
            type(self).failures_remaining -= 1
            await AsyncSession.commit(self)
            raise RuntimeError("synthetic post-commit acknowledgment failure")
        await super().commit()


@pytest.fixture(autouse=True)
def handoff_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "operator_handoff_enabled", True)
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    monkeypatch.setattr(settings, "handoff_queue_timeout_seconds", 120)
    monkeypatch.setattr(settings, "handoff_claim_lease_seconds", 120)


@pytest.fixture
def sessions(test_engine: AsyncEngine) -> async_sessionmaker[ControlPlaneSession]:
    return async_sessionmaker(
        test_engine,
        class_=ControlPlaneSession,
        expire_on_commit=False,
        autoflush=False,
    )


@pytest_asyncio.fixture(scope="function")
async def test_engine(tmp_path: Any) -> AsyncIterator[AsyncEngine]:
    """Create a local SQLite engine that enforces FK constraints."""
    await init_db(f"sqlite+aiosqlite:///{tmp_path / 'handoff-idempotency.db'}")
    engine = get_engine()

    @event.listens_for(engine.sync_engine, "connect")
    def _sqlite_foreign_keys(dbapi_connection: Any, _connection_record: object) -> None:
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA foreign_keys=ON")
        finally:
            cursor.close()

    try:
        async with engine.begin() as conn:
            foreign_keys_enabled = (await conn.execute(text("PRAGMA foreign_keys"))).scalar_one()
            assert foreign_keys_enabled == 1
            await conn.run_sync(Base.metadata.create_all)
            await conn.execute(
                text("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL)")
            )
            await conn.execute(
                text("INSERT INTO alembic_version (version_num) VALUES (:version_num)"),
                {"version_num": _migration_head()},
            )

        yield engine
    finally:
        try:
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.drop_all)
        finally:
            await close_db()


@asynccontextmanager
async def _client_for_session_class(
    engine: AsyncEngine,
    session_class: type[ControlPlaneSession] = ControlPlaneSession,
) -> AsyncIterator[AsyncClient]:
    session_factory = async_sessionmaker(
        engine,
        class_=session_class,
        expire_on_commit=False,
        autoflush=False,
    )

    async def override_get_session() -> AsyncIterator[AsyncSession]:
        async with session_factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    app.dependency_overrides[get_session] = override_get_session
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    try:
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield client
    finally:
        app.dependency_overrides.pop(get_session, None)


@pytest_asyncio.fixture
async def asgi_client(test_engine: AsyncEngine) -> AsyncIterator[AsyncClient]:
    async with _client_for_session_class(test_engine) as client:
        yield client


def _auth_headers(user_id: str) -> dict[str, str]:
    token = create_access_token(data={"sub": user_id}, expires_delta=None)
    return {"Authorization": f"Bearer {token}"}


def _user(user_id: str, establishment_id: str, role: str = "operator") -> User:
    user = User(
        id=user_id,
        email=f"{user_id}@example.com",
        hashed_password="hash",
        display_name=user_id,
        is_active=True,
        is_superuser=False,
        default_establishment_id=establishment_id,
    )
    user.memberships = [
        EstablishmentUser(
            id=f"mem_{user_id}_{establishment_id}",
            user_id=user_id,
            establishment_id=establishment_id,
            role=role,
        )
    ]
    return user


def _call(
    call_id: str,
    establishment_id: str,
    *,
    from_e164: str,
    to_e164: str,
    status: str = "in_progress",
    channel: str = "pstn",
) -> Call:
    suffix = call_id.rsplit("_", 1)[-1]
    return Call(
        id=call_id,
        establishment_id=establishment_id,
        product_call_id=f"11111111-1111-4111-8111-{int(suffix):012d}",
        engine_call_id=f"22222222-2222-4222-8222-{int(suffix):012d}",
        provider="twilio",
        provider_call_sid=f"CA{suffix}",
        channel=channel,
        direction="inbound",
        from_e164=from_e164,
        to_e164=to_e164,
        status=status,
    )


async def _seed_graph(
    sessions: async_sessionmaker[ControlPlaneSession],
    *,
    suffix: str = "main",
) -> SeededGraph:
    graph = SeededGraph(
        est_a=f"est_{suffix}_a",
        est_b=f"est_{suffix}_b",
        call_a1=f"call_{suffix}_001",
        call_a2=f"call_{suffix}_002",
        call_b1=f"call_{suffix}_003",
        original_operator=f"user_{suffix}_orig",
        replay_operator=f"user_{suffix}_replay",
        assigned_operator=f"user_{suffix}_assigned",
        viewer=f"user_{suffix}_viewer",
        b_operator=f"user_{suffix}_b",
        handoff_phone_a="+15550009991",
        secret_reason=f"sentinel reason {suffix}",
    )
    async with sessions() as session:
        session.add_all(
            [
                Establishment(id=graph.est_a, name=f"Tenant A {suffix}"),
                Establishment(id=graph.est_b, name=f"Tenant B {suffix}"),
            ]
        )
        await session.flush()
        session.add_all(
            [
                EstablishmentTelephonyPolicy(
                    id=f"pol_{suffix}_a",
                    establishment_id=graph.est_a,
                    handoff_e164=graph.handoff_phone_a,
                ),
                EstablishmentTelephonyPolicy(
                    id=f"pol_{suffix}_b",
                    establishment_id=graph.est_b,
                    handoff_e164="+15550009992",
                ),
            ]
        )
        await session.flush()
        session.add_all(
            [
                _user(graph.original_operator, graph.est_a),
                _user(graph.replay_operator, graph.est_a),
                _user(graph.assigned_operator, graph.est_a),
                _user(graph.viewer, graph.est_a, role="viewer"),
                _user(graph.b_operator, graph.est_b),
            ]
        )
        await session.flush()
        session.add_all(
            [
                _call(
                    graph.call_a1,
                    graph.est_a,
                    from_e164="+15550001001",
                    to_e164="+15550002001",
                ),
                _call(
                    graph.call_a2,
                    graph.est_a,
                    from_e164="+15550001002",
                    to_e164="+15550002002",
                ),
                _call(
                    graph.call_b1,
                    graph.est_b,
                    from_e164="+15550001003",
                    to_e164="+15550002003",
                ),
            ]
        )
        await session.commit()
    return graph


def _handoff_url(call_id: str) -> str:
    return f"/api/v1/calls/{call_id}/handoff"


def _queue_url(establishment_id: str) -> str:
    return f"/api/v1/calls/handoffs/queue?establishment_id={establishment_id}"


def _claim_url(handoff_id: str) -> str:
    return f"/api/v1/calls/handoffs/{handoff_id}/claim"


def _cancel_url(handoff_id: str) -> str:
    return f"/api/v1/calls/handoffs/{handoff_id}/cancel"


async def _request_handoff(
    client: AsyncClient,
    call_id: str,
    user_id: str,
    *,
    key: str | None,
    reason: str | None = None,
    mode: str | None = None,
) -> Any:
    payload: dict[str, object] = {}
    if key is not None:
        payload["idempotency_key"] = key
    if reason is not None:
        payload["reason"] = reason
    if mode is not None:
        payload["mode"] = mode
    return await client.post(_handoff_url(call_id), json=payload, headers=_auth_headers(user_id))


def _snapshot(handoff: HandoffRequest) -> dict[str, object]:
    return {column.name: getattr(handoff, column.name) for column in HandoffRequest.__table__.columns}


async def _handoff_by_key(
    sessions: async_sessionmaker[ControlPlaneSession],
    establishment_id: str,
    key: str,
) -> HandoffRequest | None:
    async with sessions() as session:
        result = await session.execute(
            select(HandoffRequest).where(
                HandoffRequest.establishment_id == establishment_id,
                HandoffRequest.idempotency_key == key,
            )
        )
        return result.scalar_one_or_none()


async def _handoff_snapshot_by_key(
    sessions: async_sessionmaker[ControlPlaneSession],
    establishment_id: str,
    key: str,
) -> dict[str, object]:
    handoff = await _handoff_by_key(sessions, establishment_id, key)
    assert handoff is not None
    return _snapshot(handoff)


async def _count_handoffs(sessions: async_sessionmaker[ControlPlaneSession]) -> int:
    async with sessions() as session:
        return (await session.execute(select(func.count()).select_from(HandoffRequest))).scalar_one()


async def _events_for_call(
    sessions: async_sessionmaker[ControlPlaneSession],
    call_id: str,
) -> list[CallEvent]:
    async with sessions() as session:
        result = await session.execute(
            select(CallEvent).where(CallEvent.call_id == call_id).order_by(CallEvent.id)
        )
        return list(result.scalars().all())


async def _event_keys(sessions: async_sessionmaker[ControlPlaneSession]) -> list[str]:
    async with sessions() as session:
        result = await session.execute(select(CallEvent.idempotency_key).order_by(CallEvent.id))
        return list(result.scalars().all())


async def _event_snapshot_by_key(
    sessions: async_sessionmaker[ControlPlaneSession],
    key: str,
) -> dict[str, object]:
    async with sessions() as session:
        result = await session.execute(select(CallEvent).where(CallEvent.idempotency_key == key))
        event = result.scalar_one_or_none()
        assert event is not None
        return {column.name: getattr(event, column.name) for column in CallEvent.__table__.columns}


def _expected_handoff_id(establishment_id: str, key: str) -> str:
    namespace = calls_router.OUTBOUND_CALL_NAMESPACE
    return f"hof_{uuid5(namespace, f'hof:{establishment_id}:{key}').hex[:20]}"


async def _seed_legacy_handoff(
    sessions: async_sessionmaker[ControlPlaneSession],
    *,
    handoff_id: str,
    establishment_id: str,
    call_id: str,
    key: str,
    event_key: str | None,
    requested_by_user_id: str | None,
    reason: str | None = "legacy reason",
) -> dict[str, object]:
    now = datetime.now(UTC)
    async with sessions() as session:
        handoff = HandoffRequest(
            id=handoff_id,
            establishment_id=establishment_id,
            call_id=call_id,
            requested_by_user_id=requested_by_user_id,
            idempotency_key=key,
            status="queued",
            mode="warm_browser",
            fallback_mode="pstn_cold_transfer",
            handoff_e164="+15550008888",
            reason=reason,
            trace_id=f"trace_{handoff_id}",
            expires_at=now + timedelta(minutes=5),
            fallback_status="pending",
            fallback_next_attempt_at=now + timedelta(minutes=2),
        )
        session.add(handoff)
        if event_key is not None:
            session.add(
                CallEvent(
                    id=f"evt_{handoff_id[-8:]}",
                    call_id=call_id,
                    event_type="call.handoff.requested",
                    occurred_at=now,
                    idempotency_key=event_key,
                    payload={"handoff_id": handoff_id, "legacy": True},
                )
            )
        await session.commit()
    return await _handoff_snapshot_by_key(sessions, establishment_id, key)


async def test_cross_call_reuse_returns_conflict_without_new_effects(
    asgi_client: AsyncClient,
    sessions: async_sessionmaker[ControlPlaneSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = await _seed_graph(sessions, suffix="h01")
    broker = RecordingBroker()
    engine = FailClosedEngine()
    crm_factory = CrmFactorySpy()
    issued_tickets: list[object] = []
    monkeypatch.setattr(calls_router, "event_broker", broker)
    monkeypatch.setattr(calls_router, "get_call_engine_client", lambda: engine)
    monkeypatch.setattr(handoff_fallback_service, "crm_adapter_from_settings", crm_factory)

    def fail_media_ticket_issue(*args: object, **kwargs: object) -> object:
        issued_tickets.append((args, kwargs))
        raise AssertionError("handoff creation/replay must not issue media tickets")

    monkeypatch.setattr(calls_router.handoff_media_tickets, "issue", fail_media_ticket_issue)

    first = await _request_handoff(
        asgi_client,
        graph.call_a1,
        graph.original_operator,
        key="same-key-h01",
        reason=graph.secret_reason,
    )
    assert first.status_code == 200
    second = await _request_handoff(
        asgi_client,
        graph.call_a2,
        graph.replay_operator,
        key="same-key-h01",
        reason=graph.secret_reason,
    )

    assert second.status_code == 409
    assert second.json()["detail"] == CONFLICT_DETAIL
    assert await _count_handoffs(sessions) == 1
    assert [event.call_id for event in await _events_for_call(sessions, graph.call_a1)] == [
        graph.call_a1
    ]
    assert await _events_for_call(sessions, graph.call_a2) == []
    assert len(broker.events) == 1
    assert broker.events[0][3]["call_id"] == graph.call_a1
    assert engine.commands == []
    assert issued_tickets == []
    assert crm_factory.calls == 0


@pytest.mark.parametrize(
    ("first_reason", "second_reason"),
    [
        (None, ""),
        ("", " "),
        ("ordinary text", "changed text"),
        ("text", None),
        (None, "text"),
    ],
)
async def test_reason_mismatch_returns_conflict_without_mutating_original_snapshot(
    asgi_client: AsyncClient,
    sessions: async_sessionmaker[ControlPlaneSession],
    first_reason: str | None,
    second_reason: str | None,
) -> None:
    graph = await _seed_graph(sessions, suffix=f"h02_{abs(hash((first_reason, second_reason)))}")
    key = f"reason-key-{abs(hash((first_reason, second_reason)))}"

    first = await _request_handoff(
        asgi_client,
        graph.call_a1,
        graph.original_operator,
        key=key,
        reason=first_reason,
    )
    assert first.status_code == 200
    before = await _handoff_snapshot_by_key(sessions, graph.est_a, key)
    second = await _request_handoff(
        asgi_client,
        graph.call_a1,
        graph.replay_operator,
        key=key,
        reason=second_reason,
    )

    assert second.status_code == 409
    assert second.json()["detail"] == CONFLICT_DETAIL
    assert await _handoff_snapshot_by_key(sessions, graph.est_a, key) == before


async def test_omitted_reason_and_explicit_null_replay_successfully(
    asgi_client: AsyncClient,
    sessions: async_sessionmaker[ControlPlaneSession],
) -> None:
    graph = await _seed_graph(sessions, suffix="h02_null")

    first = await asgi_client.post(
        _handoff_url(graph.call_a1),
        json={"idempotency_key": "reason-null-key"},
        headers=_auth_headers(graph.original_operator),
    )
    second = await asgi_client.post(
        _handoff_url(graph.call_a1),
        json={"idempotency_key": "reason-null-key", "reason": None},
        headers=_auth_headers(graph.replay_operator),
    )

    assert second.status_code == 200
    assert second.json()["handoff_id"] == first.json()["handoff_id"]
    assert (await _handoff_snapshot_by_key(sessions, graph.est_a, "reason-null-key"))[
        "requested_by_user_id"
    ] == graph.original_operator


async def test_default_mode_replays_but_stored_mismatched_mode_conflicts(
    asgi_client: AsyncClient,
    sessions: async_sessionmaker[ControlPlaneSession],
) -> None:
    graph = await _seed_graph(sessions, suffix="h03")

    first = await _request_handoff(
        asgi_client,
        graph.call_a1,
        graph.original_operator,
        key="mode-key-h03",
    )
    explicit = await _request_handoff(
        asgi_client,
        graph.call_a1,
        graph.replay_operator,
        key="mode-key-h03",
        mode="warm_browser",
    )
    invalid = await _request_handoff(
        asgi_client,
        graph.call_a1,
        graph.original_operator,
        key="mode-invalid-h03",
        mode="cold_transfer",
    )
    async with sessions() as session:
        await session.execute(
            update(HandoffRequest)
            .where(HandoffRequest.establishment_id == graph.est_a)
            .values(mode="legacy_browser")
        )
        await session.commit()
    mismatch = await _request_handoff(
        asgi_client,
        graph.call_a1,
        graph.replay_operator,
        key="mode-key-h03",
        mode="warm_browser",
    )

    assert explicit.status_code == 200
    assert explicit.json()["handoff_id"] == first.json()["handoff_id"]
    assert invalid.status_code == 422
    assert mismatch.status_code == 409
    assert mismatch.json()["detail"] == CONFLICT_DETAIL


async def test_identical_replay_preserves_all_row_fields_and_does_not_republish(
    asgi_client: AsyncClient,
    sessions: async_sessionmaker[ControlPlaneSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = await _seed_graph(sessions, suffix="h04")
    broker = RecordingBroker()
    engine = FailClosedEngine()
    crm_factory = CrmFactorySpy()
    issued_tickets: list[object] = []
    monkeypatch.setattr(calls_router, "event_broker", broker)
    monkeypatch.setattr(calls_router, "get_call_engine_client", lambda: engine)
    monkeypatch.setattr(handoff_fallback_service, "crm_adapter_from_settings", crm_factory)

    def fail_media_ticket_issue(*args: object, **kwargs: object) -> object:
        issued_tickets.append((args, kwargs))
        raise AssertionError("handoff creation/replay must not issue media tickets")

    monkeypatch.setattr(calls_router.handoff_media_tickets, "issue", fail_media_ticket_issue)

    first = await _request_handoff(
        asgi_client,
        graph.call_a1,
        graph.original_operator,
        key="same-call-h04",
        reason="preserve me",
    )
    before = await _handoff_snapshot_by_key(sessions, graph.est_a, "same-call-h04")
    second = await _request_handoff(
        asgi_client,
        graph.call_a1,
        graph.replay_operator,
        key="same-call-h04",
        reason="preserve me",
    )

    assert second.status_code == 200
    assert second.json()["handoff_id"] == first.json()["handoff_id"]
    assert second.json()["call_id"] == graph.call_a1
    assert await _handoff_snapshot_by_key(sessions, graph.est_a, "same-call-h04") == before
    assert len(await _events_for_call(sessions, graph.call_a1)) == 1
    assert len(broker.events) == 1
    assert engine.commands == []
    assert issued_tickets == []
    assert crm_factory.calls == 0


async def test_implicit_keys_remain_per_call_and_max_public_key_uses_bounded_event_key(
    asgi_client: AsyncClient,
    sessions: async_sessionmaker[ControlPlaneSession],
) -> None:
    graph = await _seed_graph(sessions, suffix="h05")
    min_key = "minkey08"
    max_key = "k" * 255

    min_key_response = await _request_handoff(
        asgi_client, graph.call_a1, graph.original_operator, key=min_key, reason="min"
    )
    first_implicit = await _request_handoff(
        asgi_client, graph.call_a1, graph.original_operator, key=None
    )
    replay_implicit = await _request_handoff(
        asgi_client, graph.call_a1, graph.replay_operator, key=None
    )
    second_call_implicit = await _request_handoff(
        asgi_client, graph.call_a2, graph.replay_operator, key=None
    )
    explicit_null = await asgi_client.post(
        _handoff_url(graph.call_a2),
        json={"idempotency_key": None},
        headers=_auth_headers(graph.replay_operator),
    )
    max_key_response = await _request_handoff(
        asgi_client, graph.call_a1, graph.original_operator, key=max_key, reason="max"
    )

    assert min_key_response.status_code == 200
    assert len(min_key) == 8
    assert replay_implicit.json()["handoff_id"] == first_implicit.json()["handoff_id"]
    assert second_call_implicit.json()["handoff_id"] == explicit_null.json()["handoff_id"]
    assert second_call_implicit.json()["handoff_id"] != first_implicit.json()["handoff_id"]
    max_handoff_id = max_key_response.json()["handoff_id"]
    assert f"handoff:{max_handoff_id}:requested" in await _event_keys(sessions)
    assert len(f"handoff:{max_handoff_id}:requested") <= 255


async def test_same_public_key_in_different_tenants_creates_distinct_events_and_publications(
    asgi_client: AsyncClient,
    sessions: async_sessionmaker[ControlPlaneSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = await _seed_graph(sessions, suffix="h06")
    broker = RecordingBroker()
    monkeypatch.setattr(calls_router, "event_broker", broker)

    first = await _request_handoff(
        asgi_client, graph.call_a1, graph.original_operator, key="tenant-shared-key"
    )
    second = await _request_handoff(
        asgi_client, graph.call_b1, graph.b_operator, key="tenant-shared-key"
    )

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["handoff_id"] != second.json()["handoff_id"]
    keys = await _event_keys(sessions)
    assert f"handoff:{first.json()['handoff_id']}:requested" in keys
    assert f"handoff:{second.json()['handoff_id']}:requested" in keys
    assert [event[0] for event in broker.events] == [graph.est_a, graph.est_b]


async def test_chosen_legacy_event_history_is_not_reused_or_rewritten(
    asgi_client: AsyncClient,
    sessions: async_sessionmaker[ControlPlaneSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = await _seed_graph(sessions, suffix="h07")
    broker = RecordingBroker()
    monkeypatch.setattr(calls_router, "event_broker", broker)
    target_key = "target-h07-key"
    target_handoff_id = _expected_handoff_id(graph.est_a, target_key)
    legacy_public_key = f"handoff:{target_handoff_id}:requested"
    legacy_event_key = f"{legacy_public_key}:event"
    legacy_snapshot = await _seed_legacy_handoff(
        sessions,
        handoff_id="hof_legacy_h07",
        establishment_id=graph.est_b,
        call_id=graph.call_b1,
        key=legacy_public_key,
        event_key=legacy_event_key,
        requested_by_user_id=graph.b_operator,
    )
    legacy_event_snapshot = await _event_snapshot_by_key(sessions, legacy_event_key)

    response = await _request_handoff(
        asgi_client,
        graph.call_a1,
        graph.original_operator,
        key=target_key,
        reason="new target",
    )

    assert response.status_code == 200
    assert response.json()["handoff_id"] == target_handoff_id
    assert f"handoff:{target_handoff_id}:requested" in await _event_keys(sessions)
    assert legacy_event_key in await _event_keys(sessions)
    assert (
        await _handoff_snapshot_by_key(sessions, graph.est_b, legacy_public_key)
    ) == legacy_snapshot
    assert await _event_snapshot_by_key(sessions, legacy_event_key) == legacy_event_snapshot
    assert broker.events[-1][0] == graph.est_a


async def test_existing_legacy_handoff_replay_does_not_backfill_missing_or_old_events(
    asgi_client: AsyncClient,
    sessions: async_sessionmaker[ControlPlaneSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = await _seed_graph(sessions, suffix="h07_replay")
    broker = RecordingBroker()
    monkeypatch.setattr(calls_router, "event_broker", broker)
    old_key = "legacy-oldraw"
    old_event_key = f"{old_key}:event"
    old_snapshot = await _seed_legacy_handoff(
        sessions,
        handoff_id="hof_legacy_old_event",
        establishment_id=graph.est_a,
        call_id=graph.call_a1,
        key=old_key,
        event_key=old_event_key,
        requested_by_user_id=graph.original_operator,
    )
    old_event_snapshot = await _event_snapshot_by_key(sessions, old_event_key)
    missing_key = "legacy-missing-event"
    missing_snapshot = await _seed_legacy_handoff(
        sessions,
        handoff_id="hof_legacy_missing_event",
        establishment_id=graph.est_a,
        call_id=graph.call_a1,
        key=missing_key,
        event_key=None,
        requested_by_user_id=graph.original_operator,
    )
    before_keys = await _event_keys(sessions)

    old_replay = await _request_handoff(
        asgi_client, graph.call_a1, graph.replay_operator, key=old_key, reason="legacy reason"
    )
    missing_replay = await _request_handoff(
        asgi_client,
        graph.call_a1,
        graph.replay_operator,
        key=missing_key,
        reason="legacy reason",
    )

    assert old_replay.status_code == 200
    assert missing_replay.status_code == 200
    assert await _handoff_snapshot_by_key(sessions, graph.est_a, old_key) == old_snapshot
    assert await _handoff_snapshot_by_key(sessions, graph.est_a, missing_key) == missing_snapshot
    assert await _event_snapshot_by_key(sessions, old_event_key) == old_event_snapshot
    assert await _event_keys(sessions) == before_keys
    assert broker.events == []


async def test_replay_returns_stored_config_and_current_lifecycle_without_recomputing(
    asgi_client: AsyncClient,
    sessions: async_sessionmaker[ControlPlaneSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = await _seed_graph(sessions, suffix="h08")
    first = await _request_handoff(
        asgi_client,
        graph.call_a1,
        graph.original_operator,
        key="stored-config-h08",
        reason="config snapshot",
    )
    initial = await _handoff_snapshot_by_key(sessions, graph.est_a, "stored-config-h08")
    monkeypatch.setattr(settings, "handoff_queue_timeout_seconds", 999)
    async with sessions() as session:
        await session.execute(
            update(EstablishmentTelephonyPolicy)
            .where(EstablishmentTelephonyPolicy.establishment_id == graph.est_a)
            .values(handoff_e164="+15550007777")
        )
        await session.execute(
            update(HandoffRequest)
            .where(HandoffRequest.id == first.json()["handoff_id"])
            .values(
                status="cancelled",
                fallback_status="completed",
                fallback_attempts=1,
                fallback_result={"reason": "operator_cancelled"},
                fallback_completed_at=datetime.now(UTC),
            )
        )
        await session.commit()
    lifecycle_snapshot = await _handoff_snapshot_by_key(sessions, graph.est_a, "stored-config-h08")

    replay = await _request_handoff(
        asgi_client,
        graph.call_a1,
        graph.replay_operator,
        key="stored-config-h08",
        reason="config snapshot",
    )

    assert replay.status_code == 200
    assert replay.json()["handoff_e164"] == graph.handoff_phone_a
    assert replay.json()["trace_id"] == initial["trace_id"]
    assert replay.json()["fallback_status"] == "completed"
    assert replay.json()["status"] == "cancelled"
    assert lifecycle_snapshot["expires_at"] == initial["expires_at"]
    assert lifecycle_snapshot["trace_id"] == initial["trace_id"]
    assert await _handoff_snapshot_by_key(sessions, graph.est_a, "stored-config-h08") == lifecycle_snapshot


@pytest.mark.parametrize(
    "scenario",
    ["feature-disabled", "viewer", "foreign-member", "terminal-call", "missing-pstn-config"],
)
async def test_admission_failures_are_preserved_before_existing_replay(
    asgi_client: AsyncClient,
    sessions: async_sessionmaker[ControlPlaneSession],
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
) -> None:
    graph = await _seed_graph(sessions, suffix=f"h09_{scenario.replace('-', '_')}")
    created = await _request_handoff(
        asgi_client, graph.call_a1, graph.original_operator, key="admission-key-h09"
    )
    before = await _handoff_snapshot_by_key(sessions, graph.est_a, "admission-key-h09")
    user_id = graph.original_operator
    expected_status = 409
    if scenario == "feature-disabled":
        monkeypatch.setattr(settings, "operator_handoff_enabled", False)
        expected_status = 403
    elif scenario == "viewer":
        user_id = graph.viewer
        expected_status = 403
    elif scenario == "foreign-member":
        user_id = graph.b_operator
        expected_status = 403
    elif scenario == "terminal-call":
        async with sessions() as session:
            call = await session.get(Call, graph.call_a1)
            assert call is not None
            call.status = "completed"
            await session.commit()
    elif scenario == "missing-pstn-config":
        async with sessions() as session:
            policy = await session.get(EstablishmentTelephonyPolicy, f"pol_h09_{scenario.replace('-', '_')}_a")
            assert policy is not None
            policy.handoff_e164 = None
            await session.commit()

    replay = await _request_handoff(
        asgi_client, graph.call_a1, user_id, key="admission-key-h09"
    )

    assert created.status_code == 200
    assert replay.status_code == expected_status
    assert await _handoff_snapshot_by_key(sessions, graph.est_a, "admission-key-h09") == before


async def test_whatsapp_handoff_uses_crm_callback_without_pstn_configuration(
    asgi_client: AsyncClient,
    sessions: async_sessionmaker[ControlPlaneSession],
) -> None:
    graph = await _seed_graph(sessions, suffix="h09_whatsapp")
    async with sessions() as session:
        call = await session.get(Call, graph.call_a1)
        assert call is not None
        call.channel = "whatsapp"
        policy = await session.get(EstablishmentTelephonyPolicy, "pol_h09_whatsapp_a")
        assert policy is not None
        policy.handoff_e164 = None
        await session.commit()

    response = await _request_handoff(
        asgi_client,
        graph.call_a1,
        graph.original_operator,
        key="whatsapp-callback",
        reason="crm callback",
    )
    stored = await _handoff_by_key(sessions, graph.est_a, "whatsapp-callback")

    assert response.status_code == 200
    assert response.json()["fallback_mode"] == "crm_callback_task"
    assert response.json()["handoff_e164"] is None
    assert stored is not None
    assert stored.fallback_mode == "crm_callback_task"


async def test_original_requester_cancel_after_replay_suppresses_fallback(
    asgi_client: AsyncClient,
    sessions: async_sessionmaker[ControlPlaneSession],
) -> None:
    graph = await _seed_graph(sessions, suffix="h10")
    created = await _request_handoff(
        asgi_client,
        graph.call_a1,
        graph.original_operator,
        key="authority-key-h10",
        reason="authority",
    )
    replay = await _request_handoff(
        asgi_client,
        graph.call_a1,
        graph.replay_operator,
        key="authority-key-h10",
        reason="authority",
    )
    cancel_by_original = await asgi_client.post(
        _cancel_url(created.json()["handoff_id"]),
        headers=_auth_headers(graph.original_operator),
    )

    assert replay.status_code == 200
    assert (await _handoff_snapshot_by_key(sessions, graph.est_a, "authority-key-h10"))[
        "requested_by_user_id"
    ] == graph.original_operator
    assert cancel_by_original.status_code == 200
    assert cancel_by_original.json()["fallback_result"]["reason"] == "initiator_cancelled"


async def test_replaying_operator_cancel_after_replay_is_not_initiator(
    asgi_client: AsyncClient,
    sessions: async_sessionmaker[ControlPlaneSession],
) -> None:
    graph = await _seed_graph(sessions, suffix="h10_replayer")
    created = await _request_handoff(
        asgi_client,
        graph.call_a1,
        graph.original_operator,
        key="replayer-cancel-h10",
        reason="authority",
    )
    replay = await _request_handoff(
        asgi_client,
        graph.call_a1,
        graph.replay_operator,
        key="replayer-cancel-h10",
        reason="authority",
    )
    cancel_by_replayer = await asgi_client.post(
        _cancel_url(created.json()["handoff_id"]),
        headers=_auth_headers(graph.replay_operator),
    )

    assert replay.status_code == 200
    assert (await _handoff_snapshot_by_key(sessions, graph.est_a, "replayer-cancel-h10"))[
        "requested_by_user_id"
    ] == graph.original_operator
    assert cancel_by_replayer.status_code == 200
    assert cancel_by_replayer.json()["fallback_status"] == "pending"
    assert cancel_by_replayer.json()["fallback_result"] is None
    stored = await _handoff_by_key(sessions, graph.est_a, "replayer-cancel-h10")
    assert stored is not None
    assert stored.fallback_last_error == "operator_cancelled"


async def test_assigned_third_operator_does_not_make_replayer_cancellable_requester(
    asgi_client: AsyncClient,
    sessions: async_sessionmaker[ControlPlaneSession],
) -> None:
    graph = await _seed_graph(sessions, suffix="h10_assigned")
    created = await _request_handoff(
        asgi_client,
        graph.call_a1,
        graph.original_operator,
        key="assigned-authority",
        reason="assigned",
    )
    replay = await _request_handoff(
        asgi_client,
        graph.call_a1,
        graph.replay_operator,
        key="assigned-authority",
        reason="assigned",
    )
    async with sessions() as session:
        await session.execute(
            update(HandoffRequest)
            .where(HandoffRequest.id == created.json()["handoff_id"])
            .values(
                assigned_operator_user_id=graph.assigned_operator,
                status="claimed",
                claimed_at=datetime.now(UTC),
                locked_until=datetime.now(UTC) + timedelta(minutes=5),
            )
        )
        await session.commit()

    cancel_by_replayer = await asgi_client.post(
        _cancel_url(created.json()["handoff_id"]),
        headers=_auth_headers(graph.replay_operator),
    )

    assert replay.status_code == 200
    assert cancel_by_replayer.status_code == 409
    assert cancel_by_replayer.json()["detail"]["code"] == "handoff_not_cancellable"


async def test_assigned_third_operator_preserves_original_requester_cancellation(
    asgi_client: AsyncClient,
    sessions: async_sessionmaker[ControlPlaneSession],
) -> None:
    graph = await _seed_graph(sessions, suffix="h10_assigned_original")
    created = await _request_handoff(
        asgi_client,
        graph.call_a1,
        graph.original_operator,
        key="assigned-original-authority",
        reason="assigned",
    )
    replay = await _request_handoff(
        asgi_client,
        graph.call_a1,
        graph.replay_operator,
        key="assigned-original-authority",
        reason="assigned",
    )
    async with sessions() as session:
        await session.execute(
            update(HandoffRequest)
            .where(HandoffRequest.id == created.json()["handoff_id"])
            .values(
                assigned_operator_user_id=graph.assigned_operator,
                status="claimed",
                claimed_at=datetime.now(UTC),
                locked_until=datetime.now(UTC) + timedelta(minutes=5),
            )
        )
        await session.commit()

    cancel_by_original = await asgi_client.post(
        _cancel_url(created.json()["handoff_id"]),
        headers=_auth_headers(graph.original_operator),
    )

    assert replay.status_code == 200
    assert cancel_by_original.status_code == 200
    assert cancel_by_original.json()["fallback_result"]["reason"] == "initiator_cancelled"


async def test_legacy_null_requester_replay_does_not_assign_current_operator(
    asgi_client: AsyncClient,
    sessions: async_sessionmaker[ControlPlaneSession],
) -> None:
    graph = await _seed_graph(sessions, suffix="h10_null")
    await _seed_legacy_handoff(
        sessions,
        handoff_id="hof_legacy_null_requester",
        establishment_id=graph.est_a,
        call_id=graph.call_a1,
        key="legacy-null-requester",
        event_key=None,
        requested_by_user_id=None,
        reason="legacy null",
    )

    replay = await _request_handoff(
        asgi_client,
        graph.call_a1,
        graph.replay_operator,
        key="legacy-null-requester",
        reason="legacy null",
    )

    assert replay.status_code == 200
    assert (await _handoff_snapshot_by_key(sessions, graph.est_a, "legacy-null-requester"))[
        "requested_by_user_id"
    ] is None


async def test_savepoint_entry_failure_propagates_without_creating_handoff(
    test_engine: AsyncEngine,
    sessions: async_sessionmaker[ControlPlaneSession],
) -> None:
    graph = await _seed_graph(sessions, suffix="h13_entry")
    BeginNestedEntryFailingSession.injected_failures = 0
    BeginNestedEntryFailingSession.post_failure_execute_count = 0
    async with _client_for_session_class(test_engine, BeginNestedEntryFailingSession) as client:
        response = await _request_handoff(
            client,
            graph.call_a1,
            graph.original_operator,
            key="entry-failure-h13",
            reason="entry failure",
        )

    assert response.status_code == 500
    assert BeginNestedEntryFailingSession.injected_failures == 1
    assert BeginNestedEntryFailingSession.post_failure_execute_count == 0
    assert await _handoff_by_key(sessions, graph.est_a, "entry-failure-h13") is None
    assert await _events_for_call(sessions, graph.call_a1) == []


async def test_event_failure_rolls_back_handoff_row_and_publication(
    asgi_client: AsyncClient,
    sessions: async_sessionmaker[ControlPlaneSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = await _seed_graph(sessions, suffix="h13_event")
    broker = RecordingBroker()
    monkeypatch.setattr(calls_router, "event_broker", broker)

    async def fail_add_call_event(*args: object, **kwargs: object) -> None:
        raise RuntimeError("synthetic event flush failure")

    monkeypatch.setattr(calls_router.call_service, "add_call_event", fail_add_call_event)

    response = await _request_handoff(
        asgi_client,
        graph.call_a1,
        graph.original_operator,
        key="event-failure-h13",
        reason="event failure",
    )

    assert response.status_code == 500
    assert await _handoff_by_key(sessions, graph.est_a, "event-failure-h13") is None
    assert await _events_for_call(sessions, graph.call_a1) == []
    assert broker.events == []


async def test_broker_outage_commits_once_and_replay_does_not_republish(
    asgi_client: AsyncClient,
    sessions: async_sessionmaker[ControlPlaneSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = await _seed_graph(sessions, suffix="h14")
    broker = RecordingBroker(fail=True)
    monkeypatch.setattr(calls_router, "event_broker", broker)

    created = await _request_handoff(
        asgi_client,
        graph.call_a1,
        graph.original_operator,
        key="broker-outage-h14",
    )
    replay = await _request_handoff(
        asgi_client,
        graph.call_a1,
        graph.replay_operator,
        key="broker-outage-h14",
    )

    assert created.status_code == 200
    assert replay.status_code == 200
    assert await _handoff_by_key(sessions, graph.est_a, "broker-outage-h14") is not None
    assert len(await _events_for_call(sessions, graph.call_a1)) == 1
    assert len(broker.events) == 1


async def test_fake_vertical_request_replay_conflict_queue_and_claim_dispatch_once(
    asgi_client: AsyncClient,
    sessions: async_sessionmaker[ControlPlaneSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = await _seed_graph(sessions, suffix="h15")
    engine = CountingEngine()
    crm_factory = CrmFactorySpy()
    issued_tickets: list[object] = []
    original_issue = handoff_media_tickets.issue
    monkeypatch.setattr(calls_router, "get_call_engine_client", lambda: engine)
    monkeypatch.setattr(handoff_fallback_service, "crm_adapter_from_settings", crm_factory)

    def record_media_ticket_issue(*args: object, **kwargs: object) -> object:
        issued_tickets.append((args, kwargs))
        return original_issue(*args, **kwargs)

    monkeypatch.setattr(calls_router.handoff_media_tickets, "issue", record_media_ticket_issue)

    created = await _request_handoff(
        asgi_client,
        graph.call_a1,
        graph.original_operator,
        key="vertical-h15",
        reason="vertical",
    )
    replay = await _request_handoff(
        asgi_client,
        graph.call_a1,
        graph.replay_operator,
        key="vertical-h15",
        reason="vertical",
    )
    conflict = await _request_handoff(
        asgi_client,
        graph.call_a2,
        graph.replay_operator,
        key="vertical-h15",
        reason="vertical",
    )
    assert engine.commands == []
    assert issued_tickets == []
    assert crm_factory.calls == 0
    queue = await asgi_client.get(_queue_url(graph.est_a), headers=_auth_headers(graph.replay_operator))
    claim = await asgi_client.post(
        _claim_url(created.json()["handoff_id"]),
        json={},
        headers=_auth_headers(graph.replay_operator),
    )

    assert replay.json()["handoff_id"] == created.json()["handoff_id"]
    assert conflict.status_code == 409
    assert [item["handoff_id"] for item in queue.json()["items"]] == [created.json()["handoff_id"]]
    assert claim.status_code == 200
    assert claim.json()["call_id"] == graph.call_a1
    assert claim.json()["media_ticket"]
    assert len(engine.commands) == 1
    assert len(issued_tickets) == 1
    assert crm_factory.calls == 0
    assert engine.commands[0].handoff_id == created.json()["handoff_id"]
    assert engine.commands[0].metadata is not None
    assert engine.commands[0].metadata["call_id"] == graph.call_a1
    assert isinstance(engine.commands[0].metadata["operator_session_id"], str)
    observed = await _handoff_by_key(sessions, graph.est_a, "vertical-h15")
    assert observed is not None
    assert observed.call_id == graph.call_a1
    assert observed.status == "bridging"


@pytest.mark.parametrize("conflict_kind", ["cross-call", "changed-reason"])
async def test_conflict_response_and_control_plane_logs_do_not_leak_stored_identity(
    asgi_client: AsyncClient,
    sessions: async_sessionmaker[ControlPlaneSession],
    caplog: pytest.LogCaptureFixture,
    conflict_kind: str,
) -> None:
    graph = await _seed_graph(sessions, suffix=f"h16_{conflict_kind.replace('-', '_')}")
    secret_key = f"privacy-secret-key-{conflict_kind}"
    secret_reason = f"privacy secret reason {conflict_kind}"
    await _request_handoff(
        asgi_client,
        graph.call_a1,
        graph.original_operator,
        key=secret_key,
        reason=secret_reason,
    )
    before = await _handoff_snapshot_by_key(sessions, graph.est_a, secret_key)
    caplog.set_level(logging.DEBUG, logger="control_plane")

    if conflict_kind == "cross-call":
        response = await _request_handoff(
            asgi_client,
            graph.call_a2,
            graph.replay_operator,
            key=secret_key,
            reason=secret_reason,
        )
    else:
        response = await _request_handoff(
            asgi_client,
            graph.call_a1,
            graph.replay_operator,
            key=secret_key,
            reason=f"{secret_reason} changed",
        )
    public_text = response.text
    log_text = "\n".join(
        record.getMessage() for record in caplog.records if record.name.startswith("control_plane")
    )

    assert response.status_code == 409
    assert response.json()["detail"] == CONFLICT_DETAIL
    for sentinel in (
        str(before["id"]),
        graph.call_a1,
        graph.est_a,
        graph.original_operator,
        graph.handoff_phone_a,
        secret_key,
        secret_reason,
    ):
        assert sentinel not in public_text
        assert sentinel not in log_text
    assert await _handoff_snapshot_by_key(sessions, graph.est_a, secret_key) == before


async def test_error_after_actual_commit_does_not_drain_callback_and_retry_is_effect_free(
    test_engine: AsyncEngine,
    sessions: async_sessionmaker[ControlPlaneSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = await _seed_graph(sessions, suffix="h19")
    broker = RecordingBroker()
    monkeypatch.setattr(calls_router, "event_broker", broker)
    CommitThenRaiseBeforeCallbackDrainSession.failures_remaining = 1
    async with _client_for_session_class(
        test_engine,
        CommitThenRaiseBeforeCallbackDrainSession,
    ) as failing_client:
        failed = await _request_handoff(
            failing_client,
            graph.call_a1,
            graph.original_operator,
            key="post-commit-h19",
            reason="post commit",
        )

    assert failed.status_code == 500
    committed = await _handoff_snapshot_by_key(sessions, graph.est_a, "post-commit-h19")
    assert committed["call_id"] == graph.call_a1
    assert len(await _events_for_call(sessions, graph.call_a1)) == 1
    assert broker.events == []

    async with _client_for_session_class(test_engine) as retry_client:
        retry = await _request_handoff(
            retry_client,
            graph.call_a1,
            graph.replay_operator,
            key="post-commit-h19",
            reason="post commit",
        )

    assert retry.status_code == 200
    assert retry.json()["handoff_id"] == committed["id"]
    assert await _handoff_snapshot_by_key(sessions, graph.est_a, "post-commit-h19") == committed
    assert len(await _events_for_call(sessions, graph.call_a1)) == 1
    assert broker.events == []

"""PostgreSQL handoff idempotency and transaction regressions."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, ClassVar
from uuid import uuid4, uuid5

import pytest
from fastapi import HTTPException
from sqlalchemy import Select, event, func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from control_plane.api.routers import calls as calls_router
from control_plane.api.routers.calls import OUTBOUND_CALL_NAMESPACE, handoff_call
from control_plane.config import settings
from control_plane.db.models import Base
from control_plane.db.models.call import Call, CallEvent, HandoffRequest
from control_plane.db.models.establishment import Establishment, EstablishmentTelephonyPolicy
from control_plane.db.models.user import EstablishmentUser, User
from control_plane.db.session import ControlPlaneSession
from control_plane.schemas.call import CallHandoffRequest, CallHandoffResponse
from tests.test_migrations import _docker, _require_postgres_migration_integration, _start_postgres

CONFLICT_DETAIL = {
    "code": "handoff_idempotency_conflict",
    "message": "Handoff idempotency key conflicts with an existing request",
}


@dataclass(frozen=True)
class SeedGraph:
    tenant_a: str
    tenant_b: str
    call_a1: str
    call_a2: str
    call_b1: str
    original: User
    other_operator: User
    tenant_b_operator: User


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


@dataclass
class RaceEvidence:
    initial_lookups: int = 0
    connection_pids: set[int] | None = None
    handoff_insert_attempts: int = 0
    handoff_unique_errors: int = 0
    handoff_lookup_count: int = 0

    def __post_init__(self) -> None:
        if self.connection_pids is None:
            self.connection_pids = set()

    @property
    def winner_rereads(self) -> int:
        return max(0, self.handoff_lookup_count - self.initial_lookups)


@asynccontextmanager
async def _handoff_database(
    name_prefix: str,
) -> AsyncIterator[async_sessionmaker[ControlPlaneSession]]:
    _require_postgres_migration_integration()
    container_name, port = _start_postgres(name_prefix)
    database_url = f"postgresql+asyncpg://postgres:postgres@127.0.0.1:{port}/control_plane"
    db_engine = create_async_engine(database_url)
    owned_volumes: list[str] = []
    try:
        container = json.loads(_docker("inspect", container_name).stdout)[0]
        owned_volumes = [
            mount["Name"] for mount in container["Mounts"] if mount["Type"] == "volume"
        ]
        print(
            "S2_PG_RESOURCE "
            f"container={container_name} "
            f"volumes={','.join(owned_volumes) if owned_volumes else '<none>'}",
            flush=True,
        )
        async with db_engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        assert db_engine.dialect.name == "postgresql"
        yield async_sessionmaker(
            db_engine,
            class_=ControlPlaneSession,
            expire_on_commit=False,
            autoflush=False,
        )
    finally:
        try:
            await db_engine.dispose()
        finally:
            _docker("rm", "-f", "--volumes", container_name)
        for volume in owned_volumes:
            removed = _docker("volume", "inspect", volume, check=False)
            assert removed.returncode != 0 and "no such volume" in removed.stderr.lower(), (
                "disposable PostgreSQL data volume was not removed",
                volume,
                removed.stderr,
            )


@pytest.fixture(autouse=True)
def _handoff_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "operator_handoff_enabled", True)
    monkeypatch.setattr(settings, "handoff_queue_timeout_seconds", 120)


def _operator_user(user_id: str, establishment_id: str) -> User:
    user = User(
        id=user_id,
        email=f"{user_id}@example.com",
        hashed_password="unused",
        display_name=user_id,
        is_active=True,
        is_superuser=False,
        default_establishment_id=establishment_id,
    )
    user.memberships = [
        EstablishmentUser(
            id=f"mbr_{uuid4().hex[:20]}",
            establishment_id=establishment_id,
            user_id=user_id,
            role="operator",
        )
    ]
    return user


def _stable_uuid(*parts: str) -> str:
    return str(uuid5(OUTBOUND_CALL_NAMESPACE, ":".join(parts)))


def _call(
    call_id: str,
    establishment_id: str,
    *,
    from_e164: str,
    to_e164: str,
) -> Call:
    return Call(
        id=call_id,
        establishment_id=establishment_id,
        product_call_id=_stable_uuid("product-call", call_id),
        engine_call_id=_stable_uuid("engine-call", call_id),
        provider="twilio",
        provider_call_sid=f"CA{call_id.upper()}",
        channel="pstn",
        direction="inbound",
        from_e164=from_e164,
        to_e164=to_e164,
        status="in_progress",
    )


async def _seed_graph(sessions: async_sessionmaker[ControlPlaneSession]) -> SeedGraph:
    tenant_a = f"est_handoff_pg_a_{uuid4().hex[:8]}"
    tenant_b = f"est_handoff_pg_b_{uuid4().hex[:8]}"
    original = _operator_user(f"user_handoff_pg_a_{uuid4().hex[:8]}", tenant_a)
    other_operator = _operator_user(f"user_handoff_pg_a2_{uuid4().hex[:8]}", tenant_a)
    tenant_b_operator = _operator_user(f"user_handoff_pg_b_{uuid4().hex[:8]}", tenant_b)
    call_a1 = f"call_handoff_pg_a1_{uuid4().hex[:8]}"
    call_a2 = f"call_handoff_pg_a2_{uuid4().hex[:8]}"
    call_b1 = f"call_handoff_pg_b1_{uuid4().hex[:8]}"

    async with sessions() as session:
        session.add_all(
            [
                Establishment(id=tenant_a, name="Handoff PG Tenant A"),
                Establishment(id=tenant_b, name="Handoff PG Tenant B"),
            ]
        )
        await session.flush()
        session.add_all(
            [
                EstablishmentTelephonyPolicy(
                    id=f"policy_{tenant_a}",
                    establishment_id=tenant_a,
                    handoff_e164="+15559001001",
                ),
                EstablishmentTelephonyPolicy(
                    id=f"policy_{tenant_b}",
                    establishment_id=tenant_b,
                    handoff_e164="+15559002001",
                ),
                original,
                other_operator,
                tenant_b_operator,
            ]
        )
        await session.flush()
        session.add_all(
            [
                _call(
                    call_a1,
                    tenant_a,
                    from_e164="+15550001001",
                    to_e164="+15550001002",
                ),
                _call(
                    call_a2,
                    tenant_a,
                    from_e164="+15550001003",
                    to_e164="+15550001004",
                ),
                _call(
                    call_b1,
                    tenant_b,
                    from_e164="+15550002001",
                    to_e164="+15550002002",
                ),
            ]
        )
        await session.commit()

    return SeedGraph(
        tenant_a=tenant_a,
        tenant_b=tenant_b,
        call_a1=call_a1,
        call_a2=call_a2,
        call_b1=call_b1,
        original=original,
        other_operator=other_operator,
        tenant_b_operator=tenant_b_operator,
    )


def _handoff_id(establishment_id: str, key: str) -> str:
    return f"hof_{uuid5(OUTBOUND_CALL_NAMESPACE, f'hof:{establishment_id}:{key}').hex[:20]}"


def _requested_event_key(handoff_id: str) -> str:
    return f"handoff:{handoff_id}:requested"


async def _request_handoff(
    sessions: async_sessionmaker[ControlPlaneSession],
    *,
    call_id: str,
    key: str | None,
    reason: str | None,
    user: User,
) -> CallHandoffResponse:
    async with sessions() as session:
        try:
            response = await handoff_call(
                call_id,
                CallHandoffRequest(reason=reason, idempotency_key=key),
                session,
                user,
            )
            await session.commit()
            return response
        except Exception:
            await session.rollback()
            raise


async def _capture_handoff_attempt(
    sessions: async_sessionmaker[ControlPlaneSession],
    *,
    call_id: str,
    key: str,
    reason: str | None,
    user: User,
) -> CallHandoffResponse | HTTPException | BaseException:
    try:
        return await _request_handoff(
            sessions,
            call_id=call_id,
            key=key,
            reason=reason,
            user=user,
        )
    except HTTPException as exc:
        return exc
    except BaseException as exc:  # Keep raw database failures visible to the assertion.
        return exc


async def _handoffs(
    sessions: async_sessionmaker[ControlPlaneSession],
) -> list[HandoffRequest]:
    async with sessions() as session:
        result = await session.execute(select(HandoffRequest).order_by(HandoffRequest.id))
        return list(result.scalars().all())


async def _events(
    sessions: async_sessionmaker[ControlPlaneSession],
) -> list[CallEvent]:
    async with sessions() as session:
        result = await session.execute(select(CallEvent).order_by(CallEvent.idempotency_key))
        return list(result.scalars().all())


async def _event_by_key(
    sessions: async_sessionmaker[ControlPlaneSession],
    key: str,
) -> CallEvent | None:
    async with sessions() as session:
        return await session.scalar(select(CallEvent).where(CallEvent.idempotency_key == key))


async def _handoff_by_key(
    sessions: async_sessionmaker[ControlPlaneSession],
    *,
    establishment_id: str,
    key: str,
) -> HandoffRequest | None:
    async with sessions() as session:
        return await session.scalar(
            select(HandoffRequest).where(
                HandoffRequest.establishment_id == establishment_id,
                HandoffRequest.idempotency_key == key,
            )
        )


async def _count_handoffs_for_key(
    sessions: async_sessionmaker[ControlPlaneSession],
    *,
    key: str,
) -> int:
    async with sessions() as session:
        count = await session.scalar(
            select(func.count()).select_from(HandoffRequest).where(
                HandoffRequest.idempotency_key == key,
            )
        )
    assert count is not None
    return count


def _assert_conflict(result: object) -> None:
    assert isinstance(result, HTTPException)
    assert result.status_code == 409
    assert result.detail == CONFLICT_DETAIL


def _assert_success(result: object) -> CallHandoffResponse:
    assert isinstance(result, CallHandoffResponse), repr(result)
    return result


def _is_initial_handoff_lookup(statement: object) -> bool:
    if not isinstance(statement, Select):
        return False
    statement_text = str(statement)
    return (
        "FROM handoff_requests" in statement_text
        and "handoff_requests.establishment_id" in statement_text
        and "handoff_requests.idempotency_key" in statement_text
    )


class _LookupBarrier:
    def __init__(self, parties: int) -> None:
        self.parties = parties
        self.arrivals = 0
        self.lock = asyncio.Lock()
        self.ready = asyncio.Event()

    async def wait(self) -> None:
        async with self.lock:
            self.arrivals += 1
            if self.arrivals == self.parties:
                self.ready.set()
        await asyncio.wait_for(self.ready.wait(), timeout=5)


class BarrieredControlPlaneSession(ControlPlaneSession):
    active_barrier: ClassVar[_LookupBarrier | None] = None
    active_evidence: ClassVar[RaceEvidence | None] = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._initial_handoff_lookup_seen = False

    async def execute(self, statement: object, *args: Any, **kwargs: Any) -> Any:
        result = await super().execute(statement, *args, **kwargs)
        if self.active_evidence is not None and _is_initial_handoff_lookup(statement):
            self.active_evidence.handoff_lookup_count += 1
        if (
            self.active_barrier is not None
            and not self._initial_handoff_lookup_seen
            and _is_initial_handoff_lookup(statement)
        ):
            self._initial_handoff_lookup_seen = True
            if self.active_evidence is not None:
                self.active_evidence.initial_lookups += 1
                pid = await super().scalar(text("select pg_backend_pid()"))
                assert isinstance(pid, int)
                assert self.active_evidence.connection_pids is not None
                self.active_evidence.connection_pids.add(pid)
            await self.active_barrier.wait()
        return result


class PreSavepointWinnerSession(ControlPlaneSession):
    winner_sessions: ClassVar[async_sessionmaker[ControlPlaneSession] | None] = None
    winner_graph: ClassVar[SeedGraph | None] = None
    winner_key: ClassVar[str | None] = None
    inserted_winner: ClassVar[bool] = False
    lookup_count: ClassVar[int] = 0

    async def execute(self, statement: object, *args: Any, **kwargs: Any) -> Any:
        result = await super().execute(statement, *args, **kwargs)
        if _is_initial_handoff_lookup(statement):
            self.__class__.lookup_count += 1
            if not self.inserted_winner:
                assert self.winner_sessions is not None
                assert self.winner_graph is not None
                assert self.winner_key is not None
                self.__class__.inserted_winner = True
                await _request_handoff(
                    self.winner_sessions,
                    call_id=self.winner_graph.call_a1,
                    key=self.winner_key,
                    reason="concurrent winner",
                    user=self.winner_graph.other_operator,
                )
        return result


class CommitThenRaiseBeforeCallbacksSession(ControlPlaneSession):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._raised_after_commit = False

    async def commit(self) -> None:
        if self._raised_after_commit:
            await super().commit()
            return
        await AsyncSession.commit(self)
        self._raised_after_commit = True
        raise RuntimeError("synthetic post-commit acknowledgement failure")


class FlushHandoffIntegrityWithoutWinnerSession(ControlPlaneSession):
    async def flush(self, *args: Any, **kwargs: Any) -> None:
        if any(isinstance(item, HandoffRequest) for item in self.new):
            raise IntegrityError(
                "synthetic handoff insert failure without winner",
                params=None,
                orig=RuntimeError("synthetic handoff insert failure without winner"),
            )
        await super().flush(*args, **kwargs)


class FlushEventIntegritySession(ControlPlaneSession):
    async def flush(self, *args: Any, **kwargs: Any) -> None:
        if any(isinstance(item, CallEvent) for item in self.new):
            raise IntegrityError(
                "synthetic event insert failure",
                params=None,
                orig=RuntimeError("synthetic event insert failure"),
            )
        await super().flush(*args, **kwargs)


class RollbackCommitSession(ControlPlaneSession):
    async def commit(self) -> None:
        await self.rollback()
        raise RuntimeError("synthetic definitive pre-commit failure")


@pytest.mark.integration
async def test_postgres_rejects_same_key_for_different_call_transactionally(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = RecordingBroker()
    monkeypatch.setattr(calls_router, "event_broker", broker)
    async with _handoff_database("handoff-cross-call") as sessions:
        graph = await _seed_graph(sessions)
        key = f"handoff-cross-call-{uuid4().hex[:8]}"

        first = await _request_handoff(
            sessions,
            call_id=graph.call_a1,
            key=key,
            reason="route to human",
            user=graph.original,
        )
        second = await _capture_handoff_attempt(
            sessions,
            call_id=graph.call_a2,
            key=key,
            reason="route to human",
            user=graph.other_operator,
        )

        _assert_conflict(second)
        handoffs = await _handoffs(sessions)
        events = await _events(sessions)

    assert first.call_id == graph.call_a1
    assert [(handoff.call_id, handoff.idempotency_key) for handoff in handoffs] == [
        (graph.call_a1, key)
    ]
    assert [event.call_id for event in events] == [graph.call_a1]
    assert [(event[0], event[2], event[3]["call_id"]) for event in broker.events] == [
        (graph.tenant_a, "call.handoff.requested", graph.call_a1)
    ]


@pytest.mark.integration
async def test_postgres_rejects_same_key_for_changed_reason_without_normalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = RecordingBroker()
    monkeypatch.setattr(calls_router, "event_broker", broker)
    async with _handoff_database("handoff-reason-conflict") as sessions:
        graph = await _seed_graph(sessions)
        key = f"handoff-reason-{uuid4().hex[:8]}"

        created = await _request_handoff(
            sessions,
            call_id=graph.call_a1,
            key=key,
            reason=None,
            user=graph.original,
        )
        replay = await _request_handoff(
            sessions,
            call_id=graph.call_a1,
            key=key,
            reason=None,
            user=graph.other_operator,
        )
        conflict = await _capture_handoff_attempt(
            sessions,
            call_id=graph.call_a1,
            key=key,
            reason="",
            user=graph.other_operator,
        )
        stored = await _handoff_by_key(sessions, establishment_id=graph.tenant_a, key=key)
        events = await _events(sessions)

    _assert_conflict(conflict)
    assert replay.handoff_id == created.handoff_id
    assert stored is not None
    assert stored.reason is None
    assert stored.requested_by_user_id == graph.original.id
    assert len(events) == 1
    assert len(broker.events) == 1


@pytest.mark.integration
async def test_postgres_accepts_maximum_public_key_with_bounded_event_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = RecordingBroker()
    monkeypatch.setattr(calls_router, "event_broker", broker)
    async with _handoff_database("handoff-max-key") as sessions:
        graph = await _seed_graph(sessions)
        key = "k" * 255

        response = await _request_handoff(
            sessions,
            call_id=graph.call_a1,
            key=key,
            reason="maximum key sentinel",
            user=graph.original,
        )
        events = await _events(sessions)

    assert response.handoff_id == _handoff_id(graph.tenant_a, key)
    assert [event.idempotency_key for event in events] == [_requested_event_key(response.handoff_id)]
    assert len(events[0].idempotency_key) <= 255
    assert [(event[0], event[3]["handoff_id"]) for event in broker.events] == [
        (graph.tenant_a, response.handoff_id)
    ]


@pytest.mark.integration
async def test_postgres_sequential_tenants_share_public_key_without_event_collision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = RecordingBroker()
    monkeypatch.setattr(calls_router, "event_broker", broker)
    async with _handoff_database("handoff-tenant-sequential") as sessions:
        graph = await _seed_graph(sessions)
        key = f"shared-tenant-key-{uuid4().hex[:8]}"

        first = await _request_handoff(
            sessions,
            call_id=graph.call_a1,
            key=key,
            reason="tenant a",
            user=graph.original,
        )
        second = await _request_handoff(
            sessions,
            call_id=graph.call_b1,
            key=key,
            reason="tenant b",
            user=graph.tenant_b_operator,
        )
        handoffs = await _handoffs(sessions)
        events = await _events(sessions)

    assert {handoff.call_id for handoff in handoffs} == {graph.call_a1, graph.call_b1}
    assert {first.handoff_id, second.handoff_id} == {handoff.id for handoff in handoffs}
    assert {event.call_id for event in events} == {graph.call_a1, graph.call_b1}
    assert {event.idempotency_key for event in events} == {
        _requested_event_key(first.handoff_id),
        _requested_event_key(second.handoff_id),
    }
    assert [(event[0], event[3]["call_id"]) for event in broker.events] == [
        (graph.tenant_a, graph.call_a1),
        (graph.tenant_b, graph.call_b1),
    ]


@pytest.mark.integration
async def test_postgres_racing_tenants_share_public_key_without_event_collision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = RecordingBroker()
    monkeypatch.setattr(calls_router, "event_broker", broker)
    async with _barriered_handoff_database("handoff-tenant-race") as sessions:
        graph = await _seed_graph(sessions)
        key = f"tenant-race-key-{uuid4().hex[:8]}"

        results, race_evidence = await _race_handoffs(
            sessions,
            left_call=graph.call_a1,
            left_reason="tenant a race",
            left_user=graph.original,
            right_call=graph.call_b1,
            right_reason="tenant b race",
            right_user=graph.tenant_b_operator,
            key=key,
        )
        first = _assert_success(results[0])
        second = _assert_success(results[1])
        events = await _events(sessions)

    assert race_evidence.initial_lookups == 2
    assert race_evidence.connection_pids is not None
    assert len(race_evidence.connection_pids) == 2
    assert race_evidence.handoff_insert_attempts == 2
    assert race_evidence.handoff_unique_errors == 0
    assert first.handoff_id != second.handoff_id
    assert {event.call_id for event in events} == {graph.call_a1, graph.call_b1}
    assert {event.idempotency_key for event in events} == {
        _requested_event_key(first.handoff_id),
        _requested_event_key(second.handoff_id),
    }
    assert {(event[0], event[3]["call_id"]) for event in broker.events} == {
        (graph.tenant_a, graph.call_a1),
        (graph.tenant_b, graph.call_b1),
    }


@pytest.mark.integration
async def test_postgres_legacy_suffix_event_history_does_not_capture_new_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = RecordingBroker()
    monkeypatch.setattr(calls_router, "event_broker", broker)
    async with _handoff_database("handoff-legacy-event-key") as sessions:
        graph = await _seed_graph(sessions)
        target_key = f"target-key-{uuid4().hex[:8]}"
        target_handoff_id = _handoff_id(graph.tenant_a, target_key)
        historical_public_key = _requested_event_key(target_handoff_id)
        historical_event_key = f"{historical_public_key}:event"
        old_handoff_id = _handoff_id(graph.tenant_b, historical_public_key)
        now = datetime.now(UTC)

        async with sessions() as setup:
            setup.add(
                HandoffRequest(
                    id=old_handoff_id,
                    establishment_id=graph.tenant_b,
                    call_id=graph.call_b1,
                    requested_by_user_id=graph.tenant_b_operator.id,
                    idempotency_key=historical_public_key,
                    status="queued",
                    mode="warm_browser",
                    fallback_mode="pstn_cold_transfer",
                    handoff_e164="+15559002001",
                    reason="legacy history must stay put",
                    trace_id=f"trace_{uuid4().hex}",
                    expires_at=now + timedelta(minutes=2),
                    fallback_status="pending",
                    fallback_next_attempt_at=now + timedelta(minutes=2),
                )
            )
            setup.add(
                CallEvent(
                    id=f"evt_{uuid4().hex[:12]}",
                    call_id=graph.call_b1,
                    event_type="call.handoff.requested",
                    occurred_at=now,
                    idempotency_key=historical_event_key,
                    payload={"handoff_id": old_handoff_id, "legacy": True},
                )
            )
            await setup.commit()

        before_old = await _handoff_by_key(
            sessions,
            establishment_id=graph.tenant_b,
            key=historical_public_key,
        )
        before_old_event = await _event_by_key(sessions, historical_event_key)
        assert before_old is not None
        assert before_old_event is not None
        response = await _request_handoff(
            sessions,
            call_id=graph.call_a1,
            key=target_key,
            reason="new target",
            user=graph.original,
        )
        after_old = await _handoff_by_key(
            sessions,
            establishment_id=graph.tenant_b,
            key=historical_public_key,
        )
        after_old_event = await _event_by_key(sessions, historical_event_key)
        target_event = await _event_by_key(sessions, _requested_event_key(target_handoff_id))
        events = await _events(sessions)

    assert response.handoff_id == target_handoff_id
    assert after_old is not None
    assert after_old.to_dict() == before_old.to_dict()
    assert after_old_event is not None
    assert after_old_event.to_dict() == before_old_event.to_dict()
    assert target_event is not None
    assert target_event.call_id == graph.call_a1
    assert target_event.payload == {
        "handoff_id": target_handoff_id,
        "fallback_mode": "pstn_cold_transfer",
        "handoff_e164": "+15559001001",
        "reason": "new target",
        "trace_id": response.trace_id,
    }
    assert {event.idempotency_key for event in events} == {
        historical_event_key,
        _requested_event_key(target_handoff_id),
    }
    assert [event[3]["handoff_id"] for event in broker.events] == [target_handoff_id]


async def _race_handoffs(
    sessions: async_sessionmaker[ControlPlaneSession],
    *,
    left_call: str,
    left_reason: str | None,
    left_user: User,
    right_call: str,
    right_reason: str | None,
    right_user: User,
    key: str,
) -> tuple[list[CallHandoffResponse | HTTPException | BaseException], RaceEvidence]:
    barrier = _LookupBarrier(parties=2)
    evidence = RaceEvidence()
    engine = sessions.kw["bind"]

    def before_cursor_execute(
        _connection: object,
        _cursor: object,
        statement: str,
        _parameters: object,
        _context: object,
        _executemany: bool,
    ) -> None:
        if statement.startswith("INSERT INTO handoff_requests"):
            evidence.handoff_insert_attempts += 1

    def handle_error(exception_context: object) -> None:
        statement = str(getattr(exception_context, "statement", "") or "")
        original = str(getattr(exception_context, "original_exception", "") or "")
        if "INSERT INTO handoff_requests" in statement and (
            "uq_handoff_requests_establishment_idempotency_key" in original
            or "handoff_requests" in original
        ):
            evidence.handoff_unique_errors += 1

    event.listen(engine.sync_engine, "before_cursor_execute", before_cursor_execute)
    event.listen(engine.sync_engine, "handle_error", handle_error)
    BarrieredControlPlaneSession.active_barrier = barrier
    BarrieredControlPlaneSession.active_evidence = evidence
    left_task = asyncio.create_task(
        _capture_handoff_attempt(
            sessions,
            call_id=left_call,
            key=key,
            reason=left_reason,
            user=left_user,
        )
    )
    right_task = asyncio.create_task(
        _capture_handoff_attempt(
            sessions,
            call_id=right_call,
            key=key,
            reason=right_reason,
            user=right_user,
        )
    )
    try:
        results = await asyncio.wait_for(asyncio.gather(left_task, right_task), timeout=10)
        return list(results), evidence
    finally:
        BarrieredControlPlaneSession.active_barrier = None
        BarrieredControlPlaneSession.active_evidence = None
        event.remove(engine.sync_engine, "before_cursor_execute", before_cursor_execute)
        event.remove(engine.sync_engine, "handle_error", handle_error)
        for task in (left_task, right_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(left_task, right_task, return_exceptions=True)


@asynccontextmanager
async def _barriered_handoff_database(
    name_prefix: str,
) -> AsyncIterator[async_sessionmaker[ControlPlaneSession]]:
    async with _handoff_database(name_prefix) as sessions:
        yield async_sessionmaker(
            sessions.kw["bind"],
            class_=BarrieredControlPlaneSession,
            expire_on_commit=False,
            autoflush=False,
        )


@pytest.mark.integration
async def test_postgres_identical_same_key_race_returns_one_durable_handoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = RecordingBroker()
    monkeypatch.setattr(calls_router, "event_broker", broker)
    async with _barriered_handoff_database("handoff-identical-race") as sessions:
        graph = await _seed_graph(sessions)
        key = f"identical-race-{uuid4().hex[:8]}"

        results, race_evidence = await _race_handoffs(
            sessions,
            left_call=graph.call_a1,
            left_reason="same request",
            left_user=graph.original,
            right_call=graph.call_a1,
            right_reason="same request",
            right_user=graph.other_operator,
            key=key,
        )
        first = _assert_success(results[0])
        second = _assert_success(results[1])
        handoffs = await _handoffs(sessions)
        events = await _events(sessions)

    assert race_evidence.initial_lookups == 2
    assert race_evidence.connection_pids is not None
    assert len(race_evidence.connection_pids) == 2
    assert race_evidence.handoff_insert_attempts == 2
    assert race_evidence.handoff_unique_errors == 1
    assert race_evidence.winner_rereads >= 1
    assert first.handoff_id == second.handoff_id
    assert [(handoff.id, handoff.call_id, handoff.reason) for handoff in handoffs] == [
        (first.handoff_id, graph.call_a1, "same request")
    ]
    assert [event.call_id for event in events] == [graph.call_a1]
    assert len(broker.events) == 1


@pytest.mark.integration
async def test_postgres_conflicting_call_race_returns_one_success_and_one_conflict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = RecordingBroker()
    monkeypatch.setattr(calls_router, "event_broker", broker)
    async with _barriered_handoff_database("handoff-call-conflict-race") as sessions:
        graph = await _seed_graph(sessions)
        key = f"call-conflict-race-{uuid4().hex[:8]}"

        results, race_evidence = await _race_handoffs(
            sessions,
            left_call=graph.call_a1,
            left_reason="same public key",
            left_user=graph.original,
            right_call=graph.call_a2,
            right_reason="same public key",
            right_user=graph.other_operator,
            key=key,
        )
        successes = [_assert_success(result) for result in results if isinstance(result, CallHandoffResponse)]
        conflicts = [result for result in results if isinstance(result, HTTPException)]
        handoffs = await _handoffs(sessions)
        events = await _events(sessions)

    assert race_evidence.initial_lookups == 2
    assert race_evidence.connection_pids is not None
    assert len(race_evidence.connection_pids) == 2
    assert race_evidence.handoff_insert_attempts == 2
    assert race_evidence.handoff_unique_errors == 1
    assert race_evidence.winner_rereads >= 1
    assert len(successes) == 1
    assert len(conflicts) == 1
    _assert_conflict(conflicts[0])
    assert len(handoffs) == 1
    assert handoffs[0].call_id in {graph.call_a1, graph.call_a2}
    assert [event.call_id for event in events] == [handoffs[0].call_id]
    assert len(broker.events) == 1


@pytest.mark.integration
async def test_postgres_conflicting_reason_race_returns_one_success_and_one_conflict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = RecordingBroker()
    monkeypatch.setattr(calls_router, "event_broker", broker)
    async with _barriered_handoff_database("handoff-reason-conflict-race") as sessions:
        graph = await _seed_graph(sessions)
        key = f"reason-conflict-race-{uuid4().hex[:8]}"

        results, race_evidence = await _race_handoffs(
            sessions,
            left_call=graph.call_a1,
            left_reason="first reason",
            left_user=graph.original,
            right_call=graph.call_a1,
            right_reason="second reason",
            right_user=graph.other_operator,
            key=key,
        )
        successes = [_assert_success(result) for result in results if isinstance(result, CallHandoffResponse)]
        conflicts = [result for result in results if isinstance(result, HTTPException)]
        handoffs = await _handoffs(sessions)
        events = await _events(sessions)

    assert race_evidence.initial_lookups == 2
    assert race_evidence.connection_pids is not None
    assert len(race_evidence.connection_pids) == 2
    assert race_evidence.handoff_insert_attempts == 2
    assert race_evidence.handoff_unique_errors == 1
    assert race_evidence.winner_rereads >= 1
    assert len(successes) == 1
    assert len(conflicts) == 1
    _assert_conflict(conflicts[0])
    assert len(handoffs) == 1
    assert handoffs[0].reason in {"first reason", "second reason"}
    assert [event.call_id for event in events] == [graph.call_a1]
    assert len(broker.events) == 1


@pytest.mark.integration
async def test_postgres_does_not_recover_unrelated_presavepoint_integrity_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = RecordingBroker()
    monkeypatch.setattr(calls_router, "event_broker", broker)
    async with _handoff_database("handoff-presavepoint-error") as base_sessions:
        graph = await _seed_graph(base_sessions)
        key = f"presavepoint-error-{uuid4().hex[:8]}"
        sessions = async_sessionmaker(
            base_sessions.kw["bind"],
            class_=PreSavepointWinnerSession,
            expire_on_commit=False,
            autoflush=False,
        )
        PreSavepointWinnerSession.winner_sessions = base_sessions
        PreSavepointWinnerSession.winner_graph = graph
        PreSavepointWinnerSession.winner_key = key
        PreSavepointWinnerSession.inserted_winner = False
        PreSavepointWinnerSession.lookup_count = 0
        candidate_was_pending = False

        try:
            async with sessions() as session:
                session.add(
                    EstablishmentUser(
                        id=f"duplicate_member_{uuid4().hex[:8]}",
                        establishment_id=graph.tenant_a,
                        user_id=graph.original.id,
                        role="operator",
                    )
                )
                with pytest.raises(IntegrityError):
                    try:
                        await handoff_call(
                            graph.call_a1,
                            CallHandoffRequest(reason="current request", idempotency_key=key),
                            session,
                            graph.original,
                        )
                    finally:
                        candidate_was_pending = any(
                            isinstance(item, HandoffRequest) for item in session.new
                        )
                        await session.rollback()
        finally:
            PreSavepointWinnerSession.winner_sessions = None
            PreSavepointWinnerSession.winner_graph = None
            PreSavepointWinnerSession.winner_key = None

        handoffs = await _handoffs(base_sessions)
        events = await _events(base_sessions)

    assert candidate_was_pending is False
    assert PreSavepointWinnerSession.lookup_count == 1
    assert len(handoffs) == 1
    assert len(events) == 1
    assert len(broker.events) == 1


@pytest.mark.integration
async def test_postgres_handoff_insert_error_without_winner_propagates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = RecordingBroker()
    monkeypatch.setattr(calls_router, "event_broker", broker)
    async with _handoff_database("handoff-insert-error-no-winner") as base_sessions:
        graph = await _seed_graph(base_sessions)
        key = f"insert-error-no-winner-{uuid4().hex[:8]}"
        sessions = async_sessionmaker(
            base_sessions.kw["bind"],
            class_=FlushHandoffIntegrityWithoutWinnerSession,
            expire_on_commit=False,
            autoflush=False,
        )

        result = await _capture_handoff_attempt(
            sessions,
            call_id=graph.call_a1,
            key=key,
            reason="no winner exists",
            user=graph.original,
        )
        handoffs = await _handoffs(base_sessions)
        events = await _events(base_sessions)

    assert isinstance(result, IntegrityError)
    assert handoffs == []
    assert events == []
    assert broker.events == []


@pytest.mark.integration
async def test_postgres_event_insert_failure_rolls_back_handoff_and_publish(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = RecordingBroker()
    monkeypatch.setattr(calls_router, "event_broker", broker)
    async with _handoff_database("handoff-event-error") as base_sessions:
        graph = await _seed_graph(base_sessions)
        key = f"event-error-{uuid4().hex[:8]}"
        sessions = async_sessionmaker(
            base_sessions.kw["bind"],
            class_=FlushEventIntegritySession,
            expire_on_commit=False,
            autoflush=False,
        )

        result = await _capture_handoff_attempt(
            sessions,
            call_id=graph.call_a1,
            key=key,
            reason="event failure",
            user=graph.original,
        )
        handoffs = await _handoffs(base_sessions)
        events = await _events(base_sessions)

    assert isinstance(result, IntegrityError)
    assert handoffs == []
    assert events == []
    assert broker.events == []


@pytest.mark.integration
async def test_postgres_definitive_precommit_failure_rolls_back_handoff_and_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = RecordingBroker()
    monkeypatch.setattr(calls_router, "event_broker", broker)
    async with _handoff_database("handoff-precommit-failure") as base_sessions:
        graph = await _seed_graph(base_sessions)
        key = f"precommit-failure-{uuid4().hex[:8]}"
        sessions = async_sessionmaker(
            base_sessions.kw["bind"],
            class_=RollbackCommitSession,
            expire_on_commit=False,
            autoflush=False,
        )

        result = await _capture_handoff_attempt(
            sessions,
            call_id=graph.call_a1,
            key=key,
            reason="precommit failure",
            user=graph.original,
        )
        handoffs = await _handoffs(base_sessions)
        events = await _events(base_sessions)

    assert isinstance(result, RuntimeError)
    assert str(result) == "synthetic definitive pre-commit failure"
    assert handoffs == []
    assert events == []
    assert broker.events == []


@pytest.mark.integration
@pytest.mark.parametrize("conflict_kind", ["identical", "mismatched_call"])
async def test_postgres_losing_request_leaves_no_callback_for_later_same_session_commit(
    monkeypatch: pytest.MonkeyPatch,
    conflict_kind: str,
) -> None:
    broker = RecordingBroker()
    monkeypatch.setattr(calls_router, "event_broker", broker)
    async with _barriered_handoff_database("handoff-loser-callback-fence") as sessions:
        graph = await _seed_graph(sessions)
        key = f"loser-callback-fence-{uuid4().hex[:8]}"
        right_call = graph.call_a1 if conflict_kind == "identical" else graph.call_a2

        async with sessions() as left_session, sessions() as right_session:
            barrier = _LookupBarrier(parties=2)
            BarrieredControlPlaneSession.active_barrier = barrier

            async def attempt(
                session: ControlPlaneSession,
                *,
                call_id: str,
                user: User,
            ) -> CallHandoffResponse | HTTPException | BaseException:
                try:
                    response = await handoff_call(
                        call_id,
                        CallHandoffRequest(reason="winner reason", idempotency_key=key),
                        session,
                        user,
                    )
                    await session.commit()
                    return response
                except HTTPException as exc:
                    return exc
                except BaseException as exc:
                    await session.rollback()
                    return exc

            try:
                left_task = asyncio.create_task(
                    attempt(left_session, call_id=graph.call_a1, user=graph.original),
                )
                right_task = asyncio.create_task(
                    attempt(right_session, call_id=right_call, user=graph.other_operator),
                )
                try:
                    left, right = await asyncio.wait_for(
                        asyncio.gather(left_task, right_task),
                        timeout=10,
                    )
                finally:
                    for task in (left_task, right_task):
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(left_task, right_task, return_exceptions=True)
            finally:
                BarrieredControlPlaneSession.active_barrier = None

            if conflict_kind == "identical":
                left_success = _assert_success(left)
                right_success = _assert_success(right)
                assert left_success.handoff_id == right_success.handoff_id
                assert len(broker.events) == 1
                for session in (left_session, right_session):
                    assert getattr(session, "_post_commit_callbacks") == []
                    session.add(
                        Establishment(
                            id=f"est_after_identical_{uuid4().hex[:8]}",
                            name="After identical loser commit",
                        )
                    )
                    await session.commit()
            else:
                if isinstance(left, HTTPException):
                    loser_session = left_session
                    conflict = left
                else:
                    loser_session = right_session
                    conflict = right

                _assert_conflict(conflict)
                assert getattr(loser_session, "_post_commit_callbacks") == []
                assert len(broker.events) == 1
                await loser_session.rollback()

                loser_session.add(
                    Establishment(
                        id=f"est_after_loser_{uuid4().hex[:8]}",
                        name="After loser commit",
                    )
                )
                await loser_session.commit()

    assert len(broker.events) == 1


@pytest.mark.integration
async def test_postgres_broker_outage_commits_without_republish_on_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = RecordingBroker(fail=True)
    monkeypatch.setattr(calls_router, "event_broker", broker)
    async with _handoff_database("handoff-broker-outage") as sessions:
        graph = await _seed_graph(sessions)
        key = f"broker-outage-{uuid4().hex[:8]}"

        created = await _request_handoff(
            sessions,
            call_id=graph.call_a1,
            key=key,
            reason="broker outage",
            user=graph.original,
        )
        replay = await _request_handoff(
            sessions,
            call_id=graph.call_a1,
            key=key,
            reason="broker outage",
            user=graph.other_operator,
        )
        handoffs = await _handoffs(sessions)
        events = await _events(sessions)

    assert replay.handoff_id == created.handoff_id
    assert len(handoffs) == 1
    assert len(events) == 1
    assert len(broker.events) == 1


class BarrieredRollbackFirstCommitSession(BarrieredControlPlaneSession):
    first_commit_should_rollback: ClassVar[bool] = True
    both_handoff_inserts_attempted: ClassVar[asyncio.Event | None] = None

    async def commit(self) -> None:
        if self.first_commit_should_rollback:
            self.__class__.first_commit_should_rollback = False
            assert self.both_handoff_inserts_attempted is not None
            await asyncio.wait_for(self.both_handoff_inserts_attempted.wait(), timeout=5)
            await self.rollback()
            raise RuntimeError("synthetic first inserter rollback")
        await super().commit()


@pytest.mark.integration
async def test_postgres_rolled_back_first_inserter_allows_contender_to_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = RecordingBroker()
    monkeypatch.setattr(calls_router, "event_broker", broker)
    async with _handoff_database("handoff-first-rollback") as base_sessions:
        graph = await _seed_graph(base_sessions)
        engine = base_sessions.kw["bind"]
        sessions = async_sessionmaker(
            engine,
            class_=BarrieredRollbackFirstCommitSession,
            expire_on_commit=False,
            autoflush=False,
        )
        key = f"first-rollback-{uuid4().hex[:8]}"
        BarrieredRollbackFirstCommitSession.first_commit_should_rollback = True
        BarrieredRollbackFirstCommitSession.both_handoff_inserts_attempted = asyncio.Event()
        handoff_insert_attempts = 0

        def count_handoff_insert(
            _connection: object,
            _cursor: object,
            statement: str,
            _parameters: object,
            _context: object,
            _executemany: bool,
        ) -> None:
            nonlocal handoff_insert_attempts
            if statement.startswith("INSERT INTO handoff_requests"):
                handoff_insert_attempts += 1
                if handoff_insert_attempts >= 2:
                    assert (
                        BarrieredRollbackFirstCommitSession.both_handoff_inserts_attempted
                        is not None
                    )
                    BarrieredRollbackFirstCommitSession.both_handoff_inserts_attempted.set()

        event.listen(engine.sync_engine, "before_cursor_execute", count_handoff_insert)

        try:
            results, race_evidence = await _race_handoffs(
                sessions,
                left_call=graph.call_a1,
                left_reason="rolled back first",
                left_user=graph.original,
                right_call=graph.call_a1,
                right_reason="rolled back first",
                right_user=graph.other_operator,
                key=key,
            )
        finally:
            event.remove(engine.sync_engine, "before_cursor_execute", count_handoff_insert)
            BarrieredRollbackFirstCommitSession.both_handoff_inserts_attempted = None
        handoffs = await _handoffs(sessions)
        events = await _events(sessions)

    first, second = results
    assert race_evidence.initial_lookups == 2
    assert race_evidence.connection_pids is not None
    assert len(race_evidence.connection_pids) == 2
    assert race_evidence.handoff_insert_attempts == 2
    assert handoff_insert_attempts == 2
    errors = [result for result in (first, second) if isinstance(result, RuntimeError)]
    successes = [
        _assert_success(result)
        for result in (first, second)
        if isinstance(result, CallHandoffResponse)
    ]
    assert len(errors) == 1
    assert str(errors[0]) == "synthetic first inserter rollback"
    assert len(successes) == 1
    created = successes[0]
    assert [(handoff.id, handoff.call_id) for handoff in handoffs] == [
        (created.handoff_id, graph.call_a1)
    ]
    assert [event.call_id for event in events] == [graph.call_a1]
    assert len(broker.events) == 1


@pytest.mark.integration
async def test_postgres_postcommit_ack_failure_keeps_rows_but_discards_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = RecordingBroker()
    monkeypatch.setattr(calls_router, "event_broker", broker)
    async with _handoff_database("handoff-postcommit-ack") as base_sessions:
        graph = await _seed_graph(base_sessions)
        key = f"postcommit-ack-{uuid4().hex[:8]}"
        failing_sessions = async_sessionmaker(
            base_sessions.kw["bind"],
            class_=CommitThenRaiseBeforeCallbacksSession,
            expire_on_commit=False,
            autoflush=False,
        )

        async with failing_sessions() as failed_session:
            failure: RuntimeError | None = None
            try:
                await handoff_call(
                    graph.call_a1,
                    CallHandoffRequest(
                        reason="committed but not acknowledged",
                        idempotency_key=key,
                    ),
                    failed_session,
                    graph.original,
                )
            except RuntimeError as exc:
                failure = exc

            assert failure is not None
            assert str(failure) == "synthetic post-commit acknowledgement failure"
            assert getattr(failed_session, "_post_commit_callbacks") != []
            await failed_session.rollback()
            assert getattr(failed_session, "_post_commit_callbacks") == []

            assert broker.events == []
            committed = await _handoff_by_key(
                base_sessions,
                establishment_id=graph.tenant_a,
                key=key,
            )
            assert committed is not None
            committed_snapshot = committed.to_dict()
            committed_events = await _events(base_sessions)

            replay = await _request_handoff(
                base_sessions,
                call_id=graph.call_a1,
                key=key,
                reason="committed but not acknowledged",
                user=graph.other_operator,
            )
            after_replay = await _handoff_by_key(
                base_sessions,
                establishment_id=graph.tenant_a,
                key=key,
            )
            assert after_replay is not None
            after_replay_events = await _events(base_sessions)

            assert getattr(failed_session, "_post_commit_callbacks") == []
            failed_session.add(
                Establishment(id=f"est_after_ack_{uuid4().hex[:8]}", name="After ack failure")
            )
            await failed_session.commit()

    assert replay.handoff_id == committed.id
    assert after_replay.to_dict() == committed_snapshot
    assert len(committed_events) == 1
    assert len(after_replay_events) == 1
    assert broker.events == []

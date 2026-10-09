"""An issued ticket must not preserve revoked or expired tenant access."""

import asyncio
import json
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
import pytest_asyncio
from fastapi import HTTPException
from jose import jwt
from sqlalchemy import delete, update

from control_plane.api.routers.users import remove_establishment_user
from control_plane.auth.jwt import create_access_token, decode_access_token
from control_plane.config import settings
from control_plane.db.models.establishment import Establishment
from control_plane.db.models.user import EstablishmentUser, User
from control_plane.events import sse, tickets
from control_plane.events.broker import EventBroker


@pytest_asyncio.fixture
async def authorized_stream(client, db_session, monkeypatch):
    broker = EventBroker()
    monkeypatch.setattr(sse, "event_broker", broker)
    monkeypatch.setattr(sse, "event_stream_tickets", tickets.EventStreamTicketStore())
    monkeypatch.setattr(sse, "AUTH_CHECK_INTERVAL_SECONDS", 0.02, raising=False)
    tenant = Establishment(id="stream_tenant", name="Stream tenant")
    admin = User(
        id="stream_admin", email="stream_admin@example.com", display_name="Admin",
        hashed_password="unused", is_active=True, is_superuser=True,
    )
    member = User(
        id="stream_member", email="stream_member@example.com", display_name="Member",
        hashed_password="unused", is_active=True, default_establishment_id=tenant.id,
    )
    db_session.add_all([tenant, admin, member, EstablishmentUser(
        id="stream_membership", user_id=member.id, establishment_id=tenant.id, role="viewer",
    )])
    await db_session.commit()
    token = create_access_token({"sub": member.id}, expires_delta=timedelta(minutes=1))
    result = await client.post(
        f"/api/v1/events/tickets?establishment_id={tenant.id}",
        headers={"Authorization": f"Bearer {token}"}, json={"channels": ["calls", "agents"]},
    )
    assert result.status_code == 200, result.text
    try:
        yield result.json()["ticket"], tenant, member, admin, broker, token
    finally:
        await broker.stop()


async def _open_stream(fixture):
    ticket, tenant, _, _, _, _ = fixture
    response = await sse.stream_events(ticket=ticket, establishment_id=tenant.id)
    stream = response.body_iterator
    assert await anext(stream) == "event: connected\ndata: {}\n\n"
    return stream


async def _remove_member(db_session, fixture):
    _, tenant, member, admin, _, _ = fixture
    await remove_establishment_user(tenant.id, member.id, db_session, admin)
    await db_session.commit()


async def test_stream_stops_before_delivering_queued_event_after_membership_removal(
    authorized_stream, db_session,
):
    stream = await _open_stream(authorized_stream)
    _, tenant, _, _, broker, _ = authorized_stream
    try:
        await broker.publish(tenant.id, "calls", "call.updated", {"private": "queued"})
        await _remove_member(db_session, authorized_stream)
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(anext(stream), timeout=1)
    finally:
        await stream.aclose()
    assert broker.get_subscriber_count() == 0


async def test_revocation_while_idle_closes_stream_without_waiting_for_an_event(
    authorized_stream, db_session,
):
    stream = await _open_stream(authorized_stream)
    waiting = asyncio.create_task(anext(stream))
    try:
        await _remove_member(db_session, authorized_stream)
        done, _ = await asyncio.wait({waiting}, timeout=0.5)
        assert waiting in done, "revocation must terminate without test-driven cancellation"
        with pytest.raises(StopAsyncIteration):
            waiting.result()
    finally:
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)
        await stream.aclose()
    assert authorized_stream[4].get_subscriber_count() == 0


@pytest.mark.parametrize("change", ["membership", "disabled", "deleted"])
async def test_ticket_admission_rechecks_current_user_and_membership(
    authorized_stream, db_session, change,
):
    ticket, tenant, member, _, broker, _ = authorized_stream
    if change == "membership":
        await _remove_member(db_session, authorized_stream)
    elif change == "disabled":
        await db_session.execute(update(User).where(User.id == member.id).values(is_active=False))
    else:
        await db_session.execute(delete(User).where(User.id == member.id))
    await db_session.commit()
    with pytest.raises(HTTPException) as error:
        await sse.stream_events(ticket=ticket, establishment_id=tenant.id)
    assert error.value.status_code == 403
    assert broker.get_subscriber_count() == 0


async def test_open_stream_rechecks_disabled_user_before_delivery(authorized_stream, db_session):
    stream = await _open_stream(authorized_stream)
    _, tenant, member, _, broker, _ = authorized_stream
    try:
        await db_session.execute(update(User).where(User.id == member.id).values(is_active=False))
        await db_session.commit()
        await broker.publish(tenant.id, "agents", "agent.updated", {"private": True})
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(anext(stream), timeout=1)
    finally:
        await stream.aclose()
    assert broker.get_subscriber_count() == 0


async def test_stream_carries_original_jwt_expiration_and_stops_when_it_expires(
    authorized_stream, monkeypatch,
):
    stream = await _open_stream(authorized_stream)
    _, tenant, _, _, broker, token = authorized_stream
    payload = decode_access_token(token)
    assert payload is not None

    class ExpiredClock:
        @classmethod
        def now(cls, tz):
            return datetime.fromtimestamp(payload["exp"] + 1, UTC)

    monkeypatch.setattr(sse, "datetime", ExpiredClock, raising=False)
    try:
        await broker.publish(tenant.id, "calls", "call.updated", {"private": True})
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(anext(stream), timeout=1)
    finally:
        await stream.aclose()
    assert broker.get_subscriber_count() == 0


async def test_database_failure_closes_open_stream_without_disclosing_queued_event(
    authorized_stream, monkeypatch,
):
    stream = await _open_stream(authorized_stream)
    _, tenant, _, _, broker, _ = authorized_stream

    def broken_factory():
        raise RuntimeError("synthetic database failure")

    monkeypatch.setattr(sse, "get_session_factory", broken_factory, raising=False)
    try:
        await broker.publish(tenant.id, "calls", "call.updated", {"private": True})
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(anext(stream), timeout=1)
    finally:
        await stream.aclose()
    assert broker.get_subscriber_count() == 0


async def test_revocation_is_rechecked_between_admission_and_first_iteration(
    authorized_stream, db_session,
):
    ticket, tenant, _, _, broker, _ = authorized_stream
    response = await sse.stream_events(ticket=ticket, establishment_id=tenant.id)
    await _remove_member(db_session, authorized_stream)
    stream = response.body_iterator
    try:
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(anext(stream), timeout=1)
    finally:
        await stream.aclose()
    assert broker.get_subscriber_count() == 0


async def test_idle_expiration_closes_without_event_or_test_cancellation(
    authorized_stream, monkeypatch,
):
    stream = await _open_stream(authorized_stream)
    token = authorized_stream[5]
    payload = decode_access_token(token)
    assert payload is not None

    class ExpiredClock:
        @classmethod
        def now(cls, tz):
            return datetime.fromtimestamp(payload["exp"] + 1, UTC)

    monkeypatch.setattr(sse, "datetime", ExpiredClock)
    waiting = asyncio.create_task(anext(stream))
    try:
        done, _ = await asyncio.wait({waiting}, timeout=0.5)
        assert waiting in done
        with pytest.raises(StopAsyncIteration):
            waiting.result()
    finally:
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)
        await stream.aclose()
    assert authorized_stream[4].get_subscriber_count() == 0


async def test_database_timeout_fails_admission_closed_and_releases_session(
    authorized_stream, monkeypatch,
):
    closed = asyncio.Event()

    async def stalled_query(statement):
        await asyncio.Event().wait()

    @asynccontextmanager
    async def stalled_session():
        try:
            yield SimpleNamespace(scalar=stalled_query)
        finally:
            closed.set()

    monkeypatch.setattr(sse, "get_session_factory", lambda: stalled_session)
    monkeypatch.setattr(sse, "AUTH_CHECK_TIMEOUT_SECONDS", 0.02)
    with pytest.raises(HTTPException) as error:
        await asyncio.wait_for(sse.stream_events(
            ticket=authorized_stream[0], establishment_id=authorized_stream[1].id,
        ), timeout=1)
    assert error.value.status_code == 503
    assert closed.is_set()
    assert authorized_stream[4].get_subscriber_count() == 0


async def test_real_authorized_checks_preserve_channel_burst_fifo(authorized_stream):
    stream = await _open_stream(authorized_stream)
    _, tenant, _, _, broker, _ = authorized_stream
    try:
        for sequence in range(30):
            await broker.publish(tenant.id, "calls", "call.updated", {"sequence": sequence})

        async def collect():
            return [await anext(stream) for _ in range(30)]

        events = await asyncio.wait_for(collect(), timeout=2)
        assert [json.loads(event.split("data: ")[1])["data"]["sequence"] for event in events] == list(range(30))
    finally:
        await stream.aclose()
    assert broker.get_subscriber_count() == 0


async def test_ticket_requires_an_expiring_access_token(authorized_stream, client):
    _, tenant, member, _, _, _ = authorized_stream
    token = jwt.encode(
        {"sub": member.id, "type": "access"},
        settings.jwt_secret_key.get_secret_value(), algorithm=settings.jwt_algorithm,
    )
    result = await client.post(
        f"/api/v1/events/tickets?establishment_id={tenant.id}",
        headers={"Authorization": f"Bearer {token}"}, json={"channels": ["calls"]},
    )
    assert result.status_code == 401


async def test_ticket_keeps_verified_jwt_exp_not_a_renewed_login_lifetime(authorized_stream):
    ticket, _, _, _, _, token = authorized_stream
    payload = decode_access_token(token)
    assert payload is not None
    stored = sse.event_stream_tickets.consume(ticket=ticket)
    assert stored.access_expires_at == datetime.fromtimestamp(payload["exp"], UTC)


async def test_authorization_sessions_are_not_held_between_event_yields(
    authorized_stream, monkeypatch,
):
    factory = sse.get_session_factory()
    sessions = []
    active_sessions = set()

    @asynccontextmanager
    async def tracked_session():
        async with factory() as session:
            sessions.append(session)
            active_sessions.add(session)
            try:
                yield session
            finally:
                active_sessions.remove(session)

    monkeypatch.setattr(sse, "get_session_factory", lambda: tracked_session)
    stream = await _open_stream(authorized_stream)
    _, tenant, _, _, broker, _ = authorized_stream
    try:
        assert not active_sessions
        for sequence in range(2):
            await broker.publish(tenant.id, "calls", "call.updated", {"sequence": sequence})
            await anext(stream)
            assert not active_sessions
        assert len(sessions) == len(set(sessions)) == 4  # admission, iteration, two events
    finally:
        await stream.aclose()

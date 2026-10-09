"""SSE ticket authentication tests."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException
from httpx import AsyncClient

from control_plane.auth.deps import get_current_user_establishment
from control_plane.db.models.establishment import Establishment
from control_plane.db.models.user import EstablishmentUser, User
from control_plane.events.sse import (
    EventStreamTicketRequest,
    create_event_stream_ticket,
    get_stream_access_deadline,
    stream_events,
)
from control_plane.events.tickets import EventStreamTicketStore


def _deadline():
    return datetime.now(UTC) + timedelta(minutes=5)


async def _seed_member(session, establishment_id):
    user = User(id="user_1", email="sse@example.com", display_name="SSE", hashed_password="unused")
    session.add_all([
        Establishment(id=establishment_id, name="SSE"), user,
        EstablishmentUser(id="membership_1", establishment_id=establishment_id, user_id=user.id),
    ])
    await session.commit()
    return user


def test_ticket_store_consumes_ticket_once() -> None:
    store = EventStreamTicketStore(ttl_seconds=30)
    establishment_id = str(uuid4())
    issued = store.issue(
        establishment_id=establishment_id,
        user_id="user_1",
        channels=["calls", "calls"],
        access_expires_at=_deadline(),
    )

    consumed = store.consume(ticket=issued.ticket, establishment_id=establishment_id)

    assert consumed.establishment_id == establishment_id
    assert consumed.channels == ("calls",)

    with pytest.raises(KeyError):
        store.consume(ticket=issued.ticket, establishment_id=establishment_id)


def test_all_channel_subsumes_specific_channels_without_duplicate_delivery() -> None:
    store = EventStreamTicketStore()
    issued = store.issue(
        establishment_id="tenant_1",
        user_id="user_1",
        channels=["calls", "all", "agents"],
        access_expires_at=_deadline(),
    )
    assert store.consume(ticket=issued.ticket).channels == ("all",)


def test_all_channel_does_not_hide_unsupported_channels() -> None:
    store = EventStreamTicketStore()
    with pytest.raises(ValueError, match="unsupported SSE channel"):
        store.issue(
            establishment_id="tenant_1", user_id="user_1", channels=["all", "billing"],
            access_expires_at=_deadline(),
        )


def test_ticket_store_rejects_expired_ticket() -> None:
    store = EventStreamTicketStore(ttl_seconds=0)
    issued = store.issue(
        establishment_id=str(uuid4()),
        user_id="user_1",
        channels=["all"],
        access_expires_at=_deadline(),
    )

    with pytest.raises(KeyError):
        store.consume(ticket=issued.ticket)


def test_ticket_store_rejects_establishment_mismatch() -> None:
    store = EventStreamTicketStore(ttl_seconds=30)
    issued = store.issue(
        establishment_id=str(uuid4()),
        user_id="user_1",
        channels=["dashboard"],
        access_expires_at=_deadline(),
    )

    with pytest.raises(PermissionError):
        store.consume(ticket=issued.ticket, establishment_id=str(uuid4()))


def test_ticket_store_rejects_unsupported_channel() -> None:
    store = EventStreamTicketStore(ttl_seconds=30)

    with pytest.raises(ValueError):
        store.issue(
            establishment_id=str(uuid4()),
            user_id="user_1",
            channels=["billing"],
            access_expires_at=_deadline(),
        )


@pytest.mark.asyncio
async def test_ticket_endpoint_requires_bearer(client: AsyncClient) -> None:
    response = await client.post("/api/v1/events/tickets", json={"channels": ["calls"]})

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_ticket_endpoint_rejects_unsupported_channel(
    client: AsyncClient,
    test_app,
) -> None:
    async def current_user_establishment():
        return SimpleNamespace(id="user_1"), str(uuid4())

    test_app.dependency_overrides[get_current_user_establishment] = current_user_establishment
    test_app.dependency_overrides[get_stream_access_deadline] = _deadline

    response = await client.post("/api/v1/events/tickets", json={"channels": ["billing"]})

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_stream_consumes_ticket_once(db_session) -> None:
    establishment_id = str(uuid4())
    user = await _seed_member(db_session, establishment_id)
    issued = await create_event_stream_ticket(
        EventStreamTicketRequest(channels=["calls"]),
        (user, establishment_id),
        _deadline(),
    )

    response = await stream_events(ticket=issued.ticket, establishment_id=establishment_id)
    assert response.status_code == 200

    with pytest.raises(HTTPException) as exc_info:
        await stream_events(ticket=issued.ticket, establishment_id=establishment_id)

    assert exc_info.value.status_code == 401


@pytest.mark.asyncio
async def test_stream_rejects_ticket_establishment_mismatch() -> None:
    issued = await create_event_stream_ticket(
        EventStreamTicketRequest(channels=["calls"]),
        (SimpleNamespace(id="user_1"), str(uuid4())),
        _deadline(),
    )

    with pytest.raises(HTTPException) as exc_info:
        await stream_events(ticket=issued.ticket, establishment_id=str(uuid4()))

    assert exc_info.value.status_code == 403


def test_ticket_lifetime_is_bounded_by_original_access_expiration():
    store = EventStreamTicketStore(ttl_seconds=30)
    deadline = datetime.now(UTC) + timedelta(seconds=5)
    issued = store.issue(
        establishment_id="tenant_1", user_id="user_1", channels=["calls"],
        access_expires_at=deadline,
    )
    consumed = store.consume(ticket=issued.ticket)
    assert issued.expires_at == consumed.expires_at == consumed.access_expires_at == deadline


def test_store_rejects_expired_access_and_naive_deadlines():
    store = EventStreamTicketStore()
    for deadline, exception in [
        (datetime.now(UTC) - timedelta(seconds=1), PermissionError),
        (datetime.now(), ValueError),
    ]:
        with pytest.raises(exception):
            store.issue(
                establishment_id="tenant_1", user_id="user_1", channels=["calls"],
                access_expires_at=deadline,
            )

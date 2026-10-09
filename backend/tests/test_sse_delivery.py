"""SSE delivery should await work, not rate-limit bursts through polling."""

import asyncio
import json
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from starlette.requests import ClientDisconnect

from control_plane.events import sse
from control_plane.events.broker import EventBroker
from control_plane.events.tickets import EventStreamTicket, EventStreamTicketStore


@pytest.fixture(autouse=True)
def authorized_delivery_only(monkeypatch):
    # These isolate delivery semantics; test_sse_authorization uses real DB checks.
    monkeypatch.setattr(sse, "_stream_access_allowed", AsyncMock(return_value=True))


def _ticket(tenant, channels):
    deadline = datetime.now(UTC) + timedelta(minutes=1)
    return EventStreamTicket("test-hash", tenant, "user", channels, deadline, deadline)


async def test_sse_delivers_burst_without_polling_delay_and_cleans_up(monkeypatch):
    broker = EventBroker()
    monkeypatch.setattr(sse, "event_broker", broker)
    stream = sse.event_generator(_ticket("tenant-burst", ("calls",)))
    assert await anext(stream) == "event: connected\ndata: {}\n\n"
    try:
        for sequence in range(30):
            await broker.publish("tenant-burst", "calls", "call.updated", {"sequence": sequence})

        async def collect():
            return [await anext(stream) for _ in range(30)]

        events = await asyncio.wait_for(collect(), timeout=1)
        assert [json.loads(event.split("data: ")[1])["data"]["sequence"] for event in events] == list(range(30))
    finally:
        await stream.aclose()
    assert broker.get_subscriber_count() == 0


async def test_cancelling_idle_sse_releases_subscriptions(monkeypatch):
    broker = EventBroker()
    monkeypatch.setattr(sse, "event_broker", broker)
    stream = sse.event_generator(_ticket("tenant-idle", ("calls", "agents")))
    await anext(stream)
    waiting = asyncio.create_task(anext(stream))
    await asyncio.sleep(0)
    waiting.cancel()
    await asyncio.gather(waiting, return_exceptions=True)
    await stream.aclose()
    assert broker.get_subscriber_count() == 0


async def test_idle_sse_still_emits_heartbeats(monkeypatch):
    broker = EventBroker()
    monkeypatch.setattr(sse, "event_broker", broker)
    monkeypatch.setattr(sse, "HEARTBEAT_INTERVAL_SECONDS", 0.02)
    stream = sse.event_generator(_ticket("tenant-heartbeat", ("calls",)))
    await anext(stream)
    try:
        assert await asyncio.wait_for(anext(stream), timeout=1) == "event: heartbeat\ndata: {}\n\n"
    finally:
        await stream.aclose()
    assert broker.get_subscriber_count() == 0


@pytest.mark.parametrize("disconnect_during_send", [False, True])
async def test_asgi_disconnect_releases_stream_resources(monkeypatch, disconnect_during_send):
    broker = EventBroker()
    store = EventStreamTicketStore()
    monkeypatch.setattr(sse, "event_broker", broker)
    monkeypatch.setattr(sse, "event_stream_tickets", store)
    issued = store.issue(
        establishment_id="tenant-asgi", user_id="user", channels=["calls", "agents"],
        access_expires_at=datetime.now(UTC) + timedelta(minutes=1),
    )
    response = await sse.stream_events(ticket=issued.ticket, establishment_id=None)
    connected = asyncio.Event()
    reads = []
    original_wait = asyncio.wait

    async def capture_wait(tasks, **kwargs):
        reads.extend(tasks)
        return await original_wait(tasks, **kwargs)

    monkeypatch.setattr(sse.asyncio, "wait", capture_wait)

    async def send(message):
        if message["type"] == "http.response.body":
            assert message["body"] == b"event: connected\ndata: {}\n\n"
            connected.set()
            if disconnect_during_send:
                await asyncio.Event().wait()

    async def receive():
        await connected.wait()
        if not disconnect_during_send:
            # Let the response enter its idle queue wait before disconnecting.
            while not reads:
                await asyncio.sleep(0)
        return {"type": "http.disconnect"}

    await asyncio.wait_for(
        response({"type": "http", "asgi": {"spec_version": "2.3"}}, receive, send),
        timeout=1,
    )
    assert broker.get_subscriber_count() == 0
    assert all(task.done() for task in reads)
    assert await anext(response.body_iterator, None) is None


async def test_asgi_send_failure_closes_suspended_generator(monkeypatch):
    broker = EventBroker()
    store = EventStreamTicketStore()
    monkeypatch.setattr(sse, "event_broker", broker)
    monkeypatch.setattr(sse, "event_stream_tickets", store)
    issued = store.issue(
        establishment_id="tenant-send", user_id="user", channels=["calls"],
        access_expires_at=datetime.now(UTC) + timedelta(minutes=1),
    )
    response = await sse.stream_events(ticket=issued.ticket, establishment_id=None)

    async def send(message):
        if message["type"] == "http.response.body":
            raise OSError("client connection closed")

    async def receive():
        raise AssertionError("ASGI 2.4 uses send errors for disconnect")

    with pytest.raises(ClientDisconnect):
        await response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)
    assert broker.get_subscriber_count() == 0
    assert await anext(response.body_iterator, None) is None

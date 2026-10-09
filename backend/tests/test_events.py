"""Tests for event broker."""

from __future__ import annotations

import asyncio
import logging
from uuid import uuid4

import pytest

from control_plane.events import broker as broker_module
from control_plane.events.broker import EventBroker
from tests.redis_integration import RUN_REDIS_INTEGRATION, redis_container


class ReadyFakePubSub:
    async def __aenter__(self) -> ReadyFakePubSub:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def psubscribe(self, _pattern: str) -> None:
        return None

    async def listen(self):
        yield {"type": "psubscribe"}
        await asyncio.Event().wait()


class ReadyFakeRedis:
    def __init__(self) -> None:
        self.closed = False

    async def ping(self) -> None:
        return None

    def pubsub(self) -> ReadyFakePubSub:
        return ReadyFakePubSub()

    async def aclose(self) -> None:
        self.closed = True


class HangingPingRedis:
    def __init__(self) -> None:
        self.closed = False
        self.ping_started = asyncio.Event()

    async def ping(self) -> None:
        self.ping_started.set()
        await asyncio.Event().wait()

    async def aclose(self) -> None:
        self.closed = True


class TestEventBroker:
    """Test event broker functionality."""

    @pytest.fixture
    def broker(self):
        """Create a fresh event broker."""
        return EventBroker()

    @pytest.fixture
    def establishment_id(self):
        """Generate establishment ID."""
        return uuid4()

    @pytest.mark.asyncio
    async def test_subscribe_and_receive(self, broker, establishment_id):
        """Test subscribing and receiving events."""
        queue = await broker.subscribe(establishment_id, "calls")

        # Publish event
        count = await broker.publish(
            establishment_id,
            "calls",
            "call.started",
            {"call_id": "123"},
        )

        assert count == 1

        # Check queue
        event = queue.get_nowait()
        assert event["type"] == "call.started"
        assert event["data"]["call_id"] == "123"

    @pytest.mark.asyncio
    async def test_unsubscribe(self, broker, establishment_id):
        """Test unsubscribing from events."""
        queue = await broker.subscribe(establishment_id, "calls")
        await broker.unsubscribe(establishment_id, "calls", queue)

        # Publish should not reach anyone
        count = await broker.publish(
            establishment_id,
            "calls",
            "call.started",
            {},
        )

        assert count == 0

    @pytest.mark.asyncio
    async def test_multiple_subscribers(self, broker, establishment_id):
        """Test multiple subscribers receive events."""
        queue1 = await broker.subscribe(establishment_id, "calls")
        queue2 = await broker.subscribe(establishment_id, "calls")

        count = await broker.publish(
            establishment_id,
            "calls",
            "call.started",
            {},
        )

        assert count == 2
        assert not queue1.empty()
        assert not queue2.empty()

    @pytest.mark.asyncio
    async def test_channel_isolation(self, broker, establishment_id):
        """Test events are isolated by channel."""
        calls_queue = await broker.subscribe(establishment_id, "calls")
        dashboard_queue = await broker.subscribe(establishment_id, "dashboard")

        await broker.publish(
            establishment_id,
            "calls",
            "call.started",
            {},
        )

        assert not calls_queue.empty()
        assert dashboard_queue.empty()

    @pytest.mark.asyncio
    async def test_establishment_isolation(self, broker):
        """Test events are isolated by establishment."""
        est1 = uuid4()
        est2 = uuid4()

        queue1 = await broker.subscribe(est1, "calls")
        queue2 = await broker.subscribe(est2, "calls")

        await broker.publish(est1, "calls", "call.started", {})

        assert not queue1.empty()
        assert queue2.empty()

    @pytest.mark.asyncio
    async def test_all_channel_receives_everything(self, broker, establishment_id):
        """Test 'all' channel receives all events."""
        all_queue = await broker.subscribe(establishment_id, "all")
        calls_queue = await broker.subscribe(establishment_id, "calls")

        await broker.publish(
            establishment_id,
            "calls",
            "call.started",
            {},
        )

        # Both should receive the event
        assert not all_queue.empty()
        assert not calls_queue.empty()

    @pytest.mark.asyncio
    async def test_subscriber_count(self, broker, establishment_id):
        """Test subscriber counting."""
        assert broker.get_subscriber_count(establishment_id, "calls") == 0

        queue = await broker.subscribe(establishment_id, "calls")
        assert broker.get_subscriber_count(establishment_id, "calls") == 1

        await broker.unsubscribe(establishment_id, "calls", queue)
        assert broker.get_subscriber_count(establishment_id, "calls") == 0

    @pytest.mark.asyncio
    async def test_redis_start_configures_bounded_socket_timeouts(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake_clients = [ReadyFakeRedis(), ReadyFakeRedis()]
        captured_kwargs: list[dict[str, object]] = []

        def from_url(_url: str, **kwargs: object) -> ReadyFakeRedis:
            captured_kwargs.append(kwargs)
            return fake_clients[len(captured_kwargs) - 1]

        monkeypatch.setattr(broker_module.Redis, "from_url", staticmethod(from_url))
        broker = EventBroker("redis://redis:6379/0")

        await broker.start()
        await broker.stop()

        assert len(captured_kwargs) == 2
        command_kwargs, listener_kwargs = captured_kwargs
        assert command_kwargs["socket_connect_timeout"] == 2.0
        assert command_kwargs["socket_timeout"] == 2.0
        assert command_kwargs["health_check_interval"] == 30
        assert command_kwargs["retry_on_timeout"] is False
        assert listener_kwargs["socket_connect_timeout"] == 2.0
        assert listener_kwargs["socket_timeout"] is None
        assert listener_kwargs["health_check_interval"] == 30
        assert listener_kwargs["retry_on_timeout"] is False
        assert all(client.closed for client in fake_clients)

    @pytest.mark.asyncio
    async def test_redis_start_cancellation_closes_owned_client(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake_redis = HangingPingRedis()

        def from_url(_url: str, **_kwargs: object) -> HangingPingRedis:
            return fake_redis

        monkeypatch.setattr(broker_module.Redis, "from_url", staticmethod(from_url))
        broker = EventBroker("redis://redis:6379/0")
        task = asyncio.create_task(broker.start())

        await asyncio.wait_for(fake_redis.ping_started.wait(), timeout=1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert fake_redis.closed
        assert await broker.readiness_issues() == ["Redis event broker is not started"]


@pytest.mark.integration
@pytest.mark.skipif(
    not RUN_REDIS_INTEGRATION,
    reason="set RUN_REDIS_BROKER_INTEGRATION=1 to run Redis broker integration tests",
)
@pytest.mark.asyncio
async def test_redis_broker_shares_events_between_independent_instances() -> None:
    with redis_container(name_prefix="voice-agent-v5-redis-broker") as redis_url:
        publisher = EventBroker(redis_url=redis_url)
        subscriber = EventBroker(redis_url=redis_url)
        try:
            tenant_queue = await subscriber.subscribe("tenant-a", "calls")
            all_queue = await subscriber.subscribe("tenant-a", "all")
            wrong_tenant_queue = await subscriber.subscribe("tenant-b", "calls")
            wrong_channel_queue = await subscriber.subscribe("tenant-a", "dashboard")

            await publisher.publish(
                "tenant-a",
                "calls",
                "call.handoff.fallback.succeeded",
                {"call_id": "call_a"},
            )

            event = await asyncio.wait_for(tenant_queue.get(), timeout=2)
            all_event = await asyncio.wait_for(all_queue.get(), timeout=2)
            assert event["type"] == "call.handoff.fallback.succeeded"
            assert event["data"] == {"call_id": "call_a"}
            assert all_event == event
            assert wrong_tenant_queue.empty()
            assert wrong_channel_queue.empty()
        finally:
            await publisher.stop()
            await subscriber.stop()


@pytest.mark.integration
@pytest.mark.skipif(
    not RUN_REDIS_INTEGRATION,
    reason="set RUN_REDIS_BROKER_INTEGRATION=1 to run Redis broker integration tests",
)
@pytest.mark.asyncio
async def test_redis_broker_concurrent_first_subscribes_receive_first_event() -> None:
    with redis_container(name_prefix="voice-agent-v5-redis-broker") as redis_url:
        publisher = EventBroker(redis_url=redis_url)
        subscriber = EventBroker(redis_url=redis_url)
        try:
            queues = await asyncio.gather(
                subscriber.subscribe("tenant-concurrent", "calls"),
                subscriber.subscribe("tenant-concurrent", "calls"),
            )

            await publisher.publish(
                "tenant-concurrent",
                "calls",
                "call.started",
                {"call_id": "first"},
            )

            events = [await asyncio.wait_for(queue.get(), timeout=2) for queue in queues]
            assert [event["data"]["call_id"] for event in events] == ["first", "first"]
        finally:
            await publisher.stop()
            await subscriber.stop()


@pytest.mark.integration
@pytest.mark.skipif(
    not RUN_REDIS_INTEGRATION,
    reason="set RUN_REDIS_BROKER_INTEGRATION=1 to run Redis broker integration tests",
)
@pytest.mark.asyncio
async def test_redis_broker_idle_subscription_keeps_listener_for_later_event(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with redis_container(name_prefix="voice-agent-v5-redis-broker") as redis_url:
        publisher = EventBroker(redis_url=redis_url)
        subscriber = EventBroker(redis_url=redis_url)
        try:
            with caplog.at_level(logging.WARNING):
                queue = await subscriber.subscribe("tenant-idle", "calls")
                await asyncio.sleep(3.2)
                await publisher.publish(
                    "tenant-idle",
                    "calls",
                    "call.started",
                    {"call_id": "after-idle"},
                )

            event = await asyncio.wait_for(queue.get(), timeout=2)
            assert event["data"]["call_id"] == "after-idle"
            assert "Redis event listener error" not in caplog.text
        finally:
            await publisher.stop()
            await subscriber.stop()


@pytest.mark.integration
@pytest.mark.skipif(
    not RUN_REDIS_INTEGRATION,
    reason="set RUN_REDIS_BROKER_INTEGRATION=1 to run Redis broker integration tests",
)
@pytest.mark.asyncio
async def test_redis_publish_outage_logs_without_payload_or_secret(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with redis_container(name_prefix="voice-agent-v5-redis-broker") as redis_url:
        broker = EventBroker(redis_url=redis_url)
        await broker.start()
        await broker.stop()

        broker = EventBroker(redis_url="redis://:top-secret@127.0.0.1:1/0")
        with caplog.at_level(logging.WARNING):
            with pytest.raises(Exception):
                await broker.publish(
                    "tenant-a",
                    "calls",
                    "call.secret",
                    {"token": "do-not-log"},
                )

    assert "Redis event publish failed" in caplog.text
    assert "top-secret" not in caplog.text
    assert "do-not-log" not in caplog.text

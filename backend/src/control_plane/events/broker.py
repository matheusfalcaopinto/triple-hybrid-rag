"""Event broker for real-time event distribution."""

import asyncio
import contextlib
import inspect
import json
import logging
from collections import defaultdict
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from redis.asyncio import Redis

from control_plane.config import settings
from control_plane.observability.metrics import metrics

logger = logging.getLogger(__name__)

_REDIS_CHANNEL_PREFIX = "control-plane:events"
_REDIS_SOCKET_TIMEOUT_SECONDS = 2.0
_REDIS_SOCKET_CONNECT_TIMEOUT_SECONDS = 2.0
_REDIS_HEALTH_CHECK_INTERVAL_SECONDS = 30


async def _ensure_redis_ping(redis: Redis) -> None:
    """Ping Redis across redis-py versions with sync-or-async stub signatures."""
    result = redis.ping()
    if inspect.isawaitable(result):
        await result


class EventBroker:
    """Event broker for real-time updates.

    The default constructor keeps unit/dev behavior in memory. Passing a Redis
    URL enables cross-process pub/sub for staging deployments where the worker
    and API run in separate containers.
    """

    def __init__(self, redis_url: str | None = None, *, queue_size: int = 100) -> None:
        # Mapping of (establishment_id, channel) -> set of queues
        self._subscriptions: dict[tuple[str, str], set[asyncio.Queue[dict[str, Any]]]] = (
            defaultdict(set)
        )
        # Lock for thread-safe subscription management
        self._lock = asyncio.Lock()
        self._start_lock = asyncio.Lock()
        self._queue_size = queue_size
        self._redis_url = redis_url
        self._redis: Redis | None = None
        self._listener_redis: Redis | None = None
        self._listener_task: asyncio.Task[None] | None = None
        self._listener_ready: asyncio.Event | None = None
        self._instance_id = uuid4().hex

    @property
    def is_shared(self) -> bool:
        """Return whether this broker uses shared Redis pub/sub."""
        return bool(self._redis_url)

    async def start(self) -> None:
        """Start shared broker resources when Redis is configured."""
        if not self._redis_url:
            return
        async with self._start_lock:
            if self._listener_task is not None and not self._listener_task.done():
                return
            if self._listener_task is not None and self._listener_task.done():
                self._listener_task = None

            try:
                self._redis = Redis.from_url(
                    self._redis_url,
                    decode_responses=True,
                    socket_connect_timeout=_REDIS_SOCKET_CONNECT_TIMEOUT_SECONDS,
                    socket_timeout=_REDIS_SOCKET_TIMEOUT_SECONDS,
                    health_check_interval=_REDIS_HEALTH_CHECK_INTERVAL_SECONDS,
                    retry_on_timeout=False,
                )
                await _ensure_redis_ping(self._redis)
                self._listener_redis = Redis.from_url(
                    self._redis_url,
                    decode_responses=True,
                    socket_connect_timeout=_REDIS_SOCKET_CONNECT_TIMEOUT_SECONDS,
                    socket_timeout=None,
                    health_check_interval=_REDIS_HEALTH_CHECK_INTERVAL_SECONDS,
                    retry_on_timeout=False,
                )
                self._listener_ready = asyncio.Event()
                self._listener_task = asyncio.create_task(
                    self._redis_listener_loop(),
                    name="control-plane-event-broker-redis-listener",
                )
                await asyncio.wait_for(self._listener_ready.wait(), timeout=5)
            except asyncio.CancelledError:
                await self.stop()
                raise
            except Exception:
                await self.stop()
                raise

    async def stop(self) -> None:
        """Stop shared broker resources and clear local subscriptions."""
        task = self._listener_task
        self._listener_task = None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        if self._redis is not None:
            await self._redis.aclose()
            self._redis = None
        if self._listener_redis is not None:
            await self._listener_redis.aclose()
            self._listener_redis = None
        async with self._lock:
            channels = {channel for _, channel in self._subscriptions}
            self._subscriptions.clear()
            for channel in channels:
                metrics.set_sse_subscribers(channel, 0)

    async def readiness_issues(self) -> list[str]:
        """Return readiness issues for the configured shared broker."""
        if not self._redis_url:
            return []
        if self._listener_task is None:
            return ["Redis event broker is not started"]
        if self._listener_task.done():
            return ["Redis event broker listener is not running"]
        if self._redis is None:
            return ["Redis event broker is not initialized"]
        try:
            await _ensure_redis_ping(self._redis)
        except Exception as exc:
            return [f"Redis event broker check failed: {type(exc).__name__}"]
        return []

    async def subscribe(
        self,
        establishment_id: UUID | str,
        channel: str,
    ) -> asyncio.Queue[dict[str, Any]]:
        """Subscribe to events for a channel.

        Args:
            establishment_id: The establishment to subscribe to
            channel: Event channel (e.g., "calls", "dashboard", "agents")

        Returns:
            Queue that will receive events
        """
        await self.start()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=self._queue_size)

        async with self._lock:
            key = (_establishment_key(establishment_id), channel)
            self._subscriptions[key].add(queue)
            logger.debug(f"New subscription for {key}, total: {len(self._subscriptions[key])}")
            metrics.set_sse_subscribers(
                channel,
                self._subscriber_count_for_channel_locked(channel),
            )

        return queue

    async def unsubscribe(
        self,
        establishment_id: UUID | str,
        channel: str,
        queue: asyncio.Queue[dict[str, Any]],
    ) -> None:
        """Unsubscribe from events.

        Args:
            establishment_id: The establishment
            channel: Event channel
            queue: The queue to remove
        """
        async with self._lock:
            key = (_establishment_key(establishment_id), channel)
            self._subscriptions[key].discard(queue)

            # Clean up empty sets
            if not self._subscriptions[key]:
                del self._subscriptions[key]

            metrics.set_sse_subscribers(
                channel,
                self._subscriber_count_for_channel_locked(channel),
            )

            logger.debug(f"Removed subscription for {key}")

    async def publish(
        self,
        establishment_id: UUID | str,
        channel: str,
        event_type: str,
        data: dict[str, Any],
    ) -> int:
        """Publish an event to all subscribers.

        Args:
            establishment_id: Target establishment
            channel: Event channel
            event_type: Type of event (e.g., "call.started")
            data: Event payload

        Returns:
            Number of subscribers notified
        """
        event = {
            "type": event_type,
            "data": data,
            "timestamp": datetime.now(UTC).isoformat(),
        }
        if self._redis_url:
            return await self._publish_redis(
                _establishment_key(establishment_id),
                channel,
                event,
            )

        return await self._publish_local(_establishment_key(establishment_id), channel, event)

    async def _publish_local(
        self,
        establishment_key: str,
        channel: str,
        event: dict[str, Any],
    ) -> int:
        async with self._lock:
            key = (establishment_key, channel)
            subscribers = self._subscriptions.get(key, set())

            # Also publish to "all" channel for this establishment
            all_key = (establishment_key, "all")
            all_subscribers = self._subscriptions.get(all_key, set())

            combined = subscribers | all_subscribers

        count = 0
        for queue in combined:
            try:
                queue.put_nowait(event)
                count += 1
            except asyncio.QueueFull:
                # Skip slow consumers
                metrics.record_sse_drop(channel)
                logger.warning("Event queue full, dropping event")

        if count > 0:
            logger.debug("Published event to %s local subscribers on channel %s", count, channel)

        return count

    async def _publish_redis(
        self,
        establishment_key: str,
        channel: str,
        event: dict[str, Any],
    ) -> int:
        try:
            await self.start()
            if self._redis is None:
                raise RuntimeError("Redis event broker is not initialized")
            message = {
                "source": self._instance_id,
                "establishment_id": establishment_key,
                "channel": channel,
                "event": event,
            }
            redis_channel = _redis_channel(establishment_key, channel)
            return int(await self._redis.publish(redis_channel, json.dumps(message)))
        except Exception as exc:
            logger.warning(
                "Redis event publish failed for channel %s: %s",
                channel,
                type(exc).__name__,
            )
            raise

    async def _redis_listener_loop(self) -> None:
        assert self._listener_redis is not None
        ready = self._listener_ready
        while True:
            try:
                pubsub = self._listener_redis.pubsub()
                async with pubsub:
                    await pubsub.psubscribe(f"{_REDIS_CHANNEL_PREFIX}:*")
                    async for message in pubsub.listen():
                        message_type = message.get("type")
                        if message_type == "psubscribe":
                            if ready is not None and not ready.is_set():
                                ready.set()
                            continue
                        if message_type != "pmessage":
                            continue
                        await self._handle_redis_message(message.get("data"))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Redis event listener error: %s", type(exc).__name__)
                await asyncio.sleep(1)

    async def _handle_redis_message(self, raw: object) -> None:
        if not isinstance(raw, str):
            logger.warning("Redis event listener ignored non-text message")
            return
        try:
            message = json.loads(raw)
            establishment_key = str(message["establishment_id"])
            channel = str(message["channel"])
            event = message["event"]
        except (KeyError, TypeError, ValueError):
            logger.warning("Redis event listener ignored malformed message")
            return
        if not isinstance(event, dict):
            logger.warning("Redis event listener ignored malformed event payload")
            return
        await self._publish_local(establishment_key, channel, event)

    async def publish_call_event(
        self,
        establishment_id: UUID | str,
        call_id: UUID,
        event_type: str,
        data: dict[str, Any] | None = None,
    ) -> int:
        """Convenience method for call events."""
        payload = {
            "call_id": str(call_id),
            **(data or {}),
        }
        return await self.publish(
            establishment_id=establishment_id,
            channel="calls",
            event_type=f"call.{event_type}",
            data=payload,
        )

    async def publish_transcript_segment(
        self,
        establishment_id: UUID | str,
        call_id: UUID,
        segment: dict[str, Any],
    ) -> int:
        """Publish a real-time transcript segment."""
        return await self.publish(
            establishment_id=establishment_id,
            channel="calls",
            event_type="call.transcript",
            data={
                "call_id": str(call_id),
                "segment": segment,
            },
        )

    async def publish_dashboard_update(
        self,
        establishment_id: UUID | str,
        metric: str,
        value: Any,
    ) -> int:
        """Publish dashboard metric update."""
        return await self.publish(
            establishment_id=establishment_id,
            channel="dashboard",
            event_type="metric.updated",
            data={
                "metric": metric,
                "value": value,
            },
        )

    def get_subscriber_count(
        self,
        establishment_id: UUID | str | None = None,
        channel: str | None = None,
    ) -> int:
        """Get number of active subscribers."""
        count = 0
        establishment_key = _establishment_key(establishment_id) if establishment_id else None
        for (est_id, ch), queues in self._subscriptions.items():
            if establishment_key and est_id != establishment_key:
                continue
            if channel and ch != channel:
                continue
            count += len(queues)
        return count

    def _subscriber_count_for_channel_locked(self, channel: str) -> int:
        return sum(
            len(queues)
            for (_establishment_id, subscribed_channel), queues in self._subscriptions.items()
            if subscribed_channel == channel
        )


def _establishment_key(establishment_id: UUID | str) -> str:
    """Normalize tenant IDs for broker subscriptions.

    The call-engine contract treats tenant IDs as opaque strings, while older
    backend callers sometimes pass UUID objects.
    """
    return str(establishment_id)


# Singleton instance
event_broker = EventBroker(settings.redis_url)


def _redis_channel(establishment_id: str, channel: str) -> str:
    return f"{_REDIS_CHANNEL_PREFIX}:{establishment_id}:{channel}"

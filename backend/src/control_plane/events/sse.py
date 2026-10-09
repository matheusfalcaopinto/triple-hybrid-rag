"""Server-Sent Events router for real-time updates."""

import asyncio
import json
import logging
import math
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from typing import Any

from anyio import CancelScope
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
from sqlalchemy import select
from starlette.types import Receive, Scope, Send

from control_plane.auth.deps import get_current_user_establishment, security
from control_plane.auth.jwt import decode_access_token
from control_plane.db.models.establishment import Establishment
from control_plane.db.models.user import EstablishmentUser, User
from control_plane.db.session import get_session_factory
from control_plane.events.broker import event_broker
from control_plane.events.tickets import EventStreamTicket, event_stream_tickets

logger = logging.getLogger(__name__)

router = APIRouter(tags=["events"])
HEARTBEAT_INTERVAL_SECONDS = 30.0
AUTH_CHECK_INTERVAL_SECONDS = 15.0
AUTH_CHECK_TIMEOUT_SECONDS = 5.0


async def get_stream_access_deadline(
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
) -> datetime:
    """Carry the verified bearer expiration into the one-time ticket, not its URL."""
    payload = decode_access_token(credentials.credentials) if credentials else None
    expires = payload.get("exp") if payload else None
    if (
        isinstance(expires, bool)
        or not isinstance(expires, (int, float))
        or not math.isfinite(expires)
    ):
        raise HTTPException(status_code=401, detail="Invalid or expired access token")
    try:
        deadline = datetime.fromtimestamp(expires, UTC)
    except (ValueError, OverflowError, OSError) as exc:
        raise HTTPException(status_code=401, detail="Invalid access token expiration") from exc
    if deadline <= datetime.now(UTC):
        raise HTTPException(status_code=401, detail="Access token has expired")
    return deadline


async def _stream_access_allowed(ticket: EventStreamTicket) -> bool:
    """Read current authorization in a bounded, fresh transaction per check."""
    if ticket.access_expires_at <= datetime.now(UTC):
        return False
    try:
        async with asyncio.timeout(AUTH_CHECK_TIMEOUT_SECONDS):
            async with get_session_factory()() as session:
                membership = await session.scalar(
                    select(EstablishmentUser.id)
                    .join(User, User.id == EstablishmentUser.user_id)
                    .join(Establishment, Establishment.id == EstablishmentUser.establishment_id)
                    .where(
                        User.id == ticket.user_id,
                        User.is_active.is_(True),
                        EstablishmentUser.establishment_id == ticket.establishment_id,
                    )
                )
    except Exception as exc:
        logger.warning("SSE authorization check failed: %s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="Event stream authorization unavailable") from exc
    return membership is not None and ticket.access_expires_at > datetime.now(UTC)


class EventStreamTicketRequest(BaseModel):
    """Authenticated request for a one-time SSE ticket."""

    channels: list[str] = Field(default_factory=lambda: ["all"])


class EventStreamTicketResponse(BaseModel):
    """Opaque one-time SSE ticket response."""

    ticket: str
    expires_at: str
    channels: list[str]


class _EventStreamResponse(StreamingResponse):
    """Own the iterator even when a disconnect interrupts an ASGI send."""

    def __init__(self, stream: AsyncGenerator[str, None]) -> None:
        self._stream = stream
        super().__init__(
            stream,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            # A generator suspended at yield does not see cancellation of send().
            # Starlette also uses level cancellation for ASGI < 2.4 disconnects.
            with CancelScope(shield=True):
                await self._stream.aclose()


async def event_generator(
    ticket: EventStreamTicket,
) -> AsyncGenerator[str, None]:
    """Generate SSE events for the client.

    Args:
        ticket: Consumed identity, tenant, channels and original bearer deadline.
            FIFO is preserved within each channel; there is no global ordering
            across different channels. Authorization is checked before delivery.

    Yields:
        SSE formatted event strings
    """
    queues: list[tuple[str, asyncio.Queue[dict[str, Any]]]] = []
    pending: dict[
        asyncio.Task[dict[str, Any]], asyncio.Queue[dict[str, Any]]
    ] = {}
    establishment_id = ticket.establishment_id

    try:
        # Admission and iteration may be separated by revocation or token expiry.
        if not await _stream_access_allowed(ticket):
            return
        # Subscribe to all requested channels
        for channel in ticket.channels:
            queue = await event_broker.subscribe(establishment_id, channel)
            queues.append((channel, queue))

        # Send initial connection event
        yield "event: connected\ndata: {}\n\n"

        loop = asyncio.get_running_loop()
        last_heartbeat = loop.time()
        last_auth_check = loop.time()
        pending = {asyncio.create_task(queue.get()): queue for _, queue in queues}

        while True:
            # Await actual delivery while preserving one outstanding read per
            # channel. Bursts are not artificially limited to ten events/second.
            done, _ = await asyncio.wait(
                pending,
                timeout=max(0, min(
                    HEARTBEAT_INTERVAL_SECONDS - (loop.time() - last_heartbeat),
                    AUTH_CHECK_INTERVAL_SECONDS - (loop.time() - last_auth_check),
                    (ticket.access_expires_at - datetime.now(UTC)).total_seconds(),
                )),
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in done:
                # Queued events are not authorization: recheck before each yield.
                if not await _stream_access_allowed(ticket):
                    return
                last_auth_check = loop.time()
                queue = pending.pop(task)
                event = dict(task.result())
                pending[asyncio.create_task(queue.get())] = queue
                event_type = event.get("type", "message")
                trace_id = event.get("data", {}).get("trace_id")
                if trace_id:
                    event["trace_id"] = trace_id
                yield f"event: {event_type}\ndata: {json.dumps(event)}\n\n"

            current_time = loop.time()
            if (
                current_time - last_auth_check >= AUTH_CHECK_INTERVAL_SECONDS
                or ticket.access_expires_at <= datetime.now(UTC)
            ):
                if not await _stream_access_allowed(ticket):
                    return
                last_auth_check = loop.time()

            # Send heartbeat if needed
            if current_time - last_heartbeat >= HEARTBEAT_INTERVAL_SECONDS:
                yield "event: heartbeat\ndata: {}\n\n"
                last_heartbeat = current_time

    except HTTPException:
        # Headers may already have been sent. Fail closed by ending the stream.
        logger.debug("SSE connection closed because authorization is unavailable")
    except asyncio.CancelledError:
        logger.debug(f"SSE connection cancelled for {establishment_id}")
        raise
    finally:
        # Repeated cancellation at await points must not strand broker queues.
        # Cleanup is local: queue readers and the broker's in-process lock only.
        with CancelScope(shield=True):
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            for channel, queue in queues:
                await event_broker.unsubscribe(establishment_id, channel, queue)


@router.post("/tickets", response_model=EventStreamTicketResponse)
async def create_event_stream_ticket(
    request: EventStreamTicketRequest,
    current: tuple[Any, str] = Depends(get_current_user_establishment),
    access_expires_at: datetime = Depends(get_stream_access_deadline),
) -> EventStreamTicketResponse:
    """Issue an ephemeral one-time ticket for EventSource connections.

    The bearer access token is accepted only on this normal HTTP endpoint. The
    returned opaque ticket is short-lived, single-use, tenant-scoped, and safe to
    place in the EventSource query string.
    """
    user, establishment_id = current
    try:
        issued = event_stream_tickets.issue(
            establishment_id=str(establishment_id),
            user_id=str(user.id),
            channels=request.channels,
            access_expires_at=access_expires_at,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=401, detail="Access token has expired") from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    return EventStreamTicketResponse(
        ticket=issued.ticket,
        expires_at=issued.expires_at.isoformat(),
        channels=list(issued.channels),
    )


@router.get("/stream")
async def stream_events(
    ticket: str = Query(description="Opaque one-time event stream ticket"),
    establishment_id: str | None = Query(default=None),
) -> StreamingResponse:
    """Stream real-time events via Server-Sent Events.

    Clients can subscribe to specific channels:
    - `calls`: Call lifecycle and transcript events
    - `dashboard`: Metric updates
    - `agents`: Agent status changes
    - `all`: All events

    Example usage with JavaScript:
    ```javascript
    const eventSource = new EventSource('/api/v1/events/stream?ticket=...');
    eventSource.addEventListener('call.started', (event) => {
        console.log(JSON.parse(event.data));
    });
    ```
    """
    try:
        stream_ticket = event_stream_tickets.consume(
            ticket=ticket,
            establishment_id=establishment_id,
        )
    except PermissionError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Event stream ticket is not valid for this establishment",
        ) from exc
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Event stream ticket is invalid or expired",
        ) from exc

    if not await _stream_access_allowed(stream_ticket):
        raise HTTPException(status_code=403, detail="Event stream access expired or revoked")

    return _EventStreamResponse(event_generator(stream_ticket))


@router.get("/status")
async def get_event_status(
    current: tuple[Any, str] = Depends(get_current_user_establishment),
) -> dict[str, dict[str, int]]:
    """Get event system status."""
    _, establishment_id = current
    establishment_key = str(establishment_id)

    return {
        "subscribers": {
            "calls": event_broker.get_subscriber_count(establishment_key, "calls"),
            "dashboard": event_broker.get_subscriber_count(establishment_key, "dashboard"),
            "agents": event_broker.get_subscriber_count(establishment_key, "agents"),
            "all": event_broker.get_subscriber_count(establishment_key, "all"),
            "total": event_broker.get_subscriber_count(establishment_key),
        }
    }


# Alias for convenience
sse_router = router

"""Ephemeral tickets for browser EventSource authentication.

EventSource cannot send Authorization headers. P0 uses a short-lived, one-time
in-memory ticket issued through a normal authenticated API request, then consumed
by the SSE stream. This is intentionally single-process dev/staging storage; a
multi-worker deployment must replace it with shared storage such as Redis.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

ALLOWED_SSE_CHANNELS = frozenset({"calls", "dashboard", "agents", "all"})
DEFAULT_TICKET_TTL_SECONDS = 30
MAX_STORED_TICKETS = 2048


@dataclass(frozen=True)
class EventStreamTicket:
    """Stored ticket metadata."""

    ticket_hash: str
    establishment_id: str
    user_id: str
    channels: tuple[str, ...]
    expires_at: datetime
    access_expires_at: datetime


@dataclass(frozen=True)
class IssuedEventStreamTicket:
    """Ticket material returned only once to the authenticated client."""

    ticket: str
    expires_at: datetime
    channels: tuple[str, ...]


@dataclass(frozen=True)
class HandoffMediaTicket:
    """Stored browser media ticket metadata."""

    ticket_hash: str
    establishment_id: str
    handoff_id: str
    media_session_id: str
    operator_user_id: str
    operator_session_id: str
    expires_at: datetime


@dataclass(frozen=True)
class IssuedHandoffMediaTicket:
    """One-time media ticket returned to an authenticated operator."""

    ticket: str
    expires_at: datetime


@dataclass(frozen=True)
class SimulationVoiceTicket:
    """Stored browser simulation voice ticket metadata."""

    ticket_hash: str
    establishment_id: str
    simulation_id: str
    user_id: str
    media_session_id: str | None
    expires_at: datetime


@dataclass(frozen=True)
class IssuedSimulationVoiceTicket:
    """One-time voice ticket returned to the authenticated frontend."""

    ticket: str
    expires_at: datetime


class EventStreamTicketStore:
    """Bounded in-memory store for one-time SSE tickets."""

    def __init__(
        self,
        *,
        ttl_seconds: int = DEFAULT_TICKET_TTL_SECONDS,
        max_tickets: int = MAX_STORED_TICKETS,
    ) -> None:
        self._ttl = timedelta(seconds=ttl_seconds)
        self._max_tickets = max_tickets
        self._tickets: dict[str, EventStreamTicket] = {}

    def issue(
        self,
        *,
        establishment_id: str,
        user_id: str,
        channels: list[str] | tuple[str, ...],
        access_expires_at: datetime,
    ) -> IssuedEventStreamTicket:
        """Create a short-lived ticket for the requested allowed channels."""
        normalized = normalize_channels(channels)
        if access_expires_at.tzinfo is None:
            raise ValueError("access expiration must include a timezone")
        if access_expires_at <= datetime.now(UTC):
            raise PermissionError("event stream access has expired")
        self._cleanup_expired()

        if len(self._tickets) >= self._max_tickets:
            self._drop_oldest()

        raw_ticket = secrets.token_urlsafe(32)
        ticket_hash = _hash_ticket(raw_ticket)
        expires_at = min(datetime.now(UTC) + self._ttl, access_expires_at)
        self._tickets[ticket_hash] = EventStreamTicket(
            ticket_hash=ticket_hash,
            establishment_id=establishment_id,
            user_id=user_id,
            channels=normalized,
            expires_at=expires_at,
            access_expires_at=access_expires_at,
        )
        return IssuedEventStreamTicket(
            ticket=raw_ticket,
            expires_at=expires_at,
            channels=normalized,
        )

    def consume(
        self,
        *,
        ticket: str,
        establishment_id: str | None = None,
    ) -> EventStreamTicket:
        """Consume a ticket exactly once.

        Raises:
            KeyError: ticket is unknown, expired, or already used.
            PermissionError: ticket belongs to a different establishment.
        """
        self._cleanup_expired()
        ticket_hash = _hash_ticket(ticket)
        stored_hash = self._find_ticket_hash(ticket_hash)
        stored = self._tickets.pop(stored_hash, None) if stored_hash is not None else None
        if stored is None:
            raise KeyError("event stream ticket is invalid or expired")

        if stored.expires_at <= datetime.now(UTC):
            raise KeyError("event stream ticket is invalid or expired")

        if establishment_id is not None and stored.establishment_id != establishment_id:
            raise PermissionError("event stream ticket establishment mismatch")

        return stored

    def _cleanup_expired(self) -> None:
        now = datetime.now(UTC)
        expired = [ticket_hash for ticket_hash, ticket in self._tickets.items() if ticket.expires_at <= now]
        for ticket_hash in expired:
            self._tickets.pop(ticket_hash, None)

    def _drop_oldest(self) -> None:
        oldest = min(self._tickets.values(), key=lambda ticket: ticket.expires_at, default=None)
        if oldest is not None:
            self._tickets.pop(oldest.ticket_hash, None)

    def _find_ticket_hash(self, ticket_hash: str) -> str | None:
        for stored_hash in self._tickets:
            if hmac.compare_digest(stored_hash, ticket_hash):
                return stored_hash
        return None


def normalize_channels(channels: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    """Validate and normalize SSE channels."""
    if not channels:
        channels = ("all",)

    normalized: list[str] = []
    for channel in channels:
        if channel not in ALLOWED_SSE_CHANNELS:
            raise ValueError(f"unsupported SSE channel: {channel}")
        if channel not in normalized:
            normalized.append(channel)

    # The broker already fans every specific channel into "all". Subscribing
    # to both creates separate queues and delivers the same event twice.
    return ("all",) if "all" in normalized else tuple(normalized)


def _hash_ticket(ticket: str) -> str:
    return hashlib.sha256(ticket.encode("utf-8")).hexdigest()


event_stream_tickets = EventStreamTicketStore()


class HandoffMediaTicketStore:
    """Bounded one-time store for browser media/signaling tickets."""

    def __init__(
        self,
        *,
        ttl_seconds: int = DEFAULT_TICKET_TTL_SECONDS,
        max_tickets: int = MAX_STORED_TICKETS,
    ) -> None:
        self._ttl = timedelta(seconds=ttl_seconds)
        self._max_tickets = max_tickets
        self._tickets: dict[str, HandoffMediaTicket] = {}

    def issue(
        self,
        *,
        establishment_id: str,
        handoff_id: str,
        media_session_id: str,
        operator_user_id: str,
        operator_session_id: str,
    ) -> IssuedHandoffMediaTicket:
        self._cleanup_expired()
        if len(self._tickets) >= self._max_tickets:
            self._drop_oldest()

        raw_ticket = secrets.token_urlsafe(32)
        ticket_hash = _hash_ticket(raw_ticket)
        expires_at = datetime.now(UTC) + self._ttl
        self._tickets[ticket_hash] = HandoffMediaTicket(
            ticket_hash=ticket_hash,
            establishment_id=establishment_id,
            handoff_id=handoff_id,
            media_session_id=media_session_id,
            operator_user_id=operator_user_id,
            operator_session_id=operator_session_id,
            expires_at=expires_at,
        )
        return IssuedHandoffMediaTicket(ticket=raw_ticket, expires_at=expires_at)

    def consume(
        self,
        *,
        ticket: str,
        establishment_id: str,
        handoff_id: str,
    ) -> HandoffMediaTicket:
        self._cleanup_expired()
        ticket_hash = _hash_ticket(ticket)
        stored_hash = self._find_ticket_hash(ticket_hash)
        stored = self._tickets.pop(stored_hash, None) if stored_hash is not None else None
        if stored is None or stored.expires_at <= datetime.now(UTC):
            raise KeyError("handoff media ticket is invalid or expired")
        if stored.establishment_id != establishment_id or stored.handoff_id != handoff_id:
            raise PermissionError("handoff media ticket scope mismatch")
        return stored

    def _cleanup_expired(self) -> None:
        now = datetime.now(UTC)
        expired = [ticket_hash for ticket_hash, ticket in self._tickets.items() if ticket.expires_at <= now]
        for ticket_hash in expired:
            self._tickets.pop(ticket_hash, None)

    def _drop_oldest(self) -> None:
        oldest = min(self._tickets.values(), key=lambda ticket: ticket.expires_at, default=None)
        if oldest is not None:
            self._tickets.pop(oldest.ticket_hash, None)

    def _find_ticket_hash(self, ticket_hash: str) -> str | None:
        for stored_hash in self._tickets:
            if hmac.compare_digest(stored_hash, ticket_hash):
                return stored_hash
        return None


handoff_media_tickets = HandoffMediaTicketStore()


class SimulationVoiceTicketStore:
    """Bounded one-time store for browser simulation voice tickets."""

    def __init__(
        self,
        *,
        ttl_seconds: int = DEFAULT_TICKET_TTL_SECONDS,
        max_tickets: int = MAX_STORED_TICKETS,
    ) -> None:
        self._ttl = timedelta(seconds=ttl_seconds)
        self._max_tickets = max_tickets
        self._tickets: dict[str, SimulationVoiceTicket] = {}

    def issue(
        self,
        *,
        establishment_id: str,
        simulation_id: str,
        user_id: str,
        media_session_id: str | None,
    ) -> IssuedSimulationVoiceTicket:
        self._cleanup_expired()
        if len(self._tickets) >= self._max_tickets:
            self._drop_oldest()
        raw_ticket = secrets.token_urlsafe(32)
        ticket_hash = _hash_ticket(raw_ticket)
        expires_at = datetime.now(UTC) + self._ttl
        self._tickets[ticket_hash] = SimulationVoiceTicket(
            ticket_hash=ticket_hash,
            establishment_id=establishment_id,
            simulation_id=simulation_id,
            user_id=user_id,
            media_session_id=media_session_id,
            expires_at=expires_at,
        )
        return IssuedSimulationVoiceTicket(ticket=raw_ticket, expires_at=expires_at)

    def consume(
        self,
        *,
        ticket: str,
        establishment_id: str,
        simulation_id: str,
    ) -> SimulationVoiceTicket:
        self._cleanup_expired()
        ticket_hash = _hash_ticket(ticket)
        stored_hash = self._find_ticket_hash(ticket_hash)
        stored = self._tickets.pop(stored_hash, None) if stored_hash is not None else None
        if stored is None or stored.expires_at <= datetime.now(UTC):
            raise KeyError("simulation voice ticket is invalid or expired")
        if stored.establishment_id != establishment_id or stored.simulation_id != simulation_id:
            raise PermissionError("simulation voice ticket scope mismatch")
        return stored

    def _cleanup_expired(self) -> None:
        now = datetime.now(UTC)
        expired = [ticket_hash for ticket_hash, ticket in self._tickets.items() if ticket.expires_at <= now]
        for ticket_hash in expired:
            self._tickets.pop(ticket_hash, None)

    def _drop_oldest(self) -> None:
        oldest = min(self._tickets.values(), key=lambda ticket: ticket.expires_at, default=None)
        if oldest is not None:
            self._tickets.pop(oldest.ticket_hash, None)

    def _find_ticket_hash(self, ticket_hash: str) -> str | None:
        for stored_hash in self._tickets:
            if hmac.compare_digest(stored_hash, ticket_hash):
                return stored_hash
        return None


simulation_voice_tickets = SimulationVoiceTicketStore()

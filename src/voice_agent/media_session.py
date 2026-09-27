"""Validation helpers for Twilio Media Stream session binding.

The runtime treats the first Twilio ``start`` payload as the authority for the
media stream. After that, every stream-scoped event must keep the same
``streamSid``. These helpers are intentionally pure so they can be regression
tested without a live WebSocket or Twilio account.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


class MediaSessionProtocolError(ValueError):
    """Raised when a telephony media event violates the bound session."""


@dataclass(frozen=True)
class MediaSessionBinding:
    """A validated mapping between one Twilio Media Stream and one call."""

    stream_sid: str
    call_sid: str


def _text_field(payload: Mapping[str, Any], key: str) -> str:
    value = payload.get(key)
    return value if isinstance(value, str) else ""


def bind_twilio_call_data(
    call_data: Mapping[str, Any],
    *,
    expected_call_sid: str | None = None,
) -> MediaSessionBinding:
    """Validate Pipecat-parsed Twilio start metadata and return a binding."""

    stream_sid = _text_field(call_data, "stream_id")
    call_sid = _text_field(call_data, "call_id")

    if not stream_sid:
        raise MediaSessionProtocolError("missing Twilio stream_id")
    if not call_sid:
        raise MediaSessionProtocolError("missing Twilio call_id")
    if expected_call_sid and call_sid != expected_call_sid:
        raise MediaSessionProtocolError("Twilio call_id does not match requested call_sid")

    return MediaSessionBinding(stream_sid=stream_sid, call_sid=call_sid)


def bind_twilio_start_event(
    message: Mapping[str, Any],
    *,
    expected_call_sid: str | None = None,
) -> MediaSessionBinding:
    """Validate a raw Twilio ``start`` event and return its stream/call binding."""

    event = _text_field(message, "event")
    if event != "start":
        raise MediaSessionProtocolError("expected Twilio start event")

    start = message.get("start")
    if not isinstance(start, Mapping):
        raise MediaSessionProtocolError("missing Twilio start payload")

    stream_sid = _text_field(message, "streamSid") or _text_field(start, "streamSid")
    call_sid = _text_field(start, "callSid")

    return bind_twilio_call_data(
        {"stream_id": stream_sid, "call_id": call_sid},
        expected_call_sid=expected_call_sid,
    )


def validate_twilio_stream_event(
    message: Mapping[str, Any],
    binding: MediaSessionBinding,
    *,
    allowed_events: set[str] | frozenset[str] | None = None,
) -> str:
    """Validate a Twilio stream-scoped event against an existing binding."""

    event = _text_field(message, "event")
    allowed = allowed_events or frozenset({"media", "dtmf", "mark", "stop"})

    if event not in allowed:
        raise MediaSessionProtocolError(f"unexpected Twilio media event: {event or '<missing>'}")

    stream_sid = _text_field(message, "streamSid")
    if not stream_sid:
        raise MediaSessionProtocolError(f"missing streamSid for Twilio {event} event")
    if stream_sid != binding.stream_sid:
        raise MediaSessionProtocolError("Twilio streamSid does not match bound stream")

    return event

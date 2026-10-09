"""Optional baseline mark telemetry without a claim about remote audibility.

The companion transport writes one mark after the first audio chunk per speech
boundary. Serialization is not socket-send evidence; only a subsequently
validated mark response proves that Twilio received a mark.
"""

from __future__ import annotations

import json
import logging
import secrets
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pipecat.frames.frames import Frame, OutputTransportMessageFrame

from voice_agent.media_session import MediaSessionProtocolError
from voice_agent.transports.validated_twilio_serializer import ValidatedTwilioFrameSerializer

logger = logging.getLogger(__name__)
_MARK_METADATA = "voice_agent_latency_mark"
type LatencyEventCallback = Callable[[dict[str, object]], None]


@dataclass(frozen=True, slots=True)
class _Mark:
    owner: object
    name: str
    index: int
    response_id: int | None


@dataclass(slots=True)
class _PendingMark:
    mark: _Mark
    serialized_ns: int
    cleared: bool = False


class LatencyTwilioFrameSerializer(ValidatedTwilioFrameSerializer):
    """Retain validated media behavior and correlate bounded, opt-in marks.

    ``on_event`` is synchronous and receives only generated IDs, timings, and
    fixed status strings. It can be installed after the call observer exists.
    Mark ACKs are provider protocol evidence, never proof the caller heard audio.
    """

    def __init__(
        self,
        *args: Any,
        enabled: bool = True,
        on_event: LatencyEventCallback | None = None,
        max_pending_marks: int = 32,
        clock: Callable[[], int] = time.monotonic_ns,
        **kwargs: Any,
    ) -> None:
        if not 1 <= max_pending_marks <= 128:
            raise ValueError("max_pending_marks must be between 1 and 128")
        super().__init__(*args, **kwargs)
        self._latency_enabled = enabled
        self._on_latency_event = on_event
        self._max_pending_marks = max_pending_marks
        self._clock = clock
        self._mark_owner = object()
        self._mark_prefix = f"latency-{secrets.token_hex(8)}"
        self._mark_sequence = 0
        self._clear_generation = 0
        self._pending_marks: OrderedDict[str, _PendingMark] = OrderedDict()

    def set_event_callback(self, callback: LatencyEventCallback | None) -> None:
        self._on_latency_event = callback

    @property
    def clear_generation(self) -> int:
        return self._clear_generation

    def invalidate_pending_marks(self) -> None:
        """Conservatively fence ACKs before an attempted clear write."""
        self._clear_generation += 1
        for pending in self._pending_marks.values():
            pending.cleared = True

    def create_mark_frame(
        self,
        *,
        response_id: int | None = None,
    ) -> OutputTransportMessageFrame | None:
        """Create a mark to enqueue after audio, preferably once per response.

        Creation does not register an ACK or emit anything. The caller must use
        the existing output transport to send this frame in audio order.
        """
        if not self._latency_enabled:
            return None
        if response_id is not None and (type(response_id) is not int or response_id < 0):
            raise ValueError("response_id must be a non-negative integer")
        self._mark_sequence += 1
        mark = _Mark(
            self._mark_owner,
            f"{self._mark_prefix}-{self._mark_sequence}",
            self._mark_sequence,
            response_id,
        )
        frame = OutputTransportMessageFrame(
            message={
                "event": "mark",
                "streamSid": self._stream_sid,
                "mark": {"name": mark.name},
            }
        )
        frame.metadata[_MARK_METADATA] = mark
        return frame

    async def serialize(self, frame: Frame) -> str | bytes | None:
        mark = frame.metadata.get(_MARK_METADATA)
        if isinstance(mark, _Mark):
            # A telemetry frame belongs to exactly one serializer/stream.
            if not self._latency_enabled or mark.owner is not self._mark_owner:
                return None
            if not isinstance(frame, OutputTransportMessageFrame) or frame.message != {
                "event": "mark",
                "streamSid": self._stream_sid,
                "mark": {"name": mark.name},
            }:
                return None
            # Re-serializing a frame must not reset the timing or create two ACKs.
            if frame.metadata.get("voice_agent_latency_mark_serialized"):
                return None
            frame.metadata["voice_agent_latency_mark_serialized"] = True
        payload = await super().serialize(frame)
        if not self._latency_enabled or payload is None:
            return payload
        if isinstance(mark, _Mark):
            while len(self._pending_marks) >= self._max_pending_marks:
                _, expired = self._pending_marks.popitem(last=False)
                self._emit("twilio_mark_evicted", mark_id=expired.mark.index)
            now = self._clock()
            self._pending_marks[mark.name] = _PendingMark(mark, now)
            self._emit(
                "twilio_mark_serialized",
                monotonic_ns=now,
                mark_id=mark.index,
                response_id=mark.response_id,
                evidence_state="serialized_only",
            )
        else:
            message = json.loads(payload)
            if message.get("event") == "clear" and message.get("streamSid") == self._stream_sid:
                self.invalidate_pending_marks()
                self._emit(
                    "twilio_clear_serialized",
                    pending_marks=len(self._pending_marks),
                    evidence_state="clear_send_not_verified",
                )
        return payload

    async def deserialize(self, data: str | bytes) -> Frame | None:
        # The parent validates the bound stream before any ACK can affect state.
        frame = await super().deserialize(data)
        if not self._latency_enabled:
            return frame
        message = json.loads(data)
        if message.get("event") != "mark":
            return frame
        if message.get("callSid") not in (None, self._validated_binding.call_sid):
            raise MediaSessionProtocolError("Twilio callSid does not match bound call")
        mark_payload = message.get("mark")
        name = mark_payload.get("name") if isinstance(mark_payload, dict) else None
        if not isinstance(name, str) or not name:
            raise MediaSessionProtocolError("missing Twilio mark name")
        pending = self._pending_marks.pop(name, None)
        if pending is None:
            return frame
        now = self._clock()
        self._emit(
            "twilio_mark_ack",
            monotonic_ns=now,
            mark_id=pending.mark.index,
            response_id=pending.mark.response_id,
            serialized_to_ack_ms=max(0, now - pending.serialized_ns) / 1_000_000,
            acknowledgment="cleared_or_uncertain" if pending.cleared else "received_without_clear",
            evidence_state="provider_mark_received",
            remote_playback_measured=False,
        )
        return frame

    def _emit(self, event: str, **fields: object) -> None:
        callback = self._on_latency_event
        if callback is None:
            return
        try:
            callback({"event": event, **fields})
        except Exception as exc:
            # Observability must not terminate media, and callback details may be private.
            logger.warning("Twilio latency callback failed (%s)", type(exc).__name__)

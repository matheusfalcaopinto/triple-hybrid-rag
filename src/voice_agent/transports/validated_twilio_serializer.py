"""Twilio serializer wrapper that enforces per-event stream binding."""

from __future__ import annotations

import base64
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Callable

from pipecat.frames.frames import Frame
from pipecat.serializers.twilio import TwilioFrameSerializer

from voice_agent.media_session import (
    MediaSessionBinding,
    MediaSessionProtocolError,
    validate_twilio_stream_event,
)
from voice_agent.processors.runtime_frames import OutputEpoch
from voice_agent.transports.playback_ledger import LedgerResult, MarkId, PlaybackEvidenceLedger


@dataclass(frozen=True, slots=True)
class PlaybackMarkReference:
    epoch: OutputEpoch
    mark_id: MarkId


@dataclass(frozen=True, slots=True)
class PlaybackMarkHook:
    ledger: PlaybackEvidenceLedger
    resolve_mark: Callable[[str], PlaybackMarkReference | None]
    on_receipt: Callable[[LedgerResult], None]


@dataclass(frozen=True, slots=True)
class TwilioMediaMetadata:
    sequence_number: int | None
    chunk: int | None
    timestamp_ms: int | None
    sample_count: int
    sample_start: int | None
    sample_end: int | None


def _relative_number(value: str | None) -> int | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.isdecimal():
        raise MediaSessionProtocolError("invalid Twilio media position")
    return int(value)


class ValidatedTwilioFrameSerializer(TwilioFrameSerializer):
    """Validate Twilio stream identity before deserializing media events."""

    def __init__(
        self, *args: Any, mark_hook: PlaybackMarkHook | None = None, **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._mark_hook = mark_hook
        self._validated_binding = MediaSessionBinding(
            stream_sid=self._stream_sid,
            call_sid=self._call_sid or "",
        )

    async def deserialize(self, data: str | bytes) -> Frame | None:
        message = json.loads(data)
        event = message.get("event")
        if event in {"media", "dtmf", "mark", "stop"}:
            validate_twilio_stream_event(message, self._validated_binding)
        elif event not in {"connected", "start"}:
            raise MediaSessionProtocolError(
                f"unexpected Twilio media event: {event or '<missing>'}"
            )
        if self._mark_hook is None:
            return await super().deserialize(data)

        call_sid = message.get("callSid")
        if call_sid is not None and call_sid != self._validated_binding.call_sid:
            raise MediaSessionProtocolError("Twilio callSid does not match bound call")

        if event == "mark":
            mark = message.get("mark")
            mark_name = mark.get("name") if isinstance(mark, Mapping) else None
            if not isinstance(mark_name, str) or not mark_name:
                raise MediaSessionProtocolError("missing Twilio mark name")
            reference = self._mark_hook.resolve_mark(mark_name)
            if reference is not None:
                receipt = self._mark_hook.ledger.acknowledge_mark(
                    reference.epoch, reference.mark_id,
                )
                self._mark_hook.on_receipt(receipt)
            return await super().deserialize(data)

        frame = await super().deserialize(data)
        if event == "media" and frame is not None:
            media = message["media"]
            timestamp_ms = _relative_number(media.get("timestamp"))
            sample_start = (
                timestamp_ms * self._twilio_sample_rate // 1000
                if timestamp_ms is not None else None
            )
            sample_count = len(base64.b64decode(media["payload"]))
            frame.metadata["twilio_media"] = TwilioMediaMetadata(
                sequence_number=_relative_number(message.get("sequenceNumber")),
                chunk=_relative_number(media.get("chunk")),
                timestamp_ms=timestamp_ms,
                sample_count=sample_count,
                sample_start=sample_start,
                sample_end=sample_start + sample_count if sample_start is not None else None,
            )
        return frame

"""Baseline WebSocket transport with occasional, ordered latency marks."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from fastapi import WebSocket
from pipecat.frames.frames import BotStartedSpeakingFrame, Frame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketClient,
    FastAPIWebsocketInputTransport,
    FastAPIWebsocketOutputTransport,
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)

from .latency_twilio_serializer import LatencyEventCallback, LatencyTwilioFrameSerializer

logger = logging.getLogger(__name__)


class LatencyTwilioWebsocketClient(FastAPIWebsocketClient):
    """Order media, mark, and clear writes on the same socket."""

    def __init__(self, *args: Any, serializer: LatencyTwilioFrameSerializer, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._latency_serializer = serializer
        self._write_lock = asyncio.Lock()
        self._mark_next_media = True  # Also covers a plain prerecorded first audio frame.

    def arm_latency_mark(self) -> None:
        self._mark_next_media = True

    async def send(self, data: str | bytes) -> None:
        async with self._write_lock:
            message = json.loads(data) if isinstance(data, str) else {}
            event = message.get("event")
            if event == "clear":
                self._latency_serializer.invalidate_pending_marks()
                self._mark_next_media = True
            generation = self._latency_serializer.clear_generation
            if not await self._send_checked(data):
                return
            if event != "media" or not self._mark_next_media:
                return
            self._mark_next_media = False
            if generation != self._latency_serializer.clear_generation:
                return  # Clear was requested while the first media write was suspended.
            frame = self._latency_serializer.create_mark_frame()
            if frame is not None:
                payload = await self._latency_serializer.serialize(frame)
                if payload is not None:
                    await self._send_checked(payload)

    async def _send_checked(self, data: str | bytes) -> bool:
        if not self._can_send():
            return False
        try:
            if isinstance(data, bytes):
                await self._websocket.send_bytes(data)
            else:
                await self._websocket.send_text(data)
        except Exception as exc:
            logger.warning("Twilio WebSocket write failed (%s)", type(exc).__name__)
            return False
        return True


class LatencyTwilioOutputTransport(FastAPIWebsocketOutputTransport):
    async def push_frame(
        self,
        frame: Frame,
        direction: FrameDirection = FrameDirection.DOWNSTREAM,
    ) -> None:
        # This output-generated boundary occurs in the media sender immediately
        # before its first write, unlike an upstream TTS boundary queued early.
        if isinstance(frame, BotStartedSpeakingFrame) and direction == FrameDirection.DOWNSTREAM:
            if isinstance(self._client, LatencyTwilioWebsocketClient):
                self._client.arm_latency_mark()
        await super().push_frame(frame, direction)


class LatencyTwilioTransport(FastAPIWebsocketTransport):
    """Preserve Pipecat audio buffering/pacing while adding baseline telemetry."""

    def __init__(self, websocket: WebSocket, params: FastAPIWebsocketParams, **kwargs: Any) -> None:
        serializer = params.serializer
        if not isinstance(serializer, LatencyTwilioFrameSerializer):
            raise TypeError("LatencyTwilioTransport requires LatencyTwilioFrameSerializer")
        super().__init__(websocket, params, **kwargs)
        client = LatencyTwilioWebsocketClient(
            websocket,
            self._callbacks,
            ws_close_timeout=params.ws_close_timeout,
            serializer=serializer,
        )
        self._client = client
        self._input = FastAPIWebsocketInputTransport(self, client, params, name=self._input_name)
        self._output = LatencyTwilioOutputTransport(self, client, params, name=self._output_name)

    def set_latency_event_handler(self, callback: LatencyEventCallback | None) -> None:
        serializer = self._params.serializer
        if isinstance(serializer, LatencyTwilioFrameSerializer):
            serializer.set_event_callback(callback)

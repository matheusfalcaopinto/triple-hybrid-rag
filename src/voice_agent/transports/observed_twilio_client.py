from __future__ import annotations

import base64
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, assert_never, final, override

import anyio
from fastapi import WebSocket
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketCallbacks,
    FastAPIWebsocketClient,
)
from pydantic import BaseModel, ValidationError
from starlette.websockets import WebSocketDisconnect

from voice_agent.processors.runtime_frames import OutputEpoch

from .observed_twilio_models import TrackedOutputSpan
from .observed_twilio_state import TwilioPlaybackObserver

MAX_WRITE_SECONDS: Final = 3.0


class _Event(StrEnum):
    MEDIA = "media"
    MARK = "mark"
    CLEAR = "clear"
    OTHER = "other"


class _MediaPayload(BaseModel):
    payload: str


class _MarkPayload(BaseModel):
    name: str


class _WirePayload(BaseModel):
    event: str | None = None
    media: _MediaPayload | None = None
    mark: _MarkPayload | None = None


@dataclass(frozen=True, slots=True)
class _Message:
    event: _Event
    samples: int = 0
    mark_name: str = ""


@dataclass(frozen=True, slots=True)
class _Attempt:
    message: _Message
    spans: tuple[TrackedOutputSpan, ...] = ()
    clear_epoch: OutputEpoch | None = None


@dataclass(frozen=True, slots=True)
class _ClientBinding:
    observer: TwilioPlaybackObserver
    close_timeout: float


def _parse_message(data: str | bytes) -> _Message:
    if not isinstance(data, str):
        return _Message(_Event.OTHER)
    try:
        payload = _WirePayload.model_validate_json(data)
    except ValidationError:
        return _Message(_Event.OTHER)
    if payload.event is None:
        return _Message(_Event.OTHER)
    try:
        event = _Event(payload.event)
    except ValueError:
        return _Message(_Event.OTHER)
    match event:
        case _Event.MEDIA:
            if payload.media is None:
                return _Message(_Event.OTHER)
            return _Message(event, len(base64.b64decode(payload.media.payload, validate=True)))
        case _Event.MARK:
            return _Message(event, mark_name=payload.mark.name if payload.mark else "")
        case _Event.CLEAR | _Event.OTHER:
            return _Message(event)
        case unreachable:
            assert_never(unreachable)


@final
class ObservedTwilioWebsocketClient(FastAPIWebsocketClient):
    """Serialize output writes and record only successful underlying sends."""

    def __init__(
        self,
        websocket: WebSocket,
        callbacks: FastAPIWebsocketCallbacks,
        binding: _ClientBinding,
    ) -> None:
        super().__init__(websocket, callbacks, ws_close_timeout=binding.close_timeout)
        self.observer: TwilioPlaybackObserver = binding.observer

    @override
    async def send(self, data: str | bytes) -> None:
        async with self.observer.write_lock:
            attempt = self._begin_write(_parse_message(data))
            if attempt is None:
                return
            resolved = False
            try:
                succeeded = await self._send_socket(data)
            except anyio.get_cancelled_exc_class():
                self._finish(attempt, None)
                resolved = True
                raise
            else:
                self._finish(attempt, succeeded)
                resolved = True
            finally:
                if not resolved:
                    self._finish(attempt, None)

    def _begin_write(self, message: _Message) -> _Attempt | None:
        match message.event:
            case _Event.MEDIA:
                spans = self.observer.begin_media(message.samples)
                return _Attempt(message, spans) if spans is not None else None
            case _Event.MARK:
                return _Attempt(message) if self.observer.begin_mark(message.mark_name) else None
            case _Event.CLEAR:
                epoch = self.observer.begin_clear()
                return _Attempt(message, clear_epoch=epoch) if epoch is not None else None
            case _Event.OTHER:
                return _Attempt(message)
            case unreachable:
                assert_never(unreachable)

    async def _send_socket(self, data: str | bytes) -> bool:
        if self.is_closing or not self.is_connected:
            return False
        try:
            with anyio.fail_after(MAX_WRITE_SECONDS):
                if isinstance(data, bytes):
                    await self._websocket.send_bytes(data)
                else:
                    await self._websocket.send_text(data)
        except (OSError, RuntimeError, TimeoutError, WebSocketDisconnect) as error:
            self.observer.last_error = type(error).__name__
            return False
        return True

    def _finish(self, attempt: _Attempt, succeeded: bool | None) -> None:
        match attempt.message.event:
            case _Event.MEDIA:
                self.observer.finish_media(attempt.spans, succeeded)
                transition = self.observer.epoch_transition
                if transition is not None:
                    transition.idle_media_write_finished(
                        tuple(span.samples for span in attempt.spans),
                        succeeded,
                    )
            case _Event.MARK:
                self.observer.finish_mark(attempt.message.mark_name, succeeded)
            case _Event.CLEAR:
                if attempt.clear_epoch is not None:
                    self.observer.finish_clear(attempt.clear_epoch, succeeded)
            case _Event.OTHER:
                return
            case unreachable:
                assert_never(unreachable)

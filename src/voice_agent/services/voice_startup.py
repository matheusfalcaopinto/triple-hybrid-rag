"""Overlap the initial TTS handshake with normal STT pipeline startup.

Only the websocket handshake is prepared early. Pipecat still initializes each
service, starts its receivers and emits its frames at the normal StartFrame
boundary. Omitting ``VoiceStartupOverlap`` retains serial startup for A/B tests.
"""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass
from typing import Any

from loguru import logger
from pipecat.frames.frames import CancelFrame, EndFrame, Frame, StartFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.cartesia.tts import CartesiaTTSService as _CartesiaTTSService


@dataclass(frozen=True)
class _ConnectionResult:
    socket: Any = None
    error: Exception | None = None


class StartupCartesiaTTSService(_CartesiaTTSService):
    """Cartesia TTS with one optional, per-call prepared initial connection.

    The URL and websocket hook follow the installed Pipecat 1.7 adapter. No
    receive tasks, connected events or error frames run during preparation.
    Preparation failures are raised into the normal adapter connection path so
    they remain observable using its normal ErrorFrame/on_connection_error API.
    """

    def __init__(
        self,
        *,
        api_key: str,
        url: str = "wss://api.cartesia.ai/tts/websocket",
        cartesia_version: str = "2026-03-01",
        startup_connect_timeout_secs: float = 5.0,
        **kwargs: Any,
    ) -> None:
        if not math.isfinite(startup_connect_timeout_secs) or startup_connect_timeout_secs <= 0:
            raise ValueError("startup_connect_timeout_secs must be finite and positive")
        super().__init__(api_key=api_key, url=url, cartesia_version=cartesia_version, **kwargs)
        self._startup_uri = f"{url}?api_key={api_key}&cartesia_version={cartesia_version}"
        self._startup_connect_timeout_secs = startup_connect_timeout_secs
        self._prepared_connection: asyncio.Task[_ConnectionResult] | None = None
        self._preparation_started = False
        self._preparation_closed = False

    def prepare_connection(self) -> None:
        """Schedule a handshake after pipeline setup, at most once per service."""
        if self._preparation_started or self._preparation_closed:
            return
        # Access first: fail before constructing a coroutine if setup is absent.
        _ = self.task_manager
        self._prepared_connection = self.create_task(self._prepare_connection())
        self._preparation_started = True

    async def _prepare_connection(self) -> _ConnectionResult:
        started_at = time.monotonic()
        logger.debug("{}: preparing TTS handshake during pipeline startup", self.name)
        try:
            socket = await super()._websocket_connect(
                self._startup_uri, open_timeout=self._startup_connect_timeout_secs
            )
            logger.debug(
                "{}: prepared TTS handshake in {:.3f}s", self.name, time.monotonic() - started_at
            )
            return _ConnectionResult(socket=socket)
        except Exception as error:
            # TaskManager catches and logs raised exceptions. Preserve this
            # error as data until TTS start can report it through the pipeline.
            logger.warning(
                "{}: prepared TTS handshake failed; reporting during TTS start", self.name
            )
            return _ConnectionResult(error=error)

    async def _websocket_connect(self, uri: str, **kwargs: Any) -> Any:
        task = self._prepared_connection
        if task is None:
            return await super()._websocket_connect(uri, **kwargs)
        if uri != self._startup_uri:
            await self.discard_prepared_connection()
            return await super()._websocket_connect(uri, **kwargs)
        try:
            result = await asyncio.shield(task)
        except asyncio.CancelledError:
            await self.discard_prepared_connection()
            raise
        if self._preparation_closed:
            raise asyncio.CancelledError
        # Transfer ownership without an await between removing our reference
        # and returning the socket to Cartesia's normal connection lifecycle.
        self._prepared_connection = None
        if result.error is not None:
            raise result.error
        return result.socket

    async def discard_prepared_connection(self) -> None:
        """Cancel preparation and close only a socket not yet owned by TTS."""
        self._preparation_closed = True
        task = self._prepared_connection
        self._prepared_connection = None
        if task is None:
            return
        if not task.done():
            task.cancel()
        outcomes = await asyncio.gather(task, return_exceptions=True)
        result = outcomes[0]
        if isinstance(result, _ConnectionResult) and result.socket is not None:
            await result.socket.close()

    async def stop(self, frame: EndFrame) -> None:
        try:
            await self.discard_prepared_connection()
        finally:
            await super().stop(frame)

    async def cancel(self, frame: CancelFrame) -> None:
        try:
            await self.discard_prepared_connection()
        finally:
            await super().cancel(frame)

    async def cleanup(self) -> None:
        try:
            await self.discard_prepared_connection()
        finally:
            await super().cleanup()


class VoiceStartupOverlap(FrameProcessor):
    """Place before STT to overlap its startup with a prepared TTS handshake."""

    def __init__(self, tts: StartupCartesiaTTSService) -> None:
        super().__init__()
        self._tts = tts

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if direction is FrameDirection.DOWNSTREAM:
            if isinstance(frame, StartFrame):
                self._tts.prepare_connection()
            elif isinstance(frame, (CancelFrame, EndFrame)):
                await self._tts.discard_prepared_connection()
        await self.push_frame(frame, direction)

    async def cleanup(self) -> None:
        try:
            await self._tts.discard_prepared_connection()
        finally:
            await super().cleanup()

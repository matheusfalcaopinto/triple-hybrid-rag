"""Bounded connection recovery and acknowledged shutdown for Cartesia STT.

The upstream adapter ignores ``flush_done``/``done`` and cancels its receiver
before closing. Keep that receiver alive until Cartesia's documented ``close``
acknowledgment, without delaying cancellation or inventing transcript content.
"""

from __future__ import annotations

import asyncio
import math
from collections import deque
from collections.abc import AsyncGenerator
from typing import Any, Final, override

from loguru import logger
from pipecat.frames.frames import (
    EndFrame,
    Frame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.cartesia.stt import CartesiaSTTService as _CartesiaSTTService
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.protocol import State

from voice_agent.processors.runtime_frames import FinalizeTicket

from .cartesia_stt_receipts import (
    FINALIZE_CONTEXT_METADATA_KEY,
    LATENCY_SEGMENT_KEY,
    AudioSendFailure,
    FinalizeContext,
    FinalizeFailure,
    FinalizeReceipt,
    FinalizeReceiptLedger,
    LatencySnapshot,
    PendingFlush,
)

__all__: Final = [
    "AudioSendFailure",
    "CartesiaSTTService",
    "FINALIZE_CONTEXT_METADATA_KEY",
    "FinalizeContext",
    "FinalizeFailure",
    "FinalizeReceipt",
]


class CartesiaSTTService(_CartesiaSTTService):
    """Preserve provider/model settings while making connection and EOF explicit.

    Provider segmentation, model and audio settings remain unchanged.
    ``wait_for_flush`` acknowledges a submitted VAD stop, not voice playback.
    """

    def __init__(
        self,
        *,
        connect_max_attempts: int = 2,
        connect_timeout_secs: float = 5.0,
        connect_retry_delay_secs: float = 0.25,
        close_ack_timeout_secs: float = 2.0,
        **kwargs: Any,
    ) -> None:
        if not 1 <= connect_max_attempts <= 3:
            raise ValueError("connect_max_attempts must be between 1 and 3")
        for name, value in (
            ("connect_timeout_secs", connect_timeout_secs),
            ("close_ack_timeout_secs", close_ack_timeout_secs),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(connect_retry_delay_secs) or connect_retry_delay_secs < 0:
            raise ValueError("connect_retry_delay_secs must be finite and nonnegative")
        super().__init__(**kwargs)
        self._connect_max_attempts = connect_max_attempts
        self._connect_timeout_secs = connect_timeout_secs
        self._connect_retry_delay_secs = connect_retry_delay_secs
        self._close_ack_timeout_secs = close_ack_timeout_secs
        self._receipts: FinalizeReceiptLedger = FinalizeReceiptLedger()
        self._receiving_connection_generation: int | None = None
        self._close_ack = asyncio.Event()
        self._latency_enabled = False
        self._latency_cycle = 0
        self._latency_speaking = False
        self._latency_reliable = True
        self._latency_generation = 0
        self._latency_flush: asyncio.Future[bool] | None = None
        self._latency_covered_segment: int | None = None
        self._register_event_handler("on_connection_attempt", sync=True)
        self._register_event_handler("on_finalize_submitted", sync=True)
        self._register_event_handler("on_flush_done", sync=True)
        self._register_event_handler("on_finalize_receipt", sync=True)
        self._register_event_handler("on_audio_send_failed", sync=True)
        self._register_event_handler("on_close_done", sync=True)

    @staticmethod
    def _transient_connection_error(error: Exception) -> bool:
        if isinstance(error, InvalidStatus):
            return error.response.status_code >= 500
        return isinstance(error, (TimeoutError, ConnectionError, OSError))

    @override
    async def _websocket_connect(self, uri: str, **kwargs: Any) -> Any:
        kwargs.setdefault("open_timeout", self._connect_timeout_secs)
        for attempt in range(1, self._connect_max_attempts + 1):
            await self._call_event_handler("on_connection_attempt", attempt)
            try:
                socket = await super()._websocket_connect(uri, **kwargs)
                self._receipts.connected()
                self._close_ack.clear()
                return socket
            except Exception as error:
                if (
                    attempt == self._connect_max_attempts
                    or not self._transient_connection_error(error)
                ):
                    self._receipts.fail(FinalizeFailure.CONNECTION_CHANGED)
                    raise
                # Never log the URI, headers or exception text: they may contain credentials.
                logger.warning("Cartesia STT transient connection failure; retrying ({})", attempt)
                await asyncio.sleep(self._connect_retry_delay_secs * attempt)
        raise AssertionError("unreachable")

    @property
    def _pending_flushes(self) -> deque[PendingFlush]:
        return self._receipts.pending_flushes

    @property
    def _last_flush(self) -> asyncio.Future[bool] | None:
        return self._receipts.last_flush

    @property
    def _connection_generation(self) -> int:
        return self._receipts.connection_generation

    def _context_from_frame(self, frame: Frame) -> FinalizeContext | None:
        value = frame.metadata.get(FINALIZE_CONTEXT_METADATA_KEY)
        if value is None:
            return None
        if isinstance(value, FinalizeContext):
            return value
        self._receipts.fail(FinalizeFailure.STALE_IDENTITY)
        return None

    def enable_latency_correlation(self) -> None:
        """Opt in only for the baseline strategy; never supplies MVP provenance."""
        self._latency_enabled = True

    def latency_snapshot(self) -> LatencySnapshot:
        future = self._latency_flush
        acknowledged = future is not None and future.done() and not future.cancelled()
        return LatencySnapshot(
            self._connection_generation,
            self._latency_cycle,
            self._latency_speaking,
            self._latency_reliable and self._receipts.tracking_valid
            and self._latency_generation == self._connection_generation,
            bool(acknowledged and future is not None and future.result()),
            int(self._receipts.segment_sequence),
            self._latency_covered_segment,
        )

    def _latency_voice_started(self) -> None:
        previous = self.latency_snapshot()
        if self._latency_generation != self._connection_generation:
            self._latency_reliable = True
        elif self._latency_cycle and not previous.acknowledged:
            # Untagged provider text cannot safely be assigned across overlapping
            # acoustic cycles. Keep the native timeout until a new connection.
            self._latency_reliable = False
        self._latency_generation = self._connection_generation
        self._latency_cycle += 1
        self._latency_speaking = True
        self._latency_flush = None
        self._latency_covered_segment = None

    @override
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if self._latency_enabled and isinstance(frame, VADUserStartedSpeakingFrame):
            self._latency_voice_started()
        if not isinstance(frame, VADUserStoppedSpeakingFrame):
            await super().process_frame(frame, direction)
            return
        context = self._context_from_frame(frame)
        if context is None:
            if self._latency_enabled:
                self._latency_speaking = False
            finalize_connected = (
                self._websocket is not None and self._websocket.state is State.OPEN
            )
            future = self._receipts.submit(None)
            if self._latency_enabled:
                self._latency_flush = future
            try:
                await super().process_frame(frame, direction)
            except (ConnectionClosed, OSError, TimeoutError):
                self._receipts.fail(FinalizeFailure.SEND_FAILED)
                raise
            if finalize_connected:
                await self._call_event_handler("on_finalize_submitted")
            return
        await super(_CartesiaSTTService, self).process_frame(frame, direction)
        if not self._receipts.accept_context(context):
            return
        _ = self._receipts.submit(context)
        socket = self._websocket
        if socket is None or socket.state is not State.OPEN:
            self._receipts.fail(FinalizeFailure.NO_CONNECTION)
            return
        try:
            await socket.send("finalize")
        except (ConnectionClosed, OSError, TimeoutError):
            self._receipts.fail(FinalizeFailure.SEND_FAILED)
            raise
        await self._call_event_handler("on_finalize_submitted")

    @override
    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        if self._websocket is None or self._websocket.state is not State.OPEN:
            await self._connect()
        socket = self._websocket
        if socket is None:
            no_socket_failure: AudioSendFailure = self._receipts.fail_audio_send(len(audio))
            await self._call_event_handler("on_audio_send_failed", no_socket_failure)
            yield None
            return
        try:
            await socket.send(audio)
        except (ConnectionClosed, OSError, TimeoutError):
            send_failure: AudioSendFailure = self._receipts.fail_audio_send(len(audio))
            await self._call_event_handler("on_audio_send_failed", send_failure)
            logger.warning("Cartesia STT audio send failed; finalize readiness unavailable")
        yield None

    async def wait_for_flush(self, timeout: float = 2.0) -> bool:
        """Wait for the latest submitted VAD stop's actual ``flush_done``.

        False means no request, connection change or timeout, never an invented
        successful acknowledgment. A timed-out waiter does not cancel the ACK.
        """
        return await self._receipts.wait_for_flush(timeout)

    async def wait_for_finalize_receipt(
        self,
        ticket: FinalizeTicket,
        timeout: float = 2.0,
    ) -> FinalizeReceipt | None:
        """Wait for this exact ticket; timeout leaves its FIFO ACK assignment intact."""
        return await self._receipts.wait_for_receipt(ticket, timeout)

    @override
    async def _receive_messages(self) -> None:
        self._receiving_connection_generation = self._receipts.connection_generation
        try:
            await super()._receive_messages()
        finally:
            self._receiving_connection_generation = None

    @override
    async def _process_response(self, data: dict[str, Any]) -> None:
        if data.get("type") == "transcript":
            receiving_generation = self._receiving_connection_generation
            if self._latency_enabled and data.get("text"):
                if self.latency_snapshot().acknowledged:
                    # Any text after its flush watermark invalidates that ACK.
                    self._latency_reliable = False
                if (
                    data.get("is_final") is True
                    and receiving_generation == self._connection_generation
                    and self.latency_snapshot().reliable
                    and self._latency_cycle
                ):
                    data = {**data, LATENCY_SEGMENT_KEY: (
                        self._connection_generation, self._latency_cycle,
                        int(self._receipts.segment_sequence) + 1,
                    )}
            await super()._process_response(data)
            text = data.get("text")
            if (
                receiving_generation == self._receipts.connection_generation
                and data.get("is_final") is True
                and isinstance(text, str)
                and text
            ):
                self._receipts.note_final_segment()
        elif data.get("type") == "flush_done":
            receiving_generation = self._receiving_connection_generation
            if receiving_generation is None:
                self._receipts.fail(FinalizeFailure.UNATTRIBUTABLE_ACK)
                await self._call_event_handler("on_flush_done", data)
                return
            if receiving_generation != self._receipts.connection_generation:
                await self._call_event_handler("on_flush_done", data)
                return
            receipt = self._receipts.acknowledge()
            if self._latency_enabled and self.latency_snapshot().acknowledged:
                self._latency_covered_segment = int(self._receipts.segment_sequence)
            if receipt is not None:
                await self._call_event_handler("on_finalize_receipt", receipt)
            await self._call_event_handler("on_flush_done", data)
        elif data.get("type") == "done":
            self._close_ack.set()
            await self._call_event_handler("on_close_done", data)
        else:
            if self._latency_enabled and data.get("type") == "error":
                self._latency_reliable = False
            await super()._process_response(data)

    @override
    async def stop(self, frame: EndFrame) -> None:
        socket = self._websocket
        if socket is not None and socket.state is State.OPEN and self._receive_task:
            self._disconnecting = True
            self._close_ack.clear()
            try:
                await socket.send("close")
                await asyncio.wait_for(self._close_ack.wait(), self._close_ack_timeout_secs)
            except Exception:
                logger.warning("Cartesia STT close acknowledgment unavailable; closing connection")
        await super().stop(frame)

    @override
    async def _disconnect_websocket(self) -> None:
        socket = self._websocket
        try:
            if socket is not None:
                await socket.close()
        finally:
            if self._websocket is socket:
                self._websocket = None
            self._receipts.disconnected()
            await self._call_event_handler("on_disconnected")

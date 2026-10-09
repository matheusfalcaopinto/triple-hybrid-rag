from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Final

from voice_agent.processors.runtime_frames import (
    EdgeSequence,
    FinalizeTicket,
    SampleIndex,
    SegmentSequence,
    SttConnectionId,
)

FINALIZE_CONTEXT_METADATA_KEY: Final = "voice_runtime_finalize_context"
MAX_PENDING_FLUSHES: Final = 64
MAX_RECEIPT_HISTORY: Final = 128
LATENCY_SEGMENT_KEY: Final = "voice_latency_segment"


@dataclass(frozen=True, slots=True)
class LatencySnapshot:
    """Conservative baseline fence; a flush ACK is not a semantic verdict."""

    generation: int
    cycle: int
    speaking: bool
    reliable: bool
    acknowledged: bool
    segment_sequence: int
    covered_segment_sequence: int | None


@dataclass(frozen=True, slots=True)
class FinalizeContext:
    """Task-4 identity attached to the upstream VAD stop frame metadata."""

    ticket: FinalizeTicket
    edge: EdgeSequence
    sample_watermark: SampleIndex


class FinalizeFailure(StrEnum):
    SEND_FAILED = "send_failed"
    AUDIO_SEND_FAILED = "audio_send_failed"
    CONNECTION_CHANGED = "connection_changed"
    OVERFLOW = "overflow"
    UNATTRIBUTABLE_ACK = "unattributable_ack"
    NO_CONNECTION = "no_connection"
    STALE_IDENTITY = "stale_identity"


@dataclass(frozen=True, slots=True)
class FinalizeReceipt:
    """Connection-scoped transport ACK and the text/sample watermarks it covered."""

    ticket: FinalizeTicket
    edge: EdgeSequence
    sample_watermark: SampleIndex
    covered_segment_sequence: SegmentSequence
    connection_generation: int
    ready: bool
    failure: FinalizeFailure | None = None


@dataclass(frozen=True, slots=True)
class AudioSendFailure:
    """Sanitized evidence that an upstream audio send did not complete."""

    connection: SttConnectionId | None
    sample_watermark: SampleIndex | None
    connection_generation: int
    attempted_bytes: int


@dataclass(frozen=True, slots=True)
class PendingFlush:
    legacy_future: asyncio.Future[bool]
    receipt_future: asyncio.Future[FinalizeReceipt] | None
    context: FinalizeContext | None
    connection_generation: int


class FinalizeReceiptLedger:
    """Own bounded FIFO ACK attribution and connection-scoped receipt readiness."""

    def __init__(self) -> None:
        self.pending_flushes: deque[PendingFlush] = deque()
        self.receipt_futures: dict[FinalizeTicket, asyncio.Future[FinalizeReceipt]] = {}
        self.last_flush: asyncio.Future[bool] | None = None
        self.last_context: FinalizeContext | None = None
        self.active_connection: SttConnectionId | None = None
        self.last_sample_watermark: SampleIndex | None = None
        self.require_new_connection_identity: bool = False
        self.connection_generation: int = 0
        self.segment_sequence: SegmentSequence = SegmentSequence(0)
        self.tracking_valid: bool = True
        self.last_failure: FinalizeFailure | None = None

    def connected(self) -> None:
        self.resolve_pending(False, FinalizeFailure.CONNECTION_CHANGED)
        self.require_new_connection_identity = self.active_connection is not None
        self.connection_generation += 1
        self.segment_sequence = SegmentSequence(0)
        self.last_flush = None
        self.tracking_valid = True
        self.last_failure = None

    def fail(self, failure: FinalizeFailure) -> None:
        self.tracking_valid = False
        self.last_failure = failure
        self.resolve_pending(False, failure)

    def disconnected(self) -> None:
        self.fail(FinalizeFailure.CONNECTION_CHANGED)

    def accept_context(self, context: FinalizeContext) -> bool:
        previous = self.last_context
        if previous is not None:
            if context.edge == previous.edge and context.ticket == previous.ticket:
                return False
            if (
                context.edge <= previous.edge
                or context.ticket.sequence <= previous.ticket.sequence
                or context.ticket.cycle <= previous.ticket.cycle
            ):
                self.fail(FinalizeFailure.STALE_IDENTITY)
                return False
        if self.active_connection is None:
            self.active_connection = context.ticket.connection
        elif self.require_new_connection_identity:
            if context.ticket.connection <= self.active_connection:
                self.fail(FinalizeFailure.STALE_IDENTITY)
                return False
            self.active_connection = context.ticket.connection
            self.require_new_connection_identity = False
        elif context.ticket.connection != self.active_connection:
            self.fail(FinalizeFailure.STALE_IDENTITY)
            return False
        if (
            self.last_sample_watermark is not None
            and context.sample_watermark < self.last_sample_watermark
        ):
            self.fail(FinalizeFailure.STALE_IDENTITY)
            return False
        self.last_context = context
        self.last_sample_watermark = context.sample_watermark
        return True

    def submit(self, context: FinalizeContext | None) -> asyncio.Future[bool]:
        if len(self.pending_flushes) >= MAX_PENDING_FLUSHES:
            self.fail(FinalizeFailure.OVERFLOW)
        legacy_future = asyncio.get_running_loop().create_future()
        receipt_future = asyncio.get_running_loop().create_future() if context else None
        self.last_flush = legacy_future
        if context is not None and receipt_future is not None:
            while len(self.receipt_futures) >= MAX_RECEIPT_HISTORY:
                del self.receipt_futures[next(iter(self.receipt_futures))]
            self.receipt_futures[context.ticket] = receipt_future
        pending = PendingFlush(
            legacy_future, receipt_future, context, self.connection_generation,
        )
        if self.tracking_valid:
            self.pending_flushes.append(pending)
        else:
            self._complete(
                pending,
                False,
                self.last_failure or FinalizeFailure.UNATTRIBUTABLE_ACK,
            )
        return legacy_future

    def fail_audio_send(self, attempted_bytes: int) -> AudioSendFailure:
        self.fail(FinalizeFailure.AUDIO_SEND_FAILED)
        return AudioSendFailure(
            self.active_connection,
            self.last_sample_watermark,
            self.connection_generation,
            attempted_bytes,
        )

    def note_final_segment(self) -> None:
        self.segment_sequence = SegmentSequence(self.segment_sequence + 1)

    def acknowledge(self) -> FinalizeReceipt | None:
        if not self.pending_flushes:
            self.fail(FinalizeFailure.UNATTRIBUTABLE_ACK)
            return None
        pending = self.pending_flushes.popleft()
        ready = self.tracking_valid and (
            pending.connection_generation == self.connection_generation
        )
        failure = None if ready else (
            self.last_failure or FinalizeFailure.CONNECTION_CHANGED
        )
        self._complete(pending, ready, failure)
        if ready and pending.receipt_future is not None:
            return pending.receipt_future.result()
        return None

    async def wait_for_flush(self, timeout: float) -> bool:
        future = self.last_flush
        if future is None:
            return False
        try:
            return await asyncio.wait_for(asyncio.shield(future), timeout)
        except asyncio.TimeoutError:
            return False

    async def wait_for_receipt(
        self,
        ticket: FinalizeTicket,
        timeout: float,
    ) -> FinalizeReceipt | None:
        future = self.receipt_futures.get(ticket)
        if future is None:
            return None
        try:
            receipt = await asyncio.wait_for(asyncio.shield(future), timeout)
        except asyncio.TimeoutError:
            return None
        if receipt.connection_generation != self.connection_generation:
            return replace(receipt, ready=False, failure=FinalizeFailure.CONNECTION_CHANGED)
        if receipt.ready and not self.tracking_valid:
            return replace(
                receipt,
                ready=False,
                failure=self.last_failure or FinalizeFailure.UNATTRIBUTABLE_ACK,
            )
        return receipt

    def resolve_pending(
        self,
        result: bool,
        failure: FinalizeFailure | None = None,
    ) -> None:
        while self.pending_flushes:
            self._complete(self.pending_flushes.popleft(), result, failure)

    def _complete(
        self,
        pending: PendingFlush,
        result: bool,
        failure: FinalizeFailure | None,
    ) -> None:
        if not pending.legacy_future.done():
            pending.legacy_future.set_result(result)
        if pending.context is None or pending.receipt_future is None:
            return
        if not pending.receipt_future.done():
            context = pending.context
            pending.receipt_future.set_result(FinalizeReceipt(
                context.ticket,
                context.edge,
                context.sample_watermark,
                self.segment_sequence,
                pending.connection_generation,
                result,
                failure,
            ))

"""Baseline turn latency improvement with native timeout as a conservative fallback.

Cartesia final segments remain ``finalized=False``. A single, drained acoustic
cycle may skip the timeout only after its FIFO flush ACK and Smart Turn verdict.
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import Any, override

from pipecat.audio.turn.base_turn_analyzer import BaseTurnAnalyzer
from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.turns.types import ProcessFrameResult
from pipecat.turns.user_stop.turn_analyzer_user_turn_stop_strategy import (
    TurnAnalyzerUserTurnStopStrategy,
)

from voice_agent.services.cartesia_stt import CartesiaSTTService
from voice_agent.services.cartesia_stt_receipts import LATENCY_SEGMENT_KEY

_EVALUATION: ContextVar[tuple[int, int] | None] = ContextVar(
    "baseline_turn_evaluation", default=None,
)


class CorrelatedTurnStopStrategy(TurnAnalyzerUserTurnStopStrategy):
    """Preserve same-cycle analysis across transcription-driven logical starts."""

    def __init__(
        self, *, turn_analyzer: BaseTurnAnalyzer, stt: CartesiaSTTService, **kwargs: Any,
    ) -> None:
        super().__init__(turn_analyzer=turn_analyzer, **kwargs)
        self._stt = stt
        self._cycle = 0
        self._cycle_generation = stt.latency_snapshot().generation
        self._semantic_identity: tuple[int, int] | None = None
        self._seen_segment: tuple[int, int, int] | None = None
        self._released_identity: tuple[int, int] | None = None
        self._logical_turn_active = False
        stt.enable_latency_correlation()
        stt.add_event_handler("on_flush_done", self._on_flush_done)

    @property
    def _identity(self) -> tuple[int, int]:
        return self._cycle_generation, self._cycle

    @override
    async def cleanup(self) -> None:
        self._stt.remove_event_handler("on_flush_done", self._on_flush_done)
        await super().cleanup()

    @override
    async def handle_user_turn_started(self) -> None:
        self._logical_turn_active = True
        previous_release = self._released_identity
        self._released_identity = None
        snapshot = self._stt.latency_snapshot()
        if (
            self._cycle > 0
            and self._cycle_generation == snapshot.generation
            and previous_release != self._identity
            and (self._vad_stopped or self._vad_user_speaking)
        ):
            # This is a logical boundary caused by text for speech already seen.
            # Retain COMPLETE/INCOMPLETE and the original absolute p99 deadline.
            self._text = ""
            return
        self._semantic_identity = None
        self._seen_segment = None
        await super().handle_user_turn_started()

    @override
    async def handle_user_turn_stopped(self) -> None:
        self._logical_turn_active = False
        self._semantic_identity = None
        self._seen_segment = None
        await super().handle_user_turn_stopped()

    @override
    async def process_frame(self, frame: Frame) -> ProcessFrameResult:
        if isinstance(frame, VADUserStartedSpeakingFrame):
            self._cycle += 1
            self._cycle_generation = self._stt.latency_snapshot().generation
            self._semantic_identity = None
            self._seen_segment = None
        elif isinstance(frame, TranscriptionFrame):
            result = frame.result
            self._seen_segment = (
                result.get(LATENCY_SEGMENT_KEY) if isinstance(result, dict) else None
            )
        elif isinstance(frame, InterimTranscriptionFrame):
            self._seen_segment = None
        analyzer_frame = isinstance(frame, (InputAudioRawFrame, VADUserStoppedSpeakingFrame))
        token = _EVALUATION.set(self._identity if analyzer_frame else None)
        try:
            result = await super().process_frame(frame)
            if isinstance(frame, TranscriptionFrame):
                # ACK may arrive before the downstream aggregator consumes text.
                await self._maybe_trigger_user_turn_stopped()
            return result
        finally:
            _EVALUATION.reset(token)

    async def _on_flush_done(self, _service: CartesiaSTTService, _data: dict[str, Any]) -> None:
        await self._maybe_trigger_user_turn_stopped()

    @override
    async def _timeout_handler(self, timeout: float) -> None:
        # Native create_task inherits contextvars from the analysis frame. A
        # timeout is only fallback timing evidence, never a fresh model verdict.
        token = _EVALUATION.set(None)
        try:
            await super()._timeout_handler(timeout)
        finally:
            _EVALUATION.reset(token)

    @override
    async def _maybe_trigger_user_turn_stopped(self) -> None:
        snapshot = self._stt.latency_snapshot()
        evaluation = _EVALUATION.get()
        if evaluation is not None:
            if evaluation != self._identity or evaluation[0] != snapshot.generation:
                # A VAD start/reconnect superseded the awaited model result.
                self._turn_complete = False
                return
            if self._turn_complete and not self._vad_user_speaking:
                self._semantic_identity = evaluation
        if self._vad_user_speaking or snapshot.speaking or not self._logical_turn_active:
            return
        ready = (
            self._turn_complete
            and bool(self._text.strip())
            and self._semantic_identity == self._identity
            and self._identity == (snapshot.generation, snapshot.cycle)
            and snapshot.reliable
            and not snapshot.speaking
            and snapshot.acknowledged
            and snapshot.covered_segment_sequence == snapshot.segment_sequence
            and self._seen_segment == (
                snapshot.generation, snapshot.cycle, snapshot.covered_segment_sequence,
            )
        )
        if ready:
            # Do not await timer cancellation between the readiness snapshot
            # and inference. The controller's stopped callback resets/cancels it;
            # release deduplication also fences a concurrent timer callback.
            await self.trigger_user_turn_stopped()
        else:
            await super()._maybe_trigger_user_turn_stopped()

    @override
    async def trigger_user_turn_stopped(self) -> None:
        if (
            not self._logical_turn_active or self._vad_user_speaking
            or self._stt.latency_snapshot().speaking
            or self._released_identity == self._identity
        ):
            return
        self._released_identity = self._identity
        identity = self._identity
        await self.trigger_user_turn_inference_triggered()
        if self._identity == identity and not self._stt.latency_snapshot().speaking:
            await self.trigger_user_turn_finalized()

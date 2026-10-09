from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Final, override

from pipecat.audio.turn.base_turn_analyzer import BaseTurnAnalyzer
from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.turns.types import ProcessFrameResult
from pipecat.turns.user_stop.turn_analyzer_user_turn_stop_strategy import (
    TurnAnalyzerUserTurnStopStrategy,
)
from pipecat.utils.asyncio.task_manager import BaseTaskManager

from voice_agent.processors.runtime_frames import (
    AcousticCycleId,
    ContextRevision,
    LogicalTurnId,
    TurnState,
)
from voice_agent.services.cartesia_stt_receipts import FinalizeReceipt

type _CycleIdentity = tuple[LogicalTurnId, AcousticCycleId]


@dataclass(frozen=True, slots=True)
class TurnReadinessSnapshot:
    state: TurnState
    connection_generation: int


@dataclass(frozen=True, slots=True)
class TurnStopStrategyOptions:
    """Native Pipecat options retained by the correlated strategy."""

    wait_for_transcript: bool = True
    enable_user_speaking_frames: bool = True
    name: str | None = None
    task_manager: BaseTaskManager | None = None


@dataclass(frozen=True, slots=True)
class _ReleaseSnapshot:
    turn: LogicalTurnId
    cycle: AcousticCycleId
    revision: ContextRevision


_ACTIVE_CYCLE: Final[ContextVar[_CycleIdentity | None]] = ContextVar(
    "voice_runtime_active_turn_cycle", default=None,
)
_ANALYZER_EVALUATION: Final[ContextVar[bool]] = ContextVar(
    "voice_runtime_analyzer_evaluation", default=False,
)


class CurrentCycleTurnStopStrategy(TurnAnalyzerUserTurnStopStrategy):
    """Gate native turn releases against the current text and finalize receipt."""

    def __init__(
        self,
        *,
        turn_analyzer: BaseTurnAnalyzer,
        readiness_snapshot: Callable[[], TurnReadinessSnapshot],
        options: TurnStopStrategyOptions | None = None,
    ) -> None:
        native_options = options if options is not None else TurnStopStrategyOptions()
        super().__init__(
            turn_analyzer=turn_analyzer,
            wait_for_transcript=native_options.wait_for_transcript,
            enable_user_speaking_frames=native_options.enable_user_speaking_frames,
            name=native_options.name,
            task_manager=native_options.task_manager,
        )
        self._readiness_snapshot: Callable[[], TurnReadinessSnapshot] = readiness_snapshot
        self._receipt: FinalizeReceipt | None = None
        self._native_complete_cycle: _CycleIdentity | None = None
        self._last_inference_snapshot: _ReleaseSnapshot | None = None
        self._pending_stopped_snapshot: _ReleaseSnapshot | None = None
        self._last_stopped_snapshot: _ReleaseSnapshot | None = None

    @override
    async def process_frame(self, frame: Frame) -> ProcessFrameResult:
        before = self._readiness_snapshot()
        cycle = self._cycle_identity(before.state)
        cycle_token = _ACTIVE_CYCLE.set(cycle)
        analyzer_frame = isinstance(frame, (InputAudioRawFrame, VADUserStoppedSpeakingFrame))
        analyzer_token = _ANALYZER_EVALUATION.set(analyzer_frame)
        if isinstance(frame, VADUserStartedSpeakingFrame):
            self._native_complete_cycle = None
            self._receipt = None
            self._pending_stopped_snapshot = None
        try:
            result = await super().process_frame(frame)
        finally:
            _ANALYZER_EVALUATION.reset(analyzer_token)
            _ACTIVE_CYCLE.reset(cycle_token)

        current = self._readiness_snapshot()
        if cycle != self._cycle_identity(current.state):
            if self._native_complete_cycle == cycle:
                self._native_complete_cycle = None
        elif (
            not analyzer_frame
            and self._turn_complete
            and not self._vad_stopped
            and not self._vad_user_speaking
        ):
            self._native_complete_cycle = cycle
        return result

    @override
    async def handle_user_turn_started(self) -> None:
        self._native_complete_cycle = None
        self._receipt = None
        self._pending_stopped_snapshot = None
        await super().handle_user_turn_started()

    @override
    async def handle_user_turn_stopped(self) -> None:
        self._native_complete_cycle = None
        self._receipt = None
        self._pending_stopped_snapshot = None
        await super().handle_user_turn_stopped()

    @override
    async def _maybe_trigger_user_turn_stopped(self) -> None:
        snapshot = self._readiness_snapshot()
        cycle = self._active_cycle(snapshot.state)
        if not self._turn_complete or not self._is_current_cycle(snapshot, cycle):
            return
        if _ANALYZER_EVALUATION.get():
            self._native_complete_cycle = cycle
        if self._native_complete_cycle != cycle:
            return
        release = self._release_snapshot(snapshot, cycle)
        if release is None:
            return
        if self._has_current_ready_receipt(snapshot):
            await self.trigger_user_turn_stopped()
            return
        await super()._maybe_trigger_user_turn_stopped()

    async def notify_finalize_receipt(self, receipt: FinalizeReceipt) -> None:
        """Accept an exact current receipt and recheck an already-complete turn."""
        snapshot = self._readiness_snapshot()
        if not self._receipt_matches_current_ticket(receipt, snapshot):
            return
        self._receipt = receipt
        await self._maybe_trigger_user_turn_stopped()

    @override
    async def trigger_user_turn_inference_triggered(self) -> None:
        snapshot = self._readiness_snapshot()
        cycle = self._active_cycle(snapshot.state)
        release = self._release_snapshot(snapshot, cycle)
        if release is None or release == self._last_inference_snapshot:
            return
        self._last_inference_snapshot = release
        self._pending_stopped_snapshot = release
        await super().trigger_user_turn_inference_triggered()

    @override
    async def trigger_user_turn_finalized(self) -> None:
        snapshot = self._readiness_snapshot()
        cycle = self._active_cycle(snapshot.state)
        release = self._release_snapshot(snapshot, cycle)
        if (
            release is None
            or release != self._pending_stopped_snapshot
            or release == self._last_stopped_snapshot
        ):
            return
        self._last_stopped_snapshot = release
        await super().trigger_user_turn_finalized()

    def _release_snapshot(
        self,
        snapshot: TurnReadinessSnapshot,
        cycle: _CycleIdentity,
    ) -> _ReleaseSnapshot | None:
        state = snapshot.state
        if (
            not self._turn_complete
            or self._native_complete_cycle != cycle
            or not self._is_current_cycle(snapshot, cycle)
            or state.committed
            or not any(segment.text.strip() for segment in state.segments)
            or self._has_known_input_gap(snapshot)
        ):
            return None
        return _ReleaseSnapshot(state.turn, state.cycle, state.revision)

    def _has_current_ready_receipt(self, snapshot: TurnReadinessSnapshot) -> bool:
        receipt = self._receipt
        state = snapshot.state
        return (
            receipt is not None
            and receipt.ready
            and receipt.failure is None
            and state.last_finalize is not None
            and receipt.ticket == state.last_finalize
            and receipt.ticket.connection == state.connection
            and receipt.ticket.cycle == state.cycle
            and receipt.connection_generation == snapshot.connection_generation
            and receipt.covered_segment_sequence == state.last_segment
        )

    def _has_known_input_gap(self, snapshot: TurnReadinessSnapshot) -> bool:
        receipt = self._receipt
        state = snapshot.state
        return (
            receipt is not None
            and receipt.ready
            and receipt.failure is None
            and state.last_finalize is not None
            and receipt.ticket == state.last_finalize
            and receipt.connection_generation == snapshot.connection_generation
            and receipt.covered_segment_sequence != state.last_segment
        )

    def _receipt_matches_current_ticket(
        self,
        receipt: FinalizeReceipt,
        snapshot: TurnReadinessSnapshot,
    ) -> bool:
        state = snapshot.state
        return (
            state.last_finalize is not None
            and receipt.ticket == state.last_finalize
            and receipt.ticket.connection == state.connection
            and receipt.ticket.cycle == state.cycle
            and receipt.connection_generation == snapshot.connection_generation
        )

    def _is_current_cycle(
        self,
        snapshot: TurnReadinessSnapshot,
        cycle: _CycleIdentity,
    ) -> bool:
        state = snapshot.state
        return (
            cycle == self._cycle_identity(state)
            and not state.speaking
            and not state.abstained
            and bool(state.turn)
        )

    def _active_cycle(self, state: TurnState) -> _CycleIdentity:
        cycle = _ACTIVE_CYCLE.get()
        return cycle if cycle is not None else self._cycle_identity(state)

    def _cycle_identity(self, state: TurnState) -> _CycleIdentity:
        return state.turn, state.cycle

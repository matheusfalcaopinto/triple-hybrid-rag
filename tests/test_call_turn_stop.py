from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import override

import anyio
import pytest
from pipecat.audio.turn.base_turn_analyzer import BaseTurnAnalyzer, BaseTurnParams, EndOfTurnState
from pipecat.frames.frames import (
    InputAudioRawFrame,
    TranscriptionFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import MetricsData
from pipecat.turns.user_stop.base_user_turn_stop_strategy import UserTurnStoppedParams
from pipecat.utils.asyncio.task_manager import TaskManager

from voice_agent.processors.call_turn_stop import (
    CurrentCycleTurnStopStrategy,
    TurnReadinessSnapshot,
    TurnStopStrategyOptions,
)
from voice_agent.processors.runtime_frames import (
    CallId,
    CallScope,
    ClockStamp,
    EdgeSequence,
    FinalSegment,
    MonotonicNs,
    RunId,
    SampleIndex,
    SegmentSequence,
    StreamId,
    SttConnectionId,
    TurnState,
    VoiceStarted,
    VoiceStopped,
    WallNs,
    advance,
)
from voice_agent.services.cartesia_stt_receipts import FinalizeReceipt


class _FakeAnalyzer(BaseTurnAnalyzer):
    def __init__(
        self,
        result: EndOfTurnState,
        gate: _AnalysisGate,
    ) -> None:
        super().__init__()
        self._result: EndOfTurnState = result
        self._gate: _AnalysisGate = gate

    @property
    @override
    def speech_triggered(self) -> bool:
        return False

    @property
    @override
    def params(self) -> BaseTurnParams:
        return BaseTurnParams()

    @override
    def append_audio(self, buffer: bytes, is_speech: bool) -> EndOfTurnState:
        return self._result

    @override
    async def analyze_end_of_turn(self) -> tuple[EndOfTurnState, MetricsData | None]:
        if self._gate.entered is not None:
            self._gate.entered.set()
        if self._gate.resume is not None:
            await self._gate.resume.wait()
        return self._result, None

    @override
    def clear(self) -> None:
        return None


@dataclass(frozen=True, slots=True)
class _AnalysisGate:
    entered: anyio.Event | None = None
    resume: anyio.Event | None = None


class _Readiness:
    def __init__(self, state: TurnState, connection_generation: int = 1) -> None:
        self.current: TurnReadinessSnapshot = TurnReadinessSnapshot(state, connection_generation)

    def __call__(self) -> TurnReadinessSnapshot:
        return self.current


def _stamp() -> ClockStamp:
    return ClockStamp(MonotonicNs(1_000), WallNs(-10_000), SampleIndex(0))


def _stopped_state(text: str = "") -> TurnState:
    state = TurnState(CallScope(RunId("run"), CallId("call"), StreamId("stream")))
    state = advance(state, VoiceStarted(EdgeSequence(1), SttConnectionId(1), _stamp())).state
    state = advance(state, VoiceStopped(EdgeSequence(2), state.cycle, _stamp())).state
    if text:
        state = advance(state, FinalSegment(
            SttConnectionId(1), state.cycle, SegmentSequence(1), text,
        )).state
    return state


def _next_speaking_cycle(state: TurnState) -> TurnState:
    return advance(state, VoiceStarted(
        EdgeSequence(state.last_edge + 1), state.connection, _stamp(),
    )).state


def _receipt(state: TurnState) -> FinalizeReceipt:
    assert state.last_finalize is not None
    return FinalizeReceipt(
        state.last_finalize, state.last_edge, SampleIndex(160),
        state.last_segment, 1, True, None,
    )


def _strategy(
    result: EndOfTurnState,
    readiness: _Readiness,
    *,
    analysis_gate: _AnalysisGate | None = None,
) -> CurrentCycleTurnStopStrategy:
    return CurrentCycleTurnStopStrategy(
        turn_analyzer=_FakeAnalyzer(result, analysis_gate or _AnalysisGate()),
        readiness_snapshot=readiness,
    )


def _listen(strategy: CurrentCycleTurnStopStrategy) -> list[str]:
    events: list[str] = []

    async def on_inference(_strategy: CurrentCycleTurnStopStrategy) -> None:
        events.append("inference")

    async def on_stopped(
        _strategy: CurrentCycleTurnStopStrategy,
        _params: UserTurnStoppedParams,
    ) -> None:
        events.append("stopped")

    strategy.add_event_handler("on_user_turn_inference_triggered", on_inference)
    strategy.add_event_handler("on_user_turn_stopped", on_stopped)
    return events


def _audio() -> InputAudioRawFrame:
    return InputAudioRawFrame(audio=b"\x00\x00", sample_rate=8000, num_channels=1)


@pytest.mark.asyncio
async def test_current_ready_complete_cycle_releases_once_without_redundant_wait() -> None:
    state = _stopped_state("Leia o ")
    state = advance(state, FinalSegment(
        SttConnectionId(1), state.cycle, SegmentSequence(2), "bloco C",
    )).state
    readiness = _Readiness(state)
    strategy = _strategy(EndOfTurnState.COMPLETE, readiness)
    events = _listen(strategy)

    _ = await strategy.process_frame(_audio())
    assert events == []

    await strategy.notify_finalize_receipt(_receipt(state))
    await strategy.notify_finalize_receipt(_receipt(state))

    assert events == ["inference", "stopped"]
    assert "".join(segment.text for segment in state.segments) == "Leia o bloco C"


@pytest.mark.asyncio
async def test_new_voice_late_text_missing_ack_and_stale_prediction_do_not_release_wrong_cycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _stopped_state()
    readiness = _Readiness(state)
    entered = anyio.Event()
    resume = anyio.Event()
    stale_strategy = _strategy(
        EndOfTurnState.COMPLETE,
        readiness,
        analysis_gate=_AnalysisGate(entered, resume),
    )
    stale_events = _listen(stale_strategy)

    async with anyio.create_task_group() as task_group:
        _ = task_group.start_soon(stale_strategy.process_frame, _audio())
        await entered.wait()
        readiness.current = TurnReadinessSnapshot(_next_speaking_cycle(state), 1)
        resume.set()

    assert stale_events == []
    resumed = advance(
        readiness.current.state,
        VoiceStopped(EdgeSequence(4), readiness.current.state.cycle, _stamp()),
    ).state
    resumed = advance(resumed, FinalSegment(
        SttConnectionId(1), resumed.cycle, SegmentSequence(2), "pedido tardio",
    )).state
    readiness.current = TurnReadinessSnapshot(resumed, 1)
    await stale_strategy.notify_finalize_receipt(_receipt(state))
    assert stale_events == []

    fallback_readiness = _Readiness(resumed)
    monkeypatch.setattr(time, "time", lambda: 10.0)
    fallback_strategy = CurrentCycleTurnStopStrategy(
        turn_analyzer=_FakeAnalyzer(EndOfTurnState.COMPLETE, _AnalysisGate()),
        readiness_snapshot=fallback_readiness,
        options=TurnStopStrategyOptions(task_manager=TaskManager()),
    )
    fallback_events = _listen(fallback_strategy)
    _ = await fallback_strategy.process_frame(VADUserStoppedSpeakingFrame(
        stop_secs=0.0,
        timestamp=10.0,
    ))
    _ = await fallback_strategy.process_frame(_audio())
    _ = await fallback_strategy.process_frame(TranscriptionFrame(
        text="pedido tardio", user_id="caller", timestamp="", finalized=True,
    ))
    await fallback_strategy.cleanup()

    assert fallback_events == ["inference", "stopped"]


@pytest.mark.asyncio
async def test_new_voice_during_inference_invalidates_stopped_release() -> None:
    state = _stopped_state("sim")
    readiness = _Readiness(state)
    strategy = _strategy(EndOfTurnState.COMPLETE, readiness)
    events: list[str] = []

    async def start_new_voice(_strategy: CurrentCycleTurnStopStrategy) -> None:
        events.append("inference")
        readiness.current = TurnReadinessSnapshot(_next_speaking_cycle(state), 1)

    async def record_stopped(
        _strategy: CurrentCycleTurnStopStrategy,
        _params: UserTurnStoppedParams,
    ) -> None:
        events.append("stopped")

    strategy.add_event_handler("on_user_turn_inference_triggered", start_new_voice)
    strategy.add_event_handler("on_user_turn_stopped", record_stopped)
    await strategy.notify_finalize_receipt(_receipt(state))
    _ = await strategy.process_frame(_audio())

    assert events == ["inference"]


@pytest.mark.asyncio
async def test_missing_text_and_incomplete_prediction_do_not_release() -> None:
    empty_state = _stopped_state()
    empty_readiness = _Readiness(empty_state)
    empty_strategy = _strategy(EndOfTurnState.COMPLETE, empty_readiness)
    empty_events = _listen(empty_strategy)
    _ = await empty_strategy.process_frame(_audio())
    await empty_strategy.notify_finalize_receipt(_receipt(empty_state))

    complete_state = _stopped_state("texto")
    incomplete_readiness = _Readiness(complete_state)
    incomplete_strategy = _strategy(EndOfTurnState.INCOMPLETE, incomplete_readiness)
    incomplete_events = _listen(incomplete_strategy)
    await incomplete_strategy.notify_finalize_receipt(_receipt(complete_state))
    _ = await incomplete_strategy.process_frame(_audio())

    assert empty_events == []
    assert incomplete_events == []


@pytest.mark.asyncio
async def test_stale_receipt_and_known_input_gap_do_not_fast_release() -> None:
    stale_state = _stopped_state("texto atual")
    readiness = _Readiness(stale_state)
    stale_strategy = _strategy(EndOfTurnState.COMPLETE, readiness)
    stale_events = _listen(stale_strategy)
    old_receipt = _receipt(stale_state)
    newer_cycle = _next_speaking_cycle(stale_state)
    current = advance(
        newer_cycle,
        VoiceStopped(EdgeSequence(4), newer_cycle.cycle, _stamp()),
    ).state
    current = advance(current, FinalSegment(
        SttConnectionId(1), current.cycle, SegmentSequence(2), "mais texto",
    )).state
    readiness.current = TurnReadinessSnapshot(current, 1)
    await stale_strategy.notify_finalize_receipt(old_receipt)
    _ = await stale_strategy.process_frame(_audio())
    assert stale_events == []

    gap_state = _stopped_state("texto recebido depois do ACK")
    gap_strategy = _strategy(EndOfTurnState.COMPLETE, _Readiness(gap_state))
    gap_events = _listen(gap_strategy)
    _ = await gap_strategy.process_frame(_audio())
    gap_receipt = replace(
        _receipt(gap_state),
        covered_segment_sequence=SegmentSequence(0),
    )
    await gap_strategy.notify_finalize_receipt(gap_receipt)

    assert gap_events == []

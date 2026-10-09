"""Offline provider boundaries with the installed Pipecat controller/strategy."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pipecat.audio.turn.base_turn_analyzer import BaseTurnAnalyzer, BaseTurnParams, EndOfTurnState
from pipecat.frames.frames import (
    STTMetadataFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.stt_service import WebsocketSTTService
from pipecat.turns.user_start import TranscriptionUserTurnStartStrategy
from pipecat.turns.user_turn_controller import UserTurnController
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.utils.asyncio.task_manager import TaskManager
from websockets.protocol import State

from voice_agent.processors.latency_turn_stop import CorrelatedTurnStopStrategy
from voice_agent.services.cartesia_stt import CartesiaSTTService


class Analyzer(BaseTurnAnalyzer):
    result = EndOfTurnState.COMPLETE
    entered: asyncio.Event | None = None
    resume: asyncio.Event | None = None

    @property
    def speech_triggered(self):
        return False

    @property
    def params(self):
        return BaseTurnParams()

    def append_audio(self, buffer, is_speech):
        return EndOfTurnState.INCOMPLETE

    async def analyze_end_of_turn(self):
        if self.entered:
            self.entered.set()
        if self.resume:
            await self.resume.wait()
        return self.result, None

    def clear(self):
        pass


class Harness:
    def __init__(self, monkeypatch):
        monkeypatch.setattr(WebsocketSTTService, "process_frame", AsyncMock())
        self.stt = CartesiaSTTService(api_key="offline-only")
        self.stt._websocket = SimpleNamespace(state=State.OPEN, send=AsyncMock())
        self.stt._receiving_connection_generation = self.stt._connection_generation
        self.analyzer = Analyzer()
        self.strategy = CorrelatedTurnStopStrategy(turn_analyzer=self.analyzer, stt=self.stt)
        self.controller = UserTurnController(user_turn_strategies=UserTurnStrategies(
            start=[TranscriptionUserTurnStartStrategy()], stop=[self.strategy],
        ))
        self.events = []
        self.frames = []
        self.delivered_frames = []
        self.controller.add_event_handler("on_user_turn_started", self.started)
        self.controller.add_event_handler("on_user_turn_inference_triggered", self.inference)
        self.controller.add_event_handler("on_user_turn_stopped", self.stopped)
        monkeypatch.setattr(self.stt, "push_frame", self.capture)
        monkeypatch.setattr(self.stt, "emit_stt_usage_metrics", AsyncMock())
        monkeypatch.setattr(self.stt, "_handle_transcription", AsyncMock())
        monkeypatch.setattr(self.stt, "stop_processing_metrics", AsyncMock())

    async def started(self, *_):
        self.events.append("started")

    async def inference(self, *_):
        self.events.append("inference")

    async def stopped(self, *_):
        self.events.append("stopped")

    async def capture(self, frame, *_):
        self.frames.append(frame)

    async def setup(self):
        manager = TaskManager()
        await self.controller.setup(manager)
        await self.controller.process_frame(STTMetadataFrame(
            service_name="offline-cartesia", ttfs_p99_latency=1.5,
        ))

    async def voice(self, start):
        # The real aggregator broadcasts distinct frames in each direction.
        frame_type = VADUserStartedSpeakingFrame if start else VADUserStoppedSpeakingFrame
        params = {} if start else {"stop_secs": 0.3}
        await self.stt.process_frame(frame_type(**params), FrameDirection.UPSTREAM)
        await self.controller.process_frame(frame_type(**params))

    async def transcript(self, text="quero marcar uma consulta", *, deliver=True, final=True):
        await self.stt._process_response({"type": "transcript", "text": text, "is_final": final})
        if deliver:
            await self.deliver()

    async def deliver(self):
        frames, self.frames = self.frames, []
        for frame in frames:
            self.delivered_frames.append(frame)
            await self.controller.process_frame(frame)

    async def ack(self):
        await self.stt._process_response({"type": "flush_done"})


@pytest.fixture
async def harness(monkeypatch):
    harness = Harness(monkeypatch)
    await harness.setup()
    try:
        yield harness
    finally:
        await harness.controller.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("ack_before_delivery", [False, True])
async def test_completed_cycle_releases_on_correlated_ack_without_1200ms(
    harness, ack_before_delivery,
):
    await harness.voice(True)
    await harness.voice(False)
    original_timer = harness.strategy._timeout_task
    await harness.transcript(deliver=not ack_before_delivery)
    assert harness.events == ([] if ack_before_delivery else ["started"])
    assert harness.strategy._timeout_task is original_timer
    await harness.ack()
    if ack_before_delivery:
        assert harness.events == []
        await harness.deliver()
    assert harness.events == ["started", "inference", "stopped"]
    assert harness.strategy._timeout_task is None
    assert all(
        not frame.finalized for frame in harness.delivered_frames
        if isinstance(frame, TranscriptionFrame)
    )


@pytest.mark.asyncio
async def test_no_ack_retains_native_timer_and_late_text_uses_expired_deadline(harness):
    await harness.voice(True)
    await harness.voice(False)
    await harness.transcript()
    assert harness.events == ["started"]
    timer = harness.strategy._timeout_task
    await harness.strategy.task_manager.cancel_task(timer)
    await harness.strategy._timeout_handler(0)
    assert harness.events == ["started", "inference", "stopped"]


@pytest.mark.asyncio
async def test_transcript_arriving_after_native_deadline_does_not_restart_1200ms(harness):
    await harness.voice(True)
    await harness.voice(False)
    timer = harness.strategy._timeout_task
    await harness.strategy.task_manager.cancel_task(timer)
    await harness.strategy._timeout_handler(0)
    assert harness.events == []
    await harness.transcript()
    assert harness.events == ["started", "inference", "stopped"]


@pytest.mark.asyncio
async def test_incomplete_pause_is_not_promoted_to_complete_by_transcription(harness):
    harness.analyzer.result = EndOfTurnState.INCOMPLETE
    await harness.voice(True)
    await harness.voice(False)
    await harness.transcript("eu queria marcar para")
    await harness.ack()
    timer = harness.strategy._timeout_task
    await harness.strategy.task_manager.cancel_task(timer)
    await harness.strategy._timeout_handler(0)
    assert harness.events == ["started"]
    assert not harness.strategy._turn_complete


@pytest.mark.asyncio
async def test_old_ack_and_overlapping_speech_never_fast_release_new_cycle(harness):
    await harness.voice(True)
    await harness.voice(False)
    await harness.transcript("quero marcar")
    await harness.voice(True)
    await harness.voice(False)
    await harness.transcript("mas na sexta")
    await harness.ack()  # belongs to the first cycle
    assert not harness.stt.latency_snapshot().acknowledged
    assert harness.events == ["started"]
    await harness.ack()
    assert harness.stt.latency_snapshot().acknowledged
    assert not harness.stt.latency_snapshot().reliable
    assert harness.events == ["started"]


@pytest.mark.asyncio
async def test_new_voice_during_analyzer_await_invalidates_old_complete(harness):
    await harness.voice(True)
    harness.analyzer.entered = asyncio.Event()
    harness.analyzer.resume = asyncio.Event()
    stop_task = asyncio.create_task(harness.voice(False))
    await harness.analyzer.entered.wait()
    await harness.transcript()
    await harness.ack()
    await harness.voice(True)
    harness.analyzer.resume.set()
    await stop_task
    assert harness.events == ["started"]
    assert not harness.strategy._turn_complete


@pytest.mark.asyncio
async def test_reconnect_and_failed_audio_keep_native_fallback(harness):
    await harness.voice(True)
    await harness.voice(False)
    await harness.transcript()
    harness.stt._receipts.connected()
    await harness.ack()  # old receiver generation
    assert harness.events == ["started"]
    assert not harness.stt.latency_snapshot().reliable


@pytest.mark.asyncio
async def test_multiple_clean_cycles_release_once_each(harness):
    for _ in range(2):
        await harness.voice(True)
        await harness.voice(False)
        await harness.transcript()
        await harness.ack()
        await harness.strategy._maybe_trigger_user_turn_stopped()
    assert harness.events == ["started", "inference", "stopped"] * 2


@pytest.mark.asyncio
async def test_text_after_ack_invalidates_fast_path_before_delivery(harness):
    await harness.voice(True)
    await harness.voice(False)
    await harness.transcript("marque amanhã", deliver=False)
    await harness.ack()
    await harness.transcript("não, sexta", deliver=False)
    await harness.deliver()
    assert harness.events == ["started"]
    assert not harness.stt.latency_snapshot().reliable


@pytest.mark.asyncio
async def test_new_logical_turn_without_new_vad_retains_native_fallback(harness):
    await harness.voice(True)
    await harness.voice(False)
    await harness.transcript("primeiro pedido")
    await harness.ack()
    assert harness.events == ["started", "inference", "stopped"]
    await harness.transcript("outro trecho sem VAD")
    assert harness.events[-1] == "started"
    assert not harness.stt.latency_snapshot().reliable
    await harness.strategy.task_manager.cancel_task(harness.strategy._timeout_task)
    await harness.strategy._timeout_handler(0)
    assert harness.events == ["started", "inference", "stopped"] * 2


@pytest.mark.asyncio
async def test_stt_knows_about_new_speech_before_local_vad_frame(harness):
    await harness.voice(True)
    await harness.voice(False)
    await harness.transcript()
    await harness.stt.process_frame(VADUserStartedSpeakingFrame(), FrameDirection.UPSTREAM)
    # The corresponding local VAD frame is still queued behind other work.
    assert not harness.strategy._vad_user_speaking
    await harness.ack()
    await harness.strategy.trigger_user_turn_stopped()
    assert harness.events == ["started"]


@pytest.mark.asyncio
async def test_new_voice_during_inference_callback_prevents_finalization(harness):
    await harness.voice(True)
    await harness.voice(False)
    await harness.transcript()

    async def resume(*_):
        await harness.voice(True)

    harness.controller.add_event_handler("on_user_turn_inference_triggered", resume)
    await harness.ack()
    assert harness.events == ["started", "inference"]


@pytest.mark.asyncio
async def test_transcription_before_vad_stop_waits_for_semantics_and_flush(harness):
    await harness.voice(True)
    await harness.transcript()
    assert harness.events == ["started"]
    await harness.voice(False)
    assert harness.events == ["started"]
    await harness.ack()
    assert harness.events == ["started", "inference", "stopped"]

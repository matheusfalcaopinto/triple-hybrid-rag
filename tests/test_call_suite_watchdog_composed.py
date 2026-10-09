from __future__ import annotations

import asyncio
import math
import struct
from collections import deque
from collections.abc import AsyncGenerator, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import Choice, ChoiceDelta
from pipecat.frames.frames import EndFrame, Frame, TTSAudioRawFrame
from pipecat.pipeline.runner import PipelineRunner
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService

from voice_agent.call_interaction import CallInteractionHandle
from voice_agent.call_validation.store import SuiteStore
from voice_agent.call_validation.watchdog import WatchdogStop
from voice_agent.processors.call_continuation import CallContinuationCoordinator
from voice_agent.tools._execution import ToolExecutionSession
from voice_agent.tools.policy import build_runtime_context

PHONE = "+55 (11) 0000-0007"


def _pcm_tone(sample_rate: int = 8000, frames: int = 160) -> bytes:
    samples = bytearray()
    for index in range(frames):
        value = int(6000 * math.sin(2 * math.pi * 440 * index / sample_rate))
        samples.extend(struct.pack("<h", value))
    return bytes(samples)


class _PassThroughProcessor(FrameProcessor):
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


class _OutputRecorder(FrameProcessor):
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


class _FakeTransport:
    def __init__(self) -> None:
        self._input = _PassThroughProcessor(name="transport-input")
        self._output = _OutputRecorder(name="transport-output")

    def input(self) -> FrameProcessor:
        return self._input

    def output(self) -> FrameProcessor:
        return self._output


class _FakeTTS(TTSService):
    class InputParams:
        def __init__(self, *args: object, **kwargs: object) -> None:
            return None

    def __init__(self, *args: object, sample_rate: int = 8000, **kwargs: object) -> None:
        del args, kwargs
        super().__init__(
            push_text_frames=False,
            push_start_frame=True,
            push_stop_frames=True,
            sample_rate=sample_rate,
            settings=TTSSettings(model=None, voice=None, language=None),
        )
        self._sample_rate = sample_rate

    async def run_tts(  # type: ignore[override]
        self, text: str, context_id: str
    ) -> AsyncGenerator[Frame | None, None]:
        del text
        yield TTSAudioRawFrame(
            audio=_pcm_tone(sample_rate=self._sample_rate),
            sample_rate=self._sample_rate,
            num_channels=1,
            context_id=context_id,
        )


class _ChunkStream:
    def __init__(self, chunks: Sequence[ChatCompletionChunk]) -> None:
        self._chunks = deque(chunks)

    def __aiter__(self) -> _ChunkStream:
        return self

    async def __anext__(self) -> ChatCompletionChunk:
        if not self._chunks:
            raise StopAsyncIteration
        return self._chunks.popleft()

    async def aclose(self) -> None:
        return None

    async def close(self) -> None:
        return None


def _content_chunk(content: str) -> ChatCompletionChunk:
    return ChatCompletionChunk(
        id="chatcmpl-watchdog",
        choices=[Choice(delta=ChoiceDelta(content=content), finish_reason=None, index=0)],
        created=0,
        model="offline-test-model",
        object="chat.completion.chunk",
    )


@dataclass
class _Harness:
    store: SuiteStore
    task: Any
    interaction: CallInteractionHandle
    coordinator: CallContinuationCoordinator
    session: ToolExecutionSession

    def close(self) -> None:
        self.interaction.close()
        self.coordinator.close()
        self.session.close()
        self.store.close()


class _FakeSuiteWatchdog:
    instances: list[_FakeSuiteWatchdog] = []
    stop_on_first_tick = False
    block_ticks = False

    def __init__(
        self,
        *,
        call_name: str,
        remaining_total_seconds: float,
        interaction: Any,
        on_stop: Any,
    ) -> None:
        self.call_name = call_name
        self.remaining_total_seconds = remaining_total_seconds
        self.interaction = interaction
        self._on_stop = on_stop
        self.started_with: list[float] = []
        self.tick_count = 0
        self.close_count = 0
        self.stop_count = 0
        self.closed = False
        self.tick_started = asyncio.Event()
        self.tick_cancelled = asyncio.Event()
        self._stopped: WatchdogStop | None = None
        self.__class__.instances.append(self)

    def start(self, *, connected_elapsed_seconds: float = 0.0) -> None:
        self.started_with.append(connected_elapsed_seconds)

    async def tick(self) -> WatchdogStop | None:
        self.tick_count += 1
        self.tick_started.set()
        if self.__class__.block_ticks:
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                self.tick_cancelled.set()
                raise
        if self.__class__.stop_on_first_tick and self._stopped is None:
            self._stopped = WatchdogStop(
                call_name=self.call_name,  # type: ignore[arg-type]
                reason="connected_limit",
                monotonic_s=0.0,
                connected_elapsed_s=float(self.started_with[-1] if self.started_with else 0.0),
                connected_limit_s=float(self.remaining_total_seconds),
            )
            self.stop_count += 1
            result = self._on_stop(self._stopped)
            if hasattr(result, "__await__"):
                await result
        return self._stopped

    def close(self) -> None:
        self.closed = True
        self.close_count += 1


async def _build_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    group: str = "V1",
    rehearsal: bool = False,
) -> _Harness:
    import voice_agent.bot as bot_module
    import voice_agent.call_validation.watchdog as watchdog_module

    _FakeSuiteWatchdog.instances = []
    _FakeSuiteWatchdog.stop_on_first_tick = False
    _FakeSuiteWatchdog.block_ticks = False
    monkeypatch.setattr(watchdog_module, "CallSuiteWatchdog", _FakeSuiteWatchdog)
    monkeypatch.setattr(
        bot_module,
        "CartesiaSTTService",
        lambda *a, **k: _PassThroughProcessor(name="stt"),
    )
    monkeypatch.setattr(bot_module, "CartesiaTTSService", _FakeTTS)
    monkeypatch.setattr(
        bot_module.OpenAILLMService,
        "get_chat_completions",
        lambda self, context: _ChunkStream([_content_chunk("ok")]),
    )
    monkeypatch.setattr(
        bot_module,
        "_build_llm_settings",
        lambda **kwargs: bot_module.OpenAILLMService.Settings(model="offline-test-model"),
    )
    monkeypatch.setattr(bot_module, "_build_vad_analyzer", lambda: None)
    monkeypatch.setattr(bot_module.SETTINGS, "recording_enabled", False)
    monkeypatch.setattr(bot_module.SETTINGS, "parallel_context_prefetch", False)
    monkeypatch.setattr(bot_module.SETTINGS, "auto_save_call_summary", False)
    monkeypatch.setattr(bot_module.SETTINGS, "enable_latency_viz", False)
    monkeypatch.setattr(bot_module.SETTINGS, "tts_provider", "cartesia")
    monkeypatch.setattr(bot_module.SETTINGS, "openai_api_key", "offline-test-key")
    monkeypatch.setattr(bot_module.SETTINGS, "openai_base_url", "https://sdk-fixture.invalid/v1")

    store = SuiteStore.prepare(tmp_path / f"run-{group}-{rehearsal}", PHONE)
    if rehearsal:
        scope = store.bind_rehearsal_call(
            f"CA-{group}-REHEARSAL", PHONE, "outbound", layer="pipeline"
        )
    else:
        store.reserve_call(group, "outbound", PHONE)
        scope = store.bind_call(f"CA-{group}", PHONE, "outbound")
    runtime_context = build_runtime_context(call_test_scope=scope)
    session = ToolExecutionSession.from_runtime_context(runtime_context, call_sid=scope.call_sid)
    interaction = CallInteractionHandle(call_id=scope.call_sid)
    coordinator = CallContinuationCoordinator(call_id=scope.call_sid, session_id=session.session_id)
    task, _, _ = await bot_module.create_bot_pipeline(
        _FakeTransport(),
        caller_phone=PHONE,
        call_sid=scope.call_sid,
        tools=[],
        tool_handlers={},
        execution_session=session,
        enable_prefetch=False,
        call_test_scope=scope,
        interaction=interaction,
        continuation_coordinator=coordinator,
    )
    return _Harness(
        store=store,
        task=task,
        interaction=interaction,
        coordinator=coordinator,
        session=session,
    )


@pytest.mark.asyncio
async def test_suite_watchdog_is_not_attached_to_rehearsal_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import voice_agent.bot as bot_module

    harness = await _build_pipeline(monkeypatch, tmp_path, rehearsal=True)
    try:
        assert not hasattr(harness.task, bot_module.SUITE_WATCHDOG_ATTR)
        assert _FakeSuiteWatchdog.instances == []
    finally:
        harness.close()


@pytest.mark.asyncio
async def test_suite_watchdog_attaches_for_v1_and_stop_closes_pipeline_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import voice_agent.bot as bot_module

    _FakeSuiteWatchdog.stop_on_first_tick = True
    harness = await _build_pipeline(monkeypatch, tmp_path, group="V1")
    _FakeSuiteWatchdog.stop_on_first_tick = True
    cancel_count = {"value": 0}
    original_cancel = harness.task.cancel

    async def counting_cancel(*args: object, **kwargs: object) -> object:
        cancel_count["value"] += 1
        return await original_cancel(*args, **kwargs)

    harness.task.cancel = counting_cancel
    runner_task = asyncio.create_task(PipelineRunner(handle_sigint=False).run(harness.task))
    try:
        watchdog = getattr(harness.task, bot_module.SUITE_WATCHDOG_ATTR)
        assert watchdog is _FakeSuiteWatchdog.instances[-1]
        await asyncio.wait_for(watchdog.tick_started.wait(), timeout=3)
        await asyncio.wait_for(runner_task, timeout=3)

        assert watchdog.started_with
        assert watchdog.stop_count == 1
        assert watchdog.close_count == 1
        assert cancel_count["value"] == 1
        assert not harness.interaction.is_active
        assert harness.coordinator._closed is True
        idle = getattr(harness.task, bot_module.IDLE_HANDLER_ATTR)
        assert idle._call_active is False
        assert harness.session.is_closed is False
        monitor = getattr(harness.task, bot_module.SUITE_WATCHDOG_TASK_ATTR)
        assert monitor.done()
        receipts = SuiteStore(harness.store.run_dir).receipts()
        assert any(receipt["kind"] == "call_limit_reached" for receipt in receipts)
    finally:
        if not runner_task.done():
            await harness.task.queue_frames([EndFrame()])
            runner_task.cancel()
            with suppress(asyncio.CancelledError):
                await runner_task
        harness.close()


@pytest.mark.asyncio
async def test_suite_watchdog_monitor_is_cancelled_on_pipeline_finished(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import voice_agent.bot as bot_module

    _FakeSuiteWatchdog.block_ticks = True
    harness = await _build_pipeline(monkeypatch, tmp_path, group="V1")
    _FakeSuiteWatchdog.block_ticks = True
    runner_task = asyncio.create_task(PipelineRunner(handle_sigint=False).run(harness.task))
    try:
        watchdog = getattr(harness.task, bot_module.SUITE_WATCHDOG_ATTR)
        await asyncio.wait_for(watchdog.tick_started.wait(), timeout=3)
        await harness.task.queue_frames([EndFrame()])
        await asyncio.wait_for(runner_task, timeout=3)

        assert watchdog.close_count == 1
        assert watchdog.tick_cancelled.is_set()
        monitor = getattr(harness.task, bot_module.SUITE_WATCHDOG_TASK_ATTR)
        assert monitor.cancelled() or monitor.done()
    finally:
        if not runner_task.done():
            runner_task.cancel()
            with suppress(asyncio.CancelledError):
                await runner_task
        harness.close()

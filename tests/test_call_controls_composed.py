from __future__ import annotations

import asyncio
import json
import math
import struct
from collections import deque
from collections.abc import AsyncGenerator, Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, cast

import pytest
from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import Choice, ChoiceDelta
from pipecat.audio.dtmf.types import KeypadEntry
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    EndFrame,
    Frame,
    InputDTMFFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMRunFrame,
    OutputAudioRawFrame,
    StartFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.pipeline.runner import PipelineRunner
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService

from voice_agent.call_interaction import CallInteractionHandle, WaitEvent
from voice_agent.processors.call_continuation import CallContinuationCoordinator
from voice_agent.tools._execution import ToolExecutionSession
from voice_agent.tools.policy import ToolRuntimeContext
from voice_agent.transports.validated_twilio_serializer import ValidatedTwilioFrameSerializer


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
    def __init__(self) -> None:
        super().__init__(name="transport-output")
        self.frames: list[Frame] = []
        self.audio: list[bytes] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        self.frames.append(frame)
        if isinstance(frame, (OutputAudioRawFrame, TTSAudioRawFrame)):
            self.audio.append(frame.audio)
        await self.push_frame(frame, direction)


class _FakeTransport:
    def __init__(self, output: _OutputRecorder) -> None:
        self._input = _PassThroughProcessor(name="transport-input")
        self._output = output

    def input(self) -> FrameProcessor:
        return self._input

    def output(self) -> _OutputRecorder:
        return self._output


class _DeterministicTTSService(TTSService):
    spoken_texts: list[str] = []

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
        self.spoken_texts.append(text)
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


@dataclass
class _Harness:
    task: Any
    output: _OutputRecorder
    interaction: CallInteractionHandle
    coordinator: CallContinuationCoordinator
    session: ToolExecutionSession

    def close(self) -> None:
        self.interaction.close()
        self.coordinator.close()
        self.session.close()


class _ParamsStub:
    def __init__(self, *, tool_call_id: str, arguments: dict[str, Any]) -> None:
        self.tool_call_id = tool_call_id
        self.arguments = arguments
        self.results: list[tuple[dict[str, Any], Any]] = []

    async def result_callback(self, result: dict[str, Any], *, properties: Any = None) -> None:
        self.results.append((result, properties))


def _content_chunk(content: str) -> ChatCompletionChunk:
    return ChatCompletionChunk(
        id="chatcmpl-composed",
        choices=[
            Choice(
                delta=ChoiceDelta(content=content),
                finish_reason=None,
                index=0,
            )
        ],
        created=0,
        model="offline-test-model",
        object="chat.completion.chunk",
    )


async def _build_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    *,
    completions: Sequence[Sequence[str]] = (("Resposta composta.",),),
    completion_factory: Any | None = None,
    interaction: CallInteractionHandle | None = None,
    coordinator: CallContinuationCoordinator | None = None,
) -> _Harness:
    import voice_agent.bot as bot_module

    completion_queue = deque(completions)
    _DeterministicTTSService.spoken_texts = []

    async def get_chat_completions(self: Any, context: LLMContext) -> _ChunkStream:
        del self
        if completion_factory is not None:
            chunks = await completion_factory(context)
            return _ChunkStream([_content_chunk(content) for content in chunks])
        return _ChunkStream([_content_chunk(content) for content in completion_queue.popleft()])

    monkeypatch.setattr(
        bot_module,
        "CartesiaSTTService",
        lambda *args, **kwargs: _PassThroughProcessor(name="stt"),
    )
    monkeypatch.setattr(bot_module, "CartesiaTTSService", _DeterministicTTSService)
    monkeypatch.setattr(bot_module.OpenAILLMService, "get_chat_completions", get_chat_completions)
    monkeypatch.setattr(
        bot_module,
        "_build_llm_settings",
        lambda **kwargs: bot_module.OpenAILLMService.Settings(model="offline-test-model"),
    )
    monkeypatch.setattr(bot_module, "_build_vad_analyzer", lambda: None)
    monkeypatch.setattr(bot_module.SETTINGS, "recording_enabled", False)
    monkeypatch.setattr(bot_module.SETTINGS, "auto_save_call_summary", False)
    monkeypatch.setattr(bot_module.SETTINGS, "parallel_context_prefetch", False)
    monkeypatch.setattr(bot_module.SETTINGS, "enable_latency_viz", False)
    monkeypatch.setattr(bot_module.SETTINGS, "tts_provider", "cartesia")
    monkeypatch.setattr(bot_module.SETTINGS, "openai_api_key", "offline-test-key")
    monkeypatch.setattr(bot_module.SETTINGS, "openai_base_url", "https://sdk-fixture.invalid/v1")

    output = _OutputRecorder()
    session = ToolExecutionSession.from_runtime_context(ToolRuntimeContext(), call_sid="CA-COMP")
    call_interaction = interaction or CallInteractionHandle(call_id="CA-COMP")
    call_coordinator = coordinator or CallContinuationCoordinator(
        call_id="CA-COMP", session_id=session.session_id,
    )
    task, _, _ = await bot_module.create_bot_pipeline(
        _FakeTransport(output),
        caller_phone="",
        call_sid="CA-COMP",
        tools=[],
        tool_handlers={},
        execution_session=session,
        enable_prefetch=False,
        interaction=call_interaction,
        continuation_coordinator=call_coordinator,
    )
    return _Harness(
        task=task,
        output=output,
        interaction=call_interaction,
        coordinator=call_coordinator,
        session=session,
    )


async def _wait_for_spoken(fragment: str) -> None:
    deadline = asyncio.get_running_loop().time() + 4
    while True:
        if fragment in " ".join(_DeterministicTTSService.spoken_texts):
            return
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError(
                f"timed out waiting for {fragment!r}, got "
                f"{_DeterministicTTSService.spoken_texts!r}"
            )
        await asyncio.sleep(0.01)


async def _wait_for_output_audio(output: _OutputRecorder) -> None:
    deadline = asyncio.get_running_loop().time() + 4
    while True:
        if output.audio:
            return
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError("timed out waiting for output audio")
        await asyncio.sleep(0.01)


async def _queue_text_turn(task: Any, text: str, *, user_id: str = "caller") -> None:
    await task.queue_frames(
        [
            TranscriptionFrame(text=text, user_id=user_id, timestamp="2026-09-23T00:00:00Z"),
            UserStoppedSpeakingFrame(),
        ]
    )


@pytest.mark.asyncio
async def test_wait_tool_schema_and_trusted_id_expire_through_real_wrapper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import voice_agent.bot as bot_module
    from voice_agent.tools import get_all_tools, get_tool_handlers
    from voice_agent.tools.call_controls import TOOL_DEFINITION

    events: list[WaitEvent] = []
    interaction = CallInteractionHandle(call_id="CA-WAIT", on_event=events.append)
    coordinator = CallContinuationCoordinator(call_id="CA-WAIT", session_id="session")
    harness = await _build_pipeline(monkeypatch, interaction=interaction, coordinator=coordinator)
    try:
        assert set(TOOL_DEFINITION["parameters"]) == {"duration_seconds"}
        assert TOOL_DEFINITION["required"] == ["duration_seconds"]

        tool_defs = get_all_tools(
            execution_session=harness.session,
            allowlist=["wait_for_user"],
        )
        handlers = get_tool_handlers(
            execution_session=harness.session,
            allowlist=["wait_for_user"],
            continuation_coordinator=coordinator,
        )
        wrapped = bot_module._wrap_tool_handlers_for_call_termination(
            handlers,
            bot_module.CallTerminationHandle(call_sid="CA-WAIT"),
            harness.session,
            interaction,
        )
        params = _ParamsStub(tool_call_id="trusted-wait-1", arguments={"duration_seconds": 1})

        await wrapped["wait_for_user"](params)

        result, properties = params.results[-1]
        assert result["operation_status"] == "succeeded"
        assert result["wait_status"] == "armed"
        assert result["wait_active"] is True
        assert "invocation_id" not in tool_defs[0]["function"]["parameters"]["properties"]
        assert properties is not None
        assert events[-1].invocation_id == "trusted-wait-1"

        replay = _ParamsStub(tool_call_id="trusted-wait-1", arguments={"duration_seconds": 1})
        await wrapped["wait_for_user"](replay)
        assert replay.results[-1][0]["wait_status"] == "replayed"

        with interaction.active(invocation_id="voice-wait"):
            voice_wait = interaction.wait_for_user(10)
        assert voice_wait["wait_status"] == "replaced"
        interaction.notify_activity("voice")
        assert harness.interaction.wait_deadline is None
        assert events[-1].status == "resumed"

        with interaction.active(invocation_id="expiring-wait"):
            interaction.wait_for_user(1)
        await asyncio.sleep(1.05)
        assert harness.interaction.wait_deadline is None
        assert events[-1].status == "expired"
        assert _DeterministicTTSService.spoken_texts == []

        completed_replay = _ParamsStub(
            tool_call_id="expiring-wait",
            arguments={"duration_seconds": 1},
        )
        await wrapped["wait_for_user"](completed_replay)
        assert completed_replay.results[-1][0]["wait_status"] == "replayed_completed"
        assert completed_replay.results[-1][0]["wait_active"] is False
    finally:
        harness.close()


@pytest.mark.asyncio
async def test_composed_dtmf_resumes_wait_and_defers_generation_until_bot_is_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ready_payloads: list[dict[str, Any]] = []
    interaction = CallInteractionHandle(call_id="CA-DTMF")
    coordinator = CallContinuationCoordinator(
        call_id="CA-DTMF",
        session_id="session",
        on_generation_ready=ready_payloads.append,
    )
    harness = await _build_pipeline(monkeypatch, interaction=interaction, coordinator=coordinator)
    coordinator.on_generation_ready = ready_payloads.append
    if coordinator._context is None:  # noqa: SLF001
        coordinator.bind_context(LLMContext([]))
    try:
        dtmf = getattr(harness.task, bot_module_attr("DTMF_ATTR"))
        with interaction.active(invocation_id="wait-before-dtmf"):
            interaction.wait_for_user(10)

        serializer = ValidatedTwilioFrameSerializer(
            stream_sid="MZ-COMP",
            call_sid="CA-DTMF",
            params=ValidatedTwilioFrameSerializer.InputParams(auto_hang_up=False),
        )
        await serializer.setup(StartFrame(audio_in_sample_rate=8000))
        digit_frame = await serializer.deserialize(
            json.dumps({"event": "dtmf", "streamSid": "MZ-COMP", "dtmf": {"digit": "0"}})
        )
        assert isinstance(digit_frame, InputDTMFFrame)

        await coordinator.observe_frame(LLMFullResponseStartFrame())
        await coordinator.observe_frame(BotStartedSpeakingFrame())
        dtmf_frames = [
            digit_frame,
            InputDTMFFrame(KeypadEntry("0")),
            InputDTMFFrame(KeypadEntry("7")),
            InputDTMFFrame(KeypadEntry("#")),
        ]
        for digit in dtmf_frames:
            await dtmf.process_frame(cast(Frame, digit), FrameDirection.DOWNSTREAM)

        assert interaction.wait_deadline is None
        assert ready_payloads == []

        await coordinator.observe_frame(BotStoppedSpeakingFrame())
        assert ready_payloads == []
        await coordinator.observe_frame(LLMFullResponseEndFrame())

        assert ready_payloads[-1]["causes"] == ["digits"]
        assert any(
            message.get("role") == "user" and "raw='007#'" in str(message.get("content"))
            for message in coordinator._context.messages  # noqa: SLF001
        )
    finally:
        harness.close()


@pytest.mark.asyncio
async def test_dtmf_queued_through_pipeline_triggers_deferred_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_generation_started = asyncio.Event()
    release_first_generation = asyncio.Event()
    observed_contexts: list[list[dict[str, Any]]] = []

    async def completion_factory(context: LLMContext) -> Sequence[str]:
        messages = [dict(message) for message in context.messages]
        observed_contexts.append(messages)
        if len(observed_contexts) == 1:
            first_generation_started.set()
            await release_first_generation.wait()
            return ["Primeira resposta lenta."]
        assert any("raw='007#'" in str(message.get("content")) for message in messages)
        return ["Código 007 recebido."]

    interaction = CallInteractionHandle(call_id="CA-DTMF-RUN")
    coordinator = CallContinuationCoordinator(call_id="CA-DTMF-RUN", session_id="session")
    harness = await _build_pipeline(
        monkeypatch,
        completion_factory=completion_factory,
        interaction=interaction,
        coordinator=coordinator,
    )
    runner_task = asyncio.create_task(PipelineRunner(handle_sigint=False).run(harness.task))
    try:
        with interaction.active(invocation_id="queued-dtmf-wait"):
            interaction.wait_for_user(10)

        await _queue_text_turn(harness.task, "início")
        await asyncio.wait_for(first_generation_started.wait(), timeout=3)

        serializer = ValidatedTwilioFrameSerializer(
            stream_sid="MZ-RUN",
            call_sid="CA-DTMF-RUN",
            params=ValidatedTwilioFrameSerializer.InputParams(auto_hang_up=False),
        )
        await serializer.setup(StartFrame(audio_in_sample_rate=8000))
        for digit in ["0", "0", "7", "#"]:
            frame = await serializer.deserialize(
                json.dumps({"event": "dtmf", "streamSid": "MZ-RUN", "dtmf": {"digit": digit}})
            )
            assert isinstance(frame, InputDTMFFrame)
            await harness.task.queue_frames([frame])

        await asyncio.sleep(0.1)
        assert len(observed_contexts) == 1
        assert "Código 007 recebido." not in _DeterministicTTSService.spoken_texts

        release_first_generation.set()
        await _wait_for_spoken("Primeira resposta lenta.")
        await _wait_for_spoken("Código 007 recebido.")
        await _wait_for_output_audio(harness.output)

        assert len(observed_contexts) == 2
        assert interaction.wait_deadline is None
        assert harness.output.audio
        await harness.task.queue_frames([EndFrame()])
        await asyncio.wait_for(runner_task, timeout=3)
    finally:
        release_first_generation.set()
        if not runner_task.done():
            await harness.task.queue_frames([EndFrame()])
            runner_task.cancel()
            with suppress(asyncio.CancelledError):
                await runner_task
        harness.close()


@pytest.mark.asyncio
async def test_created_pipeline_uses_call_aware_llm_and_deterministic_tts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = await _build_pipeline(monkeypatch, completions=[["Resposta composta."]])
    runner_task = asyncio.create_task(PipelineRunner(handle_sigint=False).run(harness.task))
    try:
        await _queue_text_turn(harness.task, "Olá")
        await _wait_for_spoken("Resposta composta.")
        await _wait_for_output_audio(harness.output)
        await harness.task.queue_frames([EndFrame()])
        await asyncio.wait_for(runner_task, timeout=3)
    finally:
        if not runner_task.done():
            await harness.task.queue_frames([EndFrame()])
            runner_task.cancel()
            with suppress(asyncio.CancelledError):
                await runner_task
        harness.close()

    assert _DeterministicTTSService.spoken_texts == ["Resposta composta."]
    assert any(isinstance(frame, LLMFullResponseEndFrame) for frame in harness.output.frames)
    assert harness.output.audio


@pytest.mark.asyncio
async def test_created_pipeline_greeting_llm_run_frame_triggers_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = await _build_pipeline(monkeypatch, completions=[["Saudação inicial."]])
    runner_task = asyncio.create_task(PipelineRunner(handle_sigint=False).run(harness.task))
    try:
        await harness.task.queue_frames([LLMRunFrame()])
        await _wait_for_spoken("Saudação inicial.")
        await _wait_for_output_audio(harness.output)
        await harness.task.queue_frames([EndFrame()])
        await asyncio.wait_for(runner_task, timeout=3)
    finally:
        if not runner_task.done():
            await harness.task.queue_frames([EndFrame()])
            runner_task.cancel()
            with suppress(asyncio.CancelledError):
                await runner_task
        harness.close()

    assert _DeterministicTTSService.spoken_texts == ["Saudação inicial."]
    assert harness.output.audio


@pytest.mark.asyncio
async def test_close_cancels_wait_timer_without_late_expiration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[WaitEvent] = []
    interaction = CallInteractionHandle(call_id="CA-CLOSE", on_event=events.append)
    harness = await _build_pipeline(monkeypatch, interaction=interaction)
    try:
        with interaction.active(invocation_id="closing-wait"):
            interaction.wait_for_user(1)
        interaction.close()
        await asyncio.sleep(1.05)

        assert [event.status for event in events] == ["armed", "closed"]
    finally:
        harness.close()


def bot_module_attr(name: str) -> str:
    import voice_agent.bot as bot_module

    return getattr(bot_module, name)

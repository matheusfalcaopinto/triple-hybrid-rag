from __future__ import annotations

import asyncio
import base64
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
from pipecat.frames.frames import (
    EndFrame,
    Frame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    OutputAudioRawFrame,
    TextFrame,
    TTSAudioRawFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.pipeline.runner import PipelineRunner
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService

RECOVERY_MESSAGE = (
    "Desculpe, não consegui formular uma resposta. Pode repetir ou reformular, por favor?"
)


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
        self.audio: list[bytes] = []
        self.frames: list[Frame] = []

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


@dataclass
class _PipelineHarness:
    task: Any
    output: _OutputRecorder
    execution_session: Any

    def close(self) -> None:
        self.execution_session.close()


class _FakeContext:
    def __init__(self, messages: list[dict[str, str]], tools: object) -> None:
        self.messages = messages
        self.tools = tools


class _FakeContextAggregator:
    def __init__(self) -> None:
        self._user = _PassThroughProcessor(name="context-user")
        self._assistant = _PassThroughProcessor(name="context-assistant")

    def user(self) -> FrameProcessor:
        return self._user

    def assistant(self) -> FrameProcessor:
        return self._assistant


class _ChunkStream:
    def __init__(self, chunks: Sequence[ChatCompletionChunk]) -> None:
        self._chunks = deque(chunks)
        self.closed = False

    def __aiter__(self) -> _ChunkStream:
        return self

    async def __anext__(self) -> ChatCompletionChunk:
        if not self._chunks:
            raise StopAsyncIteration
        return self._chunks.popleft()

    async def aclose(self) -> None:
        self.closed = True

    async def close(self) -> None:
        self.closed = True


class _DeterministicTTSService(TTSService):
    spoken_texts: list[str] = []
    instances: list[_DeterministicTTSService] = []
    received_text_frames: list[TextFrame] = []
    received_end_frames: list[LLMFullResponseEndFrame] = []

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
        self.instances.append(self)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if isinstance(frame, TextFrame):
            self.received_text_frames.append(frame)
        if isinstance(frame, LLMFullResponseEndFrame):
            self.received_end_frames.append(frame)
        await super().process_frame(frame, direction)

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


async def _build_offline_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    completions: Sequence[Sequence[str]],
    *,
    transport: Any | None = None,
) -> _PipelineHarness:
    import voice_agent.bot as bot_module
    from voice_agent.tools._execution import ToolExecutionSession
    from voice_agent.tools.policy import ToolRuntimeContext

    completion_queue = deque(completions)
    _DeterministicTTSService.spoken_texts = []
    _DeterministicTTSService.instances = []
    _DeterministicTTSService.received_text_frames = []
    _DeterministicTTSService.received_end_frames = []

    async def get_chat_completions(
        self: OpenAILLMService,
        context: LLMContext,
    ) -> _ChunkStream:
        del self, context
        return _ChunkStream([_content_chunk(content) for content in completion_queue.popleft()])

    monkeypatch.setattr(
        bot_module,
        "CartesiaSTTService",
        lambda *args, **kwargs: _PassThroughProcessor(name="stt"),
    )
    monkeypatch.setattr(bot_module, "CartesiaTTSService", _DeterministicTTSService)
    monkeypatch.setattr(bot_module, "OpenAILLMContext", _FakeContext)
    monkeypatch.setattr(OpenAILLMService, "get_chat_completions", get_chat_completions)
    monkeypatch.setattr(
        bot_module,
        "_build_llm_settings",
        lambda **kwargs: OpenAILLMService.Settings(model="offline-test-model"),
    )
    monkeypatch.setattr(bot_module, "_build_vad_analyzer", lambda: object())
    monkeypatch.setattr(
        bot_module,
        "_create_context_aggregator",
        lambda *args, **kwargs: _FakeContextAggregator(),
    )
    monkeypatch.setattr(bot_module.SETTINGS, "recording_enabled", False)
    monkeypatch.setattr(bot_module.SETTINGS, "auto_save_call_summary", False)
    monkeypatch.setattr(bot_module.SETTINGS, "parallel_context_prefetch", False)
    monkeypatch.setattr(bot_module.SETTINGS, "openai_api_key", "offline-test-key")
    monkeypatch.setattr(bot_module.SETTINGS, "openai_base_url", "https://sdk-fixture.invalid/v1")

    output = _OutputRecorder()
    session = ToolExecutionSession.from_runtime_context(
        ToolRuntimeContext(),
        call_sid="CA-EMPTY-LLM",
    )
    task, _, _ = await bot_module.create_bot_pipeline(
        transport if transport is not None else _FakeTransport(output),
        caller_phone="",
        call_sid="CA-EMPTY-LLM",
        tools=[],
        tool_handlers={},
        execution_session=session,
        enable_prefetch=False,
    )
    return _PipelineHarness(task=task, output=output, execution_session=session)


def _content_chunk(content: str) -> ChatCompletionChunk:
    return ChatCompletionChunk(
        id="chatcmpl-offline",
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


def _context_frame(text: str = "Olá") -> LLMContextFrame:
    return LLMContextFrame(LLMContext([{"role": "user", "content": text}]))


async def _run_task(
    harness: _PipelineHarness,
    frames: Sequence[Frame],
    *,
    expected_text_fragments: Sequence[str],
    before_end_check: Any | None = None,
) -> None:
    runner_task = asyncio.create_task(PipelineRunner(handle_sigint=False).run(harness.task))
    try:
        coordinator = harness.task._voice_agent_call_continuation
        response_count = 0
        for frame in frames:
            if isinstance(frame, LLMContextFrame):
                if response_count:
                    deadline = asyncio.get_running_loop().time() + 3
                    while not coordinator.can_push_continuation:
                        if asyncio.get_running_loop().time() >= deadline:
                            raise AssertionError("previous response did not finish")
                        await asyncio.sleep(0.01)
                # The fake context aggregator does not emit this real-runtime signal.
                await coordinator.on_user_context_updated(request_generation=False)
            await harness.task.queue_frame(frame)
            if isinstance(frame, LLMContextFrame):
                response_count += 1
                await _wait_for_spoken_text_fragments(expected_text_fragments[:response_count])
                await _wait_for_original_response_ends(harness, response_count)
        await _wait_for_spoken_text_fragments(expected_text_fragments)
        if before_end_check is not None:
            before_end_check()

        await harness.task.queue_frames([EndFrame()])
        await asyncio.wait_for(runner_task, timeout=3)
    finally:
        if not runner_task.done():
            await harness.task.queue_frames([EndFrame()])
            runner_task.cancel()
            with suppress(asyncio.CancelledError):
                await runner_task
        harness.close()


async def _wait_for_spoken_text_fragment(text: str) -> None:
    await _wait_for_spoken_text_fragments([text])


async def _wait_for_spoken_text_fragments(text_fragments: Sequence[str]) -> None:
    deadline = asyncio.get_running_loop().time() + 4
    while True:
        combined_text = _combined_spoken_text()
        if all(fragment in combined_text for fragment in text_fragments):
            return
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError(
                "timed out waiting for spoken text fragments "
                f"{list(text_fragments)}, got {_DeterministicTTSService.spoken_texts}"
            )
        await asyncio.sleep(0.01)


def _combined_spoken_text() -> str:
    return " ".join(_DeterministicTTSService.spoken_texts)


async def _wait_for_original_response_ends(harness: _PipelineHarness, count: int) -> None:
    deadline = asyncio.get_running_loop().time() + 4
    while True:
        originals = _DeterministicTTSService.received_end_frames
        output_ids = {frame.id for frame in harness.output.frames}
        if len(originals) == count and all(frame.id in output_ids for frame in originals):
            return
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError("The original response ends did not reach the output")
        await asyncio.sleep(0.01)


def _assert_tts_pending_ends_are_empty() -> None:
    assert all(
        not instance._pending_llm_response_end_frames
        for instance in _DeterministicTTSService.instances
    )


@pytest.mark.asyncio
async def test_empty_llm_response_generates_recovery_speech_and_next_turn_continues(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = await _build_offline_pipeline(
        monkeypatch,
        completions=[
            [],
            ["Tudo certo, sigo por aqui."],
        ],
    )

    await _run_task(
        harness,
        [_context_frame(), _context_frame()],
        expected_text_fragments=[RECOVERY_MESSAGE, "Tudo certo, sigo por aqui."],
        before_end_check=_assert_tts_pending_ends_are_empty,
    )

    assert RECOVERY_MESSAGE in _combined_spoken_text()
    assert "Tudo certo, sigo por aqui." in _combined_spoken_text()
    assert any(
        frame.text == RECOVERY_MESSAGE
        and frame.metadata.get("source") == "empty_response_recovery"
        and frame.metadata.get("kind") == "llm_empty_response"
        for frame in _DeterministicTTSService.received_text_frames
    )
    assert len(harness.output.audio) >= 2


@pytest.mark.asyncio
async def test_textual_llm_response_does_not_generate_recovery_speech(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = await _build_offline_pipeline(
        monkeypatch,
        completions=[
            ["Resposta normal."],
        ],
    )

    await _run_task(
        harness,
        [_context_frame()],
        expected_text_fragments=["Resposta normal."],
    )

    assert _combined_spoken_text() == "Resposta normal."
    assert RECOVERY_MESSAGE not in _combined_spoken_text()
    assert len(harness.output.audio) == 1


@pytest.mark.asyncio
async def test_empty_recovery_reaches_twilio_and_rearms_idle_after_playback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import WebSocket
    from pipecat.serializers.twilio import TwilioFrameSerializer
    from pipecat.transports.websocket.fastapi import (
        FastAPIWebsocketParams,
        FastAPIWebsocketTransport,
    )
    from starlette.websockets import WebSocketState

    import voice_agent.bot as bot_module

    media: list[bytes] = []

    class Socket:
        application_state = WebSocketState.CONNECTED
        client_state = WebSocketState.CONNECTED
        headers: dict[str, str] = {}

        def __init__(self) -> None:
            self.messages: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

        async def receive(self) -> dict[str, Any]:
            return await self.messages.get()

        async def send_text(self, text: str) -> None:
            message = json.loads(text)
            if message["event"] == "media":
                media.append(base64.b64decode(message["media"]["payload"]))

        async def close(self) -> None:
            self.application_state = WebSocketState.DISCONNECTED
            self.client_state = WebSocketState.DISCONNECTED
            self.messages.put_nowait({"type": "websocket.disconnect"})

    transport = FastAPIWebsocketTransport(
        cast(WebSocket, Socket()),
        FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=8000,
            audio_out_sample_rate=8000,
            serializer=TwilioFrameSerializer(
                stream_sid="MZ-EMPTY-LLM",
                params=TwilioFrameSerializer.InputParams(auto_hang_up=False),
            ),
            allowed_origins=[],
        ),
    )
    monkeypatch.setattr(bot_module.SETTINGS, "user_idle_warning_seconds", 0.01)
    monkeypatch.setattr(bot_module.SETTINGS, "user_idle_max_warnings", 2)
    harness = await _build_offline_pipeline(
        monkeypatch,
        completions=[[]],
        transport=transport,
    )

    runner_task = asyncio.create_task(PipelineRunner(handle_sigint=False).run(harness.task))
    try:
        coordinator = harness.task._voice_agent_call_continuation
        await coordinator.on_user_context_updated(request_generation=False)
        await harness.task.queue_frames([UserStoppedSpeakingFrame(), _context_frame()])
        await _wait_for_spoken_text_fragment(RECOVERY_MESSAGE)
        # Only the actual output transport can announce the end of playback;
        # no BotStoppedSpeakingFrame is injected by this test.
        await _wait_for_spoken_text_fragment("Você ainda está aí?")
        await harness.task.queue_frames([EndFrame()])
        await asyncio.wait_for(runner_task, timeout=3)
    finally:
        if not runner_task.done():
            await harness.task.queue_frames([EndFrame()])
            runner_task.cancel()
            with suppress(asyncio.CancelledError):
                await runner_task
        harness.close()

    assert _combined_spoken_text().startswith(RECOVERY_MESSAGE)
    assert any("Você ainda está aí?" in text for text in _DeterministicTTSService.spoken_texts)
    assert any(sample not in (0xFF, 0x7F) for packet in media for sample in packet)

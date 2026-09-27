from __future__ import annotations

import asyncio
import math
import struct
from pathlib import Path
from typing import Any, cast

import pytest


def _pcm_tone(sample_rate: int, frequency: float, frames: int, amplitude: int = 6000) -> bytes:
    samples = bytearray()
    for index in range(frames):
        value = int(amplitude * math.sin(2 * math.pi * frequency * index / sample_rate))
        samples.extend(struct.pack("<h", value))
    return bytes(samples)


class _PassthroughProcessor:
    @staticmethod
    def build(name: str) -> Any:
        from pipecat.processors.frame_processor import FrameProcessor

        class Processor(FrameProcessor):
            async def process_frame(self, frame: Any, direction: Any) -> None:
                await super().process_frame(frame, direction)
                await self.push_frame(frame, direction)

        return Processor(name=name)


def _install_inert_pipeline(monkeypatch: pytest.MonkeyPatch, bot_module: Any) -> None:
    from pipecat.processors.frame_processor import FrameProcessor

    class FakeLLM(FrameProcessor):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(name="llm")

        def register_function(self, name: str, handler: object) -> None:
            return None

        async def process_frame(self, frame: Any, direction: Any) -> None:
            await super().process_frame(frame, direction)
            await self.push_frame(frame, direction)

    class FakeTTS(FrameProcessor):
        class InputParams:
            def __init__(self, *args: object, **kwargs: object) -> None:
                return None

        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(name="tts")

        async def process_frame(self, frame: Any, direction: Any) -> None:
            await super().process_frame(frame, direction)
            await self.push_frame(frame, direction)

    class FakeContext:
        def __init__(self, messages: list[dict[str, str]], tools: object) -> None:
            self.messages = messages
            self.tools = tools

    class FakeContextAggregator:
        def __init__(self) -> None:
            self.user_processor = _PassthroughProcessor.build("context-user")
            self.assistant_processor = _PassthroughProcessor.build("context-assistant")

        def user(self) -> Any:
            return self.user_processor

        def assistant(self) -> Any:
            return self.assistant_processor

    monkeypatch.setattr(
        bot_module,
        "CartesiaSTTService",
        lambda *a, **k: _PassthroughProcessor.build("stt"),
    )
    monkeypatch.setattr(bot_module, "CartesiaTTSService", FakeTTS)
    monkeypatch.setattr(bot_module, "OpenAILLMService", FakeLLM)
    monkeypatch.setattr(bot_module, "OpenAILLMContext", FakeContext)
    monkeypatch.setattr(bot_module, "_build_llm_settings", lambda **kwargs: object())
    monkeypatch.setattr(bot_module, "_build_vad_analyzer", lambda: object())
    monkeypatch.setattr(
        bot_module,
        "_create_context_aggregator",
        lambda *a, **k: FakeContextAggregator(),
    )
    monkeypatch.setattr(bot_module.SETTINGS, "recording_enabled", True)
    monkeypatch.setattr(bot_module.SETTINGS, "recording_sample_rate", 16000)
    monkeypatch.setattr(bot_module.SETTINGS, "parallel_context_prefetch", False)


class _FakeTransport:
    def __init__(self, output_processor: Any | None = None) -> None:
        self.handlers: dict[str, Any] = {}
        self.output_processor = output_processor

    def input(self) -> Any:
        return _PassthroughProcessor.build("transport-input")

    def output(self) -> Any:
        return self.output_processor or _PassthroughProcessor.build("transport-output")

    def event_handler(self, name: str) -> Any:
        def decorate(handler: Any) -> Any:
            self.handlers[name] = handler
            return handler

        return decorate


class _FakeContext:
    messages: list[dict[str, str]] = []


class _FakeTask:
    def __init__(self) -> None:
        self.cancel_called = False
        self.stop_called = False
        self.queued_batches: list[list[Any]] = []
        self.handlers: dict[str, Any] = {}

    def event_handler(self, name: str) -> Any:
        def decorate(handler: Any) -> Any:
            self.handlers[name] = handler
            return handler
        return decorate

    async def queue_frames(self, frames: list[Any]) -> None:
        self.queued_batches.append(frames)

    async def cancel(self) -> None:
        self.cancel_called = True

    async def stop_when_done(self) -> None:
        self.stop_called = True


@pytest.mark.asyncio
async def test_cancel_frame_preserves_final_audio_in_real_inert_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pipecat.frames.frames import CancelFrame, InputAudioRawFrame, OutputAudioRawFrame
    from pipecat.pipeline.runner import PipelineRunner

    import voice_agent.bot as bot_module
    from voice_agent.tools._execution import ToolExecutionSession
    from voice_agent.tools.policy import ToolRuntimeContext

    _install_inert_pipeline(monkeypatch, bot_module)
    caller_audio = _pcm_tone(16000, frequency=440, frames=1600)
    bot_audio = _pcm_tone(16000, frequency=880, frames=1600)
    session = ToolExecutionSession.from_runtime_context(ToolRuntimeContext(), call_sid="CA-CANCEL")

    try:
        task, audio_buffer, _ = await bot_module.create_bot_pipeline(
            _FakeTransport(),
            caller_phone="",
            call_sid="CA-CANCEL",
            tools=[],
            tool_handlers={},
            execution_session=session,
            enable_prefetch=False,
        )
        assert audio_buffer is not None
        capture = getattr(audio_buffer, bot_module.FINAL_AUDIO_CAPTURE_ATTR)

        await task.queue_frames(
            [
                InputAudioRawFrame(audio=caller_audio, sample_rate=16000, num_channels=1),
                OutputAudioRawFrame(audio=bot_audio, sample_rate=16000, num_channels=1),
                CancelFrame(),
            ]
        )
        await PipelineRunner(handle_sigint=False).run(task)
    finally:
        session.close()

    captured = capture.captured_audio
    assert captured is not None
    assert captured.user_audio_data == caller_audio
    assert captured.bot_audio_data == b"\x00" * len(caller_audio)
    assert captured.audio_data


@pytest.mark.asyncio
async def test_empty_prerecorded_greeting_falls_back_with_explicit_log(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import voice_agent.bot as bot_module
    import voice_agent.services.pre_recorded as pre_recorded

    task = _FakeTask()

    class FakeRunner:
        def __init__(self, *args: object, **kwargs: object) -> None:
            return None

        async def run(self, task: _FakeTask) -> None:
            return None

    async def fake_create_bot_pipeline(*args: object, **kwargs: object) -> tuple[Any, Any, Any]:
        return task, None, _FakeContext()

    monkeypatch.setattr(bot_module, "create_bot_pipeline", fake_create_bot_pipeline)
    monkeypatch.setattr(bot_module, "PipelineRunner", FakeRunner)
    monkeypatch.setattr(bot_module.SETTINGS, "greeting_audio_enabled", True)
    monkeypatch.setattr(bot_module.SETTINGS, "recording_enabled", False)
    monkeypatch.setattr(bot_module.SETTINGS, "auto_save_call_summary", False)
    monkeypatch.setattr(pre_recorded, "get_clip_frames", lambda clip_name: [])

    await bot_module.run_bot(
        _FakeTransport(),
        caller_phone="+15550001001",
        call_sid="CA-EMPTY-GREETING",
        tools=[],
        tool_handlers={},
    )

    from pipecat.frames.frames import LLMRunFrame

    assert any(isinstance(frame, LLMRunFrame) for batch in task.queued_batches for frame in batch)
    assert "pre-recorded greeting unavailable; falling back to LLM greeting" in caplog.text


@pytest.mark.asyncio
async def test_disconnect_during_queued_greeting_cancels_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import AsyncMock

    from pipecat.frames.frames import (
        LLMFullResponseEndFrame,
        LLMFullResponseStartFrame,
    )
    from pipecat.processors.frame_processor import FrameDirection

    import voice_agent.bot as bot_module
    import voice_agent.services.pre_recorded as pre_recorded
    from voice_agent.processors.llm_empty_response import LLMEmptyResponseRecoveryProcessor

    transport = _FakeTransport()
    task = _FakeTask()
    recovery = LLMEmptyResponseRecoveryProcessor()
    forwarded = AsyncMock()
    monkeypatch.setattr(recovery, "push_frame", forwarded)
    setattr(task, bot_module.EMPTY_RESPONSE_HANDLER_ATTR, recovery)
    await recovery.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
    original_cancel = task.cancel

    async def cancel_with_late_completion() -> None:
        # The disconnect callback must disarm recovery before slow cancellation
        # lets the provider's final response boundary arrive.
        await recovery.process_frame(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM)
        assert not any(
            call.args[0].metadata.get("source") == "empty_response_recovery"
            for call in forwarded.await_args_list
        )
        await original_cancel()

    monkeypatch.setattr(task, "cancel", cancel_with_late_completion)

    class DisconnectingOutput:
        async def queue_frame(self, frame: Any) -> None:
            task.queued_batches.append([frame])
            await transport.handlers["on_client_disconnected"](transport, object())

    transport.output_processor = DisconnectingOutput()

    class FakeRunner:
        def __init__(self, *args: object, **kwargs: object) -> None:
            return None

        async def run(self, task: _FakeTask) -> None:
            await task.handlers["on_pipeline_started"](task, object())

    async def fake_create_bot_pipeline(*args: object, **kwargs: object) -> tuple[Any, Any, Any]:
        return task, None, _FakeContext()

    monkeypatch.setattr(bot_module, "create_bot_pipeline", fake_create_bot_pipeline)
    monkeypatch.setattr(bot_module, "PipelineRunner", FakeRunner)
    monkeypatch.setattr(bot_module.SETTINGS, "greeting_audio_enabled", True)
    monkeypatch.setattr(bot_module.SETTINGS, "recording_enabled", False)
    monkeypatch.setattr(bot_module.SETTINGS, "auto_save_call_summary", False)
    monkeypatch.setattr(
        pre_recorded,
        "get_clip_frames",
        lambda clip_name: [bytes([0xFF]) * pre_recorded.MULAW_FRAME_SIZE],
    )

    await bot_module.run_bot(
        transport,
        caller_phone="+15550001001",
        call_sid="CA-DISCONNECT-GREETING",
        tools=[],
        tool_handlers={},
    )

    assert task.cancel_called is True
    assert len(task.queued_batches) == 1  # Disconnect prevents the queued audio itself.
    await recovery.cleanup()


@pytest.mark.asyncio
async def test_disconnect_during_running_utility_tool_closes_session_without_owned_task_leak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import voice_agent.bot as bot_module
    import voice_agent.tools as tools_module
    from voice_agent.tools._execution import bind_handler_provenance

    original_get_all_tools = tools_module.get_all_tools
    original_get_tool_handlers = tools_module.get_tool_handlers
    from pipecat.services.llm_service import FunctionCallParams

    from voice_agent.tools._execution import ToolExecutionSession

    captured_session: ToolExecutionSession | None = None
    captured_handlers: dict[str, Any] = {}
    params_results: list[dict[str, Any]] = []
    tool_started = asyncio.Event()
    release_tool = asyncio.Event()
    transport = _FakeTransport()
    task = _FakeTask()

    class ParamsStub:
        arguments = {"operation": "add", "a": 2, "b": 3}
        tool_call_id = "calculate-live-tool"

        async def result_callback(self, result: dict[str, Any]) -> None:
            params_results.append(result)

    class FakeRunner:
        def __init__(self, *args: object, **kwargs: object) -> None:
            return None

        async def run(self, task: _FakeTask) -> None:
            tool_task = asyncio.create_task(captured_handlers["calculate"](ParamsStub()))
            await tool_started.wait()
            await transport.handlers["on_client_disconnected"](transport, object())
            release_tool.set()
            await tool_task

    async def fake_create_bot_pipeline(*args: object, **kwargs: object) -> tuple[Any, Any, Any]:
        nonlocal captured_session
        captured_session = cast(ToolExecutionSession, kwargs["execution_session"])
        captured_handlers.update(cast(dict[str, Any], kwargs["tool_handlers"]))
        return task, None, _FakeContext()

    def fake_get_all_tools(**kwargs: object) -> list[dict[str, Any]]:
        return original_get_all_tools(allowlist=["calculate"], crm_scope=None)

    def fake_get_tool_handlers(**kwargs: object) -> dict[str, Any]:
        session = cast(ToolExecutionSession, kwargs["execution_session"])
        real_handler = original_get_tool_handlers(
            allowlist=["calculate"],
            execution_session=session,
        )["calculate"]

        async def calculate(params: ParamsStub) -> None:
            tool_started.set()
            await release_tool.wait()
            await real_handler(cast(FunctionCallParams, params))

        bind_handler_provenance(calculate, session)
        return {"calculate": calculate}

    monkeypatch.setattr(bot_module, "create_bot_pipeline", fake_create_bot_pipeline)
    monkeypatch.setattr(bot_module, "PipelineRunner", FakeRunner)
    monkeypatch.setattr(tools_module, "get_all_tools", fake_get_all_tools)
    monkeypatch.setattr(tools_module, "get_tool_handlers", fake_get_tool_handlers)
    monkeypatch.setattr(bot_module.SETTINGS, "greeting_audio_enabled", False)
    monkeypatch.setattr(bot_module.SETTINGS, "recording_enabled", False)
    monkeypatch.setattr(bot_module.SETTINGS, "auto_save_call_summary", False)

    before = {existing for existing in asyncio.all_tasks() if not existing.done()}
    await bot_module.run_bot(
        transport,
        caller_phone="+15550001001",
        call_sid="CA-DISCONNECT-TOOL",
        tools=None,
        tool_handlers={},
        skip_greeting=True,
    )
    after = {existing for existing in asyncio.all_tasks() if not existing.done()}

    assert params_results == [{"operation": "add", "a": 2, "b": 3, "result": 5}]
    assert task.cancel_called is True
    assert captured_session is not None and captured_session.is_closed is True
    assert after - before == set()


@pytest.mark.asyncio
async def test_recording_save_failure_is_visible_and_session_closes(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import voice_agent.bot as bot_module
    import voice_agent.services.recording as recording_module
    from voice_agent.tools._execution import ToolExecutionSession

    captured_session: ToolExecutionSession | None = None
    task = _FakeTask()
    final_capture = recording_module.FinalAudioCapture()
    final_capture._captured = recording_module.CapturedAudio(
        audio_data=b"\x01\x00" * 1600,
        sample_rate=16000,
        num_channels=1,
    )

    class FakeBuffer:
        _recording = False

        async def stop_recording(self) -> None:
            return None

    fake_buffer = FakeBuffer()
    setattr(fake_buffer, bot_module.FINAL_AUDIO_CAPTURE_ATTR, final_capture)

    class FakeRunner:
        def __init__(self, *args: object, **kwargs: object) -> None:
            return None

        async def run(self, task: _FakeTask) -> None:
            return None

    class FailingRecordingService:
        async def save_captured_recording(self, *args: object, **kwargs: object) -> str:
            raise RuntimeError("disk full")

    async def fake_create_bot_pipeline(*args: object, **kwargs: object) -> tuple[Any, Any, Any]:
        nonlocal captured_session
        captured_session = cast(ToolExecutionSession, kwargs["execution_session"])
        return task, fake_buffer, _FakeContext()

    monkeypatch.setattr(bot_module, "create_bot_pipeline", fake_create_bot_pipeline)
    monkeypatch.setattr(bot_module, "PipelineRunner", FakeRunner)
    monkeypatch.setattr(
        recording_module,
        "get_recording_service",
        lambda: FailingRecordingService(),
    )
    monkeypatch.setattr(bot_module.SETTINGS, "greeting_audio_enabled", False)
    monkeypatch.setattr(bot_module.SETTINGS, "recording_enabled", True)
    monkeypatch.setattr(bot_module.SETTINGS, "auto_save_call_summary", False)

    await bot_module.run_bot(
        _FakeTransport(),
        caller_phone="+15550001001",
        call_sid="CA-SAVE-FAIL",
        tools=[],
        tool_handlers={},
        skip_greeting=True,
    )

    assert "Failed to save recording: disk full" in caplog.text
    assert captured_session is not None and captured_session.is_closed is True


@pytest.mark.asyncio
async def test_caller_only_recording_fails_closed_when_track_capture_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import voice_agent.services.recording as recording_module

    monkeypatch.setattr(recording_module.SETTINGS, "recording_enabled", True)
    monkeypatch.setattr(recording_module.SETTINGS, "recording_path", str(tmp_path))
    monkeypatch.setattr(recording_module.SETTINGS, "recording_format", "wav")
    monkeypatch.setattr(recording_module.SETTINGS, "recording_sample_rate", 16000)
    monkeypatch.setattr(recording_module.SETTINGS, "recording_include_bot_audio", False)

    mixed_audio = _pcm_tone(16000, frequency=440, frames=1600)
    captured = recording_module.CapturedAudio(
        audio_data=mixed_audio,
        sample_rate=16000,
        num_channels=1,
        user_audio_data=None,
        bot_audio_data=None,
    )

    result = await recording_module.RecordingService().save_captured_recording(
        captured,
        "CA-CALLER-ONLY-MISSING-TRACK",
    )

    assert result is None
    assert "Caller-only recording requested but caller track is unavailable" in caplog.text
    assert list(tmp_path.iterdir()) == []


@pytest.mark.asyncio
async def test_recording_disabled_does_not_create_recording_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import voice_agent.bot as bot_module
    import voice_agent.services.recording as recording_module

    task = _FakeTask()
    save_called = False

    class FakeBuffer:
        _recording = False

        async def stop_recording(self) -> None:
            return None

    class FakeRunner:
        def __init__(self, *args: object, **kwargs: object) -> None:
            return None

        async def run(self, task: _FakeTask) -> None:
            return None

    class RecordingServiceShouldNotRun:
        async def save_captured_recording(self, *args: object, **kwargs: object) -> str:
            nonlocal save_called
            save_called = True
            return str(tmp_path / "unexpected.wav")

    async def fake_create_bot_pipeline(*args: object, **kwargs: object) -> tuple[Any, Any, Any]:
        return task, FakeBuffer(), _FakeContext()

    monkeypatch.setattr(bot_module, "create_bot_pipeline", fake_create_bot_pipeline)
    monkeypatch.setattr(bot_module, "PipelineRunner", FakeRunner)
    monkeypatch.setattr(
        recording_module,
        "get_recording_service",
        lambda: RecordingServiceShouldNotRun(),
    )
    monkeypatch.setattr(bot_module.SETTINGS, "greeting_audio_enabled", False)
    monkeypatch.setattr(bot_module.SETTINGS, "recording_enabled", False)
    monkeypatch.setattr(bot_module.SETTINGS, "auto_save_call_summary", False)

    await bot_module.run_bot(
        _FakeTransport(),
        caller_phone="+15550001001",
        call_sid="CA-RECORDING-DISABLED",
        tools=[],
        tool_handlers={},
        skip_greeting=True,
    )

    assert save_called is False
    assert list(tmp_path.iterdir()) == []

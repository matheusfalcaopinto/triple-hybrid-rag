from __future__ import annotations

import asyncio
import base64
import json
import math
import struct
import wave
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest


def _pcm_tone(sample_rate: int, frequency: float, frames: int, amplitude: int = 6000) -> bytes:
    samples = bytearray()
    for index in range(frames):
        value = int(amplitude * math.sin(2 * math.pi * frequency * index / sample_rate))
        samples.extend(struct.pack("<h", value))
    return bytes(samples)


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupt_greeting", [False, True])
async def test_greeting_reaches_twilio_without_becoming_stt_input(
    monkeypatch: pytest.MonkeyPatch,
    interrupt_greeting: bool,
) -> None:
    """Exercise the installed STT dispatcher and real Twilio output transport."""
    from pipecat.frames.frames import InterruptionFrame
    from pipecat.pipeline.runner import PipelineRunner
    from pipecat.serializers.twilio import TwilioFrameSerializer
    from pipecat.services.cartesia.stt import CartesiaSTTService
    from pipecat.transports.websocket.fastapi import (
        FastAPIWebsocketParams,
        FastAPIWebsocketTransport,
    )
    from starlette.websockets import WebSocketState

    import voice_agent.bot as bot_module
    import voice_agent.services.pre_recorded as pre_recorded
    import voice_agent.services.recording as recording_module

    _install_inert_pipeline_dependencies(monkeypatch, bot_module)
    # Compare captured PCM at the transport rate; avoid the resampler's startup
    # buffering overwhelming this deliberately short interruption fixture.
    monkeypatch.setattr(bot_module.SETTINGS, "recording_sample_rate", 8000)
    recognized_audio: list[bytes] = []
    media: list[bytes] = []
    saved_captures: list[Any] = []
    sent = asyncio.Event()
    first_packet = asyncio.Event()
    cleared = asyncio.Event()
    audio_after_clear: list[bytes] = []
    # Distinct caller/greeting samples make accidental audio loopback unambiguous.
    greeting = [bytes([0x90]) * 160] * (20 if interrupt_greeting else 4)
    caller_mulaw = bytes([0xB0]) * 160

    class OfflineSTT(CartesiaSTTService):
        async def _connect(self) -> None:
            pass

        async def _disconnect(self) -> None:
            pass

        async def run_stt(self, audio: bytes) -> Any:
            recognized_audio.append(audio)
            yield None

    class Socket:
        application_state = WebSocketState.CONNECTED
        client_state = WebSocketState.CONNECTED
        headers: dict[str, str] = {}

        def __init__(self) -> None:
            self.messages: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
            self.messages.put_nowait({
                "type": "websocket.receive",
                "text": json.dumps({
                    "event": "media",
                    "media": {"payload": base64.b64encode(caller_mulaw).decode()},
                }),
            })

        async def receive(self) -> dict[str, Any]:
            return await self.messages.get()

        async def send_text(self, text: str) -> None:
            message = json.loads(text)
            if message["event"] == "media":
                payload = base64.b64decode(message["media"]["payload"])
                media.append(payload)
                first_packet.set()
                if cleared.is_set():
                    audio_after_clear.append(payload)
                if sum(map(len, media)) >= 640:
                    sent.set()
            elif message["event"] == "clear":
                cleared.set()

        async def close(self) -> None:
            self.application_state = WebSocketState.DISCONNECTED
            self.client_state = WebSocketState.DISCONNECTED
            self.messages.put_nowait({"type": "websocket.disconnect"})

    class FiniteRunner(PipelineRunner):
        async def run(self, task: Any) -> None:
            async def finish() -> None:
                if interrupt_greeting:
                    await asyncio.wait_for(first_packet.wait(), timeout=3)
                    await task.queue_frames([InterruptionFrame()])
                    await asyncio.wait_for(cleared.wait(), timeout=3)
                else:
                    await asyncio.wait_for(sent.wait(), timeout=3)
                await task.stop_when_done()

            stopper = asyncio.create_task(finish())
            try:
                await asyncio.wait_for(super().run(task), timeout=5)
                await stopper
            finally:
                stopper.cancel()

    serializer = TwilioFrameSerializer(
        stream_sid="MZ-GREETING",
        params=TwilioFrameSerializer.InputParams(auto_hang_up=False),
    )
    transport = FastAPIWebsocketTransport(Socket(), FastAPIWebsocketParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
        audio_in_sample_rate=8000,
        audio_out_sample_rate=8000,
        serializer=serializer,
        allowed_origins=[],
    ))
    monkeypatch.setattr(bot_module, "CartesiaSTTService", OfflineSTT)
    monkeypatch.setattr(bot_module, "PipelineRunner", FiniteRunner)
    monkeypatch.setattr(bot_module.SETTINGS, "greeting_audio_enabled", True)
    monkeypatch.setattr(bot_module.SETTINGS, "auto_save_call_summary", False)
    monkeypatch.setattr(pre_recorded, "get_clip_frames", lambda name: greeting)

    class RecordingProbe:
        async def save_captured_recording(
            self,
            captured: Any,
            call_sid: str,
            caller_phone: str = "",
        ) -> str:
            del call_sid, caller_phone
            saved_captures.append(captured)
            return "/tmp/captured-greeting.wav"

    monkeypatch.setattr(recording_module, "get_recording_service", lambda: RecordingProbe())

    await bot_module.run_bot(transport, call_sid="CA-GREETING-ROUTE", tools=[], tool_handlers={})

    caller_pcm = b"".join(await bot_module._decode_mulaw_frames_to_pcm([caller_mulaw]))
    greeting_pcm = b"".join(await bot_module._decode_mulaw_frames_to_pcm(greeting))
    assert b"".join(recognized_audio) == caller_pcm
    assert len(saved_captures) == 1
    captured = saved_captures[0]
    assert captured is not None
    assert captured.bot_audio_data is not None
    captured_bot_audio = captured.bot_audio_data.rstrip(b"\x00")
    assert captured_bot_audio
    assert greeting_pcm.startswith(captured_bot_audio)
    if interrupt_greeting:
        assert cleared.is_set()
        assert len(b"".join(media).replace(b"\xff", b"")) < len(b"".join(greeting))
        assert not b"".join(audio_after_clear).replace(b"\xff", b"")
    else:
        assert b"".join(media)[:640] == b"".join(greeting)
        assert captured_bot_audio == greeting_pcm


class _PassThroughProcessor:
    @staticmethod
    def build(name: str) -> Any:
        from pipecat.processors.frame_processor import FrameProcessor

        class Processor(FrameProcessor):
            async def process_frame(self, frame: Any, direction: Any) -> None:
                await super().process_frame(frame, direction)
                await self.push_frame(frame, direction)

        return Processor(name=name)


class _TransmissionBoundaryProcessor:
    """Pass through transmitted audio, but drop queued bot audio after interruption."""

    def __init__(self, name: str = "transport-output") -> None:
        from pipecat.processors.frame_processor import FrameProcessor

        class Processor(FrameProcessor):
            interrupted = False

            async def process_frame(self, frame: Any, direction: Any) -> None:
                from pipecat.frames.frames import InterruptionFrame, OutputAudioRawFrame

                await super().process_frame(frame, direction)
                if isinstance(frame, InterruptionFrame):
                    self.interrupted = True
                    await self.push_frame(frame, direction)
                    return
                if self.interrupted and isinstance(frame, OutputAudioRawFrame):
                    return
                await self.push_frame(frame, direction)

        self.processor = Processor(name=name)


def _install_inert_pipeline_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    bot_module: Any,
) -> None:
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
            self.constructor_kwargs = kwargs

        async def process_frame(self, frame: Any, direction: Any) -> None:
            await super().process_frame(frame, direction)
            await self.push_frame(frame, direction)

    class FakeContext:
        def __init__(self, messages: list[dict[str, str]], tools: object) -> None:
            self.messages = messages
            self.tools = tools

    class FakeContextAggregator:
        def __init__(self) -> None:
            self.user_processor = _PassThroughProcessor.build("context-user")
            self.assistant_processor = _PassThroughProcessor.build("context-assistant")

        def user(self) -> Any:
            return self.user_processor

        def assistant(self) -> Any:
            return self.assistant_processor

    monkeypatch.setattr(
        bot_module,
        "CartesiaSTTService",
        lambda *a, **k: _PassThroughProcessor.build("stt"),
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
    monkeypatch.setattr(bot_module.SETTINGS, "auto_save_call_summary", False)
    monkeypatch.setattr(bot_module.SETTINGS, "parallel_context_prefetch", False)


class _FakeTransport:
    def __init__(self, output_processor: Any | None = None) -> None:
        self.input_processor = _PassThroughProcessor.build("transport-input")
        self.output_processor = output_processor or _PassThroughProcessor.build("transport-output")

    def input(self) -> Any:
        return self.input_processor

    def output(self) -> Any:
        return self.output_processor


@pytest.mark.asyncio
async def test_prerecorded_greeting_is_decoded_to_pcm_before_queueing(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import voice_agent.bot as bot_module
    import voice_agent.services.pre_recorded as pre_recorded

    queued_batches: list[list[Any]] = []

    class FakeTask:
        handlers: dict[str, Any] = {}

        def event_handler(self, name: str) -> Any:
            def decorate(handler: Any) -> Any:
                self.handlers[name] = handler
                return handler
            return decorate

        async def queue_frames(self, frames: list[Any]) -> None:
            queued_batches.append(frames)

        async def cancel(self) -> None:
            return None

    class FakeContext:
        messages: list[dict[str, str]] = []

    class FakeBuffer:
        _recording = False

    class FakeRunner:
        def __init__(self, *args: object, **kwargs: object) -> None:
            return None

        async def run(self, task: FakeTask) -> None:
            await task.handlers["on_pipeline_started"](task, object())

    class FakeTransport:
        def output(self) -> Any:
            return self

        async def queue_frame(self, frame: Any) -> None:
            queued_batches.append([frame])

        def event_handler(self, name: str) -> Any:
            def decorate(handler: Any) -> Any:
                return handler

            return decorate

    raw_mulaw_frame = bytes([0xFF]) * pre_recorded.MULAW_FRAME_SIZE
    assert pre_recorded._split_into_frames(raw_mulaw_frame) == [raw_mulaw_frame]

    async def fake_create_bot_pipeline(*args: object, **kwargs: object) -> tuple[Any, Any, Any]:
        return FakeTask(), FakeBuffer(), FakeContext()

    monkeypatch.setattr(bot_module, "create_bot_pipeline", fake_create_bot_pipeline)
    monkeypatch.setattr(bot_module, "PipelineRunner", FakeRunner)
    monkeypatch.setattr(bot_module.SETTINGS, "greeting_audio_enabled", True)
    monkeypatch.setattr(bot_module.SETTINGS, "greeting_audio_clip", "greetings")
    monkeypatch.setattr(bot_module.SETTINGS, "recording_enabled", False)
    monkeypatch.setattr(bot_module.SETTINGS, "auto_save_call_summary", False)
    monkeypatch.setattr(pre_recorded, "get_clip_frames", lambda clip_name: [raw_mulaw_frame])

    await bot_module.run_bot(
        FakeTransport(),
        caller_phone="+15550001001",
        call_sid="CA-GREETING",
        tools=[],
        tool_handlers={},
    )

    from pipecat.frames.frames import LLMRunFrame, OutputAudioRawFrame
    from pipecat.serializers.twilio import TwilioFrameSerializer

    assert queued_batches
    assert not any(isinstance(frame, LLMRunFrame) for batch in queued_batches for frame in batch)
    greeting_frame = next(
        frame for batch in queued_batches for frame in batch
        if isinstance(frame, OutputAudioRawFrame)
    )
    assert isinstance(greeting_frame, OutputAudioRawFrame)
    assert greeting_frame.sample_rate == 8000
    assert greeting_frame.num_channels == 1
    assert len(greeting_frame.audio) == 320
    assert greeting_frame.num_frames == 160
    assert greeting_frame.audio == b"\x00\x00" * 160

    serializer = TwilioFrameSerializer(
        stream_sid="MZ123",
        params=TwilioFrameSerializer.InputParams(auto_hang_up=False),
    )
    serialized = await serializer.serialize(greeting_frame)
    assert serialized is not None
    message = json.loads(serialized)
    assert len(base64.b64decode(message["media"]["payload"])) == pre_recorded.MULAW_FRAME_SIZE
    assert "Triggering LLM greeting" not in caplog.text


@pytest.mark.asyncio
async def test_missing_prerecorded_greeting_falls_back_to_llm(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import voice_agent.bot as bot_module
    import voice_agent.services.pre_recorded as pre_recorded

    queued_batches: list[list[Any]] = []

    class FakeTask:
        async def queue_frames(self, frames: list[Any]) -> None:
            queued_batches.append(frames)

        async def cancel(self) -> None:
            return None

    class FakeContext:
        messages: list[dict[str, str]] = []

    class FakeRunner:
        def __init__(self, *args: object, **kwargs: object) -> None:
            return None

        async def run(self, task: FakeTask) -> None:
            return None

    class FakeTransport:
        def event_handler(self, name: str) -> Any:
            def decorate(handler: Any) -> Any:
                return handler

            return decorate

    async def fake_create_bot_pipeline(*args: object, **kwargs: object) -> tuple[Any, Any, Any]:
        return FakeTask(), None, FakeContext()

    def missing_clip(clip_name: str) -> list[bytes]:
        raise FileNotFoundError(clip_name)

    monkeypatch.setattr(bot_module, "create_bot_pipeline", fake_create_bot_pipeline)
    monkeypatch.setattr(bot_module, "PipelineRunner", FakeRunner)
    monkeypatch.setattr(bot_module.SETTINGS, "greeting_audio_enabled", True)
    monkeypatch.setattr(bot_module.SETTINGS, "recording_enabled", False)
    monkeypatch.setattr(bot_module.SETTINGS, "auto_save_call_summary", False)
    monkeypatch.setattr(pre_recorded, "get_clip_frames", missing_clip)

    await bot_module.run_bot(
        FakeTransport(),
        caller_phone="+15550001001",
        call_sid="CA-FALLBACK",
        tools=[],
        tool_handlers={},
    )

    from pipecat.frames.frames import LLMRunFrame

    assert any(isinstance(frame, LLMRunFrame) for batch in queued_batches for frame in batch)
    assert "pre-recorded greeting unavailable; falling back to LLM greeting" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("text_mode, expected_buffer", [("token", 100), ("sentence", 0)])
async def test_create_bot_pipeline_records_after_transport_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    text_mode: str,
    expected_buffer: int,
) -> None:
    import voice_agent.bot as bot_module
    from voice_agent.tools._execution import ToolExecutionSession
    from voice_agent.tools.policy import ToolRuntimeContext

    _install_inert_pipeline_dependencies(monkeypatch, bot_module)
    monkeypatch.setattr(bot_module.SETTINGS, "tts_provider", "cartesia")
    monkeypatch.setattr(bot_module.SETTINGS, "cartesia_text_aggregation_mode", text_mode)
    monkeypatch.setattr(bot_module.SETTINGS, "cartesia_max_buffer_delay_ms", 100)
    monkeypatch.setattr(bot_module.SETTINGS, "stt_diagnostic_capture_dir", str(tmp_path))

    session = ToolExecutionSession.from_runtime_context(ToolRuntimeContext(), call_sid="CA-ORDER")
    task, audio_buffer, _ = await bot_module.create_bot_pipeline(
        _FakeTransport(),
        caller_phone="",
        call_sid="CA-ORDER",
        tools=[],
        tool_handlers={},
        execution_session=session,
        enable_prefetch=False,
    )

    assert audio_buffer is not None
    def flatten(processor: Any) -> list[Any]:
        children = getattr(processor, "processors", None)
        if not children:
            return [processor]
        flattened: list[Any] = []
        for child in children:
            flattened.extend(flatten(child))
        return flattened

    processors = flatten(task.pipeline)
    names = [str(processor) for processor in processors]

    output_index = processors.index(next(p for p in processors if str(p) == "transport-output"))
    from voice_agent.processors.stt_input_capture import (
        SentAudioCaptureProcessor,
        STTInputCaptureProcessor,
    )

    input_capture_index = processors.index(
        next(p for p in processors if isinstance(p, STTInputCaptureProcessor))
    )
    output_capture_index = processors.index(
        next(p for p in processors if isinstance(p, SentAudioCaptureProcessor))
    )
    buffer_index = processors.index(audio_buffer)
    assistant_index = processors.index(
        next(p for p in processors if str(p) == "context-assistant")
    )
    stt_index = processors.index(next(p for p in processors if str(p) == "stt"))
    tts = next(p for p in processors if str(p) == "tts")

    assert input_capture_index < stt_index < output_index
    assert output_index < output_capture_index < buffer_index < assistant_index, names
    assert tts.constructor_kwargs["text_aggregation_mode"] == text_mode
    assert tts.constructor_kwargs["max_buffer_delay_ms"] == expected_buffer
    session.close()


@pytest.mark.asyncio
async def test_create_bot_pipeline_sends_portuguese_to_cartesia_websocket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from urllib.parse import parse_qs, urlsplit

    from pipecat.frames.frames import EndFrame
    from pipecat.pipeline.runner import PipelineRunner
    from pipecat.services.cartesia.stt import CartesiaSTTService

    import voice_agent.bot as bot_module
    from voice_agent.tools._execution import ToolExecutionSession
    from voice_agent.tools.policy import ToolRuntimeContext

    _install_inert_pipeline_dependencies(monkeypatch, bot_module)
    monkeypatch.setattr(bot_module.SETTINGS, "cartesia_stt_language", "pt")
    monkeypatch.setattr(bot_module.SETTINGS, "cartesia_stt_model", "ink-whisper")
    monkeypatch.setattr(bot_module.SETTINGS, "cartesia_stt_ttfs_p99_latency", 1.5)
    connection_urls: list[str] = []
    constructor_latencies: list[float] = []

    class OfflineSTT(CartesiaSTTService):
        def __init__(self, **kwargs: Any) -> None:
            constructor_latencies.append(kwargs["ttfs_p99_latency"])
            super().__init__(**kwargs)

        async def _connect(self) -> None:
            # Keep the real provider query builder, without background socket tasks.
            await self._connect_websocket()

        async def _disconnect(self) -> None:
            pass

        async def _websocket_connect(self, uri: str, **kwargs: Any) -> Any:
            connection_urls.append(uri)
            return None

    monkeypatch.setattr(bot_module, "CartesiaSTTService", OfflineSTT)
    session = ToolExecutionSession.from_runtime_context(
        ToolRuntimeContext(), call_sid="CA-STT-LANGUAGE"
    )
    try:
        task, _, _ = await bot_module.create_bot_pipeline(
            _FakeTransport(),
            call_sid="CA-STT-LANGUAGE",
            tools=[],
            tool_handlers={},
            execution_session=session,
            enable_prefetch=False,
        )
        await task.queue_frames([EndFrame()])
        await asyncio.wait_for(PipelineRunner(handle_sigint=False).run(task), timeout=5)

        assert len(connection_urls) == 1
        assert constructor_latencies == [1.5]
        connection = urlsplit(connection_urls[0])
        assert connection.path == "/stt/websocket"
        query = parse_qs(connection.query)
        assert query["language"] == ["pt"]
        assert query["model"] == ["ink-whisper"]
        assert query["sample_rate"] == ["8000"]
    finally:
        session.close()


@pytest.mark.asyncio
async def test_assembled_pipeline_saves_transmitted_caller_and_bot_audio(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from pipecat.audio.utils import mix_audio
    from pipecat.frames.frames import EndFrame, InputAudioRawFrame, OutputAudioRawFrame
    from pipecat.pipeline.runner import PipelineRunner

    import voice_agent.bot as bot_module
    import voice_agent.services.recording as recording_module
    from voice_agent.tools._execution import ToolExecutionSession
    from voice_agent.tools.policy import ToolRuntimeContext

    _install_inert_pipeline_dependencies(monkeypatch, bot_module)
    monkeypatch.setattr(bot_module.SETTINGS, "recording_sample_rate", 16000)
    monkeypatch.setattr(recording_module.SETTINGS, "recording_enabled", True)
    monkeypatch.setattr(recording_module.SETTINGS, "recording_path", str(tmp_path))
    monkeypatch.setattr(recording_module.SETTINGS, "recording_format", "wav")
    monkeypatch.setattr(recording_module.SETTINGS, "recording_sample_rate", 16000)
    monkeypatch.setattr(recording_module.SETTINGS, "recording_include_bot_audio", True)

    caller_audio = _pcm_tone(16000, frequency=440, frames=1600)
    bot_audio = _pcm_tone(16000, frequency=880, frames=1600)
    session = ToolExecutionSession.from_runtime_context(
        ToolRuntimeContext(),
        call_sid="CA-ASSEMBLED",
    )

    try:
        task, audio_buffer, _ = await bot_module.create_bot_pipeline(
            _FakeTransport(),
            caller_phone="",
            call_sid="CA-ASSEMBLED",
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
                EndFrame(),
            ]
        )
        await PipelineRunner(handle_sigint=False).run(task)

        captured = capture.captured_audio
        assert captured is not None
        assert captured.user_audio_data == caller_audio
        assert captured.bot_audio_data == bot_audio
        assert captured.audio_data == mix_audio(caller_audio, bot_audio)

        result = await recording_module.RecordingService().save_captured_recording(
            captured,
            "CA-ASSEMBLED",
        )
    finally:
        session.close()

    assert result is not None
    with wave.open(result, "rb") as wav_file:
        saved = wav_file.readframes(wav_file.getnframes())
        assert wav_file.getframerate() == 16000
        assert wav_file.getnchannels() == 1

    assert saved == mix_audio(caller_audio, bot_audio)


@pytest.mark.asyncio
async def test_assembled_pipeline_does_not_record_bot_audio_dropped_after_interruption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pipecat.frames.frames import (
        EndFrame,
        InputAudioRawFrame,
        InterruptionFrame,
        OutputAudioRawFrame,
    )
    from pipecat.pipeline.runner import PipelineRunner

    import voice_agent.bot as bot_module
    from voice_agent.tools._execution import ToolExecutionSession
    from voice_agent.tools.policy import ToolRuntimeContext

    _install_inert_pipeline_dependencies(monkeypatch, bot_module)
    monkeypatch.setattr(bot_module.SETTINGS, "recording_sample_rate", 16000)

    caller_audio = _pcm_tone(16000, frequency=440, frames=1600)
    dropped_bot_audio = _pcm_tone(16000, frequency=880, frames=1600)
    output_boundary = _TransmissionBoundaryProcessor().processor
    session = ToolExecutionSession.from_runtime_context(
        ToolRuntimeContext(),
        call_sid="CA-INTERRUPT",
    )

    try:
        task, audio_buffer, _ = await bot_module.create_bot_pipeline(
            _FakeTransport(output_processor=output_boundary),
            caller_phone="",
            call_sid="CA-INTERRUPT",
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
                InterruptionFrame(),
                OutputAudioRawFrame(audio=dropped_bot_audio, sample_rate=16000, num_channels=1),
                EndFrame(),
            ]
        )
        await PipelineRunner(handle_sigint=False).run(task)

        captured = capture.captured_audio
    finally:
        session.close()

    assert captured is not None
    assert captured.user_audio_data == caller_audio
    assert captured.bot_audio_data == b"\x00" * len(caller_audio)
    assert captured.audio_data == caller_audio


@pytest.mark.asyncio
async def test_final_audio_capture_saves_mixed_two_sided_wav_by_default(
    tmp_path: Path,
) -> None:
    from pipecat.audio.utils import mix_audio
    from pipecat.frames.frames import EndFrame, InputAudioRawFrame, OutputAudioRawFrame
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.runner import PipelineRunner
    from pipecat.pipeline.task import PipelineParams, PipelineTask
    from pipecat.processors.audio.audio_buffer_processor import AudioBufferProcessor

    from voice_agent.services.recording import FinalAudioCapture, RecordingService

    caller_audio = _pcm_tone(16000, frequency=440, frames=1600)
    bot_audio = _pcm_tone(16000, frequency=880, frames=1600)

    with patch("voice_agent.services.recording.SETTINGS") as settings:
        settings.recording_enabled = True
        settings.recording_path = str(tmp_path)
        settings.recording_format = "wav"
        settings.recording_sample_rate = 16000
        settings.recording_include_bot_audio = True

        buffer = AudioBufferProcessor(sample_rate=16000, num_channels=1)
        capture = FinalAudioCapture()
        capture.attach(buffer)

        await buffer.start_recording()
        task = PipelineTask(
            Pipeline([buffer]),
            params=PipelineParams(audio_in_sample_rate=16000, audio_out_sample_rate=16000),
        )
        await task.queue_frames(
            [
                InputAudioRawFrame(audio=caller_audio, sample_rate=16000, num_channels=1),
                OutputAudioRawFrame(audio=bot_audio, sample_rate=16000, num_channels=1),
                EndFrame(),
            ]
        )
        await PipelineRunner(handle_sigint=False).run(task)

        result = await RecordingService().save_captured_recording(
            capture.captured_audio,
            "CA-MIXED",
        )

    assert result is not None
    with wave.open(result, "rb") as wav_file:
        saved = wav_file.readframes(wav_file.getnframes())
        assert wav_file.getframerate() == 16000
        assert wav_file.getnchannels() == 1

    assert saved == mix_audio(caller_audio, bot_audio)
    assert saved != caller_audio
    assert saved != bot_audio


@pytest.mark.asyncio
async def test_final_audio_capture_saves_caller_only_when_bot_audio_disabled(
    tmp_path: Path,
) -> None:
    from pipecat.frames.frames import EndFrame, InputAudioRawFrame, OutputAudioRawFrame
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.runner import PipelineRunner
    from pipecat.pipeline.task import PipelineParams, PipelineTask
    from pipecat.processors.audio.audio_buffer_processor import AudioBufferProcessor

    from voice_agent.services.recording import FinalAudioCapture, RecordingService

    caller_audio = _pcm_tone(16000, frequency=440, frames=1600)
    bot_audio = _pcm_tone(16000, frequency=880, frames=1600)

    with patch("voice_agent.services.recording.SETTINGS") as settings:
        settings.recording_enabled = True
        settings.recording_path = str(tmp_path)
        settings.recording_format = "wav"
        settings.recording_sample_rate = 16000
        settings.recording_include_bot_audio = False

        buffer = AudioBufferProcessor(sample_rate=16000, num_channels=1)
        capture = FinalAudioCapture()
        capture.attach(buffer)

        await buffer.start_recording()
        task = PipelineTask(
            Pipeline([buffer]),
            params=PipelineParams(audio_in_sample_rate=16000, audio_out_sample_rate=16000),
        )
        await task.queue_frames(
            [
                InputAudioRawFrame(audio=caller_audio, sample_rate=16000, num_channels=1),
                OutputAudioRawFrame(audio=bot_audio, sample_rate=16000, num_channels=1),
                EndFrame(),
            ]
        )
        await PipelineRunner(handle_sigint=False).run(task)

        result = await RecordingService().save_captured_recording(
            capture.captured_audio,
            "CA-CALLER",
        )

    assert result is not None
    with wave.open(result, "rb") as wav_file:
        saved = wav_file.readframes(wav_file.getnframes())
        assert wav_file.getframerate() == 16000
        assert wav_file.getnchannels() == 1

    assert saved == caller_audio
    assert saved != bot_audio

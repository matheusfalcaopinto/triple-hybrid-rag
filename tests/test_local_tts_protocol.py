"""Adversarial ai-local TTS protocol tests for the Pipecat adapter."""

from __future__ import annotations

import asyncio
import base64
import json
import struct
import wave
from collections.abc import AsyncIterator, Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

import httpx
import pytest
from pipecat.frames.frames import ErrorFrame, Frame, TTSAudioRawFrame, TTSStoppedFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from voice_agent.services.local_tts import LocalTTSService
from voice_agent.services.local_tts_config import LocalTTSConfig

MODEL_CASES = [
    ("omnivoice", "k2-fsa/OmniVoice", 24000, "sentence", "auto"),
    ("fish-s2-pro", "fishaudio/s2-pro", 44100, "native", "clone"),
    ("voxcpm2", "openbmb/VoxCPM2", 48000, "native", "auto"),
    ("qwen3-tts-0.6b-base", "Qwen/Qwen3-TTS-12Hz-0.6B-Base", 24000, "native", "clone"),
]


class ChunkedByteStream(httpx.AsyncByteStream):
    def __init__(
        self,
        chunks: list[bytes],
        *,
        release: asyncio.Event | None = None,
    ) -> None:
        self._chunks = chunks
        self._release = release
        self.closed = False
        self.started = asyncio.Event()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            self.started.set()
            if self._release is not None:
                await self._release.wait()
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


class GatedTerminalByteStream(httpx.AsyncByteStream):
    def __init__(self, prefix: bytes, terminal: bytes) -> None:
        self._prefix = prefix
        self._terminal = terminal
        self.prefix_sent = asyncio.Event()
        self.release_terminal = asyncio.Event()
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self._prefix
        self.prefix_sent.set()
        await self.release_terminal.wait()
        yield self._terminal

    async def aclose(self) -> None:
        self.closed = True
        self.release_terminal.set()


def _pcm_samples(count: int, *, seed: int = 1) -> bytes:
    return b"".join(struct.pack("<h", (seed + index) % 32000) for index in range(count))


def _write_wav_fixture(path: Path, sample_rate: int = 16000) -> Path:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(_pcm_samples(8))
    return path


def _config(
    model: str,
    voice_mode: str = "auto",
    *,
    reference_audio: Path | str = "",
    timeout_seconds: float = 2.0,
) -> LocalTTSConfig:
    return LocalTTSConfig(
        base_url="http://ai-local.test/v1",
        model=model,
        api_key="local-secret-token",
        voice_mode=voice_mode,
        reference_audio=str(reference_audio) if reference_audio else "",
        reference_text="texto de referencia" if model == "fish-s2-pro" else "",
        timeout_seconds=timeout_seconds,
    )


def _event(event: str, payload: dict[str, object], *, sep: str = "\n") -> bytes:
    data = json.dumps(payload, separators=(",", ":"))
    return f"event: {event}{sep}data: {data}{sep}{sep}".encode("utf-8")


def _start(
    *,
    model: str = "k2-fsa/OmniVoice",
    sample_rate: int = 24000,
    streaming_mode: str = "sentence",
    overrides: dict[str, object] | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "type": "audio.speech.start",
        "stream_version": 2,
        "model": model,
        "sample_rate": sample_rate,
        "channels": 1,
        "encoding": "pcm_s16le",
        "streaming_mode": streaming_mode,
    }
    if overrides:
        payload.update(overrides)
    return payload


def _chunk(
    audio: bytes,
    *,
    sequence: int = 0,
    sample_offset: int = 0,
    overrides: dict[str, object] | None = None,
) -> dict[str, object]:
    sample_count = len(audio) // 2
    payload: dict[str, object] = {
        "type": "audio.speech.chunk",
        "stream_version": 2,
        "sequence": sequence,
        "sample_offset": sample_offset,
        "sample_count": sample_count,
        "byte_count": len(audio),
        "audio_base64": base64.b64encode(audio).decode("ascii"),
    }
    if overrides:
        payload.update(overrides)
    return payload


def _done(
    *,
    chunks: int = 1,
    sample_count: int = 160,
    overrides: dict[str, object] | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "type": "audio.speech.done",
        "stream_version": 2,
        "chunks": chunks,
        "sample_count": sample_count,
    }
    if overrides:
        payload.update(overrides)
    return payload


def _valid_sse(
    *,
    model: str = "k2-fsa/OmniVoice",
    sample_rate: int = 24000,
    streaming_mode: str = "sentence",
    audio: bytes | None = None,
    sep: str = "\n",
) -> bytes:
    data = _pcm_samples(160) if audio is None else audio
    return b"".join(
        [
            _event(
                "audio.speech.start",
                _start(model=model, sample_rate=sample_rate, streaming_mode=streaming_mode),
                sep=sep,
            ),
            _event("audio.speech.chunk", _chunk(data), sep=sep),
            _event("audio.speech.done", _done(sample_count=len(data) // 2), sep=sep),
        ]
    )


async def _frames_for_response(
    response_factory: Callable[[httpx.Request], httpx.Response],
    *,
    config: LocalTTSConfig | None = None,
    text: str = "Ola",
) -> tuple[list[Any], list[httpx.Request], httpx.AsyncClient]:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return response_factory(request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    service = LocalTTSService(config or _config("omnivoice"), http_client=client)
    try:
        frames = [frame async for frame in service.run_tts(text, "ctx-local")]
    finally:
        await service.cleanup()
    return frames, requests, client


def _sse_response(body: bytes, request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream; charset=utf-8"},
        stream=ChunkedByteStream([body]),
        request=request,
    )


def _assert_single_protocol_error(frames: list[Any], *, secret: str = "local-secret-token") -> None:
    assert len(frames) == 1
    assert isinstance(frames[0], ErrorFrame)
    assert "ai-local TTS stream failed" in frames[0].error
    assert secret not in frames[0].error


def _assert_audio_then_protocol_error(
    frames: list[Any],
    audio: bytes,
    *,
    secret: str = "local-secret-token",
) -> None:
    assert len(frames) == 2
    assert isinstance(frames[0], TTSAudioRawFrame)
    assert frames[0].audio == audio
    assert isinstance(frames[1], ErrorFrame)
    assert "ai-local TTS stream failed" in frames[1].error
    assert secret not in frames[1].error


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("alias", "model_id", "sample_rate", "streaming_mode", "voice_mode"),
    MODEL_CASES,
)
async def test_streams_sse_v2_pcm_at_known_model_rate(
    alias: str,
    model_id: str,
    sample_rate: int,
    streaming_mode: str,
    voice_mode: str,
    tmp_path: Path,
) -> None:
    audio = _pcm_samples(160)
    reference_audio = (
        _write_wav_fixture(tmp_path / f"{alias.replace('/', '_')}.wav")
        if voice_mode == "clone"
        else ""
    )

    def response(request: httpx.Request) -> httpx.Response:
        return _sse_response(
            _valid_sse(
                model=model_id,
                sample_rate=sample_rate,
                streaming_mode=streaming_mode,
                audio=audio,
            ),
            request,
        )

    frames, requests, client = await _frames_for_response(
        response,
        config=_config(alias, voice_mode, reference_audio=reference_audio),
    )

    assert not client.is_closed
    assert len(requests) == 1
    payload = json.loads(requests[0].content)
    assert payload["model"] == model_id
    assert payload["response_format"] == "pcm"
    assert payload["stream"] is True
    assert payload["stream_format"] == "sse"
    assert payload["stream_version"] == 2
    assert payload["speed"] == 1.0
    assert len(frames) == 1
    assert isinstance(frames[0], TTSAudioRawFrame)
    assert frames[0].audio == audio
    assert frames[0].sample_rate == sample_rate
    assert frames[0].num_channels == 1


def test_tts_settings_language_is_initialized_without_not_given_sentinel() -> None:
    service = LocalTTSService(_config("omnivoice"))

    try:
        settings = service._settings
        assert "NOT_GIVEN" not in repr(settings)
        assert settings.voice == "auto"
        assert settings.language is not None
    finally:
        asyncio.run(service.cleanup())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("event_name", "payload"),
    [
        ("audio.speech.start", _start(overrides={"stream_version": 1})),
        ("audio.speech.start", _start(overrides={"model": ""})),
        ("audio.speech.start", _start(overrides={"streaming_mode": "none"})),
        ("audio.speech.chunk", _chunk(_pcm_samples(160), overrides={"sample_offset": None})),
        ("audio.speech.chunk", _chunk(_pcm_samples(160), overrides={"sample_count": None})),
    ],
)
async def test_rejects_missing_or_wrong_sse_v2_metadata(
    event_name: str,
    payload: dict[str, object],
) -> None:
    valid = [
        _event("audio.speech.start", _start()),
        _event("audio.speech.chunk", _chunk(_pcm_samples(160))),
        _event("audio.speech.done", _done()),
    ]
    index = {"audio.speech.start": 0, "audio.speech.chunk": 1, "audio.speech.done": 2}[event_name]
    valid[index] = _event(event_name, payload)

    frames, _requests, _client = await _frames_for_response(
        lambda request: _sse_response(b"".join(valid), request)
    )

    _assert_single_protocol_error(frames)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        _done(overrides={"chunks": None}),
        _done(overrides={"sample_count": None}),
    ],
)
async def test_emits_prior_audio_then_rejects_missing_terminal_metadata(
    payload: dict[str, object],
) -> None:
    audio = _pcm_samples(160)
    body = b"".join(
        [
            _event("audio.speech.start", _start()),
            _event("audio.speech.chunk", _chunk(audio)),
            _event("audio.speech.done", payload),
        ]
    )

    frames, _requests, _client = await _frames_for_response(
        lambda request: _sse_response(body, request)
    )

    _assert_audio_then_protocol_error(frames, audio)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("sample_rate", "24000"),
        ("channels", True),
        ("sequence", "0"),
        ("sample_offset", "0"),
        ("sample_count", "160"),
        ("byte_count", 320.0),
    ],
)
async def test_rejects_bool_string_and_float_numeric_metadata(
    field: str,
    value: object,
) -> None:
    audio = _pcm_samples(160)
    start = _start(
        overrides={field: value} if field in {"sample_rate", "channels"} else None
    )
    chunk = _chunk(
        audio,
        overrides={field: value} if field not in {"sample_rate", "channels"} else None,
    )
    body = b"".join(
        [
            _event("audio.speech.start", start),
            _event("audio.speech.chunk", chunk),
            _event("audio.speech.done", _done()),
        ]
    )

    frames, _requests, _client = await _frames_for_response(
        lambda request: _sse_response(body, request)
    )

    _assert_single_protocol_error(frames)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("event_name", "payload"),
    [
        ("audio.speech.start", _chunk(_pcm_samples(160))),
        ("audio.speech.chunk", _start()),
        ("audio.speech.done", _chunk(_pcm_samples(160))),
    ],
)
async def test_rejects_mismatched_sse_event_name_and_payload_type(
    event_name: str,
    payload: dict[str, object],
) -> None:
    frames, _requests, _client = await _frames_for_response(
        lambda request: _sse_response(_event(event_name, payload), request)
    )

    _assert_single_protocol_error(frames)


@pytest.mark.asyncio
async def test_rejects_done_when_no_audio_chunk_was_received() -> None:
    body = b"".join(
        [
            _event("audio.speech.start", _start()),
            _event("audio.speech.done", _done(chunks=0, sample_count=0)),
        ]
    )

    frames, _requests, _client = await _frames_for_response(
        lambda request: _sse_response(body, request)
    )

    _assert_single_protocol_error(frames)


@pytest.mark.asyncio
async def test_rejects_terminal_chunk_totals_that_do_not_match_audio() -> None:
    audio = _pcm_samples(160)
    body = b"".join(
        [
            _event("audio.speech.start", _start()),
            _event("audio.speech.chunk", _chunk(audio)),
            _event("audio.speech.done", _done(chunks=2, sample_count=159)),
        ]
    )

    frames, _requests, _client = await _frames_for_response(
        lambda request: _sse_response(body, request)
    )

    _assert_audio_then_protocol_error(frames, audio)


@pytest.mark.asyncio
async def test_emits_first_audio_before_done_event_is_released() -> None:
    audio = _pcm_samples(160)
    stream = GatedTerminalByteStream(
        b"".join(
            [
                _event("audio.speech.start", _start()),
                _event("audio.speech.chunk", _chunk(audio)),
            ]
        ),
        _event("audio.speech.done", _done(sample_count=len(audio) // 2)),
    )

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=stream,
            request=request,
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    service = LocalTTSService(_config("omnivoice"), http_client=client)
    frames: list[Any] = []

    async def collect() -> None:
        async for frame in service.run_tts("Ola", "ctx-local"):
            frames.append(frame)

    task = asyncio.create_task(collect())
    try:
        await asyncio.wait_for(stream.prefix_sent.wait(), timeout=1.0)
        await asyncio.sleep(0.05)
        assert len(frames) == 1
        assert isinstance(frames[0], TTSAudioRawFrame)
        assert frames[0].audio == audio
        stream.release_terminal.set()
        await asyncio.wait_for(task, timeout=1.0)
    finally:
        stream.release_terminal.set()
        if not task.done():
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        await service.cleanup()

    assert stream.closed
    assert frames == [frames[0]]


@pytest.mark.asyncio
async def test_rejects_unexpected_terminal_without_sse_v2_done() -> None:
    audio = _pcm_samples(160)
    body = b"".join(
        [
            _event("audio.speech.start", _start()),
            _event("audio.speech.chunk", _chunk(audio)),
            b"data: [DONE]\n\n",
        ]
    )

    frames, _requests, _client = await _frames_for_response(
        lambda request: _sse_response(body, request)
    )

    _assert_audio_then_protocol_error(frames, audio)


@pytest.mark.asyncio
async def test_completed_old_context_does_not_cancel_next_request() -> None:
    first_audio = _pcm_samples(160)
    second_audio = _pcm_samples(160, seed=500)
    second_stream = GatedTerminalByteStream(
        b"".join(
            [
                _event("audio.speech.start", _start()),
                _event("audio.speech.chunk", _chunk(second_audio)),
            ]
        ),
        _event("audio.speech.done", _done(sample_count=len(second_audio) // 2)),
    )
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return _sse_response(_valid_sse(audio=first_audio), request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=second_stream,
            request=request,
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    service = LocalTTSService(_config("omnivoice"), http_client=client)
    second_frames: list[Any] = []

    async def collect_new_context() -> None:
        async for frame in service.run_tts("segundo", "ctx-new"):
            second_frames.append(frame)

    try:
        first_frames = [frame async for frame in service.run_tts("primeiro", "ctx-old")]
        second_task = asyncio.create_task(collect_new_context())
        await asyncio.wait_for(second_stream.prefix_sent.wait(), timeout=1.0)
        await asyncio.sleep(0.05)
        await service.on_audio_context_completed("ctx-old")
        assert not second_stream.closed
        assert len(second_frames) == 1
        assert isinstance(second_frames[0], TTSAudioRawFrame)
        assert second_frames[0].audio == second_audio
        second_stream.release_terminal.set()
        await asyncio.wait_for(second_task, timeout=1.0)
    finally:
        second_stream.release_terminal.set()
        await service.cleanup()

    assert calls == 2
    assert len(first_frames) == 1
    assert isinstance(first_frames[0], TTSAudioRawFrame)
    assert first_frames[0].audio == first_audio
    assert len(second_frames) == 1
    assert isinstance(second_frames[0], TTSAudioRawFrame)
    assert second_frames[0].audio == second_audio


@pytest.mark.asyncio
async def test_pipecat_interruption_frame_closes_stream_before_second_turn() -> None:
    from pipecat.frames.frames import EndFrame, InterruptionFrame, TTSSpeakFrame
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.runner import PipelineRunner
    from pipecat.pipeline.task import PipelineParams, PipelineTask

    release = asyncio.Event()
    first_stream = ChunkedByteStream([_valid_sse()], release=release)
    second_audio = _pcm_samples(160, seed=700)
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=first_stream,
                request=request,
            )
        return _sse_response(_valid_sse(audio=second_audio), request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    service = LocalTTSService(_config("omnivoice"), http_client=client)
    recorder = _FrameRecorder()
    task = PipelineTask(
        Pipeline([service, recorder]),
        params=PipelineParams(audio_out_sample_rate=24000),
    )
    runner_task = asyncio.create_task(PipelineRunner(handle_sigint=False).run(task))
    try:
        await task.queue_frame(TTSSpeakFrame("Primeiro turno.", append_to_context=False))
        await asyncio.wait_for(first_stream.started.wait(), timeout=1.0)
        await task.queue_frame(InterruptionFrame())
        await asyncio.sleep(0.05)
        assert first_stream.closed
        release.set()
        await task.queue_frame(TTSSpeakFrame("Segundo turno.", append_to_context=False))
        await task.queue_frame(EndFrame())
        await asyncio.wait_for(runner_task, timeout=1.0)
    finally:
        release.set()
        if not runner_task.done():
            runner_task.cancel()
            with suppress(asyncio.CancelledError):
                await runner_task
        await task.cleanup()
        await service.cleanup()

    assert calls == 2
    assert not client.is_closed
    assert bytes(recorder.audio).count(second_audio) == 1
    assert bytes(recorder.audio).count(_pcm_samples(160)) == 0


@pytest.mark.asyncio
async def test_timeout_closes_stalled_response_and_next_request_recovers() -> None:
    stalled_release = asyncio.Event()
    stalled_stream = ChunkedByteStream(
        [_event("audio.speech.start", _start())],
        release=stalled_release,
    )
    recovered_audio = _pcm_samples(160, seed=900)
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=stalled_stream,
                request=request,
            )
        return _sse_response(_valid_sse(audio=recovered_audio), request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    service = LocalTTSService(
        _config("omnivoice", timeout_seconds=0.01),
        http_client=client,
    )
    try:
        first_frames = [frame async for frame in service.run_tts("vai travar", "ctx-timeout")]
        second_frames = [frame async for frame in service.run_tts("recupera", "ctx-recover")]
    finally:
        stalled_release.set()
        await service.cleanup()

    _assert_single_protocol_error(first_frames)
    assert stalled_stream.closed
    assert calls == 2
    assert not client.is_closed
    assert len(second_frames) == 1
    assert isinstance(second_frames[0], TTSAudioRawFrame)
    assert second_frames[0].audio == recovered_audio


@pytest.mark.asyncio
async def test_rejects_truncated_sse_event_at_end_of_stream() -> None:
    body = _event("audio.speech.start", _start()) + b"event: audio.speech.chunk\ndata: {"

    frames, _requests, _client = await _frames_for_response(
        lambda request: _sse_response(body, request)
    )

    _assert_single_protocol_error(frames)


@pytest.mark.asyncio
async def test_rejects_http_500_without_leaking_authorization_secret() -> None:
    def response(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            500,
            headers={"content-type": "application/json"},
            json={"error": {"message": "backend saw local-secret-token"}},
            request=request,
        )

    frames, requests, client = await _frames_for_response(response)

    assert not client.is_closed
    assert requests[0].headers["authorization"] == "Bearer local-secret-token"
    _assert_single_protocol_error(frames)


@pytest.mark.asyncio
async def test_pipeline_http_503_before_audio_stops_context_and_recovers_next_turn() -> None:
    from pipecat.frames.frames import EndFrame, TTSSpeakFrame
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.runner import PipelineRunner
    from pipecat.pipeline.task import PipelineParams, PipelineTask

    current_task = asyncio.current_task()
    before_tasks = {
        task for task in asyncio.all_tasks() if task is not current_task and not task.done()
    }
    recovered_audio = _pcm_samples(160, seed=1100)
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                503,
                headers={"content-type": "application/json"},
                json={"error": {"message": "local model warming"}},
                request=request,
            )
        return _sse_response(_valid_sse(audio=recovered_audio), request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    service = LocalTTSService(
        _config("omnivoice", timeout_seconds=0.5),
        http_client=client,
    )
    recorder = _FrameRecorder()
    task = PipelineTask(
        Pipeline([service, recorder]),
        params=PipelineParams(audio_out_sample_rate=24000),
    )
    error_frames: list[ErrorFrame] = []
    error_seen = asyncio.Event()

    @task.event_handler("on_pipeline_error")
    async def on_pipeline_error(_task: PipelineTask, frame: ErrorFrame) -> None:
        error_frames.append(frame)
        error_seen.set()

    runner_task = asyncio.create_task(PipelineRunner(handle_sigint=False).run(task))
    try:
        await task.queue_frame(TTSSpeakFrame("Falha antes do audio.", append_to_context=False))
        await asyncio.wait_for(error_seen.wait(), timeout=2.0)
        await _wait_for_pipeline_frames(
            lambda: any(isinstance(frame, TTSStoppedFrame) for frame in recorder.frames),
            timeout=2.0,
        )
        first_stop_index = next(
            index
            for index, frame in enumerate(recorder.frames)
            if isinstance(frame, TTSStoppedFrame)
        )
        assert error_frames[0].fatal is False

        await task.queue_frame(TTSSpeakFrame("Segundo turno recupera.", append_to_context=False))
        await task.queue_frame(EndFrame())
        await asyncio.wait_for(runner_task, timeout=2.0)
    finally:
        if not runner_task.done():
            runner_task.cancel()
            with suppress(asyncio.CancelledError):
                await runner_task
        await task.cleanup()
        await service.cleanup()

    audio_frames = [frame for frame in recorder.frames if isinstance(frame, TTSAudioRawFrame)]
    stop_frames = [frame for frame in recorder.frames if isinstance(frame, TTSStoppedFrame)]
    after_tasks = {
        task for task in asyncio.all_tasks() if task is not current_task and not task.done()
    }
    assert calls == 2
    assert len(error_frames) == 1
    assert "ai-local TTS stream failed" in error_frames[0].error
    assert len(stop_frames) == 2
    assert len(audio_frames) == 1
    assert audio_frames[0].audio == recovered_audio
    assert first_stop_index < recorder.frames.index(audio_frames[0])
    assert after_tasks - before_tasks == set()
    assert not client.is_closed


@pytest.mark.asyncio
async def test_rejects_http_200_with_wrong_content_type() -> None:
    def response(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json={"not": "sse"},
            request=request,
        )

    frames, _requests, _client = await _frames_for_response(response)

    _assert_single_protocol_error(frames)


@pytest.mark.asyncio
async def test_rejects_sse_error_event_without_leaking_payload_secret() -> None:
    body = _event(
        "audio.speech.error",
        {
            "type": "audio.speech.error",
            "stream_version": 2,
            "error": {"message": "local-secret-token failed", "type": "backend_error"},
        },
    )

    frames, _requests, _client = await _frames_for_response(
        lambda request: _sse_response(body, request)
    )

    _assert_single_protocol_error(frames)


@pytest.mark.asyncio
async def test_accepts_bounded_sse_fragmentation_and_crlf_boundaries() -> None:
    audio = _pcm_samples(160)
    body = _valid_sse(audio=audio, sep="\r\n")
    fragments = [body[:13], body[13:57], body[57:121], body[121:]]

    def response(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=ChunkedByteStream(fragments),
            request=request,
        )

    frames, _requests, _client = await _frames_for_response(response)

    assert len(frames) == 1
    assert isinstance(frames[0], TTSAudioRawFrame)
    assert frames[0].audio == audio


@pytest.mark.asyncio
async def test_rejects_oversized_sse_event_before_decoding_audio() -> None:
    oversized_comment = b":" + (b"x" * 1_000_001) + b"\n"

    frames, _requests, _client = await _frames_for_response(
        lambda request: _sse_response(oversized_comment, request)
    )

    _assert_single_protocol_error(frames)


@pytest.mark.asyncio
async def test_interruption_closes_current_response_and_allows_second_request() -> None:
    release = asyncio.Event()
    first_stream = ChunkedByteStream([_valid_sse()], release=release)
    second_audio = _pcm_samples(160, seed=200)
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=first_stream,
                request=request,
            )
        return _sse_response(_valid_sse(audio=second_audio), request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    service = LocalTTSService(_config("omnivoice"), http_client=client)
    first_task = asyncio.create_task(_collect_frames(service, text="primeiro"))
    await asyncio.sleep(0)

    await service.on_audio_context_interrupted("ctx-local")
    release.set()
    first_frames = await first_task
    second_frames = [frame async for frame in service.run_tts("segundo", "ctx-local-2")]
    await service.cleanup()

    assert first_stream.closed
    assert calls == 2
    assert not client.is_closed
    assert not any(isinstance(frame, TTSAudioRawFrame) for frame in first_frames)
    assert len(second_frames) == 1
    assert isinstance(second_frames[0], TTSAudioRawFrame)
    assert second_frames[0].audio == second_audio


@pytest.mark.asyncio
async def test_cancelling_tts_collection_closes_response_but_not_borrowed_client() -> None:
    release = asyncio.Event()
    stream = ChunkedByteStream([_valid_sse()], release=release)

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=stream,
            request=request,
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    service = LocalTTSService(_config("omnivoice"), http_client=client)
    task = asyncio.create_task(_collect_frames(service))
    await asyncio.sleep(0)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    release.set()
    await service.cleanup()

    assert stream.closed
    assert not client.is_closed


@pytest.mark.asyncio
async def test_pipeline_waits_for_delayed_first_tts_chunk_before_stop_frame(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from pipecat.frames.frames import EndFrame, TTSSpeakFrame
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.runner import PipelineRunner
    from pipecat.pipeline.task import PipelineParams, PipelineTask

    release = asyncio.Event()
    audio = _pcm_samples(160)
    stream = ChunkedByteStream([_valid_sse(audio=audio)], release=release)

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=stream,
            request=request,
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    service = _ObservedLocalTTSService(
        _config("omnivoice", timeout_seconds=4.0),
        http_client=client,
    )
    recorder = _FrameRecorder()
    task = PipelineTask(
        Pipeline([service, recorder]),
        params=PipelineParams(audio_out_sample_rate=24000),
    )
    runner_task = asyncio.create_task(PipelineRunner(handle_sigint=False).run(task))
    try:
        await task.queue_frames([TTSSpeakFrame("Primeiro audio lento.", append_to_context=False)])
        await asyncio.wait_for(stream.started.wait(), timeout=1.0)
        # Cross Pipecat's default three-second idle context deadline: a local
        # worker's cold start must not look like completed speech.
        await asyncio.sleep(3.1)
        assert service.completed_contexts == []
        assert not any(isinstance(frame, TTSStoppedFrame) for frame in recorder.frames)
        release.set()
        await task.queue_frame(EndFrame())
        await asyncio.wait_for(runner_task, timeout=1.0)
    finally:
        release.set()
        if not runner_task.done():
            runner_task.cancel()
            with suppress(asyncio.CancelledError):
                await runner_task
        await task.cleanup()
        await service.cleanup()

    audio_index = next(
        index for index, frame in enumerate(recorder.frames) if isinstance(frame, TTSAudioRawFrame)
    )
    stop_indices = [
        index for index, frame in enumerate(recorder.frames) if isinstance(frame, TTSStoppedFrame)
    ]
    captured = capsys.readouterr()
    assert stream.closed
    assert recorder.audio == audio
    assert len(service.completed_contexts) == 1
    assert len(stop_indices) == 1
    assert not any(index < audio_index for index in stop_indices)
    assert "recreating audio context" not in captured.err


async def _collect_frames(
    service: LocalTTSService,
    *,
    text: str = "Ola",
    context_id: str = "ctx-local",
) -> list[Any]:
    return [frame async for frame in service.run_tts(text, context_id)]


async def _wait_for_pipeline_frames(
    predicate: Callable[[], bool],
    *,
    timeout: float,
) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError("timed out waiting for expected pipeline frames")
        await asyncio.sleep(0.01)


class _FrameRecorder(FrameProcessor):
    def __init__(self) -> None:
        super().__init__(name="local-tts-protocol-recorder")
        self.frames: list[Frame] = []
        self.audio = bytearray()

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        self.frames.append(frame)
        if isinstance(frame, TTSAudioRawFrame):
            self.audio.extend(frame.audio)
        await self.push_frame(frame, direction)


class _ObservedLocalTTSService(LocalTTSService):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.completed_contexts: list[str] = []

    async def on_audio_context_completed(self, context_id: str) -> None:
        self.completed_contexts.append(context_id)
        await super().on_audio_context_completed(context_id)

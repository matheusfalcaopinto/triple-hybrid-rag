"""Offline contract tests for the ai-local Pipecat TTS adapter."""

from __future__ import annotations

import asyncio
import base64
import json
import struct
from collections.abc import AsyncIterator
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import httpx
import pytest
from pipecat.frames.frames import ErrorFrame, TTSAudioRawFrame

from voice_agent.services.local_tts import LocalTTSService
from voice_agent.services.local_tts_config import (
    LocalTTSConfig,
    resolve_local_tts_model,
    validate_local_tts_settings,
)

if TYPE_CHECKING:
    from voice_agent.config import Settings


def _wav_file(path: Path) -> Path:
    path.write_bytes(b"RIFF$\x00\x00\x00WAVEfmt ")
    return path


def _sse_event(event: str, data: dict[str, object]) -> bytes:
    return (
        f"event: {event}\n"
        f"data: {json.dumps(data, separators=(',', ':'))}\n\n"
    ).encode("utf-8")


def _sse_response(
    audio: bytes,
    *,
    sample_rate: int,
    model_id: str = "k2-fsa/OmniVoice",
) -> bytes:
    streaming_mode = "sentence" if model_id == "k2-fsa/OmniVoice" else "native"
    return b"".join(
        [
            _sse_event(
                "audio.speech.start",
                {
                    "type": "audio.speech.start",
                    "stream_version": 2,
                    "model": model_id,
                    "sample_rate": sample_rate,
                    "channels": 1,
                    "encoding": "pcm_s16le",
                    "streaming_mode": streaming_mode,
                },
            ),
            _sse_event(
                "audio.speech.chunk",
                {
                    "type": "audio.speech.chunk",
                    "stream_version": 2,
                    "sequence": 0,
                    "sample_offset": 0,
                    "sample_count": len(audio) // 2,
                    "byte_count": len(audio),
                    "audio_base64": base64.b64encode(audio).decode("ascii"),
                },
            ),
            _sse_event(
                "audio.speech.done",
                {
                    "type": "audio.speech.done",
                    "stream_version": 2,
                    "chunks": 1,
                    "sample_count": len(audio) // 2,
                },
            ),
        ],
    )


@pytest.mark.asyncio
async def test_gateway_one_mib_pcm_chunk_fits_with_base64_envelope() -> None:
    # ai-local bounds its stream queue by raw PCM bytes, not encoded SSE bytes.
    audio = b"\x10\x00" * (1024 * 1024 // 2)
    body = _sse_response(audio, sample_rate=24000)
    async with httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=body,
        ),
    )) as client:
        service = LocalTTSService(
            LocalTTSConfig(base_url="http://gateway.test/v1", model="omnivoice"),
            http_client=client,
        )
        try:
            frames = [frame async for frame in service.run_tts("Long sentence", "large-chunk")]
            assert not [frame for frame in frames if isinstance(frame, ErrorFrame)]
            assert b"".join(
                frame.audio for frame in frames if isinstance(frame, TTSAudioRawFrame)
            ) == audio
        finally:
            await service.cleanup()


@pytest.mark.parametrize(
    ("model", "voice_mode", "sample_rate"),
    [
        ("omnivoice", "auto", 24000),
        ("fish-s2-pro", "clone", 44100),
        ("voxcpm2", "auto", 48000),
        ("qwen3-tts-0.6b-base", "clone", 24000),
    ],
)
def test_local_tts_model_voice_requirements_are_enforced(
    tmp_path: Path,
    model: str,
    voice_mode: str,
    sample_rate: int,
) -> None:
    reference_audio = str(_wav_file(tmp_path / f"{model}.wav")) if voice_mode == "clone" else ""
    reference_text = "texto de referência" if model == "fish-s2-pro" else ""

    config = LocalTTSConfig(
        base_url="http://127.0.0.1:8000/v1",
        model=model,
        voice_mode=voice_mode,
        reference_audio=reference_audio,
        reference_text=reference_text,
    )

    assert config.validate() == []
    assert config.sample_rate == sample_rate
    payload = config.request_payload("Olá")
    assert resolve_local_tts_model(str(payload["model"])) is not None
    assert payload["response_format"] == "pcm"
    assert payload["stream"] is True
    assert payload["stream_format"] == "sse"
    assert payload["stream_version"] == 2
    assert payload["speed"] == 1.0
    voice = payload["voice"]
    assert isinstance(voice, dict)
    assert voice["mode"] == voice_mode
    if voice_mode == "clone":
        assert voice["ref_audio"].startswith("data:audio/wav;base64,")
        assert reference_audio not in json.dumps(payload)


def test_settings_mapping_is_pure_and_uses_current_field_names(tmp_path: Path) -> None:
    class SettingsFixture:
        local_tts_base_url = "http://127.0.0.1:8000/v1"
        local_tts_model = "fish-s2-pro"
        local_tts_api_key = "secret"
        local_tts_voice_mode = "clone"
        local_tts_language = "pt"
        local_tts_reference_audio = str(_wav_file(tmp_path / "ref.wav"))
        local_tts_reference_text = "transcrição"
        local_tts_instruct = ""
        local_tts_timeout_seconds = 120.0

    assert validate_local_tts_settings(cast("Settings", cast(object, SettingsFixture()))) == []


def test_service_keeps_context_alive_until_http_deadline_then_emits_stop() -> None:
    service = LocalTTSService(
        LocalTTSConfig(
            base_url="http://ai-local.test/v1",
            model="omnivoice",
            language="pt",
        ),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(
            lambda request: httpx.Response(500),
        )),
    )
    try:
        assert service._push_stop_frames is True
        assert service._stop_frame_timeout_s > service.config.timeout_seconds
        assert service._settings.language == "pt"
    finally:
        asyncio.run(service.cleanup())


@pytest.mark.parametrize("url", [
    "http://:8000/v1", "http:// /v1", "http://host:0/v1", "http://host:bad/v1",
    "http://host/v1\n", "http://host/v1#fragment", "http://host/v1?key=secret",
])
def test_malformed_urls_fail_offline(url: str) -> None:
    assert "LOCAL_TTS_BASE_URL" in LocalTTSConfig(base_url=url, model="omnivoice").validate()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1, 0, 601])
def test_request_timeout_is_bounded(value: float) -> None:
    assert "LOCAL_TTS_TIMEOUT_SECONDS" in LocalTTSConfig(
        base_url="http://localhost/v1", model="omnivoice", timeout_seconds=value,
    ).validate()


def test_reference_must_be_local_audio_not_inline_payload() -> None:
    config = LocalTTSConfig(
        base_url="http://localhost/v1", model="voxcpm2", voice_mode="clone",
        reference_audio="data:audio/wav;base64,c2VjcmV0",
    )
    assert "LOCAL_TTS_REFERENCE_AUDIO" in config.validate()
    with pytest.raises(ValueError, match="LOCAL_TTS_REFERENCE_AUDIO"):
        config.reference_audio_data_uri()


def test_reference_is_revalidated_when_request_is_built(tmp_path: Path) -> None:
    reference = _wav_file(tmp_path / "reference.wav")
    config = LocalTTSConfig(
        base_url="http://localhost/v1", model="voxcpm2", voice_mode="clone",
        reference_audio=str(reference),
    )
    assert config.validate() == []
    reference.write_bytes(b"not audio anymore")
    with pytest.raises(ValueError, match="LOCAL_TTS_REFERENCE_AUDIO"):
        config.request_payload("hello")


def test_configuration_repr_does_not_expose_credentials_or_reference_text() -> None:
    config = LocalTTSConfig(
        base_url="http://localhost/v1", model="voxcpm2", api_key="secret-key",
        reference_text="private-transcript", reference_audio="private-reference.wav",
        instruct="private-instruction",
    )
    assert "secret-key" not in repr(config)
    assert "private-" not in repr(config)


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (
            LocalTTSConfig(base_url="ftp://localhost/v1", model="omnivoice"),
            "LOCAL_TTS_BASE_URL",
        ),
        (
            LocalTTSConfig(base_url="http://user:pass@localhost/v1", model="omnivoice"),
            "LOCAL_TTS_BASE_URL",
        ),
        (
            LocalTTSConfig(base_url="http://localhost/v1?token=secret", model="omnivoice"),
            "LOCAL_TTS_BASE_URL",
        ),
        (
            LocalTTSConfig(base_url="http://localhost/v1", model="unknown"),
            "LOCAL_TTS_MODEL",
        ),
        (
            LocalTTSConfig(base_url="http://localhost/v1", model="fish-s2-pro", voice_mode="clone"),
            "LOCAL_TTS_REFERENCE_AUDIO",
        ),
        (
            LocalTTSConfig(
                base_url="http://localhost/v1",
                model="omnivoice",
                voice_mode="design",
                instruct="not-a-server-tag",
            ),
            "LOCAL_TTS_INSTRUCT",
        ),
    ],
)
def test_validation_reports_field_names_without_secret_or_input_echo(
    config: LocalTTSConfig,
    expected: str,
) -> None:
    assert expected in config.validate()
    assert "secret" not in json.dumps(config.validate()).lower()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "voice_mode", "sample_rate"),
    [
        ("omnivoice", "auto", 24000),
        ("fish-s2-pro", "clone", 44100),
        ("voxcpm2", "auto", 48000),
        ("qwen3-tts", "clone", 24000),
    ],
)
async def test_local_tts_streams_ai_local_sse_v2_pcm_without_network(
    tmp_path: Path,
    model: str,
    voice_mode: str,
    sample_rate: int,
) -> None:
    audio = struct.pack("<hhhh", 1000, -1000, 500, -500)
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        spec = resolve_local_tts_model(model)
        assert spec is not None
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse_response(audio, sample_rate=sample_rate, model_id=spec.model_id),
            request=request,
        )

    reference_audio = str(_wav_file(tmp_path / f"{model}.wav")) if voice_mode == "clone" else ""
    reference_text = "texto de referência" if model == "fish-s2-pro" else ""
    service = LocalTTSService(
        LocalTTSConfig(
            base_url="http://ai-local.test/v1",
            model=model,
            voice_mode=voice_mode,
            reference_audio=reference_audio,
            reference_text=reference_text,
        ),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    try:
        frames = [frame async for frame in service.run_tts("Olá", "ctx-local")]
    finally:
        await service.cleanup()

    spec = resolve_local_tts_model(model)
    assert spec is not None
    assert len(requests) == 1
    assert requests[0]["model"] == spec.model_id
    assert len(frames) == 1
    frame = frames[0]
    assert isinstance(frame, TTSAudioRawFrame)
    assert frame.audio == audio
    assert frame.sample_rate == sample_rate
    assert frame.num_channels == 1
    assert frame.context_id == "ctx-local"


@pytest.mark.asyncio
async def test_fragmented_sse_frames_are_reassembled() -> None:
    audio = struct.pack("<hh", 123, -123)
    body = _sse_response(audio, sample_rate=24000, model_id="k2-fsa/OmniVoice")

    class FragmentedStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            for index in range(0, len(body), 3):
                yield body[index : index + 3]

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=FragmentedStream(),
            request=request,
        )

    service = LocalTTSService(
        LocalTTSConfig(base_url="http://ai-local.test/v1", model="omnivoice"),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    try:
        frames = [frame async for frame in service.run_tts("Olá", "ctx-fragmented")]
    finally:
        await service.cleanup()

    assert len(frames) == 1
    assert isinstance(frames[0], TTSAudioRawFrame)
    assert frames[0].audio == audio


@pytest.mark.asyncio
async def test_event_limit_is_per_event_not_coalesced_http_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import voice_agent.services.local_tts as module

    monkeypatch.setattr(module, "MAX_SSE_EVENT_BYTES", 1024)
    audio = struct.pack("<h", 500) * 160
    first = _sse_response(audio, sample_rate=24000)
    events = first.split(b"\n\n")
    second_chunk = events[1].replace(b'"sequence":0', b'"sequence":1').replace(
        b'"sample_offset":0', b'"sample_offset":160',
    )
    done = events[2].replace(b'"chunks":1', b'"chunks":2').replace(
        b'"sample_count":160', b'"sample_count":320',
    )
    body = b"\n\n".join([events[0], events[1], second_chunk, done, b"", b""])
    assert len(body) > 1024
    async with httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=body,
        ),
    )) as client:
        service = LocalTTSService(
            LocalTTSConfig(base_url="http://fixture/v1", model="omnivoice"), http_client=client,
        )
        try:
            frames = [frame async for frame in service.run_tts("text", "ctx")]
        finally:
            await service.cleanup()
    assert len(frames) == 2
    assert all(isinstance(frame, TTSAudioRawFrame) for frame in frames)
    emitted = b"".join(frame.audio for frame in frames if isinstance(frame, TTSAudioRawFrame))
    assert emitted == audio * 2


@pytest.mark.asyncio
async def test_protocol_error_is_redacted_and_does_not_emit_audio() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            500,
            headers={"content-type": "text/event-stream"},
            content=b"secret response body",
            request=request,
        )

    service = LocalTTSService(
        LocalTTSConfig(base_url="http://ai-local.test/v1", model="omnivoice", api_key="secret-key"),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    try:
        frames = [frame async for frame in service.run_tts("Olá", "ctx-error")]
    finally:
        await service.cleanup()

    assert len(frames) == 1
    assert isinstance(frames[0], ErrorFrame)
    assert "secret" not in frames[0].error.lower()


@pytest.mark.asyncio
async def test_cancellation_closes_current_stream_and_same_session_recovers() -> None:
    closed = asyncio.Event()
    calls = 0

    class WaitingStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield _sse_event(
                "audio.speech.start",
                {
                    "type": "audio.speech.start",
                    "stream_version": 2,
                    "model": "k2-fsa/OmniVoice",
                    "sample_rate": 24000,
                    "channels": 1,
                    "encoding": "pcm_s16le",
                    "streaming_mode": "sentence",
                },
            )
            await asyncio.Event().wait()

        async def aclose(self) -> None:
            closed.set()

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=WaitingStream(),
                request=request,
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse_response(
                struct.pack("<hh", 1, -1),
                sample_rate=24000,
                model_id="k2-fsa/OmniVoice",
            ),
            request=request,
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    service = LocalTTSService(
        LocalTTSConfig(base_url="http://ai-local.test/v1", model="omnivoice"),
        http_client=client,
    )
    first = service.run_tts("Olá", "ctx-cancel")
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(first.__anext__(), timeout=0.01)
    await first.aclose()
    await asyncio.wait_for(closed.wait(), timeout=1)

    try:
        frames = [frame async for frame in service.run_tts("Olá de novo", "ctx-recover")]
    finally:
        await service.cleanup()
        await client.aclose()

    assert len(frames) == 1
    assert isinstance(frames[0], TTSAudioRawFrame)
    assert frames[0].context_id == "ctx-recover"

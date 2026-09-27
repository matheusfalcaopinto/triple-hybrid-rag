"""Pipecat TTS service adapter for the local ai-local speech endpoint."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing, suppress
from typing import Any

import httpx
from pipecat.frames.frames import ErrorFrame, Frame, TTSAudioRawFrame
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.utils.tracing.service_decorators import traced_tts

from .local_tts_config import LocalTTSConfig, LocalTTSModelSpec, local_tts_config_from_settings

logger = logging.getLogger("voice_agent.local_tts")
# The gateway permits 1 MiB of raw PCM per queued chunk. Leave room for
# base64 expansion and metadata while keeping malformed events bounded.
MAX_SSE_EVENT_BYTES = 2 * 1024 * 1024


class LocalTTSProtocolError(RuntimeError):
    """Raised for malformed ai-local streaming responses."""


class LocalTTSService(TTSService):
    """Stream PCM speech from ai-local and emit Pipecat TTS audio frames."""

    Settings = TTSSettings

    def __init__(
        self,
        config: LocalTTSConfig,
        *,
        http_client: httpx.AsyncClient | None = None,
        **kwargs: Any,
    ) -> None:
        issues = config.validate()
        if issues:
            raise ValueError("Invalid ai-local TTS configuration: " + ", ".join(issues))
        settings = self.Settings(
            model=config.model,
            voice=config.voice_mode,
            language=config.language,
        )
        super().__init__(
            sample_rate=config.sample_rate,
            push_start_frame=True,
            push_stop_frames=True,
            # HTTP completion closes the context via Pipecat's sentinel. Its
            # idle fallback must not beat the bounded request during a cold load.
            stop_frame_timeout_s=config.timeout_seconds + 1.0,
            settings=settings,
            **kwargs,
        )
        self._config = config
        self._client = http_client or httpx.AsyncClient(
            timeout=config.timeout_seconds,
            trust_env=False,
        )
        self._owns_client = http_client is None
        self._active_responses: set[httpx.Response] = set()
        self._interruption_generation = 0

    @classmethod
    def from_settings(cls, settings: Any) -> "LocalTTSService":
        return cls(local_tts_config_from_settings(settings))

    @property
    def config(self) -> LocalTTSConfig:
        return self._config

    def can_generate_metrics(self) -> bool:
        return True

    async def cleanup(self) -> None:
        await self._close_active_responses()
        if self._owns_client:
            await self._client.aclose()
        await super().cleanup()

    async def on_audio_context_interrupted(self, context_id: str) -> None:
        del context_id
        self._interruption_generation += 1
        await self._close_active_responses()

    async def tts_process_generator(
        self, context_id: str, generator: AsyncGenerator[Frame | None, None],
    ) -> bool:
        await super().tts_process_generator(context_id, generator)
        # Pipecat 1.7 infers HTTP completion only after an audio frame. This
        # HTTP-only service also completes when it returns an ErrorFrame before
        # any audio; it never uses the WebSocket "None means audio arrives later"
        # convention. Let the base turn hook close the context after its text
        # frames have been queued, including this no-audio failure case.
        self._is_yielding_frames_synchronously = True
        return True

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        generation = self._interruption_generation
        try:
            async with asyncio.timeout(self._config.timeout_seconds):
                async with aclosing(self._stream_ai_local_pcm(text, generation)) as stream:
                    async for audio, sample_rate in stream:
                        await self.stop_ttfb_metrics()
                        yield TTSAudioRawFrame(audio, sample_rate, 1, context_id=context_id)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("ai-local TTS stream failed safely: %s", exc.__class__.__name__)
            yield ErrorFrame(error=f"ai-local TTS stream failed: {exc.__class__.__name__}")

    async def _stream_ai_local_pcm(
        self,
        text: str,
        generation: int,
    ) -> AsyncGenerator[tuple[bytes, int], None]:
        response = await self._open_stream(text)
        spec = self._config.spec
        if spec is None:
            raise ValueError("LOCAL_TTS_MODEL")
        sample_rate = self._config.sample_rate
        saw_start = False
        saw_done = False
        expected_sequence = 0
        expected_sample_offset = 0
        try:
            async for event, data in _iter_sse_events(response):
                if generation != self._interruption_generation:
                    raise LocalTTSProtocolError("audio context interrupted")
                payload = _json_payload(data)
                event_type = _required_str(payload, "type")
                if event_type != event:
                    raise LocalTTSProtocolError("SSE event and payload type mismatch")
                if event_type == "audio.speech.start":
                    if saw_start:
                        raise LocalTTSProtocolError("duplicate start event")
                    saw_start = True
                    _require_stream_version(payload)
                    model = _required_str(payload, "model")
                    if model != spec.model_id:
                        raise LocalTTSProtocolError("unexpected model metadata")
                    sample_rate = _required_int(payload, "sample_rate")
                    if sample_rate != self._config.sample_rate:
                        raise LocalTTSProtocolError("unexpected sample rate")
                    if _required_int(payload, "channels") != 1:
                        raise LocalTTSProtocolError("unsupported channel count")
                    if payload.get("encoding") != "pcm_s16le":
                        raise LocalTTSProtocolError("unsupported audio encoding")
                    if _required_str(payload, "streaming_mode") != _expected_streaming_mode(spec):
                        raise LocalTTSProtocolError("unexpected streaming mode")
                    continue
                if event_type == "audio.speech.chunk":
                    if not saw_start:
                        raise LocalTTSProtocolError("chunk before start event")
                    _require_stream_version(payload)
                    sequence = _required_int(payload, "sequence")
                    if sequence != expected_sequence:
                        raise LocalTTSProtocolError("out-of-order audio chunk")
                    sample_offset = _required_int(payload, "sample_offset")
                    if sample_offset != expected_sample_offset:
                        raise LocalTTSProtocolError("audio chunk offset mismatch")
                    sample_count = _required_int(payload, "sample_count")
                    audio_b64 = payload.get("audio_base64")
                    if not isinstance(audio_b64, str):
                        raise LocalTTSProtocolError("missing audio chunk")
                    audio = base64.b64decode(audio_b64, validate=True)
                    if not audio or len(audio) % 2:
                        raise LocalTTSProtocolError("invalid PCM audio chunk")
                    byte_count = _required_int(payload, "byte_count")
                    if byte_count != len(audio):
                        raise LocalTTSProtocolError("audio chunk metadata mismatch")
                    if sample_count != len(audio) // 2:
                        raise LocalTTSProtocolError("audio chunk metadata mismatch")
                    expected_sequence += 1
                    expected_sample_offset += sample_count
                    yield audio, sample_rate
                    continue
                if event_type == "audio.speech.done":
                    if not saw_start:
                        raise LocalTTSProtocolError("done before start event")
                    _require_stream_version(payload)
                    if expected_sequence == 0:
                        raise LocalTTSProtocolError("done before audio chunk")
                    if _required_int(payload, "chunks") != expected_sequence:
                        raise LocalTTSProtocolError("terminal chunk metadata mismatch")
                    if _required_int(payload, "sample_count") != expected_sample_offset:
                        raise LocalTTSProtocolError("terminal sample metadata mismatch")
                    saw_done = True
                    break
                if event_type == "audio.speech.error" or event == "error":
                    raise LocalTTSProtocolError("upstream stream error")
                raise LocalTTSProtocolError("unknown stream event")
            if not saw_start or not saw_done:
                raise LocalTTSProtocolError("truncated TTS stream")
            if generation != self._interruption_generation:
                raise LocalTTSProtocolError("audio context interrupted")
        finally:
            await self._close_response(response)

    async def _open_stream(self, text: str) -> httpx.Response:
        url = self._config.base_url.rstrip("/") + "/audio/speech"
        headers = {"Accept": "text/event-stream"}
        if self._config.api_key:
            headers["Authorization"] = f"Bearer {self._config.api_key}"
        request = self._client.build_request(
            "POST",
            url,
            json=self._config.request_payload(text),
            headers=headers,
        )
        response = await self._client.send(request, stream=True)
        self._active_responses.add(response)
        if response.status_code != 200:
            await self._close_response(response)
            raise LocalTTSProtocolError("upstream returned non-200 status")
        content_type = response.headers.get("content-type", "")
        if "text/event-stream" not in content_type:
            await self._close_response(response)
            raise LocalTTSProtocolError("upstream returned non-SSE response")
        return response

    async def _close_response(self, response: httpx.Response) -> None:
        self._active_responses.discard(response)
        with suppress(Exception):
            await response.aclose()

    async def _close_active_responses(self) -> None:
        responses = tuple(self._active_responses)
        self._active_responses.clear()
        for response in responses:
            with suppress(Exception):
                await response.aclose()


async def _iter_sse_events(response: httpx.Response) -> AsyncIterator[tuple[str, str]]:
    buffer = ""
    async for chunk in response.aiter_text():
        buffer += chunk
        while True:
            separator = _next_event_separator(buffer)
            if separator is None:
                break
            index, length = separator
            raw = buffer[:index]
            buffer = buffer[index + length :]
            if len(raw.encode("utf-8")) > MAX_SSE_EVENT_BYTES:
                raise LocalTTSProtocolError("SSE event too large")
            parsed = _parse_sse_event(raw)
            if parsed is not None:
                yield parsed
        if len(buffer.encode("utf-8")) > MAX_SSE_EVENT_BYTES:
            raise LocalTTSProtocolError("SSE event too large")
    if buffer.strip():
        raise LocalTTSProtocolError("truncated SSE event")


def _parse_sse_event(raw: str) -> tuple[str, str] | None:
    event = "message"
    data_lines: list[str] = []
    for line in raw.splitlines():
        if not line or line.startswith(":"):
            continue
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
    if not data_lines:
        return None
    return event, "\n".join(data_lines)


def _json_payload(data: str) -> dict[str, object]:
    try:
        payload = json.loads(data)
    except json.JSONDecodeError as exc:
        raise LocalTTSProtocolError("invalid SSE JSON") from exc
    if not isinstance(payload, dict):
        raise LocalTTSProtocolError("invalid SSE payload")
    return payload


def _next_event_separator(buffer: str) -> tuple[int, int] | None:
    lf = buffer.find("\n\n")
    crlf = buffer.find("\r\n\r\n")
    if lf == -1 and crlf == -1:
        return None
    if crlf != -1 and (lf == -1 or crlf < lf):
        return crlf, 4
    return lf, 2


def _required_str(payload: dict[str, object], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise LocalTTSProtocolError("invalid string metadata")
    return value


def _required_int(payload: dict[str, object], key: str) -> int:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise LocalTTSProtocolError("invalid numeric metadata")
    if value < 0:
        raise LocalTTSProtocolError("invalid numeric metadata")
    return value


def _require_stream_version(payload: dict[str, object]) -> None:
    if _required_int(payload, "stream_version") != 2:
        raise LocalTTSProtocolError("unsupported stream version")


def _expected_streaming_mode(spec: LocalTTSModelSpec) -> str:
    return "sentence" if spec.slot == "tts_omnivoice" else "native"

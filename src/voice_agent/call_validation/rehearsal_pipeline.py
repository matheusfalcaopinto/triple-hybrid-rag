"""Concrete, isolated Pipecat rehearsal with controlled destinations.

This module is entered by the rehearsal worker, never by the live server.
Offline substitutions are confined to provider boundaries. Aggregators,
dispatcher, session authority, serializer and the pipeline builder stay real.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import json
import math
import struct
import time
import types
import unicodedata
import wave
from collections import deque
from collections.abc import Callable
from contextlib import ExitStack, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import patch

from .rehearsal import RehearsalBudget, _write_json

SEED_TEXT = "Oito vezes doze vírgula cinco, quanto é?"
SETTLED_QUIET_SECONDS = 1.5
PROVIDER_CASES = (
    "providers_baseline",
    "injected_stt_failure",
    "next_turn_after_stt_failure",
    "injected_llm_failure",
    "next_turn_after_llm_failure",
    "injected_tts_failure",
    "next_turn_after_tts_failure",
    "provider_read",
    "provider_normal_write",
    "provider_silent_write",
    "provider_silent_readback",
    "provider_pending_read_correction",
    "provider_wait_resume",
    "provider_dtmf",
    "provider_uncertain_commit",
    "provider_uncertain_reconciliation",
    "provider_new_session_readback",
)


def _plain_compact(text: str) -> str:
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return "".join(plain.split())


@dataclass
class Capture:
    output: Path
    budget: RehearsalBudget
    layer: str
    requests: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    spoken: list[str] = field(default_factory=list)
    spoken_times: list[float] = field(default_factory=list)
    audio: list[bytes] = field(default_factory=list)
    audio_times: list[float] = field(default_factory=list)
    serialized: list[str] = field(default_factory=list)
    scripts: deque[dict[str, Any]] = field(default_factory=deque)
    faults: dict[str, bool] = field(default_factory=dict)
    instances: dict[str, Any] = field(default_factory=dict)
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    last_audio_at: float = 0.0
    last_end_at: float = 0.0
    last_request_at: float = 0.0
    bot_speaking: bool = False
    llm_requests_in_flight: int = 0
    llm_streams_in_flight: int = 0
    last_llm_stream_started_at: float = 0.0
    cases: list[dict[str, Any]] = field(default_factory=list)
    error_count: int = 0
    active_case: str | None = None
    private_values: tuple[str, ...] = field(default=(), repr=False)

    def redact(self, value: Any) -> Any:
        if isinstance(value, dict):
            return {key: self.redact(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.redact(item) for item in value]
        if isinstance(value, str):
            for private in self.private_values:
                if private:
                    value = value.replace(private, "<redacted>")
        return value

    def event(self, kind: str, **fields: Any) -> None:
        event = self.redact({"event": kind, "monotonic_s": time.monotonic(), **fields})
        self.events.append(event)
        with (self.output / "events.jsonl").open("a") as sink:
            sink.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")

    def request(self, context: Any, *, provider_dispatched: bool) -> int:
        identifier = self.budget.reserve_llm_request(self.layer)
        requested_at = time.monotonic()
        self.last_request_at = requested_at
        record = {
            "request_id": identifier,
            "monotonic_s": requested_at,
            "provider_dispatched": provider_dispatched,
            "messages": self.redact(copy.deepcopy(context.messages)),
        }
        self.requests.append(record)
        _write_json(self.output / "llm-contexts.json", self.requests)
        return identifier

    def start_case(self, identifier: str) -> None:
        self.active_case = identifier
        self.event("scenario_started", case_id=identifier)

    def start_llm_stream(self, request_id: int) -> None:
        self.llm_streams_in_flight += 1
        self.last_llm_stream_started_at = time.monotonic()
        self.event(
            "llm_stream_started", request_id=request_id, in_flight=self.llm_streams_in_flight
        )

    def finish_llm_stream(self, request_id: int) -> None:
        if self.llm_streams_in_flight <= 0:
            return
        self.llm_streams_in_flight -= 1
        self.event(
            "llm_stream_finished", request_id=request_id, in_flight=self.llm_streams_in_flight
        )

    def start_llm_request(self, request_id: int) -> None:
        self.llm_requests_in_flight += 1
        self.event(
            "llm_request_started",
            request_id=request_id,
            in_flight=self.llm_requests_in_flight,
        )

    def finish_llm_request(self, request_id: int) -> None:
        if self.llm_requests_in_flight <= 0:
            return
        self.llm_requests_in_flight -= 1
        self.event(
            "llm_request_finished",
            request_id=request_id,
            in_flight=self.llm_requests_in_flight,
        )


async def _until(predicate: Any, *, timeout: float = 20) -> None:
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0.02)


def _tone() -> bytes:
    return b"".join(
        struct.pack("<h", int(3500 * math.sin(index * math.pi / 10))) for index in range(1200)
    )


def _write_wav(path: Path, audio: bytes, sample_rate: int = 8000) -> None:
    with wave.open(str(path), "wb") as sink:
        sink.setnchannels(1)
        sink.setsampwidth(2)
        sink.setframerate(sample_rate)
        sink.writeframes(audio)


class _ChunkStream:
    def __init__(self, chunks: list[Any]) -> None:
        self.chunks = deque(chunks)

    def __aiter__(self) -> Any:
        return self

    async def __anext__(self) -> Any:
        if not self.chunks:
            raise StopAsyncIteration
        return self.chunks.popleft()

    async def close(self) -> None:
        return None

    async def aclose(self) -> None:
        return None


class _TrackedStream:
    def __init__(self, stream: Any, capture: Capture, request_id: int) -> None:
        self.stream = stream
        self.capture = capture
        self.request_id = request_id
        self.iterator: Any | None = None
        self.finished = False
        self.capture.start_llm_stream(request_id)

    def __aiter__(self) -> Any:
        if self.iterator is None:
            self.iterator = self.stream.__aiter__()
        return self

    async def __anext__(self) -> Any:
        try:
            if self.iterator is None:
                self.iterator = self.stream.__aiter__()
            return await self.iterator.__anext__()
        except StopAsyncIteration:
            self.finish()
            raise
        except BaseException:
            self.finish()
            raise

    async def close(self) -> None:
        try:
            close = getattr(self.stream, "close", None)
            if close is not None:
                result = close()
                if hasattr(result, "__await__"):
                    await result
        finally:
            self.finish()

    async def aclose(self) -> None:
        try:
            aclose = getattr(self.stream, "aclose", None)
            if aclose is not None:
                result = aclose()
                if hasattr(result, "__await__"):
                    await result
            else:
                await self.close()
                return
        finally:
            self.finish()

    def finish(self) -> None:
        if self.finished:
            return
        self.finished = True
        self.capture.finish_llm_stream(self.request_id)


def _script_stream(script: dict[str, Any], identifier: int) -> _ChunkStream:
    from openai.types.chat import ChatCompletionChunk

    delta: dict[str, Any]
    if "tool" in script:
        delta = {
            "tool_calls": [
                {
                    "index": 0,
                    "id": f"rehearsal-tool-{identifier}",
                    "type": "function",
                    "function": {
                        "name": script["tool"],
                        "arguments": json.dumps(script["arguments"]),
                    },
                }
            ]
        }
    else:
        delta = {"content": script["text"]}
    chunk = ChatCompletionChunk.model_validate(
        {
            "id": f"rehearsal-{identifier}",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "deterministic-provider-boundary",
            "choices": [
                {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": None,
                }
            ],
        }
    )
    return _ChunkStream([chunk])


def _provider_factories(bot: Any, capture: Capture, providers: bool) -> dict[str, Any]:
    from pipecat.frames.frames import (
        ErrorFrame,
        Frame,
        TranscriptionFrame,
        TTSAudioRawFrame,
        TTSStoppedFrame,
    )
    from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
    from pipecat.services.settings import TTSSettings
    from pipecat.services.tts_service import TTSService

    original_llm, original_stt, original_tts = (
        bot.OpenAILLMService,
        bot.CartesiaSTTService,
        bot.CartesiaTTSService,
    )

    def llm_factory(*args: Any, **kwargs: Any) -> Any:
        llm = original_llm(*args, **kwargs)
        original = llm.get_chat_completions
        # Disable the OpenAI client's automatic HTTP retries: every provider
        # attempt must be represented by a reservation, not hidden by the SDK.
        if hasattr(llm, "_client") and hasattr(llm._client, "with_options"):
            llm._client = llm._client.with_options(max_retries=0)
        llm._retry_on_timeout = False

        async def completion(_self: Any, context: Any) -> Any:
            failing = capture.faults.pop("llm", False)
            request_id = capture.request(context, provider_dispatched=providers and not failing)
            if failing:
                capture.event("injected_failure", service="llm", request_id=request_id)
                raise RuntimeError("controlled_rehearsal_llm_failure")
            capture.start_llm_request(request_id)
            try:
                if providers:
                    stream = await original(context)
                else:
                    if not capture.scripts:
                        raise RuntimeError("unexpected_deterministic_inference")
                    stream = _script_stream(capture.scripts.popleft(), request_id)
            except BaseException:
                raise
            finally:
                capture.finish_llm_request(request_id)
            if hasattr(stream, "__aiter__"):
                return _TrackedStream(stream, capture, request_id)
            return stream

        llm.get_chat_completions = types.MethodType(completion, llm)
        capture.instances["llm"] = llm
        return llm

    llm_factory.Settings = original_llm.Settings  # type: ignore[attr-defined]

    class OfflineSTT(FrameProcessor):
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            super().__init__()

        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            await self.push_frame(frame, direction)

    def stt_factory(*args: Any, **kwargs: Any) -> Any:
        service: Any = original_stt(*args, **kwargs) if providers else OfflineSTT()
        capture.instances["stt"] = service
        if providers:
            original = service.run_stt
            original_push = service.push_frame

            async def push_frame(_self: Any, frame: Any, *args: Any, **kwargs: Any) -> None:
                if isinstance(frame, TranscriptionFrame):
                    capture.event("stt_transcription", text=frame.text)
                await original_push(frame, *args, **kwargs)

            service.push_frame = types.MethodType(push_frame, service)

            async def run_stt(_self: Any, audio: bytes) -> Any:
                if capture.faults.get("stt"):
                    if not capture.faults.get("stt_reported"):
                        capture.faults["stt_reported"] = True
                        capture.event("injected_failure", service="stt")
                        yield ErrorFrame(error="controlled_rehearsal_stt_failure")
                    return
                async for frame in original(audio):
                    yield frame

            service.run_stt = types.MethodType(run_stt, service)
        return service

    class OfflineTTS(TTSService):
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            super().__init__(
                sample_rate=8000,
                # Cartesia emits text/end frames through audio contexts. Keeping
                # this framing also reproduces tool-only turns with no audio.
                push_text_frames=False,
                pause_frame_processing=False,
                push_start_frame=True,
                push_stop_frames=True,
                settings=TTSSettings(model=None, voice=None, language=None),
            )

        async def run_tts(self, text: str, context_id: str) -> Any:
            yield TTSAudioRawFrame(
                audio=_tone(), sample_rate=8000, num_channels=1, context_id=context_id
            )

    def tts_factory(*args: Any, **kwargs: Any) -> Any:
        service: Any = original_tts(*args, **kwargs) if providers else OfflineTTS()
        original = service.run_tts

        async def run_tts(_self: Any, text: str, context_id: str) -> Any:
            capture.spoken_times.append(time.monotonic())
            capture.spoken.append(text)
            capture.event("tts_input", text=text, context_id=context_id)
            if capture.faults.pop("tts", False):
                capture.event("injected_failure", service="tts", context_id=context_id)
                yield ErrorFrame(error="controlled_rehearsal_tts_failure")
                yield TTSStoppedFrame(context_id=context_id)
                return
            async for frame in original(text, context_id):
                yield frame

        service.run_tts = types.MethodType(run_tts, service)
        capture.instances["tts"] = service
        return service

    tts_factory.InputParams = original_tts.InputParams  # type: ignore[attr-defined]
    return {
        "OpenAILLMService": llm_factory,
        "CartesiaSTTService": stt_factory,
        "CartesiaTTSService": tts_factory,
    }


def _transport(capture: Capture, serializer: Any) -> Any:
    from pipecat.frames.frames import (
        BotStartedSpeakingFrame,
        BotStoppedSpeakingFrame,
        ErrorFrame,
        Frame,
        LLMFullResponseEndFrame,
        StartFrame,
    )
    from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
    from pipecat.transports.base_output import BaseOutputTransport
    from pipecat.transports.base_transport import TransportParams

    class Input(FrameProcessor):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, (BotStartedSpeakingFrame, BotStoppedSpeakingFrame)):
                capture.bot_speaking = isinstance(frame, BotStartedSpeakingFrame)
                capture.event("bot_speaking", active=capture.bot_speaking)
            elif isinstance(frame, ErrorFrame):
                capture.error_count += 1
                capture.event("pipeline_error", fatal=frame.fatal)
            await self.push_frame(frame, direction)

    class Output(BaseOutputTransport):
        def __init__(self) -> None:
            super().__init__(
                TransportParams(
                    audio_out_enabled=True, audio_out_sample_rate=8000, audio_out_channels=1
                )
            )

        async def start(self, frame: StartFrame) -> None:
            await super().start(frame)
            await serializer.setup(frame)
            await self.set_transport_ready(frame)
            capture.ready.set()

        async def write_audio_frame(self, frame: Any) -> bool:
            capture.audio.append(frame.audio)
            capture.last_audio_at = time.monotonic()
            capture.audio_times.append(capture.last_audio_at)
            encoded = await serializer.serialize(frame)
            if encoded:
                capture.serialized.append(encoded)
            return True

        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            if isinstance(frame, LLMFullResponseEndFrame):
                capture.last_end_at = time.monotonic()
                capture.event("llm_response_end")
            await super().process_frame(frame, direction)

    class Transport:
        def __init__(self) -> None:
            self._input, self._output = Input(), Output()

        def input(self) -> Any:
            return self._input

        def output(self) -> Any:
            return self._output

    return Transport()


async def _settled(
    capture: Capture,
    audio_before: int,
    *,
    timeout: float = 45,
    errors_before: int = 0,
) -> None:
    await _until(
        lambda: len(capture.audio) > audio_before or capture.error_count > errors_before,
        timeout=timeout,
    )
    if capture.error_count > errors_before:
        raise AssertionError("unexpected_pipeline_error")
    await _until(
        lambda: (
            not capture.bot_speaking
            and capture.llm_requests_in_flight == 0
            and capture.llm_streams_in_flight == 0
            and time.monotonic()
            - max(capture.last_audio_at, capture.last_end_at, capture.last_request_at)
            > SETTLED_QUIET_SECONDS
        ),
        timeout=timeout,
    )
    if capture.error_count > errors_before:
        raise AssertionError("unexpected_pipeline_error")


def _turn_transcriptions(capture: Capture, events_before: int) -> list[str]:
    return [
        event["text"]
        for event in capture.events[events_before:]
        if event["event"] == "stt_transcription"
    ]


def _spoken_since(capture: Capture, text_before: int, started_at: float) -> str:
    text_start = next(
        (
            index
            for index in range(text_before, len(capture.spoken))
            if capture.spoken_times[index] >= started_at
        ),
        len(capture.spoken),
    )
    return " ".join(capture.spoken[text_start:])


async def _wait_for_audio_turn_readiness(
    capture: Capture,
    *,
    audio_before: int,
    requests_before: int,
    events_before: int,
    errors_before: int,
    timeout: float = 45,
) -> int:
    deadline = time.monotonic() + timeout

    async def wait_until(predicate: Callable[[], bool], reason: str) -> None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise AssertionError(reason)
        try:
            await _until(predicate, timeout=remaining)
        except TimeoutError as exc:
            raise AssertionError(reason) from exc
        if capture.error_count > errors_before:
            raise AssertionError("unexpected_pipeline_error")

    await wait_until(
        lambda: bool(_turn_transcriptions(capture, events_before))
        or capture.error_count > errors_before,
        "expected_stt_transcription_not_observed",
    )
    await wait_until(
        lambda: len(capture.requests) > requests_before or capture.error_count > errors_before,
        "audio_did_not_trigger_llm",
    )
    request_started_at = float(capture.requests[requests_before]["monotonic_s"])
    await wait_until(
        lambda: capture.last_llm_stream_started_at >= request_started_at
        or capture.error_count > errors_before,
        "llm_response_stream_not_observed",
    )
    await wait_until(
        lambda: (
            len(capture.audio) > audio_before
            and len(capture.audio_times) >= len(capture.audio)
            and capture.audio_times[-1] >= request_started_at
        )
        or capture.error_count > errors_before,
        "llm_response_audio_not_observed",
    )
    return next(
        index
        for index in range(audio_before, len(capture.audio))
        if capture.audio_times[index] >= request_started_at
    )


async def _text_turn(task: Any, text: str) -> None:
    from pipecat.frames.frames import LLMMessagesAppendFrame

    await task.queue_frame(
        LLMMessagesAppendFrame(messages=[{"role": "user", "content": text}], run_llm=True)
    )


async def _audio_turn(task: Any, serializer: Any, capture: Capture, pcm: bytes) -> float:
    from pipecat.audio.utils import create_stream_resampler, pcm_to_ulaw

    # Use the exact Twilio codec and inbound deserializer; no telephone API.
    resampler = create_stream_resampler()
    silence = b"\0" * 16000  # one second at 8 kHz, signed 16-bit mono
    source = silence[:3200] + pcm + silence
    capture.event("input_audio_start", bytes=len(source))
    for offset in range(0, len(source), 320):
        chunk = source[offset : offset + 320]
        encoded = await pcm_to_ulaw(chunk, 8000, 8000, resampler)
        frame = await serializer.deserialize(
            json.dumps(
                {
                    "event": "media",
                    "streamSid": "MZrehearsal",
                    "media": {
                        "payload": base64.b64encode(encoded).decode("ascii"),
                    },
                }
            )
        )
        if frame is None:
            raise RuntimeError("serializer_dropped_nonempty_media")
        await task.queue_frame(frame)
        await asyncio.sleep(len(chunk) / 16000)
    ended = time.monotonic()
    capture.event("input_audio_end")
    return ended


async def _composed_scenarios(
    task: Any, capture: Capture, store: Any, scope: Any, serializer: Any
) -> list[dict[str, Any]]:
    cases = capture.cases
    _select_case(store, scope, "V2.1", layer="composed")
    capture.scripts.extend(
        [
            {"tool": "get_customer_facts", "arguments": {"customer_id": scope.contact_id}},
            {"text": "Ainda não há uma preferência registrada."},
        ]
    )
    await _text_turn(task, "Consulte minhas preferências registradas.")
    await _settled(capture, 0)
    tool_messages = [
        item for item in capture.requests[-1]["messages"] if item.get("role") == "tool"
    ]
    results = [json.loads(item["content"]) for item in tool_messages]
    if not any(
        isinstance(result, dict)
        and result.get("success") is True
        and result.get("count", 0) > 0
        and "seed:initial_preference" in str(result)
        for result in results
    ):
        raise AssertionError("fixture_read_result_missing_from_actual_context")
    cases.append(
        {
            "id": "composed_read",
            "status": "PASS",
            "requests": len(capture.requests),
            "audio_bytes": sum(map(len, capture.audio)),
        }
    )

    before = len(capture.requests)
    _select_case(store, scope, "V2.S", layer="composed")
    capture.scripts.append(
        {
            "tool": "add_customer_fact",
            "arguments": {
                "customer_id": scope.contact_id,
                "fact_type": "personal",
                "content": "hobby jardinagem",
                "response_mode": "silent_on_success",
            },
        }
    )
    await _text_turn(task, "Registre silenciosamente meu hobby: jardinagem.")
    await _until(
        lambda: (
            capture.error_count or any("jardinagem" in str(row) for row in store.read_facts(scope))
        )
    )
    if capture.error_count:
        raise AssertionError("silent_write_pipeline_error")
    await asyncio.sleep(0.25)
    if len(capture.requests) != before + 1:
        raise AssertionError("silent_result_triggered_inference")
    cases.append(
        {
            "id": "composed_silent_write",
            "status": "PASS",
            "write_readback": store.read_facts(scope),
            "continuation_requests": 0,
        }
    )

    capture.scripts.append({"text": "Você digitou zero, zero, sete e cerquilha."})
    _select_case(store, scope, "V3.D", layer="composed")
    audio_before = len(capture.audio)
    for digit in "007#":
        frame = await serializer.deserialize(
            json.dumps(
                {
                    "event": "dtmf",
                    "streamSid": "MZrehearsal",
                    "dtmf": {"digit": digit},
                }
            )
        )
        if frame is None:
            raise AssertionError("dtmf_not_deserialized")
        await task.queue_frame(frame)
    await _settled(capture, audio_before)
    if "007#" not in json.dumps(capture.requests[-1]["messages"]):
        raise AssertionError("dtmf_absent_from_actual_llm_context")
    cases.append(
        {
            "id": "composed_dtmf",
            "status": "PASS",
            "raw": "007#",
            "triggered_without_additional_speech": True,
        }
    )
    return cases


def _select_case(store: Any, scope: Any, case_id: str, *, layer: str) -> None:
    store.record_evidence(
        "current_case_selected",
        {
            "case_id": case_id,
            "selection": "current_case",
            "layer": layer,
            "autonomous_rehearsal": True,
            "manual_acceptance": "NOT_RUN",
        },
        call_sid=scope.call_sid,
        case_id=case_id,
    )


async def _provider_scenarios(task: Any, capture: Capture, serializer: Any) -> list[dict[str, Any]]:
    from pipecat.frames.frames import TTSSpeakFrame

    # Produce a deterministic utterance with the selected runtime voice. This is
    # synthetic caller audio, explicitly not human pronunciation acceptance.
    capture.start_case("providers_baseline")
    await task.queue_frame(TTSSpeakFrame(SEED_TEXT, append_to_context=False))
    await _settled(capture, 0)
    seed = b"".join(capture.audio)
    if not seed or not any(seed):
        raise AssertionError("provider_seed_audio_empty")
    _write_wav(capture.output / "input-seed.wav", seed)
    cases = capture.cases

    async def healthy_turn(identifier: str) -> None:
        capture.start_case(identifier)
        audio_before, requests_before = len(capture.audio), len(capture.requests)
        errors_before = capture.error_count
        text_before = len(capture.spoken)
        events_before = len(capture.events)
        ended = await _audio_turn(task, serializer, capture, seed)
        response_audio_start = await _wait_for_audio_turn_readiness(
            capture,
            audio_before=audio_before,
            requests_before=requests_before,
            events_before=events_before,
            errors_before=errors_before,
        )
        await _settled(capture, response_audio_start, errors_before=errors_before)
        transcriptions = _turn_transcriptions(capture, events_before)
        if not transcriptions or not any(
            "oito" in text.lower() or "8" in text for text in transcriptions
        ):
            raise AssertionError("expected_stt_transcription_not_observed")
        request_started_at = float(capture.requests[requests_before]["monotonic_s"])
        spoken = _spoken_since(capture, text_before, request_started_at)
        compact_spoken = _plain_compact(spoken)
        if "cem" not in compact_spoken and "100" not in compact_spoken:
            raise AssertionError("expected_calculation_answer_not_observed")
        cases.append(
            {
                "id": identifier,
                "status": "PASS",
                "spoken": spoken,
                "transcriptions": transcriptions,
                "llm_requests": len(capture.requests) - requests_before,
                "output_audio_bytes": sum(map(len, capture.audio[response_audio_start:])),
                "input_audio_end_monotonic": ended,
                "first_audio_handoff_monotonic": capture.audio_times[response_audio_start],
                "last_audio_handoff_monotonic": capture.last_audio_at,
                "endpoint": "local_transport_handoff",
                "remote_playback_measured": False,
            }
        )

    capture.active_case = None
    await healthy_turn("providers_baseline")
    for service in ("stt", "llm", "tts"):
        capture.start_case(f"injected_{service}_failure")
        capture.faults[service] = True
        events_before = len(capture.events)
        await _audio_turn(task, serializer, capture, seed)
        await _until(
            lambda service=service, events_before=events_before: any(
                event["event"] == "injected_failure" and event.get("service") == service
                for event in capture.events[events_before:]
            ),
            timeout=30,
        )
        capture.faults.pop(service, None)
        if service == "stt":
            capture.faults.pop("stt_reported", None)
        # Wait for any recovery speech to drain; do not treat it as the healthy turn.
        await asyncio.sleep(1.2)
        await _until(
            lambda: not capture.bot_speaking and time.monotonic() - capture.last_audio_at > 0.9,
            timeout=30,
        )
        cases.append(
            {
                "id": f"injected_{service}_failure",
                "status": "PASS",
                "fault_location": "selected_service_boundary",
                "provider_outage_simulated": True,
            }
        )
        await healthy_turn(f"next_turn_after_{service}_failure")
    capture.active_case = None
    return cases


async def run_pipeline_rehearsal(
    output: Path,
    budget: RehearsalBudget,
    *,
    providers: bool,
    readback_only: bool = False,
) -> dict[str, Any]:
    from pipecat.frames.frames import EndFrame
    from pipecat.pipeline.runner import PipelineRunner

    import voice_agent.bot as bot
    from voice_agent.call_interaction import CallInteractionHandle
    from voice_agent.call_lifecycle import CallTerminationHandle
    from voice_agent.call_validation.store import SuiteStore
    from voice_agent.processors.call_continuation import CallContinuationCoordinator
    from voice_agent.tools import get_all_tools, get_tool_handlers
    from voice_agent.tools._execution import ToolExecutionSession
    from voice_agent.tools.policy import build_runtime_context
    from voice_agent.transports.validated_twilio_serializer import ValidatedTwilioFrameSerializer

    output.mkdir(parents=True, exist_ok=True)
    if readback_only and not providers:
        raise ValueError("fresh readback is a selected-provider scenario")
    layer = "providers_readback" if readback_only else "providers" if providers else "composed"
    capture = Capture(output, budget, layer)
    prompt_path = bot.SETTINGS.prompts_dir / bot.SETTINGS.custom_prompt_file
    canonical = bot.SETTINGS.prompts_dir / "PROMPT_v4.md"
    if not prompt_path.is_file() or prompt_path.read_bytes() != canonical.read_bytes():
        return {"status": "BLOCKED", "reason": "effective_prompt_is_not_canonical_v4"}
    store = SuiteStore(budget.path.parent)
    from voice_agent.call_validation.runner import expected_llm_model_for_run

    expected_llm_model = expected_llm_model_for_run(store.run_dir)
    if providers and bot.SETTINGS.openai_model != expected_llm_model:
        store.close()
        return {
            "status": "BLOCKED",
            "reason": "selected_llm_profile_mismatch",
            "expected_llm_model": expected_llm_model,
            "actual_llm_model": bot.SETTINGS.openai_model,
        }
    if providers and (not bot.SETTINGS.cartesia_api_key or not bot.SETTINGS.openai_api_key):
        store.close()
        return {"status": "BLOCKED", "reason": "selected_provider_credentials_missing"}
    if providers and bot.SETTINGS.tts_provider != "cartesia":
        store.close()
        return {"status": "BLOCKED", "reason": "selected_tts_profile_is_not_cartesia"}
    phone = store._metadata("contact_phone_norm")
    capture.private_values = (phone, bot.SETTINGS.openai_api_key, bot.SETTINGS.cartesia_api_key)
    call_sid = f"CArehearsal{capture.layer}"
    scope = store.bind_rehearsal_call(call_sid, phone, "outbound", layer=capture.layer)
    _select_case(store, scope, "V3.3" if providers else "V2.1", layer=capture.layer)
    runtime_context = build_runtime_context(call_test_scope=scope)
    session = ToolExecutionSession.from_runtime_context(runtime_context, call_sid=call_sid)
    capture.instances["session_id"] = session.session_id
    termination = CallTerminationHandle(call_sid=call_sid)
    interaction = CallInteractionHandle(call_id=call_sid)
    coordinator = CallContinuationCoordinator(call_id=call_sid, session_id=session.session_id)
    tools = get_all_tools(call_test_scope=scope, execution_session=session)
    handlers: dict[str, Callable[..., Any]] = get_tool_handlers(
        call_test_scope=scope, execution_session=session, continuation_coordinator=coordinator
    )
    handlers = bot._wrap_tool_handlers_for_call_termination(
        handlers,
        termination,
        session,
        interaction,
    )
    serializer = ValidatedTwilioFrameSerializer(
        stream_sid="MZrehearsal",
        call_sid=call_sid,
        params=ValidatedTwilioFrameSerializer.InputParams(auto_hang_up=False),
    )
    transport = _transport(capture, serializer)
    _write_json(
        output / "profile.json",
        {
            "layer": capture.layer,
            "prompt_sha256": hashlib.sha256(canonical.read_bytes()).hexdigest(),
            "expected_llm_model": expected_llm_model,
            "llm_model": bot.SETTINGS.openai_model,
            "llm_base_url": bot.SETTINGS.openai_base_url,
            "stt_model": bot.SETTINGS.cartesia_stt_model,
            "tts_model": bot.SETTINGS.cartesia_tts_model,
            "voice_sha256": hashlib.sha256(bot.SETTINGS.cartesia_voice_id.encode()).hexdigest(),
            "tool_schemas": tools,
            "controlled_destinations": True,
            "telephony": False,
            "real_provider_inference": providers,
            "prefetch_enabled": False,
            "provider_substitution": None if providers else "LLM/STT/TTS boundaries only",
            "async_tool_cancellation_enabled": False,
            "survive_interruption_tools": ["get_customer_facts", "get_pending_tasks"],
            "llm_http_retries": 0,
            "call_store": str(store.db_path),
            "run_id": store.run_id,
            "chain_id": scope.chain_id,
            "session_id": session.session_id,
        },
    )
    runner: asyncio.Task[Any] | None = None
    task: Any = None
    context: Any = None
    cases = capture.cases
    status, reason = "FAIL", "pipeline_not_started"
    try:
        with ExitStack() as stack:
            for name, factory in _provider_factories(bot, capture, providers).items():
                stack.enter_context(patch.object(bot, name, factory))
            # Only artifact locations change. Model, voice, prompt, VAD and timer
            # values remain the selected profile's values.
            stack.enter_context(
                patch.object(bot.SETTINGS, "call_events_dir", str(output / "calls"))
            )
            stack.enter_context(
                patch.object(bot.SETTINGS, "latency_metrics_jsonl", str(output / "latency.jsonl"))
            )
            task, _audio_buffer, context = await bot.create_bot_pipeline(
                transport,
                call_sid=call_sid,
                caller_phone=phone,
                tools=tools,
                tool_handlers=handlers,
                execution_session=session,
                call_test_scope=scope,
                termination_handle=termination,
                enable_prefetch=False,
                interaction=interaction,
                continuation_coordinator=coordinator,
            )
            termination.attach_task(task)
            runner = asyncio.create_task(PipelineRunner(handle_sigint=False).run(task))
            await asyncio.wait_for(capture.ready.wait(), timeout=20)
            if readback_only:
                from .rehearsal_tools import run_fresh_readback

                await run_fresh_readback(task, capture, store, scope)
            elif providers:
                from .rehearsal_tools import run_tool_scenarios

                cases = await _provider_scenarios(task, capture, serializer)
                await run_tool_scenarios(task, capture, store, scope, serializer, interaction)
            else:
                cases = await _composed_scenarios(task, capture, store, scope, serializer)
            status, reason = "PASS", "all_declared_layer_scenarios_passed"
    except Exception as exc:
        reason = str(exc) if isinstance(exc, AssertionError) else type(exc).__name__
        capture.event("layer_failure", exception_type=type(exc).__name__, reason=reason)
        if capture.active_case:
            capture.cases.append({"id": capture.active_case, "status": "FAIL", "reason": reason})
    finally:
        if task is not None and runner is not None:
            with suppress(Exception):
                await task.queue_frame(EndFrame())
                await asyncio.wait_for(runner, timeout=15)
            if not runner.done():
                runner.cancel()
                with suppress(asyncio.CancelledError):
                    await runner
        if context is not None:
            _write_json(output / "final-context.json", capture.redact(context.messages))
        _write_json(output / "tool-receipts.json", capture.redact(store.receipts()))
        _write_json(output / "tts-text.json", capture.spoken)
        _write_wav(output / "output.wav", b"".join(capture.audio))
        _write_json(
            output / "serialized-audio.json",
            {
                "count": len(capture.serialized),
                "codec": "mulaw",
                "rate": 8000,
                "sha256": hashlib.sha256("".join(capture.serialized).encode()).hexdigest(),
            },
        )
        store.close_call(call_sid, reason="rehearsal_finished")
        session.close()
        store.close()
    result = {
        "status": status,
        "reason": reason,
        "layer": capture.layer,
        "cases": cases,
        "artifacts": str(output),
        "budget": budget.snapshot(),
        "phone_calls": 0,
        "actual_llm_requests": sum(item["provider_dispatched"] for item in capture.requests),
        "session_id": session.session_id,
        "limits": [
            "synthetic caller audio",
            "local transport endpoint",
            "no telephone acceptance",
            "no automatic whole-gate approval",
        ],
    }
    if providers and not readback_only and status == "PASS":
        # The prior pipeline and authority are closed before constructing a new
        # execution session. Only the round's shared SQLite effects are reused.
        readback = await run_pipeline_rehearsal(
            output / "new-session",
            budget,
            providers=True,
            readback_only=True,
        )
        _write_json(output / "new-session/result.json", readback)
        result["new_session"] = readback
        result["cases"].extend(readback.get("cases", []))
        result["actual_llm_requests"] += readback.get("actual_llm_requests", 0)
        result["budget"] = budget.snapshot()
        if readback.get("status") != "PASS":
            result["status"] = "FAIL"
            result["reason"] = "fresh_session_readback_not_passed"
        elif readback.get("session_id") == session.session_id:
            result["status"] = "FAIL"
            result["reason"] = "readback_reused_execution_authority"
    if providers and not readback_only:
        completed = {case["id"] for case in result["cases"]}
        result["cases"].extend(
            {"id": identifier, "status": "NOT_RUN", "reason": "prior_scenario_failed"}
            for identifier in PROVIDER_CASES
            if identifier not in completed
        )
    return result

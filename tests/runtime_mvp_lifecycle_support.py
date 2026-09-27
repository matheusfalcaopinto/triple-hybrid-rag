from __future__ import annotations

import json
from pathlib import Path
from typing import final

import anyio
import pytest
from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream
from pipecat.frames.frames import Frame, StartFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.serializers.twilio import TwilioFrameSerializer
from pydantic import BaseModel, ConfigDict
from runtime_turn_pipeline_support import RuntimePipelineHarness, build_runtime_pipeline
from runtime_turn_pipeline_twilio import InertTwilioPeer

from voice_agent.call_lifecycle import CallTerminationHandle
from voice_agent.config import SETTINGS
from voice_agent.processors.call_continuation import OUTPUT_LEASE_METADATA_KEY
from voice_agent.processors.idle_handler import IdleHandlerProcessor
from voice_agent.processors.output_lease import OutputLease
from voice_agent.runtime_mvp_session import RuntimeMvpSession
from voice_agent.transports.playback_ledger import LedgerResult, LedgerStatus
from voice_agent.transports.validated_twilio_serializer import (
    PlaybackMarkHook,
    ValidatedTwilioFrameSerializer,
)


class _TwilioMedia(BaseModel):
    model_config = ConfigDict(frozen=True)

    payload: str


class _TwilioMark(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str


class _TwilioEvent(BaseModel):
    model_config = ConfigDict(frozen=True)

    event: str
    media: _TwilioMedia | None = None
    mark: _TwilioMark | None = None


@final
class IdleTtsControl:
    """Inert events and requests for controlled idle TTS synthesis."""

    def __init__(self, *, hold_final_chunk: bool = False, hold_before_audio: bool = False) -> None:
        self.hold_final_chunk: bool = hold_final_chunk
        self.hold_before_audio: bool = hold_before_audio
        self.final_chunk_started: anyio.Event = anyio.Event()
        self.allow_final_chunk: anyio.Event = anyio.Event()
        self.goodbye_started: anyio.Event = anyio.Event()
        self.allow_goodbye_audio: anyio.Event = anyio.Event()
        request_send, request_receive = anyio.create_memory_object_stream[tuple[str, str]](8)
        self._request_send: MemoryObjectSendStream[tuple[str, str]] = request_send
        self.requests: MemoryObjectReceiveStream[tuple[str, str]] = request_receive
        self.texts: list[str] = []

    async def on_tts_chunk(self, context_id: str, text: str, chunk_index: int) -> None:
        is_goodbye = text.endswith("Até logo!")
        if chunk_index == 0:
            self.texts.append(text)
            await self._request_send.send((context_id, text))
            if is_goodbye:
                self.goodbye_started.set()
                if self.hold_before_audio:
                    await self.allow_goodbye_audio.wait()
        elif is_goodbye:
            self.final_chunk_started.set()
            if self.hold_final_chunk:
                await self.allow_final_chunk.wait()


async def build_idle_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    call_events_dir: Path,
    termination_handle: CallTerminationHandle,
    *,
    hold_final_chunk: bool = False,
    hold_before_audio: bool = False,
    tts_fail: bool = False,
    transcript_texts: tuple[str, ...] = ("offline-no-input",),
    acknowledgements: tuple[bool, ...] = (False,),
) -> tuple[RuntimePipelineHarness, IdleTtsControl]:
    control = IdleTtsControl(
        hold_final_chunk=hold_final_chunk,
        hold_before_audio=hold_before_audio,
    )
    monkeypatch.setattr(SETTINGS, "tts_provider", "cartesia")
    harness = await build_runtime_pipeline(
        monkeypatch,
        profile="mvp-core",
        transcript_texts=transcript_texts,
        acknowledgements=acknowledgements,
        call_events_dir=call_events_dir,
        termination_handle=termination_handle,
        tts_chunk_hook=control.on_tts_chunk,
        tts_fail=tts_fail,
    )
    termination_handle.attach_task(harness.task)
    assert isinstance(harness.twilio_peer, InertTwilioPeer)
    return harness, control


def idle_handler_for(harness: RuntimePipelineHarness) -> IdleHandlerProcessor:
    from voice_agent.bot import IDLE_HANDLER_ATTR

    handler = getattr(harness.task, IDLE_HANDLER_ATTR)
    assert isinstance(handler, IdleHandlerProcessor)
    return handler


def owned_tts_contexts(harness: RuntimePipelineHarness) -> list[tuple[str | None, OutputLease]]:
    from pipecat.frames.frames import TTSStartedFrame

    from voice_agent.processors.output_lease_frames import OutputLeaseGate

    gate = next(
        processor for processor in harness.pipeline.processors
        if isinstance(processor, OutputLeaseGate)
    )
    contexts: list[tuple[str | None, OutputLease]] = []

    async def capture(
        _processor: FrameProcessor,
        frame: Frame,
        _direction: FrameDirection | None = None,
    ) -> None:
        if isinstance(frame, TTSStartedFrame):
            lease = frame.metadata.get(OUTPUT_LEASE_METADATA_KEY)
            if isinstance(lease, OutputLease):
                contexts.append((frame.context_id, lease))

    gate.add_event_handler("on_before_process_frame", capture)
    return contexts


async def receive_twilio_event(peer: InertTwilioPeer, expected: str) -> _TwilioEvent:
    with anyio.fail_after(5):
        while True:
            message = _TwilioEvent.model_validate_json(await peer.wire_receive.receive())
            if message.event == expected:
                return message


async def receive_tts_request(control: IdleTtsControl) -> tuple[str, str]:
    with anyio.fail_after(5):
        return await control.requests.receive()


async def drain_and_acknowledge_marks(
    session: RuntimeMvpSession,
    peer: InertTwilioPeer,
    *,
    quiet_seconds: float = 1.0,
) -> list[str]:
    """Drain Twilio mark events and acknowledge each, returning names in order."""
    names: list[str] = []
    while True:
        try:
            with anyio.fail_after(quiet_seconds):
                message = _TwilioEvent.model_validate_json(await peer.wire_receive.receive())
        except TimeoutError:
            break
        if message.event == "mark" and message.mark is not None:
            await acknowledge_twilio_mark(session, message.mark.name)
            names.append(message.mark.name)
    return names


async def acknowledge_twilio_mark(
    session: RuntimeMvpSession,
    name: str,
) -> LedgerResult:
    stream_sid = str(session.scope.stream)
    hook = session.mark_hook()
    receipts: list[LedgerResult] = []

    def record_receipt(result: LedgerResult) -> None:
        hook.on_receipt(result)
        receipts.append(result)

    serializer = ValidatedTwilioFrameSerializer(
        stream_sid=stream_sid,
        call_sid=str(session.scope.call),
        account_sid="AC00000000000000000000000000000000",
        auth_token="offline-only",
        params=TwilioFrameSerializer.InputParams(auto_hang_up=False),
        mark_hook=PlaybackMarkHook(hook.ledger, hook.resolve_mark, record_receipt),
    )
    await serializer.setup(StartFrame(audio_in_sample_rate=8000))
    _ = await serializer.deserialize(json.dumps({
        "event": "mark",
        "streamSid": stream_sid,
        "mark": {"name": name},
    }))
    assert receipts
    return receipts[-1]


async def acknowledge_idle_mark(session: RuntimeMvpSession, name: str) -> LedgerResult:
    """Acknowledge an idle-output mark by resolving it through the observer.

    This avoids contending with the runner's ledger lock while the idle drain
    is being exercised.
    """
    reference = session.observer.resolve_mark(name)
    assert reference is not None
    result = LedgerResult(LedgerStatus.ACKNOWLEDGED, mark_id=reference.mark_id)
    session.idle_output_drain.receipt(result)
    session.observer.on_receipt(result)
    return result


async def cleanup_idle_pipeline(harness: RuntimePipelineHarness) -> None:
    harness.close()

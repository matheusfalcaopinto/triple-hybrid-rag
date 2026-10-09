from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from typing import final

import anyio
import pytest
from fastapi import WebSocket
from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import (
    EndFrame,
    InterruptionFrame,
    StartFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.serializers.twilio import TwilioFrameSerializer
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams
from pipecat.utils.asyncio.task_manager import TaskManager
from starlette.types import Message, Scope
from starlette.websockets import WebSocketState

from voice_agent.processors.runtime_frames import OutputEpoch, SampleIndex
from voice_agent.transports.observed_twilio import (
    OUTPUT_EPOCH_METADATA,
    ObservedTwilioTransport,
)
from voice_agent.transports.observed_twilio_state import TwilioPlaybackObserver
from voice_agent.transports.playback_ledger import (
    EvidenceState,
    LedgerResult,
    LedgerStatus,
    PlaybackEvidenceLedger,
    SampleRange,
    SpanKind,
)
from voice_agent.transports.validated_twilio_serializer import (
    PlaybackMarkHook,
    ValidatedTwilioFrameSerializer,
)

STREAM_SID = "MZ-OBSERVED"
CALL_SID = "CA-OBSERVED"
EPOCH = OutputEpoch(7)


@final
class _InertPeer:
    def __init__(self) -> None:
        self.messages: list[str] = []
        self.fail_media = False
        self.block_clear = False
        self.failed = anyio.Event()
        self.clear_started = anyio.Event()
        self.release_clear = anyio.Event()
        self._outgoing, self.outgoing = anyio.create_memory_object_stream[str](16)

    async def receive(self) -> Message:
        return {"type": "websocket.connect"}

    async def send(self, message: Message) -> None:
        if message["type"] != "websocket.send":
            return
        text = message.get("text")
        if not isinstance(text, str):
            return
        event = json.loads(text).get("event")
        if event == "media" and self.fail_media:
            self.failed.set()
            raise OSError("simulated write failure")
        if event == "clear" and self.block_clear:
            self.clear_started.set()
            await self.release_clear.wait()
        self.messages.append(text)
        await self._outgoing.send(text)

@dataclass(frozen=True, slots=True)
class _Stack:
    websocket: WebSocket
    transport: ObservedTwilioTransport
    ledger: PlaybackEvidenceLedger
    observer: TwilioPlaybackObserver
    serializer: ValidatedTwilioFrameSerializer
    receipts: list[LedgerResult]


async def _make_stack(peer: _InertPeer) -> _Stack:
    scope: Scope = {
        "type": "websocket",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "scheme": "ws",
        "server": ("test", 80),
        "client": ("test", 1234),
        "root_path": "",
        "path": "/media-stream",
        "raw_path": b"/media-stream",
        "query_string": b"",
        "headers": [],
        "subprotocols": [],
    }
    websocket = WebSocket(scope, peer.receive, peer.send)
    await websocket.accept()
    ledger = PlaybackEvidenceLedger(EPOCH)
    observer = TwilioPlaybackObserver(ledger, EPOCH, STREAM_SID)
    receipts: list[LedgerResult] = []
    serializer = ValidatedTwilioFrameSerializer(
        stream_sid=STREAM_SID,
        call_sid=CALL_SID,
        account_sid="AC-TEST",
        auth_token="not-used",
        params=TwilioFrameSerializer.InputParams(auto_hang_up=False),
        mark_hook=PlaybackMarkHook(ledger, observer.resolve_mark, receipts.append),
    )
    transport = ObservedTwilioTransport(
        websocket,
        FastAPIWebsocketParams(
        audio_in_enabled=False,
        audio_out_enabled=True,
        audio_out_sample_rate=8000,
        audio_out_10ms_chunks=2,
        audio_out_end_silence_secs=0,
        allowed_origins=[],
            serializer=serializer,
        ),
        observer,
    )
    task_manager = TaskManager()
    clock = SystemClock()
    clock.start()
    worker = PipelineWorker(
        Pipeline([]),
        clock=clock,
        enable_rtvi=False,
        idle_timeout_secs=None,
        params=PipelineParams(audio_in_sample_rate=8000, audio_out_sample_rate=8000),
        task_manager=task_manager,
    )
    setup = FrameProcessorSetup(clock=clock, task_manager=task_manager, pipeline_worker=worker)
    await transport.setup(task_manager)
    await transport.output().setup(setup)
    await transport.output().process_frame(
        StartFrame(audio_in_sample_rate=8000, audio_out_sample_rate=8000),
        FrameDirection.DOWNSTREAM,
    )
    return _Stack(websocket, transport, ledger, observer, serializer, receipts)


async def _queue_partial_tail(
    stack: _Stack,
    *,
    captured_epoch: OutputEpoch = EPOCH,
) -> None:
    audio_frame = TTSAudioRawFrame(
        audio=b"\x34\x12" * 100, sample_rate=8000, num_channels=1,
        context_id="partial-tail",
    )
    audio_frame.metadata[OUTPUT_EPOCH_METADATA] = captured_epoch
    output = stack.transport.output()
    for frame in (audio_frame, TTSStoppedFrame(context_id="partial-tail")):
        await output.process_frame(frame, FrameDirection.DOWNSTREAM)


@pytest.mark.asyncio
async def test_media_partial_tail_and_mark_are_sent_in_order() -> None:
    peer = _InertPeer()
    stack = await _make_stack(peer)
    try:
        await _queue_partial_tail(stack)
        await stack.transport.output().stop(EndFrame())

        assert [json.loads(message)["event"] for message in peer.messages] == ["media", "mark"]
        media_message = json.loads(peer.messages[0])
        actual_audio = base64.b64decode(media_message["media"]["payload"])
        expected_serializer = ValidatedTwilioFrameSerializer(
            stream_sid=STREAM_SID,
            call_sid=CALL_SID,
            account_sid="AC-TEST",
            auth_token="not-used",
            params=TwilioFrameSerializer.InputParams(auto_hang_up=False),
        )
        expected_serialized = await expected_serializer.serialize(
            TTSAudioRawFrame(
                audio=b"\x34\x12" * 100 + b"\x00\x00" * 60,
                sample_rate=8000,
                num_channels=1,
            ),
        )
        assert isinstance(expected_serialized, str)
        expected_audio = base64.b64decode(json.loads(expected_serialized)["media"]["payload"])
        assert actual_audio == expected_audio

        snapshot = stack.ledger.snapshot()
        assert [(span.kind, span.samples, span.state) for span in snapshot.spans] == [
            (SpanKind.CONTENT, SampleRange(SampleIndex(0), SampleIndex(100)), EvidenceState.SENT),
            (SpanKind.PADDING, SampleRange(SampleIndex(100), SampleIndex(160)), EvidenceState.SENT),
        ]
        mark = snapshot.marks[0]
        assert mark.samples == SampleRange(SampleIndex(0), SampleIndex(160))
        assert mark.state is EvidenceState.SENT
    finally:
        await stack.transport.output().cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario", ("socket_failure", "closed_socket", "clear_race", "stale_epoch"),
)
async def test_send_failure_closed_socket_and_clear_race_do_not_ack_delivery(
    scenario: str,
) -> None:
    peer = _InertPeer()
    peer.fail_media = scenario == "socket_failure"
    peer.block_clear = scenario == "clear_race"
    stack = await _make_stack(peer)
    try:
        if scenario == "stale_epoch":
            next_epoch = OutputEpoch(EPOCH + 1)
            assert stack.observer.activate_epoch(next_epoch).status is LedgerStatus.APPLIED
        if scenario == "closed_socket":
            stack.websocket.application_state = WebSocketState.DISCONNECTED
        await _queue_partial_tail(stack)

        if scenario == "clear_race":
            media_text = await peer.outgoing.receive()
            mark_text = await peer.outgoing.receive()
            mark_message = json.loads(mark_text)
            mark_name = mark_message["mark"]["name"]
            ack = json.dumps({
                "event": "mark",
                "streamSid": STREAM_SID,
                "mark": {"name": mark_name},
            })
            async with anyio.create_task_group() as task_group:
                task_group.start_soon(
                    stack.transport.output().process_frame,
                    InterruptionFrame(),
                    FrameDirection.DOWNSTREAM,
                )
                await peer.clear_started.wait()
                _ = await stack.serializer.deserialize(ack)
                assert stack.receipts[-1].status is LedgerStatus.INVALIDATED
                peer.release_clear.set()
            assert [json.loads(message)["event"] for message in peer.messages] == [
                "media", "mark", "clear",
            ]
            assert json.loads(media_text)["event"] == "media"
            assert stack.ledger.snapshot().marks[0].state is EvidenceState.CLEARED_DISCARDED
        elif scenario == "stale_epoch":
            await stack.transport.output().stop(EndFrame())
            assert peer.messages == []
            assert stack.ledger.snapshot().spans == ()
            assert stack.ledger.snapshot().marks == ()
        else:
            await stack.transport.output().stop(EndFrame())
            if scenario == "socket_failure":
                await peer.failed.wait()
            assert peer.messages == []
            assert all(
                span.state is EvidenceState.FAILED_UNSENT
                for span in stack.ledger.snapshot().spans
            )
            assert stack.ledger.snapshot().marks == ()
    finally:
        await stack.transport.output().cleanup()

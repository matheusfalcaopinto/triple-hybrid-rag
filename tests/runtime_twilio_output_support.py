from __future__ import annotations

import json
from dataclasses import dataclass
from typing import final

import anyio
from fastapi import WebSocket
from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import (
    OutputAudioRawFrame,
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

from voice_agent.processors.runtime_frames import OutputEpoch
from voice_agent.runtime_mvp_session import RuntimeMvpSession
from voice_agent.transports.observed_twilio import ObservedTwilioTransport
from voice_agent.transports.observed_twilio_state import TwilioPlaybackObserver
from voice_agent.transports.playback_ledger import (
    LedgerResult,
    PlaybackEvidenceLedger,
)
from voice_agent.transports.validated_twilio_serializer import (
    PlaybackMarkHook,
    ValidatedTwilioFrameSerializer,
)

STREAM_SID = "MZ-OBSERVED"
CALL_SID = "CA-OBSERVED"
EPOCH = OutputEpoch(7)


@final
class InertPeer:
    def __init__(self) -> None:
        self.messages: list[str] = []
        self.fail_media = False
        self.fail_clear = False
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
            raise OSError("simulated media write failure")
        if event == "clear" and self.fail_clear:
            self.failed.set()
            raise OSError("simulated clear write failure")
        if event == "clear" and self.block_clear:
            self.clear_started.set()
            await self.release_clear.wait()
        self.messages.append(text)
        await self._outgoing.send(text)


@dataclass(frozen=True, slots=True)
class OutputStack:
    websocket: WebSocket
    transport: ObservedTwilioTransport
    ledger: PlaybackEvidenceLedger
    observer: TwilioPlaybackObserver
    serializer: ValidatedTwilioFrameSerializer
    receipts: list[LedgerResult]


async def make_stack(
    peer: InertPeer,
    *,
    session: RuntimeMvpSession | None = None,
    account_sid: str = "AC-TEST",
) -> OutputStack:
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
    ledger = session.ledger if session is not None else PlaybackEvidenceLedger(EPOCH)
    observer = (
        session.observer
        if session is not None
        else TwilioPlaybackObserver(ledger, EPOCH, STREAM_SID)
    )
    receipts: list[LedgerResult] = []
    serializer = ValidatedTwilioFrameSerializer(
        stream_sid=STREAM_SID,
        call_sid=CALL_SID,
        account_sid=account_sid,
        auth_token="not-used",
        params=TwilioFrameSerializer.InputParams(auto_hang_up=False),
        mark_hook=(
            session.mark_hook()
            if session is not None
            else PlaybackMarkHook(ledger, observer.resolve_mark, receipts.append)
        ),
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
    return OutputStack(websocket, transport, ledger, observer, serializer, receipts)


async def queue_partial_tail(
    stack: OutputStack,
    *,
    captured_epoch: OutputEpoch = EPOCH,
) -> None:
    audio_frame: OutputAudioRawFrame = TTSAudioRawFrame(
        audio=b"\x34\x12" * 100,
        sample_rate=8000,
        num_channels=1,
        context_id="partial-tail",
    )
    audio_frame.metadata["output_epoch"] = captured_epoch
    output = stack.transport.output()
    for frame in (audio_frame, TTSStoppedFrame(context_id="partial-tail")):
        await output.process_frame(frame, FrameDirection.DOWNSTREAM)

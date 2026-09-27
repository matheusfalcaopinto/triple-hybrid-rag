from __future__ import annotations

import json
from dataclasses import dataclass
from typing import final

import anyio
from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream
from fastapi import WebSocket
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.serializers.twilio import TwilioFrameSerializer
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams
from runtime_turn_pipeline_providers import InertTransport
from starlette.types import Message, Scope

from voice_agent.runtime_mvp_session import RuntimeMvpSession
from voice_agent.transports.observed_twilio import (
    ObservedTwilioOutputTransport,
    ObservedTwilioTransport,
)
from voice_agent.transports.validated_twilio_serializer import ValidatedTwilioFrameSerializer


@final
class InertTwilioPeer:
    def __init__(self) -> None:
        self.messages: list[str] = []
        self._accepted: bool = False
        self.pause_after_first_mark: bool = False
        self.fail_media: bool = False
        self.failed_media: anyio.Event = anyio.Event()
        self.pause_next_media: bool = False
        self.send_paused_media: anyio.Event = anyio.Event()
        self.release_send_media: anyio.Event = anyio.Event()
        self.paused_media: anyio.Event = anyio.Event()
        self.release_paused_media: anyio.Event = anyio.Event()
        self._pause_next_media: bool = False
        self._wire_send: MemoryObjectSendStream[str]
        self.wire_receive: MemoryObjectReceiveStream[str]
        self._wire_send, self.wire_receive = anyio.create_memory_object_stream[str](64)

    async def receive(self) -> Message:
        if not self._accepted:
            self._accepted = True
            return {"type": "websocket.connect"}
        await anyio.sleep_forever()
        raise AssertionError("inert websocket receive loop should remain open")

    async def send(self, message: Message) -> None:
        if message["type"] != "websocket.send":
            return
        text = message.get("text")
        if isinstance(text, str):
            event = json.loads(text).get("event")
            print(f"PEER event={event}", flush=True)
            if event == "media" and self.fail_media:
                self.failed_media.set()
                raise OSError("inert media write failure")
            if event == "media" and self.pause_next_media:
                self.pause_next_media = False
                self.send_paused_media.set()
                await self.release_send_media.wait()
            if event == "media" and self._pause_next_media:
                self._pause_next_media = False
                self.paused_media.set()
                await self.release_paused_media.wait()
            self.messages.append(text)
            await self._wire_send.send(text)
            if event == "mark" and self.pause_after_first_mark:
                self.pause_after_first_mark = False
                self._pause_next_media = True


@dataclass(frozen=True, slots=True)
class ObservedTwilioBoundary:
    transport: ObservedTwilioTransport
    peer: InertTwilioPeer


@final
class InertInputObservedOutputTransport:
    def __init__(self, observed: ObservedTwilioTransport) -> None:
        self._input: FrameProcessor = InertTransport().input()
        self._output = observed.output()

    def input(self) -> FrameProcessor:
        return self._input

    def output(self) -> ObservedTwilioOutputTransport:
        return self._output


async def create_observed_twilio_boundary(
    session: RuntimeMvpSession,
) -> ObservedTwilioBoundary:
    stream_sid = str(session.scope.stream)
    call_sid = str(session.scope.call)
    peer = InertTwilioPeer()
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
    serializer = ValidatedTwilioFrameSerializer(
        stream_sid=stream_sid,
        call_sid=call_sid,
        account_sid="AC00000000000000000000000000000000",
        auth_token="offline-only",
        params=TwilioFrameSerializer.InputParams(auto_hang_up=False),
        mark_hook=session.mark_hook(),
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
        session.observer,
    )
    return ObservedTwilioBoundary(transport, peer)

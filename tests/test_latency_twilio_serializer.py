from __future__ import annotations

import asyncio
import json
from typing import Any, cast

import pytest
from fastapi import WebSocket
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    InterruptionFrame,
    OutputAudioRawFrame,
    StartFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.serializers.twilio import TwilioFrameSerializer
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketCallbacks,
    FastAPIWebsocketOutputTransport,
    FastAPIWebsocketParams,
)
from starlette.websockets import WebSocketState

from voice_agent.media_session import MediaSessionProtocolError
from voice_agent.transports.latency_twilio_serializer import LatencyTwilioFrameSerializer
from voice_agent.transports.latency_twilio_transport import (
    LatencyTwilioTransport,
    LatencyTwilioWebsocketClient,
)


class _Socket:
    client_state = WebSocketState.CONNECTED
    application_state = WebSocketState.CONNECTED

    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self.fail_media = False
        self.media_entered: asyncio.Event | None = None
        self.resume_media: asyncio.Event | None = None

    async def send_text(self, payload: str) -> None:
        message = json.loads(payload)
        if message["event"] == "media":
            if self.fail_media:
                raise OSError("private data must not be logged")
            if self.media_entered is not None and self.resume_media is not None:
                self.media_entered.set()
                await self.resume_media.wait()
        self.sent.append(message)


async def _noop(*args: object) -> None:
    pass


def _serializer(events: list[dict[str, object]], **kwargs: Any) -> LatencyTwilioFrameSerializer:
    return LatencyTwilioFrameSerializer(
        stream_sid="MZtest",
        call_sid="CAtest",
        on_event=events.append,
        params=TwilioFrameSerializer.InputParams(auto_hang_up=False),
        **kwargs,
    )


def _client(
    serializer: LatencyTwilioFrameSerializer,
    socket: _Socket,
) -> LatencyTwilioWebsocketClient:
    callbacks = FastAPIWebsocketCallbacks(
        on_client_connected=_noop,
        on_client_disconnected=_noop,
        on_session_timeout=_noop,
    )
    return LatencyTwilioWebsocketClient(
        cast(WebSocket, socket),
        callbacks,
        serializer=serializer,
    )


async def _audio(serializer: LatencyTwilioFrameSerializer) -> str:
    payload = await serializer.serialize(
        OutputAudioRawFrame(
            audio=b"\x01\x00" * 160,
            sample_rate=8000,
            num_channels=1,
        )
    )
    assert isinstance(payload, str)
    return payload


def _ack(name: str, **extra: object) -> str:
    return json.dumps({"event": "mark", "streamSid": "MZtest", "mark": {"name": name}, **extra})


@pytest.mark.asyncio
async def test_real_serializer_ordered_media_mark_and_validated_ack() -> None:
    events: list[dict[str, object]] = []
    now = [1_000_000_000]
    serializer = _serializer(events, clock=lambda: now[0])
    await serializer.setup(StartFrame(audio_in_sample_rate=8000))
    socket = _Socket()
    client = _client(serializer, socket)
    await client.send(await _audio(serializer))
    await client.send(await _audio(serializer))
    assert [message["event"] for message in socket.sent] == ["media", "mark", "media"]
    now[0] += 250_000_000
    name = socket.sent[1]["mark"]["name"]
    assert await serializer.deserialize(_ack(name)) is None
    assert events[-1]["serialized_to_ack_ms"] == 250
    assert events[-1]["acknowledgment"] == "received_without_clear"
    assert events[-1]["remote_playback_measured"] is False
    before = len(events)
    await serializer.deserialize(_ack(name))
    await serializer.deserialize(_ack("unknown"))
    assert len(events) == before
    client.arm_latency_mark()
    await client.send(await _audio(serializer))
    assert [message["event"] for message in socket.sent][-2:] == ["media", "mark"]


@pytest.mark.asyncio
async def test_foreign_stream_or_call_cannot_consume_pending_mark() -> None:
    events: list[dict[str, object]] = []
    serializer = _serializer(events)
    frame = serializer.create_mark_frame(response_id=7)
    assert frame is not None
    payload = await serializer.serialize(frame)
    assert isinstance(payload, str)
    name = json.loads(payload)["mark"]["name"]
    for extra in ({"streamSid": "MZforeign"}, {"callSid": "CAforeign"}):
        with pytest.raises(MediaSessionProtocolError):
            await serializer.deserialize(_ack(name, **extra))
    assert [event["event"] for event in events] == ["twilio_mark_serialized"]
    await serializer.deserialize(_ack(name))
    assert events[-1]["response_id"] == 7


@pytest.mark.asyncio
async def test_clear_returned_mark_has_no_playback_credit() -> None:
    events: list[dict[str, object]] = []
    serializer = _serializer(events)
    socket = _Socket()
    client = _client(serializer, socket)
    await client.send(await _audio(serializer))
    clear = await serializer.serialize(InterruptionFrame())
    assert isinstance(clear, str)
    await client.send(clear)
    await serializer.deserialize(_ack(socket.sent[1]["mark"]["name"]))
    assert events[-1]["acknowledgment"] == "cleared_or_uncertain"
    assert events[-1]["remote_playback_measured"] is False
    await client.send(await _audio(serializer))
    assert [message["event"] for message in socket.sent] == [
        "media",
        "mark",
        "clear",
        "media",
        "mark",
    ]


@pytest.mark.asyncio
async def test_clear_during_media_write_suppresses_ambiguous_mark() -> None:
    events: list[dict[str, object]] = []
    serializer = _serializer(events)
    socket = _Socket()
    socket.media_entered, socket.resume_media = asyncio.Event(), asyncio.Event()
    client = _client(serializer, socket)
    write = asyncio.create_task(client.send(await _audio(serializer)))
    await socket.media_entered.wait()
    clear = await serializer.serialize(InterruptionFrame())
    assert isinstance(clear, str)
    clearing = asyncio.create_task(client.send(clear))
    socket.resume_media.set()
    await asyncio.gather(write, clearing)
    assert [message["event"] for message in socket.sent] == ["media", "clear"]
    assert all(event["event"] != "twilio_mark_ack" for event in events)


@pytest.mark.asyncio
async def test_failed_media_does_not_emit_mark(caplog: pytest.LogCaptureFixture) -> None:
    serializer = _serializer([])
    socket = _Socket()
    socket.fail_media = True
    await _client(serializer, socket).send(await _audio(serializer))
    assert socket.sent == []
    assert "private data" not in caplog.text


@pytest.mark.asyncio
async def test_bounded_pending_and_disabled_telemetry() -> None:
    events: list[dict[str, object]] = []
    serializer = _serializer(events, max_pending_marks=1)
    names = []
    for _ in range(2):
        frame = serializer.create_mark_frame()
        assert frame is not None
        payload = await serializer.serialize(frame)
        assert isinstance(payload, str)
        names.append(json.loads(payload)["mark"]["name"])
        assert await serializer.serialize(frame) is None
    await serializer.deserialize(_ack(names[0]))
    assert not any(event["event"] == "twilio_mark_ack" for event in events)
    await serializer.deserialize(_ack(names[1]))
    assert sum(event["event"] == "twilio_mark_ack" for event in events) == 1
    disabled = _serializer(events, enabled=False)
    assert disabled.create_mark_frame() is None
    baseline = TwilioFrameSerializer(
        stream_sid="MZtest",
        params=TwilioFrameSerializer.InputParams(auto_hang_up=False),
    )
    assert await disabled.serialize(InterruptionFrame()) == await baseline.serialize(
        InterruptionFrame(),
    )


@pytest.mark.asyncio
async def test_callback_failure_cannot_terminate_media(caplog: pytest.LogCaptureFixture) -> None:
    serializer = _serializer([])

    def failing_callback(event: dict[str, object]) -> None:
        raise RuntimeError("private callback data")

    serializer.set_event_callback(failing_callback)
    socket = _Socket()
    await _client(serializer, socket).send(await _audio(serializer))
    assert [message["event"] for message in socket.sent] == ["media", "mark"]
    await serializer.deserialize(_ack(socket.sent[1]["mark"]["name"]))
    assert "private callback data" not in caplog.text


@pytest.mark.asyncio
async def test_transport_wires_callback_and_arms_on_output_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[dict[str, object]] = []
    serializer = _serializer([])
    socket = _Socket()
    transport = LatencyTwilioTransport(
        cast(WebSocket, socket),
        FastAPIWebsocketParams(serializer=serializer),
    )
    transport.set_latency_event_handler(events.append)
    monkeypatch.setattr(FastAPIWebsocketOutputTransport, "push_frame", _noop)
    await transport._client.send(await _audio(serializer))
    await transport.output().push_frame(BotStartedSpeakingFrame(), FrameDirection.UPSTREAM)
    await transport._client.send(await _audio(serializer))
    await transport.output().push_frame(BotStartedSpeakingFrame())
    await transport._client.send(await _audio(serializer))
    assert [message["event"] for message in socket.sent] == [
        "media",
        "mark",
        "media",
        "media",
        "mark",
    ]
    assert [event["event"] for event in events] == [
        "twilio_mark_serialized",
        "twilio_mark_serialized",
    ]

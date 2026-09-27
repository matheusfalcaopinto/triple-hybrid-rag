from __future__ import annotations

import base64
import json

import anyio
import pytest
from pipecat.frames.frames import (
    EndFrame,
    InterruptionFrame,
    TTSAudioRawFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.serializers.twilio import TwilioFrameSerializer
from runtime_twilio_output_support import (
    CALL_SID,
    EPOCH,
    STREAM_SID,
    InertPeer,
    make_stack,
    queue_partial_tail,
)
from starlette.websockets import WebSocketState

from voice_agent.processors.runtime_frames import OutputEpoch, SampleIndex
from voice_agent.transports.playback_ledger import (
    EvidenceState,
    LedgerStatus,
    SampleRange,
    SpanKind,
)
from voice_agent.transports.validated_twilio_serializer import ValidatedTwilioFrameSerializer


@pytest.mark.asyncio
async def test_media_partial_tail_and_mark_are_sent_in_order() -> None:
    peer = InertPeer()
    stack = await make_stack(peer)
    try:
        await queue_partial_tail(stack)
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
    peer = InertPeer()
    peer.fail_media = scenario == "socket_failure"
    peer.block_clear = scenario == "clear_race"
    stack = await make_stack(peer)
    try:
        if scenario == "stale_epoch":
            next_epoch = OutputEpoch(EPOCH + 1)
            assert stack.observer.activate_epoch(next_epoch).status is LedgerStatus.APPLIED
        if scenario == "closed_socket":
            stack.websocket.application_state = WebSocketState.DISCONNECTED
        await queue_partial_tail(stack)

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

from __future__ import annotations

import base64
import json

import pytest
from pipecat.frames.frames import InputAudioRawFrame, InputDTMFFrame, StartFrame
from pipecat.serializers.twilio import TwilioFrameSerializer

from voice_agent.media_session import MediaSessionProtocolError
from voice_agent.processors.runtime_frames import MonotonicNs, OutputEpoch, SampleIndex
from voice_agent.transports.playback_ledger import (
    EvidenceState,
    LedgerResult,
    LedgerStatus,
    MarkId,
    PlaybackEvidenceLedger,
    SampleRange,
    SpanAction,
    SpanKind,
)
from voice_agent.transports.validated_twilio_serializer import (
    PlaybackMarkHook,
    PlaybackMarkReference,
    TwilioMediaMetadata,
    ValidatedTwilioFrameSerializer,
)


def _sent_mark(ledger: PlaybackEvidenceLedger, epoch: OutputEpoch) -> PlaybackMarkReference:
    samples = SampleRange(SampleIndex(0), SampleIndex(16))
    generated = ledger.record_generated(epoch, samples, SpanKind.CONTENT)
    assert generated.span_id is not None
    span_id = generated.span_id
    assert ledger.span_action(epoch, span_id, SpanAction.ENQUEUE).status is LedgerStatus.APPLIED
    assert ledger.span_action(epoch, span_id, SpanAction.BEGIN_WRITE).status is LedgerStatus.APPLIED
    assert ledger.span_action(epoch, span_id, SpanAction.SOCKET_SEND_SUCCEEDED).status is (
        LedgerStatus.APPLIED
    )
    mark = ledger.create_mark(epoch, samples)
    assert mark.mark_id is not None
    assert ledger.mark_action(epoch, mark.mark_id).status is LedgerStatus.APPLIED
    assert ledger.mark_action(
        epoch, mark.mark_id, socket_send_succeeded=True,
    ).status is LedgerStatus.APPLIED
    return PlaybackMarkReference(epoch, mark.mark_id)


@pytest.mark.asyncio
async def test_bound_media_metadata_and_known_mark_reach_runtime() -> None:
    epoch = OutputEpoch(4)
    ledger = PlaybackEvidenceLedger(epoch, clock=lambda: MonotonicNs(1_000))
    reference = _sent_mark(ledger, epoch)
    receipts: list[LedgerResult] = []
    serializer = ValidatedTwilioFrameSerializer(
        stream_sid="MZ123", call_sid="CA123",
        params=TwilioFrameSerializer.InputParams(auto_hang_up=False),
        mark_hook=PlaybackMarkHook(
            ledger, lambda name: reference if name == "known" else None, receipts.append,
        ),
    )
    await serializer.setup(StartFrame(audio_in_sample_rate=8000))
    payload = base64.b64encode(b"\xff" * 16).decode("ascii")

    frame = await serializer.deserialize(json.dumps({
        "event": "media", "streamSid": "MZ123", "callSid": "CA123",
        "sequenceNumber": "17",
        "media": {"payload": payload, "chunk": "3", "timestamp": "120"},
    }))
    mark_frame = await serializer.deserialize(json.dumps({
        "event": "mark", "streamSid": "MZ123", "mark": {"name": "known"},
    }))

    assert isinstance(frame, InputAudioRawFrame)
    assert frame.audio == b"\x00\x00" * 16
    assert frame.metadata["twilio_media"] == TwilioMediaMetadata(17, 3, 120, 16, 960, 976)
    assert mark_frame is None
    assert [receipt.status for receipt in receipts] == [LedgerStatus.ACKNOWLEDGED]
    assert receipts[0].confirmed_ranges == (SampleRange(SampleIndex(0), SampleIndex(16)),)


@pytest.mark.asyncio
async def test_foreign_unknown_and_cleared_marks_cannot_advance_output() -> None:
    epoch = OutputEpoch(4)
    ledger = PlaybackEvidenceLedger(epoch, clock=lambda: MonotonicNs(1_000))
    reference = _sent_mark(ledger, epoch)
    receipts: list[LedgerResult] = []
    serializer = ValidatedTwilioFrameSerializer(
        stream_sid="MZ123", call_sid="CA123",
        params=TwilioFrameSerializer.InputParams(auto_hang_up=False),
        mark_hook=PlaybackMarkHook(
            ledger, lambda name: reference if name == "known" else None, receipts.append,
        ),
    )
    await serializer.setup(StartFrame(audio_in_sample_rate=8000))

    for invalid in (
        {"event": "mark", "streamSid": "MZ-FOREIGN", "mark": {"name": "known"}},
        {"event": "mark", "streamSid": "MZ123", "callSid": "CA-FOREIGN",
         "mark": {"name": "known"}},
    ):
        with pytest.raises(MediaSessionProtocolError):
            _ = await serializer.deserialize(json.dumps(invalid))
    assert receipts == []
    assert ledger.snapshot().marks[0].state is EvidenceState.SENT

    _ = await serializer.deserialize(json.dumps({
        "event": "mark", "streamSid": "MZ123", "mark": {"name": "unregistered"},
    }))
    assert receipts == []
    assert ledger.clear_before_send(epoch).status is LedgerStatus.APPLIED
    _ = await serializer.deserialize(json.dumps({
        "event": "mark", "streamSid": "MZ123", "mark": {"name": "known"},
    }))
    assert receipts[-1].status is LedgerStatus.INVALIDATED
    assert receipts[-1].confirmed_ranges == ()
    assert ledger.finish_clear(epoch, socket_send_succeeded=True).status is LedgerStatus.APPLIED
    assert ledger.activate_epoch(OutputEpoch(5)).status is LedgerStatus.APPLIED
    _ = await serializer.deserialize(json.dumps({
        "event": "mark", "streamSid": "MZ123", "mark": {"name": "known"},
    }))
    assert receipts[-1].status is LedgerStatus.STALE_EPOCH
    assert ledger.snapshot().marks[0].state is EvidenceState.CLEARED_DISCARDED


@pytest.mark.asyncio
async def test_resolved_but_unregistered_mark_does_not_acknowledge() -> None:
    epoch = OutputEpoch(2)
    ledger = PlaybackEvidenceLedger(epoch, clock=lambda: MonotonicNs(1_000))
    _sent_mark(ledger, epoch)
    receipts: list[LedgerResult] = []
    serializer = ValidatedTwilioFrameSerializer(
        stream_sid="MZ123", call_sid="CA123",
        params=TwilioFrameSerializer.InputParams(auto_hang_up=False),
        mark_hook=PlaybackMarkHook(
            ledger, lambda name: PlaybackMarkReference(epoch, MarkId(999)), receipts.append,
        ),
    )

    assert await serializer.deserialize(json.dumps({
        "event": "mark", "streamSid": "MZ123", "mark": {"name": "unknown-id"},
    })) is None
    assert [receipt.status for receipt in receipts] == [LedgerStatus.UNKNOWN_MARK]
    assert ledger.snapshot().marks[0].state is EvidenceState.SENT


@pytest.mark.asyncio
async def test_duplicate_mark_and_dtmf_stop_baseline_forwarding() -> None:
    epoch = OutputEpoch(2)
    ledger = PlaybackEvidenceLedger(epoch, clock=lambda: MonotonicNs(1_000))
    reference = _sent_mark(ledger, epoch)
    receipts: list[LedgerResult] = []
    serializer = ValidatedTwilioFrameSerializer(
        stream_sid="MZ123", call_sid="CA123",
        params=TwilioFrameSerializer.InputParams(auto_hang_up=False),
        mark_hook=PlaybackMarkHook(ledger, lambda name: reference, receipts.append),
    )
    baseline = ValidatedTwilioFrameSerializer(
        stream_sid="MZ123", call_sid="CA123",
        params=TwilioFrameSerializer.InputParams(auto_hang_up=False),
    )
    for instance in (serializer, baseline):
        await instance.setup(StartFrame(audio_in_sample_rate=8000))

    mark = json.dumps({"event": "mark", "streamSid": "MZ123", "mark": {"name": "known"}})
    for instance in (serializer, baseline):
        assert await instance.deserialize(mark) is None
        assert await instance.deserialize(mark) is None
        dtmf = await instance.deserialize(json.dumps({
            "event": "dtmf", "streamSid": "MZ123", "dtmf": {"digit": "1"},
        }))
        assert isinstance(dtmf, InputDTMFFrame)
        assert dtmf.button.value == "1"
        assert await instance.deserialize(json.dumps({
            "event": "stop", "streamSid": "MZ123", "stop": {"callSid": "CA123"},
        })) is None

    assert [receipt.status for receipt in receipts] == [
        LedgerStatus.ACKNOWLEDGED, LedgerStatus.DUPLICATE_ACK,
    ]
    assert ledger.snapshot().marks[0].state is EvidenceState.PROVIDER_ACKNOWLEDGED
    frame = await baseline.deserialize(json.dumps({
        "event": "media", "streamSid": "MZ123",
        "media": {"payload": base64.b64encode(b"\xff" * 4).decode(), "timestamp": "5"},
    }))
    assert isinstance(frame, InputAudioRawFrame)
    assert frame.metadata == {}

from __future__ import annotations

import struct

import pytest
from pipecat.frames.frames import Frame, TTSAudioRawFrame
from pipecat.processors.frame_processor import FrameDirection

from voice_agent.processors.call_continuation import OutputLease
from voice_agent.processors.response_unit_models import (
    SourceSampleIndex,
    SourceSampleRange,
)
from voice_agent.processors.response_units import (
    PresentationTimeNs,
    PresentationTimeRange,
    ResponseId,
    ResponseOwner,
    ResponseUnitIndex,
    ResponseUnitTracker,
    SampleRateHz,
    TrimmedAudioSpan,
    UnitAlignment,
)
from voice_agent.processors.runtime_frames import (
    AcousticCycleId,
    ContextRevision,
    LogicalTurnId,
    OutputEpoch,
    SampleIndex,
)
from voice_agent.processors.tts_leading_silence import TTSLeadingSilenceProcessor
from voice_agent.transports.playback_ledger import (
    LedgerStatus,
    MarkId,
    PlaybackEvidenceLedger,
    SampleRange,
    SpanAction,
    SpanKind,
)


def make_owner(generation: int = 3) -> ResponseOwner:
    lease = OutputLease(
        generation=generation,
        context_revision=8,
        output_epoch=OutputEpoch(7),
        turn=LogicalTurnId(1),
        cycle=AcousticCycleId(2),
        revision=ContextRevision(4),
    )
    return ResponseOwner(ResponseId(f"speech-{generation}"), lease)


def source_range(start: int, end: int) -> SourceSampleRange:
    return SourceSampleRange(SourceSampleIndex(start), SourceSampleIndex(end))


def sample_range(start: int, end: int) -> SampleRange:
    return SampleRange(SampleIndex(start), SampleIndex(end))


def trimmed_span(owner: ResponseOwner, start: int, end: int) -> TrimmedAudioSpan:
    return TrimmedAudioSpan(
        owner=owner,
        source_samples=source_range(start, end),
        post_trim_samples=sample_range(start, end),
        sample_rate_hz=SampleRateHz(8000),
    )


def ready_tracker(owner: ResponseOwner) -> ResponseUnitTracker:
    tracker = ResponseUnitTracker(owner)
    _ = tracker.observe_text("Resposta.")
    _ = tracker.finish_text()
    assert tracker.observe_trimmed_span(trimmed_span(owner, 0, 9))
    assert tracker.observe_alignment(UnitAlignment(
        owner=owner,
        unit_index=ResponseUnitIndex(0),
        text="Resposta.",
        source_samples=source_range(0, 9),
        pts=PresentationTimeRange(
            PresentationTimeNs(1_000_000_000), PresentationTimeNs(2_000_000_000),
        ),
        sample_rate_hz=SampleRateHz(8000),
    ))
    return tracker


def written_mark(
    ledger: PlaybackEvidenceLedger, epoch: OutputEpoch, samples: SampleRange,
) -> MarkId:
    generated = ledger.record_generated(epoch, samples, SpanKind.CONTENT)
    assert generated.span_id is not None
    span_id = generated.span_id
    assert ledger.span_action(epoch, span_id, SpanAction.ENQUEUE).status is LedgerStatus.APPLIED
    assert ledger.span_action(epoch, span_id, SpanAction.BEGIN_WRITE).status is LedgerStatus.APPLIED
    assert ledger.span_action(
        epoch, span_id, SpanAction.SOCKET_SEND_SUCCEEDED,
    ).status is LedgerStatus.APPLIED
    mark = ledger.create_mark(epoch, samples)
    assert mark.mark_id is not None
    mark_id = mark.mark_id
    assert ledger.mark_action(epoch, mark_id).status is LedgerStatus.APPLIED
    assert ledger.mark_action(
        epoch, mark_id, socket_send_succeeded=True,
    ).status is LedgerStatus.APPLIED
    return mark_id


def sent_mark(
    ledger: PlaybackEvidenceLedger, epoch: OutputEpoch, samples: SampleRange,
) -> MarkId:
    mark_id = written_mark(ledger, epoch, samples)
    assert ledger.acknowledge_mark(epoch, mark_id).status is LedgerStatus.ACKNOWLEDGED
    return mark_id


def pcm(samples: tuple[int, ...]) -> bytes:
    return struct.pack(f"<{len(samples)}h", *samples)


def metadata_integer(frame: TTSAudioRawFrame, key: str) -> int:
    value = frame.metadata[key]
    assert isinstance(value, int) and not isinstance(value, bool)
    return value


async def run_trim(
    processor: TTSLeadingSilenceProcessor,
    frames: tuple[Frame, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> list[TTSAudioRawFrame]:
    emitted: list[TTSAudioRawFrame] = []

    async def capture(
        frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM,
    ) -> None:
        del direction
        if isinstance(frame, TTSAudioRawFrame):
            emitted.append(frame)

    monkeypatch.setattr(processor, "push_frame", capture)
    try:
        for frame in frames:
            await processor.process_frame(frame, FrameDirection.DOWNSTREAM)
    finally:
        await processor.cleanup()
    return emitted

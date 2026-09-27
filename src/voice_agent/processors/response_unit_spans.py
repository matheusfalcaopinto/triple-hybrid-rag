from __future__ import annotations

from collections.abc import Sequence
from typing import assert_never

from voice_agent.processors.response_unit_models import (
    CheckpointReason,
    SourceSampleIndex,
    SourceSampleRange,
    TrimmedAudioSpan,
)
from voice_agent.processors.runtime_frames import OutputEpoch, SampleIndex
from voice_agent.transports.playback_ledger import (
    EvidenceState,
    MarkEvidence,
    SampleRange,
    SpanEvidence,
    SpanKind,
)


def map_source_samples(
    source: SourceSampleRange, spans: Sequence[TrimmedAudioSpan],
) -> SampleRange | None:
    cursor = source.start
    output_start: SampleIndex | None = None
    output_end: SampleIndex | None = None
    for span in spans:
        if span.source_samples.end <= cursor:
            continue
        if span.source_samples.start > cursor:
            return None
        end = min(source.end, span.source_samples.end)
        mapped_start = SampleIndex(
            span.post_trim_samples.start + cursor - span.source_samples.start,
        )
        mapped_end = SampleIndex(mapped_start + end - cursor)
        if output_start is None:
            output_start = mapped_start
        elif mapped_start != output_end:
            return None
        output_end = mapped_end
        cursor = SourceSampleIndex(end)
        if cursor == source.end:
            return SampleRange(output_start, mapped_end)
    return None


def content_covers(
    spans: tuple[SpanEvidence, ...], epoch: OutputEpoch, samples: SampleRange,
) -> bool:
    cursor = samples.start
    covered = sorted(
        (span for span in spans if span.epoch == epoch
         and span.samples.start < samples.end and samples.start < span.samples.end),
        key=lambda span: span.samples.start,
    )
    for span in covered:
        if span.samples.start > cursor or span.kind is not SpanKind.CONTENT:
            return False
        if span.state not in {EvidenceState.SENT, EvidenceState.PROVIDER_ACKNOWLEDGED}:
            return False
        cursor = SampleIndex(min(span.samples.end, samples.end))
        if cursor == samples.end:
            return True
    return False


def unconfirmed_mark_reason(marks: Sequence[MarkEvidence]) -> CheckpointReason:
    if not marks:
        return CheckpointReason.MARK_MISSING
    reason = CheckpointReason.MARK_MISSING
    for mark in marks:
        match mark.state:
            case (
                EvidenceState.GENERATED | EvidenceState.ENQUEUED
                | EvidenceState.WRITE_ATTEMPTED | EvidenceState.SENT
            ):
                reason = CheckpointReason.MARK_PENDING
            case EvidenceState.PROVIDER_ACKNOWLEDGED:
                pass
            case EvidenceState.CLEARED_DISCARDED:
                return CheckpointReason.MARK_INVALIDATED
            case EvidenceState.FAILED_UNSENT | EvidenceState.UNKNOWN:
                return CheckpointReason.MARK_UNAVAILABLE
            case unreachable:
                assert_never(unreachable)
    return reason

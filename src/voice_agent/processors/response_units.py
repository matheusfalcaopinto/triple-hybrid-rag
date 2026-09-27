from __future__ import annotations

from typing import assert_never, final

from voice_agent.processors.response_unit_models import (
    DEFAULT_RESPONSE_UNIT_CONFIG,
    CheckpointReason,
    PresentationTimeNs,
    PresentationTimeRange,
    ResponseCheckpoint,
    ResponseId,
    ResponseOwner,
    ResponseUnitConfig,
    SampleRateHz,
    TrimmedAudioSpan,
    UnitAlignment,
    WordStartObservation,
)
from voice_agent.processors.response_unit_spans import (
    content_covers,
    map_source_samples,
    unconfirmed_mark_reason,
)
from voice_agent.processors.response_unit_text import (
    ResponseUnit,
    ResponseUnitIndex,
    completed_text_units,
)
from voice_agent.processors.runtime_frames import SampleIndex
from voice_agent.transports.playback_ledger import (
    EpochState,
    EvidenceState,
    LedgerSnapshot,
    MarkId,
)

__all__ = (
    "DEFAULT_RESPONSE_UNIT_CONFIG", "CheckpointReason", "PresentationTimeNs",
    "PresentationTimeRange", "ResponseCheckpoint", "ResponseId",
    "ResponseOwner", "ResponseUnit", "ResponseUnitConfig",
    "ResponseUnitIndex", "ResponseUnitTracker", "SampleRateHz",
    "TrimmedAudioSpan", "UnitAlignment", "WordStartObservation",
)

@final
class ResponseUnitTracker:
    """Bounded per-response observer; it never gates text or audio delivery."""

    def __init__(
        self, owner: ResponseOwner, config: ResponseUnitConfig = DEFAULT_RESPONSE_UNIT_CONFIG,
    ) -> None:
        self.owner = owner
        self._config = config
        self._text = ""
        self._scan_cursor = 0
        self._text_final = False
        self._units: list[ResponseUnit] = []
        self._alignments: dict[ResponseUnitIndex, UnitAlignment] = {}
        self._word_starts: dict[ResponseUnitIndex, WordStartObservation] = {}
        self._trimmed_spans: list[TrimmedAudioSpan] = []
        self._last_pts_start: PresentationTimeNs | None = None
        self._last_pts_end: PresentationTimeNs | None = None
        self._fatal_reason: CheckpointReason | None = None

    @property
    def response_text(self) -> str:
        return self._text

    @property
    def units(self) -> tuple[ResponseUnit, ...]:
        return tuple(self._units)

    @property
    def trimmed_spans(self) -> tuple[TrimmedAudioSpan, ...]:
        return tuple(self._trimmed_spans)

    def observe_text(self, fragment: str) -> str:
        if self._fatal_reason is None:
            if self._text_final:
                self._fatal_reason = CheckpointReason.TEXT_DIVERGED
            elif len(self._text) + len(fragment) > self._config.max_characters:
                self._fatal_reason = CheckpointReason.RETENTION_OVERFLOW
            else:
                self._text += fragment
                self._scan_text(final=False)
        return fragment

    def finish_text(self) -> tuple[ResponseUnit, ...]:
        if self._fatal_reason is None:
            self._text_final = True
            self._scan_text(final=True)
        return self.units

    def observe_trimmed_span(self, span: TrimmedAudioSpan) -> bool:
        if self._fatal_reason is not None:
            return False
        if span.owner != self.owner:
            return self._invalidate(CheckpointReason.STALE_OWNER)
        if span.sample_rate_hz != self._config.playback_sample_rate_hz:
            return self._invalidate(CheckpointReason.SAMPLE_RATE_MISMATCH)
        source_size = span.source_samples.end - span.source_samples.start
        output_size = span.post_trim_samples.end - span.post_trim_samples.start
        if span.source_samples.start < 0 or source_size <= 0 or source_size != output_size:
            return self._invalidate(CheckpointReason.TRIM_MAPPING_INCOMPLETE)
        if len(self._trimmed_spans) >= self._config.max_trimmed_spans:
            return self._invalidate(CheckpointReason.RETENTION_OVERFLOW)
        if self._trimmed_spans:
            previous = self._trimmed_spans[-1]
            if (
                previous.source_samples.end != span.source_samples.start
                or previous.post_trim_samples.end != span.post_trim_samples.start
            ):
                return self._invalidate(CheckpointReason.TRIM_MAPPING_INCOMPLETE)
        elif span.post_trim_samples.start != 0:
            return self._invalidate(CheckpointReason.TRIM_MAPPING_INCOMPLETE)
        self._trimmed_spans.append(span)
        return True

    def observe_alignment(self, alignment: UnitAlignment) -> bool:
        if self._fatal_reason is not None:
            return False
        if alignment.owner != self.owner:
            return self._invalidate(CheckpointReason.STALE_OWNER)
        unit_index = alignment.unit_index
        if unit_index in self._alignments and self._alignments[unit_index] == alignment:
            return True
        if (
            unit_index < 0 or unit_index >= len(self._units)
            or alignment.text != self._units[unit_index].text
        ):
            return self._invalidate(CheckpointReason.TEXT_DIVERGED)
        if alignment.sample_rate_hz != self._config.playback_sample_rate_hz:
            return self._invalidate(CheckpointReason.SAMPLE_RATE_MISMATCH)
        if (
            alignment.source_samples.start < 0
            or alignment.source_samples.end <= alignment.source_samples.start
            or alignment.pts.start_ns < 0
            or alignment.pts.end_ns <= alignment.pts.start_ns
        ):
            return self._invalidate(CheckpointReason.INVALID_ALIGNMENT)
        if self._last_pts_start is not None and alignment.pts.start_ns < self._last_pts_start:
            return self._invalidate(CheckpointReason.STALE_PRESENTATION_TIME)
        if self._last_pts_end is not None and alignment.pts.start_ns < self._last_pts_end:
            return self._invalidate(CheckpointReason.STALE_PRESENTATION_TIME)
        word_start = self._word_starts.get(unit_index)
        if word_start is not None and (
            word_start.owner != alignment.owner or word_start.text != alignment.text
            or word_start.pts_ns != alignment.pts.start_ns
        ):
            return self._invalidate(CheckpointReason.TEXT_DIVERGED)
        existing = self._alignments.get(unit_index)
        if existing is not None:
            return self._invalidate(CheckpointReason.TEXT_DIVERGED)
        self._last_pts_start = alignment.pts.start_ns
        self._last_pts_end = alignment.pts.end_ns
        self._alignments[unit_index] = alignment
        return True

    def observe_word_start(self, start: WordStartObservation) -> bool:
        if self._fatal_reason is not None:
            return False
        if start.owner != self.owner:
            return self._invalidate(CheckpointReason.STALE_OWNER)
        if start.unit_index < 0 or start.unit_index >= len(self._units):
            return self._invalidate(CheckpointReason.TEXT_DIVERGED)
        if start.text != self._units[start.unit_index].text or start.pts_ns < 0:
            return self._invalidate(CheckpointReason.TEXT_DIVERGED)
        if (
            self._last_pts_start is not None and start.pts_ns < self._last_pts_start
        ) or (self._last_pts_end is not None and start.pts_ns < self._last_pts_end):
            return self._invalidate(CheckpointReason.STALE_PRESENTATION_TIME)
        previous = self._word_starts.get(start.unit_index)
        if previous is not None and previous != start:
            return self._invalidate(CheckpointReason.TEXT_DIVERGED)
        self._last_pts_start = start.pts_ns
        self._word_starts[start.unit_index] = start
        return True

    def checkpoint(
        self, snapshot: LedgerSnapshot, *, current_owner: ResponseOwner,
    ) -> ResponseCheckpoint:
        if self._fatal_reason is not None:
            return self._unavailable(self._fatal_reason)
        if current_owner != self.owner:
            return self._unavailable(CheckpointReason.STALE_OWNER)
        epoch = self.owner.output_lease.output_epoch
        if snapshot.epoch != epoch:
            return self._unavailable(CheckpointReason.LEDGER_EPOCH_MISMATCH)
        if not self._units:
            return self._unavailable(CheckpointReason.NO_COMPLETE_UNIT)

        confirmed: ResponseUnitIndex | None = None
        sample_end: SampleIndex | None = None
        mark_ids: list[MarkId] = []
        for unit in self._units:
            if not unit.repeatable:
                reason = CheckpointReason.UNIT_NOT_REPEATABLE
                break
            alignment = self._alignments.get(unit.index)
            if alignment is None:
                reason = (
                    CheckpointReason.WORD_END_UNAVAILABLE
                    if unit.index in self._word_starts else CheckpointReason.ALIGNMENT_MISSING
                )
                break
            samples = map_source_samples(alignment.source_samples, self._trimmed_spans)
            if samples is None:
                reason = CheckpointReason.TRIM_MAPPING_INCOMPLETE
                break
            marks = tuple(
                mark for mark in snapshot.marks
                if mark.epoch == epoch and mark.samples.start <= samples.start
                and samples.end <= mark.samples.end
            )
            if any(mark.state is EvidenceState.CLEARED_DISCARDED for mark in marks):
                reason = CheckpointReason.MARK_INVALIDATED
                break
            match snapshot.epoch_state:
                case EpochState.ACTIVE:
                    pass
                case EpochState.UNCERTAIN:
                    reason = CheckpointReason.LEDGER_UNCERTAIN
                    break
                case EpochState.CLEAR_PENDING | EpochState.CLEARED | EpochState.CLEAR_FAILED:
                    reason = CheckpointReason.LEDGER_INACTIVE
                    break
                case unreachable:
                    assert_never(unreachable)
            if not content_covers(snapshot.spans, epoch, samples):
                reason = CheckpointReason.CONTENT_COVERAGE_INCOMPLETE
                break
            confirmed_marks = tuple(
                mark for mark in marks if mark.state is EvidenceState.PROVIDER_ACKNOWLEDGED
            )
            if not confirmed_marks:
                reason = unconfirmed_mark_reason(marks)
                break
            confirmed = unit.index
            sample_end = samples.end
            mark_ids.append(min(mark.mark_id for mark in confirmed_marks))
        else:
            reason = None
        return ResponseCheckpoint(self.owner, confirmed, sample_end, tuple(mark_ids), reason)

    def _scan_text(self, *, final: bool) -> None:
        offsets, self._scan_cursor = completed_text_units(
            self._text, self._scan_cursor, final=final,
        )
        for start, end in offsets:
            if len(self._units) >= self._config.max_units:
                self._fatal_reason = CheckpointReason.RETENTION_OVERFLOW
                return
            index = ResponseUnitIndex(len(self._units))
            unit_text = self._text[start:end]
            self._units.append(ResponseUnit(
                index, start, end, unit_text,
                end - start <= self._config.max_unit_characters and bool(unit_text.strip()),
            ))

    def _invalidate(self, reason: CheckpointReason) -> bool:
        self._fatal_reason = reason
        return False

    def _unavailable(self, reason: CheckpointReason) -> ResponseCheckpoint:
        return ResponseCheckpoint(self.owner, None, None, (), reason)

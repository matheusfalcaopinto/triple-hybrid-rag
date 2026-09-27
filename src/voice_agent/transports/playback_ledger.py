from __future__ import annotations

import time
from dataclasses import dataclass, replace
from enum import StrEnum
from threading import RLock
from typing import TYPE_CHECKING, Callable, Final, NewType, assert_never, final, override

# SIZE_OK: Keep the requested bounded state machine and its invariants co-located.
if TYPE_CHECKING:
    from voice_agent.processors.runtime_frames import MonotonicNs, OutputEpoch, SampleIndex
else:
    MonotonicNs = NewType("MonotonicNs", int)
    OutputEpoch = NewType("OutputEpoch", int)
    SampleIndex = NewType("SampleIndex", int)

SpanId = NewType("SpanId", int)
MarkId = NewType("MarkId", int)
MAX_PENDING_MARKS: Final = 128
MAX_RETAINED_MARKS: Final = 256
MAX_EVIDENCE_RECORDS: Final = 4096
ACK_EXPIRY_NS: Final = 3_000_000_000


@dataclass(frozen=True, slots=True)
class InvalidSampleRange(Exception):
    start: SampleIndex
    end: SampleIndex

    @override
    def __str__(self) -> str:
        return f"invalid half-open sample range [{self.start}, {self.end})"


@dataclass(frozen=True, slots=True)
class SampleRange:
    """Half-open output sample interval measured after trim."""

    start: SampleIndex
    end: SampleIndex

    def __post_init__(self) -> None:
        if self.start < 0 or self.end <= self.start:
            raise InvalidSampleRange(self.start, self.end)


class SpanKind(StrEnum):
    CONTENT = "content"
    PADDING = "padding"


class EvidenceState(StrEnum):
    GENERATED = "generated"
    ENQUEUED = "enqueued"
    WRITE_ATTEMPTED = "write_attempted"
    SENT = "sent"
    PROVIDER_ACKNOWLEDGED = "provider_acknowledged"
    CLEARED_DISCARDED = "cleared_discarded"
    FAILED_UNSENT = "failed_unsent"
    UNKNOWN = "unknown"


class EpochState(StrEnum):
    ACTIVE = "active"
    CLEAR_PENDING = "clear_pending"
    CLEARED = "cleared"
    CLEAR_FAILED = "clear_failed"
    UNCERTAIN = "uncertain"


class UncertaintyReason(StrEnum):
    ACK_TIMEOUT = "ack_timeout"
    CLEAR_IN_PROGRESS = "clear_in_progress"
    EPOCH_REPLACED = "epoch_replaced"
    LEDGER_OVERFLOW = "ledger_overflow"
    COVERAGE_CHANGED = "coverage_changed"


class LedgerStatus(StrEnum):
    APPLIED = "applied"
    ACKNOWLEDGED = "acknowledged"
    DUPLICATE_ACK = "duplicate_ack"
    UNKNOWN_MARK = "unknown_mark"
    EXPIRED_MARK = "expired_mark"
    STALE_EPOCH = "stale_epoch"
    INVALIDATED = "invalidated"
    UNCERTAIN = "uncertain"
    REJECTED = "rejected"
    WRONG_EPOCH = "wrong_epoch"
    UNKNOWN_SPAN = "unknown_span"
    INVALID_TRANSITION = "invalid_transition"
    OVERLAPPING_RANGE = "overlapping_range"
    UNCOVERED_RANGE = "uncovered_range"
    MARK_CAPACITY = "mark_capacity"
    EVIDENCE_CAPACITY = "evidence_capacity"
    EPOCH_UNCERTAIN = "epoch_uncertain"
    CLEAR_IN_PROGRESS = "clear_in_progress"
    CLEAR_FAILED = "clear_failed"
    CLEAR_ALREADY_STARTED = "clear_already_started"
    MARK_NOT_SENT = "mark_not_sent"
    NON_MONOTONIC_EPOCH = "non_monotonic_epoch"
    INVALID_TRIM = "invalid_trim"


class SpanAction(StrEnum):
    ENQUEUE = "enqueue"
    BEGIN_WRITE = "begin_write"
    SOCKET_SEND_SUCCEEDED = "socket_send_succeeded"
    SOCKET_SEND_FAILED = "socket_send_failed"
    DISCARD = "discard"


@dataclass(frozen=True, slots=True)
class SpanEvidence:
    span_id: SpanId
    epoch: OutputEpoch
    samples: SampleRange
    kind: SpanKind
    state: EvidenceState
    uncertainty: UncertaintyReason | None = None


@dataclass(frozen=True, slots=True)
class MarkEvidence:
    mark_id: MarkId
    epoch: OutputEpoch
    samples: SampleRange
    created_at: MonotonicNs
    state: EvidenceState
    uncertainty: UncertaintyReason | None = None


@dataclass(frozen=True, slots=True)
class TrimBoundary:
    epoch: OutputEpoch
    source_samples: SampleRange
    output_at: SampleIndex


@dataclass(frozen=True, slots=True)
class LedgerResult:
    status: LedgerStatus
    span_id: SpanId | None = None
    mark_id: MarkId | None = None
    confirmed_ranges: tuple[SampleRange, ...] = ()


@dataclass(frozen=True, slots=True)
class LedgerSnapshot:
    epoch: OutputEpoch
    epoch_state: EpochState
    clear_state: EvidenceState | None
    spans: tuple[SpanEvidence, ...]
    marks: tuple[MarkEvidence, ...]
    trim_boundaries: tuple[TrimBoundary, ...]


def _monotonic_now() -> MonotonicNs:
    return MonotonicNs(time.monotonic_ns())


@final
class PlaybackEvidenceLedger:
    """Bounded transport evidence; provider ACKs never establish human audibility."""

    def __init__(
        self, epoch: OutputEpoch, *, clock: Callable[[], MonotonicNs] = _monotonic_now,
    ) -> None:
        self._epoch: OutputEpoch = epoch
        self._epoch_state: EpochState = EpochState.ACTIVE
        self._clear_state: EvidenceState | None = None
        self._clock: Callable[[], MonotonicNs] = clock
        self._lock = RLock()
        self._spans: dict[SpanId, SpanEvidence] = {}
        self._marks: dict[MarkId, MarkEvidence] = {}
        self._trims: list[TrimBoundary] = []
        self._span_id = 0
        self._mark_id = 0

    def snapshot(self) -> LedgerSnapshot:
        with self._lock:
            _ = self._expire(self._clock())
            return LedgerSnapshot(
                self._epoch, self._epoch_state, self._clear_state,
                tuple(self._spans.values()), tuple(self._marks.values()), tuple(self._trims),
            )

    def record_generated(
        self, epoch: OutputEpoch, samples: SampleRange, kind: SpanKind,
    ) -> LedgerResult:
        with self._lock:
            _ = self._expire(self._clock())
            error = self._active_error(epoch)
            if error is not None:
                return LedgerResult(error)
            if self._overlaps(epoch, samples):
                return LedgerResult(LedgerStatus.OVERLAPPING_RANGE)
            if len(self._spans) + len(self._trims) >= MAX_EVIDENCE_RECORDS:
                self._overflow()
                return LedgerResult(LedgerStatus.EVIDENCE_CAPACITY)
            self._span_id += 1
            span_id = SpanId(self._span_id)
            self._spans[span_id] = SpanEvidence(
                span_id, epoch, samples, kind, EvidenceState.GENERATED,
            )
            return LedgerResult(LedgerStatus.APPLIED, span_id=span_id)

    def record_trim_boundary(
        self, epoch: OutputEpoch, source_samples: SampleRange, output_at: SampleIndex,
    ) -> LedgerResult:
        with self._lock:
            _ = self._expire(self._clock())
            error = self._active_error(epoch)
            if error is not None:
                return LedgerResult(error)
            if output_at < 0:
                return LedgerResult(LedgerStatus.INVALID_TRIM)
            if len(self._spans) + len(self._trims) >= MAX_EVIDENCE_RECORDS:
                self._overflow()
                return LedgerResult(LedgerStatus.EVIDENCE_CAPACITY)
            self._trims.append(TrimBoundary(epoch, source_samples, output_at))
            return LedgerResult(LedgerStatus.APPLIED)

    def span_action(
        self, epoch: OutputEpoch, span_id: SpanId, action: SpanAction,
    ) -> LedgerResult:
        with self._lock:
            _ = self._expire(self._clock())
            span = self._spans.get(span_id)
            if span is None:
                return LedgerResult(LedgerStatus.UNKNOWN_SPAN)
            error = self._active_error(epoch)
            if error is not None:
                return LedgerResult(error)
            if span.epoch != epoch:
                return LedgerResult(LedgerStatus.STALE_EPOCH)
            target = _span_transition(span.state, action)
            if target is None:
                return LedgerResult(LedgerStatus.INVALID_TRANSITION)
            self._spans[span_id] = replace(span, state=target)
            return LedgerResult(LedgerStatus.APPLIED, span_id=span_id)

    def create_mark(self, epoch: OutputEpoch, samples: SampleRange) -> LedgerResult:
        with self._lock:
            _ = self._expire(self._clock())
            error = self._active_error(epoch)
            if error is not None:
                return LedgerResult(error)
            if not self._range_is_sent(epoch, samples):
                return LedgerResult(LedgerStatus.UNCERTAIN)
            if self._pending_marks() >= MAX_PENDING_MARKS:
                self._overflow()
                return LedgerResult(LedgerStatus.MARK_CAPACITY)
            self._prune_marks()
            self._mark_id += 1
            mark_id = MarkId(self._mark_id)
            self._marks[mark_id] = MarkEvidence(
                mark_id, epoch, samples, self._clock(), EvidenceState.GENERATED,
            )
            return LedgerResult(LedgerStatus.APPLIED, mark_id=mark_id)

    def mark_action(
        self, epoch: OutputEpoch, mark_id: MarkId,
        *, socket_send_succeeded: bool | None = None,
    ) -> LedgerResult:
        with self._lock:
            _ = self._expire(self._clock())
            mark = self._marks.get(mark_id)
            if mark is None:
                return LedgerResult(LedgerStatus.UNKNOWN_MARK)
            if mark.epoch != epoch or epoch != self._epoch:
                return LedgerResult(LedgerStatus.STALE_EPOCH)
            error = self._active_error(epoch)
            if error is not None:
                return LedgerResult(error)
            match mark.state:
                case EvidenceState.GENERATED:
                    if socket_send_succeeded is not None:
                        return LedgerResult(LedgerStatus.INVALID_TRANSITION)
                    state = EvidenceState.WRITE_ATTEMPTED
                case EvidenceState.WRITE_ATTEMPTED:
                    match socket_send_succeeded:
                        case True:
                            state = EvidenceState.SENT
                        case False:
                            state = EvidenceState.FAILED_UNSENT
                        case None:
                            return LedgerResult(LedgerStatus.INVALID_TRANSITION)
                        case unreachable:
                            assert_never(unreachable)
                case (
                    EvidenceState.ENQUEUED | EvidenceState.SENT
                    | EvidenceState.PROVIDER_ACKNOWLEDGED
                    | EvidenceState.CLEARED_DISCARDED | EvidenceState.FAILED_UNSENT
                    | EvidenceState.UNKNOWN
                ):
                    return LedgerResult(LedgerStatus.INVALID_TRANSITION)
                case unreachable:
                    assert_never(unreachable)
            self._marks[mark_id] = replace(mark, state=state)
            return LedgerResult(LedgerStatus.APPLIED, mark_id=mark_id)

    def acknowledge_mark(self, epoch: OutputEpoch, mark_id: MarkId) -> LedgerResult:
        with self._lock:
            _ = self._expire(self._clock())
            mark = self._marks.get(mark_id)
            if mark is None:
                return LedgerResult(LedgerStatus.UNKNOWN_MARK)
            if mark.epoch != epoch or epoch != self._epoch:
                return LedgerResult(LedgerStatus.STALE_EPOCH)
            if self._epoch_state is not EpochState.ACTIVE:
                return LedgerResult(LedgerStatus.INVALIDATED)
            match mark.state:
                case EvidenceState.SENT:
                    pass
                case EvidenceState.PROVIDER_ACKNOWLEDGED:
                    return LedgerResult(LedgerStatus.DUPLICATE_ACK)
                case EvidenceState.UNKNOWN:
                    match mark.uncertainty:
                        case UncertaintyReason.ACK_TIMEOUT:
                            return LedgerResult(LedgerStatus.EXPIRED_MARK)
                        case (
                            None | UncertaintyReason.CLEAR_IN_PROGRESS
                            | UncertaintyReason.EPOCH_REPLACED
                            | UncertaintyReason.LEDGER_OVERFLOW
                            | UncertaintyReason.COVERAGE_CHANGED
                        ):
                            return LedgerResult(LedgerStatus.UNCERTAIN)
                        case unreachable:
                            assert_never(unreachable)
                case EvidenceState.CLEARED_DISCARDED:
                    return LedgerResult(LedgerStatus.INVALIDATED)
                case EvidenceState.FAILED_UNSENT:
                    return LedgerResult(LedgerStatus.MARK_NOT_SENT)
                case (
                    EvidenceState.GENERATED | EvidenceState.ENQUEUED
                    | EvidenceState.WRITE_ATTEMPTED
                ):
                    return LedgerResult(LedgerStatus.MARK_NOT_SENT)
                case unreachable:
                    assert_never(unreachable)
            if not self._range_is_sent(epoch, mark.samples):
                self._marks[mark_id] = replace(
                    mark, state=EvidenceState.UNKNOWN,
                    uncertainty=UncertaintyReason.COVERAGE_CHANGED,
                )
                return LedgerResult(LedgerStatus.UNCERTAIN)
            for span_id, span in self._spans.items():
                if span.epoch == epoch and _contains(mark.samples, span.samples):
                    if span.state is EvidenceState.SENT:
                        self._spans[span_id] = replace(
                            span, state=EvidenceState.PROVIDER_ACKNOWLEDGED,
                        )
            self._marks[mark_id] = replace(mark, state=EvidenceState.PROVIDER_ACKNOWLEDGED)
            return LedgerResult(
                LedgerStatus.ACKNOWLEDGED, mark_id=mark_id,
                confirmed_ranges=self._confirmed_ranges(epoch),
            )

    def expire_marks(self) -> tuple[MarkId, ...]:
        with self._lock:
            return self._expire(self._clock())

    def clear_before_send(self, epoch: OutputEpoch) -> LedgerResult:
        with self._lock:
            _ = self._expire(self._clock())
            error = self._active_error(epoch)
            if error is not None:
                return LedgerResult(error)
            self._epoch_state = EpochState.CLEAR_PENDING
            self._clear_state = EvidenceState.WRITE_ATTEMPTED
            for span_id, span in self._spans.items():
                if span.epoch == epoch and _is_live_span(span.state):
                    self._spans[span_id] = replace(
                        span, state=EvidenceState.UNKNOWN,
                        uncertainty=UncertaintyReason.CLEAR_IN_PROGRESS,
                    )
            for mark_id, mark in self._marks.items():
                if mark.epoch == epoch and _is_pending(mark.state):
                    self._marks[mark_id] = replace(mark, state=EvidenceState.CLEARED_DISCARDED)
            return LedgerResult(LedgerStatus.APPLIED)

    def finish_clear(self, epoch: OutputEpoch, *, socket_send_succeeded: bool) -> LedgerResult:
        with self._lock:
            _ = self._expire(self._clock())
            if epoch != self._epoch:
                return LedgerResult(LedgerStatus.STALE_EPOCH)
            if self._epoch_state is not EpochState.CLEAR_PENDING:
                return LedgerResult(LedgerStatus.CLEAR_ALREADY_STARTED)
            self._epoch_state = (
                EpochState.CLEARED if socket_send_succeeded else EpochState.CLEAR_FAILED
            )
            self._clear_state = (
                EvidenceState.SENT if socket_send_succeeded else EvidenceState.FAILED_UNSENT
            )
            return LedgerResult(LedgerStatus.APPLIED)

    def activate_epoch(self, epoch: OutputEpoch) -> LedgerResult:
        with self._lock:
            _ = self._expire(self._clock())
            if epoch <= self._epoch:
                return LedgerResult(LedgerStatus.NON_MONOTONIC_EPOCH)
            if self._epoch_state is EpochState.CLEAR_PENDING:
                return LedgerResult(LedgerStatus.CLEAR_IN_PROGRESS)
            if self._epoch_state is EpochState.CLEAR_FAILED:
                return LedgerResult(LedgerStatus.CLEAR_FAILED)
            self._invalidate_epoch(self._epoch)
            self._epoch = epoch
            self._epoch_state = EpochState.ACTIVE
            self._clear_state = None
            return LedgerResult(LedgerStatus.APPLIED)

    def _active_error(self, epoch: OutputEpoch) -> LedgerStatus | None:
        if epoch != self._epoch:
            return LedgerStatus.WRONG_EPOCH
        match self._epoch_state:
            case EpochState.ACTIVE:
                return None
            case EpochState.CLEAR_PENDING:
                return LedgerStatus.CLEAR_IN_PROGRESS
            case EpochState.CLEARED:
                return LedgerStatus.CLEAR_ALREADY_STARTED
            case EpochState.CLEAR_FAILED:
                return LedgerStatus.CLEAR_FAILED
            case EpochState.UNCERTAIN:
                return LedgerStatus.EPOCH_UNCERTAIN
            case unreachable:
                assert_never(unreachable)

    def _range_is_sent(self, epoch: OutputEpoch, samples: SampleRange) -> bool:
        cursor = samples.start
        spans = sorted(
            (span for span in self._spans.values() if span.epoch == epoch),
            key=lambda span: span.samples.start,
        )
        for span in spans:
            if span.samples.end <= cursor:
                continue
            if span.samples.start != cursor or span.samples.end > samples.end:
                return False
            if span.state not in (EvidenceState.SENT, EvidenceState.PROVIDER_ACKNOWLEDGED):
                return False
            cursor = span.samples.end
            if cursor == samples.end:
                return True
        return False

    def _confirmed_ranges(self, epoch: OutputEpoch) -> tuple[SampleRange, ...]:
        ranges = sorted(
            (span.samples for span in self._spans.values()
             if span.epoch == epoch and span.state is EvidenceState.PROVIDER_ACKNOWLEDGED),
            key=lambda samples: samples.start,
        )
        merged: list[SampleRange] = []
        for samples in ranges:
            if merged and merged[-1].end == samples.start:
                merged[-1] = SampleRange(merged[-1].start, samples.end)
            else:
                merged.append(samples)
        return tuple(merged)

    def _expire(self, now: MonotonicNs) -> tuple[MarkId, ...]:
        expired: list[MarkId] = []
        for mark_id, mark in self._marks.items():
            if _is_pending(mark.state) and now - mark.created_at >= ACK_EXPIRY_NS:
                self._marks[mark_id] = replace(
                    mark, state=EvidenceState.UNKNOWN,
                    uncertainty=UncertaintyReason.ACK_TIMEOUT,
                )
                expired.append(mark_id)
        return tuple(expired)

    def _pending_marks(self) -> int:
        return sum(_is_pending(mark.state) for mark in self._marks.values())

    def _prune_marks(self) -> None:
        while len(self._marks) >= MAX_RETAINED_MARKS:
            oldest = next(
                mark_id for mark_id, mark in self._marks.items() if not _is_pending(mark.state)
            )
            del self._marks[oldest]

    def _overlaps(self, epoch: OutputEpoch, samples: SampleRange) -> bool:
        return any(
            span.epoch == epoch and span.samples.start < samples.end
            and samples.start < span.samples.end for span in self._spans.values()
        )

    def _overflow(self) -> None:
        self._epoch_state = EpochState.UNCERTAIN
        for span_id, span in self._spans.items():
            if _is_live_span(span.state):
                self._spans[span_id] = replace(
                    span, state=EvidenceState.UNKNOWN,
                    uncertainty=UncertaintyReason.LEDGER_OVERFLOW,
                )
        for mark_id, mark in self._marks.items():
            if _is_pending(mark.state):
                self._marks[mark_id] = replace(
                    mark, state=EvidenceState.UNKNOWN,
                    uncertainty=UncertaintyReason.LEDGER_OVERFLOW,
                )

    def _invalidate_epoch(self, epoch: OutputEpoch) -> None:
        for span_id, span in self._spans.items():
            if span.epoch == epoch and _is_live_span(span.state):
                self._spans[span_id] = replace(
                    span, state=EvidenceState.UNKNOWN,
                    uncertainty=UncertaintyReason.EPOCH_REPLACED,
                )
        for mark_id, mark in self._marks.items():
            if mark.epoch == epoch and _is_pending(mark.state):
                self._marks[mark_id] = replace(
                    mark, state=EvidenceState.UNKNOWN,
                    uncertainty=UncertaintyReason.EPOCH_REPLACED,
                )


def _span_transition(state: EvidenceState, action: SpanAction) -> EvidenceState | None:
    match (state, action):
        case (EvidenceState.GENERATED, SpanAction.ENQUEUE):
            return EvidenceState.ENQUEUED
        case (EvidenceState.GENERATED, SpanAction.DISCARD):
            return EvidenceState.CLEARED_DISCARDED
        case (EvidenceState.ENQUEUED, SpanAction.BEGIN_WRITE):
            return EvidenceState.WRITE_ATTEMPTED
        case (EvidenceState.ENQUEUED, SpanAction.DISCARD):
            return EvidenceState.CLEARED_DISCARDED
        case (EvidenceState.WRITE_ATTEMPTED, SpanAction.SOCKET_SEND_SUCCEEDED):
            return EvidenceState.SENT
        case (EvidenceState.WRITE_ATTEMPTED, SpanAction.SOCKET_SEND_FAILED):
            return EvidenceState.FAILED_UNSENT
        case (
            (
                EvidenceState.GENERATED | EvidenceState.ENQUEUED
                | EvidenceState.WRITE_ATTEMPTED | EvidenceState.SENT
                | EvidenceState.PROVIDER_ACKNOWLEDGED | EvidenceState.CLEARED_DISCARDED
                | EvidenceState.FAILED_UNSENT | EvidenceState.UNKNOWN
            ),
            (
                SpanAction.ENQUEUE | SpanAction.BEGIN_WRITE
                | SpanAction.SOCKET_SEND_SUCCEEDED | SpanAction.SOCKET_SEND_FAILED
                | SpanAction.DISCARD
            ),
        ):
            return None
        case unreachable:
            assert_never(unreachable)


def _is_live_span(state: EvidenceState) -> bool:
    match state:
        case (
            EvidenceState.GENERATED | EvidenceState.ENQUEUED
            | EvidenceState.WRITE_ATTEMPTED | EvidenceState.SENT
        ):
            return True
        case (
            EvidenceState.PROVIDER_ACKNOWLEDGED | EvidenceState.CLEARED_DISCARDED
            | EvidenceState.FAILED_UNSENT | EvidenceState.UNKNOWN
        ):
            return False
        case unreachable:
            assert_never(unreachable)


def _is_pending(state: EvidenceState) -> bool:
    match state:
        case EvidenceState.GENERATED | EvidenceState.WRITE_ATTEMPTED | EvidenceState.SENT:
            return True
        case (
            EvidenceState.ENQUEUED | EvidenceState.PROVIDER_ACKNOWLEDGED
            | EvidenceState.CLEARED_DISCARDED | EvidenceState.FAILED_UNSENT
            | EvidenceState.UNKNOWN
        ):
            return False
        case unreachable:
            assert_never(unreachable)


def _contains(outer: SampleRange, inner: SampleRange) -> bool:
    return outer.start <= inner.start and inner.end <= outer.end

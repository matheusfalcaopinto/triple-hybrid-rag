from __future__ import annotations

from dataclasses import dataclass

from voice_agent.transports.playback_ledger import (
    ACK_EXPIRY_NS,
    MAX_PENDING_MARKS,
    EpochState,
    EvidenceState,
    LedgerStatus,
    MarkId,
    MonotonicNs,
    OutputEpoch,
    PlaybackEvidenceLedger,
    SampleIndex,
    SampleRange,
    SpanAction,
    SpanId,
    SpanKind,
    UncertaintyReason,
)


@dataclass
class FakeClock:
    value: MonotonicNs = MonotonicNs(1_000)

    def __call__(self) -> MonotonicNs:
        return self.value


def _samples(start: int, end: int) -> SampleRange:
    return SampleRange(SampleIndex(start), SampleIndex(end))


def _send(
    ledger: PlaybackEvidenceLedger,
    epoch: OutputEpoch,
    samples: SampleRange,
) -> SpanId:
    generated = ledger.record_generated(epoch, samples, SpanKind.CONTENT)
    assert generated.span_id is not None
    span_id = generated.span_id
    assert ledger.span_action(epoch, span_id, SpanAction.ENQUEUE).status is LedgerStatus.APPLIED
    assert ledger.span_action(epoch, span_id, SpanAction.BEGIN_WRITE).status is LedgerStatus.APPLIED
    assert ledger.span_action(
        epoch, span_id, SpanAction.SOCKET_SEND_SUCCEEDED,
    ).status is LedgerStatus.APPLIED
    return span_id


def _send_mark(
    ledger: PlaybackEvidenceLedger,
    epoch: OutputEpoch,
    covered_samples: SampleRange,
) -> MarkId:
    result = ledger.create_mark(epoch, covered_samples)
    assert result.mark_id is not None
    mark_id = result.mark_id
    assert ledger.mark_action(epoch, mark_id).status is LedgerStatus.APPLIED
    assert ledger.mark_action(
        epoch, mark_id, socket_send_succeeded=True,
    ).status is LedgerStatus.APPLIED
    return mark_id


def test_contiguous_sent_spans_are_acknowledged_once() -> None:
    epoch = OutputEpoch(4)
    ledger = PlaybackEvidenceLedger(epoch, clock=FakeClock())
    _send(ledger, epoch, _samples(0, 5))
    padding = ledger.record_generated(epoch, _samples(5, 8), SpanKind.PADDING)
    assert padding.span_id is not None
    assert ledger.span_action(epoch, padding.span_id, SpanAction.ENQUEUE).status is (
        LedgerStatus.APPLIED
    )
    assert ledger.span_action(epoch, padding.span_id, SpanAction.BEGIN_WRITE).status is (
        LedgerStatus.APPLIED
    )
    assert ledger.span_action(epoch, padding.span_id, SpanAction.SOCKET_SEND_SUCCEEDED).status is (
        LedgerStatus.APPLIED
    )
    created = ledger.create_mark(epoch, _samples(0, 8))
    assert created.mark_id is not None
    mark_id = created.mark_id
    assert ledger.acknowledge_mark(epoch, mark_id).status is LedgerStatus.MARK_NOT_SENT
    assert ledger.mark_action(epoch, mark_id).status is LedgerStatus.APPLIED
    assert ledger.mark_action(
        epoch, mark_id, socket_send_succeeded=True,
    ).status is LedgerStatus.APPLIED

    ack = ledger.acknowledge_mark(epoch, mark_id)
    snapshot = ledger.snapshot()

    assert ack.status is LedgerStatus.ACKNOWLEDGED
    assert ack.confirmed_ranges == (_samples(0, 8),)
    assert [span.state for span in snapshot.spans] == [
        EvidenceState.PROVIDER_ACKNOWLEDGED,
        EvidenceState.PROVIDER_ACKNOWLEDGED,
    ]
    assert snapshot.spans[1].kind is SpanKind.PADDING
    assert snapshot.marks[0].state is EvidenceState.PROVIDER_ACKNOWLEDGED
    assert ledger.acknowledge_mark(epoch, mark_id).status is (
        LedgerStatus.DUPLICATE_ACK
    )
    assert not hasattr(snapshot, "audible")


def test_clear_timeout_duplicate_old_epoch_and_gap_remain_uncertain() -> None:
    clock = FakeClock()
    epoch = OutputEpoch(1)
    ledger = PlaybackEvidenceLedger(epoch, clock=clock)
    _send(ledger, epoch, _samples(0, 4))
    clear_mark = _send_mark(ledger, epoch, _samples(0, 4))

    assert ledger.clear_before_send(epoch).status is LedgerStatus.APPLIED
    assert ledger.acknowledge_mark(epoch, clear_mark).status is (
        LedgerStatus.INVALIDATED
    )
    assert ledger.finish_clear(epoch, socket_send_succeeded=True).status is LedgerStatus.APPLIED
    assert ledger.activate_epoch(OutputEpoch(2)).status is LedgerStatus.APPLIED

    assert ledger.acknowledge_mark(epoch, clear_mark).status is LedgerStatus.STALE_EPOCH
    _send(ledger, OutputEpoch(2), _samples(0, 4))
    timeout_mark = _send_mark(ledger, OutputEpoch(2), _samples(0, 4))
    clock.value = MonotonicNs(clock.value + ACK_EXPIRY_NS)
    assert ledger.expire_marks() == (timeout_mark,)
    assert ledger.acknowledge_mark(
        OutputEpoch(2), timeout_mark,
    ).status is LedgerStatus.EXPIRED_MARK

    duplicate_mark = _send_mark(ledger, OutputEpoch(2), _samples(0, 4))
    assert ledger.acknowledge_mark(
        OutputEpoch(2), duplicate_mark,
    ).status is LedgerStatus.ACKNOWLEDGED
    assert ledger.acknowledge_mark(
        OutputEpoch(2), duplicate_mark,
    ).status is LedgerStatus.DUPLICATE_ACK
    assert ledger.acknowledge_mark(
        OutputEpoch(1), duplicate_mark,
    ).status is LedgerStatus.STALE_EPOCH
    assert ledger.acknowledge_mark(OutputEpoch(2), MarkId(9999)).status is (
        LedgerStatus.UNKNOWN_MARK
    )

    _send(ledger, OutputEpoch(2), _samples(6, 10))
    gap_mark = ledger.create_mark(OutputEpoch(2), _samples(0, 10))
    snapshot = ledger.snapshot()

    assert gap_mark.status is LedgerStatus.UNCERTAIN
    assert snapshot.spans[-1].state is EvidenceState.SENT
    assert snapshot.epoch_state is EpochState.ACTIVE
    assert all(
        span.state is not EvidenceState.PROVIDER_ACKNOWLEDGED for span in snapshot.spans[2:]
    )
    assert snapshot.marks[0].state is EvidenceState.CLEARED_DISCARDED
    assert snapshot.spans[0].state is EvidenceState.UNKNOWN
    assert snapshot.spans[0].uncertainty is UncertaintyReason.CLEAR_IN_PROGRESS


def test_failed_send_and_trim_boundary_never_become_sent_or_confirmed() -> None:
    epoch = OutputEpoch(8)
    ledger = PlaybackEvidenceLedger(epoch, clock=FakeClock())
    assert ledger.record_trim_boundary(epoch, _samples(0, 2), SampleIndex(0)).status is (
        LedgerStatus.APPLIED
    )
    generated = ledger.record_generated(epoch, _samples(0, 4), SpanKind.CONTENT)
    assert generated.span_id is not None
    assert ledger.span_action(
        epoch, generated.span_id, SpanAction.ENQUEUE,
    ).status is LedgerStatus.APPLIED
    assert ledger.span_action(
        epoch, generated.span_id, SpanAction.BEGIN_WRITE,
    ).status is LedgerStatus.APPLIED
    assert ledger.create_mark(epoch, _samples(0, 4)).status is LedgerStatus.UNCERTAIN
    assert ledger.span_action(
        epoch, generated.span_id, SpanAction.SOCKET_SEND_FAILED,
    ).status is LedgerStatus.APPLIED
    snapshot = ledger.snapshot()

    assert snapshot.spans[0].state is EvidenceState.FAILED_UNSENT
    assert snapshot.trim_boundaries[0].source_samples == _samples(0, 2)
    assert ledger.create_mark(epoch, _samples(0, 4)).status is LedgerStatus.UNCERTAIN


def test_pending_mark_overflow_invalidates_without_dropping_evidence() -> None:
    epoch = OutputEpoch(9)
    ledger = PlaybackEvidenceLedger(epoch, clock=FakeClock())
    _send(ledger, epoch, _samples(0, 1))
    mark_ids: list[MarkId] = []
    for _ in range(MAX_PENDING_MARKS):
        mark_ids.append(_send_mark(ledger, epoch, _samples(0, 1)))

    overflow = ledger.create_mark(epoch, _samples(0, 1))
    snapshot = ledger.snapshot()

    assert overflow.status is LedgerStatus.MARK_CAPACITY
    assert snapshot.epoch_state is EpochState.UNCERTAIN
    assert len(snapshot.marks) == MAX_PENDING_MARKS
    assert all(mark.state is EvidenceState.UNKNOWN for mark in snapshot.marks)
    assert all(mark.uncertainty is UncertaintyReason.LEDGER_OVERFLOW for mark in snapshot.marks)
    assert snapshot.spans[0].state is EvidenceState.UNKNOWN
    assert ledger.acknowledge_mark(epoch, mark_ids[0]).status is LedgerStatus.INVALIDATED


def test_discarded_unsent_span_stays_distinct_from_failed_send() -> None:
    epoch = OutputEpoch(10)
    ledger = PlaybackEvidenceLedger(epoch, clock=FakeClock())
    generated = ledger.record_generated(epoch, _samples(0, 3), SpanKind.CONTENT)
    assert generated.span_id is not None

    discarded = ledger.span_action(epoch, generated.span_id, SpanAction.DISCARD)

    assert discarded.status is LedgerStatus.APPLIED
    assert ledger.snapshot().spans[0].state is EvidenceState.CLEARED_DISCARDED


def test_failed_clear_preserves_uncertainty_and_blocks_new_output_epoch() -> None:
    epoch = OutputEpoch(11)
    ledger = PlaybackEvidenceLedger(epoch, clock=FakeClock())
    _send(ledger, epoch, _samples(0, 3))

    assert ledger.clear_before_send(epoch).status is LedgerStatus.APPLIED
    assert ledger.finish_clear(epoch, socket_send_succeeded=False).status is LedgerStatus.APPLIED
    snapshot = ledger.snapshot()

    assert snapshot.epoch_state is EpochState.CLEAR_FAILED
    assert snapshot.clear_state is EvidenceState.FAILED_UNSENT
    assert snapshot.spans[0].state is EvidenceState.UNKNOWN
    assert ledger.activate_epoch(OutputEpoch(12)).status is LedgerStatus.CLEAR_FAILED

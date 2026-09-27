from __future__ import annotations

from dataclasses import replace

from tests.response_unit_test_support import (
    make_owner,
    ready_tracker,
    sample_range,
    sent_mark,
    source_range,
    trimmed_span,
    written_mark,
)
from voice_agent.processors.response_units import (
    DEFAULT_RESPONSE_UNIT_CONFIG,
    CheckpointReason,
    PresentationTimeNs,
    PresentationTimeRange,
    ResponseUnitIndex,
    ResponseUnitTracker,
    SampleRateHz,
    UnitAlignment,
)
from voice_agent.processors.runtime_frames import MonotonicNs
from voice_agent.transports.playback_ledger import (
    ACK_EXPIRY_NS,
    LedgerStatus,
    PlaybackEvidenceLedger,
)


def test_scanner_preserves_unicode_values_emails_abbreviations_and_text() -> None:
    owner = make_owner()
    tracker = ResponseUnitTracker(owner)
    fragments = (
        "Dra. Joana recebeu R$ 1.234,56 no e-mail ",
        "joana.silva@example.com; depois respondeu 3,14!",
    )
    forwarded = "".join(tracker.observe_text(fragment) for fragment in fragments)
    units = tracker.finish_text()

    assert forwarded == "".join(fragments)
    assert tracker.response_text == forwarded
    assert "".join(unit.text for unit in units) == forwarded
    assert [unit.text for unit in units] == [
        "Dra. Joana recebeu R$ 1.234,56 no e-mail joana.silva@example.com; ",
        "depois respondeu 3,14!",
    ]
    assert [unit.index for unit in units] == [ResponseUnitIndex(0), ResponseUnitIndex(1)]


def test_incomplete_content_coverage_does_not_advance_cursor() -> None:
    owner = make_owner()
    tracker = ready_tracker(owner)
    ledger = PlaybackEvidenceLedger(owner.output_lease.output_epoch)
    _ = sent_mark(ledger, owner.output_lease.output_epoch, sample_range(0, 8))

    result = tracker.checkpoint(ledger.snapshot(), current_owner=owner)

    assert result.confirmed_through is None
    assert result.reason is CheckpointReason.CONTENT_COVERAGE_INCOMPLETE


def test_clear_invalidates_pending_mark_before_it_can_confirm_a_unit() -> None:
    owner = make_owner()
    tracker = ready_tracker(owner)
    ledger = PlaybackEvidenceLedger(owner.output_lease.output_epoch)
    _ = written_mark(ledger, owner.output_lease.output_epoch, sample_range(0, 9))
    assert ledger.clear_before_send(owner.output_lease.output_epoch).status is LedgerStatus.APPLIED

    result = tracker.checkpoint(ledger.snapshot(), current_owner=owner)

    assert result.confirmed_through is None
    assert result.reason is CheckpointReason.MARK_INVALIDATED


def test_unacknowledged_mark_does_not_confirm_a_unit() -> None:
    owner = make_owner()
    tracker = ready_tracker(owner)
    ledger = PlaybackEvidenceLedger(owner.output_lease.output_epoch)
    _ = written_mark(ledger, owner.output_lease.output_epoch, sample_range(0, 9))

    result = tracker.checkpoint(ledger.snapshot(), current_owner=owner)

    assert result.confirmed_through is None
    assert result.reason is CheckpointReason.MARK_PENDING


def test_expired_mark_does_not_confirm_a_unit() -> None:
    owner = make_owner()
    tracker = ready_tracker(owner)
    now = [MonotonicNs(100)]
    ledger = PlaybackEvidenceLedger(owner.output_lease.output_epoch, clock=lambda: now[0])
    _ = written_mark(ledger, owner.output_lease.output_epoch, sample_range(0, 9))
    now[0] = MonotonicNs(now[0] + ACK_EXPIRY_NS)
    assert ledger.expire_marks()

    result = tracker.checkpoint(ledger.snapshot(), current_owner=owner)

    assert result.confirmed_through is None
    assert result.reason is CheckpointReason.MARK_UNAVAILABLE


def test_stale_generation_cannot_reuse_an_acknowledged_mark() -> None:
    owner = make_owner()
    tracker = ready_tracker(owner)
    ledger = PlaybackEvidenceLedger(owner.output_lease.output_epoch)
    _ = sent_mark(ledger, owner.output_lease.output_epoch, sample_range(0, 9))

    result = tracker.checkpoint(ledger.snapshot(), current_owner=make_owner(generation=4))

    assert result.confirmed_through is None
    assert result.reason is CheckpointReason.STALE_OWNER


def test_regressive_presentation_time_invalidates_alignment_and_cursor() -> None:
    owner = make_owner()
    tracker = ResponseUnitTracker(owner)
    _ = tracker.observe_text("Primeiro. Segundo.")
    _ = tracker.finish_text()
    assert tracker.observe_trimmed_span(trimmed_span(owner, 0, 18))
    assert tracker.observe_alignment(UnitAlignment(
        owner, ResponseUnitIndex(0), "Primeiro. ", source_range(0, 10),
        PresentationTimeRange(PresentationTimeNs(20), PresentationTimeNs(30)),
        SampleRateHz(8000),
    ))
    assert not tracker.observe_alignment(UnitAlignment(
        owner, ResponseUnitIndex(1), "Segundo.", source_range(10, 18),
        PresentationTimeRange(PresentationTimeNs(25), PresentationTimeNs(35)),
        SampleRateHz(8000),
    ))
    ledger = PlaybackEvidenceLedger(owner.output_lease.output_epoch)
    _ = sent_mark(ledger, owner.output_lease.output_epoch, sample_range(0, 18))

    result = tracker.checkpoint(ledger.snapshot(), current_owner=owner)

    assert result.confirmed_through is None
    assert result.reason is CheckpointReason.STALE_PRESENTATION_TIME


def test_divergent_text_alignment_disables_checkpoint() -> None:
    owner = make_owner()
    tracker = ready_tracker(owner)
    alignment = UnitAlignment(
        owner, ResponseUnitIndex(0), "Resposta divergente.", source_range(0, 9),
        PresentationTimeRange(PresentationTimeNs(1), PresentationTimeNs(2)),
        SampleRateHz(8000),
    )
    assert not tracker.observe_alignment(alignment)
    ledger = PlaybackEvidenceLedger(owner.output_lease.output_epoch)
    _ = sent_mark(ledger, owner.output_lease.output_epoch, sample_range(0, 9))

    result = tracker.checkpoint(ledger.snapshot(), current_owner=owner)

    assert result.confirmed_through is None
    assert result.reason is CheckpointReason.TEXT_DIVERGED


def test_retention_character_and_unit_boundaries_fail_closed() -> None:
    owner = make_owner()
    character_config = replace(DEFAULT_RESPONSE_UNIT_CONFIG, max_characters=3)
    at_limit = ResponseUnitTracker(owner, character_config)
    assert at_limit.observe_text("Oi!") == "Oi!"
    assert len(at_limit.finish_text()) == 1
    assert at_limit.response_text == "Oi!"

    over_limit = ResponseUnitTracker(owner, character_config)
    assert over_limit.observe_text("Olá!") == "Olá!"
    ledger = PlaybackEvidenceLedger(owner.output_lease.output_epoch)
    overflow = over_limit.checkpoint(ledger.snapshot(), current_owner=owner)
    assert overflow.confirmed_through is None
    assert overflow.reason is CheckpointReason.RETENTION_OVERFLOW

    unit_config = replace(DEFAULT_RESPONSE_UNIT_CONFIG, max_units=1)
    too_many = ResponseUnitTracker(owner, unit_config)
    assert too_many.observe_text("A! B!") == "A! B!"
    _ = too_many.finish_text()
    result = too_many.checkpoint(ledger.snapshot(), current_owner=owner)
    assert result.confirmed_through is None
    assert result.reason is CheckpointReason.RETENTION_OVERFLOW


def test_trim_span_retention_overflow_keeps_the_stream_unavailable() -> None:
    owner = make_owner()
    config = replace(DEFAULT_RESPONSE_UNIT_CONFIG, max_trimmed_spans=1)
    tracker = ResponseUnitTracker(owner, config)
    assert tracker.observe_text("Oi!") == "Oi!"
    _ = tracker.finish_text()
    assert tracker.observe_trimmed_span(trimmed_span(owner, 0, 3))
    assert not tracker.observe_trimmed_span(
        trimmed_span(owner, 3, 4),
    )

    result = tracker.checkpoint(
        PlaybackEvidenceLedger(owner.output_lease.output_epoch).snapshot(),
        current_owner=owner,
    )

    assert result.confirmed_through is None
    assert result.reason is CheckpointReason.RETENTION_OVERFLOW

from __future__ import annotations

from dataclasses import replace
from enum import StrEnum
from typing import assert_never

import pytest
from pipecat.frames.frames import TTSAudioRawFrame, TTSStartedFrame

from tests.response_unit_test_support import (
    make_owner,
    metadata_integer,
    pcm,
    run_trim,
    sample_range,
    sent_mark,
    source_range,
    trimmed_span,
)
from voice_agent.processors.response_units import (
    DEFAULT_RESPONSE_UNIT_CONFIG,
    CheckpointReason,
    PresentationTimeNs,
    PresentationTimeRange,
    ResponseUnitIndex,
    ResponseUnitTracker,
    SampleRateHz,
    TrimmedAudioSpan,
    UnitAlignment,
    WordStartObservation,
)
from voice_agent.processors.runtime_frames import SampleIndex
from voice_agent.processors.tts_leading_silence import TTSLeadingSilenceProcessor
from voice_agent.transports.playback_ledger import PlaybackEvidenceLedger


class _FailureCase(StrEnum):
    MISSING_ALIGNMENT = "missing_alignment"
    WORD_START_ONLY = "word_start_only"
    RETENTION_OVERFLOW = "retention_overflow"


@pytest.mark.asyncio
async def test_text_unit_maps_to_confirmed_post_trim_span(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = make_owner()
    processor = TTSLeadingSilenceProcessor(preroll_ms=0, enable_direct_mode=True)
    silent = TTSAudioRawFrame(pcm((0, 0)), 8000, 1, context_id="tts-reused")
    silent.metadata["output_epoch"] = int(owner.output_lease.output_epoch)
    voiced = TTSAudioRawFrame(pcm((20, 21, 22, 23, 24, 25)), 8000, 1, context_id="tts-reused")
    voiced.metadata["output_epoch"] = int(owner.output_lease.output_epoch)
    [trimmed] = await run_trim(
        processor,
        (TTSStartedFrame(context_id="tts-reused"), silent, voiced),
        monkeypatch,
    )
    assert trimmed.audio == pcm((20, 21, 22, 23, 24, 25))
    assert trimmed.metadata["tts_trim_removed_samples"] == 2
    source_samples = source_range(
        metadata_integer(trimmed, "tts_source_sample_start"),
        metadata_integer(trimmed, "tts_source_sample_end"),
    )
    post_trim_samples = sample_range(
        metadata_integer(trimmed, "tts_output_sample_start"),
        metadata_integer(trimmed, "tts_output_sample_end"),
    )

    tracker = ResponseUnitTracker(owner)
    assert tracker.observe_text("Olá, Ana!") == "Olá, Ana!"
    _ = tracker.finish_text()
    assert tracker.response_text == "Olá, Ana!"
    assert tracker.observe_trimmed_span(TrimmedAudioSpan(
        owner=owner,
        source_samples=source_samples,
        post_trim_samples=post_trim_samples,
        sample_rate_hz=SampleRateHz(trimmed.sample_rate),
    ))
    assert tracker.observe_alignment(UnitAlignment(
        owner=owner,
        unit_index=ResponseUnitIndex(0),
        text="Olá, Ana!",
        source_samples=source_range(2, 6),
        pts=PresentationTimeRange(
            PresentationTimeNs(1_000_000_000), PresentationTimeNs(1_500_000_000),
        ),
        sample_rate_hz=SampleRateHz(8000),
    ))

    ledger = PlaybackEvidenceLedger(owner.output_lease.output_epoch)
    mark_id = sent_mark(ledger, owner.output_lease.output_epoch, sample_range(0, 6))
    checkpoint = tracker.checkpoint(ledger.snapshot(), current_owner=owner)

    assert checkpoint.confirmed_through == ResponseUnitIndex(0)
    assert checkpoint.sample_end == SampleIndex(4)
    assert checkpoint.mark_ids == (mark_id,)
    assert checkpoint.reason is None

@pytest.mark.parametrize("case", tuple(_FailureCase))
def test_missing_alignment_last_word_start_and_retention_limit_do_not_invent_cursor(
    case: _FailureCase,
) -> None:
    owner = make_owner()
    tracker = ResponseUnitTracker(owner)
    ledger = PlaybackEvidenceLedger(owner.output_lease.output_epoch)

    match case:
        case _FailureCase.MISSING_ALIGNMENT:
            _ = tracker.observe_text("Oi!")
            _ = tracker.finish_text()
            assert tracker.observe_trimmed_span(trimmed_span(owner, 0, 3))
            reason = CheckpointReason.ALIGNMENT_MISSING
        case _FailureCase.WORD_START_ONLY:
            _ = tracker.observe_text("Oi!")
            _ = tracker.finish_text()
            assert tracker.observe_trimmed_span(trimmed_span(owner, 0, 3))
            assert tracker.observe_word_start(WordStartObservation(
                owner, ResponseUnitIndex(0), "Oi!", PresentationTimeNs(100),
            ))
            reason = CheckpointReason.WORD_END_UNAVAILABLE
        case _FailureCase.RETENTION_OVERFLOW:
            tracker = ResponseUnitTracker(
                owner, replace(DEFAULT_RESPONSE_UNIT_CONFIG, max_characters=2),
            )
            fragments = ("Olá!", " Tudo bem?")
            forwarded = "".join(tracker.observe_text(fragment) for fragment in fragments)
            assert forwarded == "".join(fragments)
            _ = tracker.finish_text()
            reason = CheckpointReason.RETENTION_OVERFLOW
        case unreachable:
            assert_never(unreachable)

    result = tracker.checkpoint(ledger.snapshot(), current_owner=owner)

    assert result.confirmed_through is None
    assert result.reason is reason

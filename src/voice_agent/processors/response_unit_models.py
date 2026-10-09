from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Final, NewType, override

from voice_agent.processors.call_continuation import OutputLease
from voice_agent.processors.response_unit_text import ResponseUnitIndex
from voice_agent.processors.runtime_frames import SampleIndex
from voice_agent.transports.playback_ledger import MarkId, SampleRange

ResponseId = NewType("ResponseId", str)
SourceSampleIndex = NewType("SourceSampleIndex", int)
SampleRateHz = NewType("SampleRateHz", int)
PresentationTimeNs = NewType("PresentationTimeNs", int)


@dataclass(frozen=True, slots=True)
class ResponseUnitConfig:
    max_characters: int = 16_384
    max_units: int = 128
    max_unit_characters: int = 240
    max_trimmed_spans: int = 512
    playback_sample_rate_hz: SampleRateHz = SampleRateHz(8000)

    def __post_init__(self) -> None:
        if min(
            self.max_characters, self.max_units, self.max_unit_characters,
            self.max_trimmed_spans, self.playback_sample_rate_hz,
        ) <= 0:
            raise InvalidResponseUnitConfig()


@dataclass(frozen=True, slots=True)
class InvalidResponseUnitConfig(Exception):
    @override
    def __str__(self) -> str:
        return "response-unit limits and sample rate must be positive"


DEFAULT_RESPONSE_UNIT_CONFIG: Final = ResponseUnitConfig()


@dataclass(frozen=True, slots=True)
class ResponseOwner:
    speech_id: ResponseId
    output_lease: OutputLease


@dataclass(frozen=True, slots=True)
class SourceSampleRange:
    """Half-open TTS source-sample interval before leading-silence trim."""

    start: SourceSampleIndex
    end: SourceSampleIndex


@dataclass(frozen=True, slots=True)
class PresentationTimeRange:
    """Half-open interval in Pipecat PTS nanoseconds, not local monotonic time."""

    start_ns: PresentationTimeNs
    end_ns: PresentationTimeNs


@dataclass(frozen=True, slots=True)
class TrimmedAudioSpan:
    """Map one source interval to post-trim output samples at the same sample rate."""

    owner: ResponseOwner
    source_samples: SourceSampleRange
    post_trim_samples: SampleRange
    sample_rate_hz: SampleRateHz


@dataclass(frozen=True, slots=True)
class UnitAlignment:
    """Exact text/source-sample alignment with separate PTS provenance."""

    owner: ResponseOwner
    unit_index: ResponseUnitIndex
    text: str
    source_samples: SourceSampleRange
    pts: PresentationTimeRange
    sample_rate_hz: SampleRateHz


@dataclass(frozen=True, slots=True)
class WordStartObservation:
    owner: ResponseOwner
    unit_index: ResponseUnitIndex
    text: str
    pts_ns: PresentationTimeNs


class CheckpointReason(StrEnum):
    NO_COMPLETE_UNIT = "no_complete_unit"
    UNIT_NOT_REPEATABLE = "unit_not_repeatable"
    ALIGNMENT_MISSING = "alignment_missing"
    WORD_END_UNAVAILABLE = "word_end_unavailable"
    TEXT_DIVERGED = "text_diverged"
    STALE_OWNER = "stale_owner"
    STALE_PRESENTATION_TIME = "stale_presentation_time"
    INVALID_ALIGNMENT = "invalid_alignment"
    SAMPLE_RATE_MISMATCH = "sample_rate_mismatch"
    TRIM_MAPPING_INCOMPLETE = "trim_mapping_incomplete"
    RETENTION_OVERFLOW = "retention_overflow"
    LEDGER_EPOCH_MISMATCH = "ledger_epoch_mismatch"
    LEDGER_UNCERTAIN = "ledger_uncertain"
    LEDGER_INACTIVE = "ledger_inactive"
    MARK_INVALIDATED = "mark_invalidated"
    MARK_MISSING = "mark_missing"
    MARK_UNAVAILABLE = "mark_unavailable"
    MARK_PENDING = "mark_pending"
    CONTENT_COVERAGE_INCOMPLETE = "content_coverage_incomplete"


@dataclass(frozen=True, slots=True)
class ResponseCheckpoint:
    owner: ResponseOwner
    confirmed_through: ResponseUnitIndex | None
    sample_end: SampleIndex | None
    mark_ids: tuple[MarkId, ...]
    reason: CheckpointReason | None

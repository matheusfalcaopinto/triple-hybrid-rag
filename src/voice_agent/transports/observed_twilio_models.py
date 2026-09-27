from __future__ import annotations

from dataclasses import dataclass

from voice_agent.processors.runtime_frames import OutputEpoch
from voice_agent.transports.playback_ledger import SampleRange, SpanId


@dataclass(frozen=True, slots=True)
class TrackedOutputSpan:
    epoch: OutputEpoch
    span_id: SpanId
    samples: SampleRange

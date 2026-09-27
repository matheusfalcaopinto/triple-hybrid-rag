"""Bounded mapping from pre-buffered output spans to Twilio send evidence."""

from __future__ import annotations

from collections import deque
from collections.abc import Awaitable, Callable
from fractions import Fraction
from typing import Final, Protocol, final

import anyio
from anyio.abc import Lock
from pipecat.frames.frames import Frame, OutputAudioRawFrame

from voice_agent.processors.runtime_frames import OutputEpoch, SampleIndex
from voice_agent.transports.playback_ledger import (
    LedgerResult,
    LedgerStatus,
    MarkId,
    PlaybackEvidenceLedger,
    SampleRange,
    SpanAction,
    SpanKind,
)
from voice_agent.transports.validated_twilio_serializer import PlaybackMarkReference

from .idle_output_protocol import IdleOutputDrainHandler
from .observed_twilio_models import TrackedOutputSpan

TWILIO_SAMPLE_RATE: Final = 8000
MARK_INTERVAL_SAMPLES: Final = 3200
MAX_MARK_REFERENCES: Final = 256


class TwilioEpochTransitionHandler(IdleOutputDrainHandler, Protocol):
    @property
    def has_active_idle_output(self) -> bool: ...

    def bind_clear_sender(self, sender: Callable[[], Awaitable[None]] | None) -> None: ...

    async def finish_epoch_clear(self) -> None: ...

    def consume_native_interruption_suppression(self) -> bool: ...

    def observe_output_frame(self, frame: Frame, samples: SampleRange | None) -> None: ...


@final
class TwilioPlaybackObserver:
    """Mutable per-call bridge from media spans to actual socket write outcomes."""

    def __init__(self, ledger: PlaybackEvidenceLedger, epoch: OutputEpoch, stream_sid: str) -> None:
        self.ledger: PlaybackEvidenceLedger = ledger
        self.epoch: OutputEpoch = epoch
        self.stream_sid: str = stream_sid
        self.write_lock: Lock = anyio.Lock()
        self._spans: deque[TrackedOutputSpan] = deque()
        self._marks: dict[str, PlaybackMarkReference] = {}
        self._mark_writes: set[MarkId] = set()
        self._cursor: int = 0
        self._sent_end: int = 0
        self._marked_end: int = 0
        self._packet_samples: int = 0
        self._partial_chunk: int = 0
        self._sample_remainder: Fraction = Fraction(0)
        self._next_periodic_mark: int = MARK_INTERVAL_SAMPLES
        self._periodic_mark_due: bool = False
        self._coverage_valid: bool = True
        self._write_authority: bool = ledger.snapshot().epoch == epoch
        self._epoch_transition: TwilioEpochTransitionHandler | None = None
        self.clear_attempts: int = 0
        self.last_error: str | None = None

    def bind_epoch_transition(self, handler: TwilioEpochTransitionHandler | None) -> None:
        self._epoch_transition = handler

    @property
    def epoch_transition(self) -> TwilioEpochTransitionHandler | None:
        return self._epoch_transition

    def configure_output(self, audio_chunk_size: int, sample_rate: int) -> None:
        if sample_rate != TWILIO_SAMPLE_RATE or audio_chunk_size % 2:
            self._coverage_valid = False
            return
        self._packet_samples = audio_chunk_size // 2

    def track_audio(self, frame: OutputAudioRawFrame, epoch: OutputEpoch) -> SampleRange | None:
        if (
            epoch != self.epoch or self.ledger.snapshot().epoch != epoch
            or not self._coverage_valid or not self._write_authority
        ):
            self.reject_output()
            return None
        if (
            frame.num_channels != 1 or frame.sample_rate <= 0 or self._packet_samples <= 0
        ):
            self._coverage_valid = False
            return None
        sample_start = SampleIndex(self._cursor)
        converted = Fraction((len(frame.audio) // 2) * TWILIO_SAMPLE_RATE, frame.sample_rate)
        converted += self._sample_remainder
        samples = converted.numerator // converted.denominator
        if samples <= 0:
            return None
        self._sample_remainder = converted - samples
        while samples:
            count = min(samples, self._packet_samples - self._partial_chunk)
            if not self._record(count, SpanKind.CONTENT):
                self._coverage_valid = False
                return None
            self._partial_chunk += count
            samples -= count
            if self._partial_chunk == self._packet_samples:
                self._partial_chunk = 0
        return SampleRange(sample_start, SampleIndex(self._cursor))

    def reject_output(self) -> None:
        self._coverage_valid = self._write_authority = False

    def track_tail_padding(self) -> None:
        if self._partial_chunk == 0:
            return
        if not self._coverage_valid:
            self._coverage_valid = False
            return
        padding = self._packet_samples - self._partial_chunk
        if padding and not self._record(padding, SpanKind.PADDING):
            self._coverage_valid = False
        self._partial_chunk = 0

    def _record(self, samples: int, kind: SpanKind) -> bool:
        sample_range = SampleRange(SampleIndex(self._cursor), SampleIndex(self._cursor + samples))
        created = self.ledger.record_generated(self.epoch, sample_range, kind)
        if created.status is not LedgerStatus.APPLIED or created.span_id is None:
            return False
        if self.ledger.span_action(self.epoch, created.span_id, SpanAction.ENQUEUE).status is not (
            LedgerStatus.APPLIED
        ):
            return False
        self._spans.append(TrackedOutputSpan(self.epoch, created.span_id, sample_range))
        self._cursor += samples
        return True

    def begin_media(self, samples: int) -> tuple[TrackedOutputSpan, ...] | None:
        if not self._write_authority or self.ledger.snapshot().epoch != self.epoch:
            return None
        if not self._coverage_valid:
            return ()
        if not self._spans:
            return None
        if sum(span.samples.end - span.samples.start for span in self._spans) < samples:
            self._coverage_valid = False
            self._spans.clear()
            return ()
        selected: list[TrackedOutputSpan] = []
        remaining = samples
        while remaining:
            span = self._spans.popleft()
            length = span.samples.end - span.samples.start
            if length > remaining:
                self._coverage_valid = False
                self._spans.clear()
                return ()
            selected.append(span)
            remaining -= length
        if any(
            self.ledger.span_action(self.epoch, span.span_id, SpanAction.BEGIN_WRITE).status
            is not LedgerStatus.APPLIED for span in selected
        ):
            self._coverage_valid = False
            return None
        return tuple(selected)

    def finish_media(
        self, spans: tuple[TrackedOutputSpan, ...], succeeded: bool | None,
    ) -> None:
        if not spans:
            self._coverage_valid = False
            if succeeded is not True:
                self._write_authority = False
            return
        if succeeded is None:
            self._coverage_valid = self._write_authority = False
            return
        action = SpanAction.SOCKET_SEND_SUCCEEDED if succeeded else SpanAction.SOCKET_SEND_FAILED
        results = [self.ledger.span_action(self.epoch, span.span_id, action) for span in spans]
        if not succeeded or any(result.status is not LedgerStatus.APPLIED for result in results):
            self._coverage_valid = self._write_authority = False
            return
        self._sent_end = spans[-1].samples.end
        if self._sent_end >= self._next_periodic_mark:
            self._periodic_mark_due = True
            while self._next_periodic_mark <= self._sent_end:
                self._next_periodic_mark += MARK_INTERVAL_SAMPLES

    def fail_next_media(self, samples: int) -> None:
        spans = self.begin_media(samples)
        if spans is not None:
            self.finish_media(spans, False)

    def take_periodic_mark(self) -> bool:
        due = self._periodic_mark_due
        self._periodic_mark_due = False
        return due

    def prepare_mark(self) -> str | None:
        if (
            not self._write_authority or not self._coverage_valid
            or self._sent_end <= self._marked_end
            or len(self._marks) >= MAX_MARK_REFERENCES
        ):
            return None
        result = self.ledger.create_mark(
            self.epoch, SampleRange(SampleIndex(self._marked_end), SampleIndex(self._sent_end)),
        )
        if result.status is not LedgerStatus.APPLIED or result.mark_id is None:
            return None
        mark_id = result.mark_id
        if self.ledger.mark_action(self.epoch, mark_id).status is not LedgerStatus.APPLIED:
            return None
        name = f"output-{self.epoch}-{mark_id}"
        self._marks[name] = PlaybackMarkReference(self.epoch, mark_id)
        self._mark_writes.add(mark_id)
        self._marked_end = self._sent_end
        return name

    def begin_mark(self, name: str) -> bool:
        reference = self._marks.get(name)
        return bool(
            self._write_authority and reference is not None and reference.epoch == self.epoch
            and reference.mark_id in self._mark_writes
        )

    def finish_mark(self, name: str, succeeded: bool | None) -> None:
        reference = self._marks.get(name)
        if reference is None or reference.mark_id not in self._mark_writes:
            return
        self._mark_writes.discard(reference.mark_id)
        if succeeded is not None:
            _ = self.ledger.mark_action(
                reference.epoch, reference.mark_id, socket_send_succeeded=succeeded,
            )
        if succeeded is not True:
            self._write_authority = False

    def finish_mark_if_unwritten(self, name: str) -> None:
        if self.begin_mark(name):
            self.finish_mark(name, False)

    def begin_clear(self) -> OutputEpoch | None:
        if self.ledger.clear_before_send(self.epoch).status is not LedgerStatus.APPLIED:
            self._write_authority = False
            return None
        self.clear_attempts += 1
        return self.epoch

    def finish_clear(self, epoch: OutputEpoch, succeeded: bool | None) -> None:
        _ = self.ledger.finish_clear(epoch, socket_send_succeeded=succeeded is True)
        self._write_authority = False

    def clear_without_send(self) -> None:
        epoch = self.begin_clear()
        if epoch is not None:
            self.finish_clear(epoch, False)

    def activate_epoch(self, epoch: OutputEpoch) -> LedgerResult:
        result = self.ledger.activate_epoch(epoch)
        if result.status is LedgerStatus.APPLIED:
            self.epoch = epoch
            self._spans.clear()
            self._marks.clear()
            self._mark_writes.clear()
            self._cursor = self._sent_end = self._marked_end = 0
            self._partial_chunk = 0
            self._sample_remainder = Fraction(0)
            self._next_periodic_mark = MARK_INTERVAL_SAMPLES
            self._periodic_mark_due = self._coverage_valid = self._write_authority = True
        return result

    def resolve_mark(self, name: str) -> PlaybackMarkReference | None:
        return self._marks.get(name)

    def on_receipt(self, result: LedgerResult) -> None:
        if result.mark_id is not None:
            self._marks = {
                name: reference for name, reference in self._marks.items()
                if reference.mark_id != result.mark_id
            }

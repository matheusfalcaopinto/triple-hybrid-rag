from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, final
from uuid import uuid4

from pipecat.frames.frames import Frame, TTSAudioRawFrame, TTSStartedFrame, TTSStoppedFrame

from voice_agent.transports.playback_ledger import SampleRange

from .response_recovery_models import (
    CutReason,
    RecoveryUnavailableReason,
    ResponseSuspensionRequest,
    ResponseTrackerRef,
    ResumeUnavailable,
)
from .response_unit_models import UnitAlignment
from .response_units import ResponseUnitTracker

UNIT_ALIGNMENT_METADATA_KEY = "voice_runtime_unit_alignment"

if TYPE_CHECKING:
    from voice_agent.transports.playback_ledger import LedgerSnapshot

    from .output_lease import OutputLease
    from .runtime_frames import TurnState


@final
class ResponseRecoveryCapture:
    def __init__(self) -> None:
        self._active_tracker: ResponseUnitTracker | None = None
        self._generation_complete: bool = False
        self._active_tts_context: str | None = None
        self._seen_tts_contexts: set[str] = set()
        self._source_cursor: int = 0
        self._context_source_base: int = 0
        self._context_source_end: int | None = None

    @property
    def active_tracker(self) -> ResponseTrackerRef | None:
        return self._active_tracker

    @property
    def generation_complete(self) -> bool:
        return self._generation_complete

    def begin_response(self, lease: OutputLease) -> None:
        from .response_unit_models import ResponseId, ResponseOwner

        owner = ResponseOwner(ResponseId(uuid4().hex), lease)
        self._active_tracker = ResponseUnitTracker(owner)
        self._generation_complete = False
        self._reset_tts_cursor()

    def observe_text(self, lease: OutputLease, text: str) -> None:
        tracker = self._active_tracker
        if tracker is not None and tracker.owner.output_lease == lease:
            _ = tracker.observe_text(text)

    def finish_response(self, lease: OutputLease) -> None:
        tracker = self._active_tracker
        if tracker is not None and tracker.owner.output_lease == lease:
            _ = tracker.finish_text()
            self._generation_complete = True

    def observe_output_frame(
        self,
        frame: Frame,
        lease: OutputLease | None,
        samples: SampleRange | None,
    ) -> None:
        tracker = self._active_tracker
        if tracker is None or lease is None or tracker.owner.output_lease != lease:
            return

        if isinstance(frame, TTSStartedFrame):
            context_id = frame.context_id
            if (
                context_id is None
                or self._active_tts_context is not None
                or context_id in self._seen_tts_contexts
            ):
                self._abstain()
                return
            self._active_tts_context = context_id
            self._seen_tts_contexts.add(context_id)
            self._context_source_end = None
            return

        if isinstance(frame, TTSStoppedFrame):
            if frame.context_id != self._active_tts_context:
                self._abstain()
                return
            if self._context_source_end is not None:
                self._source_cursor = self._context_source_base + self._context_source_end
            self._active_tts_context = None
            self._context_source_end = None
            return

        if not isinstance(frame, TTSAudioRawFrame):
            return
        if frame.context_id != self._active_tts_context or samples is None:
            self._abstain()
            return

        source_start = frame.metadata.get("tts_source_sample_start")
        source_end = frame.metadata.get("tts_source_sample_end")
        if type(source_start) is not int or type(source_end) is not int:
            self._abstain()
            return
        if self._context_source_end is None:
            self._context_source_base = self._source_cursor - source_start
            global_source_start = self._source_cursor
        else:
            if source_start != self._context_source_end:
                self._abstain()
                return
            global_source_start = self._context_source_base + source_start
        global_source_end = self._context_source_base + source_end

        from .response_unit_models import (
            SampleRateHz,
            SourceSampleIndex,
            SourceSampleRange,
            TrimmedAudioSpan,
        )

        source_range = SourceSampleRange(
            SourceSampleIndex(global_source_start),
            SourceSampleIndex(global_source_end),
        )
        span = TrimmedAudioSpan(
            tracker.owner,
            source_range,
            samples,
            SampleRateHz(frame.sample_rate),
        )
        if not tracker.observe_trimmed_span(span):
            self._abstain()
            return
        self._context_source_end = source_end

        alignment = frame.metadata.get(UNIT_ALIGNMENT_METADATA_KEY)
        if alignment is None:
            return
        if not isinstance(alignment, UnitAlignment) or alignment.owner != tracker.owner:
            self._abstain()
            return
        adjusted_alignment = replace(
            alignment,
            source_samples=SourceSampleRange(
                SourceSampleIndex(self._context_source_base + alignment.source_samples.start),
                SourceSampleIndex(self._context_source_base + alignment.source_samples.end),
            ),
        )
        if not tracker.observe_alignment(adjusted_alignment):
            self._abstain()

    def suspension_request(
        self,
        snapshot: LedgerSnapshot,
        cut_state: TurnState,
    ) -> ResponseSuspensionRequest | ResumeUnavailable:
        tracker = self._active_tracker
        if tracker is None:
            return ResumeUnavailable(RecoveryUnavailableReason.CHECKPOINT_MISSING)
        checkpoint = tracker.checkpoint(snapshot, current_owner=tracker.owner)
        uncertain_units = ()
        if checkpoint.confirmed_through is not None:
            uncertain_units = tuple(
                unit.index
                for unit in tracker.units
                if unit.index > checkpoint.confirmed_through
            )
        return ResponseSuspensionRequest(
            tracker=tracker,
            checkpoints=(checkpoint,),
            uncertain_units=uncertain_units,
            cut_reason=CutReason.EARLY_OUTPUT_END,
            generation_complete=self._generation_complete,
            cut_state=cut_state,
        )

    def invalidate(self) -> None:
        self._active_tracker = None
        self._generation_complete = False
        self._reset_tts_cursor()

    def _abstain(self) -> None:
        self._active_tracker = None
        self._generation_complete = False
        self._reset_tts_cursor()

    def _reset_tts_cursor(self) -> None:
        self._active_tts_context = None
        self._seen_tts_contexts.clear()
        self._source_cursor = 0
        self._context_source_base = 0
        self._context_source_end = None

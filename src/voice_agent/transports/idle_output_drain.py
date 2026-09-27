from __future__ import annotations

from dataclasses import dataclass, field
from typing import assert_never, final, override

import anyio
from pipecat.frames.frames import Frame, OutputAudioRawFrame, TTSStoppedFrame

from voice_agent.call_lifecycle import IdleDrainStatus, IdleOutputDrainOutcome, IdleOutputId
from voice_agent.processors.output_lease import (
    IDLE_OUTPUT_ID_METADATA_KEY,
    IdleOutputAdmission,
)
from voice_agent.processors.runtime_frames import SampleIndex

from .playback_ledger import (
    EvidenceState,
    LedgerResult,
    LedgerStatus,
    PlaybackEvidenceLedger,
    SampleRange,
)
from .validated_twilio_serializer import PlaybackMarkReference


@dataclass(slots=True)
class _IdleDrainState:
    """Mutable event state for the currently admitted output's drain."""

    admission: IdleOutputAdmission
    mark_ready: anyio.Event = field(default_factory=anyio.Event)
    mark_written: anyio.Event = field(default_factory=anyio.Event)
    acknowledged: anyio.Event = field(default_factory=anyio.Event)
    audio_start: SampleIndex | None = None
    audio_end: SampleIndex | None = None
    tail_samples: SampleRange | None = None
    mark: PlaybackMarkReference | None = None
    outcome: IdleOutputDrainOutcome | None = None


@dataclass(frozen=True, slots=True)
class IdleOutputDrainAlreadyActive(Exception):
    active_output_id: IdleOutputId
    incoming_output_id: IdleOutputId

    @override
    def __str__(self) -> str:
        return f"{self.active_output_id} active; cannot admit {self.incoming_output_id}"


@final
class IdleOutputDrain:
    """Correlate one idle utterance with its sent tail and exact Twilio mark."""

    def __init__(self, ledger: PlaybackEvidenceLedger) -> None:
        self._ledger = ledger
        self._active: _IdleDrainState | None = None
        self._last_outcome: IdleOutputDrainOutcome | None = None

    def begin(self, admission: IdleOutputAdmission) -> None:
        active = self._active
        if active is not None:
            raise IdleOutputDrainAlreadyActive(active.admission.output_id, admission.output_id)
        self._active = _IdleDrainState(admission)

    def observe_output_frame(self, frame: Frame, samples: SampleRange | None) -> None:
        state = self._active
        if state is None or frame.metadata.get(IDLE_OUTPUT_ID_METADATA_KEY) != (
            state.admission.output_id
        ):
            return
        if isinstance(frame, OutputAudioRawFrame) and samples is not None:
            if state.audio_start is None:
                state.audio_start = samples.start
            else:
                state.audio_start = min(state.audio_start, samples.start)
            state.audio_end = samples.end
        if isinstance(frame, TTSStoppedFrame):
            start = state.audio_start
            audio_end = state.audio_end
            if start is not None and audio_end is not None:
                state.tail_samples = SampleRange(start, audio_end)

    def mark_prepared(
        self,
        output_id: IdleOutputId,
        reference: PlaybackMarkReference,
    ) -> None:
        state = self._for_output(output_id)
        if state is None or state.outcome is not None:
            return
        mark = next(
            (
                item for item in self._ledger.snapshot().marks
                if item.mark_id == reference.mark_id
            ),
            None,
        )
        tail = state.tail_samples
        if (
            mark is None
            or tail is None
            or mark.epoch != reference.epoch
            or mark.epoch != state.admission.lease.output_epoch
        ):
            _ = self._resolve(state, IdleDrainStatus.TIMEOUT_UNKNOWN)
            return
        state.mark = reference
        state.mark_ready.set()

    def mark_written(
        self,
        output_id: IdleOutputId,
        reference: PlaybackMarkReference,
    ) -> None:
        state = self._for_output(output_id)
        if state is None or state.mark != reference or state.outcome is not None:
            return
        snapshot = self._ledger.snapshot()
        evidence = next(
            (item for item in snapshot.marks if item.mark_id == reference.mark_id),
            None,
        )
        if evidence is None:
            _ = self._resolve(state, IdleDrainStatus.TIMEOUT_UNKNOWN)
            return
        match evidence.state:
            case EvidenceState.SENT:
                if not state.mark_written.is_set():
                    state.mark_written.set()
            case EvidenceState.FAILED_UNSENT:
                _ = self._resolve(state, IdleDrainStatus.SEND_FAILURE)
            case EvidenceState.UNKNOWN | EvidenceState.CLEARED_DISCARDED:
                _ = self._resolve(state, IdleDrainStatus.TIMEOUT_UNKNOWN)
            case EvidenceState.PROVIDER_ACKNOWLEDGED:
                _ = self._resolve(state, IdleDrainStatus.ACKNOWLEDGED)
            case EvidenceState.GENERATED | EvidenceState.ENQUEUED | EvidenceState.WRITE_ATTEMPTED:
                _ = self._resolve(state, IdleDrainStatus.TIMEOUT_UNKNOWN)
            case unreachable:
                assert_never(unreachable)

    def mark_missing(self, output_id: IdleOutputId) -> None:
        state = self._for_output(output_id)
        if state is not None:
            _ = self._resolve(state, IdleDrainStatus.TIMEOUT_UNKNOWN)

    def media_write_finished(
        self,
        samples: tuple[SampleRange, ...],
        succeeded: bool | None,
    ) -> None:
        state = self._active
        if state is None or succeeded is True or state.audio_start is None:
            return
        idle_end = state.audio_end
        if idle_end is None or not any(
            sample.start < idle_end and state.audio_start < sample.end for sample in samples
        ):
            return
        status = IdleDrainStatus.SEND_FAILURE if succeeded is False else IdleDrainStatus.CANCELLED
        _ = self._resolve(state, status)

    def receipt(self, result: LedgerResult) -> None:
        state = self._active
        if state is None or state.mark is None or result.mark_id != state.mark.mark_id:
            return
        match result.status:
            case LedgerStatus.ACKNOWLEDGED:
                _ = self._resolve(state, IdleDrainStatus.ACKNOWLEDGED)
            case (
                LedgerStatus.DUPLICATE_ACK
                | LedgerStatus.UNKNOWN_MARK
                | LedgerStatus.EXPIRED_MARK
                | LedgerStatus.STALE_EPOCH
                | LedgerStatus.INVALIDATED
                | LedgerStatus.UNCERTAIN
                | LedgerStatus.MARK_NOT_SENT
            ):
                _ = self._resolve(state, IdleDrainStatus.TIMEOUT_UNKNOWN)
            case (
                LedgerStatus.APPLIED
                | LedgerStatus.REJECTED
                | LedgerStatus.WRONG_EPOCH
                | LedgerStatus.UNKNOWN_SPAN
                | LedgerStatus.INVALID_TRANSITION
                | LedgerStatus.OVERLAPPING_RANGE
                | LedgerStatus.UNCOVERED_RANGE
                | LedgerStatus.MARK_CAPACITY
                | LedgerStatus.EVIDENCE_CAPACITY
                | LedgerStatus.EPOCH_UNCERTAIN
                | LedgerStatus.CLEAR_IN_PROGRESS
                | LedgerStatus.CLEAR_FAILED
                | LedgerStatus.CLEAR_ALREADY_STARTED
                | LedgerStatus.NON_MONOTONIC_EPOCH
                | LedgerStatus.INVALID_TRIM
            ):
                _ = self._resolve(state, IdleDrainStatus.TIMEOUT_UNKNOWN)
            case unreachable:
                assert_never(unreachable)

    async def wait(self, admission: IdleOutputAdmission) -> IdleOutputDrainOutcome:
        state = self._for_output(admission.output_id)
        if state is None or state.admission != admission:
            return IdleOutputDrainOutcome(
                IdleDrainStatus.CANCELLED,
                admission.output_id,
                admission.lease.output_epoch,
            )
        started_at = anyio.current_time()
        with anyio.move_on_after(7.0):
            await state.mark_ready.wait()
        if state.outcome is not None:
            return state.outcome
        if not state.mark_ready.is_set():
            return self._resolve(state, IdleDrainStatus.TIMEOUT_UNKNOWN)
        deadline = min(started_at + 10.0, anyio.current_time() + 3.0)
        remaining = max(0.0, deadline - anyio.current_time())
        with anyio.move_on_after(remaining):
            await state.mark_written.wait()
        if state.outcome is not None:
            return state.outcome
        if not state.mark_written.is_set():
            return self._resolve(state, IdleDrainStatus.TIMEOUT_UNKNOWN)
        remaining = max(0.0, deadline - anyio.current_time())
        with anyio.move_on_after(remaining):
            await state.acknowledged.wait()
        if state.outcome is not None:
            return state.outcome
        return self._resolve(state, IdleDrainStatus.TIMEOUT_UNKNOWN)

    def cancel(self, admission: IdleOutputAdmission) -> None:
        state = self._for_output(admission.output_id)
        if state is not None and state.admission == admission:
            _ = self._resolve(state, IdleDrainStatus.CANCELLED)

    def complete(self, admission: IdleOutputAdmission) -> None:
        state = self._for_output(admission.output_id)
        if state is not None and state.admission == admission:
            self._active = None

    @property
    def current_admission(self) -> IdleOutputAdmission | None:
        return self._active.admission if self._active is not None else None

    @property
    def last_outcome(self) -> IdleOutputDrainOutcome | None:
        return self._last_outcome

    def close(self) -> None:
        state = self._active
        if state is not None:
            _ = self._resolve(state, IdleDrainStatus.CANCELLED)
            self._active = None

    def _for_output(self, output_id: IdleOutputId) -> _IdleDrainState | None:
        state = self._active
        return state if state is not None and state.admission.output_id == output_id else None

    def _resolve(
        self,
        state: _IdleDrainState,
        status: IdleDrainStatus,
    ) -> IdleOutputDrainOutcome:
        if state.outcome is None:
            state.outcome = IdleOutputDrainOutcome(
                status,
                state.admission.output_id,
                state.admission.lease.output_epoch,
                state.mark.mark_id if state.mark is not None else None,
                state.tail_samples,
            )
            self._last_outcome = state.outcome
        for event in (state.mark_ready, state.mark_written, state.acknowledged):
            if not event.is_set():
                event.set()
        return state.outcome

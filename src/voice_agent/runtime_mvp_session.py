from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import final, override

from pipecat.frames.frames import Frame

from .call_lifecycle import IdleDrainStatus, IdleOutputDrainOutcome, IdleOutputId
from .processors.call_continuation import CallContinuationCoordinator, OutputInvalidation
from .processors.call_input_policy import InputPolicyResult
from .processors.output_lease import (
    IdleOutputAdmission,
    IdleOutputKind,
)
from .processors.runtime_frames import CallScope, OutputEpoch, TurnState
from .runtime_profiles import ProfilePreparationError, RuntimeProfile
from .transports.idle_output_drain import IdleOutputDrain
from .transports.observed_twilio_state import TwilioPlaybackObserver
from .transports.playback_ledger import (
    EpochState,
    EvidenceState,
    LedgerResult,
    LedgerStatus,
    PlaybackEvidenceLedger,
    SampleRange,
)
from .transports.validated_twilio_serializer import PlaybackMarkHook, PlaybackMarkReference


@final
class RuntimeMvpSession:
    def __init__(self, profile: RuntimeProfile, scope: CallScope) -> None:
        if profile.profile_id != "mvp-core":
            raise ProfilePreparationError(profile.profile_id, "observed session requires mvp-core")
        self.profile = profile
        self.scope = scope
        self.turn_state = TurnState(self.scope)
        self.ledger = PlaybackEvidenceLedger(self.turn_state.epoch)
        self.idle_output_drain = IdleOutputDrain(self.ledger)
        self.observer = TwilioPlaybackObserver(
            self.ledger, self.turn_state.epoch, scope.stream,
        )
        self.observer.bind_epoch_transition(self)
        self.coordinator: MvpCallContinuationCoordinator | None = None
        self._pending_output_invalidation: OutputInvalidation | None = None
        self._epoch_clear_sender: Callable[[], Awaitable[None]] | None = None
        self._native_interruption_epoch: OutputEpoch | None = None
        self.active = True

    def mark_hook(self) -> PlaybackMarkHook:
        return PlaybackMarkHook(
            self.ledger, self.observer.resolve_mark, self._on_mark_receipt,
        )

    def recovery_output_epoch_ready(self, epoch: OutputEpoch) -> bool:
        snapshot = self.ledger.snapshot()
        return (
            self.active
            and self._pending_output_invalidation is None
            and self.observer.epoch == epoch
            and snapshot.epoch == epoch
            and snapshot.epoch_state is EpochState.ACTIVE
        )

    @property
    def has_active_idle_output(self) -> bool:
        return self.idle_output_drain.current_admission is not None

    def observe_output_frame(self, frame: Frame, samples: SampleRange | None) -> None:
        if self.active and self.coordinator is not None:
            self.coordinator.observe_response_output_frame(frame, samples)
            self.idle_output_drain.observe_output_frame(frame, samples)

    def begin_idle_output(self, admission: IdleOutputAdmission) -> None:
        self.idle_output_drain.begin(admission)

    async def drain_idle_output(
        self,
        admission: IdleOutputAdmission,
    ) -> IdleOutputDrainOutcome:
        outcome = await self.idle_output_drain.wait(admission)
        coordinator = self.coordinator
        if coordinator is not None:
            coordinator.complete_idle_output(admission)
        self.idle_output_drain.complete(admission)
        return outcome

    def cancel_idle_output(self, admission: IdleOutputAdmission) -> None:
        self.idle_output_drain.cancel(admission)

    def complete_idle_output(self, admission: IdleOutputAdmission) -> None:
        self.idle_output_drain.complete(admission)

    def idle_mark_prepared(
        self,
        output_id: IdleOutputId,
        reference: PlaybackMarkReference,
    ) -> None:
        self.idle_output_drain.mark_prepared(output_id, reference)

    def idle_mark_written(
        self,
        output_id: IdleOutputId,
        reference: PlaybackMarkReference,
    ) -> None:
        self.idle_output_drain.mark_written(output_id, reference)
        self._retire_idle_output_if_needed(output_id)

    def idle_mark_missing(self, output_id: IdleOutputId) -> None:
        self.idle_output_drain.mark_missing(output_id)
        self._retire_idle_output_if_needed(output_id)

    def idle_media_write_finished(
        self,
        samples: tuple[SampleRange, ...],
        succeeded: bool | None,
    ) -> None:
        self.idle_output_drain.media_write_finished(samples, succeeded)
        state = self.idle_output_drain.current_admission
        if state is not None:
            self._retire_idle_output_if_needed(state.output_id)

    def _on_mark_receipt(self, result: LedgerResult) -> None:
        self.observer.on_receipt(result)
        self.idle_output_drain.receipt(result)
        if result.status is not LedgerStatus.ACKNOWLEDGED and result.mark_id is not None:
            state = self.idle_output_drain.current_admission
            if state is not None:
                self._retire_idle_output_if_needed(state.output_id)

    def _retire_idle_output_if_needed(self, output_id: IdleOutputId) -> None:
        admission = self.idle_output_drain.current_admission
        if admission is None or admission.output_id != output_id:
            return
        outcome = self.idle_output_drain.last_outcome
        if outcome is not None and outcome.output_id != output_id:
            outcome = None
        if admission.kind is IdleOutputKind.WARNING:
            coordinator = self.coordinator
            if coordinator is not None:
                coordinator.complete_idle_output(admission)
            return
        if outcome is not None and outcome.status in {
            IdleDrainStatus.SEND_FAILURE,
            IdleDrainStatus.TIMEOUT_UNKNOWN,
            IdleDrainStatus.CANCELLED,
        }:
            coordinator = self.coordinator
            if coordinator is not None:
                coordinator.revoke_idle_output(admission, reopen_terminal=False)

    async def on_output_invalidated(self, invalidation: OutputInvalidation) -> None:
        self.observer.reject_output()
        if (
            not self.active
            or self._pending_output_invalidation is not None
            or invalidation.previous_epoch != self.observer.epoch
            or invalidation.previous_epoch != self.ledger.snapshot().epoch
            or invalidation.current_epoch <= invalidation.previous_epoch
        ):
            return
        self._pending_output_invalidation = invalidation
        await self.request_epoch_clear()

    def bind_clear_sender(self, sender: Callable[[], Awaitable[None]] | None) -> None:
        self._epoch_clear_sender = sender

    async def request_epoch_clear(self) -> None:
        if self._epoch_clear_sender is not None:
            await self._epoch_clear_sender()

    async def finish_epoch_clear(self) -> None:
        await self._finish_output_invalidation()

    def suppress_native_interruption_once(self) -> None:
        self._native_interruption_epoch = self.observer.epoch

    def consume_native_interruption_suppression(self) -> bool:
        if self._native_interruption_epoch != self.observer.epoch:
            return False
        self._native_interruption_epoch = None
        return True

    async def _finish_output_invalidation(self) -> None:
        invalidation = self._pending_output_invalidation
        if invalidation is None:
            return
        self._pending_output_invalidation = None
        snapshot = self.ledger.snapshot()
        if (
            not self.active
            or snapshot.epoch != invalidation.previous_epoch
            or snapshot.epoch_state is not EpochState.CLEARED
            or snapshot.clear_state is not EvidenceState.SENT
        ):
            self.observer.reject_output()
            return
        if self.observer.activate_epoch(
            invalidation.current_epoch,
        ).status is not LedgerStatus.APPLIED:
            self.observer.reject_output()
        elif (
            self.coordinator is not None
            and self.coordinator.native_interruption_pending
        ):
            self.suppress_native_interruption_once()

    def close(self) -> None:
        if not self.active:
            return
        self.active = False
        self.idle_output_drain.close()
        self.observer.reject_output()
        self.observer.bind_epoch_transition(None)
        self._epoch_clear_sender = None
        self._native_interruption_epoch = None
        self._pending_output_invalidation = None
        _ = self.ledger.activate_epoch(OutputEpoch(self.ledger.snapshot().epoch + 1))
        if self.coordinator is not None:
            self.coordinator.close()
            self.coordinator = None


@final
class MvpCallContinuationCoordinator(CallContinuationCoordinator):
    def __init__(
        self, session: RuntimeMvpSession, session_id: str, *, ambiguous_ack_guard: bool,
    ) -> None:
        super().__init__(
            call_id=session.scope.call, session_id=session_id,
            ambiguous_ack_guard=ambiguous_ack_guard,
        )
        self.mvp_session: RuntimeMvpSession | None = session
        self.on_output_invalidated = session.on_output_invalidated
        session.coordinator = self
        self.bind_turn_state(session.turn_state, connection_generation=0)
        self._native_interruption_pending = False
        self.on_idle_output_admitted = session.begin_idle_output
        self.on_idle_output_revoked = session.cancel_idle_output
        self.on_idle_output_completed = session.complete_idle_output

    @property
    def native_interruption_pending(self) -> bool:
        return self._native_interruption_pending

    @override
    async def preempt_for_input(self, decision: InputPolicyResult) -> None:
        self._native_interruption_pending = True
        try:
            await super().preempt_for_input(decision)
        finally:
            self._native_interruption_pending = False

    @override
    def admit_idle_output(
        self,
        kind: IdleOutputKind,
        text: str,
    ) -> IdleOutputAdmission | None:
        if self.mvp_session is None or not self.mvp_session.active:
            return None
        return super().admit_idle_output(kind, text)

    @override
    def _response_recovery_epoch_ready(self, epoch: OutputEpoch) -> bool:
        session = self.mvp_session
        return session is not None and session.recovery_output_epoch_ready(epoch)

    @override
    def _suspend_response_before_cut(self, cut_state: TurnState) -> None:
        session = self.mvp_session
        if session is None or not session.recovery_output_epoch_ready(self._output_epoch):
            self._response_recovery.invalidate()
            return
        snapshot = session.ledger.snapshot()
        if snapshot.epoch != self._output_epoch:
            self._response_recovery.invalidate()
            return
        self._capture_response_before_cut(snapshot, cut_state)

    @override
    def close(self) -> None:
        super().close()
        self.mvp_session = None

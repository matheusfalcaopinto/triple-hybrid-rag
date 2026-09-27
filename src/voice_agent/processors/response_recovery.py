from __future__ import annotations

from typing import TYPE_CHECKING, final
from uuid import uuid4

from pipecat.frames.frames import Frame

from voice_agent.transports.playback_ledger import SampleRange

from .output_lease import OutputLease
from .response_recovery_capture import ResponseRecoveryCapture
from .response_recovery_models import (
    ContinueSpeechOnly,
    CutClassification,
    EmitStoredSpeech,
    FalseCutEvidence,
    RecoveryAuthority,
    RecoveryUnavailableReason,
    ResponseSuspensionRequest,
    ResponseTrackerRef,
    ResumeAdmission,
    ResumeDecision,
    ResumeToken,
    ResumeUnavailable,
    SuspendedResponse,
)

if TYPE_CHECKING:
    from voice_agent.processors.runtime_frames import TurnState
    from voice_agent.transports.playback_ledger import LedgerSnapshot


@final
class ResponseRecoveryMachine:
    """Mutable one-shot response state owned by a single call coordinator."""

    def __init__(self) -> None:
        self._suspended: SuspendedResponse | None = None
        self._admitted = False
        self._speech_only_started = False
        self._capture = ResponseRecoveryCapture()

    @property
    def suspended(self) -> SuspendedResponse | None:
        return self._suspended

    @property
    def active_tracker(self) -> ResponseTrackerRef | None:
        return self._capture.active_tracker

    def begin_response(self, lease: OutputLease) -> None:
        if self._admitted and self._suspended is not None:
            return
        self.invalidate()
        self._capture.begin_response(lease)

    def observe_text(self, lease: OutputLease, text: str) -> None:
        self._capture.observe_text(lease, text)

    def finish_response(self, lease: OutputLease) -> None:
        self._capture.finish_response(lease)

    def observe_output_frame(
        self,
        frame: Frame,
        lease: OutputLease | None,
        samples: SampleRange | None,
    ) -> None:
        self._capture.observe_output_frame(frame, lease, samples)

    def suspend_active_response(
        self,
        snapshot: LedgerSnapshot,
        cut_state: TurnState,
        authority: RecoveryAuthority,
        intent_context: str,
    ) -> SuspendedResponse | ResumeUnavailable:
        request = self._capture.suspension_request(snapshot, cut_state)
        if isinstance(request, ResumeUnavailable):
            return request
        return self.suspend(request, authority, intent_context)

    def suspend(
        self,
        request: ResponseSuspensionRequest,
        authority: RecoveryAuthority,
        intent_context: str,
    ) -> SuspendedResponse | ResumeUnavailable:
        """Capture one checkpointed response without taking ownership from the caller."""
        self.invalidate()
        tracker = request.tracker
        owner = tracker.owner
        if not authority.candidate_path:
            return ResumeUnavailable(RecoveryUnavailableReason.CANDIDATE_PATH_REQUIRED)
        if authority.current_output_lease != owner.output_lease:
            return ResumeUnavailable(RecoveryUnavailableReason.CURRENT_LEASE_REQUIRED)
        receiver_binding = authority.receiver_binding
        if receiver_binding is None:
            return ResumeUnavailable(RecoveryUnavailableReason.RECEIVER_BINDING_REQUIRED)
        if not request.checkpoints:
            return ResumeUnavailable(RecoveryUnavailableReason.CHECKPOINT_MISSING)
        if len(request.checkpoints) != 1:
            return ResumeUnavailable(RecoveryUnavailableReason.CHECKPOINT_AMBIGUOUS)

        checkpoint = request.checkpoints[0]
        confirmed_through = checkpoint.confirmed_through
        units = tracker.units
        spans = tracker.trimmed_spans
        if (
            checkpoint.owner != owner
            or confirmed_through is None
            or checkpoint.sample_end is None
            or not checkpoint.mark_ids
            or confirmed_through < 0
            or confirmed_through >= len(units)
            or not spans
            or any(span.owner != owner for span in spans)
            or not intent_context.strip()
        ):
            return ResumeUnavailable(RecoveryUnavailableReason.CHECKPOINT_STALE)
        if len(request.uncertain_units) > 1:
            return ResumeUnavailable(RecoveryUnavailableReason.MULTIPLE_UNCERTAIN_UNITS)
        if request.uncertain_units and request.uncertain_units[0] != confirmed_through + 1:
            return ResumeUnavailable(RecoveryUnavailableReason.UNCERTAIN_UNIT_NOT_ADJACENT)
        if request.uncertain_units and not any(
            unit.index == request.uncertain_units[0] and unit.repeatable for unit in units
        ):
            return ResumeUnavailable(RecoveryUnavailableReason.CHECKPOINT_STALE)

        self._suspended = SuspendedResponse(
            response_owner=owner,
            original_generation=owner.output_lease.generation,
            receiver_binding=receiver_binding,
            context_revision=owner.output_lease.context_revision,
            intent_context=intent_context,
            generated_text=tracker.response_text,
            units=units,
            spans=spans,
            checkpoint=checkpoint,
            confirmed_through=confirmed_through,
            uncertain_units=request.uncertain_units,
            cut_reason=request.cut_reason,
            generation_complete=request.generation_complete,
            resume_token=ResumeToken(uuid4().hex),
            cut_state=request.cut_state,
        )
        self._admitted = False
        self._speech_only_started = False
        return self._suspended

    def admit(
        self,
        token: ResumeToken,
        evidence: FalseCutEvidence,
        authority: RecoveryAuthority,
    ) -> ResumeDecision:
        """Consume the token only when false-cut evidence and live call authority agree."""
        suspended = self._suspended
        if suspended is None or suspended.resume_token != token or self._admitted:
            return ResumeUnavailable(RecoveryUnavailableReason.RESUME_TOKEN_INVALID)
        if (
            evidence.classification is not CutClassification.CONFIRMED_FALSE_CUT
            or evidence.output_lease != suspended.response_owner.output_lease
            or evidence.generation != suspended.original_generation
        ):
            return ResumeUnavailable(RecoveryUnavailableReason.CUT_NOT_CONFIRMED_FALSE)
        current_lease = authority.current_output_lease
        receiver_matches = (
            authority.receiver_binding == suspended.receiver_binding
            if suspended.cut_state is None
            else _owns_expected_cut(authority, suspended)
        )
        original_lease_still_current = (
            current_lease == suspended.response_owner.output_lease
            if suspended.cut_state is None
            else current_lease is not None
        )
        if (
            not authority.candidate_path
            or not authority.call_open
            or authority.voice_active
            or authority.output_active
            or authority.new_intent_pending
            or authority.generation != suspended.original_generation
            or authority.context_revision != suspended.context_revision
            or not receiver_matches
            or not original_lease_still_current
        ):
            return ResumeUnavailable(RecoveryUnavailableReason.RESUME_AUTHORITY_EXPIRED)

        start = suspended.confirmed_through + 1
        remaining_units = tuple(unit for unit in suspended.units if unit.index >= start)
        if not remaining_units and suspended.generation_complete:
            return ResumeUnavailable(RecoveryUnavailableReason.NOTHING_TO_RESUME)

        self._admitted = True
        assert current_lease is not None
        admission = ResumeAdmission(
            token,
            current_lease,
            suspended.response_owner,
            suspended.original_generation,
        )
        if suspended.generation_complete:
            return EmitStoredSpeech(admission, remaining_units)
        return ContinueSpeechOnly(
            admission,
            remaining_units,
            suspended.generated_text,
            suspended.intent_context,
        )

    def authorizes(self, admission: ResumeAdmission, authority: RecoveryAuthority) -> bool:
        suspended = self._suspended
        return (
            self._admitted
            and suspended is not None
            and admission.token == suspended.resume_token
            and admission.response_owner == suspended.response_owner
            and admission.original_generation == suspended.original_generation
            and admission.output_lease == authority.current_output_lease
            and authority.candidate_path
            and authority.call_open
            and authority.generation == suspended.original_generation
            and authority.context_revision == suspended.context_revision
            and (
                authority.receiver_binding == suspended.receiver_binding
                if suspended.cut_state is None
                else _owns_expected_cut(authority, suspended)
            )
            and not authority.voice_active
            and not authority.output_active
            and not authority.new_intent_pending
        )

    def begin_speech_only_request(
        self,
        admission: ResumeAdmission,
        authority: RecoveryAuthority,
    ) -> bool:
        if (
            self._speech_only_started
            or not self.authorizes(admission, authority)
        ):
            return False
        self._speech_only_started = True
        return True

    def invalidate(self) -> None:
        self._suspended = None
        self._admitted = False
        self._speech_only_started = False
        self._capture.invalidate()


def _owns_expected_cut(
    authority: RecoveryAuthority,
    suspended: SuspendedResponse,
) -> bool:
    cut_state = suspended.cut_state
    binding = authority.receiver_binding
    lease = authority.current_output_lease
    if cut_state is None or binding is None or lease is None:
        return False
    return (
        binding.source.scope == cut_state.scope
        and binding.source.connection == cut_state.connection
        and binding.source.cycle == cut_state.cycle
        and binding.connection_generation > suspended.receiver_binding.connection_generation
        and lease.generation == suspended.original_generation
        and lease.turn == cut_state.turn
        and lease.cycle == cut_state.cycle
        and lease.revision is not None
        and lease.revision >= cut_state.revision
        and lease.output_epoch == cut_state.epoch
    )

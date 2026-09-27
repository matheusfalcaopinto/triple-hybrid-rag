"""Causal continuation control for voice-call tool results.

This module keeps call-specific continuation policy outside Pipecat internals.
The root pipeline can opt in by passing one coordinator to the LLM service,
the context aggregators, and tool callbacks. Without that opt-in the runtime
keeps Pipecat's default behavior.
"""

from __future__ import annotations

import json
import re
import time
import unicodedata
import weakref
from collections import defaultdict
from collections.abc import Awaitable, Callable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Final, Literal, assert_never, override
from uuid import uuid4

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    FunctionCallFromLLM,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallResultProperties,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    LLMContextAssistantTurnFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMAssistantAggregator,
    LLMAssistantAggregatorParams,
    LLMContextAggregatorPair,
    LLMUserAggregator,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.turns.user_start import BaseUserTurnStartStrategy, UserTurnStartedParams
from pipecat.turns.user_turn_controller import UserTurnController

from voice_agent.call_lifecycle import IdleOutputId
from voice_agent.processors.call_input_policy import (
    InputIntent,
    InputPolicyContext,
    InputPolicyResult,
)
from voice_agent.processors.call_turn_start import CandidateCallInputUserTurnStartStrategy
from voice_agent.processors.call_turn_stop import TurnReadinessSnapshot
from voice_agent.processors.runtime_frames import (
    SOURCE_CYCLE_METADATA_KEY,
    SOURCE_FINAL_SEGMENT_METADATA_KEY,
    STT_RECEIVER_BINDING_METADATA_KEY,
    AcousticCycleId,
    CallScope,
    ClockStamp,
    CommitTurn,
    ContextRevision,
    EdgeSequence,
    FinalSegment,
    InvalidateOutput,
    InvalidReason,
    LogicalTurnId,
    MonotonicNs,
    OutputEpoch,
    SampleIndex,
    SegmentSequence,
    SttConnectionId,
    SttReceiverBinding,
    TurnState,
    VoiceStarted,
    VoiceStopped,
    WallNs,
    advance,
)
from voice_agent.transports.playback_ledger import LedgerSnapshot, SampleRange

from .output_lease import (
    IdleEpisodeId,
    IdleOutputAdmission,
    IdleOutputKind,
    OutputLease,
)
from .response_recovery import ResponseRecoveryMachine
from .response_recovery_models import (
    ContinueSpeechOnly,
    CutClassification,
    EmitStoredSpeech,
    FalseCutEvidence,
    OutputLeaseRef,
    RecoveryAuthority,
    RecoveryUnavailableReason,
    ResponseSuspensionRequest,
    ResponseTrackerRef,
    ResumeAdmission,
    ResumeDecision,
    ResumePlan,
    ResumeToken,
    ResumeUnavailable,
    SpeechOnlyContext,
    SuspendedResponse,
)

ResponseMode = Literal["normal", "silent_on_success"]
ContinuationCause = Literal["voice", "tool_result", "digits"]
ContinuationDecision = Literal["request", "suppress", "dedupe"]
ToolResultKind = Literal["success", "error", "uncertain", "intermediate"]

_BACKCHANNEL_TOKENS = frozenset({
    "aham", "uhum", "hum", "hmm", "mmhm", "mmhmm", "uhhuh", "uh",
})
_AMBIGUOUS_ACK_TOKENS = frozenset({"obrigado", "obrigada"})
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_POST_SPEECH_BACKCHANNEL_GRACE_SECONDS = 2.0
VAD_EDGE_IDENTITY_METADATA_KEY: Final = "voice_runtime_edge_identity"
OUTPUT_LEASE_METADATA_KEY: Final = "voice_runtime_output_lease"
_VAD_EDGE_METADATA_KEY = VAD_EDGE_IDENTITY_METADATA_KEY
_OUTPUT_LEASE_METADATA_KEY = OUTPUT_LEASE_METADATA_KEY
_CLARIFICATION_WINDOW_SECONDS: Final = 0.3


@dataclass(frozen=True, slots=True)
class VadEdgeIdentity:
    """One VAD edge identity shared by the aggregator's local/upstream copies."""

    edge: EdgeSequence
    cycle: AcousticCycleId | None
    sample_watermark: SampleIndex


@dataclass(frozen=True, slots=True)
class OutputInvalidation:
    """Output authority transition passed to an optional local clear hook."""

    previous_epoch: OutputEpoch
    current_epoch: OutputEpoch
    reason: str


@dataclass(frozen=True, slots=True)
class ClarificationRequest:
    """One clarification request for an unresolved logical turn."""

    turn: LogicalTurnId | None
    cycle: AcousticCycleId | None
    revision: ContextRevision | None
    output_epoch: OutputEpoch
    raw_input: str


_ACTIVE_OUTPUT_LEASE: Final[ContextVar[OutputLeaseRef | None]] = ContextVar(
    "voice_runtime_active_output_lease",
    default=None,
)


@dataclass(frozen=True, slots=True)
class ContinuationReceipt:
    """Redacted evidence for a continuation decision."""

    sequence: int
    event: str
    monotonic_s: float
    cause: str | None = None
    tool_call_id: str | None = None
    function_name: str | None = None
    group_id: str | None = None
    response_mode: str | None = None
    result_kind: str | None = None
    decision: str | None = None
    reason: str | None = None
    generation: int | None = None
    context_revision: int | None = None
    effect: str | None = None
    origin: str | None = None
    causes: tuple[str, ...] = ()
    input_ids: tuple[str, ...] = ()
    tool_call_ids: tuple[str, ...] = ()


@dataclass(slots=True)
class _ToolState:
    function_name: str
    tool_call_id: str
    group_id: str | None
    cancel_on_interruption: bool
    started_at: float
    response_mode: ResponseMode = "normal"
    result_kind: ToolResultKind | None = None
    silent_success: bool = False
    final: bool = False
    context_completed: bool = False
    continuation_requested: bool = False
    output_lease: OutputLease | None = None


@dataclass(slots=True)
class CallContinuationCoordinator:
    """Decide when a call turn should continue after context updates."""

    call_id: str | None = None
    session_id: str | None = None
    on_event: Callable[[ContinuationReceipt], None] | None = None
    on_generation_ready: Callable[[dict[str, Any]], None | Awaitable[None]] | None = None
    on_silent_complete: Callable[[dict[str, Any]], None | Awaitable[None]] | None = None
    on_tool_receipt: Callable[[dict[str, Any]], None] | None = None
    on_output_invalidated: Callable[[OutputInvalidation], None | Awaitable[None]] | None = None
    on_clarification_ready: Callable[[ClarificationRequest], None | Awaitable[None]] | None = None
    on_response_resume: Callable[[ResumePlan], None | Awaitable[None]] | None = None
    on_candidate_input_settled: Callable[[bool], None] | None = None
    on_idle_output_admitted: Callable[[IdleOutputAdmission], None] | None = None
    on_idle_output_revoked: Callable[[IdleOutputAdmission], None] | None = None
    on_idle_output_completed: Callable[[IdleOutputAdmission], None] | None = None
    ambiguous_ack_guard: bool = False
    _context: LLMContext | None = field(default=None, init=False, repr=False)
    _sequence: int = field(default=0, init=False)
    _context_revision: int = field(default=0, init=False)
    _generation: int = field(default=0, init=False)
    _active_generation: bool = field(default=False, init=False)
    _bot_speaking: bool = field(default=False, init=False)
    _bot_stopped_at: float | None = field(default=None, init=False)
    _tools: dict[str, _ToolState] = field(default_factory=dict, init=False, repr=False)
    _pending_tool_results: dict[str, tuple[ResponseMode, ToolResultKind, bool, bool]] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )
    _group_seen_normal: dict[str, bool] = field(
        default_factory=lambda: defaultdict(bool),
        init=False,
    )
    _pending_causes: set[ContinuationCause] = field(default_factory=set, init=False)
    _pending_input_ids: list[str] = field(default_factory=list, init=False)
    _pending_tool_call_ids: list[str] = field(default_factory=list, init=False)
    _input_sequence: int = field(default=0, init=False)
    _queued_generation_revision: int = field(default=-1, init=False)
    _queued_generation_number: int = field(default=0, init=False)
    _last_context_frame_id: int | None = field(default=None, init=False)
    _last_generation_revision: int = field(default=-1, init=False)
    _last_observed_frame: weakref.ReferenceType[Frame] | None = field(
        default=None,
        init=False,
        repr=False,
    )
    _observed_llm_output_start_frame_keys: set[tuple[type[Frame], int]] = field(
        default_factory=set,
        init=False,
    )
    _observed_llm_output_end_frame_keys: set[tuple[type[Frame], int]] = field(
        default_factory=set,
        init=False,
    )
    _turn_state: TurnState | None = field(default=None, init=False, repr=False)
    _connection_generation: int = field(default=0, init=False, repr=False)
    _stt_receiver_binding: SttReceiverBinding | None = field(default=None, init=False, repr=False)
    _output_epoch: OutputEpoch = field(default=OutputEpoch(0), init=False)
    _vad_edge_sequence: EdgeSequence = field(default=EdgeSequence(0), init=False)
    _last_processed_vad_edge: EdgeSequence = field(default=EdgeSequence(0), init=False)
    _sample_watermark: SampleIndex = field(default=SampleIndex(0), init=False)
    _has_vad_lifecycle: bool = field(default=False, init=False)
    _source_cycle_admission: bool = field(default=False, init=False)
    _user_vad_speaking: bool = field(default=False, init=False)
    _candidate_input_strategy: CandidateCallInputUserTurnStartStrategy | None = field(
        default=None,
        init=False,
        repr=False,
    )
    _preempted_candidate_decision: InputPolicyResult | None = field(
        default=None,
        init=False,
        repr=False,
    )
    _last_candidate_frame_id: int | None = field(default=None, init=False, repr=False)
    _candidate_segment_sequence: SegmentSequence = field(
        default=SegmentSequence(0),
        init=False,
    )
    _candidate_commit_key: tuple[LogicalTurnId, ContextRevision] | None = field(
        default=None,
        init=False,
        repr=False,
    )
    _last_bot_utterance: str = field(default="", init=False, repr=False)
    _answer_accepted: bool = field(default=False, init=False, repr=False)
    _ambiguity_deadline: float | None = field(default=None, init=False, repr=False)
    _ambiguity_raw_input: str = field(default="", init=False, repr=False)
    _ambiguity_turn: LogicalTurnId | None = field(default=None, init=False, repr=False)
    _clarification_issued: bool = field(default=False, init=False, repr=False)
    _active_output_lease: OutputLease | None = field(default=None, init=False, repr=False)
    _started_output_lease: OutputLease | None = field(default=None, init=False, repr=False)
    _queued_output_lease: OutputLease | None = field(default=None, init=False, repr=False)
    _idle_episode_id: IdleEpisodeId | None = field(default=None, init=False, repr=False)
    _idle_output_admission: IdleOutputAdmission | None = field(default=None, init=False, repr=False)
    _terminal_output_sealed: bool = field(default=False, init=False, repr=False)
    _last_candidate_admission: tuple[int, int, int, int] | None = field(
        default=None,
        init=False,
        repr=False,
    )
    _closed: bool = field(default=False, init=False)
    _response_recovery: ResponseRecoveryMachine = field(init=False, repr=False)
    _pending_false_cut_input: InputPolicyResult | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        from .response_recovery import ResponseRecoveryMachine

        self._response_recovery = ResponseRecoveryMachine()

    def bind_context(self, context: LLMContext) -> None:
        self._context = context

    def bind_turn_state(self, state: TurnState, connection_generation: int) -> None:
        """Bind the call-owned cycle snapshot and its STT connection generation."""
        previous_connection = self._turn_state.connection if self._turn_state is not None else None
        if previous_connection != state.connection:
            self._sample_watermark = SampleIndex(0)
        self._turn_state = state
        self._connection_generation = connection_generation
        binding = self._stt_receiver_binding
        if binding is not None and (
            binding.source.scope != state.scope
            or binding.source.connection != state.connection
            or binding.source.cycle != state.cycle
        ):
            self._stt_receiver_binding = None
            self._response_recovery.invalidate()
            self._pending_false_cut_input = None
        self._output_epoch = state.epoch
        self._vad_edge_sequence = state.last_edge
        self._last_processed_vad_edge = state.last_edge
        self._candidate_segment_sequence = state.last_segment
        self._has_vad_lifecycle = bool(state.last_edge)

    def bind_stt_receiver(self, binding: SttReceiverBinding) -> bool:
        state = self._turn_state
        if (
            state is None
            or binding.source.scope != state.scope
            or binding.source.connection != state.connection
            or binding.source.cycle != state.cycle
            or binding.connection_generation <= self._connection_generation
        ):
            return False
        if self._stt_receiver_binding != binding:
            if not self._response_recovery_expects_receiver(binding):
                self._response_recovery.invalidate()
                self._pending_false_cut_input = None
        self._stt_receiver_binding = binding
        self._connection_generation = binding.connection_generation
        self._source_cycle_admission = True
        return True

    def _response_recovery_expects_receiver(self, binding: SttReceiverBinding) -> bool:
        suspended = self._response_recovery.suspended
        cut_state = suspended.cut_state if suspended is not None else None
        return (
            suspended is not None
            and cut_state is not None
            and binding.source.scope == cut_state.scope
            and binding.source.connection == cut_state.connection
            and binding.source.cycle == cut_state.cycle
            and binding.connection_generation > suspended.receiver_binding.connection_generation
        )

    def bind_call_scope(
        self,
        scope: CallScope,
        connection: SttConnectionId,
        connection_generation: int,
    ) -> None:
        """Initialize this call's turn state before its VAD edges are observed."""
        self.bind_turn_state(TurnState(scope, connection=connection), connection_generation)

    @property
    def turn_state(self) -> TurnState | None:
        return self._turn_state

    @property
    def connection_generation(self) -> int:
        return self._connection_generation

    @property
    def queued_output_lease(self) -> OutputLease | None:
        return self._queued_output_lease

    @property
    def response_recovery_context(self) -> LLMContext | None:
        return self._context

    @property
    def response_recovery_tracker(self) -> ResponseTrackerRef | None:
        return self._response_recovery.active_tracker

    @property
    def has_suspended_response(self) -> bool:
        return self._response_recovery.suspended is not None

    @property
    def uses_contextual_input_policy(self) -> bool:
        return self._candidate_input_strategy is not None

    def turn_readiness_snapshot(self) -> TurnReadinessSnapshot:
        """Return the current coordinator-owned snapshot for the task-13 stop gate."""
        assert self._turn_state is not None
        return TurnReadinessSnapshot(self._turn_state, self._connection_generation)

    def input_policy_context(self) -> InputPolicyContext:
        """Expose the current question/output state to the selected input policy."""
        return InputPolicyContext(
            bot_is_speaking=(self._bot_speaking or self._response_recovery.suspended is not None),
            last_bot_utterance=self._last_bot_utterance,
            answer_accepted=self._answer_accepted,
        )

    def bind_candidate_input_strategy(
        self,
        strategy: CandidateCallInputUserTurnStartStrategy | None,
    ) -> None:
        """Select contextual ordering only when the Pipecat candidate strategy is active."""
        self._candidate_input_strategy = strategy

    async def stamp_vad_edge(
        self,
        *,
        started: bool,
        connection: SttConnectionId | None = None,
    ) -> VadEdgeIdentity:
        """Allocate one edge identity and advance the same call-owned turn snapshot."""
        self._has_vad_lifecycle = True
        self._vad_edge_sequence = EdgeSequence(self._vad_edge_sequence + 1)
        state = self._turn_state
        output_invalidation_epoch: OutputEpoch | None = None
        if state is not None:
            previous_epoch = state.epoch
            stamp = ClockStamp(
                MonotonicNs(time.monotonic_ns()),
                WallNs(time.time_ns()),
                self._sample_watermark,
            )
            if started:
                source_connection = connection if connection is not None else state.connection
                event = VoiceStarted(self._vad_edge_sequence, source_connection, stamp)
            else:
                event = VoiceStopped(self._vad_edge_sequence, state.cycle, stamp)
            transition = advance(state, event)
            if started and transition.invalid is None and transition.state.epoch != previous_epoch:
                output_invalidation_epoch = previous_epoch
            if started:
                self._pending_false_cut_input = None
                if (
                    output_invalidation_epoch is not None
                    and transition.invalid is None
                    and transition.state.epoch != previous_epoch
                ):
                    if self._response_recovery.suspended is not None:
                        self._response_recovery.invalidate()
                    self._suspend_response_before_cut(transition.state)
            self._turn_state = transition.state
            self._output_epoch = transition.state.epoch
            self._user_vad_speaking = transition.state.speaking
            if transition.state.turn != state.turn:
                self._ambiguity_deadline = None
                self._ambiguity_turn = None
                self._clarification_issued = False
                self._answer_accepted = False
            if transition.invalid is not None:
                self._emit(
                    "vad_edge_rejected",
                    decision="suppress",
                    reason=transition.invalid.value,
                )
        else:
            self._user_vad_speaking = started
        cycle = self._turn_state.cycle if self._turn_state is not None else None
        identity = VadEdgeIdentity(self._vad_edge_sequence, cycle, self._sample_watermark)
        self._emit(
            "vad_edge_stamped",
            decision="request",
            reason="voice_started" if started else "voice_stopped",
        )
        if output_invalidation_epoch is not None:
            await self._release_output_owners(output_invalidation_epoch, "voice_started")
        if not started:
            await self.expire_ambiguity_window()
            await self._try_resume_pending_false_cut()
        return identity

    def advance_input_sample_watermark(self, sample_frames: int) -> None:
        self._sample_watermark = SampleIndex(self._sample_watermark + sample_frames)

    async def admit_source_transcription(self, frame: Frame) -> bool:
        """Validate provider output against its immutable source receiver binding."""
        if (
            not self._source_cycle_admission
            or not self.uses_contextual_input_policy
            or not isinstance(frame, (InterimTranscriptionFrame, TranscriptionFrame))
        ):
            return True
        binding = frame.metadata.get(STT_RECEIVER_BINDING_METADATA_KEY)
        state = self._turn_state
        if not isinstance(binding, SttReceiverBinding) or state is None or (
            binding.source.scope != state.scope
            or binding.source.connection != state.connection
            or binding.source.cycle != state.cycle
            or binding.connection_generation != self._connection_generation
        ):
            self._emit(
                "source_transcription_rejected",
                cause="voice",
                decision="suppress",
                reason="missing_or_stale_receiver_binding",
            )
            return False
        if isinstance(frame, InterimTranscriptionFrame):
            return True

        segment = frame.metadata.get(SOURCE_FINAL_SEGMENT_METADATA_KEY)
        if not isinstance(segment, FinalSegment) or (
            segment.connection != binding.source.connection
            or segment.cycle != binding.source.cycle
            or segment.text != frame.text
        ):
            self._emit(
                "source_transcription_rejected",
                cause="voice",
                decision="suppress",
                reason="missing_or_mismatched_final_identity",
            )
            return False
        transition = advance(state, segment)
        if transition.invalid is not None:
            match transition.invalid:
                case InvalidReason.BUFFER_OVERFLOW:
                    if (
                        transition.state.abstained
                        and transition.state.epoch != state.epoch
                    ):
                        self._turn_state = transition.state
                        self._output_epoch = transition.state.epoch
                        await self._release_output_owners(
                            state.epoch,
                            "source_buffer_overflow",
                        )
                case (
                    InvalidReason.DUPLICATE_EDGE
                    | InvalidReason.STALE_CYCLE
                    | InvalidReason.STALE_CONNECTION
                    | InvalidReason.STALE_SEGMENT
                    | InvalidReason.STALE_REVISION
                    | InvalidReason.STALE_EPOCH
                    | InvalidReason.TURN_CLOSED
                ):
                    pass
                case unreachable:
                    assert_never(unreachable)
            self._emit(
                "source_transcription_rejected",
                cause="voice",
                decision="suppress",
                reason=transition.invalid.value,
            )
            return False
        previous_epoch = state.epoch
        self._turn_state = transition.state
        self._output_epoch = transition.state.epoch
        self._candidate_segment_sequence = segment.sequence
        if transition.state.epoch != previous_epoch:
            await self._release_output_owners(previous_epoch, "late_source_final")
        return True

    async def preempt_for_input(self, decision: InputPolicyResult) -> None:
        """Invalidate output ownership and clear it before a selected input interrupts Pipecat."""
        if not self._is_admitted_input(decision) or decision is self._preempted_candidate_decision:
            return
        self._preempted_candidate_decision = decision
        self._ambiguity_deadline = None
        self._ambiguity_turn = None
        self._ambiguity_raw_input = ""
        self._clarification_issued = False
        self._pending_false_cut_input = None
        await self._invalidate_output(f"input_{decision.intent.value}")

    async def observe_candidate_input(
        self,
        decision: InputPolicyResult,
        frame: TranscriptionFrame,
    ) -> bool:
        """Commit the actual selected strategy outcome once for this transcript frame."""
        if (
            self._candidate_input_strategy is None
            or frame.id == self._last_candidate_frame_id
        ):
            return False
        self._last_candidate_frame_id = frame.id
        match decision.intent:
            case InputIntent.ACCOMPANIMENT:
                self._emit(
                    "contextual_input",
                    cause="voice",
                    decision="suppress",
                    reason=decision.reason.value,
                )
                if self._response_recovery.suspended is not None:
                    self._pending_false_cut_input = decision
                    await self._try_resume_pending_false_cut()
                self._notify_candidate_input_settled(False)
                return False
            case InputIntent.NOISE:
                self._emit(
                    "contextual_input",
                    cause="voice",
                    decision="suppress",
                    reason=decision.reason.value,
                )
                if self._response_recovery.suspended is not None:
                    self._pending_false_cut_input = decision
                    await self._try_resume_pending_false_cut()
                self._notify_candidate_input_settled(False)
                return False
            case InputIntent.AMBIGUOUS:
                self._response_recovery.invalidate()
                self._pending_false_cut_input = None
                self._remember_ambiguity(decision)
                await self.expire_ambiguity_window()
                self._notify_candidate_input_settled(False)
                return False
            case InputIntent.ANSWER | InputIntent.NEW_REQUEST | InputIntent.STOP | InputIntent.WAIT:
                await self.preempt_for_input(decision)
                self._answer_accepted = decision.intent is InputIntent.ANSWER
                if not self._source_cycle_admission:
                    self._record_candidate_segment(decision.raw_input)
                self._emit(
                    "contextual_input",
                    cause="voice",
                    decision="request",
                    reason=decision.reason.value,
                )
                self._notify_candidate_input_settled(True)
                return True
            case unreachable:
                assert_never(unreachable)

    def _notify_candidate_input_settled(self, admitted: bool) -> None:
        if self.on_candidate_input_settled is not None:
            self.on_candidate_input_settled(admitted)

    async def expire_ambiguity_window(self) -> bool:
        """Issue the episode's clarification only after its window and VAD speech end."""
        if (
            self._ambiguity_deadline is None
            or self._clarification_issued
            or not self._has_vad_lifecycle
            or time.monotonic() < self._ambiguity_deadline
            or self._user_vad_speaking
            or (self._turn_state is not None and self._turn_state.speaking)
        ):
            return False
        self._clarification_issued = True
        epoch = await self._invalidate_output("clarification")
        request = ClarificationRequest(
            turn=self._turn_state.turn if self._turn_state is not None else None,
            cycle=self._turn_state.cycle if self._turn_state is not None else None,
            revision=self._turn_state.revision if self._turn_state is not None else None,
            output_epoch=epoch,
            raw_input=self._ambiguity_raw_input,
        )
        self._emit("clarification_ready", cause="voice", decision="request")
        if self.on_clarification_ready is not None:
            maybe_result = self.on_clarification_ready(request)
            if isinstance(maybe_result, Awaitable):
                await maybe_result
        return True

    def stamp_generation_frame(self, frame: LLMContextFrame, lease: OutputLease) -> bool:
        """Attach an unexpired callback lease before a context control enters the LLM."""
        if (
            lease != self._queued_output_lease
            or not self._owns_output_lease(lease, require_context_revision=True)
        ):
            return False
        frame.metadata[_OUTPUT_LEASE_METADATA_KEY] = lease
        return True

    def stamp_queued_generation_frame(self, frame: LLMContextFrame) -> bool:
        lease = self._queued_output_lease
        return lease is not None and self.stamp_generation_frame(frame, lease)

    @staticmethod
    def output_lease_for_frame(frame: Frame) -> OutputLease | None:
        value = frame.metadata.get(_OUTPUT_LEASE_METADATA_KEY)
        return value if isinstance(value, OutputLease) else None

    @staticmethod
    def vad_edge_identity_for_frame(frame: Frame) -> VadEdgeIdentity | None:
        value = frame.metadata.get(_VAD_EDGE_METADATA_KEY)
        return value if isinstance(value, VadEdgeIdentity) else None

    def accept_local_vad_edge(self, frame: Frame) -> bool:
        if not isinstance(frame, (VADUserStartedSpeakingFrame, VADUserStoppedSpeakingFrame)):
            return True
        identity = self.vad_edge_identity_for_frame(frame)
        if identity is None:
            if self.uses_contextual_input_policy and self._turn_state is not None:
                self._emit(
                    "untagged_vad_edge_rejected",
                    decision="suppress",
                    reason="missing_edge_identity",
                )
                return False
            return True
        if identity.edge <= self._last_processed_vad_edge:
            self._emit(
                "stale_vad_edge",
                decision="suppress",
                reason="duplicate_or_out_of_order_edge",
            )
            return False
        self._last_processed_vad_edge = identity.edge
        return True

    @staticmethod
    def _is_admitted_input(decision: InputPolicyResult) -> bool:
        match decision.intent:
            case InputIntent.ANSWER | InputIntent.NEW_REQUEST | InputIntent.STOP | InputIntent.WAIT:
                return True
            case InputIntent.ACCOMPANIMENT | InputIntent.AMBIGUOUS | InputIntent.NOISE:
                return False
            case unreachable:
                assert_never(unreachable)

    def _remember_ambiguity(self, decision: InputPolicyResult) -> None:
        turn = self._turn_state.turn if self._turn_state is not None else None
        if self._clarification_issued and turn == self._ambiguity_turn:
            return
        if self._ambiguity_deadline is None or turn != self._ambiguity_turn:
            self._ambiguity_deadline = time.monotonic() + _CLARIFICATION_WINDOW_SECONDS
            self._ambiguity_turn = turn
        self._ambiguity_raw_input = decision.raw_input
        self._emit(
            "clarification_waiting",
            cause="voice",
            decision="suppress",
            reason=decision.reason.value,
        )

    def _record_candidate_segment(self, text: str) -> None:
        state = self._turn_state
        if state is None:
            return
        self._candidate_segment_sequence = SegmentSequence(self._candidate_segment_sequence + 1)
        transition = advance(
            state,
            FinalSegment(
                state.connection,
                state.cycle,
                self._candidate_segment_sequence,
                text,
            ),
        )
        self._turn_state = transition.state
        self._output_epoch = transition.state.epoch
        if transition.invalid is not None:
            self._emit(
                "candidate_segment_rejected",
                cause="voice",
                decision="suppress",
                reason=transition.invalid.value,
            )

    def _commit_candidate_turn(self) -> bool:
        state = self._turn_state
        if (
            state is None
            or state.speaking
            or state.abstained
            or not any(segment.text.strip() for segment in state.segments)
        ):
            self._emit(
                "candidate_turn_not_committed",
                cause="voice",
                decision="suppress",
                reason="speech_open_or_text_unusable",
            )
            return False
        commit_key = (state.turn, state.revision)
        if state.committed or commit_key == self._candidate_commit_key:
            self._emit(
                "candidate_turn_commit_deduped",
                cause="voice",
                decision="dedupe",
                reason="same_turn_revision",
            )
            return False
        transition = advance(state, CommitTurn(state.turn, state.revision))
        if transition.invalid is not None:
            self._emit(
                "candidate_turn_not_committed",
                cause="voice",
                decision="suppress",
                reason=transition.invalid.value,
            )
            return False
        self._turn_state = transition.state
        self._candidate_commit_key = commit_key
        return True

    def admit_idle_output(
        self,
        kind: IdleOutputKind,
        text: str,
    ) -> IdleOutputAdmission | None:
        """Admit one candidate idle utterance under a unique call-owned lease."""
        state = self._turn_state
        is_conversational = kind in (IdleOutputKind.EMPTY_RESPONSE, IdleOutputKind.CLARIFICATION)
        if (
            not self.uses_contextual_input_policy
            or self._closed
            or self._terminal_output_sealed
            or self._idle_output_admission is not None
            or self._user_vad_speaking
            or state is None
            or state.speaking
            or state.abstained
            or not text.strip()
        ):
            return None
        if not is_conversational and (
            self._active_generation
            or self._bot_speaking
            or self._started_output_lease is not None
            or self._queued_output_lease is not None
            or self._pending_causes
        ):
            return None
        episode_id = self._idle_episode_id or IdleEpisodeId(uuid4().hex)
        output_id = IdleOutputId(uuid4().hex)
        lease = OutputLease(
            self._generation,
            self._context_revision,
            self._output_epoch,
            state.turn,
            state.cycle,
            state.revision,
            output_id,
        )
        admission = IdleOutputAdmission(episode_id, output_id, kind, text, lease)
        self._idle_episode_id = episode_id
        self._idle_output_admission = admission
        self._terminal_output_sealed = kind is IdleOutputKind.GOODBYE
        if self.on_idle_output_admitted is not None:
            self.on_idle_output_admitted(admission)
        return admission

    def owns_idle_output(self, admission: IdleOutputAdmission) -> bool:
        return (
            not self._closed
            and admission == self._idle_output_admission
            and admission.lease.output_epoch == self._output_epoch
            and admission.lease.context_revision == self._context_revision
        )

    def idle_output_admission_for_id(
        self,
        output_id: IdleOutputId,
    ) -> IdleOutputAdmission | None:
        admission = self._idle_output_admission
        if admission is not None and admission.output_id == output_id:
            return admission
        return None

    def complete_idle_output(self, admission: IdleOutputAdmission) -> bool:
        if admission != self._idle_output_admission:
            return False
        self._idle_output_admission = None
        if self._started_output_lease == admission.lease:
            self._started_output_lease = None
            self._bot_speaking = False
            self._bot_stopped_at = time.monotonic()
        if admission.kind is IdleOutputKind.GOODBYE:
            self._idle_episode_id = None
        if self.on_idle_output_completed is not None:
            self.on_idle_output_completed(admission)
        return True

    def revoke_idle_output(
        self,
        admission: IdleOutputAdmission,
        *,
        reopen_terminal: bool,
    ) -> bool:
        if admission != self._idle_output_admission:
            return False
        self._revoke_idle_output(reopen_terminal=reopen_terminal)
        return True

    def cancel_idle_output(self, admission: IdleOutputAdmission) -> bool:
        return self.revoke_idle_output(admission, reopen_terminal=False)

    def _revoke_idle_output(self, *, reopen_terminal: bool) -> None:
        admission = self._idle_output_admission
        self._idle_output_admission = None
        self._idle_episode_id = None
        if reopen_terminal:
            self._terminal_output_sealed = False
        if admission is not None and self.on_idle_output_revoked is not None:
            self.on_idle_output_revoked(admission)

    async def _invalidate_output(self, reason: str) -> OutputEpoch:
        previous_epoch = self._output_epoch
        state = self._turn_state
        if state is None:
            self._output_epoch = OutputEpoch(self._output_epoch + 1)
        else:
            transition = advance(state, InvalidateOutput(state.epoch))
            self._turn_state = transition.state
            self._output_epoch = transition.state.epoch
        await self._release_output_owners(previous_epoch, reason)
        return self._output_epoch

    async def _release_output_owners(
        self,
        previous_epoch: OutputEpoch,
        reason: str,
    ) -> None:
        self._revoke_idle_output(reopen_terminal=not self._closed)
        preserve_cut = (
            reason == "voice_started"
            and self._response_recovery_matches_cut_state(self._turn_state)
        )
        if not preserve_cut:
            self._response_recovery.invalidate()
            self._pending_false_cut_input = None
        self._active_generation = False
        self._bot_speaking = False
        self._bot_stopped_at = time.monotonic()
        self._queued_generation_revision = -1
        self._active_output_lease = None
        self._started_output_lease = None
        self._queued_output_lease = None
        invalidation = OutputInvalidation(previous_epoch, self._output_epoch, reason)
        self._emit(
            "output_invalidated",
            decision="suppress",
            reason=reason,
        )
        if self.on_output_invalidated is not None:
            maybe_result = self.on_output_invalidated(invalidation)
            if isinstance(maybe_result, Awaitable):
                await maybe_result
        if preserve_cut and not self._response_recovery_epoch_ready(self._output_epoch):
            self._response_recovery.invalidate()
            self._pending_false_cut_input = None

    def _response_recovery_matches_cut_state(self, state: TurnState | None) -> bool:
        suspended = self._response_recovery.suspended
        cut_state = suspended.cut_state if suspended is not None else None
        return (
            state is not None
            and cut_state is not None
            and state.scope == cut_state.scope
            and state.turn == cut_state.turn
            and state.cycle == cut_state.cycle
            and state.connection == cut_state.connection
            and state.epoch == cut_state.epoch
        )

    def _response_recovery_epoch_ready(self, epoch: OutputEpoch) -> bool:
        del epoch
        return True

    def _suspend_response_before_cut(self, cut_state: TurnState) -> None:
        del cut_state

    def _capture_response_before_cut(
        self,
        snapshot: LedgerSnapshot,
        cut_state: TurnState,
    ) -> None:
        state = self._turn_state
        if state is None or self._context is None:
            return
        intent_context = "".join(segment.text for segment in state.segments)
        result = self._response_recovery.suspend_active_response(
            snapshot,
            cut_state,
            self._response_recovery_authority(),
            intent_context,
        )
        if isinstance(result, ResumeUnavailable):
            self._emit("resume_unavailable", decision="suppress", reason=result.reason.value)

    def _owns_output_lease(
        self,
        lease: OutputLease,
        *,
        require_context_revision: bool,
    ) -> bool:
        if require_context_revision and lease.context_revision != self._context_revision:
            return False
        if lease.idle_output_id is not None:
            admission = self._idle_output_admission
            return (
                admission is not None
                and admission.lease == lease
                and self.owns_idle_output(admission)
            )
        if self._active_output_lease == lease:
            return (
                lease.output_epoch == self._output_epoch
                or self._started_output_lease == lease
            )
        if lease.output_epoch != self._output_epoch:
            return False
        state = self._turn_state
        if state is not None and (
            lease.turn != state.turn
            or lease.cycle != state.cycle
            or lease.revision != state.revision
        ):
            return False
        if self._queued_output_lease == lease:
            return lease.generation == self._generation + 1
        return self._active_output_lease == lease and lease.generation == self._generation

    def owns_output_lease(
        self,
        lease: OutputLease,
        *,
        require_context_revision: bool = False,
    ) -> bool:
        return self._owns_output_lease(
            lease,
            require_context_revision=require_context_revision,
        )

    def _tool_result_is_current(self, state: _ToolState) -> bool:
        if self._candidate_input_strategy is None:
            return True
        lease = state.output_lease
        return lease is not None and self._owns_output_lease(
            lease,
            require_context_revision=False,
        )

    @property
    def context_revision(self) -> int:
        return self._context_revision

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def can_push_continuation(self) -> bool:
        return not self._closed and not self._active_generation and not self._bot_speaking

    @property
    def has_pending_voice_cause(self) -> bool:
        return "voice" in self._pending_causes

    @property
    def is_bot_speaking(self) -> bool:
        return self._bot_speaking

    @property
    def was_bot_speaking_recently(self) -> bool:
        return (
            self._bot_stopped_at is not None
            and time.monotonic() - self._bot_stopped_at <= _POST_SPEECH_BACKCHANNEL_GRACE_SECONDS
        )

    def record_transcribed_backchannel_suppressed(self) -> None:
        if self._closed:
            return
        self._emit(
            "transcribed_backchannel_suppressed",
            cause="voice",
            decision="suppress",
            reason="backchannel_during_bot_speech",
        )

    def record_ambiguous_ack_suppressed(self) -> None:
        if self._closed:
            return
        self._emit(
            "ambiguous_ack_suppressed",
            cause="voice",
            decision="suppress",
            reason="isolated_ack_during_bot_speech",
        )

    def close(self) -> None:
        self._closed = True
        self._revoke_idle_output(reopen_terminal=False)
        self._response_recovery.invalidate()
        self._pending_false_cut_input = None
        self._pending_causes.clear()
        self._pending_input_ids.clear()
        self._pending_tool_call_ids.clear()
        self._tools.clear()
        self._pending_tool_results.clear()
        self._observed_llm_output_start_frame_keys.clear()
        self._observed_llm_output_end_frame_keys.clear()
        self._last_candidate_frame_id = None
        self._candidate_input_strategy = None
        self._ambiguity_deadline = None
        self._ambiguity_raw_input = ""
        self._active_output_lease = None
        self._queued_output_lease = None

    async def submit_dtmf(self, payload: dict[str, Any]) -> bool:
        """Append a valid DTMF input as a user message and request one generation."""

        if self._closed or self._context is None:
            return False
        digits = str(payload.get("digits") or "")
        terminator = str(payload.get("terminator") or "")
        raw = str(payload.get("raw") or digits + terminator)
        if (
            not digits
            or not digits.isdecimal()
            or len(digits) > 32
            or terminator not in {"", "#"}
            or any(character not in "0123456789#" for character in raw)
            or (terminator == "#" and not raw.endswith("#"))
        ):
            self._emit("dtmf_ignored", cause="digits", decision="suppress", reason="invalid")
            return False
        self._revoke_idle_output(reopen_terminal=True)
        content = (
            "Entrada pelo teclado telefonico recebida: "
            f"raw={raw!r}, digitos={digits!r}, terminador={terminator!r}."
        )
        self._context.add_message({"role": "user", "content": content})
        self._context_revision += 1
        self._response_recovery.invalidate()
        self._pending_false_cut_input = None
        input_id = self._next_input_id("dtmf")
        self._pending_causes.add("digits")
        self._append_unique(self._pending_input_ids, input_id)
        self._emit(
            "dtmf_submitted",
            cause="digits",
            decision="request",
            input_ids=(input_id,),
            causes=("digits",),
        )
        await self._drain_generation_if_ready()
        return True

    def in_progress_frame_for_tool(
        self,
        *,
        function_name: str,
        tool_call_id: str,
        arguments: Any,
    ) -> FunctionCallInProgressFrame:
        state = self._tools.get(tool_call_id)
        if state is None:
            return FunctionCallInProgressFrame(function_name, tool_call_id, arguments)
        frame = FunctionCallInProgressFrame(
            state.function_name,
            state.tool_call_id,
            arguments,
            cancel_on_interruption=state.cancel_on_interruption,
            group_id=state.group_id,
        )
        if state.output_lease is not None:
            frame.metadata[_OUTPUT_LEASE_METADATA_KEY] = state.output_lease
        return frame

    def record_tool_started(self, frame: FunctionCallInProgressFrame) -> None:
        if self._closed:
            return
        state = self._tools.get(frame.tool_call_id)
        if state is None:
            state = _ToolState(
                function_name=frame.function_name,
                tool_call_id=frame.tool_call_id,
                group_id=frame.group_id,
                cancel_on_interruption=frame.cancel_on_interruption,
                started_at=time.monotonic(),
            )
            self._tools[frame.tool_call_id] = state
        else:
            state.function_name = frame.function_name
            state.group_id = frame.group_id
            state.cancel_on_interruption = frame.cancel_on_interruption
            state.started_at = time.monotonic()
        output_lease = self.output_lease_for_frame(frame)
        if output_lease is not None:
            state.output_lease = output_lease
        pending_result = self._pending_tool_results.pop(frame.tool_call_id, None)
        if pending_result is not None:
            mode, kind, silent_success, is_final = pending_result
            state.response_mode = mode
            state.result_kind = kind
            state.silent_success = silent_success
            state.final = is_final
        self._emit(
            "tool_started",
            tool_call_id=frame.tool_call_id,
            function_name=frame.function_name,
            group_id=frame.group_id,
        )

    def properties_for_tool_result(
        self,
        *,
        function_name: str,
        tool_call_id: str,
        result: Any,
        response_mode: str = "normal",
        is_final: bool = True,
        origin: str | None = None,
        execution_result: dict[str, Any] | None = None,
        arguments: dict[str, Any] | None = None,
    ) -> FunctionCallResultProperties:
        mode: ResponseMode = (
            "silent_on_success" if response_mode == "silent_on_success" else "normal"
        )
        kind = _result_kind(result, is_final=is_final)
        if (
            kind == "uncertain"
            and mode == "normal"
            and execution_result is not None
            and not _has_explicit_result_status(result)
        ):
            execution_kind = _result_kind(execution_result, is_final=is_final)
            if execution_kind in {"success", "error"}:
                kind = execution_kind
        state = self._tools.get(tool_call_id)
        if state is not None:
            state.response_mode = mode
            state.result_kind = kind
            state.final = is_final

        silent_success = is_final and mode == "silent_on_success" and kind == "success"
        if state is not None:
            state.silent_success = silent_success
        else:
            self._pending_tool_results[tool_call_id] = (mode, kind, silent_success, is_final)

        run_llm = False if silent_success else None
        self._emit_tool_receipt(
            function_name=function_name,
            tool_call_id=tool_call_id,
            result=result,
            response_mode=mode,
            result_kind=kind,
            origin=origin,
            execution_result=execution_result,
            arguments=arguments,
        )
        self._emit(
            "tool_result_classified",
            cause="tool_result",
            tool_call_id=tool_call_id,
            function_name=function_name,
            group_id=state.group_id if state else None,
            response_mode=mode,
            result_kind=kind,
            decision="suppress" if silent_success else "request",
            origin=origin,
        )
        if self._closed:
            return FunctionCallResultProperties(
                run_llm=False,
                is_final=is_final,
                on_context_updated=None,
            )
        return FunctionCallResultProperties(
            run_llm=run_llm,
            is_final=is_final,
            on_context_updated=lambda: self.on_tool_context_updated(
                function_name=function_name,
                tool_call_id=tool_call_id,
            ),
        )

    def prepare_function_result(
        self,
        frame: FunctionCallResultFrame,
    ) -> Callable[[], Awaitable[None]] | None:
        """Prepare continuation metadata before Pipecat decides whether to run the LLM."""

        properties = frame.properties
        callback = properties.on_context_updated if properties is not None else None
        if properties is not None and properties.is_final is False:
            frame.properties = FunctionCallResultProperties(
                run_llm=False,
                is_final=False,
                on_context_updated=None,
            )
            return callback

        state = self._tools.get(frame.tool_call_id)
        if state is None:
            if properties is not None:
                frame.properties = FunctionCallResultProperties(
                    run_llm=properties.run_llm,
                    is_final=properties.is_final,
                    on_context_updated=None,
                )
            return callback

        if not self._tool_result_is_current(state):
            self._emit(
                "stale_tool_result",
                cause="tool_result",
                tool_call_id=frame.tool_call_id,
                function_name=frame.function_name,
                group_id=state.group_id,
                result_kind=state.result_kind,
                decision="suppress",
                reason="output_lease_expired",
            )
        elif state.silent_success:
            if state.group_id and self._group_seen_normal[state.group_id]:
                self._pending_causes.add("tool_result")
                self._append_unique(self._pending_tool_call_ids, frame.tool_call_id)
                self._emit(
                    "silent_mixed_group_forced",
                    cause="tool_result",
                    tool_call_id=frame.tool_call_id,
                    function_name=frame.function_name,
                    group_id=state.group_id,
                    response_mode=state.response_mode,
                    result_kind=state.result_kind,
                    decision="request",
                    reason="mixed_group",
                )
        else:
            if state.group_id:
                self._group_seen_normal[state.group_id] = True
            self._pending_causes.add("tool_result")
            self._append_unique(self._pending_tool_call_ids, frame.tool_call_id)

        if properties is not None:
            frame.properties = FunctionCallResultProperties(
                run_llm=False,
                is_final=properties.is_final,
                on_context_updated=None,
            )
        return callback

    async def on_tool_context_updated(self, *, function_name: str, tool_call_id: str) -> None:
        if self._closed:
            return
        self._context_revision += 1
        self._response_recovery.invalidate()
        self._pending_false_cut_input = None
        state = self._tools.get(tool_call_id)
        if state and state.silent_success and self.on_silent_complete:
            payload = {
                "function_name": function_name,
                "tool_call_id": tool_call_id,
                "group_id": state.group_id,
            }
            maybe_result = self.on_silent_complete(payload)
            if isinstance(maybe_result, Awaitable):
                await maybe_result
        self._emit(
            "tool_context_updated",
            cause="tool_result",
            tool_call_id=tool_call_id,
            function_name=function_name,
            group_id=state.group_id if state else None,
            response_mode=state.response_mode if state else None,
            result_kind=state.result_kind if state else None,
        )

    def has_pending_group_sibling(self, *, group_id: str | None, exclude_tool_call_id: str) -> bool:
        if group_id is None:
            return False
        return any(
            state.group_id == group_id
            and state.tool_call_id != exclude_tool_call_id
            and not state.context_completed
            for state in self._tools.values()
        )

    def after_function_result_context_update(
        self,
        frame: FunctionCallResultFrame,
        *,
        has_pending_group_siblings: bool = False,
        context_revision_already_counted: bool = False,
    ) -> bool:
        """Return whether the adapter should force a continuation after Pipecat handling."""

        if self._closed:
            return False
        state = self._tools.get(frame.tool_call_id)
        if not state:
            return False
        if not context_revision_already_counted:
            self._context_revision += 1
        if frame.properties and frame.properties.is_final is False:
            self._emit(
                "intermediate_result",
                cause="tool_result",
                tool_call_id=frame.tool_call_id,
                function_name=frame.function_name,
                group_id=state.group_id,
                result_kind="intermediate",
                decision="suppress",
            )
            return False
        state.context_completed = True
        if not self._tool_result_is_current(state):
            self._emit(
                "stale_tool_result",
                cause="tool_result",
                tool_call_id=frame.tool_call_id,
                function_name=frame.function_name,
                group_id=state.group_id,
                result_kind=state.result_kind,
                decision="suppress",
                reason="output_lease_expired",
            )
            return False
        if not state.silent_success:
            state.continuation_requested = True
            return not has_pending_group_siblings
        if state.group_id and self._group_seen_normal[state.group_id]:
            state.continuation_requested = True
            return not has_pending_group_siblings
        self._emit(
            "silent_success_suppressed",
            cause="tool_result",
            tool_call_id=frame.tool_call_id,
            function_name=frame.function_name,
            group_id=state.group_id,
            response_mode=state.response_mode,
            result_kind=state.result_kind,
            decision="suppress",
        )
        return False

    def observe_generation_request(self, frame: LLMContextFrame) -> bool:
        """Return False to drop duplicate context frames for the same update."""

        if self._closed:
            return False
        if self.uses_contextual_input_policy:
            return self._admit_candidate_generation(frame)
        frame_id = id(frame.context)
        if (
            frame_id == self._last_context_frame_id
            and self._context_revision == self._last_generation_revision
            and not self._pending_causes
        ):
            self._emit("generation_deduped", decision="dedupe", reason="same_context")
            return False
        if not self._pending_causes:
            self._emit("generation_deduped", decision="dedupe", reason="no_pending_cause")
            return False
        self._last_context_frame_id = frame_id
        self._last_generation_revision = self._context_revision
        self._queued_generation_revision = -1
        cause = "tool_result" if "tool_result" in self._pending_causes else None
        if cause is None and "digits" in self._pending_causes:
            cause = "digits"
        if cause is None:
            cause = "voice"
        causes = tuple(sorted(self._pending_causes))
        input_ids = tuple(self._pending_input_ids)
        tool_call_ids = tuple(self._pending_tool_call_ids)
        self._pending_causes.clear()
        self._pending_input_ids.clear()
        self._pending_tool_call_ids.clear()
        self._generation += 1
        self._active_generation = True
        self._emit(
            "generation_requested",
            cause=cause,
            decision="request",
            generation=self._generation,
            causes=causes,
            input_ids=input_ids,
            tool_call_ids=tool_call_ids,
        )
        return True

    def _admit_candidate_generation(self, frame: LLMContextFrame) -> bool:
        lease = self.output_lease_for_frame(frame)
        if (
            lease is None
            or lease != self._queued_output_lease
            or not self._owns_output_lease(lease, require_context_revision=True)
            or not self._pending_causes
        ):
            self._emit(
                "stale_generation_control",
                decision="suppress",
                reason="missing_or_expired_lease",
            )
            return False
        key = (
            int(lease.turn) if lease.turn is not None else 0,
            int(lease.revision) if lease.revision is not None else 0,
            lease.context_revision,
            int(lease.output_epoch),
        )
        if key == self._last_candidate_admission:
            self._emit("generation_deduped", decision="dedupe", reason="same_turn_revision")
            return False
        self._last_candidate_admission = key
        self._last_context_frame_id = id(frame.context)
        self._last_generation_revision = self._context_revision
        self._queued_generation_revision = -1
        self._queued_output_lease = None
        self._active_output_lease = lease
        self._started_output_lease = None
        self._generation = lease.generation
        self._active_generation = True
        cause = "tool_result" if "tool_result" in self._pending_causes else None
        if cause is None and "digits" in self._pending_causes:
            cause = "digits"
        if cause is None:
            cause = "voice"
        causes = tuple(sorted(self._pending_causes))
        input_ids = tuple(self._pending_input_ids)
        tool_call_ids = tuple(self._pending_tool_call_ids)
        self._pending_causes.clear()
        self._pending_input_ids.clear()
        self._pending_tool_call_ids.clear()
        self._emit(
            "generation_requested",
            cause=cause,
            decision="request",
            generation=self._generation,
            causes=causes,
            input_ids=input_ids,
            tool_call_ids=tool_call_ids,
        )
        return True

    async def observe_frame(self, frame: Frame) -> bool:
        if self._last_observed_frame is not None and self._last_observed_frame() is frame:
            return True
        if self.uses_contextual_input_policy and isinstance(
            frame,
            (
                LLMFullResponseStartFrame,
                LLMFullResponseEndFrame,
                BotStartedSpeakingFrame,
                BotStoppedSpeakingFrame,
                LLMTextFrame,
            ),
        ):
            lease = self.output_lease_for_frame(frame)
            if lease is None or not self._owns_output_lease(
                lease,
                require_context_revision=False,
            ):
                self._emit(
                    "stale_output_control",
                    decision="suppress",
                    reason="missing_or_expired_lease",
                )
                return False
        frame_key = self._stable_frame_key(frame)
        if (
            isinstance(frame, LLMFullResponseStartFrame)
            and frame_key in self._observed_llm_output_start_frame_keys
        ):
            return True
        if (
            isinstance(frame, LLMFullResponseEndFrame)
            and frame_key in self._observed_llm_output_end_frame_keys
        ):
            return True
        self._last_observed_frame = weakref.ref(frame)
        if isinstance(frame, LLMContextAssistantTurnFrame):
            self._last_bot_utterance = frame.text
            self._answer_accepted = False
        if self.uses_contextual_input_policy and isinstance(
            frame,
            (LLMFullResponseStartFrame, BotStartedSpeakingFrame),
        ):
            self._started_output_lease = self.output_lease_for_frame(frame)
        elif self.uses_contextual_input_policy and isinstance(frame, BotStoppedSpeakingFrame):
            self._started_output_lease = None
        if isinstance(frame, LLMFullResponseStartFrame):
            self._active_generation = True
        elif isinstance(frame, LLMFullResponseEndFrame):
            self._active_generation = False
        elif isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
            self._bot_stopped_at = None
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
            self._bot_stopped_at = time.monotonic()
        await self._drain_generation_if_ready()
        return True

    async def observe_llm_output_frame(self, frame: Frame) -> bool:
        if isinstance(frame, FunctionCallInProgressFrame):
            lease = self.output_lease_for_frame(frame)
            if self.uses_contextual_input_policy and (
                lease is None or not self._owns_output_lease(lease, require_context_revision=False)
            ):
                self._emit(
                    "stale_tool_control",
                    decision="suppress",
                    reason="missing_or_expired_lease",
                )
                return False
            self.record_tool_started(frame)
            return True
        if not await self.observe_frame(frame):
            return False
        if self.uses_contextual_input_policy:
            lease = self.output_lease_for_frame(frame)
            if lease is not None:
                if isinstance(frame, LLMFullResponseStartFrame):
                    self._response_recovery.begin_response(lease)
                elif isinstance(frame, LLMTextFrame):
                    self._response_recovery.observe_text(lease, frame.text)
                elif isinstance(frame, LLMFullResponseEndFrame):
                    self._response_recovery.finish_response(lease)
        frame_key = self._stable_frame_key(frame)
        if isinstance(frame, LLMFullResponseStartFrame):
            self._observed_llm_output_start_frame_keys.add(frame_key)
        elif isinstance(frame, LLMFullResponseEndFrame):
            self._observed_llm_output_end_frame_keys.add(frame_key)
        return True

    def observe_response_output_frame(
        self,
        frame: Frame,
        samples: SampleRange | None,
    ) -> None:
        if not self.uses_contextual_input_policy:
            return
        self._response_recovery.observe_output_frame(
            frame,
            self.output_lease_for_frame(frame),
            samples,
        )

    @staticmethod
    def _stable_frame_key(frame: Frame) -> tuple[type[Frame], int]:
        return (type(frame), int(frame.id))

    async def on_user_context_updated(self, *, request_generation: bool = True) -> None:
        if self.uses_contextual_input_policy and not self._commit_candidate_turn():
            return
        self._context_revision += 1
        self._response_recovery.invalidate()
        self._pending_false_cut_input = None
        input_id = self._next_input_id("user")
        self._pending_causes.add("voice")
        self._append_unique(self._pending_input_ids, input_id)
        self._emit(
            "user_context_updated",
            cause="voice",
            decision="request",
            input_ids=(input_id,),
            causes=("voice",),
        )
        if request_generation or self.uses_contextual_input_policy:
            await self._drain_generation_if_ready()

    async def prepare_generation_if_ready(self) -> None:
        """Reserve at most one current output lease for the pending call context."""
        await self._drain_generation_if_ready()

    async def _drain_generation_if_ready(self) -> None:
        if (
            self._closed
            or self._terminal_output_sealed
            or not self._pending_causes
            or self._active_generation
            or self._bot_speaking
            or self.on_generation_ready is None
            or self._queued_generation_revision >= 0
        ):
            return
        state = self._turn_state if self.uses_contextual_input_policy else None
        if self.uses_contextual_input_policy and (
            state is None or state.speaking or state.abstained or not state.committed
        ):
            return
        causes = sorted(self._pending_causes)
        input_ids = tuple(self._pending_input_ids)
        tool_call_ids = tuple(self._pending_tool_call_ids)
        generation = self._generation + 1
        payload: dict[str, Any] = {
            "causes": causes,
            "context_revision": self._context_revision,
            "generation": generation,
            "input_ids": list(input_ids),
            "tool_call_ids": list(tool_call_ids),
        }
        if state is not None:
            lease = OutputLease(
                generation,
                self._context_revision,
                self._output_epoch,
                state.turn,
                state.cycle,
                state.revision,
            )
            payload["output_lease"] = lease
            self._queued_output_lease = lease
        self._queued_generation_revision = self._context_revision
        self._queued_generation_number = generation
        self._emit(
            "generation_ready",
            cause=causes[0] if causes else None,
            decision="request",
            generation=generation,
            causes=tuple(causes),
            input_ids=input_ids,
            tool_call_ids=tool_call_ids,
        )
        maybe_result = self.on_generation_ready(payload)
        if isinstance(maybe_result, Awaitable):
            await maybe_result

    def suspend_response(
        self,
        request: ResponseSuspensionRequest,
    ) -> SuspendedResponse | ResumeUnavailable:
        state = self._turn_state
        if state is None or self._context is None:
            self._response_recovery.invalidate()
            return ResumeUnavailable(RecoveryUnavailableReason.CURRENT_LEASE_REQUIRED)
        intent_context = "".join(segment.text for segment in state.segments)
        result = self._response_recovery.suspend(
            request,
            self._response_recovery_authority(),
            intent_context,
        )
        if isinstance(result, ResumeUnavailable):
            self._emit("resume_unavailable", decision="suppress", reason=result.reason.value)
        return result

    async def resume_suspended_response(
        self,
        token: ResumeToken,
        evidence: FalseCutEvidence,
    ) -> ResumeDecision:
        if self.on_response_resume is None:
            return ResumeUnavailable(RecoveryUnavailableReason.CURRENT_LEASE_REQUIRED)
        decision = self._response_recovery.admit(
            token,
            evidence,
            self._response_recovery_authority(),
        )
        match decision:
            case EmitStoredSpeech() | ContinueSpeechOnly():
                current_lease = self._current_response_output_lease()
                assert current_lease is not None
                assert current_lease == decision.admission.output_lease
                self._active_output_lease = current_lease
                self._started_output_lease = None
                self._queued_output_lease = None
                self._active_generation = False
                maybe_result = self.on_response_resume(decision)
                if isinstance(maybe_result, Awaitable):
                    await maybe_result
            case ResumeUnavailable(reason=reason):
                self._emit("resume_unavailable", decision="suppress", reason=reason.value)
            case unreachable:
                assert_never(unreachable)
        return decision

    def authorizes_speech_only(self, admission: ResumeAdmission) -> bool:
        return self._response_recovery.authorizes(
            admission,
            self._response_recovery_authority(),
        )

    def begin_speech_only_request(self, admission: ResumeAdmission) -> bool:
        return self._response_recovery.begin_speech_only_request(
            admission,
            self._response_recovery_authority(),
        )

    def record_speech_only_tool_fence(self) -> None:
        self._emit(
            "speech_only_tool_call_blocked",
            decision="suppress",
            reason="speech_only_dispatch_fence",
        )

    async def _try_resume_pending_false_cut(self) -> None:
        decision = self._pending_false_cut_input
        suspended = self._response_recovery.suspended
        state = self._turn_state
        if decision is None or suspended is None or state is None:
            return
        match decision.intent:
            case InputIntent.ACCOMPANIMENT | InputIntent.NOISE:
                pass
            case (
                InputIntent.ANSWER
                | InputIntent.NEW_REQUEST
                | InputIntent.STOP
                | InputIntent.WAIT
                | InputIntent.AMBIGUOUS
            ):
                self._response_recovery.invalidate()
                self._pending_false_cut_input = None
                return
            case unreachable:
                assert_never(unreachable)
        if self._user_vad_speaking or state.speaking:
            return
        if not self._response_recovery_epoch_ready(self._output_epoch):
            self._response_recovery.invalidate()
            self._pending_false_cut_input = None
            return
        false_cut_evidence = FalseCutEvidence(
            CutClassification.CONFIRMED_FALSE_CUT,
            suspended.original_generation,
            suspended.response_owner.output_lease,
        )
        outcome = await self.resume_suspended_response(
            suspended.resume_token,
            false_cut_evidence,
        )
        self._pending_false_cut_input = None
        if isinstance(outcome, ResumeUnavailable):
            self._response_recovery.invalidate()

    def _response_recovery_authority(self) -> RecoveryAuthority:
        state = self._turn_state
        lease = self._current_response_output_lease()
        binding = self._stt_receiver_binding
        current = (
            state is not None
            and lease is not None
            and binding is not None
            and self._context is not None
            and lease.generation == self._generation
            and lease.context_revision == self._context_revision
            and lease.output_epoch == self._output_epoch
            and lease.turn == state.turn
            and lease.cycle == state.cycle
            and lease.revision == state.revision
            and state.epoch == self._output_epoch
            and binding.source.scope == state.scope
            and binding.source.connection == state.connection
            and binding.source.cycle == state.cycle
            and binding.connection_generation == self._connection_generation
        )
        return RecoveryAuthority(
            candidate_path=self.uses_contextual_input_policy,
            call_open=not self._closed,
            current_output_lease=lease if current else None,
            receiver_binding=binding if current else None,
            generation=self._generation,
            context_revision=self._context_revision,
            voice_active=(self._user_vad_speaking or (state is not None and state.speaking)),
            output_active=(self._active_generation or self._bot_speaking),
            new_intent_pending=bool(self._pending_causes or self._pending_input_ids),
        )

    def _current_response_output_lease(self) -> OutputLease | None:
        if self._active_output_lease is not None:
            return self._active_output_lease
        return self._rebased_response_lease(self._turn_state, self._stt_receiver_binding)

    def _rebased_response_lease(
        self,
        state: TurnState | None,
        binding: SttReceiverBinding | None,
    ) -> OutputLease | None:
        suspended = self._response_recovery.suspended
        cut_state = suspended.cut_state if suspended is not None else None
        if (
            state is None
            or binding is None
            or suspended is None
            or cut_state is None
            or not self._response_recovery_matches_cut_state(state)
            or not self._response_recovery_expects_receiver(binding)
            or not self._response_recovery_epoch_ready(self._output_epoch)
        ):
            return None
        return OutputLease(
            suspended.original_generation,
            self._context_revision,
            self._output_epoch,
            state.turn,
            state.cycle,
            state.revision,
        )

    def _next_input_id(self, prefix: str) -> str:
        self._input_sequence += 1
        return f"{prefix}-{self._input_sequence}"

    @staticmethod
    def _append_unique(values: list[str], value: str) -> None:
        if value not in values:
            values.append(value)

    def _emit_tool_receipt(
        self,
        *,
        function_name: str,
        tool_call_id: str,
        result: Any,
        response_mode: str,
        result_kind: str,
        origin: str | None,
        execution_result: dict[str, Any] | None = None,
        arguments: dict[str, Any] | None = None,
    ) -> None:
        if self.on_tool_receipt is None:
            return
        execution = execution_result or (result if isinstance(result, dict) else {})
        attempt_id = execution.get("attempt_id")
        effect_status = execution.get("effect_status")
        operation_status = execution.get("operation_status")
        self.on_tool_receipt(
            {
                "function_name": function_name,
                "tool_call_id": tool_call_id,
                "attempt_id": attempt_id,
                "effect_status": effect_status,
                "operation_status": operation_status,
                "response_mode": response_mode,
                "result_kind": result_kind,
                "origin": origin,
                "context_revision": self._context_revision,
                "synthetic_result": result if isinstance(result, dict) else {"value": result},
                "synthetic_arguments": arguments,
            }
        )

    def _emit(
        self,
        event: str,
        *,
        cause: str | None = None,
        tool_call_id: str | None = None,
        function_name: str | None = None,
        group_id: str | None = None,
        response_mode: str | None = None,
        result_kind: str | None = None,
        decision: str | None = None,
        reason: str | None = None,
        generation: int | None = None,
        effect: str | None = None,
        origin: str | None = None,
        causes: tuple[str, ...] = (),
        input_ids: tuple[str, ...] = (),
        tool_call_ids: tuple[str, ...] = (),
    ) -> None:
        self._sequence += 1
        receipt = ContinuationReceipt(
            sequence=self._sequence,
            event=event,
            monotonic_s=time.monotonic(),
            cause=cause,
            tool_call_id=tool_call_id,
            function_name=function_name,
            group_id=group_id,
            response_mode=response_mode,
            result_kind=result_kind,
            decision=decision,
            reason=reason,
            generation=generation,
            context_revision=self._context_revision,
            effect=effect,
            origin=origin,
            causes=causes,
            input_ids=input_ids,
            tool_call_ids=tool_call_ids,
        )
        if self.on_event:
            self.on_event(receipt)


class CallAwareOpenAILLMService(OpenAILLMService):
    """OpenAI LLM service that lets the coordinator admit context frames."""

    continuation_coordinator: CallContinuationCoordinator | None

    def __init__(
        self,
        *args: Any,
        continuation_coordinator: CallContinuationCoordinator | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.continuation_coordinator = continuation_coordinator
        if continuation_coordinator is not None:
            continuation_coordinator.on_response_resume = self._resume_response

    @override
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        coordinator = self.continuation_coordinator
        if coordinator is not None:
            if not await coordinator.observe_frame(frame):
                return
            if isinstance(frame, LLMContextFrame) and isinstance(
                frame.context,
                SpeechOnlyContext,
            ):
                admission = frame.context.admission
                if not coordinator.begin_speech_only_request(admission):
                    return
                token = _ACTIVE_OUTPUT_LEASE.set(admission.output_lease)
                try:
                    await super().process_frame(frame, direction)
                finally:
                    _ACTIVE_OUTPUT_LEASE.reset(token)
                return
            if isinstance(frame, LLMContextFrame) and not coordinator.observe_generation_request(
                frame
            ):
                return
            if isinstance(frame, LLMContextFrame) and coordinator.uses_contextual_input_policy:
                lease = coordinator.output_lease_for_frame(frame)
                if lease is None:
                    return
                token = _ACTIVE_OUTPUT_LEASE.set(lease)
                try:
                    await super().process_frame(frame, direction)
                finally:
                    _ACTIVE_OUTPUT_LEASE.reset(token)
                return
        await super().process_frame(frame, direction)

    @override
    async def run_function_calls(self, function_calls: Sequence[FunctionCallFromLLM]) -> None:
        if any(isinstance(call.context, SpeechOnlyContext) for call in function_calls):
            if self.continuation_coordinator is not None:
                self.continuation_coordinator.record_speech_only_tool_fence()
            return
        await super().run_function_calls(function_calls)

    async def _resume_response(self, plan: ResumePlan) -> None:
        coordinator = self.continuation_coordinator
        if coordinator is None or not coordinator.authorizes_speech_only(plan.admission):
            return
        token = _ACTIVE_OUTPUT_LEASE.set(plan.admission.output_lease)
        try:
            match plan:
                case EmitStoredSpeech(units=units):
                    await self.push_frame(LLMFullResponseStartFrame())
                    for unit in units:
                        await self.push_frame(LLMTextFrame(unit.text))
                    await self.push_frame(LLMFullResponseEndFrame())
                case ContinueSpeechOnly(remaining_units=units):
                    if units:
                        await self.push_frame(LLMFullResponseStartFrame())
                        for unit in units:
                            await self.push_frame(LLMTextFrame(unit.text))
                        await self.push_frame(LLMFullResponseEndFrame())
                    context = coordinator.response_recovery_context
                    assert context is not None
                    await self.process_frame(
                        LLMContextFrame(SpeechOnlyContext(context, plan)),
                        FrameDirection.DOWNSTREAM,
                    )
                case unreachable:
                    assert_never(unreachable)
        finally:
            _ACTIVE_OUTPUT_LEASE.reset(token)

    @override
    async def push_frame(
        self,
        frame: Frame,
        direction: FrameDirection = FrameDirection.DOWNSTREAM,
    ) -> None:
        coordinator = self.continuation_coordinator
        if coordinator is not None:
            lease = _ACTIVE_OUTPUT_LEASE.get()
            if lease is not None:
                frame.metadata[_OUTPUT_LEASE_METADATA_KEY] = lease
            if not await coordinator.observe_llm_output_frame(frame):
                return
        await super().push_frame(frame, direction)


class CallAwareLLMAssistantAggregator(LLMAssistantAggregator):
    """Assistant aggregator that keeps async tool results in role=tool messages."""

    continuation_coordinator: CallContinuationCoordinator | None
    _pending_coordinated_context_push: bool

    def __init__(
        self,
        context: LLMContext,
        *,
        continuation_coordinator: CallContinuationCoordinator | None = None,
        params: LLMAssistantAggregatorParams | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(context, params=params, **kwargs)
        self.continuation_coordinator = continuation_coordinator
        if continuation_coordinator is not None:
            continuation_coordinator.bind_context(context)
        self._pending_coordinated_context_push = False
        self._completed_tool_call_ids: set[str] = set()

    @override
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        coordinator = self.continuation_coordinator
        if coordinator is not None:
            if not await coordinator.observe_frame(frame):
                return
        await super().process_frame(frame, direction)
        if (
            coordinator is not None
            and self._pending_coordinated_context_push
            and coordinator.can_push_continuation
            and (not self._user_speaking or not coordinator.has_pending_voice_cause)
        ):
            self._pending_coordinated_context_push = False
            if coordinator.uses_contextual_input_policy:
                await coordinator.prepare_generation_if_ready()
            await self._maybe_push_context_after_function_result()

    @override
    async def push_frame(
        self,
        frame: Frame,
        direction: FrameDirection = FrameDirection.DOWNSTREAM,
    ) -> None:
        coordinator = self.continuation_coordinator
        if coordinator is not None and not await coordinator.observe_frame(frame):
            return
        if (
            coordinator is not None
            and coordinator.uses_contextual_input_policy
            and isinstance(frame, LLMContextFrame)
            and not coordinator.stamp_queued_generation_frame(frame)
        ):
            return
        await super().push_frame(frame, direction)

    async def _handle_function_call_in_progress(self, frame: FunctionCallInProgressFrame) -> None:
        coordinator = self.continuation_coordinator
        if coordinator is not None:
            if frame.tool_call_id in self._completed_tool_call_ids:
                return
            coordinator.record_tool_started(frame)
            self._context.add_message(
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": frame.tool_call_id,
                            "function": {
                                "name": frame.function_name,
                                "arguments": json.dumps(frame.arguments, ensure_ascii=False),
                            },
                            "type": "function",
                        }
                    ],
                }
            )
            self._context.add_message(
                {"role": "tool", "content": "IN_PROGRESS", "tool_call_id": frame.tool_call_id}
            )
            self._function_calls_in_progress[frame.tool_call_id] = frame
            return
        await super()._handle_function_call_in_progress(frame)

    async def _handle_function_call_finished(
        self,
        frame: FunctionCallResultFrame,
        in_progress_frame: FunctionCallInProgressFrame,
    ) -> None:
        coordinator = self.continuation_coordinator
        if coordinator is None:
            await super()._handle_function_call_finished(frame, in_progress_frame)
            return
        del self._function_calls_in_progress[frame.tool_call_id]
        self._completed_tool_call_ids.add(frame.tool_call_id)
        result = json.dumps(frame.result, ensure_ascii=False) if frame.result else "COMPLETED"
        self._update_function_call_result(frame.function_name, frame.tool_call_id, result)

    async def _handle_function_call_result(self, frame: FunctionCallResultFrame) -> None:
        callback = None
        coordinator = self.continuation_coordinator
        completed_group_id = None
        if coordinator is not None:
            if (
                frame.tool_call_id not in self._function_calls_in_progress
                and frame.tool_call_id not in self._completed_tool_call_ids
            ):
                await self._handle_function_call_in_progress(
                    coordinator.in_progress_frame_for_tool(
                        function_name=frame.function_name,
                        tool_call_id=frame.tool_call_id,
                        arguments=frame.arguments,
                    )
                )
            in_progress_frame = self._function_calls_in_progress.get(frame.tool_call_id)
            completed_group_id = in_progress_frame.group_id if in_progress_frame else None
            callback = coordinator.prepare_function_result(frame)
        await super()._handle_function_call_result(frame)
        context_revision_already_counted = callback is not None
        if callback is not None:
            await callback()
        if coordinator is None:
            return
        has_pending_group_siblings = False
        if (
            completed_group_id
            and (frame.properties is None or frame.properties.is_final is not False)
        ):
            has_pending_group_siblings = any(
                pending is not None and pending.group_id == completed_group_id
                for pending in self._function_calls_in_progress.values()
            ) or coordinator.has_pending_group_sibling(
                group_id=completed_group_id,
                exclude_tool_call_id=frame.tool_call_id,
            )
        should_continue = coordinator.after_function_result_context_update(
            frame,
            has_pending_group_siblings=has_pending_group_siblings,
            context_revision_already_counted=context_revision_already_counted,
        )
        if should_continue:
            if (
                coordinator.can_push_continuation
                and (not self._user_speaking or not coordinator.has_pending_voice_cause)
            ):
                if coordinator.uses_contextual_input_policy:
                    await coordinator.prepare_generation_if_ready()
                await self._maybe_push_context_after_function_result()
            else:
                self._pending_coordinated_context_push = True


class CallAwareLLMUserAggregator(LLMUserAggregator):
    """User aggregator that tells the coordinator when user context changed."""

    continuation_coordinator: CallContinuationCoordinator | None
    _candidate_input_strategy: CandidateCallInputUserTurnStartStrategy | None

    def __init__(
        self,
        context: LLMContext,
        *,
        continuation_coordinator: CallContinuationCoordinator | None = None,
        params: LLMUserAggregatorParams | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(context, params=params, **kwargs)
        self.continuation_coordinator = continuation_coordinator
        strategies = params.user_turn_strategies if params is not None else None
        self._candidate_input_strategy = next(
            (
                strategy
                for strategy in strategies.start or ()
                if isinstance(strategy, CandidateCallInputUserTurnStartStrategy)
            ),
            None,
        ) if strategies is not None else None
        if continuation_coordinator is not None:
            continuation_coordinator.bind_context(context)
            continuation_coordinator.bind_candidate_input_strategy(self._candidate_input_strategy)

    @override
    async def _queued_broadcast_frame(
        self,
        frame_cls: type[Frame],
        **kwargs: Any,
    ) -> None:
        coordinator = self.continuation_coordinator
        started = frame_cls is VADUserStartedSpeakingFrame
        stopped = frame_cls is VADUserStoppedSpeakingFrame
        if coordinator is None or not (started or stopped):
            await super()._queued_broadcast_frame(frame_cls, **kwargs)
            return
        identity = await coordinator.stamp_vad_edge(started=started)
        local_frame: Frame = frame_cls(**kwargs)
        upstream_frame: Frame = frame_cls(**kwargs)
        local_frame.metadata[_VAD_EDGE_METADATA_KEY] = identity
        upstream_frame.metadata[_VAD_EDGE_METADATA_KEY] = identity
        await self.queue_frame(local_frame)
        await self.push_frame(upstream_frame, FrameDirection.UPSTREAM)

    async def push_context_frame(
        self,
        direction: FrameDirection = FrameDirection.DOWNSTREAM,
    ) -> None:
        coordinator = self.continuation_coordinator
        if coordinator is not None:
            await coordinator.on_user_context_updated(request_generation=False)
        await super().push_context_frame(direction)

    @override
    async def push_frame(
        self,
        frame: Frame,
        direction: FrameDirection = FrameDirection.DOWNSTREAM,
    ) -> None:
        coordinator = self.continuation_coordinator
        if (
            coordinator is not None
            and coordinator.uses_contextual_input_policy
            and isinstance(frame, LLMContextFrame)
            and not coordinator.stamp_queued_generation_frame(frame)
        ):
            return
        await super().push_frame(frame, direction)

    @override
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        coordinator = self.continuation_coordinator
        if coordinator is not None:
            if isinstance(frame, InputAudioRawFrame) and (
                SOURCE_CYCLE_METADATA_KEY not in frame.metadata
            ):
                coordinator.advance_input_sample_watermark(frame.num_frames)
            if not coordinator.accept_local_vad_edge(frame):
                return
            if self._candidate_input_strategy is None:
                if (
                    (
                        coordinator.is_bot_speaking
                        or (
                            coordinator.ambiguous_ack_guard
                            and coordinator.was_bot_speaking_recently
                        )
                    )
                    and isinstance(frame, (InterimTranscriptionFrame, TranscriptionFrame))
                    and _is_backchannel_text(frame.text)
                ):
                    coordinator.record_transcribed_backchannel_suppressed()
                    return
                if (
                    coordinator.ambiguous_ack_guard
                    and (coordinator.is_bot_speaking or coordinator.was_bot_speaking_recently)
                    and isinstance(frame, (InterimTranscriptionFrame, TranscriptionFrame))
                    and _normalized_text(frame.text) in _AMBIGUOUS_ACK_TOKENS
                ):
                    coordinator.record_ambiguous_ack_suppressed()
                    return
            if not await coordinator.observe_frame(frame):
                return
            if not await coordinator.admit_source_transcription(frame):
                return
        previous_decision = (
            self._candidate_input_strategy.last_decision
            if self._candidate_input_strategy is not None
            else None
        )
        if (
            coordinator is not None
            and self._candidate_input_strategy is not None
            and coordinator.has_suspended_response
            and isinstance(frame, TranscriptionFrame)
            and not isinstance(frame, InterimTranscriptionFrame)
        ):
            preview = self._candidate_input_strategy.preview_decision(frame)
            match preview.intent:
                case InputIntent.ACCOMPANIMENT | InputIntent.AMBIGUOUS | InputIntent.NOISE:
                    await self._candidate_input_strategy.process_frame(frame)
                    decision = self._candidate_input_strategy.last_decision
                    if decision is not None and decision is not previous_decision:
                        await coordinator.observe_candidate_input(decision, frame)
                    return
                case (
                    InputIntent.ANSWER
                    | InputIntent.NEW_REQUEST
                    | InputIntent.STOP
                    | InputIntent.WAIT
                ):
                    pass
                case unreachable:
                    assert_never(unreachable)
        await super().process_frame(frame, direction)
        if (
            coordinator is not None
            and self._candidate_input_strategy is not None
            and isinstance(frame, TranscriptionFrame)
        ):
            decision = self._candidate_input_strategy.last_decision
            if decision is not None and decision is not previous_decision:
                await coordinator.observe_candidate_input(decision, frame)

    @override
    async def _on_user_turn_started(
        self,
        controller: UserTurnController,
        strategy: BaseUserTurnStartStrategy,
        params: UserTurnStartedParams,
    ) -> None:
        coordinator = self.continuation_coordinator
        if (
            coordinator is not None
            and strategy is self._candidate_input_strategy
            and isinstance(strategy, CandidateCallInputUserTurnStartStrategy)
            and strategy.last_decision is not None
        ):
            await coordinator.preempt_for_input(strategy.last_decision)
        await super()._on_user_turn_started(controller, strategy, params)


class _CallAwareAggregatorPair:
    def __init__(
        self,
        context: LLMContext,
        *,
        continuation_coordinator: CallContinuationCoordinator | None,
        user_params: LLMUserAggregatorParams | None = None,
        assistant_params: LLMAssistantAggregatorParams | None = None,
        **kwargs: Any,
    ) -> None:
        del kwargs
        self._user = CallAwareLLMUserAggregator(
            context,
            continuation_coordinator=continuation_coordinator,
            params=user_params,
        )
        self._assistant = CallAwareLLMAssistantAggregator(
            context,
            continuation_coordinator=continuation_coordinator,
            params=assistant_params,
        )

    def user(self) -> Any:
        return self._user

    def assistant(self) -> Any:
        return self._assistant


def create_call_aware_context_aggregator(
    context: LLMContext,
    *,
    continuation_coordinator: CallContinuationCoordinator | None = None,
    user_params: LLMUserAggregatorParams | None = None,
    assistant_params: LLMAssistantAggregatorParams | None = None,
    **kwargs: Any,
) -> Any:
    """Factory the parent can use from bot.py when call continuation is enabled."""

    if continuation_coordinator is None:
        return LLMContextAggregatorPair(
            context,
            user_params=user_params,
            assistant_params=assistant_params,
            **kwargs,
        )
    return _CallAwareAggregatorPair(
        context,
        continuation_coordinator=continuation_coordinator,
        user_params=user_params,
        assistant_params=assistant_params,
        **kwargs,
    )


def _has_explicit_result_status(result: Any) -> bool:
    return isinstance(result, dict) and any(
        key in result for key in ("success", "uncertain", "error", "operation_status")
    )


def _is_backchannel_text(text: str) -> bool:
    return _normalized_text(text) in _BACKCHANNEL_TOKENS


def _normalized_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text.strip().lower())
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii")
    return _NON_ALNUM_RE.sub("", ascii_text)


def _result_kind(result: Any, *, is_final: bool) -> ToolResultKind:
    if not is_final:
        return "intermediate"
    if isinstance(result, dict):
        if not result:
            return "uncertain"
        if result.get("uncertain") is True or result.get("operation_status") == "uncertain":
            return "uncertain"
        if result.get("error") or result.get("operation_status") == "failed":
            return "error"
        if result.get("success") is False:
            return "error"
        if result.get("success") is True:
            return "success"
        if result.get("operation_status") in {"succeeded", "completed"}:
            return "success"
        return "uncertain"
    return "uncertain"

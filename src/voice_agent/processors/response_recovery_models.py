from __future__ import annotations

import copy
from dataclasses import dataclass
from enum import StrEnum
from typing import NewType, Protocol, final

from pipecat.processors.aggregators.llm_context import LLMContext

from .response_unit_text import ResponseUnit, ResponseUnitIndex
from .runtime_frames import SttReceiverBinding, TurnState

ResumeToken = NewType("ResumeToken", str)


class OutputLeaseRef(Protocol):
    @property
    def generation(self) -> int: ...

    @property
    def context_revision(self) -> int: ...

    @property
    def output_epoch(self) -> int: ...

    @property
    def turn(self) -> int | None: ...

    @property
    def cycle(self) -> int | None: ...

    @property
    def revision(self) -> int | None: ...


class ResponseOwnerRef(Protocol):
    @property
    def speech_id(self) -> str: ...

    @property
    def output_lease(self) -> OutputLeaseRef: ...


class ResponseCheckpointRef(Protocol):
    @property
    def owner(self) -> ResponseOwnerRef: ...

    @property
    def confirmed_through(self) -> ResponseUnitIndex | None: ...

    @property
    def sample_end(self) -> int | None: ...

    @property
    def mark_ids(self) -> tuple[int, ...]: ...


class TrimmedAudioSpanRef(Protocol):
    @property
    def owner(self) -> ResponseOwnerRef: ...


class ResponseTrackerRef(Protocol):
    @property
    def owner(self) -> ResponseOwnerRef: ...

    @property
    def response_text(self) -> str: ...

    @property
    def units(self) -> tuple[ResponseUnit, ...]: ...

    @property
    def trimmed_spans(self) -> tuple[TrimmedAudioSpanRef, ...]: ...


class CutClassification(StrEnum):
    CONFIRMED_FALSE_CUT = "confirmed_false_cut"
    UNCONFIRMED = "unconfirmed"
    CONFIRMED_USER_CUT = "confirmed_user_cut"


class CutReason(StrEnum):
    EARLY_OUTPUT_END = "early_output_end"
    INTERRUPTION_CLASSIFIER = "interruption_classifier"


class RecoveryUnavailableReason(StrEnum):
    CANDIDATE_PATH_REQUIRED = "candidate_path_required"
    CURRENT_LEASE_REQUIRED = "current_lease_required"
    RECEIVER_BINDING_REQUIRED = "receiver_binding_required"
    CHECKPOINT_MISSING = "checkpoint_missing"
    CHECKPOINT_AMBIGUOUS = "checkpoint_ambiguous"
    CHECKPOINT_STALE = "checkpoint_stale"
    MULTIPLE_UNCERTAIN_UNITS = "multiple_uncertain_units"
    UNCERTAIN_UNIT_NOT_ADJACENT = "uncertain_unit_not_adjacent"
    CUT_NOT_CONFIRMED_FALSE = "cut_not_confirmed_false"
    RESUME_TOKEN_INVALID = "resume_token_invalid"
    RESUME_AUTHORITY_EXPIRED = "resume_authority_expired"
    NOTHING_TO_RESUME = "nothing_to_resume"


@dataclass(frozen=True, slots=True)
class FalseCutEvidence:
    classification: CutClassification
    generation: int
    output_lease: OutputLeaseRef


@dataclass(frozen=True, slots=True)
class ResponseSuspensionRequest:
    tracker: ResponseTrackerRef
    checkpoints: tuple[ResponseCheckpointRef, ...]
    uncertain_units: tuple[ResponseUnitIndex, ...]
    cut_reason: CutReason
    generation_complete: bool
    cut_state: TurnState | None = None


@dataclass(frozen=True, slots=True)
class RecoveryAuthority:
    candidate_path: bool
    call_open: bool
    current_output_lease: OutputLeaseRef | None
    receiver_binding: SttReceiverBinding | None
    generation: int
    context_revision: int
    voice_active: bool
    output_active: bool
    new_intent_pending: bool


@dataclass(frozen=True, slots=True)
class SuspendedResponse:
    response_owner: ResponseOwnerRef
    original_generation: int
    receiver_binding: SttReceiverBinding
    context_revision: int
    intent_context: str
    generated_text: str
    units: tuple[ResponseUnit, ...]
    spans: tuple[TrimmedAudioSpanRef, ...]
    checkpoint: ResponseCheckpointRef
    confirmed_through: ResponseUnitIndex
    uncertain_units: tuple[ResponseUnitIndex, ...]
    cut_reason: CutReason
    generation_complete: bool
    resume_token: ResumeToken
    cut_state: TurnState | None


@dataclass(frozen=True, slots=True)
class ResumeAdmission:
    token: ResumeToken
    output_lease: OutputLeaseRef
    response_owner: ResponseOwnerRef
    original_generation: int


@dataclass(frozen=True, slots=True)
class EmitStoredSpeech:
    admission: ResumeAdmission
    units: tuple[ResponseUnit, ...]


@dataclass(frozen=True, slots=True)
class ContinueSpeechOnly:
    admission: ResumeAdmission
    remaining_units: tuple[ResponseUnit, ...]
    generated_text: str
    intent_context: str


@dataclass(frozen=True, slots=True)
class ResumeUnavailable:
    reason: RecoveryUnavailableReason


type ResumePlan = EmitStoredSpeech | ContinueSpeechOnly
type ResumeDecision = ResumePlan | ResumeUnavailable


@final
class SpeechOnlyContext(LLMContext):
    """Ephemeral contextual request; schema stays available while tool use is disabled."""

    def __init__(self, source: LLMContext, continuation: ContinueSpeechOnly) -> None:
        messages = copy.deepcopy(source.get_messages())
        messages.extend(
            (
                {
                    "role": "developer",
                    "content": (
                        "Continue the answer to the existing caller request "
                        "without restarting it: "
                        f"{continuation.intent_context}"
                    ),
                },
                {"role": "assistant", "content": continuation.generated_text},
            ),
        )
        super().__init__(messages=messages, tools=source.tools, tool_choice="none")
        self.admission: ResumeAdmission
        self.admission = continuation.admission

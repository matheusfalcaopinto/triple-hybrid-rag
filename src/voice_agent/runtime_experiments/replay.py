"""Deterministic behavioral replay with inert provider/tool/socket boundaries.

This is not latency measurement or proof of provider playback. Future component
integrations can consume the same validated schedule without changing the corpus.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Final, Literal, assert_never

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from voice_agent.processors.runtime_frames import (
    AcousticCycleId,
    CallId,
    CallScope,
    ClockStamp,
    CommitTurn,
    ContextRevision,
    EdgeSequence,
    FinalSegment,
    LogicalTurnId,
    MonotonicNs,
    OutputEpoch,
    RunId,
    SampleIndex,
    SegmentSequence,
    StreamId,
    SttConnectionId,
    TurnState,
    VoiceStarted,
    VoiceStopped,
    WallNs,
    advance,
)
from voice_agent.transports.playback_ledger import (
    LedgerStatus,
    MarkId,
    PlaybackEvidenceLedger,
    SampleRange,
    SpanAction,
    SpanId,
    SpanKind,
)

from .models import SENSITIVE
from .schedule import ReplayError as ReplayError
from .schedule import Step, validate_schedule

FAMILIES: Final = frozenset(f"I{number:02}" for number in range(1, 17))


class Scenario(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True, strict=True)

    id: str = Field(pattern=r"^I(0[1-9]|1[0-6])-(calibration|holdout)$")
    family: str
    partition: Literal["calibration", "holdout"]
    stimulus: str = Field(min_length=1)
    origin: Literal["synthetic", "composed-fake-boundaries"]
    clock: Literal["virtual-monotonic-ms"]
    boundaries: tuple[str, ...]
    positive: tuple[Step, ...]
    contrast: tuple[Step, ...]


class Corpus(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True, strict=True)

    protocol: Literal["voice-runtime-mvp/1"]
    seed: Literal[20260923]
    contracts: dict[str, tuple[str, str]]
    scenarios: tuple[Scenario, ...]


def load_corpus(path: Path) -> Corpus:
    """Reject incomplete, contaminated or causally impossible fixture inventories."""
    try:
        corpus = Corpus.model_validate_json(path.read_bytes())
    except (OSError, ValidationError) as exc:
        raise ReplayError("missing or invalid corpus") from exc
    expected = {f"{family}-{partition}" for family in FAMILIES
                for partition in ("calibration", "holdout")}
    if set(corpus.contracts) != set(FAMILIES) or any(
        not positive or not contrast for positive, contrast in corpus.contracts.values()
    ):
        raise ReplayError("missing positive or contrast contract")
    if len(corpus.scenarios) != len(expected) or {case.id for case in corpus.scenarios} != expected:
        raise ReplayError("missing or duplicate case families/partitions")
    stimuli: set[str] = set()
    for case in corpus.scenarios:
        if case.id != f"{case.family}-{case.partition}" or case.family not in FAMILIES:
            raise ReplayError("case identity mismatch")
        if case.stimulus in stimuli or not case.boundaries:
            raise ReplayError("leaked stimulus or undeclared inert boundaries")
        if SENSITIVE.search(case.stimulus) or any(
            SENSITIVE.search(step.text) for schedule in (case.positive, case.contrast)
            for step in schedule
        ):
            raise ReplayError("personal or sensitive fixture input")
        stimuli.add(case.stimulus)
        for schedule in (case.positive, case.contrast):
            validate_schedule(schedule)
    return corpus


@dataclass(frozen=True, slots=True)
class ReplayResult:
    case_id: str
    variant: Literal["positive", "contrast"]
    origin: str
    boundary: Literal["behavioral-composed-fake-boundaries"]
    actions: tuple[str, ...]
    accepted_text: str
    transport_confirmed: bool
    schedule_sha256: str
    contract: str
    matches_reference_behavior: bool
    meets_mvp_contract: bool


def replay(
    case: Scenario,
    variant: Literal["positive", "contrast"],
    *,
    contract: str = "",
) -> ReplayResult:
    """Drive real turn/transport state machines; other peers remain inert labels."""
    schedule = case.positive if variant == "positive" else case.contrast
    validate_schedule(schedule)
    state = TurnState(CallScope(RunId(case.id), CallId(case.id), StreamId("inert")))
    now_ns = MonotonicNs(0)
    ledger = PlaybackEvidenceLedger(OutputEpoch(1), clock=lambda: now_ns)
    span: SpanId | None = None
    mark: MarkId | None = None
    actions: list[str] = []
    for step in schedule:
        now_ns = MonotonicNs(step.at_ms * 1_000_000)
        stamp = ClockStamp(now_ns, WallNs(0), SampleIndex(0))
        match step.kind:
            case "vad_start":
                transition = advance(state, VoiceStarted(
                    EdgeSequence(state.last_edge + 1), SttConnectionId(1), stamp,
                ))
                state = transition.state
                action = transition.invalid.value if transition.invalid else "voice_started"
            case "vad_stop":
                transition = advance(state, VoiceStopped(
                    EdgeSequence(state.last_edge + 1), AcousticCycleId(state.cycle), stamp,
                ))
                state = transition.state
                action = transition.invalid.value if transition.invalid else "finalize_issued"
            case "segment":
                transition = advance(state, FinalSegment(
                    state.connection, state.cycle, SegmentSequence(state.last_segment + 1),
                    step.text,
                ))
                state = transition.state
                action = transition.invalid.value if transition.invalid else "segment_accepted"
            case "commit":
                transition = advance(state, CommitTurn(
                    LogicalTurnId(state.turn), ContextRevision(state.revision),
                ))
                state = transition.state
                action = transition.invalid.value if transition.invalid else "turn_committed"
            case "media":
                generated = ledger.record_generated(OutputEpoch(1),
                    SampleRange(SampleIndex(0), SampleIndex(160)), SpanKind.CONTENT)
                span = generated.span_id
                if span is None:
                    action = generated.status.value
                else:
                    result = generated
                    for operation in (SpanAction.ENQUEUE, SpanAction.BEGIN_WRITE,
                                      SpanAction.SOCKET_SEND_SUCCEEDED):
                        result = ledger.span_action(OutputEpoch(1), span, operation)
                    action = (
                        "media_sent" if result.status == LedgerStatus.APPLIED
                        else result.status.value
                    )
            case "mark":
                result = ledger.create_mark(OutputEpoch(1),
                    SampleRange(SampleIndex(0), SampleIndex(160)))
                mark = result.mark_id
                if mark is not None:
                    _ = ledger.mark_action(OutputEpoch(1), mark)
                    result = ledger.mark_action(OutputEpoch(1), mark, socket_send_succeeded=True)
                action = (
                    "mark_sent" if result.status == LedgerStatus.APPLIED
                    else result.status.value
                )
            case "mark_ack":
                result = ledger.acknowledge_mark(OutputEpoch(1), mark or MarkId(0))
                action = result.status.value
            case "clear":
                result = ledger.clear_before_send(OutputEpoch(1))
                if result.status == LedgerStatus.APPLIED:
                    result = ledger.finish_clear(OutputEpoch(1), socket_send_succeeded=True)
                action = "cleared" if result.status == LedgerStatus.APPLIED else result.status.value
            case "ack":
                action = "stt_ack_inert"
            case "tool_start":
                action = "tool_started_inert"
            case "tool_result":
                action = "tool_result_inert"
            case "end":
                action = "terminated_inert"
            case unreachable:
                assert_never(unreachable)
        reference_action = (
            step.reference_action if step.reference_action is not None else step.expected
        )
        if action != step.expected and action != reference_action:
            raise ReplayError(
                f"{case.id}/{variant}/{step.id}: expected {step.expected}, got {action}"
            )
        actions.append(action)
    reference_actions = tuple(
        step.reference_action if step.reference_action is not None else step.expected
        for step in schedule
    )
    expected_actions = tuple(step.expected for step in schedule)
    matches_reference = tuple(actions) == reference_actions
    meets_mvp = tuple(actions) == expected_actions
    return ReplayResult(
        case.id,
        variant,
        case.origin,
        "behavioral-composed-fake-boundaries",
        tuple(actions),
        "".join(segment.text for segment in state.segments),
        any(mark.state.value == "provider_acknowledged" for mark in ledger.snapshot().marks),
        hashlib.sha256(
            b"\n".join(step.model_dump_json().encode() for step in schedule)
        ).hexdigest(),
        contract,
        matches_reference,
        meets_mvp,
    )

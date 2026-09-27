from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Final, NewType, assert_never

RunId = NewType("RunId", str)
CallId = NewType("CallId", str)
StreamId = NewType("StreamId", str)
SttConnectionId = NewType("SttConnectionId", int)
LogicalTurnId = NewType("LogicalTurnId", int)
AcousticCycleId = NewType("AcousticCycleId", int)
EdgeSequence = NewType("EdgeSequence", int)
SegmentSequence = NewType("SegmentSequence", int)
FinalizeSequence = NewType("FinalizeSequence", int)
ContextRevision = NewType("ContextRevision", int)
OutputEpoch = NewType("OutputEpoch", int)
MonotonicNs = NewType("MonotonicNs", int)
WallNs = NewType("WallNs", int)
SampleIndex = NewType("SampleIndex", int)

MAX_TURN_CHARACTERS: Final = 8192
MAX_TURN_SEGMENTS: Final = 256
VAD_EDGE_IDENTITY_METADATA_KEY: Final = "voice_runtime_edge_identity"
SOURCE_CYCLE_METADATA_KEY: Final = "voice_runtime_acoustic_cycle_source"
SOURCE_RANGE_METADATA_KEY: Final = "voice_runtime_audio_sample_range"
STT_RECEIVER_BINDING_METADATA_KEY: Final = "voice_runtime_stt_receiver_binding"
SOURCE_FINAL_SEGMENT_METADATA_KEY: Final = "voice_runtime_source_final_segment"


class IntentDecision(StrEnum):
    ACCOMPANIMENT = "accompaniment"
    ANSWER = "answer"
    STOP = "stop"
    WAIT = "wait"
    NEW_REQUEST = "new_request"
    AMBIGUOUS = "ambiguous"
    NOISE = "noise"


class InvalidReason(StrEnum):
    DUPLICATE_EDGE = "duplicate_edge"
    STALE_CYCLE = "stale_cycle"
    STALE_CONNECTION = "stale_connection"
    STALE_SEGMENT = "stale_segment"
    STALE_REVISION = "stale_revision"
    STALE_EPOCH = "stale_epoch"
    TURN_CLOSED = "turn_closed"
    BUFFER_OVERFLOW = "buffer_overflow"


@dataclass(frozen=True, slots=True)
class CallScope:
    run: RunId
    call: CallId
    stream: StreamId


@dataclass(frozen=True, slots=True)
class AcousticCycleSource:
    scope: CallScope
    connection: SttConnectionId
    cycle: AcousticCycleId


@dataclass(frozen=True, slots=True)
class AudioSampleRange:
    start: SampleIndex
    end: SampleIndex


@dataclass(frozen=True, slots=True)
class SttReceiverBinding:
    source: AcousticCycleSource
    connection_generation: int


@dataclass(frozen=True, slots=True)
class ClockStamp:
    monotonic_ns: MonotonicNs
    wall_ns: WallNs
    sample: SampleIndex

    def elapsed_ns(self, previous: ClockStamp) -> int:
        return self.monotonic_ns - previous.monotonic_ns


@dataclass(frozen=True, slots=True)
class VoiceStarted:
    edge: EdgeSequence
    connection: SttConnectionId
    clock: ClockStamp


@dataclass(frozen=True, slots=True)
class VoiceStopped:
    edge: EdgeSequence
    cycle: AcousticCycleId
    clock: ClockStamp


@dataclass(frozen=True, slots=True)
class FinalSegment:
    connection: SttConnectionId
    cycle: AcousticCycleId
    sequence: SegmentSequence
    text: str


@dataclass(frozen=True, slots=True)
class FinalizeTicket:
    connection: SttConnectionId
    cycle: AcousticCycleId
    sequence: FinalizeSequence


@dataclass(frozen=True, slots=True)
class CommitTurn:
    turn: LogicalTurnId
    revision: ContextRevision


@dataclass(frozen=True, slots=True)
class InvalidateOutput:
    epoch: OutputEpoch


type TurnEvent = VoiceStarted | VoiceStopped | FinalSegment | CommitTurn | InvalidateOutput


@dataclass(frozen=True, slots=True)
class TurnState:
    """Immutable snapshot; the call coordinator will own and replace it."""

    scope: CallScope
    turn: LogicalTurnId = LogicalTurnId(0)
    cycle: AcousticCycleId = AcousticCycleId(0)
    first_cycle: AcousticCycleId = AcousticCycleId(0)
    connection_first_cycle: AcousticCycleId = AcousticCycleId(0)
    connection: SttConnectionId = SttConnectionId(0)
    last_edge: EdgeSequence = EdgeSequence(0)
    last_segment: SegmentSequence = SegmentSequence(0)
    finalize: FinalizeSequence = FinalizeSequence(0)
    last_finalize: FinalizeTicket | None = None
    revision: ContextRevision = ContextRevision(0)
    epoch: OutputEpoch = OutputEpoch(0)
    speaking: bool = False
    committed: bool = False
    segments: tuple[FinalSegment, ...] = ()
    characters: int = 0
    abstained: bool = False

    def owns_output(self, epoch: OutputEpoch, revision: ContextRevision) -> bool:
        return not self.abstained and epoch == self.epoch and revision == self.revision


@dataclass(frozen=True, slots=True)
class Transition:
    state: TurnState
    invalid: InvalidReason | None = None


def advance(state: TurnState, event: TurnEvent) -> Transition:
    match event:
        case VoiceStarted(edge=edge, connection=connection):
            if edge <= state.last_edge:
                return Transition(state, InvalidReason.DUPLICATE_EDGE)
            if connection < state.connection:
                return Transition(state, InvalidReason.STALE_CONNECTION)
            if state.speaking:
                return Transition(state, InvalidReason.DUPLICATE_EDGE)
            next_turn = (
                LogicalTurnId(state.turn + 1)
                if state.committed or not state.turn else state.turn
            )
            new_turn = next_turn != state.turn
            return Transition(replace(
                state, turn=next_turn, cycle=AcousticCycleId(state.cycle + 1),
                first_cycle=(AcousticCycleId(state.cycle + 1) if new_turn else state.first_cycle),
                connection_first_cycle=(
                    AcousticCycleId(state.cycle + 1)
                    if connection != state.connection else state.connection_first_cycle
                ),
                connection=connection, last_edge=edge, speaking=True, committed=False,
                epoch=OutputEpoch(state.epoch + 1),
                segments=() if new_turn else state.segments,
                characters=0 if new_turn else state.characters,
                abstained=False if new_turn else state.abstained,
                last_segment=(
                    SegmentSequence(0) if connection != state.connection else state.last_segment
                ),
            ))
        case VoiceStopped(edge=edge, cycle=cycle):
            if edge <= state.last_edge:
                return Transition(state, InvalidReason.DUPLICATE_EDGE)
            if cycle != state.cycle or not state.speaking:
                return Transition(state, InvalidReason.STALE_CYCLE)
            return Transition(replace(
                state, last_edge=edge, speaking=False,
                finalize=FinalizeSequence(state.finalize + 1),
                last_finalize=FinalizeTicket(
                    state.connection, cycle, FinalizeSequence(state.finalize + 1),
                ),
            ))
        case FinalSegment(connection=connection, cycle=cycle, sequence=sequence, text=text):
            if connection != state.connection:
                return Transition(state, InvalidReason.STALE_CONNECTION)
            if (cycle < state.first_cycle or cycle < state.connection_first_cycle
                    or cycle > state.cycle or not state.turn):
                return Transition(state, InvalidReason.STALE_CYCLE)
            if sequence <= state.last_segment:
                return Transition(state, InvalidReason.STALE_SEGMENT)
            if state.abstained or len(state.segments) >= MAX_TURN_SEGMENTS or (
                state.characters + len(text) > MAX_TURN_CHARACTERS
            ):
                return Transition(replace(
                    state, abstained=True, epoch=OutputEpoch(state.epoch + 1),
                ), InvalidReason.BUFFER_OVERFLOW)
            return Transition(replace(
                state, segments=(*state.segments, event),
                characters=state.characters + len(text), last_segment=sequence,
                revision=ContextRevision(state.revision + 1),
                epoch=OutputEpoch(state.epoch + 1) if state.committed else state.epoch,
            ))
        case CommitTurn(turn=turn, revision=revision):
            if turn != state.turn or state.committed or not state.turn:
                return Transition(state, InvalidReason.TURN_CLOSED)
            if revision != state.revision:
                return Transition(state, InvalidReason.STALE_REVISION)
            if state.abstained:
                return Transition(state, InvalidReason.BUFFER_OVERFLOW)
            return Transition(replace(state, committed=True))
        case InvalidateOutput(epoch=epoch):
            if epoch != state.epoch:
                return Transition(state, InvalidReason.STALE_EPOCH)
            return Transition(replace(state, epoch=OutputEpoch(state.epoch + 1)))
        case _ as unreachable:
            assert_never(unreachable)

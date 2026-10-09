from voice_agent.processors.runtime_frames import (
    AcousticCycleId,
    CallId,
    CallScope,
    ClockStamp,
    CommitTurn,
    ContextRevision,
    EdgeSequence,
    FinalSegment,
    InvalidateOutput,
    InvalidReason,
    MonotonicNs,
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


def _stamp(monotonic: int, wall: int) -> ClockStamp:
    return ClockStamp(MonotonicNs(monotonic), WallNs(wall), SampleIndex(0))


def _state() -> TurnState:
    return TurnState(CallScope(RunId("run"), CallId("call"), StreamId("stream")))


def test_cycles_revisions_and_monotonic_time() -> None:
    state = _state()
    start = _stamp(1_000, 5_000)
    stopped = _stamp(1_300, -90_000)

    state = advance(state, VoiceStarted(EdgeSequence(1), SttConnectionId(1), start)).state
    first_turn = state.turn
    first_cycle = state.cycle
    state = advance(state, VoiceStopped(EdgeSequence(2), first_cycle, stopped)).state
    state = advance(state, FinalSegment(
        SttConnectionId(1), first_cycle, SegmentSequence(1), "Leia o ",
    )).state
    state = advance(state, VoiceStarted(
        EdgeSequence(3), SttConnectionId(1), _stamp(1_400, 2_000_000),
    )).state
    state = advance(state, FinalSegment(
        SttConnectionId(1), state.cycle, SegmentSequence(2), "bloco C",
    )).state
    state = advance(state, FinalSegment(
        SttConnectionId(1), first_cycle, SegmentSequence(3), "!",
    )).state

    assert state.turn == first_turn
    assert state.cycle == AcousticCycleId(first_cycle + 1)
    assert state.revision == ContextRevision(3)
    assert "".join(segment.text for segment in state.segments) == "Leia o bloco C!"
    assert stopped.elapsed_ns(start) == 300
    assert state.finalize == 1
    assert state.last_finalize is not None
    assert state.last_finalize.connection == SttConnectionId(1)
    assert state.last_finalize.cycle == first_cycle


def test_stale_duplicate_and_overflow_events_do_not_reopen_state() -> None:
    state = advance(_state(), VoiceStarted(
        EdgeSequence(1), SttConnectionId(1), _stamp(0, 0),
    )).state
    cycle = state.cycle
    stopped = VoiceStopped(EdgeSequence(2), cycle, _stamp(5, 5))
    state = advance(state, stopped).state
    duplicate = advance(state, stopped)
    delayed_start = advance(state, VoiceStarted(
        EdgeSequence(1), SttConnectionId(1), _stamp(9, 9),
    ))

    assert duplicate.invalid is InvalidReason.DUPLICATE_EDGE
    assert delayed_start.invalid is InvalidReason.DUPLICATE_EDGE
    assert duplicate.state == delayed_start.state == state
    assert state.finalize == 1

    state = advance(state, FinalSegment(
        SttConnectionId(1), cycle, SegmentSequence(1), "x",
    )).state
    assert (advance(state, CommitTurn(state.turn, ContextRevision(0))).invalid
            is InvalidReason.STALE_REVISION)
    state = advance(state, CommitTurn(state.turn, state.revision)).state
    captured_epoch = state.epoch
    state = advance(state, FinalSegment(
        SttConnectionId(1), cycle, SegmentSequence(2), "y",
    )).state
    assert not state.owns_output(captured_epoch, ContextRevision(1))
    assert (advance(state, CommitTurn(state.turn, ContextRevision(1))).invalid
            is InvalidReason.TURN_CLOSED)

    previous_epoch = state.epoch
    state = advance(state, InvalidateOutput(previous_epoch)).state
    assert advance(state, InvalidateOutput(previous_epoch)).invalid is InvalidReason.STALE_EPOCH
    assert not state.owns_output(previous_epoch, state.revision)

    overflow = advance(state, FinalSegment(
        SttConnectionId(1), cycle, SegmentSequence(3), "a" * 8192,
    ))
    assert overflow.invalid is InvalidReason.BUFFER_OVERFLOW
    assert overflow.state.abstained
    assert overflow.state.characters == 2
    assert not overflow.state.owns_output(state.epoch, state.revision)
    assert advance(overflow.state, FinalSegment(
        SttConnectionId(1), cycle, SegmentSequence(4), "safe",
    )).invalid is InvalidReason.BUFFER_OVERFLOW


def test_old_connection_and_cycle_cannot_deliver_to_new_cycle() -> None:
    state = advance(_state(), VoiceStarted(
        EdgeSequence(1), SttConnectionId(1), _stamp(0, 0),
    )).state
    old_cycle = state.cycle
    state = advance(state, VoiceStopped(EdgeSequence(2), old_cycle, _stamp(1, 1))).state
    old_epoch = state.epoch
    state = advance(state, VoiceStarted(
        EdgeSequence(3), SttConnectionId(2), _stamp(2, 2),
    )).state

    assert advance(state, FinalSegment(
        SttConnectionId(1), old_cycle, SegmentSequence(1), "late",
    )).invalid is InvalidReason.STALE_CONNECTION
    assert advance(state, FinalSegment(
        SttConnectionId(2), old_cycle, SegmentSequence(1), "late",
    )).invalid is InvalidReason.STALE_CYCLE
    assert state.segments == ()
    assert not state.owns_output(old_epoch, state.revision)


def test_segment_count_limit_abstains_without_dropping_accepted_text() -> None:
    state = advance(_state(), VoiceStarted(
        EdgeSequence(1), SttConnectionId(1), _stamp(0, 0),
    )).state
    for sequence in range(1, 257):
        state = advance(state, FinalSegment(
            SttConnectionId(1), state.cycle, SegmentSequence(sequence), "a",
        )).state

    overflow = advance(state, FinalSegment(
        SttConnectionId(1), state.cycle, SegmentSequence(257), "b",
    ))

    assert overflow.invalid is InvalidReason.BUFFER_OVERFLOW
    assert overflow.state.characters == 256
    assert len(overflow.state.segments) == 256
    assert advance(overflow.state, CommitTurn(
        overflow.state.turn, overflow.state.revision,
    )).invalid is InvalidReason.BUFFER_OVERFLOW

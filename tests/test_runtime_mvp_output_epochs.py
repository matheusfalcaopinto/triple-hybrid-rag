from __future__ import annotations

import json

import pytest
from pipecat.frames.frames import InterruptionFrame
from pipecat.processors.frame_processor import FrameDirection
from runtime_twilio_output_support import (
    CALL_SID,
    STREAM_SID,
    InertPeer,
    make_stack,
    queue_partial_tail,
)

from voice_agent.processors.call_input_policy import (
    InputDecisionReason,
    InputIntent,
    InputPolicyResult,
)
from voice_agent.processors.runtime_frames import (
    CallId,
    CallScope,
    OutputEpoch,
    RunId,
    StreamId,
    SttConnectionId,
)
from voice_agent.runtime_mvp_session import MvpCallContinuationCoordinator, RuntimeMvpSession
from voice_agent.runtime_profiles import load_runtime_profile
from voice_agent.transports.playback_ledger import EpochState


def _new_session() -> tuple[RuntimeMvpSession, MvpCallContinuationCoordinator]:
    session = RuntimeMvpSession(
        load_runtime_profile("mvp-core"),
        CallScope(RunId("offline"), CallId(CALL_SID), StreamId(STREAM_SID)),
    )
    coordinator = MvpCallContinuationCoordinator(
        session,
        "offline-execution",
        ambiguous_ack_guard=False,
    )
    return session, coordinator


@pytest.mark.asyncio
async def test_coordinator_clear_precedes_media_and_suppresses_native_duplicate() -> None:
    peer = InertPeer()
    session, coordinator = _new_session()
    stack = await make_stack(
        peer,
        session=session,
        account_sid="AC00000000000000000000000000000000",
    )
    output = stack.transport.output()
    try:
        await queue_partial_tail(stack, captured_epoch=OutputEpoch(0))
        assert json.loads(await peer.outgoing.receive())["event"] == "media"
        assert json.loads(await peer.outgoing.receive())["event"] == "mark"

        await coordinator.stamp_vad_edge(started=True, connection=SttConnectionId(1))
        first_state = coordinator.turn_state
        assert first_state is not None
        assert session.observer.epoch == first_state.epoch == OutputEpoch(1)
        assert json.loads(await peer.outgoing.receive())["event"] == "clear"
        await queue_partial_tail(stack, captured_epoch=first_state.epoch)
        assert json.loads(await peer.outgoing.receive())["event"] == "media"
        assert json.loads(await peer.outgoing.receive())["event"] == "mark"

        await coordinator.preempt_for_input(InputPolicyResult(
            InputIntent.NEW_REQUEST,
            "Preciso remarcar a consulta",
            InputDecisionReason.SUBSTANTIVE_INPUT,
        ))
        next_state = coordinator.turn_state
        assert next_state is not None
        assert session.observer.epoch == next_state.epoch == OutputEpoch(2)
        assert json.loads(await peer.outgoing.receive())["event"] == "clear"

        await output.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        assert [json.loads(message)["event"] for message in peer.messages] == [
            "media",
            "mark",
            "clear",
            "media",
            "mark",
            "clear",
        ]

        await queue_partial_tail(stack, captured_epoch=next_state.epoch)
        assert json.loads(await peer.outgoing.receive())["event"] == "media"
        assert json.loads(await peer.outgoing.receive())["event"] == "mark"
        assert [json.loads(message)["event"] for message in peer.messages] == [
            "media",
            "mark",
            "clear",
            "media",
            "mark",
            "clear",
            "media",
            "mark",
        ]
        snapshot = session.ledger.snapshot()
        assert snapshot.epoch == next_state.epoch
        assert snapshot.epoch_state is EpochState.ACTIVE
    finally:
        await output.cleanup()
        session.close()


@pytest.mark.asyncio
async def test_failed_coordinator_clear_keeps_new_epoch_blocked() -> None:
    peer = InertPeer()
    peer.fail_clear = True
    session, coordinator = _new_session()
    stack = await make_stack(
        peer,
        session=session,
        account_sid="AC00000000000000000000000000000000",
    )
    try:
        await coordinator.stamp_vad_edge(started=True, connection=SttConnectionId(1))
        assert session.observer.epoch == OutputEpoch(0)
        assert session.ledger.snapshot().epoch_state is EpochState.CLEAR_FAILED

        await queue_partial_tail(stack, captured_epoch=OutputEpoch(1))
        await peer.failed.wait()
        assert peer.messages == []
        assert session.observer.epoch == OutputEpoch(0)
        assert session.ledger.snapshot().epoch_state is EpochState.CLEAR_FAILED
    finally:
        await stack.transport.output().cleanup()
        session.close()

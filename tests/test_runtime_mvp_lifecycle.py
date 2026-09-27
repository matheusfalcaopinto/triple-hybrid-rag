from __future__ import annotations

from pathlib import Path

import anyio
import pytest
from pipecat.frames.frames import (
    EndFrame,
    Frame,
)
from pipecat.pipeline.task import PipelineTask
from pipecat.processors.frame_processor import FrameProcessor
from runtime_mvp_lifecycle_scenarios import (
    IdleDisconnectCase,
    exercise_idle_disconnect_case,
)
from runtime_mvp_lifecycle_support import (
    acknowledge_twilio_mark,
    build_idle_pipeline,
    cleanup_idle_pipeline,
    idle_handler_for,
    owned_tts_contexts,
    receive_tts_request,
    receive_twilio_event,
)
from runtime_turn_pipeline_support import start_pipeline
from runtime_turn_pipeline_twilio import InertInputObservedOutputTransport

from voice_agent.call_lifecycle import (
    CallTerminationHandle,
    IdleDrainStatus,
    IdleOutputDrainOutcome,
)
from voice_agent.processors.output_lease import IdleOutputAdmission
from voice_agent.transports.playback_ledger import EvidenceState, LedgerStatus


@pytest.mark.asyncio
async def test_wait_idle_and_normal_drain_complete_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given an idle episode whose goodbye's final synthesized chunk is held.
    termination = CallTerminationHandle(call_sid="CA-TASK19-HAPPY")
    harness, tts = await build_idle_pipeline(
        monkeypatch,
        tmp_path,
        termination,
        hold_final_chunk=True,
    )
    assert isinstance(harness.transport, InertInputObservedOutputTransport)
    peer = harness.twilio_peer
    assert peer is not None
    session = harness.session
    assert session is not None
    idle = idle_handler_for(harness)
    contexts = owned_tts_contexts(harness)
    terminal_frame = anyio.Event()
    finished = anyio.Event()
    drain_entered = anyio.Event()
    drain_returned = anyio.Event()
    terminal_claimed = anyio.Event()
    ended: list[EndFrame] = []
    original_drainer = idle._idle_output_drainer
    original_terminal_claim = idle._idle_terminal_claim
    assert original_drainer is not None
    assert original_terminal_claim is not None

    async def observe_drainer(admission: IdleOutputAdmission) -> IdleOutputDrainOutcome:
        drain_entered.set()
        outcome = await original_drainer(admission)
        drain_returned.set()
        return outcome

    def observe_terminal_claim(outcome: IdleOutputDrainOutcome) -> bool:
        claimed = original_terminal_claim(outcome)
        terminal_claimed.set()
        return claimed

    idle._idle_output_drainer = observe_drainer
    idle._idle_terminal_claim = observe_terminal_claim

    async def observe_output(_processor: FrameProcessor, frame: Frame) -> None:
        if isinstance(frame, EndFrame):
            ended.append(frame)
            terminal_frame.set()

    @harness.task.event_handler("on_pipeline_finished")
    async def observe_finished(_task: PipelineTask, _frame: Frame) -> None:
        finished.set()

    harness.transport.output().add_event_handler("on_before_process_frame", observe_output)

    try:
        async with anyio.create_task_group() as task_group:
            await start_pipeline(harness, task_group)
            try:
                idle._warning_seconds = 0
                idle._max_warnings = 2
                idle._bot_has_spoken = True
                idle.notify_activity()

                warning_context, warning_text = await receive_tts_request(tts)
                assert warning_text == idle._warning_message
                warning_admission = idle._active_idle_admission
                assert warning_admission is not None
                try:
                    warning_media = await receive_twilio_event(peer, "media")
                except TimeoutError as error:
                    raise AssertionError(
                        f"no warning media; contexts={contexts!r}, "
                        f"peer_messages={peer.messages!r}, "
                        f"spans={session.ledger.snapshot().spans!r}"
                    ) from error
                warning_tail = await receive_twilio_event(peer, "media")
                warning_mark = await receive_twilio_event(peer, "mark")
                assert warning_media.media is not None
                assert warning_media.media.payload
                assert warning_tail.media is not None
                assert warning_tail.media.payload
                assert warning_mark.mark is not None
                warning_receipt = await acknowledge_twilio_mark(session, warning_mark.mark.name)
                assert warning_receipt.status is LedgerStatus.ACKNOWLEDGED

                try:
                    goodbye_context, goodbye_text = await receive_tts_request(tts)
                except TimeoutError as error:
                    raise AssertionError(
                        "idle warning did not release its lease for the next window: "
                        f"warning_owned={harness.coordinator.owns_idle_output(warning_admission)}, "
                        f"awaiting={idle._awaiting_bot_response}, "
                        f"ending={idle._ending_call}, "
                        f"timer_active={idle._idle_task is not None}, "
                        f"contexts={contexts!r}, peer_messages={peer.messages!r}"
                    ) from error
                with anyio.fail_after(5):
                    await tts.final_chunk_started.wait()
                assert goodbye_text == idle._goodbye_message
                assert goodbye_context != warning_context
                assert not terminal_frame.is_set()
                assert termination.idle_drain_outcome is None
                goodbye_admission = idle._active_idle_admission
                assert goodbye_admission is not None

                # Then the last chunk, paced media, and its identified mark complete the drain.
                goodbye_first_media = await receive_twilio_event(peer, "media")
                assert goodbye_first_media.media is not None
                assert goodbye_first_media.media.payload
                assert not terminal_frame.is_set()
                tts.allow_final_chunk.set()
                goodbye_media = await receive_twilio_event(peer, "media")
                goodbye_mark = await receive_twilio_event(peer, "mark")
                assert goodbye_media.media is not None
                assert goodbye_media.media.payload
                assert goodbye_mark.mark is not None
                expected_reference = session.observer.resolve_mark(goodbye_mark.mark.name)
                assert expected_reference is not None
                drain_state = session.idle_output_drain._active
                assert drain_state is not None, session.idle_output_drain.last_outcome
                assert drain_state.admission == goodbye_admission
                assert drain_state.mark == expected_reference
                assert drain_state.tail_samples is not None
                goodbye_receipt = await acknowledge_twilio_mark(session, goodbye_mark.mark.name)
                assert goodbye_receipt.status is LedgerStatus.ACKNOWLEDGED
                with anyio.fail_after(1):
                    await drain_entered.wait()
                with anyio.fail_after(1):
                    await drain_returned.wait()
                with anyio.fail_after(1):
                    await terminal_claimed.wait()
                with anyio.fail_after(3):
                    await terminal_frame.wait()
                assert idle.terminal_drain_outcome is not None
                assert idle.terminal_drain_outcome.status is IdleDrainStatus.ACKNOWLEDGED
                assert termination.idle_drain_outcome is not None
                assert termination.idle_drain_outcome.status is IdleDrainStatus.ACKNOWLEDGED
                with anyio.fail_after(5):
                    await finished.wait()
            finally:
                tts.allow_final_chunk.set()
                if not terminal_frame.is_set():
                    await harness.task.queue_frames([EndFrame()])
                    with anyio.move_on_after(3):
                        await finished.wait()

        assert termination.idle_drain_outcome is not None
        assert termination.idle_drain_outcome.status is IdleDrainStatus.ACKNOWLEDGED
        assert not termination.claim_idle_termination(termination.idle_drain_outcome)
        assert len(ended) == 1
        assert len(tts.texts) == 2
        assert harness.coordinator.generation == 0
        assert len(contexts) == 2
        assert len({context_id for context_id, _lease in contexts}) == 2
        assert all(lease.idle_output_id is not None for _context_id, lease in contexts)
        assert len({lease.idle_output_id for _context_id, lease in contexts}) == 2
        snapshot = session.ledger.snapshot()
        assert [mark.state for mark in snapshot.marks] == [
            EvidenceState.PROVIDER_ACKNOWLEDGED,
            EvidenceState.PROVIDER_ACKNOWLEDGED,
        ]
    finally:
        tts.allow_final_chunk.set()
        await cleanup_idle_pipeline(harness)


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", tuple(IdleDisconnectCase))
async def test_disconnect_missing_ack_and_late_timer_never_restart_speech(
    scenario: IdleDisconnectCase,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given one candidate idle path at a controlled lifecycle boundary.
    # When ACK, media failure, or disconnect changes that boundary, then it cannot restart speech.
    await exercise_idle_disconnect_case(scenario, monkeypatch, tmp_path)

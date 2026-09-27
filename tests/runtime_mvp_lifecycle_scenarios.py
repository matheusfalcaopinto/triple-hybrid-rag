from __future__ import annotations

from enum import StrEnum, unique
from pathlib import Path
from typing import assert_never

import anyio
import pytest
from pipecat.frames.frames import (
    EndFrame,
    Frame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
)
from pipecat.pipeline.task import PipelineTask
from pipecat.processors.frame_processor import FrameProcessor
from runtime_mvp_lifecycle_support import (
    acknowledge_twilio_mark,
    build_idle_pipeline,
    cleanup_idle_pipeline,
    idle_handler_for,
    receive_tts_request,
    receive_twilio_event,
)
from runtime_turn_pipeline_support import start_pipeline

from voice_agent.call_lifecycle import CallTerminationHandle, IdleDrainStatus
from voice_agent.processors.output_lease import IdleOutputAdmission
from voice_agent.transports.playback_ledger import LedgerStatus


@unique
class IdleDisconnectCase(StrEnum):
    SYNTHESIS = "synthesis"
    QUEUED_MEDIA = "queued_media"
    ACK = "ack"
    MISSING_ACK = "missing_ack"
    SEND_FAILURE = "send_failure"


async def exercise_idle_disconnect_case(
    scenario: IdleDisconnectCase,
    monkeypatch: pytest.MonkeyPatch,
    call_events_dir: Path,
) -> None:
    termination = CallTerminationHandle(call_sid=f"CA-TASK19-{scenario.value}")
    harness, tts = await build_idle_pipeline(
        monkeypatch,
        call_events_dir,
        termination,
        hold_before_audio=scenario is IdleDisconnectCase.SYNTHESIS,
    )
    peer = harness.twilio_peer
    session = harness.session
    assert peer is not None and session is not None
    peer.pause_next_media = scenario is IdleDisconnectCase.QUEUED_MEDIA
    peer.fail_media = scenario is IdleDisconnectCase.SEND_FAILURE
    idle = idle_handler_for(harness)
    finished = anyio.Event()
    ended: list[EndFrame] = []

    @harness.task.event_handler("on_pipeline_finished")
    async def observe_finished(_task: PipelineTask, _frame: Frame) -> None:
        finished.set()

    async def observe_output(_processor: FrameProcessor, frame: Frame) -> None:
        if isinstance(frame, EndFrame):
            ended.append(frame)

    harness.transport.output().add_event_handler("on_before_process_frame", observe_output)

    try:
        async with anyio.create_task_group() as task_group:
            await start_pipeline(harness, task_group)
            try:
                idle._warning_seconds = 0
                idle._max_warnings = 1
                idle._bot_has_spoken = True
                idle.notify_activity()
                idle_admission: IdleOutputAdmission | None = None
                _context_id, goodbye_text = await receive_tts_request(tts)
                assert goodbye_text == idle._goodbye_message
                externally_cancelled = False
                match scenario:
                    case IdleDisconnectCase.SYNTHESIS:
                        with anyio.fail_after(5):
                            await tts.goodbye_started.wait()
                        idle_admission = idle._active_idle_admission
                        assert idle_admission is not None
                        harness.coordinator.record_tool_started(
                            FunctionCallInProgressFrame("lookup", "late-tool", {}),
                        )
                        harness.coordinator.close()
                        await idle.deactivate()
                        tts.allow_goodbye_audio.set()
                        tts.allow_final_chunk.set()
                        externally_cancelled = True
                    case IdleDisconnectCase.QUEUED_MEDIA:
                        with anyio.fail_after(5):
                            await peer.send_paused_media.wait()
                        idle_admission = idle._active_idle_admission
                        assert idle_admission is not None
                        harness.coordinator.record_tool_started(
                            FunctionCallInProgressFrame("lookup", "late-tool", {}),
                        )
                        harness.coordinator.close()
                        await idle.deactivate()
                        peer.fail_media = True
                        peer.release_send_media.set()
                        externally_cancelled = True
                    case IdleDisconnectCase.ACK:
                        _ = await receive_twilio_event(peer, "media")
                        _ = await receive_twilio_event(peer, "mark")
                        idle_admission = idle._active_idle_admission
                        assert idle_admission is not None
                        harness.coordinator.record_tool_started(
                            FunctionCallInProgressFrame("lookup", "late-tool", {}),
                        )
                        harness.coordinator.close()
                        await idle.deactivate()
                        externally_cancelled = True
                    case IdleDisconnectCase.MISSING_ACK:
                        _ = await receive_twilio_event(peer, "media")
                        missing_ack = await receive_twilio_event(peer, "mark")
                        with anyio.fail_after(4):
                            await finished.wait()
                        assert termination.idle_drain_outcome is not None
                        assert termination.idle_drain_outcome.status is (
                            IdleDrainStatus.TIMEOUT_UNKNOWN
                        )
                        assert missing_ack.mark is not None
                        session = harness.session
                        assert session is not None
                        late_receipt = await acknowledge_twilio_mark(
                            session,
                            missing_ack.mark.name,
                        )
                        assert late_receipt.status is not LedgerStatus.ACKNOWLEDGED
                    case IdleDisconnectCase.SEND_FAILURE:
                        with anyio.fail_after(5):
                            await peer.failed_media.wait()
                        with anyio.fail_after(3):
                            await finished.wait()
                        assert termination.idle_drain_outcome is not None
                        assert termination.idle_drain_outcome.status is IdleDrainStatus.SEND_FAILURE
                    case unreachable:
                        assert_never(unreachable)

                prior_requests = tuple(tts.texts)
                await idle._idle_monitor()
                assert tuple(tts.texts) == prior_requests
                if externally_cancelled:
                    assert termination.idle_drain_outcome is None
                    assert idle_admission is not None
                    cancelled_drain = session.idle_output_drain.last_outcome
                    assert cancelled_drain is not None
                    assert cancelled_drain.output_id == idle_admission.output_id
                    assert cancelled_drain.status is IdleDrainStatus.CANCELLED
                    late_result = FunctionCallResultFrame(
                        "lookup",
                        "late-tool",
                        {},
                        {"success": True},
                    )
                    assert harness.coordinator.after_function_result_context_update(
                        late_result,
                    ) is False
                    cleanup_request = termination.request_stop("offline_test_cleanup")
                    assert cleanup_request.success is True
                    await termination.stop_if_requested()
                    with anyio.fail_after(3):
                        await finished.wait()
                assert len(ended) == 1
            finally:
                tts.allow_goodbye_audio.set()
                tts.allow_final_chunk.set()
                peer.release_send_media.set()
                if not termination.is_ending:
                    _ = termination.request_stop("offline_test_cleanup")
                await termination.stop_if_requested()
                if not finished.is_set():
                    with anyio.move_on_after(3):
                        await finished.wait()
    finally:
        await cleanup_idle_pipeline(harness)

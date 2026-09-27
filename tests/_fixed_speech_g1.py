from __future__ import annotations

from pathlib import Path

import anyio
import pytest
from pipecat.frames.frames import Frame
from runtime_mvp_lifecycle_support import (
    build_idle_pipeline,
    cleanup_idle_pipeline,
    drain_and_acknowledge_marks,
    idle_handler_for,
)
from runtime_turn_pipeline_support import start_pipeline
from runtime_turn_pipeline_twilio import InertInputObservedOutputTransport

from voice_agent.call_lifecycle import CallTerminationHandle, IdleDrainStatus


async def run_prepared_goodbye_ack_test(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    audio: bytes | None = None,
) -> None:
    from tests.test_fixed_speech_pipeline import SYNTHETIC_AUDIO, _patch_fixed_speech

    _patch_fixed_speech(monkeypatch, tmp_path, audio or SYNTHETIC_AUDIO)
    termination = CallTerminationHandle(call_sid="CA-FIXED-PREPARED-ACK")
    harness, _tts = await build_idle_pipeline(monkeypatch, tmp_path, termination)
    assert isinstance(harness.transport, InertInputObservedOutputTransport)
    peer = harness.twilio_peer
    assert peer is not None
    session = harness.session
    assert session is not None
    idle = idle_handler_for(harness)
    finished = anyio.Event()

    @harness.task.event_handler("on_pipeline_finished")
    async def _observe_finished(_task: object, _frame: Frame) -> None:
        finished.set()

    async with anyio.create_task_group() as task_group:
        await start_pipeline(harness, task_group)
        idle._warning_seconds = 0
        idle._max_warnings = 1
        idle._bot_has_spoken = True
        idle.notify_activity()

        mark_names = await drain_and_acknowledge_marks(session, peer)
        assert mark_names

        with anyio.move_on_after(5):
            await finished.wait()


    assert termination.idle_drain_outcome is not None
    assert termination.idle_drain_outcome.status is IdleDrainStatus.ACKNOWLEDGED
    assert idle.terminal_drain_outcome is not None
    assert idle.terminal_drain_outcome.status is IdleDrainStatus.ACKNOWLEDGED

    await cleanup_idle_pipeline(harness)

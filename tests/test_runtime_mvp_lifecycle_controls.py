from __future__ import annotations

from pathlib import Path

import pytest
from runtime_mvp_lifecycle_support import idle_handler_for
from runtime_turn_pipeline_support import build_runtime_pipeline

from voice_agent.call_interaction import CallInteractionHandle
from voice_agent.processors.idle_handler import IdleHandlerProcessor


@pytest.mark.asyncio
async def test_explicit_wait_and_voice_dtmf_return_keep_idle_armed() -> None:
    # Given an active candidate idle observer and an explicit user wait.
    idle = IdleHandlerProcessor(warning_seconds=60)
    idle._bot_has_spoken = True
    interaction = CallInteractionHandle(call_id="CA-TASK19-WAIT")
    interaction.attach_idle(idle)

    # When voice returns, then the wait closes and the configured idle window resumes.
    with interaction.active(invocation_id="wait-voice"):
        _ = interaction.wait_for_user(30)
    assert idle._idle_task is None
    interaction.notify_activity("voice")
    assert interaction.wait_deadline is None
    assert idle._idle_task is not None

    # When DTMF returns from a second wait, then it also resumes idle without terminal output.
    with interaction.active(invocation_id="wait-dtmf"):
        _ = interaction.wait_for_user(30)
    interaction.notify_activity("dtmf")
    assert interaction.wait_deadline is None
    assert idle._idle_task is not None
    assert idle.terminal_drain_outcome is None
    await idle.deactivate()


@pytest.mark.asyncio
async def test_baseline_keeps_legacy_idle_message_and_text_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given the default baseline profile.
    # When its pipeline is prepared, then it keeps the original text path.
    harness = await build_runtime_pipeline(
        monkeypatch,
        profile="baseline",
        transcript_texts=(),
        acknowledgements=(),
        call_events_dir=tmp_path,
    )
    idle = idle_handler_for(harness)
    assert idle._idle_output_admitter is None
    assert idle._idle_output_drainer is None
    assert idle._goodbye_message.endswith("Obrigado por ligar!")
    harness.close()

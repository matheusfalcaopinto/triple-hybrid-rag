from __future__ import annotations

import pytest
from pipecat.frames.frames import Frame, TranscriptionFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.cartesia.stt import CartesiaSTTService as NativeCartesiaSTTService
from pipecat.turns.user_start import TranscriptionUserTurnStartStrategy

from voice_agent import bot
from voice_agent.config import SETTINGS
from voice_agent.processors.call_continuation import (
    CallAwareLLMUserAggregator,
    CallContinuationCoordinator,
)
from voice_agent.processors.runtime_frames import CallId, CallScope, RunId, StreamId
from voice_agent.runtime_mvp_session import MvpCallContinuationCoordinator, RuntimeMvpSession
from voice_agent.runtime_profiles import ProfilePreparationError, load_runtime_profile
from voice_agent.tools._execution import ToolExecutionSession
from voice_agent.tools.policy import ToolRuntimeContext


@pytest.mark.asyncio
async def test_native_cartesia_final_frame_has_no_cycle_origin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = NativeCartesiaSTTService(api_key="offline-only")
    frames: list[Frame] = []

    async def capture(frame: Frame, _direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        frames.append(frame)

    async def no_metrics() -> None:
        return None

    async def no_text_handling(_text: str, _final: bool, _language: str | None) -> None:
        return None

    monkeypatch.setattr(service, "push_frame", capture)
    monkeypatch.setattr(service, "emit_stt_usage_metrics", no_metrics)
    monkeypatch.setattr(service, "_handle_transcription", no_text_handling)
    monkeypatch.setattr(service, "stop_processing_metrics", no_metrics)

    await service._on_transcript({"type": "transcript", "text": "sim", "is_final": True})
    await service._on_transcript({"type": "transcript", "text": "sim", "is_final": True})

    assert len(frames) == 2
    assert all(isinstance(frame, TranscriptionFrame) for frame in frames)
    assert [frame.result for frame in frames if isinstance(frame, TranscriptionFrame)] == [
        {"type": "transcript", "text": "sim", "is_final": True},
    ] * 2
    assert all(not frame.metadata for frame in frames)


@pytest.mark.asyncio
async def test_candidate_pipeline_fails_closed_before_provider_setup_without_cycle_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = RuntimeMvpSession(
        load_runtime_profile("mvp-core"),
        CallScope(RunId("offline"), CallId("CA-OFFLINE"), StreamId("MZ-OFFLINE")),
    )
    execution = ToolExecutionSession.from_runtime_context(
        ToolRuntimeContext(), call_sid="CA-OFFLINE",
    )
    coordinator = MvpCallContinuationCoordinator(
        session, execution.session_id, ambiguous_ack_guard=False,
    )

    def forbidden_provider(*_args: object, **_kwargs: object) -> None:
        pytest.fail("candidate pipeline constructed a provider without cycle attribution")

    monkeypatch.setattr(bot, "CartesiaSTTService", forbidden_provider)
    try:
        with pytest.raises(ProfilePreparationError, match="segment cycle attribution unavailable"):
            _ = await bot.create_bot_pipeline(
                transport=None,
                call_sid="CA-OFFLINE",
                execution_session=execution,
                continuation_coordinator=coordinator,
                mvp_session=session,
                enable_prefetch=False,
            )
        assert session.active and session.coordinator is coordinator
    finally:
        execution.close()
        session.close()


def test_baseline_context_aggregator_preserves_legacy_start_strategy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(SETTINGS, "stt_ambiguous_ack_guard", False)
    context = LLMContext(messages=[{"role": "system", "content": "offline"}], tools=[])
    coordinator = CallContinuationCoordinator(call_id="CA-BASELINE")

    class LLMWithCoordinator:
        continuation_coordinator: CallContinuationCoordinator = coordinator

    aggregator = bot._create_context_aggregator(context, LLMWithCoordinator())
    user = aggregator.user()
    assert isinstance(user, CallAwareLLMUserAggregator)
    strategies = user._params.user_turn_strategies

    assert strategies is not None
    start_strategies = strategies.start
    assert start_strategies is not None
    assert len(start_strategies) == 1
    assert isinstance(start_strategies[0], TranscriptionUserTurnStartStrategy)
    assert not coordinator.uses_contextual_input_policy

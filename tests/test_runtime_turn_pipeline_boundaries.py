from __future__ import annotations

from pathlib import Path

import anyio
import pytest
from pipecat.frames.frames import Frame, TranscriptionFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.cartesia.stt import CartesiaSTTService as NativeCartesiaSTTService
from pipecat.turns.user_start import TranscriptionUserTurnStartStrategy
from runtime_turn_pipeline_support import build_runtime_pipeline, end_pipeline, start_pipeline

from voice_agent import bot
from voice_agent.config import SETTINGS
from voice_agent.processors.call_continuation import (
    CallAwareLLMUserAggregator,
    CallContinuationCoordinator,
)
from voice_agent.processors.call_turn_start import CandidateCallInputUserTurnStartStrategy
from voice_agent.processors.runtime_frames import (
    STT_RECEIVER_BINDING_METADATA_KEY,
    AcousticCycleId,
    AcousticCycleSource,
    CallId,
    CallScope,
    RunId,
    StreamId,
    SttConnectionId,
    SttReceiverBinding,
)
from voice_agent.runtime_mvp_session import MvpCallContinuationCoordinator, RuntimeMvpSession
from voice_agent.runtime_profiles import load_runtime_profile
from voice_agent.services.cycle_bound_cartesia_stt import CycleBoundCartesiaSTTService


async def _source_cycle_coordinator() -> tuple[
    CallContinuationCoordinator,
    SttReceiverBinding,
]:
    scope = CallScope(RunId("offline"), CallId("CA-SOURCE"), StreamId("MZ-SOURCE"))
    connection = SttConnectionId(1)
    coordinator = CallContinuationCoordinator()
    coordinator.bind_call_scope(scope, connection, connection_generation=1)
    coordinator.bind_candidate_input_strategy(
        CandidateCallInputUserTurnStartStrategy(coordinator.input_policy_context)
    )
    edge = await coordinator.stamp_vad_edge(started=True, connection=connection)
    assert edge.cycle is not None
    binding = SttReceiverBinding(
        AcousticCycleSource(scope, connection, edge.cycle),
        connection_generation=2,
    )
    assert coordinator.bind_stt_receiver(binding)
    return coordinator, binding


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
async def test_candidate_pipeline_rejects_unbound_final_before_llm_or_tts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    harness = await build_runtime_pipeline(
        monkeypatch,
        profile="mvp-core",
        transcript_texts=("unbound final",),
        acknowledgements=(True,),
        call_events_dir=tmp_path,
    )
    try:
        stt_service = next(
            processor for processor in harness.pipeline.processors
            if isinstance(processor, CycleBoundCartesiaSTTService)
        )
        async with anyio.create_task_group() as task_group:
            await start_pipeline(harness, task_group)
            assert await harness.sockets.stt_connected.receive() == 0
            await stt_service.push_frame(TranscriptionFrame("unbound final", "caller", ""))
            assert harness.transcription_frames == []
            assert harness.llm_contexts == []
            assert harness.sockets.tts_sockets[0].tts_texts == []
            await end_pipeline(harness)
    finally:
        harness.close()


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


def test_candidate_coordinator_binds_the_call_owned_turn_state() -> None:
    session = RuntimeMvpSession(
        load_runtime_profile("mvp-core"),
        CallScope(RunId("offline"), CallId("CA-OWNED"), StreamId("MZ-OWNED")),
    )
    coordinator = MvpCallContinuationCoordinator(
        session, "execution-owned", ambiguous_ack_guard=False,
    )
    try:
        assert coordinator.turn_state is session.turn_state
        assert coordinator.turn_readiness_snapshot().state.scope == session.scope
    finally:
        session.close()


@pytest.mark.asyncio
async def test_source_cycle_admission_rejects_missing_receiver_binding() -> None:
    coordinator, _binding = await _source_cycle_coordinator()
    frame = TranscriptionFrame("untagged source text", "caller", "")

    assert await coordinator.admit_source_transcription(frame) is False


@pytest.mark.asyncio
async def test_source_cycle_admission_rejects_stale_cycle_binding() -> None:
    coordinator, binding = await _source_cycle_coordinator()
    stale_source = AcousticCycleSource(
        binding.source.scope,
        binding.source.connection,
        AcousticCycleId(0),
    )
    frame = TranscriptionFrame("old cycle text", "caller", "")
    frame.metadata[STT_RECEIVER_BINDING_METADATA_KEY] = SttReceiverBinding(
        stale_source,
        binding.connection_generation,
    )

    assert await coordinator.admit_source_transcription(frame) is False

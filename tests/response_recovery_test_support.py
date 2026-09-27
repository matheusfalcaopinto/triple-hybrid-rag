from __future__ import annotations

import pytest
from pipecat.frames.frames import (
    Frame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.openai.llm import OpenAILLMService

from tests.response_unit_test_support import sample_range, sent_mark, source_range, trimmed_span
from voice_agent.processors.call_continuation import (
    OUTPUT_LEASE_METADATA_KEY,
    CallAwareOpenAILLMService,
    CallContinuationCoordinator,
    OutputLease,
)
from voice_agent.processors.call_turn_start import CandidateCallInputUserTurnStartStrategy
from voice_agent.processors.response_recovery_models import (
    CutClassification,
    CutReason,
    FalseCutEvidence,
    ResponseSuspensionRequest,
)
from voice_agent.processors.response_unit_models import (
    PresentationTimeNs,
    PresentationTimeRange,
    ResponseCheckpoint,
    ResponseOwner,
    SampleRateHz,
    UnitAlignment,
)
from voice_agent.processors.response_unit_text import ResponseUnitIndex
from voice_agent.processors.response_units import ResponseUnitTracker
from voice_agent.processors.runtime_frames import (
    AcousticCycleId,
    AcousticCycleSource,
    CallId,
    CallScope,
    ContextRevision,
    EdgeSequence,
    FinalSegment,
    LogicalTurnId,
    OutputEpoch,
    RunId,
    SegmentSequence,
    StreamId,
    SttConnectionId,
    SttReceiverBinding,
    TurnState,
)
from voice_agent.transports.playback_ledger import PlaybackEvidenceLedger


class ToolParams:
    async def result_callback(self, result: dict[str, str]) -> None:
        del result


def capture_llm_frames(
    monkeypatch: pytest.MonkeyPatch,
) -> dict[OpenAILLMService, list[Frame]]:
    captured: dict[OpenAILLMService, list[Frame]] = {}

    async def push(
        service: OpenAILLMService,
        frame: Frame,
        direction: FrameDirection = FrameDirection.DOWNSTREAM,
    ) -> None:
        del direction
        captured.setdefault(service, []).append(frame)

    monkeypatch.setattr(OpenAILLMService, "push_frame", push)
    return captured


async def eligible_call() -> tuple[
    LLMContext,
    CallContinuationCoordinator,
    CallAwareOpenAILLMService,
    OutputLease,
]:
    intent = "Qual o horário da consulta?"
    context = LLMContext(
        messages=[{"role": "user", "content": intent}],
        tools=[],
    )
    coordinator = CallContinuationCoordinator(call_id="call-18")
    coordinator.bind_context(context)
    scope = CallScope(RunId("run-18"), CallId("call-18"), StreamId("stream-18"))
    connection = SttConnectionId(4)
    cycle = AcousticCycleId(2)
    segment = FinalSegment(connection, cycle, SegmentSequence(1), intent)
    state = TurnState(
        scope=scope,
        turn=LogicalTurnId(1),
        cycle=cycle,
        connection=connection,
        last_edge=EdgeSequence(2),
        last_segment=SegmentSequence(1),
        revision=ContextRevision(4),
        epoch=OutputEpoch(7),
        segments=(segment,),
        characters=len(intent),
    )
    coordinator.bind_turn_state(state, connection_generation=4)
    binding = SttReceiverBinding(AcousticCycleSource(scope, connection, cycle), 5)
    assert coordinator.bind_stt_receiver(binding)
    coordinator.bind_candidate_input_strategy(
        CandidateCallInputUserTurnStartStrategy(coordinator.input_policy_context),
    )
    coordinator.on_generation_ready = lambda _payload: None
    await coordinator.on_user_context_updated()
    lease = coordinator.queued_output_lease
    assert lease is not None
    context_frame = LLMContextFrame(context)
    assert coordinator.stamp_generation_frame(context_frame, lease)
    assert coordinator.observe_generation_request(context_frame)
    start = LLMFullResponseStartFrame()
    start.metadata[OUTPUT_LEASE_METADATA_KEY] = lease
    end = LLMFullResponseEndFrame()
    end.metadata[OUTPUT_LEASE_METADATA_KEY] = lease
    assert await coordinator.observe_llm_output_frame(start)
    assert await coordinator.observe_llm_output_frame(end)
    llm = CallAwareOpenAILLMService(
        api_key="offline-test-key",
        settings=CallAwareOpenAILLMService.Settings(model="offline-test-model"),
        continuation_coordinator=coordinator,
    )
    return context, coordinator, llm, lease


def tracked_response(
    owner: ResponseOwner,
    text: str,
) -> tuple[ResponseUnitTracker, ResponseCheckpoint]:
    tracker = ResponseUnitTracker(owner)
    _ = tracker.observe_text(text)
    _ = tracker.finish_text()
    assert tracker.observe_trimmed_span(trimmed_span(owner, 0, len(text)))
    for unit in tracker.units:
        assert tracker.observe_alignment(
            UnitAlignment(
                owner=owner,
                unit_index=unit.index,
                text=unit.text,
                source_samples=source_range(unit.character_start, unit.character_end),
                pts=PresentationTimeRange(
                    PresentationTimeNs(int(unit.index) * 1_000_000_000 + 1),
                    PresentationTimeNs(int(unit.index) * 1_000_000_000 + 500_000_001),
                ),
                sample_rate_hz=SampleRateHz(8000),
            ),
        )
    ledger = PlaybackEvidenceLedger(owner.output_lease.output_epoch)
    first_unit = tracker.units[0]
    _ = sent_mark(
        ledger,
        owner.output_lease.output_epoch,
        sample_range(0, first_unit.character_end),
    )
    checkpoint = tracker.checkpoint(ledger.snapshot(), current_owner=owner)
    return tracker, checkpoint


def suspension_request(
    tracker: ResponseUnitTracker,
    checkpoint: ResponseCheckpoint,
    *,
    generated_complete: bool = True,
    uncertain_units: tuple[ResponseUnitIndex, ...] | None = None,
) -> ResponseSuspensionRequest:
    uncertainty = uncertain_units
    if uncertainty is None:
        uncertainty = (tracker.units[1].index,) if len(tracker.units) > 1 else ()
    return ResponseSuspensionRequest(
        tracker=tracker,
        checkpoints=(checkpoint,),
        uncertain_units=uncertainty,
        cut_reason=CutReason.EARLY_OUTPUT_END,
        generation_complete=generated_complete,
    )


def false_cut(lease: OutputLease, classification: CutClassification) -> FalseCutEvidence:
    return FalseCutEvidence(classification, lease.generation, lease)

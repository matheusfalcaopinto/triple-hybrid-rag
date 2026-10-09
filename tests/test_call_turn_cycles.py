from __future__ import annotations

from typing import Any

import pytest
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    Frame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    InputAudioRawFrame,
    LLMContextAssistantTurnFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMUserAggregator,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.turns.user_start import UserTurnStartedParams
from pipecat.turns.user_turn_controller import UserTurnController
from pipecat.turns.user_turn_strategies import UserTurnStrategies

from voice_agent.processors.call_continuation import (
    CallAwareLLMUserAggregator,
    CallAwareOpenAILLMService,
    CallContinuationCoordinator,
    ClarificationRequest,
    ContinuationReceipt,
    OutputInvalidation,
    OutputLease,
)
from voice_agent.processors.call_input_policy import InputIntent
from voice_agent.processors.call_turn_start import CandidateCallInputUserTurnStartStrategy
from voice_agent.processors.runtime_frames import (
    CallId,
    CallScope,
    LogicalTurnId,
    RunId,
    StreamId,
    SttConnectionId,
)

_OUTPUT_LEASE_KEY = "voice_runtime_output_lease"


def _candidate_coordinator(
    ready: list[dict[str, Any]],
    invalidations: list[OutputInvalidation] | None = None,
    clarifications: list[ClarificationRequest] | None = None,
) -> tuple[CallContinuationCoordinator, CandidateCallInputUserTurnStartStrategy, LLMContext]:
    coordinator = CallContinuationCoordinator(
        on_generation_ready=ready.append,
        on_output_invalidated=invalidations.append if invalidations is not None else None,
        on_clarification_ready=clarifications.append if clarifications is not None else None,
    )
    context = LLMContext()
    coordinator.bind_context(context)
    coordinator.bind_call_scope(
        CallScope(RunId("run"), CallId("call"), StreamId("stream")),
        SttConnectionId(1),
        1,
    )
    strategy = CandidateCallInputUserTurnStartStrategy(coordinator.input_policy_context)
    coordinator.bind_candidate_input_strategy(strategy)
    return coordinator, strategy, context


@pytest.mark.asyncio
async def test_vad_edge_identity_is_shared_and_out_of_order_local_stop_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator = CallContinuationCoordinator()
    coordinator.bind_call_scope(
        CallScope(RunId("run"), CallId("call"), StreamId("stream")),
        SttConnectionId(1),
        1,
    )
    user = CallAwareLLMUserAggregator(
        LLMContext(),
        continuation_coordinator=coordinator,
    )
    local_frames: list[Frame] = []
    upstream_frames: list[Frame] = []

    async def queue_local(frame: Frame) -> None:
        local_frames.append(frame)

    async def push_upstream(
        frame: Frame,
        direction: FrameDirection = FrameDirection.DOWNSTREAM,
    ) -> None:
        assert direction is FrameDirection.UPSTREAM
        upstream_frames.append(frame)

    monkeypatch.setattr(user, "queue_frame", queue_local)
    monkeypatch.setattr(user, "push_frame", push_upstream)
    async def ignore_audio_in_base(
        aggregator: LLMUserAggregator,
        frame: Frame,
        direction: FrameDirection,
    ) -> None:
        del aggregator, frame, direction

    monkeypatch.setattr(LLMUserAggregator, "process_frame", ignore_audio_in_base)
    await user.process_frame(
        InputAudioRawFrame(b"\x00\x00" * 160, sample_rate=8000, num_channels=1),
        FrameDirection.DOWNSTREAM,
    )
    await user._queued_broadcast_frame(VADUserStartedSpeakingFrame, start_secs=0.1)
    await user._queued_broadcast_frame(VADUserStoppedSpeakingFrame, stop_secs=0.2)
    await user._queued_broadcast_frame(VADUserStartedSpeakingFrame, start_secs=0.3)

    assert len(local_frames) == len(upstream_frames) == 3
    local_identities = [coordinator.vad_edge_identity_for_frame(frame) for frame in local_frames]
    upstream_identities = [
        coordinator.vad_edge_identity_for_frame(frame) for frame in upstream_frames
    ]
    assert local_identities == upstream_identities
    assert local_identities[0] is upstream_identities[0]
    assert local_identities[1] is upstream_identities[1]
    assert local_identities[0] is not None
    assert local_identities[2] is not None
    assert local_identities[0].sample_watermark == 160
    assert coordinator.accept_local_vad_edge(local_frames[0])
    assert coordinator.accept_local_vad_edge(local_frames[2])
    assert not coordinator.accept_local_vad_edge(local_frames[1])
    state = coordinator.turn_state
    assert state is not None
    assert state.speaking
    assert state.cycle == local_identities[2].cycle


@pytest.mark.asyncio
async def test_candidate_aggregator_passes_ack_and_following_request_to_contextual_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    suppressed_invalidations: list[OutputInvalidation] = []
    coordinator = CallContinuationCoordinator(on_output_invalidated=suppressed_invalidations.append)
    await coordinator.observe_frame(BotStartedSpeakingFrame())
    await coordinator.observe_frame(LLMContextAssistantTurnFrame("Estou explicando.", ""))
    strategy = CandidateCallInputUserTurnStartStrategy(coordinator.input_policy_context)
    params = LLMUserAggregatorParams(
        user_turn_strategies=UserTurnStrategies(start=[strategy]),
    )
    user = CallAwareLLMUserAggregator(
        LLMContext(),
        continuation_coordinator=coordinator,
        params=params,
    )
    received_frames: list[Frame] = []

    async def process_with_candidate_policy(
        aggregator: LLMUserAggregator,
        frame: Frame,
        direction: FrameDirection,
    ) -> None:
        del aggregator, direction
        received_frames.append(frame)
        if isinstance(frame, TranscriptionFrame):
            _ = await strategy.process_frame(frame)

    monkeypatch.setattr(LLMUserAggregator, "process_frame", process_with_candidate_policy)
    acknowledgment = TranscriptionFrame("aham", "caller", "")
    request_fragment = TranscriptionFrame(", mas mude de assunto", "caller", "")

    await user.process_frame(acknowledgment, FrameDirection.DOWNSTREAM)
    await user.process_frame(request_fragment, FrameDirection.DOWNSTREAM)

    assert received_frames == [acknowledgment, request_fragment]
    assert strategy.last_decision is not None
    assert strategy.last_decision.intent is InputIntent.NEW_REQUEST
    assert strategy.last_decision.raw_input == "aham, mas mude de assunto"
    assert len(suppressed_invalidations) == 1


async def _accept_candidate_input(
    coordinator: CallContinuationCoordinator,
    strategy: CandidateCallInputUserTurnStartStrategy,
    text: str,
) -> tuple[TranscriptionFrame, OutputLease]:
    _ = await coordinator.stamp_vad_edge(started=True)
    frame = TranscriptionFrame(text, "caller", "")
    _ = await strategy.process_frame(frame)
    decision = strategy.last_decision
    assert decision is not None
    await coordinator.preempt_for_input(decision)
    assert await coordinator.observe_candidate_input(decision, frame)
    _ = await coordinator.stamp_vad_edge(started=False)
    await coordinator.on_user_context_updated(request_generation=False)

    lease_value = coordinator.queued_output_lease
    assert lease_value is not None
    return frame, lease_value


@pytest.mark.asyncio
async def test_current_input_and_tool_result_produce_one_owned_generation() -> None:
    ready: list[dict[str, Any]] = []
    events: list[ContinuationReceipt] = []
    coordinator, strategy, context = _candidate_coordinator(ready)
    coordinator.on_event = events.append
    await coordinator.observe_frame(LLMContextAssistantTurnFrame("Você confirma?", ""))

    user_frame, input_lease = await _accept_candidate_input(coordinator, strategy, "sim")

    assert user_frame.text == "sim"
    assert strategy.last_decision is not None
    assert strategy.last_decision.intent is InputIntent.ANSWER
    assert not await coordinator.observe_candidate_input(strategy.last_decision, user_frame)
    assert len(ready) == 1
    assert input_lease.generation == 1
    assert input_lease.turn == LogicalTurnId(1)
    assert input_lease.context_revision == coordinator.context_revision
    readiness = coordinator.turn_readiness_snapshot()
    assert readiness.connection_generation == coordinator.connection_generation == 1
    assert readiness.state.last_finalize is not None
    assert input_lease.revision is not None
    assert readiness.state.owns_output(input_lease.output_epoch, input_lease.revision)
    context_frame = LLMContextFrame(context)
    assert coordinator.stamp_generation_frame(context_frame, input_lease)
    assert coordinator.observe_generation_request(context_frame)
    assert not coordinator.observe_generation_request(context_frame)

    tool_frame = FunctionCallInProgressFrame("lookup", "lookup-1", {})
    tool_frame.metadata[_OUTPUT_LEASE_KEY] = input_lease
    coordinator.record_tool_started(tool_frame)
    result_frame = FunctionCallResultFrame(
        "lookup",
        "lookup-1",
        {},
        {"success": True, "value": "found"},
        properties=coordinator.properties_for_tool_result(
            function_name="lookup",
            tool_call_id="lookup-1",
            result={"success": True, "value": "found"},
        ),
    )
    callback = coordinator.prepare_function_result(result_frame)
    assert callback is not None
    await callback()
    assert coordinator.after_function_result_context_update(
        result_frame,
        context_revision_already_counted=True,
    )

    next_strategy = CandidateCallInputUserTurnStartStrategy(coordinator.input_policy_context)
    coordinator.bind_candidate_input_strategy(next_strategy)
    _ = await coordinator.stamp_vad_edge(started=True)
    next_input = TranscriptionFrame("Preciso remarcar a consulta", "caller", "")
    _ = await next_strategy.process_frame(next_input)
    next_decision = next_strategy.last_decision
    assert next_decision is not None
    assert next_decision.intent is InputIntent.NEW_REQUEST
    await coordinator.preempt_for_input(next_decision)
    assert await coordinator.observe_candidate_input(next_decision, next_input)
    _ = await coordinator.stamp_vad_edge(started=False)
    await coordinator.on_user_context_updated(request_generation=False)
    await coordinator.prepare_generation_if_ready()
    await coordinator.prepare_generation_if_ready()

    assert len(ready) == 2
    continuation_lease = ready[1]["output_lease"]
    assert isinstance(continuation_lease, OutputLease)
    assert continuation_lease.generation == 2
    assert continuation_lease.context_revision == input_lease.context_revision + 2
    assert ready[1]["causes"] == ["tool_result", "voice"]
    assert ready[1]["tool_call_ids"] == ["lookup-1"]
    combined_frame = LLMContextFrame(context)
    assert coordinator.stamp_generation_frame(combined_frame, continuation_lease)
    assert coordinator.observe_generation_request(combined_frame)
    assert not coordinator.observe_generation_request(combined_frame)
    requested = [event for event in events if event.event == "generation_requested"]
    assert [event.generation for event in requested] == [1, 2]
    assert requested[-1].causes == ("tool_result", "voice")


@pytest.mark.asyncio
async def test_clarification_preemption_stale_control_and_timeout_do_not_restart_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [100.0]
    monkeypatch.setattr("voice_agent.processors.call_continuation.time.monotonic", lambda: clock[0])
    ready: list[dict[str, Any]] = []
    invalidations: list[OutputInvalidation] = []
    clarifications: list[ClarificationRequest] = []
    coordinator, first_strategy, context = _candidate_coordinator(
        ready,
        invalidations,
        clarifications,
    )
    _, old_lease = await _accept_candidate_input(
        coordinator,
        first_strategy,
        "Preciso mudar o horário",
    )
    admitted_frame = LLMContextFrame(context)
    assert coordinator.stamp_generation_frame(admitted_frame, old_lease)
    assert coordinator.observe_generation_request(admitted_frame)

    tool_frame = FunctionCallInProgressFrame("lookup", "late-lookup", {})
    tool_frame.metadata[_OUTPUT_LEASE_KEY] = old_lease
    coordinator.record_tool_started(tool_frame)
    response_end = LLMFullResponseEndFrame()
    response_end.metadata[_OUTPUT_LEASE_KEY] = old_lease
    assert await coordinator.observe_frame(response_end)

    await coordinator.stamp_vad_edge(started=True)
    stale_start = LLMFullResponseStartFrame()
    stale_start.metadata[_OUTPUT_LEASE_KEY] = old_lease
    assert not await coordinator.observe_frame(stale_start)
    second_strategy = CandidateCallInputUserTurnStartStrategy(coordinator.input_policy_context)
    turn_strategies = UserTurnStrategies(start=[second_strategy])
    user = CallAwareLLMUserAggregator(
        context,
        continuation_coordinator=coordinator,
        params=LLMUserAggregatorParams(user_turn_strategies=turn_strategies),
    )
    explanation = LLMContextAssistantTurnFrame("Estou explicando a opção.", "")
    await coordinator.observe_frame(explanation)

    ambiguous_frame = TranscriptionFrame("obrigado", "caller", "")
    _ = await second_strategy.process_frame(ambiguous_frame)
    ambiguous_decision = second_strategy.last_decision
    assert ambiguous_decision is not None
    assert ambiguous_decision.intent is InputIntent.AMBIGUOUS
    assert not await coordinator.observe_candidate_input(ambiguous_decision, ambiguous_frame)
    clock[0] = 100.4
    assert not await coordinator.expire_ambiguity_window()
    assert clarifications == []

    clear_frame = TranscriptionFrame(" pare", "caller", "")
    _ = await second_strategy.process_frame(clear_frame)
    clear_decision = second_strategy.last_decision
    assert clear_decision is not None
    assert clear_decision.intent is InputIntent.STOP
    order: list[str] = []
    invalidations.clear()

    async def clear_output(invalidation: OutputInvalidation) -> None:
        invalidations.append(invalidation)
        order.append("clear")

    coordinator.on_output_invalidated = clear_output

    async def native_turn_start(
        aggregator: LLMUserAggregator,
        controller: UserTurnController,
        start_strategy: CandidateCallInputUserTurnStartStrategy,
        params: UserTurnStartedParams,
    ) -> None:
        del aggregator, controller, start_strategy, params
        order.append("native_interrupt")

    monkeypatch.setattr(LLMUserAggregator, "_on_user_turn_started", native_turn_start)
    controller = UserTurnController(user_turn_strategies=turn_strategies)
    await user._on_user_turn_started(
        controller,
        second_strategy,
        UserTurnStartedParams(enable_interruptions=True, enable_user_speaking_frames=True),
    )
    assert order == ["clear", "native_interrupt"]
    assert await coordinator.observe_candidate_input(clear_decision, clear_frame)
    clock[0] = 101.0
    await coordinator.stamp_vad_edge(started=False)
    assert not await coordinator.expire_ambiguity_window()

    stale_context = LLMContextFrame(context)
    stale_context.metadata[_OUTPUT_LEASE_KEY] = old_lease
    native_inputs: list[Frame] = []

    async def native_llm_process(
        service: OpenAILLMService,
        frame: Frame,
        direction: FrameDirection,
    ) -> None:
        del service, direction
        native_inputs.append(frame)

    monkeypatch.setattr(OpenAILLMService, "process_frame", native_llm_process)
    llm = CallAwareOpenAILLMService(
        api_key="offline-test-key",
        settings=CallAwareOpenAILLMService.Settings(model="offline-test-model"),
        continuation_coordinator=coordinator,
    )
    await llm.process_frame(stale_context, FrameDirection.DOWNSTREAM)

    stale_end = LLMFullResponseEndFrame()
    stale_end.metadata[_OUTPUT_LEASE_KEY] = old_lease
    native_controls: list[Frame] = []

    async def native_llm_push(
        service: OpenAILLMService,
        frame: Frame,
        direction: FrameDirection = FrameDirection.DOWNSTREAM,
    ) -> None:
        del service, direction
        native_controls.append(frame)

    monkeypatch.setattr(OpenAILLMService, "push_frame", native_llm_push)
    await llm.push_frame(stale_end, FrameDirection.DOWNSTREAM)

    late_result = FunctionCallResultFrame(
        "lookup",
        "late-lookup",
        {},
        {"success": True, "value": "late"},
        properties=coordinator.properties_for_tool_result(
            function_name="lookup",
            tool_call_id="late-lookup",
            result={"success": True, "value": "late"},
        ),
    )
    result_callback = coordinator.prepare_function_result(late_result)
    assert result_callback is not None
    await result_callback()
    assert not coordinator.after_function_result_context_update(
        late_result,
        context_revision_already_counted=True,
    )
    await coordinator.prepare_generation_if_ready()

    assert native_inputs == []
    assert native_controls == []
    assert len(ready) == 1
    assert len(clarifications) == 0
    assert len(invalidations) == 1


@pytest.mark.asyncio
async def test_ambiguous_input_requests_one_clarification_only_after_vad_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [50.0]
    monkeypatch.setattr("voice_agent.processors.call_continuation.time.monotonic", lambda: clock[0])
    ready: list[dict[str, Any]] = []
    clarifications: list[ClarificationRequest] = []
    coordinator, strategy, _ = _candidate_coordinator(ready, clarifications=clarifications)
    await coordinator.stamp_vad_edge(started=True)
    await coordinator.observe_frame(LLMContextAssistantTurnFrame("Uma explicação.", ""))
    frame = TranscriptionFrame("aham", "caller", "")
    _ = await strategy.process_frame(frame)
    decision = strategy.last_decision
    assert decision is not None
    assert decision.intent is InputIntent.AMBIGUOUS
    assert not await coordinator.observe_candidate_input(decision, frame)

    clock[0] = 50.2
    assert not await coordinator.expire_ambiguity_window()
    await coordinator.stamp_vad_edge(started=False)
    assert clarifications == []
    clock[0] = 50.31

    assert await coordinator.expire_ambiguity_window()
    assert not await coordinator.expire_ambiguity_window()
    assert [request.raw_input for request in clarifications] == ["aham"]
    assert ready == []

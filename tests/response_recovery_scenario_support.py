from __future__ import annotations

from collections.abc import Sequence
from unittest.mock import AsyncMock

import pytest
from pipecat.adapters.schemas.function_schema import FunctionSchema
from pipecat.frames.frames import (
    FunctionCallFromLLM,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TranscriptionFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.openai.llm import OpenAILLMService

from tests.response_recovery_test_support import (
    ToolParams,
    capture_llm_frames,
    eligible_call,
    false_cut,
    suspension_request,
    tracked_response,
)
from voice_agent.processors.call_continuation import (
    OUTPUT_LEASE_METADATA_KEY,
    CallAwareLLMAssistantAggregator,
)
from voice_agent.processors.call_input_policy import InputIntent, classify_call_input
from voice_agent.processors.response_recovery_models import (
    ContinueSpeechOnly,
    CutClassification,
    RecoveryUnavailableReason,
    ResponseSuspensionRequest,
    ResumeUnavailable,
    SpeechOnlyContext,
    SuspendedResponse,
)
from voice_agent.processors.response_unit_models import ResponseId, ResponseOwner


async def exercise_resume_rejections(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = capture_llm_frames(monkeypatch)
    for text, expected_intent in (
        ("Pare", InputIntent.STOP),
        ("Espere", InputIntent.WAIT),
        ("Quero falar sobre outra reserva", InputIntent.NEW_REQUEST),
    ):
        context, coordinator, llm, lease = await eligible_call()
        owner = ResponseOwner(ResponseId(f"speech-{text}"), lease)
        tracker, checkpoint = tracked_response(owner, "Primeira. Segunda.")
        suspended = coordinator.suspend_response(suspension_request(tracker, checkpoint))
        assert isinstance(suspended, SuspendedResponse)
        decision = classify_call_input(text, coordinator.input_policy_context())
        assert decision.intent is expected_intent
        assert await coordinator.observe_candidate_input(
            decision,
            TranscriptionFrame(text, "caller", ""),
        )
        result = await coordinator.resume_suspended_response(
            suspended.resume_token,
            false_cut(lease, CutClassification.CONFIRMED_FALSE_CUT),
        )
        assert isinstance(result, ResumeUnavailable)
        assert not captured.get(llm)
        assert len(context.get_messages()) == 1

    _context, coordinator, llm, lease = await eligible_call()
    owner = ResponseOwner(ResponseId("speech-unknown"), lease)
    tracker, checkpoint = tracked_response(owner, "Primeira. Segunda.")
    checkpoint_request = suspension_request(tracker, checkpoint)
    missing = coordinator.suspend_response(
        ResponseSuspensionRequest(
            tracker,
            (),
            checkpoint_request.uncertain_units,
            checkpoint_request.cut_reason,
            True,
        ),
    )
    ambiguous = coordinator.suspend_response(
        ResponseSuspensionRequest(
            tracker,
            (checkpoint, checkpoint),
            checkpoint_request.uncertain_units,
            checkpoint_request.cut_reason,
            True,
        ),
    )
    assert isinstance(missing, ResumeUnavailable)
    assert missing.reason is RecoveryUnavailableReason.CHECKPOINT_MISSING
    assert isinstance(ambiguous, ResumeUnavailable)
    assert ambiguous.reason is RecoveryUnavailableReason.CHECKPOINT_AMBIGUOUS
    assert not captured.get(llm)

    _context, coordinator, llm, lease = await eligible_call()
    owner = ResponseOwner(ResponseId("speech-unconfirmed-cut"), lease)
    tracker, checkpoint = tracked_response(owner, "Primeira. Segunda.")
    suspended = coordinator.suspend_response(suspension_request(tracker, checkpoint))
    assert isinstance(suspended, SuspendedResponse)
    unconfirmed = await coordinator.resume_suspended_response(
        suspended.resume_token,
        false_cut(lease, CutClassification.UNCONFIRMED),
    )
    assert isinstance(unconfirmed, ResumeUnavailable)
    assert unconfirmed.reason is RecoveryUnavailableReason.CUT_NOT_CONFIRMED_FALSE
    assert not captured.get(llm)

    context, coordinator, llm, lease = await eligible_call()
    owner = ResponseOwner(ResponseId("speech-inference"), lease)
    tracker, checkpoint = tracked_response(owner, "Resposta parcial.")
    suspended = coordinator.suspend_response(
        suspension_request(tracker, checkpoint, generated_complete=False),
    )
    assert isinstance(suspended, SuspendedResponse)
    effects: list[str] = []

    async def registered_effect(_params: ToolParams) -> None:
        effects.append("write")

    llm.register_function("save_fact", registered_effect)
    context.set_tools([FunctionSchema("save_fact", "Synthetic inert write", {}, [])])
    source_tools = context.tools

    async def ignored_tool_choice(
        service: OpenAILLMService,
        speech_context: LLMContext,
    ) -> None:
        assert isinstance(speech_context, SpeechOnlyContext)
        assert speech_context.tool_choice == "none"
        assert speech_context.tools == source_tools
        original_users = _user_message_count(context)
        request_users = _user_message_count(speech_context)
        assert request_users == original_users
        await service.run_function_calls(
            [
                FunctionCallFromLLM(
                    function_name="save_fact",
                    tool_call_id="late-call",
                    arguments={},
                    context=speech_context,
                ),
            ],
        )

    async def dispatch_registered(
        _service: OpenAILLMService,
        function_calls: Sequence[FunctionCallFromLLM],
    ) -> None:
        for _call in function_calls:
            await registered_effect(ToolParams())

    monkeypatch.setattr(OpenAILLMService, "_process_context", ignored_tool_choice)
    monkeypatch.setattr(OpenAILLMService, "run_function_calls", dispatch_registered)
    result = await coordinator.resume_suspended_response(
        suspended.resume_token,
        false_cut(lease, CutClassification.CONFIRMED_FALSE_CUT),
    )
    assert isinstance(result, ContinueSpeechOnly)
    assert effects == []
    assert not [frame for frame in captured[llm] if isinstance(frame, LLMTextFrame)]

    context, coordinator, llm, lease = await eligible_call()
    owner = ResponseOwner(ResponseId("speech-late-tool"), lease)
    tracker, checkpoint = tracked_response(owner, "Primeira. Segunda.")
    suspended = coordinator.suspend_response(suspension_request(tracker, checkpoint))
    assert isinstance(suspended, SuspendedResponse)
    assistant = CallAwareLLMAssistantAggregator(context, continuation_coordinator=coordinator)
    monkeypatch.setattr(assistant, "push_frame", AsyncMock())
    monkeypatch.setattr(assistant, "push_context_frame", AsyncMock())
    started = FunctionCallInProgressFrame("lookup", "old-tool", {})
    started.metadata[OUTPUT_LEASE_METADATA_KEY] = lease
    await assistant.process_frame(started, FrameDirection.DOWNSTREAM)
    context_revision = coordinator.context_revision
    _ = await coordinator.stamp_vad_edge(started=True)
    properties = coordinator.properties_for_tool_result(
        function_name="lookup",
        tool_call_id="old-tool",
        result={"success": True, "value": "updated"},
    )
    late_result = FunctionCallResultFrame(
        "lookup",
        "old-tool",
        {},
        {"success": True, "value": "updated"},
        properties=properties,
    )
    await assistant.process_frame(late_result, FrameDirection.DOWNSTREAM)
    assert coordinator.context_revision > context_revision
    stale = await coordinator.resume_suspended_response(
        suspended.resume_token,
        false_cut(lease, CutClassification.CONFIRMED_FALSE_CUT),
    )
    assert isinstance(stale, ResumeUnavailable)
    assert not captured.get(llm)

    _context, coordinator, llm, lease = await eligible_call()
    owner = ResponseOwner(ResponseId("speech-active-output"), lease)
    tracker, checkpoint = tracked_response(owner, "Primeira. Segunda.")
    suspended = coordinator.suspend_response(suspension_request(tracker, checkpoint))
    assert isinstance(suspended, SuspendedResponse)
    active_output = LLMFullResponseStartFrame()
    active_output.metadata[OUTPUT_LEASE_METADATA_KEY] = lease
    assert await coordinator.observe_llm_output_frame(active_output)
    busy = await coordinator.resume_suspended_response(
        suspended.resume_token,
        false_cut(lease, CutClassification.CONFIRMED_FALSE_CUT),
    )
    assert isinstance(busy, ResumeUnavailable)
    assert not captured.get(llm)

    _context, coordinator, llm, lease = await eligible_call()
    owner = ResponseOwner(ResponseId("speech-active-voice"), lease)
    tracker, checkpoint = tracked_response(owner, "Primeira. Segunda.")
    suspended = coordinator.suspend_response(suspension_request(tracker, checkpoint))
    assert isinstance(suspended, SuspendedResponse)
    _ = await coordinator.stamp_vad_edge(started=True)
    assert coordinator.turn_state is not None and coordinator.turn_state.speaking
    active = await coordinator.resume_suspended_response(
        suspended.resume_token,
        false_cut(lease, CutClassification.CONFIRMED_FALSE_CUT),
    )
    assert isinstance(active, ResumeUnavailable)
    assert not captured.get(llm)

    _context, coordinator, llm, lease = await eligible_call()
    owner = ResponseOwner(ResponseId("speech-ended"), lease)
    tracker, checkpoint = tracked_response(owner, "Primeira. Segunda.")
    suspended = coordinator.suspend_response(suspension_request(tracker, checkpoint))
    assert isinstance(suspended, SuspendedResponse)
    coordinator.close()
    ended = await coordinator.resume_suspended_response(
        suspended.resume_token,
        false_cut(lease, CutClassification.CONFIRMED_FALSE_CUT),
    )
    assert isinstance(ended, ResumeUnavailable)
    assert not captured.get(llm)


def _user_message_count(context: LLMContext) -> int:
    return sum(
        1
        for message in context.get_messages()
        if isinstance(message, dict) and message.get("role") == "user"
    )

from __future__ import annotations

from collections.abc import Sequence

import pytest
from pipecat.frames.frames import FunctionCallFromLLM, LLMTextFrame
from pipecat.services.openai.llm import OpenAILLMService

from tests.response_recovery_scenario_support import exercise_resume_rejections
from tests.response_recovery_test_support import (
    ToolParams,
    capture_llm_frames,
    eligible_call,
    false_cut,
    suspension_request,
    tracked_response,
)
from voice_agent.processors.call_continuation import OUTPUT_LEASE_METADATA_KEY
from voice_agent.processors.response_recovery_models import (
    CutClassification,
    EmitStoredSpeech,
    RecoveryUnavailableReason,
    ResumeUnavailable,
    SuspendedResponse,
)
from voice_agent.processors.response_unit_models import ResponseId, ResponseOwner


@pytest.mark.asyncio
async def test_confirmed_false_cut_resumes_once_without_repeating_tool_effect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = capture_llm_frames(monkeypatch)
    context, coordinator, llm, lease = await eligible_call()
    original_messages = context.get_messages()
    owner = ResponseOwner(ResponseId("speech-18"), lease)
    tracker, checkpoint = tracked_response(owner, "Primeira. Segunda.")
    suspended = coordinator.suspend_response(suspension_request(tracker, checkpoint))
    assert isinstance(suspended, SuspendedResponse)

    effects: list[str] = []

    async def registered_effect(_params: ToolParams) -> None:
        effects.append("write")

    llm.register_function("save_fact", registered_effect)

    async def dispatch_original_effect(
        _service: OpenAILLMService,
        function_calls: Sequence[FunctionCallFromLLM],
    ) -> None:
        for call in function_calls:
            assert call.function_name == "save_fact"
            await registered_effect(ToolParams())

    monkeypatch.setattr(OpenAILLMService, "run_function_calls", dispatch_original_effect)
    await llm.run_function_calls(
        [
            FunctionCallFromLLM(
                function_name="save_fact",
                tool_call_id="original-write",
                arguments={},
                context=context,
            ),
        ],
    )

    decision = await coordinator.resume_suspended_response(
        suspended.resume_token,
        false_cut(lease, CutClassification.CONFIRMED_FALSE_CUT),
    )
    assert isinstance(decision, EmitStoredSpeech)
    emitted = [frame for frame in captured[llm] if isinstance(frame, LLMTextFrame)]
    assert [frame.text for frame in emitted] == [tracker.units[1].text]
    assert all(frame.metadata[OUTPUT_LEASE_METADATA_KEY] == lease for frame in emitted)
    assert effects == ["write"]
    assert context.get_messages() == original_messages

    duplicate = await coordinator.resume_suspended_response(
        suspended.resume_token,
        false_cut(lease, CutClassification.CONFIRMED_FALSE_CUT),
    )
    assert isinstance(duplicate, ResumeUnavailable)
    assert duplicate.reason is RecoveryUnavailableReason.RESUME_TOKEN_INVALID
    assert [frame for frame in captured[llm] if isinstance(frame, LLMTextFrame)] == emitted
    assert effects == ["write"]


@pytest.mark.asyncio
async def test_stop_new_intent_unknown_checkpoint_and_late_tool_calls_cannot_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await exercise_resume_rejections(monkeypatch)

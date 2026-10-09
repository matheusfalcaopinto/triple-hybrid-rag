from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallResultProperties,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.openai.llm import OpenAILLMService

from voice_agent.processors.call_continuation import (
    CallAwareLLMAssistantAggregator,
    CallAwareLLMUserAggregator,
    CallAwareOpenAILLMService,
    CallContinuationCoordinator,
)


async def _send(aggregator: CallAwareLLMAssistantAggregator, frame: object) -> None:
    await aggregator.process_frame(frame, FrameDirection.DOWNSTREAM)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_async_tool_result_stays_in_tool_role_message(monkeypatch: pytest.MonkeyPatch):
    context = LLMContext()
    coordinator = CallContinuationCoordinator()
    assistant = CallAwareLLMAssistantAggregator(
        context,
        continuation_coordinator=coordinator,
    )
    monkeypatch.setattr(assistant, "push_frame", AsyncMock())
    monkeypatch.setattr(assistant, "push_context_frame", AsyncMock())

    await _send(
        assistant,
        FunctionCallInProgressFrame(
            "get_customer_facts",
            "facts-1",
            {"customer_id": "cust-1"},
            cancel_on_interruption=False,
        ),
    )
    await _send(
        assistant,
        FunctionCallResultFrame(
            "get_customer_facts",
            "facts-1",
            {"customer_id": "cust-1"},
            {"success": True, "facts": []},
            properties=FunctionCallResultProperties(run_llm=False),
        ),
    )

    messages = context.get_messages()
    assert messages == [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "facts-1",
                    "function": {
                        "name": "get_customer_facts",
                        "arguments": '{"customer_id": "cust-1"}',
                    },
                    "type": "function",
                }
            ],
        },
        {
            "role": "tool",
            "content": '{"success": true, "facts": []}',
            "tool_call_id": "facts-1",
        },
    ]
    assert not any(message.get("role") == "developer" for message in messages)


@pytest.mark.asyncio
async def test_silent_result_classified_before_tool_started_stays_silent(
    monkeypatch: pytest.MonkeyPatch,
):
    context = LLMContext()
    events = []
    coordinator = CallContinuationCoordinator(on_event=events.append)
    assistant = CallAwareLLMAssistantAggregator(
        context,
        continuation_coordinator=coordinator,
    )
    push_context = AsyncMock()
    monkeypatch.setattr(assistant, "push_frame", AsyncMock())
    monkeypatch.setattr(assistant, "push_context_frame", push_context)

    props = coordinator.properties_for_tool_result(
        function_name="add_customer_fact",
        tool_call_id="fact-late-start",
        result={"success": True, "fact_id": "f1"},
        response_mode="silent_on_success",
    )
    await _send(
        assistant,
        FunctionCallInProgressFrame(
            "add_customer_fact",
            "fact-late-start",
            {"response_mode": "silent_on_success"},
            group_id="late-start",
        ),
    )
    await _send(
        assistant,
        FunctionCallResultFrame(
            "add_customer_fact",
            "fact-late-start",
            {"response_mode": "silent_on_success"},
            {"success": True, "fact_id": "f1"},
            properties=props,
        ),
    )

    context_updated = [event for event in events if event.event == "tool_context_updated"]
    assert context_updated[-1].response_mode == "silent_on_success"
    assert context_updated[-1].result_kind == "success"
    assert push_context.await_count == 0


@pytest.mark.asyncio
async def test_all_silent_batch_suppresses_continuation(monkeypatch: pytest.MonkeyPatch):
    context = LLMContext()
    coordinator = CallContinuationCoordinator()
    assistant = CallAwareLLMAssistantAggregator(
        context,
        continuation_coordinator=coordinator,
    )
    push_context = AsyncMock()
    monkeypatch.setattr(assistant, "push_frame", AsyncMock())
    monkeypatch.setattr(assistant, "push_context_frame", push_context)

    await _send(
        assistant,
        FunctionCallInProgressFrame(
            "add_customer_fact",
            "fact-1",
            {"response_mode": "silent_on_success"},
            group_id="silent",
        ),
    )
    props = coordinator.properties_for_tool_result(
        function_name="add_customer_fact",
        tool_call_id="fact-1",
        result={"success": True, "fact_id": "f1"},
        response_mode="silent_on_success",
    )
    await _send(
        assistant,
        FunctionCallResultFrame(
            "add_customer_fact",
            "fact-1",
            {"response_mode": "silent_on_success"},
            {"success": True, "fact_id": "f1"},
            properties=props,
        ),
    )

    assert push_context.await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("silent_finishes_last", [False, True])
async def test_mixed_batch_continues_once_in_both_completion_orders(
    monkeypatch: pytest.MonkeyPatch,
    silent_finishes_last: bool,
):
    context = LLMContext()
    coordinator = CallContinuationCoordinator()
    assistant = CallAwareLLMAssistantAggregator(
        context,
        continuation_coordinator=coordinator,
    )
    push_context = AsyncMock()
    monkeypatch.setattr(assistant, "push_frame", AsyncMock())
    monkeypatch.setattr(assistant, "push_context_frame", push_context)

    await _send(
        assistant,
        FunctionCallInProgressFrame(
            "get_customer_facts",
            "facts-1",
            {},
            group_id="mixed",
        ),
    )
    await _send(
        assistant,
        FunctionCallInProgressFrame(
            "add_customer_fact",
            "fact-1",
            {"response_mode": "silent_on_success"},
            group_id="mixed",
        ),
    )
    normal = FunctionCallResultFrame(
        "get_customer_facts",
        "facts-1",
        {},
        {"success": True, "facts": []},
        properties=coordinator.properties_for_tool_result(
            function_name="get_customer_facts",
            tool_call_id="facts-1",
            result={"success": True, "facts": []},
            response_mode="normal",
        ),
    )
    silent = FunctionCallResultFrame(
        "add_customer_fact",
        "fact-1",
        {"response_mode": "silent_on_success"},
        {"success": True, "fact_id": "f1"},
        properties=coordinator.properties_for_tool_result(
            function_name="add_customer_fact",
            tool_call_id="fact-1",
            result={"success": True, "fact_id": "f1"},
            response_mode="silent_on_success",
        ),
    )

    for frame in ([normal, silent] if silent_finishes_last else [silent, normal]):
        await _send(assistant, frame)

    assert push_context.await_count == 1


async def test_mixed_group_ignores_unrelated_pending_group(monkeypatch: pytest.MonkeyPatch):
    context = LLMContext()
    coordinator = CallContinuationCoordinator()
    assistant = CallAwareLLMAssistantAggregator(context, continuation_coordinator=coordinator)
    push_context = AsyncMock()
    monkeypatch.setattr(assistant, "push_frame", AsyncMock())
    monkeypatch.setattr(assistant, "push_context_frame", push_context)

    await _send(
        assistant,
        FunctionCallInProgressFrame("get_customer_facts", "facts-a", {}, group_id="mixed"),
    )
    await _send(
        assistant,
        FunctionCallInProgressFrame(
            "add_customer_fact",
            "fact-a",
            {"response_mode": "silent_on_success"},
            group_id="mixed",
        ),
    )
    await _send(
        assistant,
        FunctionCallInProgressFrame("get_pending_tasks", "tasks-b", {}, group_id="other"),
    )

    await _send(
        assistant,
        FunctionCallResultFrame(
            "get_customer_facts",
            "facts-a",
            {},
            {"success": True, "facts": []},
            properties=coordinator.properties_for_tool_result(
                function_name="get_customer_facts",
                tool_call_id="facts-a",
                result={"success": True, "facts": []},
            ),
        ),
    )
    assert push_context.await_count == 0

    await _send(
        assistant,
        FunctionCallResultFrame(
            "add_customer_fact",
            "fact-a",
            {"response_mode": "silent_on_success"},
            {"success": True, "fact_id": "f1"},
            properties=coordinator.properties_for_tool_result(
                function_name="add_customer_fact",
                tool_call_id="fact-a",
                result={"success": True, "fact_id": "f1"},
                response_mode="silent_on_success",
            ),
        ),
    )

    assert push_context.await_count == 1


@pytest.mark.asyncio
async def test_intermediate_result_does_not_finish_or_continue(monkeypatch: pytest.MonkeyPatch):
    context = LLMContext()
    coordinator = CallContinuationCoordinator()
    assistant = CallAwareLLMAssistantAggregator(
        context,
        continuation_coordinator=coordinator,
    )
    push_context = AsyncMock()
    monkeypatch.setattr(assistant, "push_frame", AsyncMock())
    monkeypatch.setattr(assistant, "push_context_frame", push_context)

    await _send(
        assistant,
        FunctionCallInProgressFrame("get_pending_tasks", "tasks-1", {}, group_id="pending"),
    )
    await _send(
        assistant,
        FunctionCallResultFrame(
            "get_pending_tasks",
            "tasks-1",
            {},
            {"status": "still_running"},
            properties=FunctionCallResultProperties(is_final=False, run_llm=True),
        ),
    )

    assert "tasks-1" in assistant._function_calls_in_progress
    assert push_context.await_count == 0


@pytest.mark.asyncio
async def test_empty_dict_is_not_unequivocal_silent_success(monkeypatch: pytest.MonkeyPatch):
    context = LLMContext()
    coordinator = CallContinuationCoordinator()
    assistant = CallAwareLLMAssistantAggregator(
        context,
        continuation_coordinator=coordinator,
    )
    push_context = AsyncMock()
    monkeypatch.setattr(assistant, "push_frame", AsyncMock())
    monkeypatch.setattr(assistant, "push_context_frame", push_context)

    await _send(
        assistant,
        FunctionCallInProgressFrame(
            "add_customer_fact",
            "fact-empty",
            {"response_mode": "silent_on_success"},
        ),
    )
    props = coordinator.properties_for_tool_result(
        function_name="add_customer_fact",
        tool_call_id="fact-empty",
        result={},
        response_mode="silent_on_success",
    )
    await _send(
        assistant,
        FunctionCallResultFrame(
            "add_customer_fact",
            "fact-empty",
            {"response_mode": "silent_on_success"},
            {},
            properties=props,
        ),
    )

    assert props.run_llm is None
    assert push_context.await_count == 1


@pytest.mark.asyncio
async def test_user_aggregator_records_context_update_without_parent_queue():
    context = LLMContext()
    ready_payloads: list[dict[str, object]] = []
    coordinator = CallContinuationCoordinator(on_generation_ready=ready_payloads.append)
    user = CallAwareLLMUserAggregator(context, continuation_coordinator=coordinator)

    await user.push_context_frame(FrameDirection.UPSTREAM)

    assert coordinator.context_revision == 1
    assert ready_payloads == []


@pytest.mark.asyncio
async def test_dtmf_waits_until_bot_stops_before_generation_ready():
    context = LLMContext()
    ready_payloads: list[dict[str, object]] = []
    coordinator = CallContinuationCoordinator(on_generation_ready=ready_payloads.append)
    coordinator.bind_context(context)

    await coordinator.observe_frame(BotStartedSpeakingFrame())
    assert await coordinator.submit_dtmf({"raw": "007#", "digits": "007", "terminator": "#"})
    assert ready_payloads == []

    await coordinator.observe_frame(BotStoppedSpeakingFrame())

    assert context.get_messages()[-1]["role"] == "user"
    assert "007" in context.get_messages()[-1]["content"]
    assert ready_payloads == [
        {
            "causes": ["digits"],
            "context_revision": 1,
            "generation": 1,
            "input_ids": ["dtmf-1"],
            "tool_call_ids": [],
        }
    ]


@pytest.mark.asyncio
async def test_dtmf_rejects_invalid_payloads_without_context_update():
    context = LLMContext()
    ready_payloads: list[dict[str, object]] = []
    coordinator = CallContinuationCoordinator(on_generation_ready=ready_payloads.append)
    coordinator.bind_context(context)

    invalid_payloads = [
        {"raw": "#", "digits": "", "terminator": "#"},
        {"raw": "12*", "digits": "12*", "terminator": ""},
        {"raw": "1" * 33, "digits": "1" * 33, "terminator": ""},
        {"raw": "12#3", "digits": "12", "terminator": "#"},
    ]

    for payload in invalid_payloads:
        assert not await coordinator.submit_dtmf(payload)

    assert context.get_messages() == []
    assert ready_payloads == []


@pytest.mark.asyncio
async def test_dtmf_new_input_during_generation_waits_for_llm_end():
    context = LLMContext()
    ready_payloads: list[dict[str, object]] = []
    coordinator = CallContinuationCoordinator(on_generation_ready=ready_payloads.append)
    coordinator.bind_context(context)

    await coordinator.observe_frame(LLMFullResponseStartFrame())
    assert await coordinator.submit_dtmf({"raw": "009#", "digits": "009", "terminator": "#"})
    assert ready_payloads == []

    await coordinator.observe_frame(LLMFullResponseEndFrame())

    assert ready_payloads == [
        {
            "causes": ["digits"],
            "context_revision": 1,
            "generation": 1,
            "input_ids": ["dtmf-1"],
            "tool_call_ids": [],
        }
    ]


@pytest.mark.asyncio
async def test_same_stop_frame_observed_twice_drains_once():
    context = LLMContext()
    ready_payloads: list[dict[str, object]] = []
    coordinator = CallContinuationCoordinator(on_generation_ready=ready_payloads.append)
    coordinator.bind_context(context)

    await coordinator.observe_frame(BotStartedSpeakingFrame())
    assert await coordinator.submit_dtmf({"raw": "007#", "digits": "007", "terminator": "#"})
    stop = BotStoppedSpeakingFrame()

    await coordinator.observe_frame(stop)
    await coordinator.observe_frame(stop)

    assert ready_payloads == [
        {
            "causes": ["digits"],
            "context_revision": 1,
            "generation": 1,
            "input_ids": ["dtmf-1"],
            "tool_call_ids": [],
        }
    ]


@pytest.mark.asyncio
async def test_tool_continuation_waits_for_active_generation_end(monkeypatch: pytest.MonkeyPatch):
    context = LLMContext()
    coordinator = CallContinuationCoordinator()
    assistant = CallAwareLLMAssistantAggregator(context, continuation_coordinator=coordinator)
    push_context = AsyncMock()
    monkeypatch.setattr(assistant, "push_frame", AsyncMock())
    monkeypatch.setattr(assistant, "push_context_frame", push_context)

    await _send(assistant, LLMFullResponseStartFrame())
    await _send(assistant, FunctionCallInProgressFrame("get_customer_facts", "facts-active", {}))
    await _send(
        assistant,
        FunctionCallResultFrame(
            "get_customer_facts",
            "facts-active",
            {},
            {"success": True, "facts": []},
            properties=coordinator.properties_for_tool_result(
                function_name="get_customer_facts",
                tool_call_id="facts-active",
                result={"success": True, "facts": []},
            ),
        ),
    )

    assert push_context.await_count == 0

    await _send(assistant, LLMFullResponseEndFrame())

    assert push_context.await_count == 1


@pytest.mark.asyncio
async def test_result_before_start_preserves_mixed_group_until_last_result(
    monkeypatch: pytest.MonkeyPatch,
):
    context = LLMContext()
    coordinator = CallContinuationCoordinator()
    assistant = CallAwareLLMAssistantAggregator(context, continuation_coordinator=coordinator)
    llm = CallAwareOpenAILLMService(
        api_key="offline-test-key",
        settings=CallAwareOpenAILLMService.Settings(model="offline-test-model"),
        continuation_coordinator=coordinator,
    )
    push_context = AsyncMock()
    monkeypatch.setattr(assistant, "push_frame", AsyncMock())
    monkeypatch.setattr(assistant, "push_context_frame", push_context)

    async def fake_super_push(self, frame, direction=FrameDirection.DOWNSTREAM):
        del self, frame, direction

    monkeypatch.setattr(OpenAILLMService, "push_frame", fake_super_push)

    normal_props = coordinator.properties_for_tool_result(
        function_name="get_customer_facts",
        tool_call_id="facts-out-of-order-group",
        result={"success": True, "facts": []},
    )
    silent_props = coordinator.properties_for_tool_result(
        function_name="add_customer_fact",
        tool_call_id="fact-out-of-order-group",
        result={"success": True, "fact_id": "f1"},
        response_mode="silent_on_success",
    )

    await llm.push_frame(
        FunctionCallInProgressFrame(
            "get_customer_facts",
            "facts-out-of-order-group",
            {},
            group_id="mixed-out-of-order",
        ),
        FrameDirection.DOWNSTREAM,
    )
    await llm.push_frame(
        FunctionCallInProgressFrame(
            "add_customer_fact",
            "fact-out-of-order-group",
            {"response_mode": "silent_on_success"},
            group_id="mixed-out-of-order",
        ),
        FrameDirection.DOWNSTREAM,
    )

    await _send(
        assistant,
        FunctionCallResultFrame(
            "get_customer_facts",
            "facts-out-of-order-group",
            {},
            {"success": True, "facts": []},
            properties=normal_props,
        ),
    )
    assert push_context.await_count == 0

    await _send(
        assistant,
        FunctionCallResultFrame(
            "add_customer_fact",
            "fact-out-of-order-group",
            {"response_mode": "silent_on_success"},
            {"success": True, "fact_id": "f1"},
            properties=silent_props,
        ),
    )

    assert push_context.await_count == 1


@pytest.mark.asyncio
async def test_tool_result_before_start_is_kept_and_late_start_ignored(
    monkeypatch: pytest.MonkeyPatch,
):
    context = LLMContext()
    coordinator = CallContinuationCoordinator()
    assistant = CallAwareLLMAssistantAggregator(context, continuation_coordinator=coordinator)
    push_context = AsyncMock()
    monkeypatch.setattr(assistant, "push_frame", AsyncMock())
    monkeypatch.setattr(assistant, "push_context_frame", push_context)

    await _send(
        assistant,
        FunctionCallResultFrame(
            "get_customer_facts",
            "facts-out-of-order",
            {"customer_id": "cust-1"},
            {"success": True, "facts": []},
            properties=coordinator.properties_for_tool_result(
                function_name="get_customer_facts",
                tool_call_id="facts-out-of-order",
                result={"success": True, "facts": []},
            ),
        ),
    )
    await _send(
        assistant,
        FunctionCallInProgressFrame(
            "get_customer_facts",
            "facts-out-of-order",
            {"customer_id": "cust-1"},
        ),
    )

    tool_messages = [
        message
        for message in context.get_messages()
        if message.get("tool_call_id") == "facts-out-of-order"
    ]
    assert tool_messages == [
        {
            "role": "tool",
            "content": '{"success": true, "facts": []}',
            "tool_call_id": "facts-out-of-order",
        }
    ]
    assert push_context.await_count == 1


@pytest.mark.asyncio
async def test_llm_output_dedupe_uses_stable_frame_id_and_clears_on_close():
    coordinator = CallContinuationCoordinator()
    first_start = LLMFullResponseStartFrame()
    first_end = LLMFullResponseEndFrame()

    await coordinator.observe_llm_output_frame(first_start)
    await coordinator.observe_llm_output_frame(first_end)
    await coordinator.observe_frame(first_start)

    assert not coordinator._active_generation

    future_start = LLMFullResponseStartFrame()
    await coordinator.observe_frame(future_start)

    assert coordinator._active_generation
    assert (type(first_start), first_start.id) in coordinator._observed_llm_output_start_frame_keys
    assert (type(first_end), first_end.id) in coordinator._observed_llm_output_end_frame_keys

    coordinator.close()

    assert coordinator._observed_llm_output_start_frame_keys == set()
    assert coordinator._observed_llm_output_end_frame_keys == set()


@pytest.mark.asyncio
async def test_llm_service_output_end_releases_tool_only_continuation(
    monkeypatch: pytest.MonkeyPatch,
):
    context = LLMContext()
    coordinator = CallContinuationCoordinator()
    assistant = CallAwareLLMAssistantAggregator(context, continuation_coordinator=coordinator)
    llm = CallAwareOpenAILLMService(
        api_key="offline-test-key",
        settings=CallAwareOpenAILLMService.Settings(model="offline-test-model"),
        continuation_coordinator=coordinator,
    )
    push_context = AsyncMock()
    monkeypatch.setattr(assistant, "push_frame", AsyncMock())
    monkeypatch.setattr(assistant, "push_context_frame", push_context)

    async def fake_super_push(self, frame, direction=FrameDirection.DOWNSTREAM):
        del self, frame, direction

    monkeypatch.setattr(OpenAILLMService, "push_frame", fake_super_push)

    start_frame = LLMFullResponseStartFrame()
    await llm.push_frame(start_frame, FrameDirection.DOWNSTREAM)
    await llm.push_frame(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM)
    await _send(assistant, start_frame)
    await _send(assistant, FunctionCallInProgressFrame("calculate", "calc-1", {}))
    await _send(
        assistant,
        FunctionCallResultFrame(
            "calculate",
            "calc-1",
            {},
            {"operation": "multiply", "a": 12.5, "b": 8, "result": 100},
            properties=coordinator.properties_for_tool_result(
                function_name="calculate",
                tool_call_id="calc-1",
                result={"operation": "multiply", "a": 12.5, "b": 8, "result": 100},
                execution_result={"operation_status": "succeeded"},
            ),
        ),
    )

    assert push_context.await_count == 1


@pytest.mark.asyncio
async def test_tool_continuation_ignores_stale_user_speaking_without_voice_cause(
    monkeypatch: pytest.MonkeyPatch,
):
    context = LLMContext()
    coordinator = CallContinuationCoordinator()
    assistant = CallAwareLLMAssistantAggregator(context, continuation_coordinator=coordinator)
    push_context = AsyncMock()
    monkeypatch.setattr(assistant, "push_frame", AsyncMock())
    monkeypatch.setattr(assistant, "push_context_frame", push_context)

    await _send(assistant, UserStartedSpeakingFrame())
    await _send(assistant, FunctionCallInProgressFrame("calculate", "calc-stale-speaking", {}))
    await _send(
        assistant,
        FunctionCallResultFrame(
            "calculate",
            "calc-stale-speaking",
            {},
            {"operation": "multiply", "a": 12.5, "b": 8, "result": 100},
            properties=coordinator.properties_for_tool_result(
                function_name="calculate",
                tool_call_id="calc-stale-speaking",
                result={"operation": "multiply", "a": 12.5, "b": 8, "result": 100},
                execution_result={"operation_status": "succeeded"},
            ),
        ),
    )

    assert push_context.await_count == 1


@pytest.mark.asyncio
async def test_tool_continuation_waits_for_user_stopped_then_drains(
    monkeypatch: pytest.MonkeyPatch,
):
    context = LLMContext()
    coordinator = CallContinuationCoordinator()
    assistant = CallAwareLLMAssistantAggregator(context, continuation_coordinator=coordinator)
    push_context = AsyncMock()
    monkeypatch.setattr(assistant, "push_frame", AsyncMock())
    monkeypatch.setattr(assistant, "push_context_frame", push_context)

    await _send(assistant, UserStartedSpeakingFrame())
    await coordinator.on_user_context_updated(request_generation=False)
    await _send(assistant, FunctionCallInProgressFrame("calculate", "calc-speaking", {}))
    await _send(
        assistant,
        FunctionCallResultFrame(
            "calculate",
            "calc-speaking",
            {},
            {"operation": "multiply", "a": 12.5, "b": 8, "result": 100},
            properties=coordinator.properties_for_tool_result(
                function_name="calculate",
                tool_call_id="calc-speaking",
                result={"operation": "multiply", "a": 12.5, "b": 8, "result": 100},
                execution_result={"operation_status": "succeeded"},
            ),
        ),
    )

    assert push_context.await_count == 0

    await _send(assistant, UserStoppedSpeakingFrame())

    assert push_context.await_count == 1


@pytest.mark.asyncio
async def test_execution_result_does_not_turn_explicit_silent_uncertain_into_success():
    events = []
    coordinator = CallContinuationCoordinator(on_event=events.append)

    props = coordinator.properties_for_tool_result(
        function_name="add_customer_fact",
        tool_call_id="fact-uncertain",
        result={"success": True, "uncertain": True, "operation_status": "uncertain"},
        response_mode="silent_on_success",
        execution_result={"operation_status": "succeeded"},
    )

    classified = [event for event in events if event.event == "tool_result_classified"][-1]
    assert classified.result_kind == "uncertain"
    assert classified.decision == "request"
    assert props.run_llm is None


@pytest.mark.asyncio
async def test_execution_result_success_classifies_utility_payload_as_success():
    events = []
    coordinator = CallContinuationCoordinator(on_event=events.append)

    coordinator.properties_for_tool_result(
        function_name="calculate",
        tool_call_id="calc-classify",
        result={"operation": "multiply", "a": 12.5, "b": 8, "result": 100},
        execution_result={"operation_status": "succeeded"},
    )

    classified = [event for event in events if event.event == "tool_result_classified"][-1]
    assert classified.result_kind == "success"
    assert classified.decision == "request"


@pytest.mark.asyncio
async def test_late_tool_callback_after_close_does_not_reopen_context(
    monkeypatch: pytest.MonkeyPatch,
):
    context = LLMContext()
    coordinator = CallContinuationCoordinator()
    assistant = CallAwareLLMAssistantAggregator(context, continuation_coordinator=coordinator)
    push_context = AsyncMock()
    monkeypatch.setattr(assistant, "push_frame", AsyncMock())
    monkeypatch.setattr(assistant, "push_context_frame", push_context)

    await _send(assistant, FunctionCallInProgressFrame("get_customer_facts", "facts-late", {}))
    coordinator.close()
    props = coordinator.properties_for_tool_result(
        function_name="get_customer_facts",
        tool_call_id="facts-late",
        result={"success": True, "facts": []},
    )
    await _send(
        assistant,
        FunctionCallResultFrame(
            "get_customer_facts",
            "facts-late",
            {},
            {"success": True, "facts": []},
            properties=props,
        ),
    )

    assert props.run_llm is False
    assert coordinator.context_revision == 0
    assert push_context.await_count == 0


@pytest.mark.asyncio
async def test_silent_success_context_update_does_not_admit_uncaused_generation():
    context = LLMContext()
    events = []
    coordinator = CallContinuationCoordinator(on_event=events.append)
    coordinator.bind_context(context)

    coordinator.record_tool_started(
        FunctionCallInProgressFrame(
            "add_customer_fact",
            "fact-silent",
            {"response_mode": "silent_on_success"},
        )
    )
    props = coordinator.properties_for_tool_result(
        function_name="add_customer_fact",
        tool_call_id="fact-silent",
        result={"success": True, "fact_id": "f1"},
        response_mode="silent_on_success",
    )
    frame = FunctionCallResultFrame(
        "add_customer_fact",
        "fact-silent",
        {"response_mode": "silent_on_success"},
        {"success": True, "fact_id": "f1"},
        properties=props,
    )
    callback = coordinator.prepare_function_result(frame)
    assert callback is not None
    await callback()
    assert not coordinator.after_function_result_context_update(
        frame,
        context_revision_already_counted=True,
    )

    assert not coordinator.observe_generation_request(LLMContextFrame(context))

    assert not [event for event in events if event.event == "generation_requested"]
    dedupe = [event for event in events if event.event == "generation_deduped"][-1]
    assert dedupe.reason == "no_pending_cause"


@pytest.mark.asyncio
async def test_generation_receipt_links_two_distinct_user_inputs():
    context = LLMContext()
    events = []
    coordinator = CallContinuationCoordinator(on_event=events.append)
    coordinator.bind_context(context)

    await coordinator.on_user_context_updated(request_generation=False)
    await coordinator.on_user_context_updated(request_generation=False)

    assert coordinator.observe_generation_request(LLMContextFrame(context))

    generation_event = [event for event in events if event.event == "generation_requested"][-1]
    assert generation_event.causes == ("voice",)
    assert generation_event.input_ids == ("user-1", "user-2")
    assert generation_event.tool_call_ids == ()


@pytest.mark.asyncio
async def test_generation_receipt_links_mixed_input_and_tool_result():
    context = LLMContext()
    events = []
    coordinator = CallContinuationCoordinator(on_event=events.append)
    coordinator.bind_context(context)

    assert await coordinator.submit_dtmf({"raw": "007#", "digits": "007", "terminator": "#"})
    coordinator.record_tool_started(
        FunctionCallInProgressFrame("get_customer_facts", "facts-causal", {})
    )
    result_frame = FunctionCallResultFrame(
        "get_customer_facts",
        "facts-causal",
        {},
        {"success": True, "facts": []},
        properties=coordinator.properties_for_tool_result(
            function_name="get_customer_facts",
            tool_call_id="facts-causal",
            result={"success": True, "facts": []},
        ),
    )
    coordinator.prepare_function_result(result_frame)

    assert coordinator.observe_generation_request(LLMContextFrame(context))

    generation_event = [event for event in events if event.event == "generation_requested"][-1]
    assert generation_event.causes == ("digits", "tool_result")
    assert generation_event.input_ids == ("dtmf-1",)
    assert generation_event.tool_call_ids == ("facts-causal",)


@pytest.mark.asyncio
async def test_real_llm_adapter_reserves_generation_revision_before_processing(monkeypatch):
    context = LLMContext([{"role": "user", "content": "ola"}])
    ready_payloads: list[dict[str, object]] = []
    coordinator = CallContinuationCoordinator(on_generation_ready=ready_payloads.append)
    coordinator.bind_context(context)
    await coordinator.submit_dtmf({"raw": "007#", "digits": "007", "terminator": "#"})
    assert ready_payloads == [
        {
            "causes": ["digits"],
            "context_revision": 1,
            "generation": 1,
            "input_ids": ["dtmf-1"],
            "tool_call_ids": [],
        }
    ]
    await coordinator.submit_dtmf({"raw": "008#", "digits": "008", "terminator": "#"})
    assert ready_payloads == [
        {
            "causes": ["digits"],
            "context_revision": 1,
            "generation": 1,
            "input_ids": ["dtmf-1"],
            "tool_call_ids": [],
        }
    ]

    llm = CallAwareOpenAILLMService(
        api_key="offline-test-key",
        settings=CallAwareOpenAILLMService.Settings(model="offline-test-model"),
        continuation_coordinator=coordinator,
    )
    called = False

    async def fake_super_process(self, frame, direction):
        del self, frame, direction
        nonlocal called
        called = True

    monkeypatch.setattr(OpenAILLMService, "process_frame", fake_super_process)

    await llm.process_frame(LLMContextFrame(context), FrameDirection.DOWNSTREAM)

    assert called is True
    assert coordinator.generation == 1
    assert ready_payloads == [
        {
            "causes": ["digits"],
            "context_revision": 1,
            "generation": 1,
            "input_ids": ["dtmf-1"],
            "tool_call_ids": [],
        }
    ]

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import Choice, ChoiceDelta
from pipecat.frames.frames import (
    EndFrame,
    Frame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    LLMContextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from voice_agent.call_interaction import CallInteractionHandle
from voice_agent.call_validation import SuiteStore
from voice_agent.call_validation.scope import CallTestScope
from voice_agent.processors.call_continuation import (
    CallAwareLLMAssistantAggregator,
    CallContinuationCoordinator,
)
from voice_agent.tools import get_all_tools, get_tool_handlers
from voice_agent.tools._execution import ToolExecutionSession
from voice_agent.tools.policy import build_runtime_context
from voice_agent.transports.validated_twilio_serializer import ValidatedTwilioFrameSerializer

PHONE = "+55 (11) 0000-0007"


class _PassThroughProcessor(FrameProcessor):
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


class _FakeTransport:
    def __init__(self) -> None:
        self._input = _PassThroughProcessor(name="transport-input")
        self._output = _PassThroughProcessor(name="transport-output")

    def input(self) -> FrameProcessor:
        return self._input

    def output(self) -> FrameProcessor:
        return self._output


class _FakeTTS(_PassThroughProcessor):
    class InputParams:
        def __init__(self, *args: object, **kwargs: object) -> None:
            return None

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(name="tts")


class _FakeLLM(_PassThroughProcessor):
    instances: list["_FakeLLM"] = []

    def __init__(self, *args: object, continuation_coordinator: Any = None, **kwargs: object):
        super().__init__(name="llm")
        self.continuation_coordinator = continuation_coordinator
        self.functions: dict[str, dict[str, Any]] = {}
        self.context_frames: list[LLMContextFrame] = []
        self._chunks: deque[Sequence[str]] = deque([("ok",)])
        self.instances.append(self)

    def register_function(
        self,
        name: str,
        handler: Any,
        *,
        cancel_on_interruption: bool = True,
        timeout_secs: float | None = None,
    ) -> None:
        self.functions[name] = {
            "handler": handler,
            "cancel_on_interruption": cancel_on_interruption,
            "timeout_secs": timeout_secs,
        }

    async def get_chat_completions(self, context: LLMContext) -> Any:
        del context
        return _ChunkStream([_content_chunk(text) for text in self._chunks.popleft()])

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if self.continuation_coordinator is not None:
            await self.continuation_coordinator.observe_frame(frame)
            if isinstance(frame, LLMContextFrame):
                if not self.continuation_coordinator.observe_generation_request(frame):
                    return
                self.context_frames.append(frame)
        await super().process_frame(frame, direction)


class _ChunkStream:
    def __init__(self, chunks: Sequence[ChatCompletionChunk]) -> None:
        self._chunks = deque(chunks)

    def __aiter__(self) -> "_ChunkStream":
        return self

    async def __anext__(self) -> ChatCompletionChunk:
        if not self._chunks:
            raise StopAsyncIteration
        return self._chunks.popleft()

    async def aclose(self) -> None:
        return None

    async def close(self) -> None:
        return None


class _ParamsStub:
    def __init__(self, *, tool_call_id: str, arguments: dict[str, Any]) -> None:
        self.tool_call_id = tool_call_id
        self.arguments = arguments
        self.results: list[tuple[dict[str, Any], Any]] = []

    async def result_callback(self, result: dict[str, Any], *, properties: Any = None) -> None:
        self.results.append((result, properties))


class _FrameSink(FrameProcessor):
    def __init__(self) -> None:
        super().__init__(name="sink")
        self.frames: list[Frame] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        self.frames.append(frame)
        await self.push_frame(frame, direction)


@dataclass
class _ComposedHarness:
    store: SuiteStore
    scope: CallTestScope
    session: ToolExecutionSession
    coordinator: CallContinuationCoordinator
    interaction: CallInteractionHandle
    context: Any
    tools: list[dict[str, Any]]
    handlers: dict[str, Any]
    llm: _FakeLLM
    serializer: ValidatedTwilioFrameSerializer

    def close(self) -> None:
        self.interaction.close()
        self.coordinator.close()
        self.session.close()
        with suppress(Exception):
            self.store.close_call(self.scope.call_sid, reason="test_finished")
        self.store.close()


def _content_chunk(content: str) -> ChatCompletionChunk:
    return ChatCompletionChunk(
        id="chatcmpl-tools-composed",
        choices=[Choice(delta=ChoiceDelta(content=content), finish_reason=None, index=0)],
        created=0,
        model="offline-test-model",
        object="chat.completion.chunk",
    )


async def _build_composed_harness(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> _ComposedHarness:
    import voice_agent.bot as bot_module

    _FakeLLM.instances = []
    store = SuiteStore.prepare(tmp_path / "run", PHONE, run_id="run-tools", chain_id="chain-tools")
    scope = store.bind_rehearsal_call("CA-TOOLS", PHONE, "outbound", layer="tools")
    runtime_context = build_runtime_context(call_test_scope=scope)
    session = ToolExecutionSession.from_runtime_context(runtime_context, call_sid=scope.call_sid)
    coordinator = CallContinuationCoordinator(call_id=scope.call_sid, session_id=session.session_id)
    interaction = CallInteractionHandle(call_id=scope.call_sid)
    tools = get_all_tools(call_test_scope=scope, execution_session=session)
    handlers = get_tool_handlers(
        call_test_scope=scope,
        execution_session=session,
        continuation_coordinator=coordinator,
    )
    serializer = ValidatedTwilioFrameSerializer(
        stream_sid="MZ-TOOLS",
        call_sid=scope.call_sid,
        params=ValidatedTwilioFrameSerializer.InputParams(auto_hang_up=False),
    )

    monkeypatch.setattr(
        bot_module,
        "CartesiaSTTService",
        lambda *a, **k: _PassThroughProcessor(name="stt"),
    )
    monkeypatch.setattr(bot_module, "CartesiaTTSService", _FakeTTS)
    monkeypatch.setattr(bot_module, "OpenAILLMService", _FakeLLM)
    monkeypatch.setattr(bot_module, "_build_llm_settings", lambda **kwargs: object())
    monkeypatch.setattr(bot_module, "_build_vad_analyzer", lambda: None)
    monkeypatch.setattr(bot_module.SETTINGS, "recording_enabled", False)
    monkeypatch.setattr(bot_module.SETTINGS, "parallel_context_prefetch", False)
    monkeypatch.setattr(bot_module.SETTINGS, "auto_save_call_summary", False)
    monkeypatch.setattr(bot_module.SETTINGS, "enable_latency_viz", False)
    monkeypatch.setattr(bot_module.SETTINGS, "tts_provider", "cartesia")

    _task, _audio, context = await bot_module.create_bot_pipeline(
        _FakeTransport(),
        caller_phone=PHONE,
        call_sid=scope.call_sid,
        tools=tools,
        tool_handlers=handlers,
        execution_session=session,
        enable_prefetch=False,
        call_test_scope=scope,
        interaction=interaction,
        continuation_coordinator=coordinator,
    )
    assert _FakeLLM.instances
    return _ComposedHarness(
        store=store,
        scope=scope,
        session=session,
        coordinator=coordinator,
        interaction=interaction,
        context=context,
        tools=tools,
        handlers=handlers,
        llm=_FakeLLM.instances[-1],
        serializer=serializer,
    )


async def _run_assistant_frames(
    coordinator: CallContinuationCoordinator,
    context: LLMContext,
    frames: Sequence[Frame],
) -> tuple[list[Frame], list[Any]]:
    receipts: list[Any] = []
    coordinator.on_event = receipts.append
    assistant = CallAwareLLMAssistantAggregator(context, continuation_coordinator=coordinator)
    sink = _FrameSink()
    task = PipelineTask(Pipeline([assistant, sink]), enable_tracing=False)
    runner = asyncio.create_task(PipelineRunner(handle_sigint=False).run(task))
    try:
        await task.queue_frames(list(frames))
        await asyncio.sleep(0.1)
        await task.queue_frame(EndFrame())
        await asyncio.wait_for(runner, timeout=3)
    finally:
        if not runner.done():
            await task.queue_frame(EndFrame())
            runner.cancel()
            with suppress(asyncio.CancelledError):
                await runner
    return sink.frames, receipts


@pytest.mark.asyncio
async def test_composed_read_pending_requires_post_invocation_context_update_with_real_callbacks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    harness = await _build_composed_harness(monkeypatch, tmp_path)
    try:
        assert harness.llm.functions["get_customer_facts"]["cancel_on_interruption"] is False
        harness.store.arm_case(
            harness.scope.call_sid,
            "V2.2",
            "get_customer_facts",
            "delay_until_input_context_updated",
            ttl_seconds=2,
        )
        params = _ParamsStub(tool_call_id="facts-1", arguments={})
        pending = asyncio.create_task(
            harness.llm.functions["get_customer_facts"]["handler"](params)
        )
        await asyncio.sleep(0.05)
        assert not pending.done()

        await harness.coordinator.on_user_context_updated(request_generation=False)

        await asyncio.wait_for(pending, timeout=1)
        assert len(params.results) == 1
        assert params.results[0][0]["success"] is True
    finally:
        harness.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("silent_finishes_last", [False, True])
async def test_real_assistant_aggregator_mixed_silent_batch_requests_one_final_continuation(
    silent_finishes_last: bool,
) -> None:
    context = LLMContext()
    coordinator = CallContinuationCoordinator()
    normal_start = FunctionCallInProgressFrame("get_customer_facts", "normal-1", {}, group_id="g")
    silent_start = FunctionCallInProgressFrame(
        "add_customer_fact",
        "silent-1",
        {"response_mode": "silent_on_success"},
        group_id="g",
    )
    coordinator.record_tool_started(normal_start)
    coordinator.record_tool_started(silent_start)
    normal = FunctionCallResultFrame(
        "get_customer_facts",
        "normal-1",
        {},
        {"success": True, "facts": []},
        properties=coordinator.properties_for_tool_result(
            function_name="get_customer_facts",
            tool_call_id="normal-1",
            result={"success": True, "facts": []},
            response_mode="normal",
        ),
    )
    silent = FunctionCallResultFrame(
        "add_customer_fact",
        "silent-1",
        {"response_mode": "silent_on_success"},
        {"success": True, "fact_id": "fact-1"},
        properties=coordinator.properties_for_tool_result(
            function_name="add_customer_fact",
            tool_call_id="silent-1",
            result={"success": True, "fact_id": "fact-1"},
            response_mode="silent_on_success",
        ),
    )

    frames, receipts = await _run_assistant_frames(
        coordinator,
        context,
        [
            normal_start,
            silent_start,
            *([normal, silent] if silent_finishes_last else [silent, normal]),
        ],
    )

    assert sum(isinstance(frame, LLMContextFrame) for frame in frames) <= 1
    assert any(receipt.event == "tool_context_updated" for receipt in receipts)
    assert any(message.get("tool_call_id") == "normal-1" for message in context.messages)
    assert any(message.get("tool_call_id") == "silent-1" for message in context.messages)


@pytest.mark.asyncio
async def test_real_assistant_aggregator_all_silent_suppresses_but_error_and_uncertainty_do_not():
    context = LLMContext()
    coordinator = CallContinuationCoordinator()
    silent_start = FunctionCallInProgressFrame(
        "add_customer_fact",
        "silent-ok",
        {"response_mode": "silent_on_success"},
    )
    coordinator.record_tool_started(silent_start)
    silent = FunctionCallResultFrame(
        "add_customer_fact",
        "silent-ok",
        {"response_mode": "silent_on_success"},
        {"success": True, "fact_id": "fact-1"},
        properties=coordinator.properties_for_tool_result(
            function_name="add_customer_fact",
            tool_call_id="silent-ok",
            result={"success": True, "fact_id": "fact-1"},
            response_mode="silent_on_success",
        ),
    )
    error_start = FunctionCallInProgressFrame(
        "add_customer_fact",
        "silent-error",
        {"response_mode": "silent_on_success"},
    )
    coordinator.record_tool_started(error_start)
    error = FunctionCallResultFrame(
        "add_customer_fact",
        "silent-error",
        {"response_mode": "silent_on_success"},
        {"success": False, "error": "controlled"},
        properties=coordinator.properties_for_tool_result(
            function_name="add_customer_fact",
            tool_call_id="silent-error",
            result={"success": False, "error": "controlled"},
            response_mode="silent_on_success",
        ),
    )
    uncertain_start = FunctionCallInProgressFrame(
        "create_task",
        "uncertain-1",
        {"response_mode": "silent_on_success"},
    )
    coordinator.record_tool_started(uncertain_start)
    uncertain = FunctionCallResultFrame(
        "create_task",
        "uncertain-1",
        {"response_mode": "silent_on_success"},
        {"success": False, "error": "tool_execution_uncertain", "operation_status": "uncertain"},
        properties=coordinator.properties_for_tool_result(
            function_name="create_task",
            tool_call_id="uncertain-1",
            result={
                "success": False,
                "error": "tool_execution_uncertain",
                "operation_status": "uncertain",
            },
            response_mode="silent_on_success",
        ),
    )

    silent_run_llm_before = silent.properties.run_llm if silent.properties else None
    error_run_llm_before = error.properties.run_llm if error.properties else False
    uncertain_run_llm_before = uncertain.properties.run_llm if uncertain.properties else False

    _frames, receipts = await _run_assistant_frames(
        coordinator,
        context,
        [silent_start, silent, error_start, error, uncertain_start, uncertain],
    )

    assert silent_run_llm_before is False
    assert error_run_llm_before is None
    assert uncertain_run_llm_before is None
    assert any(message.get("tool_call_id") == "silent-error" for message in context.messages)
    assert any(message.get("tool_call_id") == "uncertain-1" for message in context.messages)


@pytest.mark.asyncio
async def test_shutdown_with_pending_read_does_not_emit_late_generation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    harness = await _build_composed_harness(monkeypatch, tmp_path)
    ready: list[dict[str, Any]] = []
    harness.coordinator.on_generation_ready = ready.append
    try:
        harness.store.arm_case(
            harness.scope.call_sid,
            "V2.5",
            "get_pending_tasks",
            "delay_until_disconnect",
            ttl_seconds=2,
        )
        params = _ParamsStub(
            tool_call_id="tasks-1", arguments={"customer_id": harness.scope.contact_id},
        )
        pending = asyncio.create_task(harness.llm.functions["get_pending_tasks"]["handler"](params))
        await asyncio.sleep(0.05)
        assert not pending.done()

        harness.coordinator.close()
        harness.interaction.close()
        harness.store.close_call(harness.scope.call_sid, reason="participant_disconnect")

        await asyncio.wait_for(pending, timeout=1)
        assert len(params.results) == 1
        assert ready == []
    finally:
        harness.close()

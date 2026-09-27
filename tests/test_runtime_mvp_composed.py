"""Task 24 composed-graph proof harness for the runtime MVP candidate.

These tests exercise the real pipeline graph assembled by
``voice_agent.runtime_experiments.pipeline`` with every declared boundary
substituted by inert doubles.  No real provider, phone, CRM, or backend call
is made.
"""

from __future__ import annotations

import json
from typing import Any

import anyio
import pytest
from pipecat.frames.frames import (
    EndFrame,
    LLMTextFrame,
    TextFrame,
    TranscriptionFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.openai.llm import OpenAILLMService
from runtime_mvp_lifecycle_support import _TwilioEvent
from runtime_turn_pipeline_support import start_pipeline
from runtime_turn_pipeline_twilio import InertInputObservedOutputTransport

from tests.response_recovery_test_support import (
    eligible_call,
    false_cut,
    suspension_request,
    tracked_response,
)
from voice_agent.processors.call_continuation import (
    OUTPUT_LEASE_METADATA_KEY,
    CallAwareOpenAILLMService,
)
from voice_agent.processors.output_lease import OutputLease
from voice_agent.processors.response_recovery_models import (
    CutClassification,
    EmitStoredSpeech,
    SuspendedResponse,
)
from voice_agent.processors.response_unit_models import ResponseId, ResponseOwner
from voice_agent.processors.runtime_frames import (
    AcousticCycleId,
    ContextRevision,
    LogicalTurnId,
    OutputEpoch,
)
from voice_agent.runtime_experiments.pipeline import (
    build_composed_mvp_pipeline,
)


async def _end_pipeline(harness: Any) -> None:
    finished = anyio.Event()

    @harness.task.event_handler("on_pipeline_finished")
    async def _observe_finished(_task: Any, _frame: Any) -> None:
        finished.set()

    await harness.task.queue_frames([EndFrame()])
    with anyio.fail_after(5):
        await finished.wait()


def _tool_then_text_stream(tool_name: str, tool_args: dict[str, Any], final_text: str) -> Any:
    """Return a ChatCompletion-style stream that issues a tool call then final text."""
    from openai.types.chat import ChatCompletionChunk
    from openai.types.chat.chat_completion_chunk import Choice, ChoiceDelta, ChoiceDeltaToolCall

    tool_chunks = [
        ChatCompletionChunk(
            id="offline-tool",
            choices=[
                Choice(
                    delta=ChoiceDelta(
                        tool_calls=[
                            ChoiceDeltaToolCall(
                                index=0,
                                id="tool-1",
                                function={
                                    "name": tool_name,
                                    "arguments": json.dumps(tool_args),
                                },
                            )
                        ]
                    ),
                    finish_reason=None,
                    index=0,
                )
            ],
            created=0,
            model="offline-tool-model",
            object="chat.completion.chunk",
        ),
        ChatCompletionChunk(
            id="offline-tool-done",
            choices=[Choice(delta=ChoiceDelta(content=""), finish_reason="tool_calls", index=0)],
            created=0,
            model="offline-tool-model",
            object="chat.completion.chunk",
        ),
    ]
    text_chunks = [
        ChatCompletionChunk(
            id="offline-text",
            choices=[Choice(delta=ChoiceDelta(content=final_text), finish_reason=None, index=0)],
            created=0,
            model="offline-text-model",
            object="chat.completion.chunk",
        ),
        ChatCompletionChunk(
            id="offline-text-done",
            choices=[Choice(delta=ChoiceDelta(content=""), finish_reason="stop", index=0)],
            created=0,
            model="offline-text-model",
            object="chat.completion.chunk",
        ),
    ]
    chunks = tool_chunks + text_chunks
    index = 0

    class _Stream:
        def __aiter__(self) -> "_Stream":
            return self

        async def __anext__(self) -> ChatCompletionChunk:
            nonlocal index
            if index >= len(chunks):
                raise StopAsyncIteration
            chunk = chunks[index]
            index += 1
            return chunk

        async def close(self) -> None:
            return None

        async def aclose(self) -> None:
            return None

    return _Stream()


def _text_stream(final_text: str) -> Any:
    """Return a ChatCompletion-style stream that yields only text."""
    from openai.types.chat import ChatCompletionChunk
    from openai.types.chat.chat_completion_chunk import Choice, ChoiceDelta

    chunks = [
        ChatCompletionChunk(
            id="offline-text",
            choices=[Choice(delta=ChoiceDelta(content=final_text), finish_reason=None, index=0)],
            created=0,
            model="offline-text-model",
            object="chat.completion.chunk",
        ),
        ChatCompletionChunk(
            id="offline-text-done",
            choices=[Choice(delta=ChoiceDelta(content=""), finish_reason="stop", index=0)],
            created=0,
            model="offline-text-model",
            object="chat.completion.chunk",
        ),
    ]
    index = 0

    class _Stream:
        def __aiter__(self) -> "_Stream":
            return self

        async def __anext__(self) -> ChatCompletionChunk:
            nonlocal index
            if index >= len(chunks):
                raise StopAsyncIteration
            chunk = chunks[index]
            index += 1
            return chunk

        async def close(self) -> None:
            return None

        async def aclose(self) -> None:
            return None

    return _Stream()


def _find_llm_service(harness: Any) -> CallAwareOpenAILLMService:
    for processor in harness.pipeline.processors:
        if isinstance(processor, CallAwareOpenAILLMService):
            return processor
    raise AssertionError("CallAwareOpenAILLMService not found in pipeline")


@pytest.mark.asyncio
async def test_real_graph_preserves_turn_recovery_tools_and_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """Real composed graph: input -> LLM/tool -> TTS -> media/mark/clear + recovery."""
    transcript = "Qual o valor de oito vezes doze ponto cinco?"

    call_count = 0
    llm_contexts_recorded: list[str] = []

    async def llm_factory(service: OpenAILLMService, context: Any) -> Any:
        nonlocal call_count
        call_count += 1
        llm_contexts_recorded.append(str(getattr(context, "messages", "")))
        if call_count == 1:
            return _tool_then_text_stream(
                "calculate",
                {"expression": "8*12.5"},
                "O resultado é 100.",
            )
        return _text_stream("O resultado final é 100.")

    harness = await build_composed_mvp_pipeline(
        monkeypatch,
        profile="mvp-core",
        tmp_path=tmp_path,
        transcript_texts=(transcript,),
        acknowledgements=(True,),
        llm_completion_factory=llm_factory,
    )
    assert harness.is_candidate
    assert isinstance(harness.transport, InertInputObservedOutputTransport)
    peer = harness.twilio_peer
    assert peer is not None
    llm = _find_llm_service(harness)

    tool_effects: list[str] = []

    async def calculate_handler(params: Any) -> None:
        import ast
        import inspect
        import operator

        args = params.arguments
        expr = args.get("expression", "") if isinstance(args, dict) else ""
        try:
            node = ast.parse(expr, mode="eval")
            allowed_ops = {
                ast.Add: operator.add,
                ast.Sub: operator.sub,
                ast.Mult: operator.mul,
                ast.Div: operator.truediv,
                ast.Pow: operator.pow,
                ast.USub: operator.neg,
            }

            def _eval(n: ast.AST) -> Any:
                if isinstance(n, ast.Expression):
                    return _eval(n.body)
                if isinstance(n, ast.Constant):
                    return n.value
                if isinstance(n, ast.BinOp):
                    return allowed_ops[type(n.op)](_eval(n.left), _eval(n.right))
                if isinstance(n, ast.UnaryOp):
                    return allowed_ops[type(n.op)](_eval(n.operand))
                raise ValueError("unsupported expression")

            value = _eval(node)
        except Exception:
            value = 0.0
        tool_effects.append(f"calculate:{value}")
        cb = params.result_callback
        result = {"result": value}
        if inspect.iscoroutinefunction(cb):
            await cb(result)
        else:
            cb(result)

    llm.register_function("calculate", calculate_handler)

    async with anyio.create_task_group() as task_group:
        await start_pipeline(harness, task_group)

        # Inject user audio so the inert STT produces the scripted transcript.
        from runtime_turn_pipeline_audio import silence_frame, synthetic_voice_frame

        sample_offset = 0
        for _ in range(8):
            await harness.task.queue_frame(synthetic_voice_frame(sample_offset))
            sample_offset += 256
        for _ in range(16):
            await harness.task.queue_frame(silence_frame())

        # Wait for the transcription to reach the rest of the graph.
        received: TranscriptionFrame = await harness.inner.transcription_receive.receive()
        assert received.text == transcript

        # Wait a bit for LLM + tool + TTS to run.
        await anyio.sleep(0.5)
        await harness.task.queue_frame(UserStoppedSpeakingFrame())
        await anyio.sleep(0.2)

        # Wait for a media frame and a mark from the observed Twilio peer.
        media_found = False
        mark_found = False
        deadline = anyio.current_time() + 3
        while anyio.current_time() < deadline:
            if peer.messages:
                for raw in peer.messages:
                    event = _TwilioEvent.model_validate_json(raw)
                    if event.event == "media":
                        media_found = True
                    if event.event == "mark":
                        mark_found = True
                if media_found and mark_found:
                    break
            await anyio.sleep(0.05)

        assert media_found, "expected media frames to reach the Twilio peer"
        assert mark_found, "expected a mark frame to reach the Twilio peer"

        # Verify the tool effect was observed and context was updated.
        assert any("calculate:100.0" in effect for effect in tool_effects)
        assert len(llm_contexts_recorded) >= 1

        execution_snapshot = harness.execution.snapshot()
        assert execution_snapshot.cached_mutations == 0
        assert execution_snapshot.pending_mutations == 0

        wire_after_response = len(peer.messages)
        sample_offset = 0
        for _ in range(8):
            await harness.task.queue_frame(synthetic_voice_frame(sample_offset))
            sample_offset += 256
        for _ in range(16):
            await harness.task.queue_frame(silence_frame())
        clear_found = False
        deadline = anyio.current_time() + 3
        while anyio.current_time() < deadline:
            for raw in peer.messages[wire_after_response:]:
                event = _TwilioEvent.model_validate_json(raw)
                if event.event == "clear":
                    clear_found = True
                    break
            if clear_found:
                break
            await anyio.sleep(0.05)
        assert clear_found, "expected a clear event on the Twilio peer after interruption"

        assert tool_effects.count("calculate:100.0") == 1

        # --- Real recovery: a positive case must actually emit content ---
        context, coordinator, recovery_llm, lease = await eligible_call()
        captured: list[Any] = []
        original_push_frame = recovery_llm.push_frame

        async def capture_push_frame(
            frame: Any,
            direction: FrameDirection = FrameDirection.DOWNSTREAM,
        ) -> None:
            captured.append(frame)
            await original_push_frame(frame, direction)

        monkeypatch.setattr(recovery_llm, "push_frame", capture_push_frame)
        owner = ResponseOwner(ResponseId("speech-recovery"), lease)
        tracker, checkpoint = tracked_response(owner, "Primeira. Segunda.")
        suspended = coordinator.suspend_response(suspension_request(tracker, checkpoint))
        assert isinstance(suspended, SuspendedResponse)

        decision = await coordinator.resume_suspended_response(
            suspended.resume_token,
            false_cut(lease, CutClassification.CONFIRMED_FALSE_CUT),
        )
        assert isinstance(decision, EmitStoredSpeech)
        emitted = [frame for frame in captured if isinstance(frame, LLMTextFrame)]
        assert [frame.text for frame in emitted] == [tracker.units[1].text]

        await _end_pipeline(harness)


@pytest.mark.asyncio
async def test_fault_matrix_blocks_late_output_duplicates_and_unowned_network(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """Fault matrix: late/revoked output, duplicate generation, and unowned network."""
    harness = await build_composed_mvp_pipeline(
        monkeypatch,
        profile="mvp-core",
        tmp_path=tmp_path,
        transcript_texts=("nenhuma transcrição",),
        acknowledgements=(True,),
    )
    assert harness.is_candidate
    assert isinstance(harness.transport, InertInputObservedOutputTransport)
    peer = harness.twilio_peer
    assert peer is not None

    async with anyio.create_task_group() as task_group:
        await start_pipeline(harness, task_group)

        revoked_lease = OutputLease(
            generation=999,
            context_revision=0,
            output_epoch=OutputEpoch(1),
            turn=LogicalTurnId(1),
            cycle=AcousticCycleId(1),
            revision=ContextRevision(1),
        )
        harness.coordinator._active_output_lease = revoked_lease
        late_frame = TextFrame(text="late output")
        late_frame.metadata[OUTPUT_LEASE_METADATA_KEY] = revoked_lease
        await harness.task.queue_frame(late_frame)
        await anyio.sleep(0.1)

        duplicate_frame = TextFrame(text="duplicate late output")
        duplicate_frame.metadata[OUTPUT_LEASE_METADATA_KEY] = revoked_lease
        await harness.task.queue_frame(duplicate_frame)
        await anyio.sleep(0.1)

        unowned_frame = TextFrame(text="unowned")
        await harness.task.queue_frame(unowned_frame)
        await anyio.sleep(0.1)

        for raw in peer.messages:
            event = _TwilioEvent.model_validate_json(raw)
            assert event.event != "media"
            assert event.event != "mark"

        await _end_pipeline(harness)

    baseline = await build_composed_mvp_pipeline(
        monkeypatch,
        profile="baseline",
        tmp_path=tmp_path / "baseline",
        transcript_texts=("nenhuma transcrição",),
        acknowledgements=(True,),
    )
    assert not baseline.is_candidate
    assert baseline.twilio_peer is None
    assert not isinstance(baseline.transport, InertInputObservedOutputTransport)
    baseline.close()

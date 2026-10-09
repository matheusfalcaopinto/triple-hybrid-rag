"""Recovery must distinguish an empty completion from tools and cancellation."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    FunctionCallCancelFrame,
    FunctionCallFromLLM,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallResultProperties,
    FunctionCallsStartedFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TextFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from voice_agent.call_lifecycle import CallTerminationHandle
from voice_agent.processors.llm_empty_response import LLMEmptyResponseRecoveryProcessor

DOWN = FrameDirection.DOWNSTREAM


async def _send(processor: LLMEmptyResponseRecoveryProcessor, *frames: Frame) -> None:
    for frame in frames:
        await processor.process_frame(frame, DOWN)


def _requests(forwarded: AsyncMock) -> list[TextFrame]:
    return [
        call.args[0]
        for call in forwarded.await_args_list
        if call.args[0].metadata.get("source") == "empty_response_recovery"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("text", [None, " \n\t"])
async def test_empty_completion_requests_one_notice_inside_original_response(
    monkeypatch: pytest.MonkeyPatch, text: str | None
) -> None:
    processor = LLMEmptyResponseRecoveryProcessor()
    forwarded = AsyncMock()
    monkeypatch.setattr(processor, "push_frame", forwarded)
    frames: list[Frame] = [LLMFullResponseStartFrame()]
    if text is not None:
        frames.append(LLMTextFrame(text))
    end = LLMFullResponseEndFrame()
    frames.append(end)

    await _send(processor, *frames, end)

    requests = _requests(forwarded)
    assert len(requests) == 1
    assert "Pode repetir ou reformular" in requests[0].text
    assert not isinstance(requests[0], LLMTextFrame)
    assert requests[0].metadata["source"] == "empty_response_recovery"
    assert [call.args[0] for call in forwarded.await_args_list] == [
        *frames[:-1],
        requests[0],
        end,
        end,
    ]
    await processor.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("skip_tts", [False, True])
async def test_text_or_intentionally_silent_response_is_not_recovered(
    monkeypatch: pytest.MonkeyPatch, skip_tts: bool
) -> None:
    processor = LLMEmptyResponseRecoveryProcessor()
    forwarded = AsyncMock()
    monkeypatch.setattr(processor, "push_frame", forwarded)
    start = LLMFullResponseStartFrame()
    start.skip_tts = skip_tts
    frames: list[Frame] = [start]
    if not skip_tts:
        frames.append(LLMTextFrame("Posso ajudar."))
    await _send(processor, *frames, LLMFullResponseEndFrame())
    assert not _requests(forwarded)
    await processor.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_before_end", [False, True])
async def test_tool_response_is_valid_and_only_empty_post_tool_response_recovers(
    monkeypatch: pytest.MonkeyPatch, finish_before_end: bool
) -> None:
    processor = LLMEmptyResponseRecoveryProcessor()
    forwarded = AsyncMock()
    monkeypatch.setattr(processor, "push_frame", forwarded)
    tool = FunctionCallFromLLM("lookup", "tool-1", {}, None)
    result = FunctionCallResultFrame("lookup", "tool-1", {}, {"ok": True})
    await _send(
        processor,
        LLMFullResponseStartFrame(),
        FunctionCallsStartedFrame([tool]),
        FunctionCallInProgressFrame("lookup", "tool-1", {}),
    )
    if finish_before_end:
        await _send(processor, result)
    await _send(processor, LLMFullResponseEndFrame())
    assert not _requests(forwarded)

    if not finish_before_end:
        # Intermediate tool updates must not release the active-tool guard.
        await _send(
            processor,
            FunctionCallResultFrame(
                "lookup",
                "tool-1",
                {},
                "working",
                properties=FunctionCallResultProperties(is_final=False),
            ),
            LLMFullResponseStartFrame(),
            LLMFullResponseEndFrame(),
        )
        assert not _requests(forwarded)
        await _send(processor, result)

    await _send(processor, LLMFullResponseStartFrame(), LLMFullResponseEndFrame())
    assert len(_requests(forwarded)) == 1
    assert sum(call.args[0] is result for call in forwarded.await_args_list) == 1
    await processor.cleanup()


@pytest.mark.asyncio
async def test_cancelled_tool_does_not_trigger_notice_but_releases_next_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    processor = LLMEmptyResponseRecoveryProcessor()
    forwarded = AsyncMock()
    monkeypatch.setattr(processor, "push_frame", forwarded)
    await _send(
        processor,
        LLMFullResponseStartFrame(),
        FunctionCallInProgressFrame("lookup", "tool-1", {}),
        FunctionCallCancelFrame("lookup", "tool-1"),
        LLMFullResponseEndFrame(),
    )
    assert not _requests(forwarded)
    await _send(processor, LLMFullResponseStartFrame(), LLMFullResponseEndFrame())
    assert len(_requests(forwarded)) == 1
    await processor.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "frame_type", [InterruptionFrame, UserStartedSpeakingFrame, CancelFrame, EndFrame]
)
async def test_llm_lifecycle_hook_disarms_before_cancelled_completion_finally(
    monkeypatch: pytest.MonkeyPatch, frame_type: type[Frame]
) -> None:
    processor = LLMEmptyResponseRecoveryProcessor()
    forwarded = AsyncMock()
    monkeypatch.setattr(processor, "push_frame", forwarded)
    await _send(processor, LLMFullResponseStartFrame())
    control = frame_type()
    # The LLM can emit its finally/end before forwarding the interrupt itself.
    processor.observe_llm_frame(processor, control)
    await _send(processor, LLMFullResponseEndFrame(), control)
    assert not _requests(forwarded)

    await _send(
        processor,
        UserStoppedSpeakingFrame(),
        LLMFullResponseStartFrame(),
        LLMFullResponseEndFrame(),
    )
    assert len(_requests(forwarded)) == (0 if isinstance(control, (CancelFrame, EndFrame)) else 1)
    await processor.cleanup()


@pytest.mark.asyncio
async def test_disconnect_blocks_late_response_even_before_cancel_reaches_processor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    processor = LLMEmptyResponseRecoveryProcessor()
    forwarded = AsyncMock()
    monkeypatch.setattr(processor, "push_frame", forwarded)
    await _send(processor, LLMFullResponseStartFrame())
    processor.deactivate()
    await _send(
        processor, LLMFullResponseEndFrame(), LLMFullResponseStartFrame(), LLMFullResponseEndFrame()
    )
    assert not _requests(forwarded)
    await processor.cleanup()


@pytest.mark.asyncio
async def test_new_speech_before_end_handling_cancels_pending_notice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pipecat.processors.frame_processor import FrameProcessor

    processor = LLMEmptyResponseRecoveryProcessor()
    entered, release = asyncio.Event(), asyncio.Event()
    forwarded = AsyncMock()
    monkeypatch.setattr(processor, "push_frame", forwarded)
    base_process = FrameProcessor.process_frame

    async def pause_end(processor: FrameProcessor, frame: Frame, direction: FrameDirection) -> None:
        await base_process(processor, frame, direction)
        if isinstance(frame, LLMFullResponseEndFrame):
            entered.set()
            await release.wait()

    monkeypatch.setattr(FrameProcessor, "process_frame", pause_end)
    await _send(processor, LLMFullResponseStartFrame())
    finishing = asyncio.create_task(_send(processor, LLMFullResponseEndFrame()))
    await asyncio.wait_for(entered.wait(), timeout=1)
    processor.observe_llm_frame(processor, UserStartedSpeakingFrame())
    release.set()
    await asyncio.wait_for(finishing, timeout=1)
    assert not _requests(forwarded)
    await processor.cleanup()


@pytest.mark.asyncio
async def test_requested_hangup_blocks_empty_goodbye_before_end_is_queued(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Task:
        async def stop_when_done(self) -> None:
            pass

    handle = CallTerminationHandle(task=Task())
    processor = LLMEmptyResponseRecoveryProcessor(can_recover=lambda: not handle.is_ending)
    forwarded = AsyncMock()
    monkeypatch.setattr(processor, "push_frame", forwarded)
    await _send(processor, LLMFullResponseStartFrame())
    assert handle.request_stop("user_request").success
    await _send(processor, LLMFullResponseEndFrame())
    assert not _requests(forwarded)
    await processor.cleanup()


@pytest.mark.asyncio
async def test_real_llm_cancel_finally_does_not_emit_recovery_speech(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pipecat.frames.frames import LLMContextFrame
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.runner import PipelineRunner
    from pipecat.pipeline.task import PipelineTask
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.processors.frame_processor import FrameProcessor
    from pipecat.services.openai.llm import OpenAILLMService

    entered, closed, interrupted = asyncio.Event(), asyncio.Event(), asyncio.Event()
    never_finishes = asyncio.Event()

    class Stream:
        def __aiter__(self) -> Stream:
            return self

        async def __anext__(self) -> None:
            entered.set()
            await never_finishes.wait()
            raise StopAsyncIteration

        async def aclose(self) -> None:
            closed.set()

    received: list[Frame] = []

    class Output(FrameProcessor):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            received.append(frame)
            if isinstance(frame, InterruptionFrame):
                interrupted.set()
            await self.push_frame(frame, direction)

    llm = OpenAILLMService(
        api_key="offline-test-key",
        settings=OpenAILLMService.Settings(model="offline-test-model"),
    )
    monkeypatch.setattr(llm, "get_chat_completions", AsyncMock(return_value=Stream()))
    recovery = LLMEmptyResponseRecoveryProcessor()
    llm.add_event_handler("on_before_process_frame", recovery.observe_llm_frame)
    output = Output(enable_direct_mode=True)
    task = PipelineTask(Pipeline([llm, recovery, output]))
    runner = asyncio.create_task(PipelineRunner(handle_sigint=False).run(task))
    try:
        await task.queue_frame(LLMContextFrame(LLMContext([{"role": "user", "content": "Olá"}])))
        await asyncio.wait_for(entered.wait(), timeout=2)
        await task.queue_frame(InterruptionFrame())
        await asyncio.wait_for(interrupted.wait(), timeout=2)
        assert closed.is_set()
        end_index = next(
            index
            for index, frame in enumerate(received)
            if isinstance(frame, LLMFullResponseEndFrame)
        )
        interruption_index = next(
            index for index, frame in enumerate(received) if isinstance(frame, InterruptionFrame)
        )
        assert end_index < interruption_index
        assert not any(
            frame.metadata.get("source") == "empty_response_recovery" for frame in received
        )
    finally:
        await task.queue_frame(EndFrame())
        await asyncio.wait_for(runner, timeout=3)

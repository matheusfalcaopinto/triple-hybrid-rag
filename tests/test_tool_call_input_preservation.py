"""User speech must survive tool execution without new tool lifecycle events."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from pipecat.frames.frames import (
    EndFrame,
    Frame,
    FunctionCallCancelFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMContextFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMUserAggregator,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies

from voice_agent.processors.tool_call_muter import ToolCallMuterProcessor


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("direction", list(FrameDirection))
@pytest.mark.asyncio
async def test_tool_lifecycle_preserves_user_frames(enabled, direction, monkeypatch):
    processor = ToolCallMuterProcessor(enabled=enabled, mute_duration=60)
    forwarded = AsyncMock()
    monkeypatch.setattr(processor, "push_frame", forwarded)
    frames = [
        FunctionCallInProgressFrame("lookup", "call-1", {}, cancel_on_interruption=False),
        VADUserStartedSpeakingFrame(start_secs=0.2),
        UserStartedSpeakingFrame(),
        InterimTranscriptionFrame("quero", "caller", "2026-09-21T18:14:34Z"),
        TranscriptionFrame("quero corrigir", "caller", "2026-09-21T18:14:35Z"),
        VADUserStoppedSpeakingFrame(stop_secs=0.3),
        UserStoppedSpeakingFrame(),
        FunctionCallResultFrame("lookup", "call-1", {}, {"ok": True}, run_llm=False),
        FunctionCallInProgressFrame("lookup", "call-2", {}, cancel_on_interruption=True),
        FunctionCallCancelFrame("lookup", "call-2"),
        TranscriptionFrame("outra informação", "caller", "2026-09-21T18:14:36Z"),
    ]
    try:
        for frame in frames:
            await processor.process_frame(frame, direction)

        assert [call.args for call in forwarded.await_args_list] == [
            (frame, direction) for frame in frames
        ]
        assert processor.is_muted is False
    finally:
        await processor.cleanup()


class FrameRecorder(FrameProcessor):
    def __init__(self):
        super().__init__()
        self.frames: list[Frame] = []
        self.changed = asyncio.Condition()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        async with self.changed:
            self.frames.append(frame)
            self.changed.notify_all()
        await self.push_frame(frame, direction)

    async def wait_for_frame(self, frame: Frame):
        async with self.changed:
            await asyncio.wait_for(
                self.changed.wait_for(lambda: any(item is frame for item in self.frames)),
                timeout=2,
            )

    async def wait_for_context(self):
        async with self.changed:
            await asyncio.wait_for(
                self.changed.wait_for(
                    lambda: any(isinstance(frame, LLMContextFrame) for frame in self.frames)
                ),
                timeout=2,
            )


@pytest.mark.asyncio
async def test_new_speech_reaches_real_context_while_tool_is_running():
    context = LLMContext()
    user = LLMUserAggregator(
        context,
        params=LLMUserAggregatorParams(user_turn_strategies=ExternalUserTurnStrategies()),
    )
    received = FrameRecorder()
    output = FrameRecorder()
    task = PipelineTask(
        Pipeline([ToolCallMuterProcessor(mute_duration=60), received, user, output])
    )
    runner = asyncio.create_task(PipelineRunner(handle_sigint=False).run(task))
    tool_start = FunctionCallInProgressFrame("lookup", "call-1", {}, cancel_on_interruption=False)
    frames = [
        tool_start,
        InterruptionFrame(),
        VADUserStartedSpeakingFrame(start_secs=0.2),
        UserStartedSpeakingFrame(),
        InterimTranscriptionFrame("quero corrigir", "caller", "2026-09-21T18:14:34Z"),
        TranscriptionFrame("quero corrigir", "caller", "2026-09-21T18:14:35Z"),
        TranscriptionFrame("a informação", "caller", "2026-09-21T18:14:35Z"),
        VADUserStoppedSpeakingFrame(stop_secs=0.3),
        UserStoppedSpeakingFrame(),
    ]
    try:
        # Acknowledge each stage so system-frame priority cannot reorder the test input.
        for frame in frames:
            await task.queue_frame(frame)
            await received.wait_for_frame(frame)
        await output.wait_for_context()

        assert context.messages == [{"role": "user", "content": "quero corrigir a informação"}]
        assert [
            frame for frame in received.frames if isinstance(frame, FunctionCallInProgressFrame)
        ] == [tool_start]
        assert not any(isinstance(frame, FunctionCallCancelFrame) for frame in received.frames)

        result = FunctionCallResultFrame("lookup", "call-1", {}, {"ok": True}, run_llm=False)
        await task.queue_frame(result)
        await received.wait_for_frame(result)
        assert sum(frame is result for frame in received.frames) == 1
    finally:
        await task.queue_frame(EndFrame())
        await asyncio.wait_for(runner, timeout=3)

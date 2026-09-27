"""Regression tests for idle handler cancellation races."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest
from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallResultProperties,
    TextFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from voice_agent.processors.idle_handler import IdleHandlerProcessor


def _pushed_frames(handler: IdleHandlerProcessor) -> list[object]:
    return [call.args[0] for call in handler.push_frame.await_args_list]


@pytest.mark.asyncio
async def test_public_deactivate_blocks_warning_while_cancel_frame_is_delayed() -> None:
    handler = IdleHandlerProcessor(warning_seconds=0.01, max_warnings=3)
    handler.push_frame = AsyncMock()

    await handler.process_frame(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
    assert handler._idle_task is not None

    await handler.deactivate()
    await asyncio.sleep(0.03)

    pushed_before_cancel_frame = _pushed_frames(handler)
    assert not any(isinstance(frame, TextFrame) for frame in pushed_before_cancel_frame)
    assert not any(isinstance(frame, CancelFrame) for frame in pushed_before_cancel_frame)
    assert handler._idle_task is None
    assert handler._call_active is False

    await handler.process_frame(CancelFrame(), FrameDirection.DOWNSTREAM)

    pushed = _pushed_frames(handler)
    assert any(isinstance(frame, CancelFrame) for frame in pushed)
    assert not any(isinstance(frame, TextFrame) for frame in pushed)

    await handler.cleanup()


@pytest.mark.asyncio
async def test_intermediate_tool_result_keeps_idle_suspended() -> None:
    handler = IdleHandlerProcessor(warning_seconds=0.01, max_warnings=3)
    handler.push_frame = AsyncMock()

    await handler.process_frame(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
    await handler.process_frame(
        FunctionCallInProgressFrame("lookup", "call-1", {}),
        FrameDirection.DOWNSTREAM,
    )
    await handler.process_frame(
        FunctionCallResultFrame(
            "lookup",
            "call-1",
            {},
            {"partial": True},
            properties=FunctionCallResultProperties(is_final=False),
        ),
        FrameDirection.DOWNSTREAM,
    )
    await asyncio.sleep(0.03)

    assert handler._active_tool_calls == 1
    assert handler._tool_in_progress is True
    assert handler._idle_task is None
    assert not any(isinstance(frame, TextFrame) for frame in _pushed_frames(handler))

    await handler.cleanup()


@pytest.mark.asyncio
async def test_cancel_frame_disarms_idle_timer_without_swallowing_cancel() -> None:
    handler = IdleHandlerProcessor(warning_seconds=0.01, max_warnings=3)
    handler.push_frame = AsyncMock()

    await handler.process_frame(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
    assert handler._idle_task is not None

    await handler.process_frame(CancelFrame(), FrameDirection.DOWNSTREAM)
    await asyncio.sleep(0.03)

    pushed = _pushed_frames(handler)
    assert any(isinstance(frame, CancelFrame) for frame in pushed)
    assert not any(isinstance(frame, TextFrame) for frame in pushed)
    assert handler._idle_task is None
    assert handler._call_active is False

    await handler.cleanup()


@pytest.mark.asyncio
async def test_cleanup_prevents_late_bot_stopped_frame_from_rearming_idle() -> None:
    handler = IdleHandlerProcessor(warning_seconds=0.01, max_warnings=3)
    handler.push_frame = AsyncMock()

    await handler.cleanup()
    await handler.process_frame(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
    await asyncio.sleep(0.03)

    pushed = _pushed_frames(handler)
    assert any(isinstance(frame, BotStoppedSpeakingFrame) for frame in pushed)
    assert not any(isinstance(frame, TextFrame) for frame in pushed)
    assert handler._idle_task is None
    assert handler._call_active is False


@pytest.mark.asyncio
async def test_async_timeout_callback_does_not_emit_end_after_cancel() -> None:
    callback_started = asyncio.Event()
    callback_can_finish = asyncio.Event()

    async def on_timeout() -> None:
        callback_started.set()
        await callback_can_finish.wait()

    handler = IdleHandlerProcessor(
        warning_seconds=0.01,
        max_warnings=1,
        on_timeout=on_timeout,
    )
    handler.push_frame = AsyncMock()

    await handler.process_frame(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
    await asyncio.wait_for(callback_started.wait(), timeout=1.0)

    await handler.process_frame(CancelFrame(), FrameDirection.DOWNSTREAM)
    callback_can_finish.set()
    await asyncio.sleep(0.03)

    pushed = _pushed_frames(handler)
    assert any(isinstance(frame, TextFrame) for frame in pushed)
    assert any(isinstance(frame, CancelFrame) for frame in pushed)
    assert not any(isinstance(frame, EndFrame) for frame in pushed)
    assert handler._idle_task is None

    await handler.cleanup()

"""Compatibility processor preserving caller input during tool execution."""

from __future__ import annotations

from pipecat.frames.frames import Frame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


class ToolCallMuterProcessor(FrameProcessor):
    """Forward speech and tool lifecycle frames without dropping caller input.

    The legacy mute arguments remain accepted for existing pipeline builders.
    Tool execution and cancellation stay with Pipecat's tool lifecycle; this
    processor neither buffers speech nor creates or retries tool calls.
    """

    def __init__(
        self,
        mute_duration: float = 3.0,
        enabled: bool = True,
    ) -> None:
        super().__init__()

    @property
    def is_muted(self) -> bool:
        """Caller input remains available even while a tool is running."""
        return False

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Preserve each frame and its direction for downstream ownership."""
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)

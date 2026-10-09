"""DTMF collection processor for phone keypad input."""

from __future__ import annotations

import inspect
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass

from pipecat.frames.frames import CancelFrame, EndFrame, Frame, InputDTMFFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from voice_agent.call_interaction import CallInteractionHandle, get_active_call_interaction


@dataclass(frozen=True)
class DTMFCodePayload:
    raw: str
    digits: str
    terminator: str

    def as_dict(self) -> dict[str, str]:
        return asdict(self)


DTMFCallback = Callable[[DTMFCodePayload], Awaitable[None] | None]


class DTMFCollectorProcessor(FrameProcessor):
    """Collect DTMF before STT and emit only completed keypad codes."""

    def __init__(
        self,
        *,
        on_code: DTMFCallback,
        interaction: CallInteractionHandle | None = None,
        clock: Callable[[], float] = time.monotonic,
        max_digits: int = 32,
        inter_digit_timeout_seconds: float = 5.0,
    ) -> None:
        super().__init__()
        self._on_code = on_code
        self._interaction = interaction
        self._clock_func = clock
        self._max_digits = max_digits
        self._inter_digit_timeout_seconds = inter_digit_timeout_seconds
        self._digits: list[str] = []
        self._raw: list[str] = []
        self._last_digit_at: float | None = None
        self._discarding = False
        self._closed = False

    @property
    def partial_digits(self) -> str:
        return "".join(self._digits)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, InputDTMFFrame):
            await self._handle_digit(str(frame.button.value))
            return

        if isinstance(frame, (EndFrame, CancelFrame)):
            self.close()

        await self.push_frame(frame, direction)

    def close(self) -> None:
        self._closed = True
        self._clear()

    async def _handle_digit(self, digit: str) -> None:
        if self._closed:
            return

        if digit not in {"#", "*"} and digit not in "0123456789":
            self._discard_until_reset()
            return

        interaction = self._interaction or get_active_call_interaction()
        if interaction is not None:
            interaction.notify_activity("dtmf")

        if digit == "*":
            self._clear()
            return

        now = self._clock_func()
        if (
            self._last_digit_at is not None
            and now - self._last_digit_at > self._inter_digit_timeout_seconds
        ):
            self._discard_until_reset()
            return
        self._last_digit_at = now
        if digit == "#":
            if self._discarding:
                self._clear()
                return
            if not self._digits:
                self._clear()
                return
            self._raw.append("#")
            payload = DTMFCodePayload(
                raw="".join(self._raw),
                digits="".join(self._digits),
                terminator="#",
            )
            self._clear()
            result = self._on_code(payload)
            if inspect.isawaitable(result):
                await result
            return
        if self._discarding:
            return
        if not digit.isdigit():
            self._discard_until_reset()
            return
        if len(self._digits) >= self._max_digits:
            self._discard_until_reset()
            return

        self._digits.append(digit)
        self._raw.append(digit)

    def _clear(self) -> None:
        self._digits.clear()
        self._raw.clear()
        self._last_digit_at = None
        self._discarding = False

    def _discard_until_reset(self) -> None:
        self._digits.clear()
        self._raw.clear()
        self._last_digit_at = None
        self._discarding = True

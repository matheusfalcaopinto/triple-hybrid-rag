"""Turn-start policy for short speech during a phone response."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import assert_never, override

from pipecat.frames.frames import Frame, InterimTranscriptionFrame, TranscriptionFrame
from pipecat.turns.types import ProcessFrameResult
from pipecat.turns.user_start.base_user_turn_start_strategy import BaseUserTurnStartStrategy

from .call_input_policy import (
    MAX_INPUT_CHARS,
    MAX_INPUT_SEGMENTS,
    InputDecisionReason,
    InputIntent,
    InputPolicyContext,
    InputPolicyResult,
    classify_call_input,
)

_STOP_COMMAND = re.compile(r"\b(?:pare|parar|espere|espera)\b", re.IGNORECASE)


class StopCommandUserTurnStartStrategy(BaseUserTurnStartStrategy):
    """Keep single-word stop commands interruptible with a minimum-word fallback."""

    @override
    async def process_frame(self, frame: Frame) -> ProcessFrameResult:
        if isinstance(frame, TranscriptionFrame) and _STOP_COMMAND.search(frame.text):
            await self.trigger_user_turn_started()
            return ProcessFrameResult.STOP
        return ProcessFrameResult.CONTINUE


class CandidateCallInputUserTurnStartStrategy(BaseUserTurnStartStrategy):
    """Opt-in contextual policy; the legacy pipeline does not select this strategy."""

    def __init__(self, context_provider: Callable[[], InputPolicyContext]) -> None:
        super().__init__()
        self._context_provider: Callable[[], InputPolicyContext] = context_provider
        self._segments: list[str] = []
        self._segment_chars: int = 0
        self._buffer_overflowed: bool = False
        self._last_decision: InputPolicyResult | None = None

    @property
    def last_decision(self) -> InputPolicyResult | None:
        return self._last_decision

    @override
    async def handle_user_turn_started(self) -> None:
        self._segments.clear()
        self._segment_chars = 0
        self._buffer_overflowed = False

    def preview_decision(self, frame: TranscriptionFrame) -> InputPolicyResult:
        context = self._context_provider()
        if self._buffer_overflowed:
            decision = classify_call_input(frame.text, context)
            match decision.intent:
                case InputIntent.STOP | InputIntent.WAIT:
                    return decision
                case (
                    InputIntent.ACCOMPANIMENT
                    | InputIntent.ANSWER
                    | InputIntent.NEW_REQUEST
                    | InputIntent.AMBIGUOUS
                    | InputIntent.NOISE
                ):
                    assert self._last_decision is not None
                    return self._last_decision
                case unreachable:
                    assert_never(unreachable)

        if (
            len(self._segments) >= MAX_INPUT_SEGMENTS
            or self._segment_chars + len(frame.text) > MAX_INPUT_CHARS
        ):
            raw_input = "".join((*self._segments, frame.text))
            return InputPolicyResult(
                InputIntent.AMBIGUOUS,
                raw_input,
                InputDecisionReason.INPUT_BUFFER_OVERFLOW,
            )

        return classify_call_input("".join((*self._segments, frame.text)), context)

    @override
    async def process_frame(self, frame: Frame) -> ProcessFrameResult:
        if isinstance(frame, InterimTranscriptionFrame) or not isinstance(
            frame,
            TranscriptionFrame,
        ):
            return ProcessFrameResult.CONTINUE

        context = self._context_provider()
        if self._buffer_overflowed:
            decision = classify_call_input(frame.text, context)
            match decision.intent:
                case InputIntent.STOP | InputIntent.WAIT:
                    self._last_decision = decision
                    await self.trigger_user_turn_started()
                    return ProcessFrameResult.STOP
                case (
                    InputIntent.ACCOMPANIMENT
                    | InputIntent.ANSWER
                    | InputIntent.NEW_REQUEST
                    | InputIntent.AMBIGUOUS
                    | InputIntent.NOISE
                ):
                    return ProcessFrameResult.CONTINUE
                case unreachable:
                    assert_never(unreachable)

        if (
            len(self._segments) >= MAX_INPUT_SEGMENTS
            or self._segment_chars + len(frame.text) > MAX_INPUT_CHARS
        ):
            self._buffer_overflowed = True
            raw_input = "".join((*self._segments, frame.text))
            self._last_decision = InputPolicyResult(
                InputIntent.AMBIGUOUS,
                raw_input,
                InputDecisionReason.INPUT_BUFFER_OVERFLOW,
            )
            return ProcessFrameResult.CONTINUE

        self._segments.append(frame.text)
        self._segment_chars += len(frame.text)
        decision = classify_call_input(
            "".join(self._segments),
            context,
        )
        self._last_decision = decision

        match decision.intent:
            case InputIntent.STOP | InputIntent.WAIT | InputIntent.ANSWER | InputIntent.NEW_REQUEST:
                await self.trigger_user_turn_started()
                return ProcessFrameResult.STOP
            case InputIntent.NOISE:
                self._segments.clear()
                self._segment_chars = 0
                return ProcessFrameResult.CONTINUE
            case InputIntent.ACCOMPANIMENT | InputIntent.AMBIGUOUS:
                return ProcessFrameResult.CONTINUE
            case unreachable:
                assert_never(unreachable)

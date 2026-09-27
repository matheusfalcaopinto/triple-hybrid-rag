"""
Idle Handler Processor

Handles user inactivity with configurable warnings and graceful call termination.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable
from typing import Any, Callable, Optional

from pipecat.frames.frames import (
    BotSpeakingFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    Frame,
    FunctionCallCancelFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallsStartedFrame,
    TextFrame,
    TTSSpeakFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from voice_agent.call_lifecycle import IdleDrainStatus, IdleOutputDrainOutcome
from voice_agent.processors.call_continuation import OUTPUT_LEASE_METADATA_KEY
from voice_agent.processors.fixed_speech import FIXED_UTTERANCE_ID_METADATA_KEY
from voice_agent.processors.output_lease import IdleOutputAdmission, IdleOutputKind
from voice_agent.services.fixed_utterances import FixedUtteranceId

logger = logging.getLogger("voice_agent.processors.idle_handler")


class IdleHandlerProcessor(FrameProcessor):
    """
    Monitors user activity and handles prolonged silence.
    
    Behavior:
    1. After `warning_seconds` of silence → push warning message
    2. After `max_warnings` warnings → push goodbye message and end call
    3. Any user speech resets the timer and warning counter
    """

    def __init__(
        self,
        warning_seconds: float = 8.0,
        timeout_seconds: float = 15.0,
        max_warnings: int = 2,
        warning_message: str = "Você ainda está aí? Posso ajudar em algo mais?",
        goodbye_message: str = "Como não recebi resposta, vou encerrar a ligação. Até logo!",
        on_timeout: Optional[Callable[[], Any]] = None,
        idle_output_admitter: Callable[
            [IdleOutputKind, str], IdleOutputAdmission | None
        ] | None = None,
        idle_output_drainer: Callable[
            [IdleOutputAdmission], Awaitable[IdleOutputDrainOutcome]
        ] | None = None,
        idle_terminal_claim: Callable[[IdleOutputDrainOutcome], bool] | None = None,
        idle_terminal_stop: Callable[[], Awaitable[None]] | None = None,
        idle_output_revoker: Callable[[IdleOutputAdmission, bool], bool] | None = None,
        idle_output_completer: Callable[[IdleOutputAdmission], None] | None = None,
    ) -> None:
        super().__init__()
        self._warning_seconds = warning_seconds
        self._timeout_seconds = timeout_seconds
        self._max_warnings = max_warnings
        self._warning_message = warning_message
        self._goodbye_message = goodbye_message
        self._on_timeout = on_timeout
        self._idle_output_admitter: Callable[
            [IdleOutputKind, str], IdleOutputAdmission | None
        ] | None = idle_output_admitter
        self._idle_output_drainer: Callable[
            [IdleOutputAdmission], Awaitable[IdleOutputDrainOutcome]
        ] | None = idle_output_drainer
        self._idle_terminal_claim: Callable[[IdleOutputDrainOutcome], bool] | None = (
            idle_terminal_claim
        )
        self._idle_terminal_stop: Callable[[], Awaitable[None]] | None = idle_terminal_stop
        self._idle_output_revoker: Callable[
            [IdleOutputAdmission, bool], bool
        ] | None = idle_output_revoker
        self._idle_output_completer: Callable[[IdleOutputAdmission], None] | None = (
            idle_output_completer
        )

        self._warning_count = 0
        self._idle_task: Optional[asyncio.Task[None]] = None
        self._user_speaking = False
        self._call_active = True
        self._bot_has_spoken = False
        self._bot_speaking = False
        self._awaiting_bot_response = False
        self._ending_call = False
        self._tool_in_progress = False
        self._active_tool_calls = 0
        self._active_tool_call_ids: set[str] = set()
        self._anonymous_tool_calls = 0
        self._explicit_wait_active = False
        self._active_idle_admission: IdleOutputAdmission | None = None
        self.terminal_drain_outcome: IdleOutputDrainOutcome | None = None

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Process frames and track user activity."""
        await super().process_frame(frame, direction)

        # Pipecat emits the batch-level system frame across the pipeline. The
        # per-call frame is retained for compatibility and deduplicated by ID.
        if isinstance(frame, FunctionCallsStartedFrame):
            for function_call in frame.function_calls:
                self._track_tool_started(getattr(function_call, "tool_call_id", ""))
            self._awaiting_bot_response = True
            self._cancel_idle_timer()
            logger.debug(
                "Tool call started (active=%d), suspended idle timer",
                self._active_tool_calls,
            )

        elif isinstance(frame, FunctionCallInProgressFrame):
            self._track_tool_started(frame.tool_call_id)
            self._awaiting_bot_response = True
            self._cancel_idle_timer()
            logger.debug(
                "Tool call in progress (active=%d), suspended idle timer",
                self._active_tool_calls,
            )

        # A tool result normally triggers another LLM response, so finishing a
        # tool must not start the user-idle clock.
        elif isinstance(frame, FunctionCallResultFrame):
            properties = getattr(frame, "properties", None)
            if properties is not None and getattr(properties, "is_final", True) is False:
                logger.debug("Intermediate tool result received, keeping idle suspended")
            else:
                self._track_tool_finished(frame.tool_call_id)
                if self._active_tool_calls == 0:
                    self._awaiting_bot_response = True
                    logger.debug("All tool calls complete, waiting for bot response")
                else:
                    logger.debug(
                        "Tool call complete (active=%d remaining)",
                        self._active_tool_calls,
                    )

        elif isinstance(frame, FunctionCallCancelFrame):
            self._track_tool_finished(frame.tool_call_id)
            if self._active_tool_calls == 0:
                self._awaiting_bot_response = True
                logger.debug("All tool calls complete, waiting for bot response")
            else:
                logger.debug(
                    "Tool call complete (active=%d remaining)",
                    self._active_tool_calls,
                )

        elif isinstance(frame, UserStartedSpeakingFrame):
            self._user_speaking = True
            self._awaiting_bot_response = False
            self._explicit_wait_active = False
            self._reset_idle_timer()
            logger.debug("User started speaking, reset idle timer")

        elif isinstance(frame, UserStoppedSpeakingFrame):
            self._user_speaking = False
            self._awaiting_bot_response = True
            self._cancel_idle_timer()
            logger.debug("User stopped speaking, waiting for bot response")

        elif isinstance(frame, (BotStartedSpeakingFrame, BotSpeakingFrame)):
            self._bot_speaking = True
            self._awaiting_bot_response = False
            self._bot_has_spoken = True
            self._cancel_idle_timer()
            logger.debug("Bot is speaking, suspended idle timer")

        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
            self._awaiting_bot_response = False
            self._bot_has_spoken = True
            if self._active_idle_admission is not None:
                admission = self._active_idle_admission
                self._active_idle_admission = None
                warning_complete = (
                    admission.kind is IdleOutputKind.WARNING
                    and self._idle_output_completer is not None
                )
                if warning_complete:
                    self._idle_output_completer(admission)
            if self._can_wait_for_user():
                self._start_idle_timer()
                logger.debug("Bot stopped speaking, started user idle timer")
            else:
                logger.debug("Bot stopped speaking, idle timer remains suspended")

        elif isinstance(frame, (EndFrame, CancelFrame)):
            self._deactivate_call()
            logger.debug("Call finished, cancelled idle timer")

        await self.push_frame(frame, direction)

    def _track_tool_started(self, tool_call_id: str) -> None:
        """Track a tool without double-counting Pipecat's two start frames."""
        if tool_call_id:
            self._active_tool_call_ids.add(tool_call_id)
        else:
            self._anonymous_tool_calls += 1
        self._refresh_tool_state()

    def _track_tool_finished(self, tool_call_id: str) -> None:
        """Mark one tool call as complete."""
        if tool_call_id:
            self._active_tool_call_ids.discard(tool_call_id)
        elif self._anonymous_tool_calls:
            self._anonymous_tool_calls -= 1
        self._refresh_tool_state()

    def _refresh_tool_state(self) -> None:
        self._active_tool_calls = len(self._active_tool_call_ids) + self._anonymous_tool_calls
        self._tool_in_progress = self._active_tool_calls > 0

    def _can_wait_for_user(self) -> bool:
        """Return whether the conversation is genuinely waiting for user input."""
        return (
            self._call_active
            and self._bot_has_spoken
            and not self._ending_call
            and not self._user_speaking
            and not self._bot_speaking
            and not self._awaiting_bot_response
            and not self._tool_in_progress
            and not self._explicit_wait_active
        )

    async def deactivate(self) -> None:
        """Public hook for transports to disarm idle handling before pipeline cancel finishes."""
        self._deactivate_call()

    def _deactivate_call(self) -> None:
        """Disarm idle handling after the call is ending or has ended."""
        self._revoke_idle_admission(reopen_terminal=False)
        self._call_active = False
        self._ending_call = True
        self._user_speaking = False
        self._bot_speaking = False
        self._awaiting_bot_response = False
        self._active_tool_call_ids.clear()
        self._anonymous_tool_calls = 0
        self._explicit_wait_active = False
        self._refresh_tool_state()
        self._cancel_idle_timer()

    def explicit_wait_started(self) -> None:
        """Pause idle while a local wait_for_user control is armed."""
        if not self._call_active:
            return
        self._explicit_wait_active = True
        self._awaiting_bot_response = False
        self._cancel_idle_timer()

    def explicit_wait_finished(self) -> None:
        """Resume normal idle eligibility after an explicit wait ends."""
        if not self._call_active:
            return
        self._explicit_wait_active = False

    def notify_activity(self, _source: str = "manual") -> None:
        """Reset warnings and arm the normal user-idle window after external activity."""
        if not self._call_active:
            return
        self._revoke_idle_admission(reopen_terminal=True)
        if (
            self._idle_output_drainer is not None
            and self._ending_call
            and self.terminal_drain_outcome is None
        ):
            self._ending_call = False
        self._explicit_wait_active = False
        self._warning_count = 0
        if self._can_wait_for_user():
            self._start_idle_timer()

    def silent_completion(self) -> None:
        """Re-arm idle after a deliberately silent successful operation."""
        if not self._call_active:
            return
        self._awaiting_bot_response = False
        if self._can_wait_for_user():
            self._start_idle_timer()

    def candidate_input_settled(self, admitted: bool) -> None:
        if admitted or not self._call_active:
            return
        self._awaiting_bot_response = False
        if self._can_wait_for_user():
            self._start_idle_timer()

    def candidate_output_completed(self, admission: IdleOutputAdmission) -> None:
        if self._active_idle_admission != admission:
            return
        self._active_idle_admission = None
        if admission.kind is IdleOutputKind.WARNING and self._call_active and not self._ending_call:
            self._awaiting_bot_response = False
            self._bot_speaking = False
            self._bot_has_spoken = True
            if self._can_wait_for_user():
                self._start_idle_timer()

    def _reset_idle_timer(self) -> None:
        """Reset idle timer and warning count."""
        self._cancel_idle_timer()
        self._warning_count = 0

    def _cancel_idle_timer(self) -> None:
        """Cancel any running idle timer."""
        idle_task = self._idle_task
        self._idle_task = None
        if idle_task and not idle_task.done():
            idle_task.cancel()

    def _start_idle_timer(self) -> None:
        """Start the idle monitoring timer."""
        self._cancel_idle_timer()
        if self._can_wait_for_user():
            self._idle_task = asyncio.create_task(self._idle_monitor())

    async def _idle_monitor(self) -> None:
        """Monitor for user inactivity."""
        try:
            # Wait for warning threshold
            await asyncio.sleep(self._warning_seconds)

            # State may have changed while the timer slept.
            if not self._can_wait_for_user():
                self._idle_task = None
                logger.debug("Idle timer expired outside a user-waiting window")
                return

            # Issue warning
            self._warning_count += 1
            logger.info(
                "User idle warning %d/%d",
                self._warning_count, self._max_warnings
            )

            if self._warning_count >= self._max_warnings:
                # Max warnings reached, end call
                logger.info("Max idle warnings reached, ending call")
                self._ending_call = True
                self._idle_task = None
                self.terminal_drain_outcome = None
                if not self._call_active:
                    return
                admission = await self._emit_idle_text(
                    IdleOutputKind.GOODBYE,
                    self._goodbye_message,
                )
                if self._idle_output_drainer is not None:
                    if admission is None:
                        return
                    outcome = await self._idle_output_drainer(admission)
                    self.terminal_drain_outcome = outcome
                    if not self._call_active:
                        return
                    if outcome.status is IdleDrainStatus.CANCELLED:
                        self._ending_call = False
                        self.terminal_drain_outcome = None
                        return
                    terminal_claimed = (
                        self._idle_terminal_claim(outcome)
                        if self._idle_terminal_claim is not None
                        else True
                    )
                    if terminal_claimed:
                        if self._idle_terminal_stop is not None:
                            await self._idle_terminal_stop()
                        else:
                            await self.push_frame(EndFrame())
                    return

                if self._on_timeout:
                    try:
                        result = self._on_timeout()
                        if asyncio.iscoroutine(result):
                            await result
                    except Exception as e:
                        logger.error("Error in timeout callback: %s", e)
                
                if not self._call_active:
                    return

                # Give TTS time to speak goodbye before ending
                await asyncio.sleep(3.0)
                if not self._call_active:
                    return
                await self.push_frame(EndFrame())
            else:
                # Wait for BotStoppedSpeakingFrame before arming the next idle
                # window. Rearming here would overlap the warning's own audio.
                self._awaiting_bot_response = True
                self._idle_task = None
                if not self._call_active:
                    return
                _ = await self._emit_idle_text(IdleOutputKind.WARNING, self._warning_message)

        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.exception("Error in idle monitor: %s", e)
        finally:
            current_task = asyncio.current_task()
            if self._idle_task is current_task:
                self._idle_task = None

    async def _emit_idle_text(
        self,
        kind: IdleOutputKind,
        text: str,
    ) -> IdleOutputAdmission | None:
        if self._idle_output_admitter is None:
            await self.push_frame(TextFrame(text=text))
            return None
        admission = self._idle_output_admitter(kind, text)
        if admission is None:
            return None
        self._active_idle_admission = admission
        frame = TTSSpeakFrame(text=text)
        frame.metadata[OUTPUT_LEASE_METADATA_KEY] = admission.lease
        if admission.kind is IdleOutputKind.WARNING:
            frame.metadata[FIXED_UTTERANCE_ID_METADATA_KEY] = FixedUtteranceId.IDLE_WARNING
        elif admission.kind is IdleOutputKind.GOODBYE:
            frame.metadata[FIXED_UTTERANCE_ID_METADATA_KEY] = FixedUtteranceId.IDLE_GOODBYE
        await self.push_frame(frame)
        return admission

    def _revoke_idle_admission(self, *, reopen_terminal: bool) -> None:
        admission = self._active_idle_admission
        self._active_idle_admission = None
        if admission is not None and self._idle_output_revoker is not None:
            self._idle_output_revoker(admission, reopen_terminal)

    async def cleanup(self) -> None:
        """Clean up resources."""
        self._deactivate_call()
        await super().cleanup()

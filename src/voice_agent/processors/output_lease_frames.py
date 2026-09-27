from __future__ import annotations

from typing import Final, override

from pipecat.frames.frames import (
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TextFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from voice_agent.processors.call_continuation import (
    OUTPUT_LEASE_METADATA_KEY,
    CallContinuationCoordinator,
)
from voice_agent.processors.output_lease import IDLE_OUTPUT_ID_METADATA_KEY, OutputLease

MAX_TTS_REQUEST_IDENTITIES: Final = 4096


class TTSInputLeaseGate(FrameProcessor):
    def __init__(self, coordinator: CallContinuationCoordinator) -> None:
        super().__init__(name="mvp-tts-input-lease-gate")
        self._coordinator: CallContinuationCoordinator = coordinator
        self._active_lease: OutputLease | None = None

    @override
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMFullResponseStartFrame):
            lease = self._coordinator.output_lease_for_frame(frame)
            if lease is None or not self._coordinator.owns_output_lease(lease):
                self._active_lease = None
                return
            self._active_lease = lease
        if isinstance(frame, TextFrame):
            lease = self._coordinator.output_lease_for_frame(frame)
            if lease is not None and lease.idle_output_id is not None:
                if not self._coordinator.owns_output_lease(lease):
                    return
                await self.push_frame(frame, direction)
                return
            if (
                lease is None
                or lease != self._active_lease
                or not self._coordinator.owns_output_lease(lease)
            ):
                return
        if isinstance(frame, TTSSpeakFrame):
            lease = self._coordinator.output_lease_for_frame(frame)
            if lease is not None and lease.idle_output_id is not None:
                if not self._coordinator.owns_output_lease(lease):
                    return
        if isinstance(frame, LLMFullResponseEndFrame):
            lease = self._coordinator.output_lease_for_frame(frame)
            if (
                lease is None
                or lease != self._active_lease
                or not self._coordinator.owns_output_lease(lease)
            ):
                return
        if isinstance(frame, InterruptionFrame):
            self._active_lease = None
        await self.push_frame(frame, direction)
        if isinstance(frame, LLMFullResponseEndFrame):
            self._active_lease = None


class TTSOutputLeaseStamper(FrameProcessor):
    def __init__(self, coordinator: CallContinuationCoordinator) -> None:
        super().__init__(name="mvp-tts-output-lease-stamper")
        self._coordinator: CallContinuationCoordinator = coordinator
        self._request_lease: OutputLease | None = None
        self._completed_request_lease: OutputLease | None = None
        self._request_lease_conflicted: bool = False
        self._clear_request_lease_after_frame: bool = False
        self._owners: dict[str, OutputLease] = {}
        self._context_history: dict[str, OutputLease | None] = {}
        self._ambiguous_context_ids: set[str] = set()
        self._capacity_exhausted: bool = False

    async def on_tts_input(self, _service: FrameProcessor, frame: Frame) -> None:
        if isinstance(frame, LLMFullResponseStartFrame):
            if self._completed_request_lease is not None:
                self._completed_request_lease = None
                self._request_lease = None
                self._request_lease_conflicted = True
            else:
                self._request_lease = self._current_lease(frame)
                self._request_lease_conflicted = self._request_lease is None
        if isinstance(frame, LLMTextFrame):
            if self._request_lease_conflicted or self._current_lease(frame) != self._request_lease:
                self._request_lease = None
                self._request_lease_conflicted = True
        if isinstance(frame, TextFrame):
            lease = self._current_lease(frame)
            if lease is not None and lease.idle_output_id is not None:
                self._request_lease = lease
                self._request_lease_conflicted = False
        if isinstance(frame, TTSSpeakFrame):
            if self._completed_request_lease is not None:
                self._completed_request_lease = None
                self._request_lease = None
                self._request_lease_conflicted = True
            else:
                self._request_lease = self._current_lease(frame)
                self._request_lease_conflicted = self._request_lease is None
        if isinstance(frame, LLMFullResponseEndFrame):
            self._clear_request_lease_after_frame = True

    async def after_tts_input(self, _service: FrameProcessor, _frame: Frame) -> None:
        if self._clear_request_lease_after_frame:
            has_request_context = any(
                lease == self._request_lease for lease in self._context_history.values()
            )
            if (
                not self._request_lease_conflicted
                and self._request_lease is not None
                and not has_request_context
            ):
                self._completed_request_lease = self._request_lease
            self._request_lease = None
            self._request_lease_conflicted = False
            self._clear_request_lease_after_frame = False

    def bind_tts_request(
        self,
        _service: FrameProcessor,
        context_id: str,
        _text: str,
    ) -> None:
        lease = (
            None
            if self._request_lease_conflicted
            else self._request_lease or self._completed_request_lease
        )
        if context_id in self._ambiguous_context_ids:
            return
        if context_id in self._context_history:
            previous_lease = self._context_history[context_id]
            active_lease = self._owners.get(context_id)
            if active_lease is not None and (lease is None or active_lease == lease):
                return
            if previous_lease is None or lease is None or previous_lease != lease:
                self._ambiguous_context_ids.add(context_id)
                _ = self._owners.pop(context_id, None)
                return
            self._owners[context_id] = previous_lease
            return
        if self._capacity_exhausted:
            return
        if len(self._context_history) >= MAX_TTS_REQUEST_IDENTITIES:
            self._capacity_exhausted = True
            return
        self._context_history[context_id] = lease
        if lease is None or not self._coordinator.owns_output_lease(lease):
            return
        self._owners[context_id] = lease

    @override
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, (TTSStartedFrame, TTSAudioRawFrame, TTSStoppedFrame)):
            context_id = frame.context_id
            if context_id is not None:
                lease = self._owners.get(context_id)
            else:
                lease = self._resolve_idle_lease_from_metadata(frame)
            if (
                lease is None
                or not self._coordinator.owns_output_lease(lease)
            ):
                return
            frame.metadata[OUTPUT_LEASE_METADATA_KEY] = lease
            frame.metadata["output_epoch"] = int(lease.output_epoch)
            if lease.idle_output_id is not None:
                frame.metadata[IDLE_OUTPUT_ID_METADATA_KEY] = lease.idle_output_id
            await self.push_frame(frame, direction)
            if isinstance(frame, TTSStoppedFrame) and context_id is not None:
                _ = self._owners.pop(context_id, None)
                if lease == self._completed_request_lease:
                    self._completed_request_lease = None
            return
        await self.push_frame(frame, direction)

    def _resolve_idle_lease_from_metadata(self, frame: Frame) -> OutputLease | None:
        """Resolve a dispatcher-emitted prepared/idle frame that has no TTS context."""
        lease = self._coordinator.output_lease_for_frame(frame)
        if lease is None or lease.idle_output_id is None:
            return None
        if not self._coordinator.owns_output_lease(lease):
            return None
        return lease

    def _current_lease(self, frame: Frame) -> OutputLease | None:
        lease = self._coordinator.output_lease_for_frame(frame)
        return lease if lease is not None and self._coordinator.owns_output_lease(lease) else None


class OutputLeaseGate(FrameProcessor):
    def __init__(self, coordinator: CallContinuationCoordinator) -> None:
        super().__init__(name="mvp-output-lease-gate")
        self._coordinator: CallContinuationCoordinator = coordinator

    @override
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, (TTSStartedFrame, TTSAudioRawFrame, TTSStoppedFrame)):
            lease = self._coordinator.output_lease_for_frame(frame)
            frame_epoch = frame.metadata.get("output_epoch")
            if (
                lease is None
                or not self._coordinator.owns_output_lease(lease)
                or type(frame_epoch) is not int
                or frame_epoch != int(lease.output_epoch)
            ):
                return
        await self.push_frame(frame, direction)

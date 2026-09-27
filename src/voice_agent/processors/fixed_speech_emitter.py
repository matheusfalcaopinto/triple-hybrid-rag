"""Emit prepared fixed-speech frames after the TTS service has serialized them."""

from __future__ import annotations

from pipecat.frames.frames import Frame, OutputAudioRawFrame, TTSStoppedFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from voice_agent.processors.call_continuation import (
    OUTPUT_LEASE_METADATA_KEY,
    CallContinuationCoordinator,
)
from voice_agent.processors.output_lease import OutputLease


class FixedSpeechPreparedFrame(Frame):
    """Marker frame that rides the TTS serialization queue to preserve ordering."""

    def __init__(self, lease: OutputLease) -> None:
        super().__init__()
        self.lease = lease
        self.metadata[OUTPUT_LEASE_METADATA_KEY] = lease


class FixedSpeechEmitter(FrameProcessor):
    """Receive prepared audio from the dispatcher and emit it after TTS output."""

    def __init__(self, coordinator: CallContinuationCoordinator) -> None:
        super().__init__(name="fixed-speech-emitter")
        self._coordinator = coordinator
        self._staged: dict[OutputLease, tuple[OutputAudioRawFrame, TTSStoppedFrame]] = {}

    def stage_prepared(
        self,
        lease: OutputLease,
        audio: OutputAudioRawFrame,
        stopped: TTSStoppedFrame,
    ) -> None:
        self._staged[lease] = (audio, stopped)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, FixedSpeechPreparedFrame):
            await self._emit_prepared(frame.lease)
            return
        await self.push_frame(frame, direction)

    async def _emit_prepared(self, lease: OutputLease) -> None:
        if not self._coordinator.owns_output_lease(lease):
            self._staged.pop(lease, None)
            return
        entry = self._staged.pop(lease, None)
        if entry is None:
            return
        audio, stopped = entry
        await self.push_frame(audio)
        await self.push_frame(stopped)

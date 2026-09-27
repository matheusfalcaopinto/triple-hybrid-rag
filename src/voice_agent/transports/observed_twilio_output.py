from __future__ import annotations

from typing import Final, final, override

from pipecat.frames.frames import (
    Frame,
    InterruptionFrame,
    OutputAudioRawFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
    StartFrame,
    TTSStoppedFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketOutputTransport,
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)

from voice_agent.call_lifecycle import IdleOutputId
from voice_agent.processors.output_lease import IDLE_OUTPUT_ID_METADATA_KEY
from voice_agent.processors.runtime_frames import OutputEpoch

from .observed_twilio_client import ObservedTwilioWebsocketClient
from .observed_twilio_state import TwilioPlaybackObserver

MARK_FRAME_METADATA: Final = "observed_twilio_mark"
OUTPUT_EPOCH_METADATA: Final = "output_epoch"
_EPOCH_CLEAR_FRAME_METADATA: Final = "voice_runtime_epoch_clear"


@final
class ObservedTwilioOutputTransport(FastAPIWebsocketOutputTransport):
    """Retain native pacing while sending clear/media through the bound WebSocket client."""

    def __init__(
        self,
        transport: FastAPIWebsocketTransport,
        client: ObservedTwilioWebsocketClient,
        params: FastAPIWebsocketParams,
    ) -> None:
        super().__init__(transport, client, params)
        self._twilio_observer: TwilioPlaybackObserver = client.observer
        transition = self._twilio_observer.epoch_transition
        if transition is not None:
            transition.bind_clear_sender(self._clear_for_epoch_transition)

    @override
    async def start(self, frame: StartFrame) -> None:
        await super().start(frame)
        self._twilio_observer.configure_output(self.audio_chunk_size, self.sample_rate)

    @override
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        transition = self._twilio_observer.epoch_transition
        if (
            isinstance(frame, InterruptionFrame)
            and not _is_epoch_clear_frame(frame)
            and transition is not None
            and transition.consume_native_interruption_suppression()
        ):
            await self.push_frame(frame, direction)
            await FrameProcessor.process_frame(self, frame, direction)
            return
        if isinstance(frame, OutputAudioRawFrame):
            metadata_epoch = frame.metadata.get(OUTPUT_EPOCH_METADATA)
            if type(metadata_epoch) is int:
                epoch = OutputEpoch(metadata_epoch)
            else:
                epoch = None
            samples = None
            if epoch is None:
                self._twilio_observer.reject_output()
            else:
                samples = self._twilio_observer.track_audio(frame, epoch)
        else:
            samples = None
        if isinstance(frame, TTSStoppedFrame):
            self._twilio_observer.track_tail_padding()
        if transition is not None:
            transition.observe_output_frame(frame, samples)
        clear_attempts = self._twilio_observer.clear_attempts
        await super().process_frame(frame, direction)
        if (
            isinstance(frame, InterruptionFrame)
            and clear_attempts == self._twilio_observer.clear_attempts
        ):
            self._twilio_observer.clear_without_send()
        if isinstance(frame, InterruptionFrame) and transition is not None:
            await transition.finish_epoch_clear()
        if isinstance(frame, TTSStoppedFrame):
            sender = self._media_senders.get(frame.transport_destination)
            if sender is not None:
                idle_output_id = frame.metadata.get(IDLE_OUTPUT_ID_METADATA_KEY)
                await sender.handle_sync_frame(
                    _mark_frame(
                        IdleOutputId(idle_output_id)
                        if isinstance(idle_output_id, str)
                        else None,
                    ),
                )

    @override
    async def write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
        if self._client.is_closing or not self._client.is_connected:
            self._twilio_observer.fail_next_media(len(frame.audio) // 2)
            return False
        succeeded = await super().write_audio_frame(frame)
        if self._twilio_observer.take_periodic_mark():
            transition = self._twilio_observer.epoch_transition
            if transition is None or not transition.has_active_idle_output:
                await self.send_message(_mark_frame())
        return succeeded

    @override
    async def send_message(
        self, frame: OutputTransportMessageFrame | OutputTransportMessageUrgentFrame,
    ) -> None:
        if frame.metadata.pop(MARK_FRAME_METADATA, False):
            value = frame.metadata.pop(IDLE_OUTPUT_ID_METADATA_KEY, None)
            idle_output_id = IdleOutputId(value) if isinstance(value, str) else None
            name = self._twilio_observer.prepare_mark()
            if name is None:
                if idle_output_id is not None:
                    transition = self._twilio_observer.epoch_transition
                    if transition is not None:
                        transition.idle_mark_missing(idle_output_id)
                return
            reference = self._twilio_observer.resolve_mark(name)
            transition = self._twilio_observer.epoch_transition
            if idle_output_id is not None:
                if transition is not None and reference is not None:
                    transition.idle_mark_prepared(idle_output_id, reference)
                else:
                    if transition is not None:
                        transition.idle_mark_missing(idle_output_id)
            frame.message = {
                "event": "mark",
                "streamSid": self._twilio_observer.stream_sid,
                "mark": {"name": name},
            }
            await super().send_message(frame)
            self._twilio_observer.finish_mark_if_unwritten(name)
            if (
                idle_output_id is not None
                and transition is not None
                and reference is not None
            ):
                transition.idle_mark_written(idle_output_id, reference)
            return
        await super().send_message(frame)

    async def _clear_for_epoch_transition(self) -> None:
        frame = InterruptionFrame()
        frame.metadata[_EPOCH_CLEAR_FRAME_METADATA] = True
        await self.process_frame(frame, FrameDirection.DOWNSTREAM)


def _is_epoch_clear_frame(frame: InterruptionFrame) -> bool:
    return bool(frame.metadata.get(_EPOCH_CLEAR_FRAME_METADATA))


def _mark_frame(
    idle_output_id: IdleOutputId | None = None,
) -> OutputTransportMessageFrame:
    frame = OutputTransportMessageFrame(message={})
    frame.metadata[MARK_FRAME_METADATA] = True
    if idle_output_id is not None:
        frame.metadata[IDLE_OUTPUT_ID_METADATA_KEY] = idle_output_id
    return frame

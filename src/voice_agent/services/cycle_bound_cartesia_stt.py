from __future__ import annotations

from dataclasses import dataclass
from typing import Final, final, override

import anyio
from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.cartesia.stt import CartesiaSTTSettings
from websockets.exceptions import ConnectionClosed
from websockets.protocol import State

from voice_agent.processors.runtime_frames import (
    SOURCE_CYCLE_METADATA_KEY,
    SOURCE_FINAL_SEGMENT_METADATA_KEY,
    SOURCE_RANGE_METADATA_KEY,
    STT_RECEIVER_BINDING_METADATA_KEY,
    AcousticCycleSource,
    AudioSampleRange,
    SttReceiverBinding,
)
from voice_agent.processors.source_cycle_owner import SourceCycleOwner
from voice_agent.services.cartesia_stt import CartesiaSTTService
from voice_agent.services.cartesia_stt_receipts import (
    FINALIZE_CONTEXT_METADATA_KEY,
    FinalizeContext,
    FinalizeFailure,
    FinalizeReceipt,
)

MAX_RECEIVER_BINDINGS: Final = 4


@dataclass(frozen=True, slots=True)
class CycleBoundCartesiaSTTConfig:
    api_key: str
    settings: CartesiaSTTSettings
    sample_rate: int
    ttfs_p99_latency: float


@final
class CycleBoundCartesiaSTTService(CartesiaSTTService):
    def __init__(self, owner: SourceCycleOwner, config: CycleBoundCartesiaSTTConfig) -> None:
        super().__init__(
            api_key=config.api_key,
            settings=config.settings,
            sample_rate=config.sample_rate,
            ttfs_p99_latency=config.ttfs_p99_latency,
        )
        self._settings: CartesiaSTTSettings = config.settings
        self._source_owner: SourceCycleOwner = owner
        self._receiver_binding: SttReceiverBinding | None = None
        self._last_audio_end: int | None = None
        self._receiver_bindings: dict[int, SttReceiverBinding] = {}
        self._receiver_task_generations: dict[int, int] = {}

    @property
    def receiver_binding(self) -> SttReceiverBinding | None:
        return self._receiver_binding

    def normalize_receipt(self, receipt: FinalizeReceipt) -> FinalizeReceipt | None:
        binding = self._receiver_binding
        return self._source_owner.normalize_receipt(receipt, binding) if binding else None

    @override
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if isinstance(frame, VADUserStartedSpeakingFrame):
            source = frame.metadata.get(SOURCE_CYCLE_METADATA_KEY)
            if not isinstance(source, AcousticCycleSource):
                return
            if self._websocket is None or self._websocket.state is not State.OPEN:
                await self._connect()
            if self._websocket is None or self._websocket.state is not State.OPEN:
                return
            generation = self._connection_generation
            if generation not in self._receiver_bindings and len(
                self._receiver_bindings
            ) >= MAX_RECEIVER_BINDINGS:
                self._receipts.fail(FinalizeFailure.STALE_IDENTITY)
                return
            binding = self._source_owner.bind_receiver(source, self._connection_generation)
            if binding is None or not self._source_owner.coordinator.bind_stt_receiver(binding):
                return
            self._receiver_bindings[generation] = binding
            self._receiver_binding = binding
            self._last_audio_end = None
            await super().process_frame(frame, direction)
            return

        if isinstance(frame, InputAudioRawFrame):
            if not self._accept_audio(frame):
                return
            await super().process_frame(frame, direction)
            return

        if isinstance(frame, VADUserStoppedSpeakingFrame):
            source = frame.metadata.get(SOURCE_CYCLE_METADATA_KEY)
            context = frame.metadata.get(FINALIZE_CONTEXT_METADATA_KEY)
            binding = self._receiver_binding
            state = self._source_owner.coordinator.turn_state
            if (
                not isinstance(source, AcousticCycleSource)
                or not isinstance(context, FinalizeContext)
                or binding is None
                or binding.source != source
                or state is None
                or state.last_finalize != context.ticket
            ):
                return
            await super().process_frame(frame, direction)
            await self._close_cycle_receiver(binding)
            return

        await super().process_frame(frame, direction)

    @override
    async def _receive_messages(self) -> None:
        task_id = anyio.get_current_task().id
        generation = self._connection_generation
        registered = (
            task_id not in self._receiver_task_generations
            and generation not in self._receiver_task_generations.values()
            and len(self._receiver_task_generations) < MAX_RECEIVER_BINDINGS
        )
        if registered:
            self._receiver_task_generations[task_id] = generation
        else:
            self._receipts.fail(FinalizeFailure.STALE_IDENTITY)
        try:
            await super()._receive_messages()
        finally:
            if registered:
                del self._receiver_task_generations[task_id]
                self._receiver_bindings.pop(generation, None)

    @override
    async def push_frame(
        self,
        frame: Frame,
        direction: FrameDirection = FrameDirection.DOWNSTREAM,
    ) -> None:
        if isinstance(frame, (InterimTranscriptionFrame, TranscriptionFrame)):
            binding = self._binding_for_current_receiver()
            if binding is None:
                self._receipts.fail(FinalizeFailure.STALE_IDENTITY)
                return
            existing_binding = frame.metadata.get(STT_RECEIVER_BINDING_METADATA_KEY)
            if existing_binding is not None:
                if not isinstance(existing_binding, SttReceiverBinding) or (
                    existing_binding != binding
                ):
                    self._receipts.fail(FinalizeFailure.STALE_IDENTITY)
                    return
                await super().push_frame(frame, direction)
                return
            frame.metadata[STT_RECEIVER_BINDING_METADATA_KEY] = binding
            if isinstance(frame, TranscriptionFrame):
                segment = self._source_owner.record_final(binding, frame.text)
                if segment is None:
                    self._receipts.fail(FinalizeFailure.STALE_IDENTITY)
                    return
                frame.metadata[SOURCE_FINAL_SEGMENT_METADATA_KEY] = segment
        await super().push_frame(frame, direction)

    def _binding_for_current_receiver(self) -> SttReceiverBinding | None:
        task_id = anyio.get_current_task().id
        generation = self._receiver_task_generations.get(task_id)
        if generation is None:
            return None
        binding = self._receiver_bindings.get(generation)
        if (
            binding is None
            or generation != self._connection_generation
            or binding != self._receiver_binding
        ):
            return None
        return binding

    def _accept_audio(self, frame: InputAudioRawFrame) -> bool:
        source = frame.metadata.get(SOURCE_CYCLE_METADATA_KEY)
        samples = frame.metadata.get(SOURCE_RANGE_METADATA_KEY)
        binding = self._receiver_binding
        if (
            not isinstance(source, AcousticCycleSource)
            or not isinstance(samples, AudioSampleRange)
            or binding is None
            or source != binding.source
            or (self._last_audio_end is not None and samples.start != self._last_audio_end)
            or samples.end - samples.start != frame.num_frames
        ):
            self._receipts.fail(FinalizeFailure.STALE_IDENTITY)
            return False
        self._last_audio_end = samples.end
        return True

    async def _close_cycle_receiver(self, binding: SttReceiverBinding) -> None:
        socket = self._websocket
        if self._receive_task:
            if socket is not None and socket.state is State.OPEN:
                self._disconnecting = True
                self._close_ack.clear()
                try:
                    await socket.send("close")
                    with anyio.fail_after(self._close_ack_timeout_secs):
                        await self._close_ack.wait()
                except (ConnectionClosed, OSError, TimeoutError):
                    self._receipts.fail(FinalizeFailure.CONNECTION_CHANGED)
            await self._disconnect()
        if self._source_owner.retire_receiver(binding):
            self._receiver_binding = None
            self._last_audio_end = None

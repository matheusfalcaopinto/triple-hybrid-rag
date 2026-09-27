from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import final, override

from pipecat.audio.vad.vad_analyzer import VADAnalyzer
from pipecat.audio.vad.vad_controller import VADController
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    StartFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor, FrameProcessorSetup

from voice_agent.processors.runtime_frames import (
    SOURCE_CYCLE_METADATA_KEY,
    SOURCE_RANGE_METADATA_KEY,
    VAD_EDGE_IDENTITY_METADATA_KEY,
    AcousticCycleSource,
    AudioSampleRange,
    SampleIndex,
    SttConnectionId,
)
from voice_agent.processors.source_cycle_owner import SourceCycleOwner
from voice_agent.runtime_profiles import ProfilePreparationError
from voice_agent.services.cartesia_stt_receipts import FinalizeContext

DEFAULT_PREROLL_SAMPLES = 1600


@dataclass(frozen=True, slots=True)
class _AudioSlice:
    frame: InputAudioRawFrame
    samples: AudioSampleRange
    audio: bytes

    @property
    def sample_count(self) -> int:
        return self.samples.end - self.samples.start


@final
class SourceAudioCycleProcessor(FrameProcessor):
    def __init__(
        self,
        analyzer: VADAnalyzer,
        owner: SourceCycleOwner,
        *,
        sample_rate: int,
        preroll_samples: int = DEFAULT_PREROLL_SAMPLES,
    ) -> None:
        super().__init__(name="mvp-source-audio-cycles")
        if sample_rate <= 0 or preroll_samples <= 0:
            raise ProfilePreparationError("mvp-core", "invalid source audio bounds")
        self._analyzer = analyzer
        self._owner = owner
        self._sample_rate = sample_rate
        self._preroll_samples = preroll_samples
        self._sample_cursor = 0
        self._connection_sequence = SttConnectionId(0)
        self._active_source: AcousticCycleSource | None = None
        self._preroll: deque[_AudioSlice] = deque()
        self._cycle_audio: deque[_AudioSlice] = deque()
        self._vad_controller = VADController(analyzer, audio_idle_timeout=0)
        self._vad_controller.add_event_handler("on_speech_started", self._on_speech_started)
        self._vad_controller.add_event_handler("on_speech_stopped", self._on_speech_stopped)

    @override
    async def setup(self, setup: FrameProcessorSetup) -> None:
        await super().setup(setup)
        await self._vad_controller.setup(setup.task_manager)

    @override
    async def cleanup(self) -> None:
        await self._vad_controller.cleanup()
        await super().cleanup()

    @override
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if direction is not FrameDirection.DOWNSTREAM:
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, StartFrame):
            await self._vad_controller.process_frame(frame)
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, InputAudioRawFrame):
            await self._process_audio(frame)
            return
        if isinstance(frame, (EndFrame, CancelFrame)) and self._active_source is not None:
            await self._on_speech_stopped(self._vad_controller)
        await self.push_frame(frame, direction)

    async def _process_audio(self, frame: InputAudioRawFrame) -> None:
        if (
            frame.sample_rate != self._sample_rate
            or frame.num_channels != 1
            or len(frame.audio) % 2
        ):
            await self.push_error("candidate source requires mono PCM16 at its configured rate")
            return
        sample_count = len(frame.audio) // 2
        if sample_count == 0:
            return
        self._sample_cursor += sample_count
        self._owner.coordinator.advance_input_sample_watermark(sample_count)
        audio_slice = _AudioSlice(
            frame,
            AudioSampleRange(
                SampleIndex(self._sample_cursor - sample_count),
                SampleIndex(self._sample_cursor),
            ),
            frame.audio,
        )
        if self._active_source is None:
            self._preroll.append(audio_slice)
            self._trim_preroll()
        else:
            self._cycle_audio.append(audio_slice)
        await self._vad_controller.process_frame(frame)
        if self._active_source is not None:
            await self._flush_cycle_audio(self._active_source)

    async def _on_speech_started(self, _controller: VADController) -> None:
        await self._owner.wait_for_receiver_retirement()
        self._connection_sequence = self._owner.next_connection()
        edge = await self._owner.coordinator.stamp_vad_edge(
            started=True,
            connection=self._connection_sequence,
        )
        if edge.cycle is None:
            await self.push_error("candidate source failed to allocate an acoustic cycle")
            return
        source = AcousticCycleSource(self._owner.scope, self._connection_sequence, edge.cycle)
        if not self._owner.activate_source(source):
            await self.push_error("candidate source receiver was not retired before the next cycle")
            return
        self._active_source = source
        frame = VADUserStartedSpeakingFrame(start_secs=self._analyzer.params.start_secs)
        frame.metadata[VAD_EDGE_IDENTITY_METADATA_KEY] = edge
        frame.metadata[SOURCE_CYCLE_METADATA_KEY] = source
        await self.push_frame(frame)
        await self._flush_preroll(source)

    async def _on_speech_stopped(self, _controller: VADController) -> None:
        source = self._active_source
        if source is None:
            return
        await self._flush_cycle_audio(source)
        edge = await self._owner.coordinator.stamp_vad_edge(started=False)
        state = self._owner.coordinator.turn_state
        if state is None or state.last_finalize is None or edge.cycle != source.cycle:
            await self.push_error("candidate source could not finalize its current cycle")
            self._active_source = None
            return
        frame = VADUserStoppedSpeakingFrame(stop_secs=self._analyzer.params.stop_secs)
        frame.metadata[VAD_EDGE_IDENTITY_METADATA_KEY] = edge
        frame.metadata[SOURCE_CYCLE_METADATA_KEY] = source
        frame.metadata["voice_runtime_finalize_context"] = FinalizeContext(
            state.last_finalize,
            edge.edge,
            edge.sample_watermark,
        )
        await self.push_frame(frame)
        self._active_source = None

    async def _flush_preroll(self, source: AcousticCycleSource) -> None:
        while self._preroll:
            await self._push_audio(self._preroll.popleft(), source)

    async def _flush_cycle_audio(self, source: AcousticCycleSource) -> None:
        while self._cycle_audio:
            await self._push_audio(self._cycle_audio.popleft(), source)

    async def _push_audio(self, audio_slice: _AudioSlice, source: AcousticCycleSource) -> None:
        frame = audio_slice.frame
        if audio_slice.audio == frame.audio and audio_slice.sample_count == frame.num_frames:
            output = frame
        else:
            output = InputAudioRawFrame(
                audio=audio_slice.audio,
                sample_rate=frame.sample_rate,
                num_channels=frame.num_channels,
            )
            output.pts = frame.pts
            output.transport_source = frame.transport_source
            output.transport_destination = frame.transport_destination
            output.broadcast_sibling_id = frame.broadcast_sibling_id
        output.metadata = {
            **frame.metadata,
            SOURCE_CYCLE_METADATA_KEY: source,
            SOURCE_RANGE_METADATA_KEY: audio_slice.samples,
        }
        await self.push_frame(output)

    def _trim_preroll(self) -> None:
        retained = sum(audio_slice.sample_count for audio_slice in self._preroll)
        excess = retained - self._preroll_samples
        while excess > 0:
            oldest = self._preroll.popleft()
            removed = min(excess, oldest.sample_count)
            if removed < oldest.sample_count:
                start = oldest.samples.start + removed
                self._preroll.appendleft(_AudioSlice(
                    oldest.frame,
                    AudioSampleRange(SampleIndex(start), oldest.samples.end),
                    oldest.audio[removed * 2 :],
                ))
            excess -= removed

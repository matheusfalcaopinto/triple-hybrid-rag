from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Final

from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InterruptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

_DEFAULT_CONTEXT_ID: Final = "__voice_agent_default_tts_context__"
logger = logging.getLogger("voice_agent.processors.tts_leading_silence")


@dataclass
class _TrimState:
    started: bool = False
    buffer: bytearray | None = None
    first_frame: TTSAudioRawFrame | None = None
    discarded_frames: int = 0
    source_samples: int = 0
    output_samples: int = 0
    origin_epoch: int | None = None
    origin_conflict: bool = False


class TTSLeadingSilenceProcessor(FrameProcessor):
    """Trim only the leading silent PCM16 prefix from each TTS utterance."""

    def __init__(
        self,
        *,
        silence_threshold: int = 8,
        preroll_ms: int = 20,
        max_buffer_ms: int = 5000,
        enabled: bool = True,
        enable_direct_mode: bool = False,
        name: str | None = None,
    ) -> None:
        super().__init__(
            name=name or "tts-leading-silence",
            enable_direct_mode=enable_direct_mode,
        )
        if silence_threshold < 0:
            raise ValueError("silence_threshold must be >= 0")
        if preroll_ms < 0:
            raise ValueError("preroll_ms must be >= 0")
        if max_buffer_ms <= 0:
            raise ValueError("max_buffer_ms must be > 0")

        self._silence_threshold = silence_threshold
        self._preroll_ms = preroll_ms
        self._max_buffer_ms = max_buffer_ms
        self._enabled = enabled
        self._states: dict[str, _TrimState] = {}

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if not self._enabled or direction != FrameDirection.DOWNSTREAM:
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, TTSStartedFrame):
            self._states[self._context_id(frame.context_id)] = _TrimState()
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, TTSAudioRawFrame):
            trimmed = self._process_audio_frame(frame)
            if trimmed is not None:
                await self.push_frame(trimmed, direction)
            return

        if isinstance(frame, TTSStoppedFrame):
            self._states.pop(self._context_id(frame.context_id), None)
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, (InterruptionFrame, CancelFrame, EndFrame)):
            self._states.clear()

        await self.push_frame(frame, direction)

    def _process_audio_frame(self, frame: TTSAudioRawFrame) -> TTSAudioRawFrame | None:
        context_id = self._context_id(frame.context_id)
        state = self._states.setdefault(context_id, _TrimState())
        bytes_per_frame = self._bytes_per_frame(frame)
        samples = len(frame.audio) // bytes_per_frame if bytes_per_frame else 0
        source_start = state.source_samples
        state.source_samples += samples
        epoch = frame.metadata.get("output_epoch")
        if type(epoch) is int:
            if state.origin_epoch is None and source_start == 0:
                state.origin_epoch = epoch
            elif epoch != state.origin_epoch:
                state.origin_conflict = True
        elif state.origin_epoch is not None:
            state.origin_conflict = True

        if state.started:
            if state.origin_epoch is not None or state.origin_conflict:
                frame.metadata = {
                    **frame.metadata,
                    **self._provenance(state, source_start, state.output_samples, samples),
                }
                if state.origin_conflict:
                    frame.metadata.pop("output_epoch", None)
            state.output_samples += samples
            return frame

        if not frame.audio:
            return None

        if bytes_per_frame <= 0:
            state.started = True
            return frame

        if state.buffer is None:
            state.buffer = bytearray()
            state.first_frame = frame

        state.buffer.extend(frame.audio)

        first_loud_byte = self._first_loud_byte(bytes(state.buffer), frame.num_channels)
        if first_loud_byte is None:
            self._retain_silent_preroll(state, frame.sample_rate, bytes_per_frame)
            return None

        state.started = True
        first_loud_frame = first_loud_byte // bytes_per_frame
        preroll_frames = int(frame.sample_rate * self._preroll_ms / 1000)
        start_frame = max(0, first_loud_frame - preroll_frames)
        start_byte = start_frame * bytes_per_frame
        audio = bytes(state.buffer[start_byte:])
        removed_frames = state.discarded_frames + start_frame
        self._log_removed_silence(
            context_id=frame.context_id,
            sample_rate=frame.sample_rate,
            removed_frames=removed_frames,
        )

        source = state.first_frame if state.first_frame is not None else frame
        emitted_samples = len(audio) // bytes_per_frame
        provenance = (
            self._provenance(state, removed_frames, 0, emitted_samples)
            if state.origin_epoch is not None or state.origin_conflict else {}
        )
        if provenance:
            provenance["tts_trim_removed_samples"] = removed_frames
        state.buffer = None
        state.first_frame = None
        state.discarded_frames = 0
        state.output_samples = emitted_samples
        return self._clone_audio_frame(source, audio, provenance)

    @staticmethod
    def _provenance(
        state: _TrimState, source_start: int, output_start: int, samples: int,
    ) -> dict[str, int | bool]:
        fields: dict[str, int | bool] = {
            "tts_source_sample_start": source_start,
            "tts_source_sample_end": source_start + samples,
            "tts_output_sample_start": output_start,
            "tts_output_sample_end": output_start + samples,
            "tts_alignment_available": False,
        }
        if state.origin_epoch is not None and not state.origin_conflict:
            fields["output_epoch"] = state.origin_epoch
        if state.origin_conflict:
            fields["tts_origin_conflict"] = True
        return fields

    def _retain_silent_preroll(
        self,
        state: _TrimState,
        sample_rate: int,
        bytes_per_frame: int,
    ) -> None:
        if state.buffer is None:
            return

        preroll_frames = int(sample_rate * self._preroll_ms / 1000)
        max_frames = int(sample_rate * self._max_buffer_ms / 1000)
        keep_frames = min(preroll_frames, max_frames)
        keep_bytes = max(keep_frames * bytes_per_frame, 0)
        drop_bytes = max(0, len(state.buffer) - keep_bytes)
        if drop_bytes == 0:
            return

        state.discarded_frames += drop_bytes // bytes_per_frame
        del state.buffer[:drop_bytes]
        if not state.buffer:
            state.first_frame = None

    @staticmethod
    def _log_removed_silence(
        *,
        context_id: str | None,
        sample_rate: int,
        removed_frames: int,
    ) -> None:
        if removed_frames <= 0 or sample_rate <= 0:
            return

        duration_ms = removed_frames * 1000 / sample_rate
        logger.info(
            "Removed leading TTS silence",
            extra={
                "duration_ms": round(duration_ms, 3),
                "context_id": context_id,
            },
        )

    def _first_loud_byte(self, audio: bytes, num_channels: int) -> int | None:
        bytes_per_sample = 2
        sample_count = len(audio) // bytes_per_sample
        for sample_index in range(sample_count):
            offset = sample_index * bytes_per_sample
            sample = int.from_bytes(audio[offset : offset + 2], "little", signed=True)
            if abs(sample) > self._silence_threshold:
                frame_index = sample_index // max(num_channels, 1)
                return frame_index * max(num_channels, 1) * bytes_per_sample
        return None

    @staticmethod
    def _bytes_per_frame(frame: TTSAudioRawFrame) -> int:
        return max(frame.num_channels, 0) * 2

    @staticmethod
    def _context_id(context_id: str | None) -> str:
        return context_id or _DEFAULT_CONTEXT_ID

    @staticmethod
    def _clone_audio_frame(
        source: TTSAudioRawFrame, audio: bytes, provenance: dict[str, int | bool],
    ) -> TTSAudioRawFrame:
        clone = TTSAudioRawFrame(
            audio=audio,
            sample_rate=source.sample_rate,
            num_channels=source.num_channels,
            context_id=source.context_id,
        )
        clone.pts = source.pts
        clone.metadata = {**source.metadata, **provenance}
        if provenance.get("tts_origin_conflict"):
            clone.metadata.pop("output_epoch", None)
        clone.transport_source = source.transport_source
        clone.transport_destination = source.transport_destination
        clone.broadcast_sibling_id = source.broadcast_sibling_id
        return clone

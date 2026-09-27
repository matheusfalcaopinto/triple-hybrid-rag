"""Opt-in, byte-exact capture of call audio at input and output boundaries."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import BinaryIO, TextIO, cast

from loguru import logger
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    OutputAudioRawFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


class _PCMFrameCaptureProcessor(FrameProcessor):
    """Persist one directional PCM stream with frame timing and a checksum."""

    def __init__(
        self,
        *,
        directory: Path,
        call_sid: str,
        frame_type: type[InputAudioRawFrame] | type[OutputAudioRawFrame],
        suffix: str,
        source: str,
    ) -> None:
        super().__init__()
        if not re.fullmatch(r"[A-Za-z0-9_-]+", call_sid):
            raise ValueError("Invalid call SID for diagnostic audio filename")
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._frame_type = frame_type
        self._source = source
        stem = f"{call_sid}{suffix}"
        self._raw_path = directory / f"{stem}.pcm"
        self._frames_path = directory / f"{stem}.frames.jsonl"
        self._summary_path = directory / f"{stem}.summary.json"
        self._raw: BinaryIO = cast(BinaryIO, self._open_private(self._raw_path, binary=True))
        try:
            self._frames: TextIO = cast(TextIO, self._open_private(self._frames_path, binary=False))
        except BaseException:
            self._raw.close()
            self._raw_path.unlink(missing_ok=True)
            raise
        self._digest = hashlib.sha256()
        self._byte_count = 0
        self._frame_count = 0
        self._sample_count = 0
        self._sample_rate: int | None = None
        self._channels: int | None = None
        self._closed = False

    @staticmethod
    def _open_private(path: Path, *, binary: bool) -> BinaryIO | TextIO:
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(path, flags, 0o600)
        return os.fdopen(fd, "wb" if binary else "w", encoding=None if binary else "utf-8")

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if isinstance(frame, self._frame_type) and direction is FrameDirection.DOWNSTREAM:
            try:
                self._capture(frame)
            except OSError:
                logger.exception("Call diagnostic audio capture failed; continuing call")
                try:
                    self.close(incomplete=True)
                except OSError:
                    logger.exception("Could not finalize incomplete call diagnostic capture")
        if isinstance(frame, (EndFrame, CancelFrame)):
            self.close()
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)

    def _capture(self, frame: InputAudioRawFrame | OutputAudioRawFrame) -> None:
        if self._closed:
            return
        if self._sample_rate is None:
            self._sample_rate = frame.sample_rate
            self._channels = frame.num_channels
        elif (frame.sample_rate, frame.num_channels) != (self._sample_rate, self._channels):
            logger.error("Call diagnostic audio format changed during call; closing capture")
            self.close(incomplete=True)
            return
        audio = frame.audio
        observed_ns = time.monotonic_ns()
        samples = len(audio) // (2 * frame.num_channels)
        metadata = frame.metadata
        provenance = {
            key: metadata[key]
            for key in (
                "output_epoch", "tts_source_sample_start", "tts_source_sample_end",
                "tts_output_sample_start", "tts_output_sample_end", "tts_trim_removed_samples",
                "tts_alignment_available", "tts_origin_conflict",
            )
            if key in metadata and type(metadata[key]) in (int, bool)
        }
        self._raw.write(audio)
        self._frames.write(
            json.dumps(
                {
                    "frame": self._frame_count,
                    "monotonic_ns": observed_ns,
                    "wall_time_ns": time.time_ns(),
                    "offset_bytes": self._byte_count,
                    "length_bytes": len(audio),
                    "sample_start": self._sample_count,
                    "sample_end": self._sample_count + samples,
                    "frame_id": frame.id,
                    **provenance,
                },
                separators=(",", ":"),
            )
            + "\n"
        )
        self._digest.update(audio)
        self._byte_count += len(audio)
        self._sample_count += samples
        self._frame_count += 1

    def close(self, *, incomplete: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        self._raw.close()
        self._frames.close()
        summary = {
            "schema_version": 1,
            "source": self._source,
            "encoding": "pcm_s16le",
            "sample_rate": self._sample_rate,
            "channels": self._channels,
            "bytes": self._byte_count,
            "frames": self._frame_count,
            "sha256": self._digest.hexdigest(),
            "incomplete": incomplete,
            "audio_file": self._raw_path.name,
            "timeline_file": self._frames_path.name,
        }
        with self._open_private(self._summary_path, binary=False) as output:
            json.dump(summary, output, indent=2)
            output.write("\n")

    async def stop(self, frame: EndFrame) -> None:
        self.close()
        await super().stop(frame)


class STTInputCaptureProcessor(_PCMFrameCaptureProcessor):
    """Save caller PCM immediately before the STT processor."""

    def __init__(self, *, directory: Path, call_sid: str) -> None:
        super().__init__(
            directory=directory,
            call_sid=call_sid,
            frame_type=InputAudioRawFrame,
            suffix="",
            source="stt_input",
        )


class SentAudioCaptureProcessor(_PCMFrameCaptureProcessor):
    """Save PCM frames downstream of output; this is not a socket-send receipt."""

    def __init__(self, *, directory: Path, call_sid: str) -> None:
        super().__init__(
            directory=directory,
            call_sid=call_sid,
            frame_type=OutputAudioRawFrame,
            suffix="-sent",
            source="transport_output",
        )

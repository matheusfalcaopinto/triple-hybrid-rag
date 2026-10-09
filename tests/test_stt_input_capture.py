"""Offline checks for the opt-in byte-exact STT diagnostic capture."""

import hashlib
import json
import stat
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from pipecat.frames.frames import EndFrame, InputAudioRawFrame, OutputAudioRawFrame
from pipecat.processors.frame_processor import FrameDirection

from voice_agent.processors.stt_input_capture import (
    SentAudioCaptureProcessor,
    STTInputCaptureProcessor,
)


@pytest.mark.asyncio
async def test_capture_keeps_exact_pcm_and_private_frame_timeline(tmp_path: Path) -> None:
    directory = tmp_path / "stt-input"
    processor = STTInputCaptureProcessor(directory=directory, call_sid="CA123")
    forward = AsyncMock()
    processor.push_frame = forward
    audio = b"\x00\x80\xff\x7f"
    frame = InputAudioRawFrame(audio=audio, sample_rate=8000, num_channels=1)

    await processor.process_frame(frame, FrameDirection.DOWNSTREAM)
    await processor.process_frame(EndFrame(), FrameDirection.DOWNSTREAM)

    assert forward.await_args_list[0].args == (frame, FrameDirection.DOWNSTREAM)

    raw = directory / "CA123.pcm"
    timeline = directory / "CA123.frames.jsonl"
    summary = directory / "CA123.summary.json"
    assert raw.read_bytes() == audio
    assert stat.S_IMODE(raw.stat().st_mode) == 0o600
    assert stat.S_IMODE(timeline.stat().st_mode) == 0o600
    assert stat.S_IMODE(summary.stat().st_mode) == 0o600
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    assert json.loads(timeline.read_text())["offset_bytes"] == 0
    assert json.loads(timeline.read_text())["length_bytes"] == len(audio)
    assert json.loads(summary.read_text()) == {
        "schema_version": 1,
        "source": "stt_input",
        "encoding": "pcm_s16le",
        "sample_rate": 8000,
        "channels": 1,
        "bytes": len(audio),
        "frames": 1,
        "sha256": hashlib.sha256(audio).hexdigest(),
        "incomplete": False,
        "audio_file": raw.name,
        "timeline_file": timeline.name,
    }


@pytest.mark.asyncio
async def test_sent_audio_capture_uses_separate_files(tmp_path: Path) -> None:
    processor = SentAudioCaptureProcessor(directory=tmp_path, call_sid="CA123")
    audio = b"\x01\x02\x03\x04"
    frame = OutputAudioRawFrame(audio=audio, sample_rate=8000, num_channels=1)

    await processor.process_frame(frame, FrameDirection.DOWNSTREAM)
    await processor.process_frame(EndFrame(), FrameDirection.DOWNSTREAM)

    assert (tmp_path / "CA123-sent.pcm").read_bytes() == audio
    summary = json.loads((tmp_path / "CA123-sent.summary.json").read_text())
    assert summary["source"] == "transport_output"
    assert summary["sha256"] == hashlib.sha256(audio).hexdigest()
    assert stat.S_IMODE((tmp_path / "CA123-sent.pcm").stat().st_mode) == 0o600

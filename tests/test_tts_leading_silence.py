from __future__ import annotations

import logging
import struct
from typing import Any

import pytest
from pipecat.frames.frames import (
    CancelFrame,
    InterruptionFrame,
    OutputAudioRawFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from voice_agent.processors.tts_leading_silence import TTSLeadingSilenceProcessor


def _pcm(samples: list[int]) -> bytes:
    return b"".join(struct.pack("<h", sample) for sample in samples)


def _silence(samples: int) -> bytes:
    return _pcm([0] * samples)


def _tts(
    audio: bytes,
    *,
    context_id: str | None = "ctx",
    pts: int | None = None,
) -> TTSAudioRawFrame:
    frame = TTSAudioRawFrame(audio, 1000, 1, context_id=context_id)
    frame.pts = pts
    frame.metadata["marker"] = "kept"
    frame.transport_destination = "twilio"
    return frame


async def _run_frames(
    processor: TTSLeadingSilenceProcessor,
    frames: list[Any],
) -> list[Any]:
    emitted: list[Any] = []

    async def capture(frame: Any, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        emitted.append(frame)

    processor.push_frame = capture  # type: ignore[method-assign]
    try:
        for frame in frames:
            await processor.process_frame(frame, FrameDirection.DOWNSTREAM)
    finally:
        await processor.cleanup()
    return emitted


def _audio(frames: list[Any]) -> bytes:
    return b"".join(frame.audio for frame in frames if isinstance(frame, TTSAudioRawFrame))


@pytest.mark.asyncio
async def test_trims_leading_silence_across_multiple_chunks_with_preroll() -> None:
    processor = TTSLeadingSilenceProcessor(
        silence_threshold=8,
        preroll_ms=2,
        enable_direct_mode=True,
    )

    emitted = await _run_frames(
        processor,
        [
            TTSStartedFrame(context_id="ctx"),
            _tts(_silence(4), pts=123),
            _tts(_silence(3) + _pcm([0, 30, 40, 50])),
            TTSStoppedFrame(context_id="ctx"),
        ],
    )

    audio_frames = [frame for frame in emitted if isinstance(frame, TTSAudioRawFrame)]
    assert len(audio_frames) == 1
    assert audio_frames[0].audio == _pcm([0, 0, 30, 40, 50])
    assert audio_frames[0].pts == 123
    assert audio_frames[0].metadata == {"marker": "kept"}
    assert audio_frames[0].transport_destination == "twilio"
    assert isinstance(emitted[0], TTSStartedFrame)
    assert isinstance(emitted[-1], TTSStoppedFrame)


@pytest.mark.asyncio
async def test_logs_removed_silence_without_audio_payload(caplog: pytest.LogCaptureFixture) -> None:
    processor = TTSLeadingSilenceProcessor(
        silence_threshold=8,
        preroll_ms=0,
        enable_direct_mode=True,
    )
    caplog.set_level(logging.INFO, logger="voice_agent.processors.tts_leading_silence")

    await _run_frames(
        processor,
        [
            TTSStartedFrame(context_id="ctx-log"),
            _tts(_silence(5) + _pcm([30]), context_id="ctx-log"),
        ],
    )

    [record] = [
        record
        for record in caplog.records
        if record.name == "voice_agent.processors.tts_leading_silence"
    ]
    assert record.message == "Removed leading TTS silence"
    assert record.duration_ms == 5
    assert record.context_id == "ctx-log"
    assert not hasattr(record, "audio")


@pytest.mark.asyncio
async def test_long_frame_with_early_voice_is_scanned_before_buffer_cap() -> None:
    processor = TTSLeadingSilenceProcessor(
        silence_threshold=8,
        preroll_ms=0,
        max_buffer_ms=5,
        enable_direct_mode=True,
    )
    audio = _pcm([30, 40]) + _silence(20)

    emitted = await _run_frames(
        processor,
        [TTSStartedFrame(context_id="ctx"), _tts(audio)],
    )

    assert _audio(emitted) == audio


@pytest.mark.asyncio
async def test_preserves_low_amplitude_speech_above_conservative_threshold() -> None:
    processor = TTSLeadingSilenceProcessor(
        silence_threshold=8,
        preroll_ms=0,
        enable_direct_mode=True,
    )

    emitted = await _run_frames(
        processor,
        [TTSStartedFrame(context_id="ctx"), _tts(_silence(5) + _pcm([9, 10, 11]))],
    )

    assert _audio(emitted) == _pcm([9, 10, 11])


@pytest.mark.asyncio
async def test_preserves_internal_pauses_after_speech_started() -> None:
    processor = TTSLeadingSilenceProcessor(
        silence_threshold=8,
        preroll_ms=0,
        enable_direct_mode=True,
    )

    emitted = await _run_frames(
        processor,
        [
            TTSStartedFrame(context_id="ctx"),
            _tts(_silence(5) + _pcm([30, 31])),
            _tts(_silence(4)),
            _tts(_pcm([32])),
            TTSStoppedFrame(context_id="ctx"),
        ],
    )

    assert _audio(emitted) == _pcm([30, 31]) + _silence(4) + _pcm([32])


@pytest.mark.asyncio
async def test_interruption_discards_buffer_and_next_context_starts_clean() -> None:
    processor = TTSLeadingSilenceProcessor(
        silence_threshold=8,
        preroll_ms=0,
        enable_direct_mode=True,
    )

    emitted = await _run_frames(
        processor,
        [
            TTSStartedFrame(context_id="ctx"),
            _tts(_silence(5), context_id="ctx"),
            InterruptionFrame(),
            _tts(_silence(2) + _pcm([40]), context_id="ctx"),
        ],
    )

    assert _audio(emitted) == _pcm([40])


@pytest.mark.asyncio
async def test_cancel_discards_buffer_and_next_context_starts_clean() -> None:
    processor = TTSLeadingSilenceProcessor(
        silence_threshold=8,
        preroll_ms=0,
        enable_direct_mode=True,
    )

    emitted = await _run_frames(
        processor,
        [
            TTSStartedFrame(context_id="ctx"),
            _tts(_silence(5), context_id="ctx"),
            CancelFrame(),
            TTSStartedFrame(context_id="ctx-2"),
            _tts(_silence(2) + _pcm([41]), context_id="ctx-2"),
        ],
    )

    assert _audio(emitted) == _pcm([41])


@pytest.mark.asyncio
async def test_all_silence_emits_events_but_no_audio() -> None:
    processor = TTSLeadingSilenceProcessor(
        silence_threshold=8,
        preroll_ms=2,
        enable_direct_mode=True,
    )

    emitted = await _run_frames(
        processor,
        [
            TTSStartedFrame(context_id="ctx"),
            _tts(_silence(10)),
            TTSStoppedFrame(context_id="ctx"),
        ],
    )

    assert not [frame for frame in emitted if isinstance(frame, TTSAudioRawFrame)]
    assert [type(frame) for frame in emitted] == [TTSStartedFrame, TTSStoppedFrame]


@pytest.mark.asyncio
async def test_unrelated_audio_passes_through_unchanged() -> None:
    processor = TTSLeadingSilenceProcessor(
        silence_threshold=8,
        preroll_ms=0,
        enable_direct_mode=True,
    )
    unrelated = OutputAudioRawFrame(_silence(3), 1000, 1)

    emitted = await _run_frames(processor, [unrelated])

    assert emitted == [unrelated]

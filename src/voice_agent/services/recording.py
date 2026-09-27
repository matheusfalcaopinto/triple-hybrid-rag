"""
Audio Recording Service

Handles saving call audio from Pipecat's AudioBufferProcessor to disk.
"""

from __future__ import annotations

import asyncio
import logging
import wave
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from pipecat.processors.audio.audio_buffer_processor import AudioBufferProcessor

from ..config import SETTINGS

logger = logging.getLogger("voice_agent.services.recording")


@dataclass(frozen=True, slots=True)
class CapturedAudio:
    """Final audio emitted by Pipecat before its internal buffers are cleared."""

    audio_data: bytes
    sample_rate: int
    num_channels: int
    user_audio_data: bytes | None = None
    bot_audio_data: bytes | None = None


class FinalAudioCapture:
    """Capture AudioBufferProcessor's final on_audio_data event across stop_recording."""

    def __init__(self) -> None:
        self._captured: CapturedAudio | None = None
        self._ready = asyncio.Event()

    def attach(self, buffer: "AudioBufferProcessor") -> None:
        buffer.add_event_handler("on_audio_data", self._on_audio_data)
        buffer.add_event_handler("on_track_audio_data", self._on_track_audio_data)

    @property
    def captured_audio(self) -> CapturedAudio | None:
        return self._captured

    def _on_audio_data(
        self,
        buffer: "AudioBufferProcessor",
        audio_data: bytes,
        sample_rate: int,
        num_channels: int,
    ) -> None:
        del buffer
        user_audio_data = self._captured.user_audio_data if self._captured else None
        bot_audio_data = self._captured.bot_audio_data if self._captured else None
        self._captured = CapturedAudio(
            audio_data=bytes(audio_data),
            sample_rate=sample_rate,
            num_channels=num_channels,
            user_audio_data=user_audio_data,
            bot_audio_data=bot_audio_data,
        )
        self._ready.set()

    def _on_track_audio_data(
        self,
        buffer: "AudioBufferProcessor",
        user_audio: bytes,
        bot_audio: bytes,
        sample_rate: int,
        num_channels: int,
    ) -> None:
        del buffer, num_channels
        merged_audio = self._captured.audio_data if self._captured else b""
        self._captured = CapturedAudio(
            audio_data=merged_audio,
            sample_rate=sample_rate,
            num_channels=1,
            user_audio_data=bytes(user_audio),
            bot_audio_data=bytes(bot_audio),
        )
        self._ready.set()

    async def wait_for_audio(self, timeout: float = 1.0) -> CapturedAudio | None:
        deadline = asyncio.get_running_loop().time() + timeout
        while True:
            if (
                self._captured is not None
                and self._captured.audio_data
                and self._captured.user_audio_data is not None
            ):
                return self._captured
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                return self._captured
            self._ready.clear()
            try:
                await asyncio.wait_for(self._ready.wait(), timeout=remaining)
            except asyncio.TimeoutError:
                return self._captured


class RecordingService:
    """Service for managing call audio recordings."""

    def __init__(self) -> None:
        self._recordings_dir = Path(SETTINGS.recording_path)
        self._recordings_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Recording service initialized. Path: %s", self._recordings_dir)

    def _generate_filename(self, call_sid: str, suffix: str = "") -> str:
        """Generate unique filename for recording."""
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        suffix_str = f"_{suffix}" if suffix else ""
        return f"{call_sid}_{timestamp}{suffix_str}.{SETTINGS.recording_format}"

    async def save_recording(
        self,
        buffer: "AudioBufferProcessor",
        call_sid: str,
        caller_phone: str = "",
    ) -> Optional[str]:
        """
        Save audio buffer to file.

        Args:
            buffer: Pipecat AudioBufferProcessor with captured audio
            call_sid: Unique call identifier
            caller_phone: Caller's phone number for metadata

        Returns:
            Absolute path to saved recording, or None if failed
        """
        if not SETTINGS.recording_enabled:
            logger.debug("Recording disabled, skipping save")
            return None

        try:
            # Check if buffer has audio
            if not buffer.has_audio():
                logger.warning("No audio data in buffer for call_sid=%s", call_sid)
                return None

            # Get merged audio data from buffer (includes both user and bot audio)
            audio_data = buffer.merge_audio_buffers()

            if not audio_data:
                logger.warning("Empty audio data from buffer for call_sid=%s", call_sid)
                return None

            buffer_sample_rate = getattr(buffer, "sample_rate", None)
            if not isinstance(buffer_sample_rate, int) or buffer_sample_rate <= 0:
                buffer_sample_rate = SETTINGS.recording_sample_rate
            buffer_num_channels = getattr(buffer, "num_channels", None)
            if not isinstance(buffer_num_channels, int) or buffer_num_channels <= 0:
                buffer_num_channels = 1

            return await self.save_recording_audio(
                audio_data,
                call_sid=call_sid,
                caller_phone=caller_phone,
                sample_rate=buffer_sample_rate,
                num_channels=buffer_num_channels,
            )

        except Exception as e:
            logger.exception("Failed to save recording for call_sid=%s: %s", call_sid, e)
            return None

    async def save_captured_recording(
        self,
        captured: CapturedAudio | None,
        call_sid: str,
        caller_phone: str = "",
    ) -> Optional[str]:
        if captured is None:
            logger.warning("No captured final audio for call_sid=%s", call_sid)
            return None
        audio_data = captured.audio_data
        num_channels = captured.num_channels
        if not SETTINGS.recording_include_bot_audio and captured.user_audio_data is None:
            logger.error(
                "Caller-only recording requested but caller track is unavailable for call_sid=%s",
                call_sid,
            )
            return None
        if not SETTINGS.recording_include_bot_audio:
            assert captured.user_audio_data is not None
            audio_data = captured.user_audio_data
            num_channels = 1
        return await self.save_recording_audio(
            audio_data,
            call_sid=call_sid,
            caller_phone=caller_phone,
            sample_rate=captured.sample_rate,
            num_channels=num_channels,
        )

    async def save_recording_audio(
        self,
        audio_data: bytes,
        call_sid: str,
        caller_phone: str = "",
        *,
        sample_rate: int | None = None,
        num_channels: int = 1,
    ) -> Optional[str]:
        if not SETTINGS.recording_enabled:
            logger.debug("Recording disabled, skipping save")
            return None

        try:
            if not audio_data:
                logger.warning("Empty audio data for call_sid=%s", call_sid)
                return None

            # Generate filename
            filename = self._generate_filename(call_sid)
            filepath = self._recordings_dir / filename

            # Save as WAV file
            await asyncio.to_thread(
                self._write_wav_file,
                filepath,
                audio_data,
                sample_rate or SETTINGS.recording_sample_rate,
                num_channels,
            )

            abs_path = str(filepath.absolute())
            logger.info(
                "Recording saved: %s (call_sid=%s, caller=%s)",
                abs_path, call_sid, caller_phone[:6] + "****" if caller_phone else "N/A",
            )
            return abs_path

        except Exception as e:
            logger.exception("Failed to save recording for call_sid=%s: %s", call_sid, e)
            return None

    def _write_wav_file(
        self,
        filepath: Path,
        audio_data: bytes,
        sample_rate: int | None = None,
        num_channels: int = 1,
    ) -> None:
        """Write audio data to WAV file (blocking, run in thread)."""
        bounded_num_channels = num_channels if num_channels in {1, 2} else 1
        with wave.open(str(filepath), "wb") as wav_file:
            wav_file.setnchannels(bounded_num_channels)
            wav_file.setsampwidth(2)  # 16-bit
            wav_file.setframerate(sample_rate or SETTINGS.recording_sample_rate)
            wav_file.writeframes(audio_data)


# Global instance
_recording_service: Optional[RecordingService] = None


def get_recording_service() -> RecordingService:
    """Get or create the recording service singleton."""
    global _recording_service
    if _recording_service is None:
        _recording_service = RecordingService()
    return _recording_service

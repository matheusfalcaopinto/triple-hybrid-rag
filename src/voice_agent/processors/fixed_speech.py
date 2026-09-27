"""Dispatch prepared fixed-control speech or a single identical TTS fallback."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from pipecat.audio.utils import create_stream_resampler, ulaw_to_pcm
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    OutputAudioRawFrame,
    TextFrame,
    TTSSpeakFrame,
    TTSStoppedFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from voice_agent.processors.call_continuation import (
    OUTPUT_LEASE_METADATA_KEY,
    CallContinuationCoordinator,
)
from voice_agent.processors.fixed_speech_emitter import (
    FixedSpeechEmitter,
    FixedSpeechPreparedFrame,
)
from voice_agent.processors.output_lease import (
    IDLE_OUTPUT_ID_METADATA_KEY,
    IdleOutputKind,
    OutputLease,
)
from voice_agent.services.fixed_audio import (
    FixedAudioCache,
    FixedAudioHit,
    FixedAudioMiss,
    FixedVoiceIdentity,
)
from voice_agent.services.fixed_utterances import FIXED_UTTERANCES, FixedUtteranceId

FIXED_UTTERANCE_ID_METADATA_KEY: Final = "voice_runtime_fixed_utterance_id"
FIXED_SPEECH_SOURCE_KEY: Final = "voice_runtime_fixed_speech_source"

class FixedSpeechOutcome(StrEnum):
    PREPARED = "prepared"
    TEXT_FALLBACK = "text_fallback"
    UNAVAILABLE = "unavailable"
    DENIED = "denied"
    REVOKED = "revoked"

@dataclass(frozen=True, slots=True)
class FixedSpeechReceipt:
    utterance_id: FixedUtteranceId
    text: str
    source: str
    used_prepared: bool
    outcome: FixedSpeechOutcome
    miss_reason: str | None = None

_UTTERANCE_TO_KIND: dict[FixedUtteranceId, IdleOutputKind] = {
    FixedUtteranceId.IDLE_WARNING: IdleOutputKind.WARNING,
    FixedUtteranceId.IDLE_GOODBYE: IdleOutputKind.GOODBYE,
    FixedUtteranceId.EMPTY_RESPONSE: IdleOutputKind.EMPTY_RESPONSE,
    FixedUtteranceId.CLARIFICATION: IdleOutputKind.CLARIFICATION,
}
_TEXT_BY_UTTERANCE: dict[FixedUtteranceId, str] = {
    item.id: item.text for item in FIXED_UTTERANCES
}

class FixedSpeechDispatcher(FrameProcessor):
    """Route idle/clarification/empty-response utterances to prepared audio or TTS fallback."""

    def __init__(
        self,
        coordinator: CallContinuationCoordinator,
        emitter: FixedSpeechEmitter,
        cache: FixedAudioCache,
        identity: FixedVoiceIdentity,
        *,
        on_receipt: Callable[[FixedSpeechReceipt], None] | None = None,
    ) -> None:
        super().__init__(name="fixed-speech-dispatcher")
        self._coordinator = coordinator
        self._emitter = emitter
        self._cache = cache
        self._identity = identity
        self._on_receipt = on_receipt
        self._active = True
        self._pending_fallback: tuple[OutputLease, FixedUtteranceId, str] | None = None
        self._fallback_context: tuple[str, OutputLease] | None = None

    def deactivate(self) -> None:
        self._active = False

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        utterance_id = self._fixed_utterance_id(frame)
        if utterance_id is None:
            await self.push_frame(frame, direction)
            return

        if not self._active:
            await self._receipt(
                utterance_id, frame, "dispatcher_deactivated", FixedSpeechOutcome.DENIED
            )
            return

        text = frame.text if isinstance(frame, TextFrame) else ""
        source = frame.metadata.get(FIXED_SPEECH_SOURCE_KEY, "unknown")

        lease = self._coordinator.output_lease_for_frame(frame)
        if lease is None:
            admission = self._coordinator.admit_idle_output(
                _UTTERANCE_TO_KIND[utterance_id], text
            )
            if admission is None:
                await self._receipt(
                    utterance_id, frame, source, FixedSpeechOutcome.DENIED, "admission_denied"
                )
                return
            lease = admission.lease
            frame.metadata[OUTPUT_LEASE_METADATA_KEY] = lease
        if not self._coordinator.owns_output_lease(lease):
            await self._receipt(
                utterance_id, frame, source, FixedSpeechOutcome.REVOKED, "lease_revoked"
            )
            return

        result = self._cache.lookup(utterance_id, self._identity)
        if isinstance(result, FixedAudioHit):
            await self._emit_prepared(result, lease, source)
        else:
            miss_reason = result.reason if isinstance(result, FixedAudioMiss) else "unknown"
            if not self._coordinator.owns_output_lease(lease):
                await self._receipt(
                    utterance_id, frame, source, FixedSpeechOutcome.REVOKED, "lease_revoked"
                )
                return
            # Single text fallback on the current TTS context.
            self._pending_fallback = (lease, utterance_id, source)
            await self.push_frame(frame, direction)
            await self._receipt(
                utterance_id, frame, source, FixedSpeechOutcome.TEXT_FALLBACK, miss_reason
            )

    def _fixed_utterance_id(self, frame: Frame) -> FixedUtteranceId | None:
        value = frame.metadata.get(FIXED_UTTERANCE_ID_METADATA_KEY)
        if isinstance(value, FixedUtteranceId):
            return value
        if isinstance(frame, TTSSpeakFrame):
            return None
        if isinstance(frame, TextFrame):
            source = frame.metadata.get("source")
            kind = frame.metadata.get("kind")
            if source == "empty_response_recovery" and kind == "llm_empty_response":
                return FixedUtteranceId.EMPTY_RESPONSE
        return None

    async def _emit_prepared(
        self,
        hit: FixedAudioHit,
        lease: OutputLease,
        source: str,
    ) -> None:
        if not self._coordinator.owns_output_lease(lease):
            await self._receipt(hit.id, None, source, FixedSpeechOutcome.REVOKED, "lease_revoked")
            return
        resampler = create_stream_resampler()
        pcm = await ulaw_to_pcm(hit.audio, hit.sample_rate, hit.sample_rate, resampler)
        audio = OutputAudioRawFrame(
            audio=pcm, sample_rate=hit.sample_rate, num_channels=hit.channels
        )
        audio.metadata[OUTPUT_LEASE_METADATA_KEY] = lease
        audio.metadata["output_epoch"] = int(lease.output_epoch)
        if lease.idle_output_id is not None:
            audio.metadata[IDLE_OUTPUT_ID_METADATA_KEY] = lease.idle_output_id
        stopped = TTSStoppedFrame()
        stopped.metadata[OUTPUT_LEASE_METADATA_KEY] = lease
        stopped.metadata["output_epoch"] = int(lease.output_epoch)
        if lease.idle_output_id is not None:
            stopped.metadata[IDLE_OUTPUT_ID_METADATA_KEY] = lease.idle_output_id
        self._emitter.stage_prepared(lease, audio, stopped)
        await self.push_frame(FixedSpeechPreparedFrame(lease))
        await self._receipt(hit.id, None, source, FixedSpeechOutcome.PREPARED)

    def on_tts_request(self, _service: object, context_id: str, _text: str) -> None:
        """Map the next pending text fallback to the TTS context that will synthesize it."""
        if self._fallback_context is None and self._pending_fallback is not None:
            lease = self._pending_fallback[0]
            self._fallback_context = (context_id, lease)

    async def on_tts_output(self, _service: object, frame: Frame) -> None:
        """Observe TTS completion or failure for the single text fallback."""
        if isinstance(frame, TTSStoppedFrame):
            context_id = frame.context_id
            if context_id is not None and self._fallback_context is not None:
                expected_context_id, lease = self._fallback_context
                if context_id == expected_context_id:
                    self._pending_fallback = None
                    self._fallback_context = None
            return
        if isinstance(frame, ErrorFrame):
            await self._resolve_fallback_unavailable()

    async def _resolve_fallback_unavailable(self) -> None:
        if self._fallback_context is None:
            return
        _context_id, lease = self._fallback_context
        self._fallback_context = None
        pending = self._pending_fallback
        if pending is None or pending[0] != lease:
            return
        self._pending_fallback = None
        _lease, utterance_id, source = pending
        if lease.idle_output_id is not None:
            admission = self._coordinator.idle_output_admission_for_id(lease.idle_output_id)
            if admission is not None:
                self._coordinator.cancel_idle_output(admission)
        await self._receipt(
            utterance_id,
            None,
            source,
            FixedSpeechOutcome.UNAVAILABLE,
            "fallback_unavailable",
        )

    async def _receipt(
        self,
        utterance_id: FixedUtteranceId,
        frame: Frame | None,
        source: str,
        outcome: FixedSpeechOutcome,
        miss_reason: str | None = None,
    ) -> None:
        if self._on_receipt is None:
            return
        text = frame.text if isinstance(frame, TextFrame) else _TEXT_BY_UTTERANCE[utterance_id]
        receipt = FixedSpeechReceipt(
            utterance_id=utterance_id,
            text=text,
            source=source,
            used_prepared=outcome is FixedSpeechOutcome.PREPARED,
            outcome=outcome,
            miss_reason=miss_reason,
        )
        result = self._on_receipt(receipt)
        if isinstance(result, Awaitable):
            await result

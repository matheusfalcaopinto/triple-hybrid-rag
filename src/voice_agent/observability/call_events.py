"""Sanitized per-call event observer for manual call diagnostics."""

from __future__ import annotations

import json
import logging
import re
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import (
    AggregatedTextFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    FunctionCallCancelFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallsStartedFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    OutputAudioRawFrame,
    TextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FrameProcessed, FramePushed

from voice_agent.transports.playback_ledger import EvidenceState, SpanEvidence

logger = logging.getLogger("voice_agent.observability.call_events")


class JsonlCallEventObserver(BaseObserver):
    """Persist recoverable call events without prompts, tool payloads, or raw audio."""

    def __init__(
        self,
        *,
        call_sid: str,
        trace_id: str,
        jsonl_path: str | Path | None = None,
        max_frames: int = 1000,
        output_processor: Any | None = None,
        tts_processor: Any | None = None,
        reset_file: bool = False,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        super().__init__()
        self._call_sid = str(call_sid)
        self._trace_id = str(trace_id)
        self._jsonl_path = Path(jsonl_path) if jsonl_path else default_call_events_path(call_sid)
        self._output_processor = output_processor
        self._tts_processor = tts_processor
        self._on_event = on_event
        self._max_entries = max(1, max_frames)
        self._frame_stage_keys: set[tuple[int, str]] = set()
        self._frame_stage_history: deque[tuple[int, str]] = deque(maxlen=max_frames)
        self._turn_id = 0
        self._llm_response_id = 0
        self._turn_markers: OrderedDict[tuple[int, str, str], None] = OrderedDict()
        self._awaiting_llm_first_content = False
        self._audio_stats = {
            "generated": _new_audio_stats(),
            "sent": _new_audio_stats(),
        }
        self._output_tts_context: dict[str, Any] = {}
        self._generated_tts_context: dict[str, Any] = {}
        self._last_output_owner: dict[str, Any] = {}
        self._llm_owner: dict[str, Any] = {}
        self._tts_input_owner: dict[str, Any] = {}
        self._tts_causal_frame: ContextVar[int | None] = ContextVar(
            f"call_event_tts_parent_{id(self)}", default=None,
        )
        self._frame_owners: OrderedDict[int, dict[str, Any]] = OrderedDict()
        self._frame_provenance: OrderedDict[int, dict[str, int | bool]] = OrderedDict()
        self._context_owners: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._context_epoch_owners: OrderedDict[tuple[str, int], dict[str, Any]] = OrderedDict()
        self._tool_owners: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._unknown_owners: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._pending_tts_requests: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
        self._speech_counts: dict[str, int] = {}
        self._clock_offsets: OrderedDict[int, int] = OrderedDict()
        self._closed = False
        if reset_file:
            self._reset_file()
        self.write_lifecycle("call_events_opened", path=str(self._jsonl_path))

    async def on_pipeline_started(self) -> None:
        self.write_lifecycle("pipeline_started")

    async def on_before_tts_process_frame(
        self, processor: Any, frame: Frame, direction: Any = None,
    ) -> None:
        """Capture causal identity through Pipecat's public synchronous hook.

        Scheduled on_tts_request handlers inherit this processing-task context,
        preserving their parent frame despite observer backlog or later responses.
        """
        del processor, direction
        self._tts_causal_frame.set(int(frame.id))
        self._remember(self._frame_provenance, frame.id, _provenance_metadata(frame))

    async def on_process_frame(self, data: FrameProcessed) -> None:
        """Track synthesis input separately from audio that is still draining."""
        if data.processor is not self._tts_processor or not _is_downstream(data):
            return
        frame = data.frame
        meta = self._frame_metadata(data)
        if isinstance(frame, LLMFullResponseStartFrame):
            self._start_llm(frame, meta)
            self._tts_input_owner = self._frame_owners.get(frame.id, {})
        elif isinstance(frame, (LLMTextFrame, AggregatedTextFrame, LLMFullResponseEndFrame)):
            owner = self._frame_owners.get(frame.id, self._tts_input_owner)
            self._tts_input_owner = owner
            if owner:
                self._remember(self._frame_owners, frame.id, owner)
                self._flush_tts_requests(frame.id, owner)
        elif type(frame) is TextFrame and _is_empty_response_recovery_text(frame):
            self._tts_input_owner = self._record_empty_response_recovery(frame, meta)
        elif isinstance(frame, TTSSpeakFrame) or type(frame) is TextFrame:
            if not getattr(frame, "skip_tts", False):
                self._tts_input_owner = self._speak_request(frame, meta)
        elif isinstance(frame, EndFrame) and self._tts_input_owner:
            self._remember(self._frame_owners, frame.id, self._tts_input_owner)
            self._flush_tts_requests(frame.id, self._tts_input_owner)

    async def on_tts_request(self, service: Any, context_id: str, text: str) -> None:
        """Observe the scheduled TTS callback, without retaining its text."""
        del service, text
        if self._closed:
            return
        parent_id = self._tts_causal_frame.get()
        owner = self._frame_owners.get(parent_id) if parent_id is not None else None
        origin = self._frame_provenance.get(parent_id, {}) if parent_id is not None else {}
        timing: dict[str, Any] = {
            "monotonic_ns": time.monotonic_ns(),
            "clock_source": "observed_callback",
            "causal_frame_id": parent_id,
            **origin,
        }
        if owner:
            self._bind_context_owner(context_id, {**owner, **origin})
            self._write_event("tts_request", **owner, context_id=context_id, **timing)
        else:
            # Pipecat schedules this handler separately from its observer worker.
            # Resolve by the inherited parent ID when the observer reaches it;
            # never guess from the latest LLM round or from matching speech text.
            requests = self._pending_tts_requests.get(context_id, [])
            requests.append(timing)
            self._remember(
                self._pending_tts_requests, context_id, requests[-self._max_entries:]
            )

    async def on_push_frame(self, data: FramePushed) -> None:
        frame = data.frame
        meta = self._frame_metadata(data)

        if isinstance(frame, VADUserStartedSpeakingFrame):
            if not self._mark_frame_stage(_canonical_frame_id(frame), "vad_user_started"):
                return
            self._turn_id += 1
            self._awaiting_llm_first_content = False
            self._write_turn_marker(
                "vad_user_started",
                marker="vad_user_started",
                **meta,
                start_secs=frame.start_secs,
            )
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            if not self._mark_frame_stage(_canonical_frame_id(frame), "vad_user_stopped"):
                return
            self._write_turn_marker(
                "vad_user_stopped",
                marker="vad_user_stopped",
                **meta,
                stop_secs=frame.stop_secs,
            )
        elif isinstance(frame, UserStoppedSpeakingFrame):
            if not self._mark_frame_stage(_canonical_frame_id(frame), "user_turn_stopped"):
                return
            self._write_turn_marker("user_turn_stopped", marker="user_turn_stopped", **meta)
        elif isinstance(frame, TranscriptionFrame):
            if not self._mark_frame_stage(frame.id, "user_transcription_final"):
                return
            self._write_event(
                "user_transcription_final",
                **meta,
                turn_id=self._turn_id,
                response_id=self._llm_response_id,
                text=frame.text,
                finalized=frame.finalized,
                provider_is_final=(
                    frame.result.get("is_final") if isinstance(frame.result, dict) else None
                ),
                language=str(frame.language) if frame.language else None,
                stt_timestamp=frame.timestamp,
                user_id=frame.user_id,
            )
        elif isinstance(frame, InterimTranscriptionFrame):
            if not self._mark_frame_stage(frame.id, "stt_transcription_interim"):
                return
            self._write_event(
                "stt_transcription_interim",
                **meta,
                turn_id=self._turn_id,
                response_id=self._llm_response_id,
                text=frame.text,
                language=str(frame.language) if frame.language else None,
                stt_timestamp=frame.timestamp,
                user_id=frame.user_id,
            )
        elif isinstance(frame, LLMFullResponseStartFrame):
            self._start_llm(frame, meta)
        elif isinstance(frame, LLMFullResponseEndFrame):
            if frame.id not in self._frame_owners and self._mark_frame_stage(
                frame.id, "llm_response_finished"
            ):
                owner = self._llm_owner or self._unknown_owner(f"llm-end:{frame.id}")
                self._remember(self._frame_owners, frame.id, owner)
                self._write_event("llm_response_finished", **meta, **owner)
                self._flush_tts_requests(frame.id, owner)
                self._awaiting_llm_first_content = False
            if self._is_output_processor(data) and self._mark_frame_stage(
                frame.id, "llm_response_output_finished"
            ):
                owner = self._frame_owners.get(frame.id) or self._unknown_owner(
                    f"llm-end:{frame.id}"
                )
                self._write_event("llm_response_output_finished", **meta, **owner)
        elif isinstance(frame, LLMTextFrame):
            if not self._mark_frame_stage(frame.id, "llm_text"):
                return
            self._remember(self._frame_owners, frame.id, self._llm_owner)
            text = getattr(frame, "text", "")
            if self._awaiting_llm_first_content and text.strip():
                self._awaiting_llm_first_content = False
                self._write_turn_marker(
                    "llm_first_content",
                    marker="llm_first_content",
                    **meta,
                    **self._llm_owner,
                    text=text,
                )
            self._flush_tts_requests(frame.id, self._llm_owner)
        elif type(frame) is TextFrame and _is_empty_response_recovery_text(frame):
            self._record_empty_response_recovery(frame, meta)
        elif isinstance(frame, TTSTextFrame):
            if not self._mark_frame_stage(frame.id, "tts_text_final"):
                return
            context = self._audio_context(frame, "generated")
            if not getattr(frame, "context_id", None) and self._llm_owner:
                # Preserve the legacy transcript association when a provider
                # omits context IDs. This is never used to attribute audio.
                context = {**context, **self._llm_owner, "correlation": "text_without_context"}
            self._write_event(
                "tts_text_final",
                **meta,
                **context,
                text=frame.text,
                transcript_role="assistant",
                generated=True,
                sent=False,
                played=False,
                word_pts_ns=frame.pts if isinstance(frame.pts, int) and frame.pts >= 0 else None,
                alignment_available=False,
            )
        elif isinstance(frame, TTSSpeakFrame):
            self._speak_request(frame, meta)
        elif isinstance(frame, TTSStartedFrame):
            context = self._audio_context(frame, "generated")
            if self._is_tts_processor(data):
                self._generated_tts_context = context
            if self._is_output_processor(data):
                self._output_tts_context = context
                self._last_output_owner = context
                if self._mark_frame_stage(frame.id, "tts_started_output"):
                    self._write_event(
                        "tts_started_output",
                        **meta,
                        **self._output_tts_context,
                    )
        elif isinstance(frame, TTSStoppedFrame):
            if self._is_output_processor(data):
                context = self._audio_context(frame, "sent")
                if self._mark_frame_stage(frame.id, "tts_output_finished"):
                    self._write_event("tts_output_finished", **meta, **context)
                if self._mark_frame_stage(frame.id, "tts_output_context_cleared"):
                    self._write_event(
                        "tts_output_context_cleared",
                        **meta,
                        **context,
                    )
                self._output_tts_context = {}
            if self._is_tts_processor(data):
                if self._mark_frame_stage(frame.id, "tts_generation_finished"):
                    self._write_event(
                        "tts_generation_finished", **meta, **self._audio_context(frame, "generated")
                    )
                self._generated_tts_context = {}
        elif isinstance(frame, InterruptionFrame):
            if self._mark_frame_stage(_canonical_frame_id(frame), "interruption"):
                self._write_event("interruption", **meta, turn_id=self._turn_id)
            if self._is_output_processor(data):
                self._output_tts_context = {}
            if self._is_tts_processor(data):
                self._generated_tts_context = {}
                self._tts_input_owner = {}
            # Keep identities for late buffered chunks after an interruption.
        elif isinstance(frame, FunctionCallsStartedFrame):
            if self._mark_frame_stage(_canonical_frame_id(frame), "tool_owners"):
                for call in frame.function_calls:
                    owner = self._llm_owner or self._unknown_owner(f"tool:{call.tool_call_id}")
                    self._remember(self._tool_owners, call.tool_call_id, owner)
        elif isinstance(frame, FunctionCallInProgressFrame):
            if self._mark_frame_stage(_canonical_frame_id(frame), "tool_started"):
                owner = (
                    self._tool_owners.get(frame.tool_call_id) or self._llm_owner
                    or self._unknown_owner(f"tool:{frame.tool_call_id}")
                )
                self._remember(self._tool_owners, frame.tool_call_id, owner)
                self._write_event(
                    "tool_started", **meta, **owner,
                    function_name=frame.function_name, tool_call_id=frame.tool_call_id,
                    cancel_on_interruption=frame.cancel_on_interruption,
                )
        elif isinstance(frame, (FunctionCallResultFrame, FunctionCallCancelFrame)):
            event = (
                "tool_finished" if isinstance(frame, FunctionCallResultFrame) else "tool_cancelled"
            )
            if self._mark_frame_stage(_canonical_frame_id(frame), event):
                owner = self._tool_owners.get(frame.tool_call_id) or self._unknown_owner(
                    f"tool:{frame.tool_call_id}"
                )
                is_final = (
                    getattr(frame.properties, "is_final", True)
                    if isinstance(frame, FunctionCallResultFrame) else True
                )
                self._write_event(
                    event, **meta, **owner, function_name=frame.function_name,
                    tool_call_id=frame.tool_call_id, is_final=is_final,
                )
        elif isinstance(frame, (TTSAudioRawFrame, OutputAudioRawFrame)):
            stage = self._audio_stage(data)
            if stage is None:
                return
            if not self._mark_frame_stage(frame.id, f"audio_{stage}"):
                return
            self._record_audio_stage(stage, frame, meta, _audio_metadata(frame))
        elif isinstance(frame, BotStartedSpeakingFrame):
            if self._mark_frame_stage(_canonical_frame_id(frame), "bot_started_speaking"):
                self._write_event(
                    "bot_started_speaking", **meta, **self._last_output_owner,
                    generated=True, played=False,
                )
        elif isinstance(frame, BotStoppedSpeakingFrame):
            if self._mark_frame_stage(_canonical_frame_id(frame), "bot_stopped_speaking"):
                self._write_event(
                    "bot_stopped_speaking", **meta, **self._last_output_owner,
                    generated=True, played=False, final_response_boundary=False,
                )
        elif isinstance(frame, ErrorFrame):
            if not self._mark_frame_stage(frame.id, "pipeline_error"):
                return
            self._write_event(
                "pipeline_error",
                **meta,
                error=_sanitize_error(frame.error),
                fatal=frame.fatal,
                processor=_processor_name(frame.processor) if frame.processor else None,
            )
        elif isinstance(frame, CancelFrame):
            if self._mark_frame_stage(frame.id, "pipeline_cancel"):
                self._write_event("pipeline_cancel", **meta, reason=_sanitize_error(frame.reason))
        elif isinstance(frame, EndFrame):
            if self._mark_frame_stage(frame.id, "pipeline_end"):
                self._write_event("pipeline_end", **meta, reason=_sanitize_error(frame.reason))

    def write_lifecycle(self, event: str, **fields: Any) -> None:
        if event == "greeting_queued":
            owner = self._new_owner("greeting", media_source="prerecorded")
            context_id = str(fields.get("context_id") or f"greeting-{self._call_sid}")
            self._remember(self._context_owners, context_id, owner)
            fields = {**owner, **fields, "context_id": context_id}
        self._write_event(event, **fields)

    def record_transport_span(self, span: SpanEvidence, *, context_id: str) -> None:
        owner = self._context_epoch_owners.get((context_id, int(span.epoch)))
        self._write_event(
            "transport_span", speech_id=owner.get("speech_id") if owner else None,
            turn_id=owner.get("turn_id") if owner else None,
            response_id=owner.get("response_id") if owner else None,
            correlation=None if owner else "unattributed",
            context_id=context_id,
            output_epoch=int(span.epoch), span_id=int(span.span_id),
            sample_start=int(span.samples.start), sample_end=int(span.samples.end),
            span_kind=span.kind.value, evidence_state=span.state.value,
            sent=span.state in {EvidenceState.SENT, EvidenceState.PROVIDER_ACKNOWLEDGED},
            played=False,
        )

    def close(self, reason: str = "closed") -> None:
        if self._closed:
            return
        for context_id, requests in list(self._pending_tts_requests.items()):
            for timing in requests:
                parent_id = timing["causal_frame_id"]
                owner = self._frame_owners.get(parent_id) or self._unknown_owner(
                    f"context:{context_id}"
                )
                self._write_event("tts_request", **owner, context_id=context_id, **timing)
        self._pending_tts_requests.clear()
        self._write_audio_summaries()
        self._write_event("call_events_closed", reason=reason)
        self._closed = True

    def _write_turn_marker(self, event: str, *, marker: str, **fields: Any) -> None:
        response_id = int(fields.pop("response_id", self._llm_response_id))
        turn_id = int(fields.pop("turn_id", self._turn_id))
        key = (turn_id, str(fields.get("speech_id", response_id)), marker)
        if key in self._turn_markers:
            return
        self._remember(self._turn_markers, key, None)
        self._write_event(
            event,
            turn_id=turn_id,
            response_id=response_id,
            marker=marker,
            **fields,
        )

    def _remember(self, mapping: OrderedDict, key: Any, value: Any) -> None:
        mapping[key] = value
        mapping.move_to_end(key)
        while len(mapping) > self._max_entries:
            mapping.popitem(last=False)

    def _bind_context_owner(self, context_id: str, owner: dict[str, Any]) -> None:
        self._remember(self._context_owners, context_id, owner)
        epoch = owner.get("output_epoch")
        if type(epoch) is int:
            self._remember(self._context_epoch_owners, (context_id, epoch), owner)

    def _new_owner(self, kind: str, **fields: Any) -> dict[str, Any]:
        self._speech_counts[kind] = self._speech_counts.get(kind, 0) + 1
        return {
            "speech_id": f"{kind}-{self._speech_counts[kind]}",
            "turn_id": self._turn_id,
            "response_id": 0,
            "media_source": kind,
            **fields,
        }

    def _unknown_owner(self, key: str) -> dict[str, Any]:
        if key not in self._unknown_owners:
            self._remember(
                self._unknown_owners, key,
                self._new_owner("unknown", correlation="unattributed"),
            )
        return self._unknown_owners[key]

    def _start_llm(self, frame: LLMFullResponseStartFrame, meta: dict[str, Any]) -> None:
        if frame.id in self._frame_owners:
            return
        if not self._mark_frame_stage(frame.id, "llm_response_started"):
            return
        self._llm_response_id += 1
        self._awaiting_llm_first_content = True
        self._llm_owner = {
            "speech_id": f"llm-{self._llm_response_id}",
            "turn_id": self._turn_id,
            "response_id": self._llm_response_id,
            "media_source": "llm",
        }
        self._remember(self._frame_owners, frame.id, self._llm_owner)
        self._write_turn_marker(
            "llm_response_started", marker="llm_response_started",
            **meta, **self._llm_owner, skip_tts=frame.skip_tts,
        )
        self._flush_tts_requests(frame.id, self._llm_owner)

    def _speak_request(self, frame: Frame, meta: dict[str, Any]) -> dict[str, Any]:
        if frame.id in self._frame_owners:
            return self._frame_owners[frame.id]
        owner = self._new_owner("speak", **_media_metadata(frame))
        self._remember(self._frame_owners, frame.id, owner)
        self._write_event(
            "tts_speak_requested", **meta, **owner,
            text=getattr(frame, "text", ""), generated=True, sent=False, played=False,
        )
        self._flush_tts_requests(frame.id, owner)
        return owner

    def _record_empty_response_recovery(
        self, frame: TextFrame, meta: dict[str, Any]
    ) -> dict[str, Any]:
        if frame.id in self._frame_owners:
            return self._frame_owners[frame.id]
        owner = self._new_owner("empty_response_recovery", **_media_metadata(frame))
        self._remember(self._frame_owners, frame.id, owner)
        self._write_event(
            "tts_speak_requested", **meta, **owner,
            text=getattr(frame, "text", ""), generated=True, sent=False, played=False,
        )
        self._flush_tts_requests(frame.id, owner)
        return owner

    def _flush_tts_requests(self, parent_id: int, owner: dict[str, Any]) -> None:
        if not owner:
            return
        for context_id, requests in list(self._pending_tts_requests.items()):
            matching = [row for row in requests if row["causal_frame_id"] == parent_id]
            if not matching:
                continue
            origin = self._frame_provenance.get(parent_id, {})
            self._bind_context_owner(context_id, {**owner, **origin})
            remaining = [row for row in requests if row["causal_frame_id"] != parent_id]
            if remaining:
                self._pending_tts_requests[context_id] = remaining
            else:
                self._pending_tts_requests.pop(context_id)
            for timing in matching:
                self._write_event("tts_request", **owner, context_id=context_id, **timing)

    def _frame_metadata(self, data: FramePushed | FrameProcessed) -> dict[str, Any]:
        observed = time.monotonic_ns()
        processor = data.source if isinstance(data, FramePushed) else data.processor
        meta = {
            "frame_id": data.frame.id,
            "frame_type": type(data.frame).__name__,
            "source": _processor_name(processor),
            "direction": getattr(data.direction, "name", str(data.direction)),
            "pipecat_ts": data.timestamp,
            "monotonic_ns": observed,
            "clock_source": "observed_callback",
        }
        if isinstance(data, FramePushed):
            meta["destination"] = _processor_name(data.destination)
        try:
            clock = processor.get_clock()
            if isinstance(clock, SystemClock) and data.timestamp > 0:
                clock_key = id(clock)
                if clock_key not in self._clock_offsets:
                    before = time.monotonic_ns()
                    elapsed = clock.get_time()
                    after = time.monotonic_ns()
                    if elapsed <= 0:
                        return meta
                    self._remember(self._clock_offsets, clock_key, (before + after) // 2 - elapsed)
                meta.update(
                    monotonic_ns=self._clock_offsets[clock_key] + data.timestamp,
                    observed_monotonic_ns=observed,
                    clock_source="pipecat_frame_timestamp",
                )
        except (AttributeError, RuntimeError):
            pass
        except Exception:
            # get_clock raises a generic Exception before processor setup.
            pass
        return meta

    def _reset_file(self) -> None:
        try:
            self._jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            self._jsonl_path.write_text("", encoding="utf-8")
        except Exception as exc:
            logger.warning("Failed to reset call event log: %s", exc)

    def _mark_frame_stage(self, frame_id: int, stage: str) -> bool:
        key = (frame_id, stage)
        if key in self._frame_stage_keys:
            return False
        self._frame_stage_keys.add(key)
        self._frame_stage_history.append(key)
        if len(self._frame_stage_keys) > len(self._frame_stage_history):
            self._frame_stage_keys = set(self._frame_stage_history)
        return True

    def _is_output_processor(self, data: FramePushed) -> bool:
        return (
            self._output_processor is not None
            and data.source is self._output_processor
            and getattr(data.direction, "name", str(data.direction)) == "DOWNSTREAM"
        )

    def _is_tts_processor(self, data: FramePushed) -> bool:
        return (
            self._tts_processor is not None
            and data.source is self._tts_processor
            and getattr(data.direction, "name", str(data.direction)) == "DOWNSTREAM"
        )

    def _audio_stage(self, data: FramePushed) -> str | None:
        if self._is_output_processor(data):
            return "sent"
        if self._is_tts_processor(data):
            return "generated"
        return None

    def _record_audio_stage(
        self,
        stage: str,
        frame: Frame,
        meta: dict[str, Any],
        audio: dict[str, Any],
    ) -> None:
        stats = self._audio_stats[stage]
        _update_audio_stats(stats, frame.id, audio)
        event = "audio_sent" if stage == "sent" else "audio_generated"
        non_silent_event = (
            "first_non_silent_audio_sent"
            if stage == "sent"
            else "first_non_silent_audio_generated"
        )
        context = self._audio_context(frame, stage)
        context_id = getattr(frame, "context_id", None) or context.get("context_id")
        if stage == "sent":
            self._last_output_owner = context
        payload = {
            **meta,
            **context,
            "generated": True,
            "sent": stage == "sent" and "output_epoch" not in context
            and context.get("speech_id") is not None,
            "played": False,
            "evidence_state": "local_output_observed" if stage == "sent" else "generated",
            "audio": audio,
            "context_id": context_id,
        }
        # Chunk telemetry is lightweight and live-only; the persisted stream
        # keeps milestones and summaries rather than one disk write per chunk.
        # Notify before first-audio milestones so their snapshot includes this chunk.
        if self._on_event is not None:
            self._write_event(f"audio_chunk_{stage}", _persist=False, **payload)
        self._write_turn_marker(event, marker=event, **payload)
        if audio["is_non_silent"]:
            self._write_turn_marker(non_silent_event, marker=non_silent_event, **payload)

    def _audio_context(self, frame: Frame, stage: str) -> dict[str, Any]:
        frame_context = _media_metadata(frame)
        active = self._output_tts_context if stage == "sent" else self._generated_tts_context
        context_id = getattr(frame, "context_id", None)
        origin_epoch = _provenance_metadata(frame).get("output_epoch")
        if context_id:
            owner = self._context_owners.get(context_id)
            if origin_epoch is not None:
                owner = self._context_epoch_owners.get((context_id, origin_epoch))
            elif owner is not None and "output_epoch" in owner:
                owner = None
            if owner is None and context_id not in self._context_owners:
                owner = self._unknown_owner(f"context:{context_id}")
                self._remember(self._context_owners, context_id, owner)
            elif owner is None:
                owner = {"speech_id": None, "correlation": "unattributed"}
        elif active:
            owner = active
            context_id = active.get("context_id")
            if "output_epoch" in owner and origin_epoch is None:
                owner = {"speech_id": None, "correlation": "unattributed"}
            elif origin_epoch is not None and owner.get("output_epoch") != origin_epoch:
                owner = {"speech_id": None, "correlation": "unattributed"}
        else:
            owner = self._unknown_owner(f"{stage}:no-context:{self._turn_id}")
        return {
            **owner,
            **frame_context,
            **_provenance_metadata(frame),
            "context_id": context_id,
        }

    def _write_audio_summaries(self) -> None:
        for stage, stats in self._audio_stats.items():
            if stats["chunks"] == 0:
                continue
            event = "audio_sent_summary" if stage == "sent" else "audio_generated_summary"
            self._write_event(event, stage=stage, audio=stats)

    def _write_event(self, event: str, *, _persist: bool = True, **fields: Any) -> None:
        if self._closed:
            return
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "monotonic_ns": time.monotonic_ns(),
            "event": event,
            "call_sid": self._call_sid,
            "trace_id": self._trace_id,
            "clock_source": "observed_callback",
            **fields,
        }
        payload = _sanitize_payload(payload)
        if _persist:
            try:
                self._jsonl_path.parent.mkdir(parents=True, exist_ok=True)
                with self._jsonl_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
            except Exception as exc:
                logger.warning("Failed to write call event: %s", exc)
        if self._on_event is not None:
            try:
                self._on_event(payload)
            except Exception as exc:
                logger.warning("Call event sink failed: %s", type(exc).__name__)


def default_call_events_path(call_sid: str, *, base_dir: str | Path = "logs/calls") -> Path:
    return Path(base_dir) / f"{safe_call_sid(call_sid)}.jsonl"


def safe_call_sid(call_sid: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(call_sid).strip())
    return value[:128] or "unknown-call"


def _is_empty_response_recovery_text(frame: Frame) -> bool:
    metadata = getattr(frame, "metadata", None)
    return (
        isinstance(metadata, dict)
        and metadata.get("source") == "empty_response_recovery"
        and metadata.get("kind") == "llm_empty_response"
    )


def _is_downstream(data: FramePushed | FrameProcessed) -> bool:
    return getattr(data.direction, "name", str(data.direction)) == "DOWNSTREAM"


def _canonical_frame_id(frame: Frame) -> int:
    sibling_id = getattr(frame, "broadcast_sibling_id", None)
    if isinstance(sibling_id, int):
        return min(int(frame.id), sibling_id)
    return int(frame.id)


def _processor_name(processor: Any) -> str:
    name = getattr(processor, "name", None)
    if callable(name):
        try:
            return str(name())
        except Exception:
            pass
    if isinstance(name, str):
        return name
    return type(processor).__name__


def _new_audio_stats() -> dict[str, Any]:
    return {
        "chunks": 0,
        "bytes": 0,
        "duration_ms_estimate": 0.0,
        "non_silent_chunks": 0,
        "first_frame_id": None,
        "last_frame_id": None,
    }


def _update_audio_stats(stats: dict[str, Any], frame_id: int, audio: dict[str, Any]) -> None:
    stats["chunks"] += 1
    stats["bytes"] += int(audio.get("bytes") or 0)
    stats["duration_ms_estimate"] += float(audio.get("duration_ms_estimate") or 0.0)
    if audio.get("is_non_silent"):
        stats["non_silent_chunks"] += 1
    if stats["first_frame_id"] is None:
        stats["first_frame_id"] = frame_id
    stats["last_frame_id"] = frame_id


def _audio_metadata(frame: Frame) -> dict[str, Any]:
    audio = getattr(frame, "audio", b"")
    sample_rate = getattr(frame, "sample_rate", None)
    num_channels = getattr(frame, "num_channels", None)
    byte_count = len(audio) if isinstance(audio, bytes) else None
    duration_ms = None
    if byte_count is not None and sample_rate and num_channels:
        duration_ms = (byte_count / 2 / sample_rate / num_channels) * 1000
    return {
        "bytes": byte_count,
        "sample_rate": sample_rate,
        "num_channels": num_channels,
        "duration_ms_estimate": duration_ms,
        "is_non_silent": _is_non_silent_audio(audio),
    }


def _is_non_silent_audio(audio: Any) -> bool:
    return isinstance(audio, bytes) and any(byte != 0 for byte in audio)


def _media_metadata(frame: Frame) -> dict[str, Any]:
    metadata = getattr(frame, "metadata", None)
    if not isinstance(metadata, dict):
        metadata = {}

    media_source = (
        metadata.get("source")
        or metadata.get("media_source")
        or getattr(frame, "audio_source", None)
        or getattr(frame, "media_source", None)
    )
    clip = metadata.get("clip") or metadata.get("clip_id") or getattr(frame, "clip", None)

    result: dict[str, Any] = {}
    if media_source:
        result["media_source"] = str(media_source)
    if clip:
        result["clip"] = str(clip)
    safe_metadata = {
        str(key): value
        for key, value in metadata.items()
        if key in {"source", "media_source", "clip", "clip_id", "kind"}
    }
    if safe_metadata:
        result["frame_metadata"] = safe_metadata
    return result


def _provenance_metadata(frame: Frame) -> dict[str, int | bool]:
    metadata = getattr(frame, "metadata", None)
    if not isinstance(metadata, dict):
        return {}
    integers = {
        "output_epoch", "tts_source_sample_start", "tts_source_sample_end",
        "tts_output_sample_start", "tts_output_sample_end", "tts_trim_removed_samples",
    }
    booleans = {"tts_alignment_available", "tts_origin_conflict"}
    return {
        key: value for key, value in metadata.items()
        if (key in integers and type(value) is int)
        or (key in booleans and type(value) is bool)
    }


_SECRET_PATTERN = re.compile(
    r"(?i)(authorization|api[_-]?key|token|secret|password)=([^\s&]+)"
)


def _sanitize_error(value: Any) -> str | None:
    if value is None:
        return None
    return _SECRET_PATTERN.sub(r"\1=<redacted>", str(value))[:2000]


_SENSITIVE_KEYS = {
    "api_key",
    "authorization",
    "headers",
    "password",
    "prompt",
    "raw_audio",
    "request",
    "response",
    "result",
    "secret",
    "system_prompt",
    "token",
    "tool_args",
    "tool_result",
}


def _sanitize_payload(value: Any) -> Any:
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            if _is_sensitive_key(key_str):
                sanitized[key_str] = "<redacted>"
            else:
                sanitized[key_str] = _sanitize_payload(item)
        return sanitized
    if isinstance(value, list):
        return [_sanitize_payload(item) for item in value]
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    return value


def _is_sensitive_key(key: str) -> bool:
    key_lower = key.lower()
    return key_lower in _SENSITIVE_KEYS or key_lower.endswith(("_token", "_secret", "_password"))

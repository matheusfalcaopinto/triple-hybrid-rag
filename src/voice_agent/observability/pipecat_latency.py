"""Pipecat latency observer with sanitized JSONL persistence."""

from __future__ import annotations

import json
import logging
import math
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from pipecat.frames.frames import (
    InterruptionFrame,
    MetricsFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import FramePushed
from pipecat.observers.user_bot_latency_observer import (
    LatencyBreakdown,
    UserBotLatencyObserver,
)

from .metrics import record

logger = logging.getLogger("voice_agent.observability.pipecat_latency")


class JsonlUserBotLatencyObserver(UserBotLatencyObserver):
    """Persist per-call latency events without transcript contents."""

    def __init__(
        self,
        *,
        call_sid: str,
        trace_id: str,
        jsonl_path: Optional[str],
        on_interruption: Optional[Callable[[], None]] = None,
        max_frames: int = 1000,
    ) -> None:
        super().__init__(max_frames=max_frames)
        self._call_sid = call_sid
        self._trace_id = trace_id
        self._jsonl_path = Path(jsonl_path) if jsonl_path else None
        self._on_interruption = on_interruption
        self._event_frames: set[int] = set()
        self._event_frame_history: deque[int] = deque(maxlen=max_frames)

        self.add_event_handler("on_latency_measured", self._record_latency)
        self.add_event_handler("on_first_bot_speech_latency", self._record_first_bot_speech)
        self.add_event_handler("on_latency_breakdown", self._record_breakdown)

    async def on_push_frame(self, data: FramePushed) -> None:
        await super().on_push_frame(data)

        frame = data.frame
        frame_meta = self._frame_meta(data)
        if self._already_recorded(frame.id):
            return

        if isinstance(frame, VADUserStartedSpeakingFrame):
            self._write_event(
                "vad_user_started_speaking",
                **frame_meta,
                start_secs=frame.start_secs,
            )
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            self._write_event(
                "vad_user_stopped_speaking",
                **frame_meta,
                stop_secs=frame.stop_secs,
            )
        elif isinstance(frame, UserStartedSpeakingFrame):
            self._write_event("user_started_speaking", **frame_meta)
        elif isinstance(frame, UserStoppedSpeakingFrame):
            self._write_event("user_stopped_speaking", **frame_meta)
        elif isinstance(frame, InterruptionFrame):
            self._handle_interruption_signal()
            self._write_event("interruption", **frame_meta)
        elif isinstance(frame, MetricsFrame):
            for metric in frame.data:
                self._write_event(
                    "pipecat_metric",
                    **frame_meta,
                    metric=self._metric_payload(metric),
                )

    def _record_latency(self, _observer: Any, latency_seconds: float) -> None:
        self._record_physical_latency("user_to_bot_latency", "turn_latency_ms", latency_seconds)

    def _record_first_bot_speech(self, _observer: Any, latency_seconds: float) -> None:
        self._record_physical_latency(
            "first_bot_speech_latency",
            "time_to_first_audio_ms",
            latency_seconds,
        )

    def _record_breakdown(self, _observer: Any, breakdown: LatencyBreakdown) -> None:
        self._write_event(
            "latency_breakdown",
            breakdown=self._sanitize_breakdown(breakdown),
            measurement_notes=[
                "physical_latency.valid only means the individual duration value is finite and "
                "non-negative; it does not prove chronological alignment.",
                "TextAggregationMetrics duration can restart for each text delta and must not be "
                "treated as total wait for the first spoken sentence.",
            ],
            chronological_events_generated=False,
            chronological_events_omitted_reason=(
                "Pipecat breakdown sub-metric start times may be reconstructed from metric "
                "values and are not a reliable physical playback chronology."
            ),
        )

    def _handle_interruption_signal(self) -> None:
        if self._on_interruption:
            self._on_interruption()

    def _record_physical_latency(
        self,
        event: str,
        metric_name: str,
        latency_seconds: float,
    ) -> None:
        validity = _physical_latency_validity(latency_seconds)
        latency_ms = latency_seconds * 1000 if validity["valid"] else None
        if latency_ms is not None:
            record(metric_name, latency_ms, trace_id=self._trace_id)
        self._write_event(
            event,
            latency_seconds=_json_number_or_none(latency_seconds),
            latency_ms=latency_ms,
            physical_latency=validity,
        )

    def _already_recorded(self, frame_id: int) -> bool:
        if frame_id in self._event_frames:
            return True
        self._event_frames.add(frame_id)
        self._event_frame_history.append(frame_id)
        if len(self._event_frames) > len(self._event_frame_history):
            self._event_frames = set(self._event_frame_history)
        return False

    def _frame_meta(self, data: FramePushed) -> dict[str, Any]:
        return {
            "frame_id": data.frame.id,
            "frame_type": type(data.frame).__name__,
            "source": _processor_name(data.source),
            "destination": _processor_name(data.destination),
            "direction": getattr(data.direction, "name", str(data.direction)),
            "pipecat_ts": data.timestamp,
        }

    def _metric_payload(self, metric: Any) -> dict[str, Any]:
        if hasattr(metric, "model_dump"):
            payload = metric.model_dump(mode="json")
        else:
            payload = dict(getattr(metric, "__dict__", {}))
        payload["metric_type"] = type(metric).__name__
        value = payload.get("value")
        if isinstance(value, (int, float)):
            numeric_value = float(value)
            payload["physical_latency"] = _physical_latency_validity(numeric_value)
            payload["value"] = _json_number_or_none(numeric_value)
            if payload["metric_type"] == "TextAggregationMetricsData":
                payload["metric_note"] = "text_aggregation_restarts_each_delta"
        sanitized = _sanitize_payload(payload)
        return sanitized if isinstance(sanitized, dict) else {}

    def _sanitize_breakdown(self, breakdown: LatencyBreakdown) -> dict[str, Any]:
        payload = breakdown.model_dump(mode="json")
        for item in payload.get("ttfb", []):
            duration = item.get("duration_secs")
            if isinstance(duration, (int, float)):
                item["physical_latency"] = _physical_latency_validity(float(duration))
        text_aggregation = payload.get("text_aggregation")
        if isinstance(text_aggregation, dict):
            duration = text_aggregation.get("duration_secs")
            if isinstance(duration, (int, float)):
                text_aggregation["physical_latency"] = _physical_latency_validity(float(duration))
                text_aggregation["duration_secs"] = _json_number_or_none(float(duration))
                text_aggregation["metric_note"] = "text_aggregation_restarts_each_delta"
        for item in payload.get("function_calls", []):
            duration = item.get("duration_secs")
            if isinstance(duration, (int, float)):
                item["physical_latency"] = _physical_latency_validity(float(duration))
        sanitized = _sanitize_payload(payload)
        return sanitized if isinstance(sanitized, dict) else {}

    def _write_event(self, event: str, **fields: Any) -> None:
        if not self._jsonl_path:
            return

        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "monotonic_ns": time.monotonic_ns(),
            "event": event,
            "call_sid": self._call_sid,
            "trace_id": self._trace_id,
            **fields,
        }

        try:
            self._jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            with self._jsonl_path.open("a", encoding="utf-8") as f:
                event_json = json.dumps(
                    _sanitize_payload(payload),
                    ensure_ascii=False,
                    allow_nan=False,
                )
                f.write(event_json + "\n")
        except Exception as exc:
            logger.warning("Failed to write Pipecat latency event: %s", exc)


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


def _physical_latency_validity(value: float) -> dict[str, Any]:
    if not math.isfinite(value):
        return {
            "valid": False,
            "invalid_reason": "non_finite_value",
            "raw_invalid_value": _invalid_float_label(value),
        }
    if value < 0:
        return {"valid": False, "invalid_reason": "negative_value"}
    return {"valid": True}


def _json_number_or_none(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _invalid_float_label(value: float) -> str:
    if math.isnan(value):
        return "nan"
    return "inf" if value > 0 else "-inf"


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
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _is_sensitive_key(key: str) -> bool:
    key_lower = key.lower()
    return key_lower in _SENSITIVE_KEYS or key_lower.endswith(("_token", "_secret", "_password"))

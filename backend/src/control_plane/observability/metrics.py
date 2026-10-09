"""Small Prometheus exporter for the control-plane.

The project does not currently carry prometheus-client as a backend dependency,
so this module keeps a narrow in-process registry with bounded label values.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from math import inf
from threading import Lock

_EVENT_TYPES = {
    "call.created",
    "call.ringing",
    "call.in_progress",
    "call.answered",
    "call.ended",
    "call.failed",
    "amd.classified",
    "transcript.segment",
    "tool.started",
    "tool.completed",
    "recording.available",
    "runtime.error",
}

_COMMANDS = {"start_outbound_call", "readiness"}
_OUTCOMES = {"accepted", "duplicate", "conflict", "retry", "error", "unavailable"}
_STATUSES = {"accepted", "duplicate", "conflict"}
_CHANNELS = {"calls", "dashboard", "agents", "all", "unknown"}
_POST_CALL_MODES = {"disabled", "fake", "openai"}
_POST_CALL_OUTCOMES = {"available", "disabled", "failed", "retry"}
_SIMULATION_OPERATIONS = {"create", "turn", "voice"}
_SIMULATION_EVENTS = {
    "reserved",
    "replay",
    "readback",
    "succeeded",
    "failed",
    "uncertain",
    "stale_finalization",
}
_LAG_BUCKETS = (0.1, 0.5, 1.0, 2.5, 5.0, 15.0, 60.0, 300.0, inf)


def bounded_event_type(event_type: str) -> str:
    return event_type if event_type in _EVENT_TYPES else "other"


def bounded_channel(channel: str) -> str:
    return channel if channel in _CHANNELS else "unknown"


def _bounded(value: str, allowed: set[str], fallback: str) -> str:
    return value if value in allowed else fallback


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


@dataclass
class ControlPlaneMetrics:
    """Thread-safe metric registry with Prometheus text rendering."""

    _counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = field(
        default_factory=lambda: defaultdict(float)
    )
    _gauges: dict[tuple[str, tuple[tuple[str, str], ...]], float] = field(
        default_factory=dict
    )
    _histograms: dict[tuple[str, tuple[tuple[str, str], ...]], list[float]] = field(
        default_factory=lambda: defaultdict(lambda: [0.0 for _ in _LAG_BUCKETS])
    )
    _histogram_sums: dict[tuple[str, tuple[tuple[str, str], ...]], float] = field(
        default_factory=lambda: defaultdict(float)
    )
    _lock: Lock = field(default_factory=Lock)

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()
            self._gauges.clear()
            self._histograms.clear()
            self._histogram_sums.clear()

    def record_call_engine_command(self, command: str, outcome: str) -> None:
        labels = {
            "command": _bounded(command, _COMMANDS, "other"),
            "outcome": _bounded(outcome, _OUTCOMES, "error"),
        }
        self._inc("control_plane_call_engine_command_requests_total", labels)

    def record_call_engine_retry(self, command: str, reason: str) -> None:
        labels = {
            "command": _bounded(command, _COMMANDS, "other"),
            "reason": reason if reason in {"timeout", "request_error", "retryable_status"} else "other",
        }
        self._inc("control_plane_call_engine_command_retries_total", labels)

    def record_ingest_event(self, event_type: str, status: str, lag_seconds: float | None) -> None:
        labels = {
            "event_type": bounded_event_type(event_type),
            "status": _bounded(status, _STATUSES, "conflict"),
        }
        self._inc("control_plane_ingest_events_total", labels)
        if lag_seconds is not None and lag_seconds >= 0:
            self._observe("control_plane_ingest_lag_seconds", {"event_type": labels["event_type"]}, lag_seconds)

    def record_post_call_job(
        self,
        *,
        mode: str,
        outcome: str,
        lag_seconds: float | None = None,
    ) -> None:
        labels = {
            "mode": _bounded(mode, _POST_CALL_MODES, "disabled"),
            "outcome": _bounded(outcome, _POST_CALL_OUTCOMES, "failed"),
        }
        self._inc("control_plane_post_call_jobs_total", labels)
        if lag_seconds is not None and lag_seconds >= 0 and labels["outcome"] != "retry":
            self._observe(
                "control_plane_post_call_lag_seconds",
                {"outcome": labels["outcome"]},
                lag_seconds,
            )

    def record_simulation_operation(self, operation: str, event: str) -> None:
        labels = {
            "operation": _bounded(operation, _SIMULATION_OPERATIONS, "turn"),
            "event": _bounded(event, _SIMULATION_EVENTS, "failed"),
        }
        self._inc("control_plane_simulation_operations_total", labels)

    def set_sse_subscribers(self, channel: str, count: int) -> None:
        self._gauge(
            "control_plane_sse_subscribers",
            {"channel": bounded_channel(channel)},
            max(count, 0),
        )

    def record_sse_drop(self, channel: str) -> None:
        self._inc("control_plane_sse_dropped_events_total", {"channel": bounded_channel(channel)})

    def render_prometheus(self) -> str:
        with self._lock:
            counters = dict(self._counters)
            gauges = dict(self._gauges)
            histograms = {key: list(value) for key, value in self._histograms.items()}
            histogram_sums = dict(self._histogram_sums)

        lines = [
            "# HELP control_plane_call_engine_command_requests_total Call-engine command requests by bounded command and outcome.",
            "# TYPE control_plane_call_engine_command_requests_total counter",
        ]
        lines.extend(_render_samples(counters, "control_plane_call_engine_command_requests_total"))
        lines.extend(
            [
                "# HELP control_plane_call_engine_command_retries_total Call-engine command retry attempts by bounded reason.",
                "# TYPE control_plane_call_engine_command_retries_total counter",
            ]
        )
        lines.extend(_render_samples(counters, "control_plane_call_engine_command_retries_total"))
        lines.extend(
            [
                "# HELP control_plane_ingest_events_total Call-engine events ingested by bounded event type and status.",
                "# TYPE control_plane_ingest_events_total counter",
            ]
        )
        lines.extend(_render_samples(counters, "control_plane_ingest_events_total"))
        lines.extend(
            [
                "# HELP control_plane_post_call_jobs_total Durable post-call job outcomes by bounded mode.",
                "# TYPE control_plane_post_call_jobs_total counter",
            ]
        )
        lines.extend(_render_samples(counters, "control_plane_post_call_jobs_total"))
        lines.extend(
            [
                "# HELP control_plane_sse_dropped_events_total SSE events dropped due to slow consumers.",
                "# TYPE control_plane_sse_dropped_events_total counter",
            ]
        )
        lines.extend(_render_samples(counters, "control_plane_sse_dropped_events_total"))
        lines.extend(
            [
                "# HELP control_plane_simulation_operations_total Durable simulator operation events by bounded operation and event.",
                "# TYPE control_plane_simulation_operations_total counter",
            ]
        )
        lines.extend(_render_samples(counters, "control_plane_simulation_operations_total"))
        lines.extend(
            [
                "# HELP control_plane_sse_subscribers Active SSE subscribers by bounded channel.",
                "# TYPE control_plane_sse_subscribers gauge",
            ]
        )
        lines.extend(_render_samples(gauges, "control_plane_sse_subscribers"))
        lines.extend(
            [
                "# HELP control_plane_ingest_lag_seconds Seconds between engine occurrence and control-plane ingest.",
                "# TYPE control_plane_ingest_lag_seconds histogram",
            ]
        )
        lines.extend(_render_histograms(histograms, histogram_sums, "control_plane_ingest_lag_seconds"))
        lines.extend(
            [
                "# HELP control_plane_post_call_lag_seconds Seconds between terminal call timestamp and post-call processing.",
                "# TYPE control_plane_post_call_lag_seconds histogram",
            ]
        )
        lines.extend(_render_histograms(histograms, histogram_sums, "control_plane_post_call_lag_seconds"))
        return "\n".join(lines).rstrip() + "\n"

    def _inc(self, name: str, labels: dict[str, str], amount: float = 1.0) -> None:
        with self._lock:
            self._counters[(name, _label_tuple(labels))] += amount

    def _gauge(self, name: str, labels: dict[str, str], value: float) -> None:
        with self._lock:
            self._gauges[(name, _label_tuple(labels))] = value

    def _observe(self, name: str, labels: dict[str, str], value: float) -> None:
        with self._lock:
            labels_key = _label_tuple(labels)
            self._histogram_sums[(name, labels_key)] += value
            buckets = self._histograms[(name, _label_tuple(labels))]
            for index, bucket in enumerate(_LAG_BUCKETS):
                if value <= bucket:
                    buckets[index] += 1


def _label_tuple(labels: dict[str, str]) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((str(key), str(value)) for key, value in labels.items()))


def _render_samples(
    samples: dict[tuple[str, tuple[tuple[str, str], ...]], float],
    metric_name: str,
) -> Iterable[str]:
    for (name, labels), value in sorted(samples.items()):
        if name != metric_name:
            continue
        yield f"{name}{_render_labels(labels)} {value:g}"


def _render_histograms(
    histograms: dict[tuple[str, tuple[tuple[str, str], ...]], list[float]],
    histogram_sums: dict[tuple[str, tuple[tuple[str, str], ...]], float],
    metric_name: str,
) -> Iterable[str]:
    for (name, labels), bucket_counts in sorted(histograms.items()):
        if name != metric_name:
            continue
        total = bucket_counts[-1] if bucket_counts else 0.0
        for bucket, count in zip(_LAG_BUCKETS, bucket_counts, strict=True):
            bucket_label = "+Inf" if bucket == inf else f"{bucket:g}"
            yield f'{name}_bucket{_render_labels((*labels, ("le", bucket_label)))} {count:g}'
        yield f"{name}_sum{_render_labels(labels)} {histogram_sums.get((name, labels), 0.0):g}"
        yield f"{name}_count{_render_labels(labels)} {total:g}"


def _render_labels(labels: tuple[tuple[str, str], ...]) -> str:
    if not labels:
        return ""
    body = ",".join(f'{key}="{_escape(value)}"' for key, value in labels)
    return "{" + body + "}"


metrics = ControlPlaneMetrics()

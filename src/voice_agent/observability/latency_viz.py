from __future__ import annotations

import logging
import math
import os
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("voice_agent_v4.latency")

_BAR_WIDTH = 35


def _now_ms() -> float:
    return time.perf_counter() * 1000.0


@dataclass
class TurnTiming:
    call_sid: str
    turn_id: int
    start_ms: float = field(default_factory=_now_ms)

    vad_to_stt_ms: Optional[float] = None
    stt_to_llm_ms: Optional[float] = None
    llm_streaming_ms: Optional[float] = None
    llm_to_tts_ms: Optional[float] = None
    tts_first_chunk_ms: Optional[float] = None

    stt_final_ts: Optional[float] = None
    first_token_ts: Optional[float] = None
    llm_done_ts: Optional[float] = None
    tts_start_ts: Optional[float] = None
    tts_first_chunk_ts: Optional[float] = None

    def stages(self) -> List[Tuple[str, float]]:
        entries: List[Tuple[str, Optional[float]]] = [
            ("User Speech → STT", self.vad_to_stt_ms),
            ("STT Final → First Token", self.stt_to_llm_ms),
            ("LLM Streaming", self.llm_streaming_ms),
            ("LLM → TTS Start", self.llm_to_tts_ms),
            ("TTS First Chunk", self.tts_first_chunk_ms),
        ]
        return [(label, value) for label, value in entries if value is not None and value >= 0]


class LatencyVisualizer:
    def __init__(self) -> None:
        self.enabled = os.getenv("ENABLE_LATENCY_VIZ", "false").lower() == "true"
        self._turns: Dict[str, TurnTiming] = {}

    def _key(self, call_sid: str, turn_id: int) -> str:
        return f"{call_sid}_{turn_id}"

    def on_turn_begin(self, call_sid: str, turn_id: int) -> None:
        if not self.enabled:
            return
        self._turns[self._key(call_sid, turn_id)] = TurnTiming(call_sid=call_sid, turn_id=turn_id)

    def on_stt_final(self, call_sid: str, turn_id: int) -> None:
        if not self.enabled:
            return
        key = self._key(call_sid, turn_id)
        timing = self._turns.get(key)
        if not timing:
            return
        timing.stt_final_ts = _now_ms()
        timing.vad_to_stt_ms = timing.stt_final_ts - timing.start_ms

    def on_first_token(self, call_sid: str, turn_id: int) -> None:
        if not self.enabled:
            return
        key = self._key(call_sid, turn_id)
        timing = self._turns.get(key)
        if not timing:
            return
        timing.first_token_ts = _now_ms()
        if timing.stt_final_ts is not None:
            timing.stt_to_llm_ms = timing.first_token_ts - timing.stt_final_ts

    def on_llm_done(self, call_sid: str, turn_id: int) -> None:
        if not self.enabled:
            return
        key = self._key(call_sid, turn_id)
        timing = self._turns.get(key)
        if not timing:
            return
        timing.llm_done_ts = _now_ms()
        if timing.first_token_ts is not None:
            timing.llm_streaming_ms = timing.llm_done_ts - timing.first_token_ts

    def on_tts_start(self, call_sid: str, turn_id: int) -> None:
        if not self.enabled:
            return
        key = self._key(call_sid, turn_id)
        timing = self._turns.get(key)
        if not timing:
            return
        timing.tts_start_ts = _now_ms()
        if timing.llm_done_ts is not None:
            timing.llm_to_tts_ms = timing.tts_start_ts - timing.llm_done_ts

    def on_tts_first_chunk(self, call_sid: str, turn_id: int) -> None:
        if not self.enabled:
            return
        key = self._key(call_sid, turn_id)
        timing = self._turns.get(key)
        if not timing:
            return
        timing.tts_first_chunk_ts = _now_ms()
        if timing.tts_start_ts is not None:
            timing.tts_first_chunk_ms = timing.tts_first_chunk_ts - timing.tts_start_ts
        self._finalize(key)

    def complete_without_tts(self, call_sid: str, turn_id: int) -> None:
        if not self.enabled:
            return
        key = self._key(call_sid, turn_id)
        if key in self._turns:
            self._finalize(key)

    def abandon_turn(self, call_sid: str, turn_id: int) -> None:
        if not self.enabled:
            return
        self._turns.pop(self._key(call_sid, turn_id), None)

    def _finalize(self, key: str) -> None:
        timing = self._turns.pop(key, None)
        if not timing:
            return
        stages = timing.stages()
        if not stages:
            return
        total = sum(value for _, value in stages)
        if total <= 0:
            return

        logger.info("=" * 70)
        logger.info("📊 TURN LATENCY SUMMARY – call=%s turn=%s", timing.call_sid, timing.turn_id)
        logger.info("=" * 70)
        for label, value in stages:
            percentage = (value / total * 100) if total else 0.0
            bar_length = int(round((percentage / 100) * _BAR_WIDTH))
            bar = ("█" * bar_length).ljust(_BAR_WIDTH, "░")
            logger.info("%-30s %8.2fms (%5.1f%%) |%s|", label, value, percentage, bar)
        logger.info("-" * 70)
        logger.info("%-30s %8.2fms (100.0%%)", "TOTAL", total)
        logger.info("=" * 70)


LATENCY_VIZ = LatencyVisualizer()


def on_turn_begin(call_sid: str, turn_id: int) -> None:
    LATENCY_VIZ.on_turn_begin(call_sid, turn_id)


def on_stt_final(call_sid: str, turn_id: int) -> None:
    LATENCY_VIZ.on_stt_final(call_sid, turn_id)


def on_first_token(call_sid: str, turn_id: int) -> None:
    LATENCY_VIZ.on_first_token(call_sid, turn_id)


def on_llm_done(call_sid: str, turn_id: int) -> None:
    LATENCY_VIZ.on_llm_done(call_sid, turn_id)


def on_tts_start(call_sid: str, turn_id: int) -> None:
    LATENCY_VIZ.on_tts_start(call_sid, turn_id)


def on_tts_first_chunk(call_sid: str, turn_id: int) -> None:
    LATENCY_VIZ.on_tts_first_chunk(call_sid, turn_id)


def on_turn_complete(call_sid: str, turn_id: int) -> None:
    LATENCY_VIZ.complete_without_tts(call_sid, turn_id)


# The actor hooks above remain for legacy trace callers. The active Pipecat runtime
# consumes timestamped events instead: streaming stages overlap and cannot be summed.
_response_logger = logging.getLogger("voice_agent.latency")
_TURN_MARKERS = {
    "vad_user_stopped": "VAD detectou fim da fala",
    "user_transcription_final": "Transcrição final recebida",
    "user_turn_stopped": "Turno liberado para resposta",
}
_RESPONSE_MARKERS = {
    "llm_response_started": "Início desta rodada LLM",
    "llm_first_content": "Primeiro conteúdo LLM",
    "tts_request": "Pedido TTS observado",
    "first_non_silent_audio_generated": "Primeiro PCM não zerado gerado",
    "first_non_silent_audio_sent": "Primeiro PCM não zerado enviado",
}
_START_EVENTS = {"llm_response_started", "tts_speak_requested", "greeting_queued"}


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _safe_label(value: Any, limit: int = 80) -> str:
    return "".join(c for c in str(value) if c.isprintable())[:limit]


@dataclass
class _ResponseTrace:
    speech_id: str
    turn_id: int
    response_id: int
    origin: str
    start_ns: int
    anchor_ns: int
    anchor_label: str
    markers: dict[str, int] = field(default_factory=dict)
    input_markers: dict[str, int] = field(default_factory=dict)
    tools: set[str] = field(default_factory=set)
    details_truncated: bool = False
    llm_finished: bool = False
    output_finished: bool = False
    first_reported: bool = False
    legacy_correlation: bool = False
    clock_sources: set[str] = field(default_factory=set)
    chunks: int = 0
    audio_ms: float = 0.0
    non_silent_chunks: int = 0
    last_sent_ns: int | None = None
    last_chunk_ms: float | None = None
    max_gap_ms: float = 0.0
    chunk_events_seen: bool = False
    audio_duration_known: bool = True
    audio_gaps_known: bool = True


class ResponseLatencyVisualizer:
    """Render per-response wall-clock latency without adding overlapping spans.

    ``enabled`` controls console output only. Reports can still be persisted or
    replayed through ``on_report``. No transcript, tool arguments, or result body
    is retained. The endpoint is local transport handoff, never handset playback.
    """

    def __init__(
        self,
        *,
        call_sid: str,
        enabled: bool = True,
        on_report: Callable[[dict[str, Any]], None] | None = None,
        max_responses: int = 64,
    ) -> None:
        self.call_sid = str(call_sid)
        self.enabled = enabled
        self.on_report = on_report
        self._limit = max(1, max_responses)
        self._responses: OrderedDict[str, _ResponseTrace] = OrderedDict()
        self._turns: OrderedDict[int, dict[str, Any]] = OrderedDict()
        self._finished: deque[str] = deque(maxlen=self._limit * 4)
        self._last_ns = 0
        self._closed = False

    def on_event(self, event: dict[str, Any]) -> None:
        name = event.get("event", "")
        if self._closed or name == "response_latency":
            return
        ns = event.get("monotonic_ns")
        if not isinstance(ns, int) or isinstance(ns, bool) or ns < 0:
            return
        if event.get("call_sid", self.call_sid) != self.call_sid:
            return
        self._last_ns = max(self._last_ns, ns)
        turn_id = event.get("turn_id", 0)
        if not isinstance(turn_id, int):
            turn_id = 0
        turn = self._turn(turn_id)
        if name in _TURN_MARKERS:
            turn["markers"][name] = ns
            if name == "vad_user_stopped":
                stop_secs = _finite_number(event.get("stop_secs"))
                if stop_secs is not None and stop_secs >= 0:
                    turn["anchor_ns"] = max(0, ns - int(stop_secs * 1_000_000_000))
            return
        if name == "interruption":
            for pending in list(self._responses.values()):
                self._finish_response(pending, "interrupted", ns)
            return
        if name in {"call_events_closed", "pipeline_cancel"}:
            self.finish("cancelled" if name == "pipeline_cancel" else "call_closed")
            return
        if name == "pipeline_error" and event.get("fatal"):
            self.finish("error")
            return
        if name not in (
            _START_EVENTS | set(_RESPONSE_MARKERS) | {
                "llm_response_finished", "llm_response_output_finished",
                "tool_started", "tool_finished", "tool_cancelled",
                "audio_chunk_sent", "audio_chunk_generated", "audio_sent",
                "tts_output_finished", "tts_started_output", "tts_generation_finished",
            }
        ):
            return
        speech_id = event.get("speech_id")
        legacy = not speech_id
        if not speech_id:
            # Old recordings cannot prove response ownership across queued audio.
            rid = event.get("response_id", 0)
            speech_id = f"llm-{rid}" if rid else f"legacy-{turn_id}"
        speech_id = str(speech_id)
        if speech_id in self._finished:
            return
        response = self._responses.get(speech_id)
        if response is None:
            response = self._start(event, speech_id, turn_id, ns, legacy)
        clock_source = event.get("clock_source")
        if clock_source:
            response.clock_sources.add(str(clock_source))
        if name in _RESPONSE_MARKERS:
            response.markers.setdefault(name, ns)
        if name == "llm_response_started":
            self._add_span(turn, speech_id, {
                "kind": "llm", "name": f"LLM {response.response_id}",
                "speech_id": speech_id,
                "start_ns": ns, "end_ns": None, "status": "running",
            })
        elif name == "llm_response_finished":
            response.llm_finished = True
            self._end_span(turn, speech_id, ns, "finished")
            if "llm_first_content" not in response.markers:
                response.output_finished = True
        elif name == "llm_response_output_finished":
            response.output_finished = True
        elif name in {"tool_started", "tool_finished", "tool_cancelled"}:
            tool_id = str(event.get("tool_call_id") or "unknown")
            key = f"tool:{tool_id}"
            if name == "tool_started":
                if len(response.tools) < 128:
                    response.tools.add(key)
                else:
                    response.details_truncated = True
                self._add_span(turn, key, {
                    "kind": "tool", "name": _safe_label(event.get("function_name", "tool")),
                    "speech_id": speech_id,
                    "start_ns": ns, "end_ns": None, "status": "running",
                })
            elif name == "tool_cancelled" or event.get("is_final", True):
                response.tools.discard(key)
                self._end_span(turn, key, ns, "cancelled" if name == "tool_cancelled"
                               else "finished")
        elif name in {"tts_request", "tts_generation_finished"}:
            context_id = event.get("context_id")
            if context_id:
                key = f"tts:{context_id}"
                if name == "tts_request":
                    self._add_span(turn, key, {
                        "kind": "tts", "name": f"TTS {speech_id}",
                        "speech_id": speech_id,
                        "start_ns": ns, "end_ns": None, "status": "running",
                    })
                else:
                    self._end_span(turn, key, ns, "finished")
        elif name == "audio_chunk_sent":
            response.chunk_events_seen = True
            self._audio_chunk(response, event, ns)
        elif name == "tts_output_finished" and response.origin != "llm":
            response.output_finished = True

        if name == "first_non_silent_audio_sent" and not response.first_reported:
            response.first_reported = True
            turn.setdefault("first_audio_ns", ns)
            self._report(response, "first_audio", ns)
        if response.output_finished and not response.tools and not response.details_truncated:
            status = "completed" if response.first_reported else "no_audio"
            self._finish_response(response, status, ns)

    def finish(self, reason: str = "replay_end") -> None:
        if self._closed:
            return
        for response in list(self._responses.values()):
            self._finish_response(response, reason, self._last_ns)
        self._closed = True

    def _turn(self, turn_id: int) -> dict[str, Any]:
        if turn_id not in self._turns:
            self._turns[turn_id] = {"markers": {}, "spans": OrderedDict()}
            if len(self._turns) > self._limit:
                self._turns.popitem(last=False)
        return self._turns[turn_id]

    def _start(
        self, event: dict[str, Any], speech_id: str, turn_id: int, ns: int, legacy: bool,
    ) -> _ResponseTrace:
        while len(self._responses) >= self._limit:
            oldest = next(iter(self._responses.values()))
            self._finish_response(oldest, "incomplete_limit", ns)
        turn = self._turn(turn_id)
        origin = str(event.get("media_source") or event.get("origin") or "llm")
        if event["event"] in {"tts_speak_requested", "greeting_queued"}:
            origin = str(event.get("media_source") or (
                "greeting" if event["event"] == "greeting_queued" else "direct_speech"
            ))
        if speech_id.startswith("unknown"):
            origin = "unknown"
        anchor_ns = ns
        anchor_label = "solicitação de fala observada"
        inputs: dict[str, int] = {}
        if origin == "llm":
            inputs = dict(turn["markers"])
            if "anchor_ns" in turn:
                anchor_ns = turn["anchor_ns"]
                anchor_label = "fim de fala estimado pelo VAD"
            elif "user_transcription_final" in inputs:
                anchor_ns = inputs["user_transcription_final"]
                anchor_label = "transcrição final (fim de fala indisponível)"
            else:
                anchor_label = "início da resposta (fim de fala indisponível)"
        if event["event"] not in _START_EVENTS:
            anchor_label = "primeiro evento disponível (início não observado)"
            anchor_ns = ns
            inputs = {}
        rid = event.get("response_id", 0)
        response = _ResponseTrace(
            speech_id=speech_id, turn_id=turn_id,
            response_id=rid if isinstance(rid, int) else 0,
            origin=origin, start_ns=ns, anchor_ns=anchor_ns,
            anchor_label=anchor_label, input_markers=inputs, legacy_correlation=legacy,
        )
        self._responses[speech_id] = response
        return response

    @staticmethod
    def _add_span(turn: dict[str, Any], key: str, span: dict[str, Any]) -> None:
        turn["spans"].setdefault(key, span)
        if len(turn["spans"]) > 128:
            turn["spans"].popitem(last=False)
            turn["details_truncated"] = True

    @staticmethod
    def _end_span(turn: dict[str, Any], key: str, ns: int, status: str) -> None:
        span = turn["spans"].get(key)
        if span and ns >= span["start_ns"]:
            span.update(end_ns=ns, status=status)

    @staticmethod
    def _audio_chunk(response: _ResponseTrace, event: dict[str, Any], ns: int) -> None:
        audio = event.get("audio") or {}
        if not isinstance(audio, dict):
            response.audio_duration_known = False
            response.audio_gaps_known = False
            return
        duration = _finite_number(audio.get("duration_ms_estimate"))
        if duration is None or duration < 0:
            duration = None
            response.audio_duration_known = False
        if response.last_sent_ns is not None:
            if ns >= response.last_sent_ns and response.last_chunk_ms is not None:
                gap = (ns - response.last_sent_ns) / 1_000_000 - response.last_chunk_ms
                response.max_gap_ms = max(response.max_gap_ms, gap)
            else:
                response.audio_gaps_known = False
        response.last_sent_ns = ns
        response.last_chunk_ms = duration
        response.chunks += 1
        response.audio_ms += duration or 0.0
        response.non_silent_chunks += int(bool(audio.get("is_non_silent")))

    def _finish_response(self, response: _ResponseTrace, status: str, ns: int) -> None:
        turn = self._turn(response.turn_id)
        for key, span in turn["spans"].items():
            if span.get("speech_id") == response.speech_id and span["end_ns"] is None:
                # Observation ending does not prove that an external tool was cancelled.
                self._end_span(turn, key, max(ns, span["start_ns"]), "observation_ended")
        self._report(response, status, max(ns, response.start_ns))
        self._responses.pop(response.speech_id, None)
        self._finished.append(response.speech_id)

    def _report(self, response: _ResponseTrace, phase: str, ns: int) -> None:
        first_audio = response.markers.get("first_non_silent_audio_sent")
        endpoint = first_audio if first_audio is not None else ns
        milestones = {**response.input_markers, **response.markers}
        previous = response.anchor_ns
        stages = []
        excluded = []
        for name, timestamp in sorted(milestones.items(), key=lambda item: item[1]):
            if timestamp < response.anchor_ns or timestamp > endpoint:
                excluded.append(name)
                continue
            stages.append({
                "event": name, "label": (_TURN_MARKERS | _RESPONSE_MARKERS)[name],
                "start_ms": (previous - response.anchor_ns) / 1_000_000,
                "duration_ms": (timestamp - previous) / 1_000_000,
                "cumulative_ms": (timestamp - response.anchor_ns) / 1_000_000,
            })
            previous = timestamp
        if first_audio is None and endpoint > previous:
            stages.append({
                "event": "observation_end", "label": "Fim da observação (sem áudio)",
                "start_ms": (previous - response.anchor_ns) / 1_000_000,
                "duration_ms": (endpoint - previous) / 1_000_000,
                "cumulative_ms": (endpoint - response.anchor_ns) / 1_000_000,
            })
        turn = self._turn(response.turn_id)
        spans = []
        for span in list(turn["spans"].values())[-128:]:
            end = span["end_ns"] if span["end_ns"] is not None else ns
            if span["start_ns"] < response.anchor_ns or span["start_ns"] > ns:
                continue
            spans.append({
                "kind": span["kind"], "name": span["name"], "status": span["status"],
                "start_ms": (span["start_ns"] - response.anchor_ns) / 1_000_000,
                "duration_ms": max(0, end - span["start_ns"]) / 1_000_000,
            })
        report = {
            "schema_version": 1, "call_sid": self.call_sid,
            "turn_id": response.turn_id, "response_id": response.response_id,
            "speech_id": response.speech_id, "origin": response.origin,
            "phase": phase, "anchor": response.anchor_label,
            "anchor_monotonic_ns": response.anchor_ns,
            "first_audio_ms": ((first_audio - response.anchor_ns) / 1_000_000
                               if first_audio is not None and first_audio >= response.anchor_ns
                               else None),
            "observed_ms": max(0, ns - response.anchor_ns) / 1_000_000,
            "turn_first_audio_ms": (
                (turn["first_audio_ns"] - response.anchor_ns) / 1_000_000
                if response.origin == "llm" and "first_audio_ns" in turn
                and turn["first_audio_ns"] >= response.anchor_ns else None
            ),
            "stages": stages, "spans": spans,
            "excluded_markers": excluded,
            "audio": {
                "chunks_sent": response.chunks if response.chunk_events_seen else None,
                "duration_ms": (response.audio_ms if response.chunk_events_seen
                                and response.audio_duration_known else None),
                "max_uncovered_gap_ms": (response.max_gap_ms
                                         if response.chunks >= 2 and response.audio_gaps_known
                                         else None),
            },
            "details_truncated": response.details_truncated or turn.get("details_truncated", False),
            "legacy_correlation": response.legacy_correlation,
            "clock_sources": sorted(response.clock_sources),
            "endpoint": "local_transport_handoff",
            "remote_playback_measured": False,
        }
        if self.enabled:
            _response_logger.info(
                "\n%s", format_response_latency(report),
                extra={"event": "response_latency", "call_sid": self.call_sid,
                       "turn_id": response.turn_id, "response_id": response.response_id},
            )
        if self.on_report is not None:
            try:
                self.on_report(report)
            except Exception:
                _response_logger.exception("Failed to persist response latency report")


def format_response_latency(report: dict[str, Any]) -> str:
    """Format measured intervals and parallel work on separate waterfall scales."""
    phases = {
        "first_audio": "PRIMEIRO ÁUDIO", "completed": "CONCLUÍDA", "no_audio": "SEM ÁUDIO",
        "interrupted": "INTERROMPIDA", "cancelled": "CANCELADA", "error": "ERRO",
        "call_closed": "CHAMADA ENCERRADA", "replay_end": "FIM DO REGISTRO",
        "incomplete_limit": "REGISTRO PARCIAL",
    }
    lines = [
        "═" * 100,
        f"LATÊNCIA | chamada={_safe_label(report['call_sid'])} "
        f"turno={report['turn_id']} fala={_safe_label(report['speech_id'])} "
        f"origem={_safe_label(report['origin'])} | {phases.get(report['phase'], report['phase'])}",
        f"Base: {report['anchor']}",
        "Intervalos entre marcos                    etapa     acumulado   % espera   timeline",
    ]
    total = report["first_audio_ms"]
    scale = max(total if total is not None else report["observed_ms"], 1)

    def bar(start: float, duration: float, extent: float) -> str:
        left = min(_BAR_WIDTH, max(0, round(start / extent * _BAR_WIDTH)))
        right = min(_BAR_WIDTH, max(left, round((start + duration) / extent * _BAR_WIDTH)))
        return "·" * left + "█" * (right - left) + "·" * (_BAR_WIDTH - right)

    for stage in report["stages"]:
        lines.append(
            f"{stage['label']:<39} {stage['duration_ms']:7.0f} ms "
            f"{stage['cumulative_ms']:9.0f} ms {stage['duration_ms'] / scale * 100:6.1f}% "
            f"|{bar(stage['start_ms'], stage['duration_ms'], scale)}|"
        )
    if total is None:
        lines.append(
            f"Primeiro áudio não observado. Janela observada: {report['observed_ms']:.0f} ms"
        )
    else:
        lines.append(f"ATÉ O PRIMEIRO ÁUDIO NO TRANSPORTE LOCAL: {total:.0f} ms")
        turn_first = report.get("turn_first_audio_ms")
        if turn_first is not None and turn_first < total:
            lines.append(f"Primeiro retorno deste turno: {turn_first:.0f} ms; "
                         "esta fala é uma continuação.")
    spans = report["spans"]
    if spans:
        extent = max(scale, *(s["start_ms"] + s["duration_ms"] for s in spans), 1)
        lines.append(f"Trabalho em paralelo — NÃO somar ao total (escala {extent:.0f} ms):")
        for span in spans:
            label = _safe_label(span["name"], 32)
            status = {
                "running": "em andamento nesta amostra", "finished": "finalizado",
                "cancelled": "cancelamento observado",
                "observation_ended": "fim da observação; conclusão não confirmada",
            }.get(span["status"], span["status"])
            lines.append(
                f"  {label:<32} {span['duration_ms']:7.0f} ms "
                f"|{bar(span['start_ms'], span['duration_ms'], extent)}| {status}"
            )
    audio = report["audio"]
    if audio["chunks_sent"] is not None:
        duration_text = (f"{audio['duration_ms']:.0f} ms"
                         if audio["duration_ms"] is not None else "n/d")
        gap_text = (f"{audio['max_uncovered_gap_ms']:.0f} ms"
                    if audio['max_uncovered_gap_ms'] is not None else "n/d")
        lines.append(
            f"Áudio enviado: {duration_text} / {audio['chunks_sent']} blocos; "
            f"maior lacuna estimada entre blocos: {gap_text}"
        )
    if report.get("details_truncated"):
        lines.append("Detalhes parciais: limite de operações simultâneas atingido.")
    if report["legacy_correlation"]:
        lines.append("Correlação histórica aproximada: registro sem identidade própria da fala.")
    if report["excluded_markers"]:
        lines.append("Marcos fora da janela do primeiro áudio foram excluídos das parcelas.")
    lines.append(
        "Limite: PCM não zerado entregue ao transporte; rede/telefone/reprodução não medidos."
    )
    lines.append("═" * 100)
    return "\n".join(lines)

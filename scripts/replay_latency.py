"""Replay call-event JSONL as latency panels without making a call or loading providers."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, TextIO


def _number(value: Any, *, nullable: bool = False) -> int | float | None:
    if nullable and value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError("Expected a finite, nonnegative number")
    return value


def _integer(value: Any, *, nullable: bool = False) -> int | None:
    if nullable and value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("Expected a nonnegative integer")
    _number(value)
    return value


def _label(value: Any) -> str:
    if not isinstance(value, str) or not value or len(value) > 512 or not value.isprintable():
        raise ValueError("Expected a short printable label")
    return value


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list) or len(value) > 128:
        raise ValueError("Expected a bounded list of labels")
    return [_label(item) for item in value]


def _clean_report(value: dict[str, Any]) -> dict[str, Any] | None:
    """Validate the renderer contract and copy only public latency fields."""
    try:
        if (
            value.get("schema_version") != 1
            or isinstance(value.get("schema_version"), bool)
            or value.get("endpoint") != "local_transport_handoff"
            or value.get("remote_playback_measured") is not False
            or not isinstance(value.get("legacy_correlation"), bool)
            or not isinstance(value.get("details_truncated", False), bool)
        ):
            return None
        stages, spans, audio = value["stages"], value["spans"], value["audio"]
        if (
            not isinstance(stages, list)
            or len(stages) > 128
            or not isinstance(spans, list)
            or len(spans) > 128
            or not isinstance(audio, dict)
        ):
            return None
        chunks = _integer(audio["chunks_sent"], nullable=True)
        cleaned_audio = {
            "chunks_sent": chunks,
            "duration_ms": _number(audio["duration_ms"], nullable=True),
            "max_uncovered_gap_ms": _number(
                audio["max_uncovered_gap_ms"], nullable=True
            ),
        }
        return {
            "schema_version": 1,
            "call_sid": _label(value["call_sid"]),
            "turn_id": _integer(value["turn_id"]),
            "response_id": _integer(value["response_id"]),
            "speech_id": _label(value["speech_id"]),
            "origin": _label(value["origin"]),
            "phase": _label(value["phase"]),
            "anchor": _label(value["anchor"]),
            "anchor_monotonic_ns": _integer(value["anchor_monotonic_ns"]),
            "first_audio_ms": _number(value["first_audio_ms"], nullable=True),
            "observed_ms": _number(value["observed_ms"]),
            "turn_first_audio_ms": _number(value.get("turn_first_audio_ms"), nullable=True),
            "stages": [
                {
                    "event": _label(stage["event"]),
                    "label": _label(stage["label"]),
                    "start_ms": _number(stage["start_ms"]),
                    "duration_ms": _number(stage["duration_ms"]),
                    "cumulative_ms": _number(stage["cumulative_ms"]),
                }
                for stage in stages
            ],
            "spans": [
                {
                    "kind": _label(span["kind"]),
                    "name": _label(span["name"]),
                    "status": _label(span["status"]),
                    "start_ms": _number(span["start_ms"]),
                    "duration_ms": _number(span["duration_ms"]),
                }
                for span in spans
            ],
            "excluded_markers": _string_list(value.get("excluded_markers", [])),
            "audio": cleaned_audio,
            "legacy_correlation": value["legacy_correlation"],
            "details_truncated": value.get("details_truncated", False),
            "clock_sources": _string_list(value.get("clock_sources", [])),
            "endpoint": "local_transport_handoff",
            "remote_playback_measured": False,
        }
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def _events(
    paths: Iterable[Path], *, counters: dict[str, int] | None = None, stderr: TextIO | None = None
) -> Iterable[dict[str, Any]]:
    for path in paths:
        try:
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    try:
                        event = json.loads(line)
                        if not isinstance(event, dict):
                            raise ValueError("Expected an event object")
                    except (json.JSONDecodeError, ValueError, RecursionError):
                        if counters is not None:
                            counters["invalid_lines"] += 1
                        continue
                    yield event
        except (OSError, UnicodeError) as exc:
            if counters is not None:
                counters["file_errors"] += 1
            if stderr is not None:
                print(f"Não foi possível ler {path}: {type(exc).__name__}.", file=stderr)


def replay_files(
    paths: Iterable[Path],
    *,
    visualizer_factory: Callable[..., Any],
    format_report: Callable[[dict[str, Any]], str],
    structured: bool,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    """Prefer saved phases while reconstructing missing response tails."""
    paths = list(dict.fromkeys(Path(path).expanduser().resolve() for path in paths))
    saved_phases = {
        (report["call_sid"], report["speech_id"], report["phase"])
        for event in _events(paths)
        if event.get("event") == "response_latency"
        and (report := _clean_report(event)) is not None
    }
    saved_final_responses = {
        (call_sid, speech_id)
        for call_sid, speech_id, phase in saved_phases
        if phase != "first_audio"
    }
    emitted_saved: set[tuple[str, str, str]] = set()
    trackers: dict[str, Any] = {}
    legacy_calls: set[str] = set()
    counters = {"invalid_lines": 0, "file_errors": 0, "invalid_reports": 0}
    usable_records = 0

    def emit(report: dict[str, Any], *, reconstructed: bool = False) -> None:
        cleaned = _clean_report(report)
        if cleaned is None:
            counters["invalid_reports"] += 1
            return
        key = (cleaned["call_sid"], cleaned["speech_id"], cleaned["phase"])
        if reconstructed:
            if key in saved_phases or key[:2] in saved_final_responses:
                return
        else:
            if key in emitted_saved:
                return
            emitted_saved.add(key)
        if structured:
            print(json.dumps(cleaned, ensure_ascii=False, allow_nan=False), file=stdout)
        else:
            print(format_report(cleaned), file=stdout)

    for event in _events(paths, counters=counters, stderr=stderr):
        if event.get("event") == "response_latency":
            report = _clean_report(event)
            if report is None:
                counters["invalid_reports"] += 1
            else:
                emit(report)
                usable_records += 1
            continue
        call_sid = event.get("call_sid")
        timestamp = event.get("monotonic_ns")
        if (
            not isinstance(call_sid, str)
            or not call_sid.strip()
            or not isinstance(event.get("event"), str)
            or not isinstance(timestamp, int)
            or isinstance(timestamp, bool)
            or timestamp < 0
        ):
            counters["invalid_lines"] += 1
            continue
        if (
            event["event"]
            in {
                "audio_generated",
                "audio_sent",
                "first_non_silent_audio_generated",
                "first_non_silent_audio_sent",
            }
            and not event.get("speech_id")
        ):
            legacy_calls.add(call_sid)
        if call_sid not in trackers:
            trackers[call_sid] = visualizer_factory(
                call_sid=call_sid, enabled=False,
                on_report=lambda report: emit(report, reconstructed=True),
            )
        trackers[call_sid].on_event(event)
        usable_records += 1

    for tracker in trackers.values():
        tracker.finish(reason="replay_end")

    if counters["invalid_lines"]:
        print(
            f"Ignoradas {counters['invalid_lines']} linha(s) inválida(s), "
            "sem exibir seu conteúdo.", file=stderr
        )
    if counters["invalid_reports"]:
        print(
            f"Ignorados {counters['invalid_reports']} relatório(s) de latência inválido(s).",
            file=stderr,
        )
    if legacy_calls:
        print(
            f"Aviso: {len(legacy_calls)} chamada(s) sem speech_id nos eventos de áudio. "
            "A correlação de respostas antigas é aproximada; etapas ausentes não são estimadas.",
            file=stderr,
        )
    if not usable_records:
        print("Nenhum evento de origem ou relatório utilizável foi encontrado.", file=stderr)
    return 1 if counters["file_errors"] or not usable_records else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Exibe a latência registrada em logs de chamadas, sem acessar provedores."
    )
    parser.add_argument("paths", nargs="+", type=Path, help="Arquivos JSONL de logs/calls")
    parser.add_argument(
        "--json", action="store_true", help="Emite relatórios JSONL em vez de barras"
    )
    args = parser.parse_args(argv)

    source_dir = Path(__file__).resolve().parents[1] / "src"
    if str(source_dir) not in sys.path:
        sys.path.insert(0, str(source_dir))
    from voice_agent.observability.latency_viz import (
        ResponseLatencyVisualizer,
        format_response_latency,
    )

    return replay_files(
        args.paths,
        visualizer_factory=ResponseLatencyVisualizer,
        format_report=format_response_latency,
        structured=args.json,
        stdout=sys.stdout,
        stderr=sys.stderr,
    )


if __name__ == "__main__":
    raise SystemExit(main())

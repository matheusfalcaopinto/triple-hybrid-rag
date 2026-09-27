from __future__ import annotations

import importlib
import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
replay = importlib.import_module("replay_latency")


def _report(call_sid: str) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "call_sid": call_sid,
        "turn_id": 1,
        "response_id": 1,
        "speech_id": "llm-1",
        "origin": "llm",
        "phase": "completed",
        "anchor": "fim de fala estimado pelo VAD",
        "anchor_monotonic_ns": 100,
        "first_audio_ms": 123,
        "observed_ms": 123,
        "turn_first_audio_ms": 123,
        "stages": [],
        "spans": [],
        "excluded_markers": [],
        "audio": {"chunks_sent": None, "duration_ms": None, "max_uncovered_gap_ms": None},
        "legacy_correlation": False,
        "clock_sources": [],
        "endpoint": "local_transport_handoff",
        "remote_playback_measured": False,
    }


def test_replay_groups_calls_skips_saved_reports_and_keeps_payloads_private(tmp_path: Path) -> None:
    trackers: list[Any] = []

    class Tracker:
        def __init__(self, *, call_sid: str, enabled: bool, on_report: Any) -> None:
            assert enabled is False
            self.call_sid = call_sid
            self.events: list[dict[str, Any]] = []
            self.on_report = on_report
            trackers.append(self)

        def on_event(self, event: dict[str, Any]) -> None:
            self.events.append(event)

        def finish(self, *, reason: str) -> None:
            assert reason == "replay_end"
            self.on_report(_report(self.call_sid))

    path = tmp_path / "calls.jsonl"
    events = [
        {"event": "llm_response_started", "call_sid": "a", "monotonic_ns": 100},
        {"event": "response_latency", "call_sid": "a", "text": "private stored payload"},
        {
            "event": "first_non_silent_audio_sent",
            "call_sid": "b",
            "monotonic_ns": 200,
            "speech_id": 1,
            "text": "private transcript",
            "arguments": {"token": "private credential"},
        },
        {"event": "first_non_silent_audio_sent", "call_sid": "a", "monotonic_ns": 300},
    ]
    path.write_text("\n".join(json.dumps(event) for event in events), encoding="utf-8")
    stdout, stderr = io.StringIO(), io.StringIO()
    status = replay.replay_files(
        [path, path],
        visualizer_factory=Tracker,
        format_report=lambda report: "unused",
        structured=True,
        stdout=stdout,
        stderr=stderr,
    )

    assert status == 0
    assert len(trackers) == 2
    assert [len(tracker.events) for tracker in trackers] == [2, 1]
    assert [json.loads(line)["call_sid"] for line in stdout.getvalue().splitlines()] == ["a", "b"]
    assert "1 chamada(s) sem speech_id" in stderr.getvalue()
    assert "private" not in stdout.getvalue() + stderr.getvalue()


def test_replay_recovers_bad_lines_and_reports_missing_files(tmp_path: Path) -> None:
    class Tracker:
        def __init__(self, **kwargs: Any) -> None:
            self.emit = kwargs["on_report"]

        def on_event(self, event: dict[str, Any]) -> None:
            pass

        def finish(self, **kwargs: Any) -> None:
            self.emit(_report("a"))

    path = tmp_path / "partial.jsonl"
    path.write_text(
        'private malformed payload\n[]\n'
        '{"call_sid":"a","event":"x","monotonic_ns":NaN}\n'
        '{"call_sid":"a","event":"x","monotonic_ns":true}\n'
        '{"call_sid":"a","event":"call_events_closed","monotonic_ns":100}\n',
        encoding="utf-8",
    )
    stdout, stderr = io.StringIO(), io.StringIO()
    status = replay.replay_files(
        [path, tmp_path / "missing.jsonl"],
        visualizer_factory=Tracker,
        format_report=lambda report: f"TOTAL {report['observed_ms']} ms",
        structured=False,
        stdout=stdout,
        stderr=stderr,
    )

    assert status == 1
    assert stdout.getvalue() == "TOTAL 123 ms\n"
    assert "4 linha(s) inválida(s)" in stderr.getvalue()
    assert "FileNotFoundError" in stderr.getvalue()
    assert "private" not in stdout.getvalue() + stderr.getvalue()


def test_replay_reports_when_no_source_events_are_available(tmp_path: Path) -> None:
    path = tmp_path / "reports_only.jsonl"
    path.write_text('{"event":"response_latency"}\n', encoding="utf-8")
    stdout, stderr = io.StringIO(), io.StringIO()
    assert replay.replay_files(
        [path],
        visualizer_factory=lambda **kwargs: None,
        format_report=str,
        structured=False,
        stdout=stdout,
        stderr=stderr,
    ) == 1
    assert "Nenhum evento de origem" in stderr.getvalue()
    assert not stdout.getvalue()


def test_cli_reconstructs_first_audio_and_completion_with_real_visualizer(tmp_path: Path) -> None:
    event_fields = {
        "call_sid": "synthetic-call",
        "turn_id": 1,
        "response_id": 1,
        "speech_id": "llm-1",
    }
    sequence = [
        ("vad_user_stopped", 1_000_000_000, {"stop_secs": 0.2}),
        ("user_transcription_final", 1_050_000_000, {"text": "private transcript"}),
        ("user_turn_stopped", 1_100_000_000, {}),
        ("llm_response_started", 1_200_000_000, {}),
        ("llm_first_content", 1_300_000_000, {"text": "private generated text"}),
        ("tts_request", 1_400_000_000, {}),
        ("first_non_silent_audio_generated", 1_500_000_000, {}),
        (
            "audio_chunk_sent",
            1_600_000_000,
            {"audio": {"duration_ms_estimate": 20, "is_non_silent": True}},
        ),
        ("first_non_silent_audio_sent", 1_600_000_000, {}),
        ("llm_response_finished", 1_700_000_000, {}),
        ("llm_response_output_finished", 1_800_000_000, {}),
        ("call_events_closed", 2_000_000_000, {}),
    ]
    path = tmp_path / "call.jsonl"
    path.write_text(
        "\n".join(
            json.dumps({**event_fields, "event": name, "monotonic_ns": ns, **extra})
            for name, ns, extra in sequence
        ),
        encoding="utf-8",
    )

    result = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "replay_latency.py"), "--json", str(path)],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=10,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    reports = [json.loads(line) for line in result.stdout.splitlines()]
    assert [report["phase"] for report in reports] == ["first_audio", "completed"]
    assert reports[0]["first_audio_ms"] == 800
    assert reports[1]["audio"]["chunks_sent"] == 1
    assert reports[1]["audio"]["duration_ms"] == 20
    assert reports[1]["remote_playback_measured"] is False
    assert "private" not in result.stdout + result.stderr


def test_replay_prefers_saved_audio_stats_and_whitelists_nested_fields(tmp_path: Path) -> None:
    from voice_agent.observability.latency_viz import (
        ResponseLatencyVisualizer,
        format_response_latency,
    )

    saved = _report("saved-call")
    saved.update(event="response_latency", text="private transcript", arguments={"private": 1})
    saved["audio"] = {
        "chunks_sent": 17,
        "duration_ms": 1234,
        "max_uncovered_gap_ms": 35,
        "raw_audio": "private bytes",
    }
    saved["stages"] = [{
        "event": "first_non_silent_audio_sent", "label": "Áudio enviado",
        "start_ms": 0, "duration_ms": 123, "cumulative_ms": 123, "text": "private words",
    }]
    saved["spans"] = [{
        "kind": "tool", "name": "get_time", "status": "observation_ended",
        "start_ms": 10, "duration_ms": 20, "result": {"private": "result"},
    }]
    events = [
        {
            "event": "llm_response_started", "call_sid": "saved-call",
            "monotonic_ns": 100, "speech_id": "llm-1", "response_id": 1,
        },
        {"event": "llm_response_started", "call_sid": "old-call", "monotonic_ns": 100},
        saved,
        {"event": "call_events_closed", "call_sid": "old-call", "monotonic_ns": 200},
    ]
    path = tmp_path / "mixed.jsonl"
    path.write_text("\n".join(json.dumps(event) for event in events), encoding="utf-8")
    stdout, stderr = io.StringIO(), io.StringIO()

    assert replay.replay_files(
        [path], visualizer_factory=ResponseLatencyVisualizer,
        format_report=format_response_latency, structured=True, stdout=stdout, stderr=stderr,
    ) == 0

    reports = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert [report["call_sid"] for report in reports] == ["saved-call", "old-call"]
    assert reports[0]["audio"] == {
        "chunks_sent": 17, "duration_ms": 1234, "max_uncovered_gap_ms": 35,
    }
    assert reports[0]["spans"][0]["status"] == "observation_ended"
    assert "private" not in stdout.getvalue() + stderr.getvalue()


def test_replay_falls_back_when_all_saved_reports_are_malformed(tmp_path: Path) -> None:
    from voice_agent.observability.latency_viz import (
        ResponseLatencyVisualizer,
        format_response_latency,
    )

    invalid_numeric = _report("fallback")
    invalid_numeric.update(event="response_latency", first_audio_ms=float("nan"))
    invalid_nested = _report("fallback")
    invalid_nested.update(event="response_latency", stages=["private malformed stage"])
    invalid_audio = _report("fallback")
    invalid_audio.update(event="response_latency", audio={"chunks_sent": "private invalid"})
    events = [
        invalid_numeric, invalid_nested, invalid_audio,
        {"event": "llm_response_started", "call_sid": "fallback", "monotonic_ns": 100},
        {"event": "call_events_closed", "call_sid": "fallback", "monotonic_ns": 200},
    ]
    path = tmp_path / "fallback.jsonl"
    path.write_text("\n".join(json.dumps(event) for event in events), encoding="utf-8")
    stdout, stderr = io.StringIO(), io.StringIO()

    assert replay.replay_files(
        [path], visualizer_factory=ResponseLatencyVisualizer,
        format_report=format_response_latency, structured=False, stdout=stdout, stderr=stderr,
    ) == 0

    assert "chamada=fallback" in stdout.getvalue()
    assert "3 relatório(s) de latência inválido(s)" in stderr.getvalue()
    assert "private" not in stdout.getvalue() + stderr.getvalue()


def test_saved_report_with_partial_audio_metrics_can_render(tmp_path: Path) -> None:
    from voice_agent.observability.latency_viz import format_response_latency

    saved = _report("partial")
    saved.update(event="response_latency", details_truncated=True)
    saved["audio"]["chunks_sent"] = 1
    path = tmp_path / "partial_report.jsonl"
    path.write_text(json.dumps(saved), encoding="utf-8")
    stdout, stderr = io.StringIO(), io.StringIO()
    assert replay.replay_files(
        [path], visualizer_factory=lambda **kwargs: None,
        format_report=format_response_latency, structured=False, stdout=stdout, stderr=stderr,
    ) == 0
    assert "chamada=partial" in stdout.getvalue()
    assert not stderr.getvalue()


def test_replay_keeps_pending_reply_after_another_reply_has_saved_final(tmp_path: Path) -> None:
    from voice_agent.observability.latency_viz import (
        ResponseLatencyVisualizer,
        format_response_latency,
    )

    saved = _report("crashed-call")
    saved.update(event="response_latency")
    saved["audio"] = {"chunks_sent": 17, "duration_ms": 1234, "max_uncovered_gap_ms": 35}
    base = {"call_sid": "crashed-call", "turn_id": 1, "response_id": 1, "speech_id": "llm-1"}
    events = [
        {**base, "event": "vad_user_stopped", "monotonic_ns": 1_000_000_000, "stop_secs": 0.2},
        {**base, "event": "llm_response_started", "monotonic_ns": 1_100_000_000},
        {**base, "event": "llm_first_content", "monotonic_ns": 1_200_000_000},
        {**base, "event": "first_non_silent_audio_sent", "monotonic_ns": 1_300_000_000},
        {**base, "event": "llm_response_output_finished", "monotonic_ns": 1_400_000_000},
        saved,
        {
            **base, "event": "llm_response_started", "monotonic_ns": 1_500_000_000,
            "response_id": 2, "speech_id": "llm-2",
        },
        {
            **base, "event": "llm_first_content", "monotonic_ns": 1_600_000_000,
            "response_id": 2, "speech_id": "llm-2",
        },
    ]
    path = tmp_path / "crashed.jsonl"
    path.write_text("\n".join(json.dumps(event) for event in events), encoding="utf-8")
    stdout, stderr = io.StringIO(), io.StringIO()

    assert replay.replay_files(
        [path], visualizer_factory=ResponseLatencyVisualizer,
        format_report=format_response_latency, structured=True, stdout=stdout, stderr=stderr,
    ) == 0

    reports = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert [(report["speech_id"], report["phase"]) for report in reports] == [
        ("llm-1", "completed"), ("llm-2", "replay_end"),
    ]
    assert reports[0]["audio"]["duration_ms"] == 1234
    assert reports[1]["anchor_monotonic_ns"] == 800_000_000
    assert reports[1]["audio"]["chunks_sent"] is None
    assert "FIM DO REGISTRO" in format_response_latency(reports[1])
    assert not stderr.getvalue()


def test_replay_adds_missing_tail_after_saved_first_audio(tmp_path: Path) -> None:
    from voice_agent.observability.latency_viz import (
        ResponseLatencyVisualizer,
        format_response_latency,
    )

    saved = _report("first-audio-only")
    saved.update(event="response_latency", phase="first_audio", first_audio_ms=200)
    saved["audio"] = {"chunks_sent": 1, "duration_ms": 20, "max_uncovered_gap_ms": None}
    base = {
        "call_sid": "first-audio-only", "turn_id": 1, "response_id": 1, "speech_id": "llm-1",
    }
    events = [
        {**base, "event": "llm_response_started", "monotonic_ns": 1_000_000_000},
        {**base, "event": "llm_first_content", "monotonic_ns": 1_100_000_000},
        {**base, "event": "first_non_silent_audio_sent", "monotonic_ns": 1_200_000_000},
        saved,
    ]
    path = tmp_path / "first_audio_only.jsonl"
    path.write_text("\n".join(json.dumps(event) for event in events), encoding="utf-8")
    stdout, stderr = io.StringIO(), io.StringIO()

    assert replay.replay_files(
        [path], visualizer_factory=ResponseLatencyVisualizer,
        format_report=format_response_latency, structured=True, stdout=stdout, stderr=stderr,
    ) == 0

    reports = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert [report["phase"] for report in reports] == ["first_audio", "replay_end"]
    assert reports[0]["audio"]["duration_ms"] == 20
    assert reports[1]["first_audio_ms"] == 200
    assert reports[1]["audio"]["chunks_sent"] is None
    assert reports[1]["audio"]["duration_ms"] is None
    assert "FIM DO REGISTRO" in format_response_latency(reports[1])
    assert not stderr.getvalue()

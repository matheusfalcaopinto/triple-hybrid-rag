from __future__ import annotations

import json
import logging

import pytest

from voice_agent.observability.latency_viz import (
    ResponseLatencyVisualizer,
    format_response_latency,
)


def event(name, ms, *, speech_id="llm-1", turn_id=1, response_id=1, **fields):
    return dict(
        event=name, monotonic_ns=int(ms * 1_000_000), call_sid="test-call",
        turn_id=turn_id, response_id=response_id, speech_id=speech_id,
        clock_source="pipeline_clock", **fields,
    )


def visualizer(**kwargs):
    reports = []
    tracker = ResponseLatencyVisualizer(call_sid="test-call", on_report=reports.append, **kwargs)
    return tracker, reports


def start(tracker):
    tracker.on_event(event("vad_user_stopped", 1300, stop_secs=0.3))
    tracker.on_event(event("user_transcription_final", 1500))
    tracker.on_event(event("user_turn_stopped", 1600))
    tracker.on_event(event("llm_response_started", 1700))
    tracker.on_event(event("llm_first_content", 2200))


def first_audio(tracker, *, generated_ms=2400, sent_ms=2500, **fields):
    tracker.on_event(event("first_non_silent_audio_generated", generated_ms, **fields))
    tracker.on_event(event("audio_chunk_sent", sent_ms, audio={
        "duration_ms_estimate": 20, "is_non_silent": True,
    }, **fields))
    tracker.on_event(event("first_non_silent_audio_sent", sent_ms, **fields))


def test_first_audio_is_wall_time_with_additive_intervals_and_independent_llm_span():
    tracker, reports = visualizer(enabled=False)
    start(tracker)
    tracker.on_event(event("tts_request", 2300))
    first_audio(tracker)

    first = reports[0]
    assert first["first_audio_ms"] == 1500
    assert sum(s["duration_ms"] for s in first["stages"]) == 1500
    assert first["stages"][0]["duration_ms"] == 300
    assert first["spans"] == [dict(
        kind="llm", name="LLM 1", status="running", start_ms=700, duration_ms=800,
    )]
    assert first["remote_playback_measured"] is False
    # Streaming continues after the first audible chunk; this is not extra waiting.
    tracker.on_event(event("llm_response_finished", 3000))
    tracker.on_event(event("llm_response_output_finished", 5000))
    final = reports[-1]
    assert final["phase"] == "completed"
    assert final["first_audio_ms"] == 1500
    assert final["observed_ms"] == 4000
    assert final["spans"][0]["duration_ms"] == 1300
    assert "NÃO somar" in format_response_latency(final)


def test_tools_after_acknowledgement_and_followup_keep_turn_anchor_and_overlap():
    tracker, reports = visualizer(enabled=False)
    start(tracker)
    first_audio(tracker)
    for tool_id in ("one", "two"):
        tracker.on_event(event("tool_started", 2600, tool_call_id=tool_id,
                               function_name="lookup"))
    tracker.on_event(event("llm_response_finished", 2700))
    tracker.on_event(event("llm_response_output_finished", 2800))
    tracker.on_event(event("tool_finished", 3600, tool_call_id="one"))
    assert len(reports) == 1  # second tool is still running after speech finished
    tracker.on_event(event("tool_finished", 4600, tool_call_id="two"))
    assert reports[-1]["phase"] == "completed"
    fields = dict(speech_id="llm-2", response_id=2)
    tracker.on_event(event("llm_response_started", 4700, **fields))
    tracker.on_event(event("llm_first_content", 5200, **fields))
    first_audio(tracker, generated_ms=5400, sent_ms=5500, **fields)
    continuation = reports[-1]
    assert continuation["first_audio_ms"] == 4500
    assert continuation["turn_first_audio_ms"] == 1500
    assert [s["duration_ms"] for s in continuation["spans"] if s["kind"] == "tool"] == [
        1000, 2000,
    ]
    assert sum(s["duration_ms"] for s in continuation["stages"]) == 4500
    assert "continuação" in format_response_latency(continuation)


def test_tool_only_round_waits_for_final_result_and_emits_no_audio():
    tracker, reports = visualizer(enabled=False)
    tracker.on_event(event("llm_response_started", 100))
    tracker.on_event(event("tool_started", 200, tool_call_id="t", function_name="clock"))
    tracker.on_event(event("llm_response_finished", 210))
    tracker.on_event(event("tool_finished", 220, tool_call_id="t", is_final=False))
    assert not reports
    tracker.on_event(event("tool_finished", 300, tool_call_id="t", is_final=True))
    assert reports[-1]["phase"] == "no_audio"
    assert reports[-1]["first_audio_ms"] is None
    assert "não observado" in format_response_latency(reports[-1])


@pytest.mark.parametrize("origin,trigger", [("idle", "tts_speak_requested"),
                                            ("prerecorded", "greeting_queued")])
def test_standalone_speech_has_its_own_anchor(origin, trigger):
    tracker, reports = visualizer(enabled=False)
    tracker.on_event(event("vad_user_stopped", 1300, stop_secs=0.3))
    fields = dict(speech_id="speak-1", media_source=origin)
    tracker.on_event(event(trigger, 10000, **fields))
    first_audio(tracker, generated_ms=10200, sent_ms=10300, **fields)
    tracker.on_event(event("tts_output_finished", 11000, **fields))
    assert reports[-1]["first_audio_ms"] == 300
    assert reports[-1]["phase"] == "completed"
    assert reports[-1]["origin"] == origin
    assert not any(s["event"] == "vad_user_stopped" for s in reports[-1]["stages"])


def test_silent_chunks_do_not_complete_first_audio_and_chunk_gaps_are_estimates():
    tracker, reports = visualizer(enabled=False)
    start(tracker)
    tracker.on_event(event("audio_chunk_sent", 2300, audio={
        "duration_ms_estimate": 20, "is_non_silent": False,
    }))
    tracker.on_event(event("audio_sent", 2300))
    assert not reports
    first_audio(tracker)
    assert reports[-1]["audio"] == dict(
        chunks_sent=2, duration_ms=40, max_uncovered_gap_ms=180,
    )


def test_output_chunk_end_does_not_finalize_a_streaming_llm_response():
    tracker, reports = visualizer(enabled=False)
    start(tracker)
    first_audio(tracker)
    tracker.on_event(event("tts_output_finished", 2600))
    assert len(reports) == 1
    tracker.on_event(event("llm_response_finished", 3000))
    assert len(reports) == 1
    tracker.on_event(event("llm_response_output_finished", 4000))
    assert reports[-1]["phase"] == "completed"


def test_tts_generation_span_overlaps_llm_and_uses_first_request_per_context():
    tracker, reports = visualizer(enabled=False)
    start(tracker)
    tracker.on_event(event("tts_request", 2300, context_id="c"))
    tracker.on_event(event("tts_request", 2350, context_id="c"))
    first_audio(tracker)
    tracker.on_event(event("tts_generation_finished", 2800, context_id="c"))
    tracker.on_event(event("llm_response_finished", 2900))
    tracker.on_event(event("llm_response_output_finished", 3500))
    span = next(s for s in reports[-1]["spans"] if s["kind"] == "tts")
    assert span["duration_ms"] == 500
    assert span["start_ms"] == 1300
    assert reports[-1]["first_audio_ms"] == 1500


def test_interruption_reports_unfinished_work_and_ignores_late_audio():
    tracker, reports = visualizer(enabled=False)
    start(tracker)
    tracker.on_event(event("tool_started", 2300, tool_call_id="t", function_name="lookup"))
    tracker.on_event(event("interruption", 2400))
    assert reports[-1]["phase"] == "interrupted"
    assert reports[-1]["first_audio_ms"] is None
    first_audio(tracker, generated_ms=2500, sent_ms=2600)
    assert len(reports) == 1
    assert reports[-1]["spans"][-1]["status"] == "observation_ended"


def test_interrupted_spans_do_not_grow_in_followup_on_same_turn():
    tracker, reports = visualizer(enabled=False)
    start(tracker)
    tracker.on_event(event("tool_started", 2300, tool_call_id="t", function_name="lookup"))
    tracker.on_event(event("interruption", 2400))
    tracker.on_event(event("tool_finished", 2800, tool_call_id="t"))
    fields = dict(speech_id="llm-2", response_id=2)
    tracker.on_event(event("llm_response_started", 3000, **fields))
    first_audio(tracker, generated_ms=3300, sent_ms=3400, **fields)
    assert reports[-1]["spans"][0]["duration_ms"] == 700
    assert reports[-1]["spans"][1]["duration_ms"] == 100
    assert reports[-1]["spans"][1]["status"] == "observation_ended"


def test_long_unfinished_response_limits_spans_and_marks_loss_of_details():
    tracker, reports = visualizer(enabled=False)
    start(tracker)
    for i in range(1000):
        tracker.on_event(event("tool_started", 2300 + i, tool_call_id=str(i),
                               function_name="lookup", context_id=str(i)))
    assert len(tracker._turns[1]["spans"]) == 128
    assert len(tracker._responses["llm-1"].tools) == 128
    tracker.finish()
    assert reports[-1]["details_truncated"] is True


@pytest.mark.parametrize("audio", ["invalid", {}, {"duration_ms_estimate": -2},
                                   {"duration_ms_estimate": float("nan")}])
def test_bad_audio_metadata_is_unknown_not_zero(audio):
    tracker, reports = visualizer(enabled=False)
    start(tracker)
    tracker.on_event(event("audio_chunk_sent", 2300, audio=audio))
    first_audio(tracker)
    assert reports[-1]["audio"]["duration_ms"] is None
    assert reports[-1]["audio"]["max_uncovered_gap_ms"] is None
    assert "n/d" in format_response_latency(reports[-1])


def test_missing_vad_does_not_claim_user_end_to_end():
    tracker, reports = visualizer(enabled=False)
    tracker.on_event(event("llm_response_started", 1000))
    first_audio(tracker)
    assert "fim de fala indisponível" in reports[-1]["anchor"]
    assert reports[-1]["first_audio_ms"] == 1500


def test_invalid_events_and_payload_secrets_are_not_retained_or_rendered():
    tracker, reports = visualizer(enabled=False)
    tracker.on_event(event("llm_response_started", 1000,
                           text="private transcript", arguments={"password": "secret"}))
    tracker.on_event(dict(event="tts_request", monotonic_ns=float("nan")))
    tracker.on_event(dict(event="tts_request", monotonic_ns=-1))
    tracker.on_event(dict(event="tts_request", monotonic_ns=True))
    foreign = event("llm_response_started", 1200)
    foreign["call_sid"] = "another-call"
    tracker.on_event(foreign)
    first_audio(tracker)
    serialized = json.dumps(reports, allow_nan=False) + format_response_latency(reports[-1])
    assert "secret" not in serialized
    assert "transcript" not in serialized
    assert "another-call" not in serialized
    assert len(reports) == 1


def test_delayed_request_marker_is_not_forced_into_first_audio_sum():
    tracker, reports = visualizer(enabled=False)
    start(tracker)
    first_audio(tracker)
    tracker.on_event(event("tts_request", 2800, context_id="c"))
    tracker.on_event(event("llm_response_finished", 3000))
    tracker.on_event(event("llm_response_output_finished", 3200))
    final = reports[-1]
    assert "tts_request" in final["excluded_markers"]
    assert all(stage["duration_ms"] >= 0 for stage in final["stages"])
    assert sum(s["duration_ms"] for s in final["stages"]) == final["first_audio_ms"]


def test_disabled_console_still_persists_reports_and_sink_failure_is_isolated(caplog):
    tracker, reports = visualizer(enabled=False)
    with caplog.at_level(logging.INFO, logger="voice_agent.latency"):
        start(tracker)
        first_audio(tracker)
    assert len(reports) == 1
    assert not caplog.records

    def broken_sink(report):
        raise OSError("disk full")

    tracker.on_report = broken_sink
    tracker.finish()
    assert "Failed to persist" in caplog.text


def test_finish_is_idempotent_and_bounds_pending_state():
    tracker, reports = visualizer(enabled=False, max_responses=2)
    for rid in range(1, 5):
        tracker.on_event(event("llm_response_started", rid * 1000,
                               speech_id=f"llm-{rid}", response_id=rid))
    assert len(tracker._responses) == 2
    assert [r["phase"] for r in reports] == ["incomplete_limit", "incomplete_limit"]
    tracker.finish()
    tracker.finish()
    tracker.on_event(event("llm_response_started", 9000))
    assert len(reports) == 4
    assert not tracker._responses


def test_legacy_events_mark_correlation_uncertain_and_missing_audio_stats():
    tracker, reports = visualizer(enabled=False)
    for name, ms in [("llm_response_started", 1000), ("llm_first_content", 1100),
                     ("first_non_silent_audio_sent", 1300)]:
        row = event(name, ms)
        row.pop("speech_id")
        tracker.on_event(row)
    assert reports[-1]["legacy_correlation"] is True
    assert reports[-1]["audio"]["chunks_sent"] is None
    assert "aproximada" in format_response_latency(reports[-1])


def test_persisted_report_events_are_ignored_to_prevent_sink_recursion():
    tracker, reports = visualizer(enabled=False)
    start(tracker)
    first_audio(tracker)
    tracker.on_event(event("response_latency", 2600, report=reports[-1]))
    assert len(reports) == 1

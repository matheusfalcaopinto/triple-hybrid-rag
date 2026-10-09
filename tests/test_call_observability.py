from __future__ import annotations

import json
import math
from typing import Any, cast

import pytest


class _Processor:
    def __init__(self, name: str) -> None:
        self._name = name

    def name(self) -> str:
        return self._name


def _pushed(frame: Any, *, direction: Any = None, source: Any = None) -> Any:
    from pipecat.observers.base_observer import FramePushed
    from pipecat.processors.frame_processor import FrameDirection

    return FramePushed(
        source=cast(Any, source or _Processor("source")),
        destination=cast(Any, _Processor("destination")),
        frame=frame,
        direction=direction or FrameDirection.DOWNSTREAM,
        timestamp=123456789,
    )


def _processed(frame: Any, *, processor: Any, direction: Any = None) -> Any:
    from pipecat.observers.base_observer import FrameProcessed
    from pipecat.processors.frame_processor import FrameDirection

    return FrameProcessed(
        processor=cast(Any, processor),
        frame=frame,
        direction=direction or FrameDirection.DOWNSTREAM,
        timestamp=123456789,
    )


def _read_jsonl(path: Any) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _broadcast_siblings(first: Any, second: Any) -> tuple[Any, Any]:
    first.broadcast_sibling_id = second.id
    second.broadcast_sibling_id = first.id
    return first, second


@pytest.mark.asyncio
async def test_call_event_observer_survives_real_pipeline_task_cleanup(tmp_path: Any) -> None:
    from pipecat.frames.frames import EndFrame, OutputAudioRawFrame
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.runner import PipelineRunner
    from pipecat.pipeline.task import PipelineParams, PipelineTask
    from pipecat.processors.audio.audio_buffer_processor import AudioBufferProcessor

    from voice_agent.observability.call_events import JsonlCallEventObserver

    path = tmp_path / "calls" / "CA123.jsonl"
    buffer = AudioBufferProcessor(sample_rate=16000, num_channels=1)
    observer = JsonlCallEventObserver(
        call_sid="CA123",
        trace_id="trace-1",
        jsonl_path=path,
        tts_processor=buffer,
    )
    task = PipelineTask(
        Pipeline([buffer]),
        observers=[observer],
        params=PipelineParams(audio_out_sample_rate=16000),
    )

    await task.queue_frames(
        [
            OutputAudioRawFrame(audio=b"\x01\x00" * 160, sample_rate=16000, num_channels=1),
            EndFrame(),
        ]
    )
    await PipelineRunner(handle_sigint=False).run(task)
    await observer.cleanup()
    observer.close("finally")

    rows = _read_jsonl(path)
    assert any(row["event"] == "audio_generated" for row in rows)
    assert rows[-1]["event"] == "call_events_closed"


@pytest.mark.asyncio
async def test_latency_jsonl_dedupes_frames_and_marks_invalid_metric_values(tmp_path: Any) -> None:
    from pipecat.frames.frames import MetricsFrame, VADUserStoppedSpeakingFrame
    from pipecat.metrics.metrics import TTFBMetricsData

    from voice_agent.observability.metrics import reset, snapshot
    from voice_agent.observability.pipecat_latency import JsonlUserBotLatencyObserver

    reset()
    interruptions = 0

    def on_interruption() -> None:
        nonlocal interruptions
        interruptions += 1

    path = tmp_path / "latency.jsonl"
    observer = JsonlUserBotLatencyObserver(
        call_sid="CA123",
        trace_id="trace-1",
        jsonl_path=str(path),
        on_interruption=on_interruption,
    )

    metric_frame = MetricsFrame([TTFBMetricsData(processor="stt", model="m", value=-0.49)])
    await observer.on_push_frame(_pushed(metric_frame))
    await observer.on_push_frame(_pushed(metric_frame))
    observer._record_latency(observer, -0.49)  # noqa: SLF001

    rows = _read_jsonl(path)

    metric_rows = [row for row in rows if row["event"] == "pipecat_metric"]
    assert len(metric_rows) == 1
    assert metric_rows[0]["frame_id"] == metric_frame.id
    assert metric_rows[0]["source"] == "source"
    assert metric_rows[0]["destination"] == "destination"
    assert metric_rows[0]["direction"] == "DOWNSTREAM"
    assert metric_rows[0]["metric"]["physical_latency"] == {
        "valid": False,
        "invalid_reason": "negative_value",
    }

    latency_row = next(row for row in rows if row["event"] == "user_to_bot_latency")
    assert latency_row["latency_ms"] is None
    assert latency_row["physical_latency"]["valid"] is False
    assert "turn_latency_ms" not in snapshot()
    observer._record_first_bot_speech(observer, math.nan)  # noqa: SLF001
    rows = _read_jsonl(path)
    first_speech_row = next(row for row in rows if row["event"] == "first_bot_speech_latency")
    assert first_speech_row["latency_seconds"] is None
    assert first_speech_row["physical_latency"] == {
        "valid": False,
        "invalid_reason": "non_finite_value",
        "raw_invalid_value": "nan",
    }

    vad_frame = VADUserStoppedSpeakingFrame(stop_secs=0.5)
    await observer.on_push_frame(_pushed(vad_frame))
    await observer.on_push_frame(_pushed(vad_frame))
    rows = _read_jsonl(path)
    assert len([row for row in rows if row["event"] == "vad_user_stopped_speaking"]) == 1
    assert interruptions == 0


def test_latency_breakdown_does_not_export_generated_chronology(tmp_path: Any) -> None:
    from pipecat.observers.user_bot_latency_observer import (
        LatencyBreakdown,
        TTFBBreakdownMetrics,
    )

    from voice_agent.observability.pipecat_latency import JsonlUserBotLatencyObserver

    path = tmp_path / "latency.jsonl"
    observer = JsonlUserBotLatencyObserver(
        call_sid="CA123",
        trace_id="trace-1",
        jsonl_path=str(path),
    )
    breakdown = LatencyBreakdown(
        ttfb=[
            TTFBBreakdownMetrics(
                processor="stt",
                model="m",
                start_time=10.0,
                duration_secs=0.1,
            )
        ]
    )

    observer._record_breakdown(observer, breakdown)  # noqa: SLF001

    row = _read_jsonl(path)[0]
    assert row["event"] == "latency_breakdown"
    assert row["chronological_events_generated"] is False
    assert "TextAggregationMetrics duration can restart" in row["measurement_notes"][1]
    assert "chronological_events" not in row
    assert row["breakdown"]["ttfb"][0]["physical_latency"] == {"valid": True}


@pytest.mark.asyncio
async def test_call_event_observer_records_transcript_tts_audio_metadata_and_close(
    tmp_path: Any,
) -> None:
    from pipecat.frames.frames import (
        EndFrame,
        OutputAudioRawFrame,
        TranscriptionFrame,
        TTSSpeakFrame,
    )

    from voice_agent.observability.call_events import JsonlCallEventObserver

    path = tmp_path / "calls" / "CA123.jsonl"
    tts = _Processor("tts")
    observer = JsonlCallEventObserver(
        call_sid="CA123",
        trace_id="trace-1",
        jsonl_path=path,
        tts_processor=tts,
    )

    await observer.on_pipeline_started()
    await observer.on_push_frame(
        _pushed(
            TranscriptionFrame(
                text="quero validar o agente",
                user_id="caller",
                timestamp="2026-09-21T18:14:00Z",
                finalized=True,
                result={"is_final": True},
            )
        )
    )
    await observer.on_push_frame(_pushed(TTSSpeakFrame("resposta do agente")))
    audio_frame = OutputAudioRawFrame(audio=b"\x00\x00" * 160, sample_rate=16000, num_channels=1)
    audio_frame.metadata = {"source": "prerecorded", "clip": "greetings"}
    await observer.on_push_frame(_pushed(audio_frame, source=tts))
    await observer.on_push_frame(_pushed(EndFrame(reason="done")))
    rows_before_close = _read_jsonl(path)
    assert "call_events_closed" not in [row["event"] for row in rows_before_close]
    observer.close("finally")

    rows = _read_jsonl(path)
    assert [row["event"] for row in rows] == [
        "call_events_opened",
        "pipeline_started",
        "user_transcription_final",
        "tts_speak_requested",
        "audio_generated",
        "pipeline_end",
        "audio_generated_summary",
        "call_events_closed",
    ]
    assert rows[2]["text"] == "quero validar o agente"
    assert rows[2]["provider_is_final"] is True
    assert rows[3]["text"] == "resposta do agente"
    assert rows[3]["generated"] is True
    assert rows[3]["played"] is False
    assert rows[4]["media_source"] == "prerecorded"
    assert rows[4]["clip"] == "greetings"
    assert rows[4]["played"] is False
    assert rows[4]["audio"]["bytes"] == 320
    assert rows[4]["audio"]["duration_ms_estimate"] == 10.0
    assert rows[4]["audio"]["is_non_silent"] is False
    assert rows[6]["audio"]["chunks"] == 1
    assert rows[-1]["reason"] == "finally"


@pytest.mark.asyncio
async def test_call_event_observer_records_empty_response_recovery_text_without_llm_content(
    tmp_path: Any,
) -> None:
    from pipecat.frames.frames import EndFrame, LLMFullResponseStartFrame, TextFrame

    from voice_agent.observability.call_events import JsonlCallEventObserver

    path = tmp_path / "calls" / "CA123.jsonl"
    tts = _Processor("tts")
    observer = JsonlCallEventObserver(
        call_sid="CA123", trace_id="trace-1", jsonl_path=path, tts_processor=tts
    )
    recovery = TextFrame("Vou seguir com uma resposta breve.")
    recovery.metadata = {"source": "empty_response_recovery", "kind": "llm_empty_response"}

    await observer.on_push_frame(_pushed(LLMFullResponseStartFrame()))
    await observer.on_process_frame(_processed(recovery, processor=tts))
    await observer.on_push_frame(_pushed(recovery, source=tts))
    await observer.on_push_frame(_pushed(EndFrame(reason="done")))

    rows = _read_jsonl(path)
    events = [row["event"] for row in rows]

    assert events.count("tts_speak_requested") == 1
    assert "llm_first_content" not in events
    notice = next(row for row in rows if row["event"] == "tts_speak_requested")
    assert notice["text"] == "Vou seguir com uma resposta breve."
    assert notice["media_source"] == "empty_response_recovery"
    assert notice["frame_metadata"] == {
        "source": "empty_response_recovery",
        "kind": "llm_empty_response",
    }
    assert notice["generated"] is True
    assert notice["sent"] is False
    assert not getattr(observer, "_pending_speak_owners", ())


@pytest.mark.asyncio
async def test_call_event_observer_records_unique_turn_markers(tmp_path: Any) -> None:
    from pipecat.frames.frames import (
        LLMFullResponseStartFrame,
        LLMTextFrame,
        OutputAudioRawFrame,
        TextFrame,
        TTSTextFrame,
        UserStoppedSpeakingFrame,
        VADUserStartedSpeakingFrame,
        VADUserStoppedSpeakingFrame,
    )

    from voice_agent.observability.call_events import JsonlCallEventObserver

    path = tmp_path / "calls" / "CA123.jsonl"
    tts = _Processor("tts")
    observer = JsonlCallEventObserver(
        call_sid="CA123", trace_id="trace-1", jsonl_path=path, tts_processor=tts
    )

    await observer.on_push_frame(_pushed(VADUserStartedSpeakingFrame(start_secs=0.1)))
    await observer.on_push_frame(_pushed(VADUserStoppedSpeakingFrame(stop_secs=0.5)))
    await observer.on_push_frame(_pushed(UserStoppedSpeakingFrame()))
    await observer.on_push_frame(_pushed(LLMFullResponseStartFrame()))
    await observer.on_push_frame(_pushed(LLMTextFrame("")))
    await observer.on_push_frame(_pushed(LLMTextFrame("primeiro token")))
    await observer.on_push_frame(_pushed(LLMTextFrame("segundo token")))
    await observer.on_push_frame(_pushed(TextFrame("generic text is not tts")))
    await observer.on_push_frame(_pushed(TTSTextFrame("frase final", aggregated_by="sentence")))
    await observer.on_push_frame(
        _pushed(
            OutputAudioRawFrame(audio=b"\x00\x00" * 80, sample_rate=16000, num_channels=1),
            source=tts,
        )
    )
    await observer.on_push_frame(
        _pushed(
            OutputAudioRawFrame(audio=b"\x00\x00\x01\x00", sample_rate=16000, num_channels=1),
            source=tts,
        )
    )

    rows = _read_jsonl(path)
    events = [row["event"] for row in rows]

    assert events.count("vad_user_started") == 1
    assert events.count("vad_user_stopped") == 1
    assert events.count("user_turn_stopped") == 1
    assert events.count("llm_response_started") == 1
    assert events.count("llm_first_content") == 1
    assert events.count("tts_text_final") == 1
    assert events.count("audio_generated") == 1
    assert events.count("first_non_silent_audio_generated") == 1
    assert "tts_text_generated" not in events
    assert all(row.get("text") != "generic text is not tts" for row in rows)
    assert next(row for row in rows if row["event"] == "llm_first_content")["text"] == (
        "primeiro token"
    )
    assert next(row for row in rows if row["event"] == "audio_generated")["audio"][
        "is_non_silent"
    ] is False
    assert next(row for row in rows if row["event"] == "first_non_silent_audio_generated")[
        "audio"
    ]["is_non_silent"] is True
    assert {row["turn_id"] for row in rows if "turn_id" in row} == {1}
    assert next(row for row in rows if row["event"] == "tts_text_final")["response_id"] == 1


@pytest.mark.asyncio
async def test_call_event_observer_distinguishes_generated_from_sent_audio(tmp_path: Any) -> None:
    from pipecat.frames.frames import OutputAudioRawFrame, TTSStartedFrame

    from voice_agent.observability.call_events import JsonlCallEventObserver

    tts = _Processor("tts")
    output = _Processor("transport.output")
    audio_buffer = _Processor("audio_buffer")
    path = tmp_path / "calls" / "CA123.jsonl"
    observer = JsonlCallEventObserver(
        call_sid="CA123",
        trace_id="trace-1",
        jsonl_path=path,
        output_processor=output,
        tts_processor=tts,
    )
    audio_frame = OutputAudioRawFrame(audio=b"\x00\x00\x01\x00", sample_rate=16000, num_channels=1)
    started = TTSStartedFrame(context_id="ctx-1")
    started.metadata = {"source": "prerecorded", "clip": "greetings"}

    await observer.on_push_frame(_pushed(audio_frame, source=tts))
    await observer.on_push_frame(_pushed(started, source=output))
    await observer.on_push_frame(_pushed(audio_frame, source=output))
    await observer.on_push_frame(_pushed(audio_frame, source=output))
    await observer.on_push_frame(_pushed(audio_frame, source=audio_buffer))
    observer.close("finally")

    rows = _read_jsonl(path)
    events = [row["event"] for row in rows]

    assert events.count("audio_generated") == 1
    assert events.count("audio_sent") == 1
    assert events.count("first_non_silent_audio_sent") == 1
    assert events.count("audio_sent_summary") == 1
    assert next(row for row in rows if row["event"] == "audio_generated")["sent"] is False
    assert next(row for row in rows if row["event"] == "audio_sent")["sent"] is True
    assert next(row for row in rows if row["event"] == "audio_sent")["clip"] == "greetings"
    assert next(row for row in rows if row["event"] == "audio_sent")["context_id"] == "ctx-1"
    assert next(row for row in rows if row["event"] == "audio_sent_summary")["audio"][
        "chunks"
    ] == 1


@pytest.mark.asyncio
async def test_call_event_observer_dedupes_bot_speaking_broadcast_siblings(tmp_path: Any) -> None:
    from pipecat.frames.frames import BotStartedSpeakingFrame, BotStoppedSpeakingFrame

    from voice_agent.observability.call_events import JsonlCallEventObserver

    path = tmp_path / "calls" / "CA123.jsonl"
    observer = JsonlCallEventObserver(call_sid="CA123", trace_id="trace-1", jsonl_path=path)

    first_started = BotStartedSpeakingFrame()
    second_started = BotStartedSpeakingFrame()
    first_started.broadcast_sibling_id = second_started.id
    second_started.broadcast_sibling_id = first_started.id
    first_stopped = BotStoppedSpeakingFrame()
    second_stopped = BotStoppedSpeakingFrame()
    first_stopped.broadcast_sibling_id = second_stopped.id
    second_stopped.broadcast_sibling_id = first_stopped.id

    await observer.on_push_frame(_pushed(first_started))
    await observer.on_push_frame(_pushed(second_started))
    await observer.on_push_frame(_pushed(first_stopped))
    await observer.on_push_frame(_pushed(second_stopped))

    events = [row["event"] for row in _read_jsonl(path)]
    assert events.count("bot_started_speaking") == 1
    assert events.count("bot_stopped_speaking") == 1


@pytest.mark.asyncio
async def test_call_event_observer_dedupes_broadcast_user_turn_frames_in_inverted_order(
    tmp_path: Any,
) -> None:
    from pipecat.frames.frames import (
        UserStoppedSpeakingFrame,
        VADUserStartedSpeakingFrame,
        VADUserStoppedSpeakingFrame,
    )

    from voice_agent.observability.call_events import JsonlCallEventObserver

    path = tmp_path / "calls" / "CA123.jsonl"
    observer = JsonlCallEventObserver(call_sid="CA123", trace_id="trace-1", jsonl_path=path)

    first_start, second_start = _broadcast_siblings(
        VADUserStartedSpeakingFrame(start_secs=0.1),
        VADUserStartedSpeakingFrame(start_secs=0.1),
    )
    first_stop, second_stop = _broadcast_siblings(
        VADUserStoppedSpeakingFrame(stop_secs=0.5),
        VADUserStoppedSpeakingFrame(stop_secs=0.5),
    )
    first_turn_stop, second_turn_stop = _broadcast_siblings(
        UserStoppedSpeakingFrame(),
        UserStoppedSpeakingFrame(),
    )

    await observer.on_push_frame(_pushed(second_start))
    await observer.on_push_frame(_pushed(first_start))
    await observer.on_push_frame(_pushed(second_stop))
    await observer.on_push_frame(_pushed(first_stop))
    await observer.on_push_frame(_pushed(second_turn_stop))
    await observer.on_push_frame(_pushed(first_turn_stop))

    rows = _read_jsonl(path)
    events = [row["event"] for row in rows]

    assert events.count("vad_user_started") == 1
    assert events.count("vad_user_stopped") == 1
    assert events.count("user_turn_stopped") == 1
    assert [row["turn_id"] for row in rows if row["event"] == "vad_user_started"] == [1]
    assert {row["turn_id"] for row in rows if "turn_id" in row} == {1}


@pytest.mark.asyncio
async def test_call_event_observer_keeps_distinct_broadcast_user_turns(tmp_path: Any) -> None:
    from pipecat.frames.frames import (
        UserStoppedSpeakingFrame,
        VADUserStartedSpeakingFrame,
        VADUserStoppedSpeakingFrame,
    )

    from voice_agent.observability.call_events import JsonlCallEventObserver

    path = tmp_path / "calls" / "CA123.jsonl"
    observer = JsonlCallEventObserver(call_sid="CA123", trace_id="trace-1", jsonl_path=path)

    turn_one_start = _broadcast_siblings(
        VADUserStartedSpeakingFrame(start_secs=0.1),
        VADUserStartedSpeakingFrame(start_secs=0.1),
    )
    turn_one_stop = _broadcast_siblings(
        VADUserStoppedSpeakingFrame(stop_secs=0.5),
        VADUserStoppedSpeakingFrame(stop_secs=0.5),
    )
    turn_one_done = _broadcast_siblings(UserStoppedSpeakingFrame(), UserStoppedSpeakingFrame())
    turn_two_start = _broadcast_siblings(
        VADUserStartedSpeakingFrame(start_secs=1.1),
        VADUserStartedSpeakingFrame(start_secs=1.1),
    )
    turn_two_stop = _broadcast_siblings(
        VADUserStoppedSpeakingFrame(stop_secs=1.8),
        VADUserStoppedSpeakingFrame(stop_secs=1.8),
    )
    turn_two_done = _broadcast_siblings(UserStoppedSpeakingFrame(), UserStoppedSpeakingFrame())

    for pair in (
        turn_one_start,
        turn_one_stop,
        turn_one_done,
        turn_two_start,
        turn_two_stop,
        turn_two_done,
    ):
        for frame in pair:
            await observer.on_push_frame(_pushed(frame))

    rows = _read_jsonl(path)
    events = [row["event"] for row in rows]

    assert events.count("vad_user_started") == 2
    assert events.count("vad_user_stopped") == 2
    assert events.count("user_turn_stopped") == 2
    assert [row["turn_id"] for row in rows if row["event"] == "vad_user_started"] == [1, 2]
    assert {row["turn_id"] for row in rows if "turn_id" in row} == {1, 2}


def test_default_call_events_path_uses_safe_call_sid() -> None:
    from voice_agent.observability.call_events import default_call_events_path

    assert str(default_call_events_path("../../CA 123")).endswith("logs/calls/.._.._CA_123.jsonl")

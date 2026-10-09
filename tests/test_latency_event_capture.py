"""Offline contracts for response identity and observed latency milestones."""

from __future__ import annotations

import asyncio
import json
import time

import pytest
from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import (
    AggregatedTextFrame,
    BotStoppedSpeakingFrame,
    FunctionCallCancelFrame,
    FunctionCallFromLLM,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallResultProperties,
    FunctionCallsStartedFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    OutputAudioRawFrame,
    TextFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import FrameProcessed, FramePushed
from pipecat.processors.frame_processor import FrameDirection

from voice_agent.observability.call_events import JsonlCallEventObserver


class _Processor:
    def __init__(self, name="test", clock=None):
        self.name = name
        self.clock = clock

    def get_clock(self):
        return self.clock


def _push(frame, source=None, timestamp=1):
    return FramePushed(
        source=source or _Processor(), destination=_Processor(), frame=frame,
        direction=FrameDirection.DOWNSTREAM, timestamp=timestamp,
    )


def _process(frame, processor):
    return FrameProcessed(
        processor=processor, frame=frame, direction=FrameDirection.DOWNSTREAM, timestamp=1,
    )


def _audio(context_id=None, silent=False):
    return TTSAudioRawFrame(
        audio=(b"\x00\x00" if silent else b"\x01\x00") * 80,
        sample_rate=8000, num_channels=1, context_id=context_id,
    )


def _observer(tmp_path, **kwargs):
    events = []
    tts, output = _Processor("tts"), _Processor("output")
    observer = JsonlCallEventObserver(
        call_sid="CA-latency", trace_id="trace-latency", jsonl_path=tmp_path / "events.jsonl",
        tts_processor=tts, output_processor=output, on_event=events.append, **kwargs,
    )
    return observer, events, tts, output


async def _tts_start(observer, tts, context_id, text="sentence", standalone=False):
    anchor = AggregatedTextFrame(
        text, aggregated_by="sentence", context_id=context_id,
        raw_text=text if standalone else None,
    )
    anchor.will_be_spoken = True
    await observer.on_push_frame(_push(anchor, source=tts))
    await observer.on_push_frame(_push(TTSStartedFrame(context_id=context_id), source=tts))


async def _llm(observer, tts, context_id):
    start = LLMFullResponseStartFrame()
    await observer.on_push_frame(_push(start))
    await observer.on_before_tts_process_frame(tts, start)
    await observer.on_process_frame(_process(start, tts))
    await observer.on_push_frame(_push(start, source=tts))
    await observer.on_tts_request(tts, context_id, "not retained")
    await _tts_start(observer, tts, context_id)
    return start


@pytest.mark.asyncio
async def test_buffered_audio_and_end_keep_original_response_after_next_llm(tmp_path):
    observer, events, tts, output = _observer(tmp_path)
    await _llm(observer, tts, "first")
    ending = LLMFullResponseEndFrame()
    await observer.on_push_frame(_push(ending))
    await observer.on_push_frame(_push(TTSStartedFrame(context_id="first"), source=output))
    await _llm(observer, tts, "second")
    await observer.on_push_frame(_push(_audio("first"), source=tts))
    await observer.on_push_frame(_push(_audio("first"), source=output))
    await observer.on_push_frame(_push(ending, source=output))

    for name in ("audio_generated", "audio_sent", "llm_response_output_finished"):
        event = next(item for item in events if item["event"] == name)
        assert (event["speech_id"], event["response_id"]) == ("llm-1", 1)
    assert [item["speech_id"] for item in events if item["event"] == "tts_request"] == [
        "llm-1", "llm-2",
    ]


@pytest.mark.asyncio
async def test_standalone_and_greeting_do_not_inherit_llm_identity(tmp_path):
    observer, events, tts, output = _observer(tmp_path)
    await _llm(observer, tts, "llm-context")
    await observer.on_push_frame(_push(LLMFullResponseEndFrame(), source=tts))
    plain = TextFrame("idle warning")
    # A generic text event elsewhere is not sufficient evidence of TTS intent.
    await observer.on_push_frame(_push(plain))
    assert not [item for item in events if item["event"] == "tts_speak_requested"]
    await observer.on_before_tts_process_frame(tts, plain)
    await observer.on_process_frame(_process(plain, tts))
    await observer.on_tts_request(tts, "idle-context", "idle warning")
    await _tts_start(observer, tts, "idle-context", "idle warning")
    await observer.on_push_frame(_push(_audio("idle-context"), source=output))
    observer.write_lifecycle("greeting_queued", clip="greeting", source="greeting")
    await observer.on_push_frame(
        _push(_audio("greeting-CA-latency"), source=output)
    )
    sent = [item for item in events if item["event"] == "audio_sent"]
    assert [item["speech_id"] for item in sent] == ["speak-1", "greeting-1"]
    assert all(item["response_id"] == 0 for item in sent)


@pytest.mark.asyncio
async def test_speak_frame_observed_and_processed_only_creates_one_response(tmp_path):
    observer, events, tts, _ = _observer(tmp_path)
    speak = TTSSpeakFrame("announcement")
    await observer.on_push_frame(_push(speak))
    await observer.on_before_tts_process_frame(tts, speak)
    await observer.on_process_frame(_process(speak, tts))
    await observer.on_tts_request(tts, "standalone", "announcement")
    await _tts_start(observer, tts, "standalone", "announcement", standalone=True)
    requests = [item for item in events if item["event"] == "tts_speak_requested"]
    assert len(requests) == 1
    assert requests[0]["speech_id"] == "speak-1"
    assert next(item for item in events if item["event"] == "tts_request")["speech_id"] == "speak-1"


@pytest.mark.asyncio
async def test_request_callback_waits_for_causal_parent_in_observer_queue(tmp_path):
    observer, events, tts, _ = _observer(tmp_path)
    start = LLMFullResponseStartFrame()
    await observer.on_before_tts_process_frame(tts, start)
    # The scheduled provider callback may run before its observer has consumed
    # the source frame. Do not emit an invented latest-response attribution.
    await observer.on_tts_request(tts, "early-callback", "Olá")
    assert not [item for item in events if item["event"] == "tts_request"]
    await observer.on_push_frame(_push(start))
    names = [item["event"] for item in events]
    assert names.index("llm_response_started") < names.index("tts_request")
    request = next(item for item in events if item["event"] == "tts_request")
    assert request["speech_id"] == "llm-1"
    assert request["causal_frame_id"] == start.id
    assert "text" not in request


@pytest.mark.asyncio
async def test_raw_output_fallback_and_unknown_late_context_are_explicit(tmp_path):
    observer, events, tts, output = _observer(tmp_path)
    await _llm(observer, tts, "known")
    await observer.on_push_frame(_push(TTSStartedFrame(context_id="known"), source=output))
    await observer.on_push_frame(_push(OutputAudioRawFrame(
        audio=b"\x01\x00", sample_rate=8000, num_channels=1,
    ), source=output))
    late = TTSStartedFrame(context_id="unrecognized-old-context")
    await observer.on_push_frame(_push(late, source=tts))
    await observer.on_push_frame(_push(late, source=output))
    await observer.on_push_frame(_push(_audio("unrecognized-old-context"), source=output))
    sent = [item for item in events if item["event"] == "audio_sent"]
    assert sent[0]["speech_id"] == "llm-1"
    assert sent[1]["speech_id"].startswith("unknown-")
    assert sent[1]["correlation"] == "unattributed"
    assert sent[1]["response_id"] == 0


@pytest.mark.asyncio
async def test_tools_keep_owner_and_never_capture_arguments_or_results(tmp_path):
    observer, events, tts, _ = _observer(tmp_path)
    await _llm(observer, tts, "first")
    await observer.on_push_frame(_push(FunctionCallsStartedFrame(function_calls=[
        FunctionCallFromLLM(
            function_name="search", tool_call_id="tool-1",
            arguments={"secret": "sensitive"}, context=None,
        ),
    ])))
    await _llm(observer, tts, "second")
    await observer.on_push_frame(_push(FunctionCallInProgressFrame(
        function_name="search", tool_call_id="tool-1", arguments={"secret": "sensitive"},
    )))
    for is_final in (False, True):
        await observer.on_push_frame(_push(FunctionCallResultFrame(
            function_name="search", tool_call_id="tool-1", arguments={"secret": "sensitive"},
            result="private result", properties=FunctionCallResultProperties(is_final=is_final),
        )))
    await observer.on_push_frame(_push(FunctionCallCancelFrame(
        function_name="search", tool_call_id="tool-1",
    )))
    tools = [item for item in events if item["event"].startswith("tool_")]
    assert len(tools) == 4
    assert {item["speech_id"] for item in tools} == {"llm-1"}
    assert [item["is_final"] for item in tools if item["event"] == "tool_finished"] == [False, True]
    assert "sensitive" not in json.dumps(tools)
    assert "private result" not in (tmp_path / "events.jsonl").read_text()


@pytest.mark.asyncio
async def test_broadcast_siblings_and_repeated_hops_are_deduplicated(tmp_path):
    observer, events, _, output = _observer(tmp_path)
    for frame_type in (
        VADUserStartedSpeakingFrame, VADUserStoppedSpeakingFrame,
        UserStoppedSpeakingFrame, InterruptionFrame,
    ):
        first, second = frame_type(), frame_type()
        first.broadcast_sibling_id = second.id
        second.broadcast_sibling_id = first.id
        await observer.on_push_frame(_push(first))
        await observer.on_push_frame(_push(second))
        await observer.on_push_frame(_push(first, source=output))
    for name in ("vad_user_started", "vad_user_stopped", "user_turn_stopped", "interruption"):
        matching = [item for item in events if item["event"] == name]
        assert len(matching) == 1
        assert matching[0]["turn_id"] == 1


@pytest.mark.asyncio
async def test_chunk_telemetry_is_live_only_and_non_silent_marker_is_once(tmp_path):
    observer, events, tts, output = _observer(tmp_path)
    await _llm(observer, tts, "audio")
    for silent in (True, False, False):
        frame = _audio("audio", silent=silent)
        for processor in (tts, output, output):
            await observer.on_push_frame(_push(frame, source=processor))
    await observer.on_push_frame(_push(BotStoppedSpeakingFrame(), source=output))
    await observer.on_push_frame(_push(TTSStoppedFrame(context_id="audio"), source=output))
    observer.close()
    assert sum(item["event"] == "audio_chunk_sent" for item in events) == 3
    assert sum(item["event"] == "first_non_silent_audio_sent" for item in events) == 1
    assert "audio_chunk_" not in (tmp_path / "events.jsonl").read_text()
    stopped = next(item for item in events if item["event"] == "bot_stopped_speaking")
    assert stopped["speech_id"] == "llm-1"
    assert stopped["final_response_boundary"] is False
    finished = next(item for item in events if item["event"] == "tts_output_finished")
    assert finished["speech_id"] == "llm-1"


@pytest.mark.asyncio
async def test_frame_origin_clock_excludes_observer_queue_delay(tmp_path):
    observer, events, _, _ = _observer(tmp_path)
    clock = SystemClock()
    clock.start()
    processor = _Processor(clock=clock)
    frame = LLMFullResponseStartFrame()
    origin = time.monotonic_ns()
    queued = _push(frame, source=processor, timestamp=clock.get_time())
    # Emulate an observer worker that is behind the pipeline's frame queue.
    time.sleep(0.02)
    await observer.on_push_frame(queued)
    event = next(item for item in events if item["event"] == "llm_response_started")
    assert event["clock_source"] == "pipecat_frame_timestamp"
    assert abs(event["monotonic_ns"] - origin) < 2_000_000
    assert event["observed_monotonic_ns"] - event["monotonic_ns"] >= 15_000_000


def test_sink_survives_log_failure_and_sink_failure_does_not_stop_logging(tmp_path):
    bad_parent = tmp_path / "file"
    bad_parent.write_text("not a directory")
    events = []
    observer = JsonlCallEventObserver(
        call_sid="CA", trace_id="trace", jsonl_path=bad_parent / "events.jsonl",
        on_event=events.append,
    )
    observer.write_lifecycle("custom", secret="redacted")
    assert events[-1]["event"] == "custom"
    assert events[-1]["secret"] == "<redacted>"

    def broken_sink(event):
        raise RuntimeError("do not break the pipeline")

    good_path = tmp_path / "good.jsonl"
    observer = JsonlCallEventObserver(
        call_sid="CA", trace_id="trace", jsonl_path=good_path, on_event=broken_sink,
    )
    observer.close()
    assert json.loads(good_path.read_text().splitlines()[-1])["event"] == "call_events_closed"


@pytest.mark.asyncio
async def test_correlation_state_is_bounded(tmp_path):
    observer, _, tts, output = _observer(tmp_path, max_frames=4)
    for number in range(20):
        await _llm(observer, tts, str(number))
        await observer.on_push_frame(_push(_audio(str(number)), source=output))
    for mapping in (
        observer._frame_owners, observer._context_owners, observer._turn_markers,
        observer._unknown_owners, observer._frame_stage_keys,
    ):
        assert len(mapping) <= 4


@pytest.mark.asyncio
@pytest.mark.parametrize("speak_position", ["after_llm", "inside_llm", "before_llm_text"])
@pytest.mark.parametrize("aggregation_mode", ["sentence", "token"])
@pytest.mark.parametrize("utterance", ["Olá!", "Olá"])
async def test_real_pipecat_observer_queue_handles_fast_tts_and_slow_output(
    tmp_path, speak_position, aggregation_mode, utterance,
):
    from pipecat.frames.frames import EndFrame
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.runner import PipelineRunner
    from pipecat.pipeline.task import PipelineParams, PipelineTask
    from pipecat.processors.frame_processor import FrameProcessor
    from pipecat.services.tts_service import TextAggregationMode, TTSService, TTSSettings

    from voice_agent.observability.latency_viz import ResponseLatencyVisualizer

    spoken_contexts = {}

    class FastTTS(TTSService):
        def __init__(self):
            super().__init__(
                sample_rate=8000, push_start_frame=True, push_stop_frames=True,
                settings=TTSSettings(model="offline", voice=None, language=None),
                text_aggregation_mode=TextAggregationMode(aggregation_mode),
            )
            self.semantic_owner = None
            self.round_number = 0

        async def process_frame(self, frame, direction):
            previous = self.semantic_owner
            if isinstance(frame, LLMFullResponseStartFrame):
                self.round_number += 1
                self.semantic_owner = f"llm-{self.round_number}"
            elif isinstance(frame, TTSSpeakFrame):
                self.semantic_owner = "speak-1"
            await super().process_frame(frame, direction)
            if isinstance(frame, TTSSpeakFrame):
                self.semantic_owner = previous

        async def run_tts(self, text, context_id):
            # Independent oracle from the provider's synchronous processing.
            spoken_contexts[context_id] = self.semantic_owner
            yield _audio(context_id)

    class SlowOutput(FrameProcessor):
        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            if isinstance(frame, TTSAudioRawFrame):
                await asyncio.sleep(0.005)
            await self.push_frame(frame, direction)

    events, reports = [], []
    visualizer = ResponseLatencyVisualizer(
        call_sid="CA-queue", enabled=False, on_report=reports.append,
    )

    def consume(event):
        events.append(event)
        visualizer.on_event(event)

    tts, output = FastTTS(), SlowOutput()
    observer = JsonlCallEventObserver(
        call_sid="CA-queue", trace_id="trace", jsonl_path=tmp_path / "queued.jsonl",
        tts_processor=tts, output_processor=output, on_event=consume,
    )
    tts.event_handler("on_tts_request")(observer.on_tts_request)
    tts.event_handler("on_before_process_frame")(observer.on_before_tts_process_frame)
    task = PipelineTask(
        Pipeline([tts, output]), observers=[observer],
        params=PipelineParams(audio_out_sample_rate=8000),
    )
    first_response = [
        LLMFullResponseStartFrame(), LLMTextFrame(utterance), LLMFullResponseEndFrame(),
    ]
    first_response.insert(
        {"after_llm": 3, "inside_llm": 2, "before_llm_text": 1}[speak_position],
        TTSSpeakFrame(utterance),
    )
    await task.queue_frames([
        *first_response,
        LLMFullResponseStartFrame(), LLMTextFrame("Second sentence."), LLMFullResponseEndFrame(),
        EndFrame(),
    ])
    await asyncio.wait_for(PipelineRunner(handle_sigint=False).run(task), timeout=10)
    observer.close()
    sent = [item for item in events if item["event"] == "audio_sent"]
    assert len(sent) == 3
    for event in sent:
        assert event["speech_id"] == spoken_contexts[event["context_id"]]
    requests = [item for item in events if item["event"] == "tts_request"]
    assert len(requests) == 3
    for event in requests:
        assert event["speech_id"] == spoken_contexts[event["context_id"]]
    assert all(item["clock_source"] == "pipecat_frame_timestamp" for item in sent)
    assert {(item["speech_id"], item["phase"]) for item in reports} == {
        (speech, phase)
        for speech in ("llm-1", "speak-1", "llm-2")
        for phase in ("first_audio", "completed")
    }
    for report in reports:
        if report["phase"] == "completed":
            assert report["audio"]["chunks_sent"] == 1
            assert report["audio"]["duration_ms"] == 10
        assert sum(stage["duration_ms"] for stage in report["stages"]) == pytest.approx(
            report["first_audio_ms"]
        )

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    EndFrame,
    Frame,
    LLMFullResponseStartFrame,
    OutputAudioRawFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSTextFrame,
)
from pipecat.observers.base_observer import FrameProcessed, FramePushed
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from voice_agent.observability.call_events import JsonlCallEventObserver
from voice_agent.processors.runtime_frames import OutputEpoch, SampleIndex
from voice_agent.processors.stt_input_capture import SentAudioCaptureProcessor
from voice_agent.processors.tts_leading_silence import TTSLeadingSilenceProcessor
from voice_agent.transports.playback_ledger import (
    PlaybackEvidenceLedger,
    SampleRange,
    SpanAction,
    SpanKind,
)


def _pcm(*samples: int) -> bytes:
    return struct.pack(f"<{len(samples)}h", *samples)


def _push(frame: Frame, source: FrameProcessor) -> FramePushed:
    return FramePushed(
        source=source, destination=FrameProcessor(name="sink"), frame=frame,
        direction=FrameDirection.DOWNSTREAM, timestamp=0,
    )


class ContextOutputAudioRawFrame(OutputAudioRawFrame):
    context_id: str = "reused-context"


@pytest.mark.asyncio
async def test_trimmed_samples_text_context_and_sent_spans_share_identity(tmp_path: Path) -> None:
    events: list[dict[str, object]] = []
    tts = FrameProcessor(name="tts")
    output_processor = FrameProcessor(name="output")
    observer = JsonlCallEventObserver(
        call_sid="CA123", trace_id="trace", jsonl_path=tmp_path / "events.jsonl",
        tts_processor=tts, output_processor=output_processor, on_event=events.append,
    )
    origin = LLMFullResponseStartFrame()
    origin.metadata["output_epoch"] = 7
    await observer.on_before_tts_process_frame(tts, origin)
    await observer.on_push_frame(_push(TTSStartedFrame(context_id="unused"), tts))
    await observer.on_process_frame(FrameProcessed(
        processor=tts, frame=origin, direction=FrameDirection.DOWNSTREAM, timestamp=0,
    ))
    await observer.on_push_frame(_push(origin, tts))
    await observer.on_tts_request(tts, "ctx", "not stored as request payload")
    await observer.on_push_frame(_push(TTSStartedFrame(context_id="ctx"), tts))
    await observer.on_push_frame(_push(TTSStartedFrame(context_id="ctx"), output_processor))

    trim = TTSLeadingSilenceProcessor(preroll_ms=2, enable_direct_mode=True)
    emitted: list[TTSAudioRawFrame] = []

    async def receive(frame, direction=FrameDirection.DOWNSTREAM) -> None:
        if isinstance(frame, TTSAudioRawFrame):
            emitted.append(frame)

    trim.push_frame = receive
    await trim.process_frame(TTSStartedFrame(context_id="ctx"), FrameDirection.DOWNSTREAM)
    for samples in ((0, 0, 0, 0), (0, 0, 0, 30, 40), (0, 0, 50)):
        audio = TTSAudioRawFrame(_pcm(*samples), 1000, 1, context_id="ctx")
        audio.metadata["output_epoch"] = 7
        await trim.process_frame(audio, FrameDirection.DOWNSTREAM)

    assert b"".join(frame.audio for frame in emitted) == _pcm(0, 0, 30, 40, 0, 0, 50)
    assert [(frame.metadata["tts_source_sample_start"],
             frame.metadata["tts_source_sample_end"],
             frame.metadata["tts_output_sample_start"],
             frame.metadata["tts_output_sample_end"]) for frame in emitted] == [
        (5, 9, 0, 4), (9, 12, 4, 7),
    ]
    assert emitted[0].metadata["tts_trim_removed_samples"] == 5

    text = TTSTextFrame("speech", aggregated_by="word")
    text.context_id = "ctx"
    text.pts = 123
    await observer.on_push_frame(_push(text, tts))
    capture = SentAudioCaptureProcessor(directory=tmp_path / "capture", call_sid="CA123")
    for frame in emitted:
        await observer.on_push_frame(_push(frame, tts))
        output = OutputAudioRawFrame(frame.audio, 1000, 1)
        output.metadata = dict(frame.metadata)
        await observer.on_push_frame(_push(output, output_processor))
        await capture.process_frame(output, FrameDirection.DOWNSTREAM)
    await capture.process_frame(EndFrame(), FrameDirection.DOWNSTREAM)

    ledger = PlaybackEvidenceLedger(OutputEpoch(7))
    for start, end in ((0, 4), (4, 7)):
        created = ledger.record_generated(
            OutputEpoch(7), SampleRange(SampleIndex(start), SampleIndex(end)), SpanKind.CONTENT,
        )
        assert created.span_id is not None
        ledger.span_action(OutputEpoch(7), created.span_id, SpanAction.ENQUEUE)
        ledger.span_action(OutputEpoch(7), created.span_id, SpanAction.BEGIN_WRITE)
        ledger.span_action(OutputEpoch(7), created.span_id, SpanAction.SOCKET_SEND_SUCCEEDED)
    for span in ledger.snapshot().spans:
        observer.record_transport_span(span, context_id="ctx")

    spans = [event for event in events if event["event"] == "transport_span"]
    assert [(event["speech_id"], event["output_epoch"], event["sample_start"],
             event["sample_end"], event["sent"], event["played"]) for event in spans] == [
        ("llm-1", 7, 0, 4, True, False), ("llm-1", 7, 4, 7, True, False),
    ]
    timeline = (tmp_path / "capture" / "CA123-sent.frames.jsonl").read_text().splitlines()
    assert [(row["sample_start"], row["sample_end"], row["tts_source_sample_start"])
            for row in map(json.loads, timeline)] == [(0, 4, 5), (4, 7, 9)]
    assert next(event for event in events if event["event"] == "tts_text_final")[
        "alignment_available"
    ] is False

    assert all(not event["played"] for event in spans)
    await trim.cleanup()


@pytest.mark.asyncio
async def test_old_output_missing_alignment_and_secrets_are_not_promoted(tmp_path: Path) -> None:
    events: list[dict[str, object]] = []
    output_processor = FrameProcessor(name="output")
    observer = JsonlCallEventObserver(
        call_sid="CA123", trace_id="trace", jsonl_path=tmp_path / "events.jsonl",
        output_processor=output_processor, on_event=events.append,
    )
    observer.write_lifecycle("test_boundary", api_key="hidden-key", request={"token": "hidden"})
    observer._context_owners["old"] = {"speech_id": "old", "output_epoch": 2}
    ledger = PlaybackEvidenceLedger(OutputEpoch(3))
    created = ledger.record_generated(
        OutputEpoch(3), SampleRange(SampleIndex(0), SampleIndex(2)), SpanKind.CONTENT,
    )
    assert created.span_id is not None
    observer.record_transport_span(ledger.snapshot().spans[0], context_id="old")

    old_audio = TTSAudioRawFrame(_pcm(0, 30), 1000, 1, context_id="old")
    old_audio.metadata.update(output_epoch=2, api_key="hidden-key", request="hidden")
    await observer.on_push_frame(_push(old_audio, output_processor))
    await observer.on_push_frame(_push(BotStartedSpeakingFrame(), output_processor))
    text = TTSTextFrame("old word", aggregated_by="word")
    text.context_id = "old"
    await observer.on_push_frame(_push(text, output_processor))
    observer.close()

    raw = (tmp_path / "events.jsonl").read_text()
    assert "hidden-key" not in raw
    assert "not stored as request payload" not in raw
    span = next(event for event in events if event["event"] == "transport_span")
    assert span["correlation"] == "unattributed"
    assert span["speech_id"] is None
    assert span["sent"] is False and span["played"] is False
    local = next(event for event in events if event["event"] == "audio_sent")
    assert local["sent"] is False and local["played"] is False
    assert next(event for event in events if event["event"] == "bot_started_speaking")[
        "played"
    ] is False
    assert next(event for event in events if event["event"] == "tts_text_final")[
        "alignment_available"
    ] is False

    trim = TTSLeadingSilenceProcessor(preroll_ms=0, enable_direct_mode=True)
    emitted: list[TTSAudioRawFrame] = []

    async def receive(frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        if isinstance(frame, TTSAudioRawFrame):
            emitted.append(frame)

    trim.push_frame = receive
    await trim.process_frame(TTSStartedFrame(context_id="old"), FrameDirection.DOWNSTREAM)
    for epoch, samples in ((2, (0, 0)), (3, (30, 40))):
        audio = TTSAudioRawFrame(_pcm(*samples), 1000, 1, context_id="old")
        audio.metadata.update(output_epoch=epoch, authorization="hidden-key")
        await trim.process_frame(audio, FrameDirection.DOWNSTREAM)
    assert len(emitted) == 1
    assert emitted[0].audio == _pcm(30, 40)
    assert emitted[0].metadata["tts_origin_conflict"] is True
    assert "output_epoch" not in emitted[0].metadata
    assert emitted[0].metadata["tts_alignment_available"] is False
    capture = SentAudioCaptureProcessor(directory=tmp_path / "capture", call_sid="CA123")
    captured = OutputAudioRawFrame(emitted[0].audio, 1000, 1)
    captured.metadata = dict(emitted[0].metadata)
    await capture.process_frame(captured, FrameDirection.DOWNSTREAM)
    await capture.process_frame(EndFrame(), FrameDirection.DOWNSTREAM)
    timeline = (tmp_path / "capture" / "CA123-sent.frames.jsonl").read_text()
    assert "hidden-key" not in timeline
    assert "authorization" not in timeline
    assert json.loads(timeline)["tts_origin_conflict"] is True
    await trim.cleanup()


@pytest.mark.asyncio
async def test_unstamped_late_audio_after_context_reuse_has_no_invented_origin(
    tmp_path: Path,
) -> None:
    events: list[dict[str, object]] = []
    tts = FrameProcessor(name="tts")
    output = FrameProcessor(name="output")
    observer = JsonlCallEventObserver(
        call_sid="CA123", trace_id="trace", jsonl_path=tmp_path / "events.jsonl",
        tts_processor=tts, output_processor=output, on_event=events.append,
    )
    for epoch in (2, 3):
        start = LLMFullResponseStartFrame()
        start.metadata["output_epoch"] = epoch
        await observer.on_before_tts_process_frame(tts, start)
        await observer.on_push_frame(_push(start, tts))
        await observer.on_tts_request(tts, "reused-context", "private request text")

    requests = [event for event in events if event["event"] == "tts_request"]
    assert [(event["speech_id"], event["output_epoch"]) for event in requests] == [
        ("llm-1", 2), ("llm-2", 3),
    ]

    late_audio = ContextOutputAudioRawFrame(_pcm(30), 1000, 1)
    await observer.on_push_frame(_push(late_audio, output))

    observed = next(event for event in events if event["event"] == "audio_sent")
    assert observed["context_id"] == "reused-context"
    assert observed.get("speech_id") is None
    assert observed.get("output_epoch") is None
    assert observed["correlation"] == "unattributed"
    assert observed["sent"] is False
    assert observed["played"] is False


@pytest.mark.asyncio
async def test_stamped_late_audio_keeps_original_request_owner(tmp_path: Path) -> None:
    events: list[dict[str, object]] = []
    tts = FrameProcessor(name="tts")
    output = FrameProcessor(name="output")
    observer = JsonlCallEventObserver(
        call_sid="CA123", trace_id="trace", jsonl_path=tmp_path / "events.jsonl",
        tts_processor=tts, output_processor=output, on_event=events.append,
    )
    for epoch in (2, 3):
        start = LLMFullResponseStartFrame()
        start.metadata["output_epoch"] = epoch
        await observer.on_before_tts_process_frame(tts, start)
        await observer.on_push_frame(_push(start, tts))
        await observer.on_tts_request(tts, "reused-context", "private request text")

    late_audio = ContextOutputAudioRawFrame(_pcm(30), 1000, 1)
    late_audio.metadata["output_epoch"] = 2
    await observer.on_push_frame(_push(late_audio, output))

    observed = next(event for event in events if event["event"] == "audio_sent")
    assert (observed["speech_id"], observed["output_epoch"]) == ("llm-1", 2)
    assert observed["sent"] is False and observed["played"] is False

    ledger = PlaybackEvidenceLedger(OutputEpoch(2))
    ledger.record_generated(
        OutputEpoch(2), SampleRange(SampleIndex(0), SampleIndex(1)), SpanKind.CONTENT,
    )
    observer.record_transport_span(ledger.snapshot().spans[0], context_id="reused-context")
    span = next(event for event in events if event["event"] == "transport_span")
    assert (span["speech_id"], span["output_epoch"]) == ("llm-1", 2)
    assert span["sent"] is False and span["played"] is False

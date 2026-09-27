from __future__ import annotations

import json
from pathlib import Path

import anyio
import pytest
import runtime_turn_pipeline_providers
from pipecat.frames.frames import Frame, TranscriptionFrame, TTSAudioRawFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.services.openai.llm import OpenAILLMService
from runtime_turn_pipeline_audio import silence_frame, synthetic_voice_frame
from runtime_turn_pipeline_providers import ChatStream
from runtime_turn_pipeline_support import (
    build_runtime_pipeline,
    end_pipeline,
    start_pipeline,
)

from voice_agent.processors.call_continuation import (
    CallAwareLLMUserAggregator,
    ContinuationReceipt,
    OutputLease,
)
from voice_agent.processors.call_input_policy import InputIntent
from voice_agent.processors.output_lease_frames import TTSOutputLeaseStamper
from voice_agent.processors.response_unit_models import (
    PresentationTimeNs,
    PresentationTimeRange,
    SampleRateHz,
    SourceSampleIndex,
    SourceSampleRange,
    UnitAlignment,
)
from voice_agent.processors.response_unit_text import ResponseUnitIndex
from voice_agent.transports.playback_ledger import EvidenceState, LedgerStatus


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("second_text", "has_alignment", "expected_intent", "should_resume"),
    (
        ("aham", True, InputIntent.ACCOMPANIMENT, True),
        ("Quero remarcar a consulta", True, InputIntent.NEW_REQUEST, False),
        ("Pare", True, InputIntent.STOP, False),
        ("aham", False, InputIntent.AMBIGUOUS, False),
    ),
    ids=("false-cut", "new-intent", "stop", "missing-checkpoint"),
)
async def test_candidate_pipeline_resumes_only_after_policy_confirmed_false_cut(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    second_text: str,
    has_alignment: bool,
    expected_intent: InputIntent,
    should_resume: bool,
) -> None:
    from voice_agent import bot as bot_module

    monkeypatch.setattr(bot_module.SETTINGS, "cartesia_text_aggregation_mode", "sentence")
    monkeypatch.setattr(bot_module.SETTINGS, "cartesia_sample_rate", 8000)

    pcm_chunks = 0

    def synthetic_tts_chunk() -> bytes:
        nonlocal pcm_chunks
        pcm_chunks += 1
        sample_count = 3200 if pcm_chunks == 1 else 256
        return b"\xe8\x03" * sample_count

    monkeypatch.setattr(runtime_turn_pipeline_providers, "pcm_chunk", synthetic_tts_chunk)
    harness = await build_runtime_pipeline(
        monkeypatch,
        profile="mvp-core",
        transcript_texts=("Qual o horario da consulta?", second_text),
        acknowledgements=(True, True),
        call_events_dir=tmp_path,
    )

    async def complete_response(
        _service: OpenAILLMService,
        _context: LLMContext,
    ) -> ChatStream:
        return ChatStream(("Primeira resposta. ", "Segunda resposta."))

    monkeypatch.setattr(OpenAILLMService, "get_chat_completions", complete_response)
    invalidation_started = anyio.Event()
    input_policy_observed = anyio.Event()
    resumed_tts_requested = anyio.Event()
    resumed_requests: list[tuple[str, str, OutputLease]] = []
    first_lease: OutputLease | None = None
    alignment_recorded = False
    try:
        assert harness.session is not None
        assert harness.twilio_peer is not None
        stamper = next(
            processor
            for processor in harness.pipeline.processors
            if isinstance(processor, TTSOutputLeaseStamper)
        )
        user_aggregator = next(
            processor
            for processor in harness.pipeline.processors
            if isinstance(processor, CallAwareLLMUserAggregator)
        )

        harness.twilio_peer.pause_after_first_mark = True

        async def capture_tts_request(_service: FrameProcessor, context_id: str, text: str) -> None:
            lease = stamper._owners.get(context_id)
            if first_lease is None:
                return
            if (
                lease is not None
                and lease.generation == first_lease.generation
                and lease.output_epoch != first_lease.output_epoch
            ):
                resumed_requests.append((context_id, text, lease))
                resumed_tts_requested.set()

        async def add_synthetic_alignment(_processor: FrameProcessor, frame: Frame) -> None:
            nonlocal alignment_recorded
            if (
                alignment_recorded
                or not has_alignment
                or not isinstance(frame, TTSAudioRawFrame)
            ):
                return
            tracker = getattr(harness.coordinator, "response_recovery_tracker", None)
            if tracker is None or not tracker.units:
                return
            frame.metadata["voice_runtime_unit_alignment"] = UnitAlignment(
                owner=tracker.owner,
                unit_index=ResponseUnitIndex(0),
                text=tracker.units[0].text,
                source_samples=SourceSampleRange(
                    SourceSampleIndex(0),
                    SourceSampleIndex(128),
                ),
                pts=PresentationTimeRange(PresentationTimeNs(1), PresentationTimeNs(2)),
                sample_rate_hz=SampleRateHz(frame.sample_rate),
            )
            alignment_recorded = True

        async def observe_input_policy(_processor: FrameProcessor, frame: Frame) -> None:
            if isinstance(frame, TranscriptionFrame) and frame.text == second_text:
                input_policy_observed.set()

        stamper.add_event_handler("on_before_process_frame", add_synthetic_alignment)
        user_aggregator.add_event_handler("on_after_process_frame", observe_input_policy)
        tts = next(
            processor
            for processor in harness.pipeline.processors
            if getattr(processor, "__class__", type(processor)).__name__ == "CartesiaTTSService"
        )
        tts.add_event_handler("on_tts_request", capture_tts_request)

        previous_event_handler = harness.coordinator.on_event

        def capture_policy_decision(receipt: ContinuationReceipt) -> None:
            if previous_event_handler is not None:
                previous_event_handler(receipt)
            if receipt.event == "output_invalidated" and receipt.reason == "voice_started":
                invalidation_started.set()

        harness.coordinator.on_event = capture_policy_decision

        async with anyio.create_task_group() as task_group:
            await start_pipeline(harness, task_group)
            try:
                assert await harness.sockets.stt_connected.receive() == 0
                for sample_offset in range(0, 8 * 256, 256):
                    await harness.task.queue_frame(synthetic_voice_frame(sample_offset))
                for _silence_index in range(16):
                    await harness.task.queue_frame(silence_frame())
                _ = await harness.transcription_receive.receive()

                first_audio = await harness.output.audio_receive.receive()
                first_lease = harness.coordinator.output_lease_for_frame(first_audio)
                assert first_lease is not None
                mark_name: str | None = None
                with anyio.fail_after(8):
                    while mark_name is None:
                        message = json.loads(await harness.twilio_peer.wire_receive.receive())
                        if message.get("event") == "mark":
                            mark_name = message["mark"]["name"]
                mark_reference = harness.session.observer.resolve_mark(mark_name)
                assert mark_reference is not None
                receipt = harness.session.ledger.acknowledge_mark(
                    mark_reference.epoch,
                    mark_reference.mark_id,
                )
                harness.session.observer.on_receipt(receipt)
                assert receipt.status is LedgerStatus.ACKNOWLEDGED
                assert harness.session.ledger.snapshot().marks[0].state is (
                    EvidenceState.PROVIDER_ACKNOWLEDGED
                )
                with anyio.fail_after(8):
                    await harness.twilio_peer.paused_media.wait()

                sample_offset = 24 * 256
                for _voice_index in range(8):
                    await harness.task.queue_frame(synthetic_voice_frame(sample_offset))
                    sample_offset += 256
                with anyio.fail_after(8):
                    await invalidation_started.wait()
                harness.twilio_peer.release_paused_media.set()
                assert await harness.sockets.stt_connected.receive() == 1
                current_state = harness.coordinator.turn_state
                assert current_state is not None and current_state.cycle == 2
                clear_events: list[dict[str, object]] = []
                while not clear_events:
                    message = json.loads(await harness.twilio_peer.wire_receive.receive())
                    if message.get("event") == "clear":
                        clear_events.append(message)
                for _silence_index in range(16):
                    await harness.task.queue_frame(silence_frame())
                second_transcription = await harness.transcription_receive.receive()
                assert second_transcription.text == second_text
                with anyio.fail_after(8):
                    await input_policy_observed.wait()
                assert user_aggregator._candidate_input_strategy is not None
                policy_decision = user_aggregator._candidate_input_strategy.last_decision
                assert policy_decision is not None
                assert policy_decision.intent is expected_intent

                if should_resume:
                    with anyio.fail_after(8):
                        await resumed_tts_requested.wait()
                    resumed_context_id, resumed_text, resumed_lease = resumed_requests[0]
                    assert resumed_text.strip() == "Segunda resposta."
                    resumed_audio = await harness.output.audio_receive.receive()
                    while (
                        harness.coordinator.output_lease_for_frame(resumed_audio) != resumed_lease
                    ):
                        resumed_audio = await harness.output.audio_receive.receive()
                    resumed_lease = harness.coordinator.output_lease_for_frame(resumed_audio)
                    resumed_state = harness.coordinator.turn_state
                    assert resumed_state is not None
                    assert resumed_lease is not None
                    assert resumed_audio.context_id == resumed_context_id
                    assert resumed_lease != first_lease
                    assert resumed_lease.generation == first_lease.generation
                    assert resumed_lease.output_epoch == resumed_state.epoch
                    assert resumed_lease.turn == resumed_state.turn
                    assert resumed_lease.cycle == resumed_state.cycle
                    assert resumed_lease.revision == resumed_state.revision
                    assert sum(
                        harness.coordinator.output_lease_for_frame(frame) == resumed_lease
                        for frame in harness.output.audio_frames
                    ) == 1
                    assert sum(
                        json.loads(message).get("event") == "media"
                        for message in harness.twilio_peer.messages
                    ) > 0
                else:
                    assert not resumed_requests
                    assert all(
                        lease is None
                        or lease.generation != first_lease.generation
                        or lease.output_epoch == first_lease.output_epoch
                        for lease in (
                            harness.coordinator.output_lease_for_frame(frame)
                            for frame in harness.output.audio_frames[1:]
                        )
                    )
                assert not [
                    receipt
                    for receipt in harness.continuation_events
                    if receipt.event == "tool_started"
                ]
            finally:
                harness.twilio_peer.release_paused_media.set()
                await end_pipeline(harness)
    finally:
        if harness.twilio_peer is not None:
            harness.twilio_peer.release_paused_media.set()
        harness.close()

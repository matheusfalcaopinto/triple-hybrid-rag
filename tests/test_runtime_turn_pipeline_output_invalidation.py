from __future__ import annotations

from collections.abc import Awaitable
from pathlib import Path

import anyio
import pytest
from pipecat.frames.frames import (
    Frame,
    LLMFullResponseStartFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
)
from pipecat.pipeline.task import PipelineTask
from pipecat.processors.frame_processor import FrameProcessor
from runtime_turn_pipeline_audio import silence_frame, synthetic_voice_frame
from runtime_turn_pipeline_output_invalidation_support import (
    hold_receiver_close,
    wire_events,
)
from runtime_turn_pipeline_support import (
    build_runtime_pipeline,
    end_pipeline,
    start_pipeline,
)

from voice_agent.processors.call_continuation import (
    CallAwareLLMUserAggregator,
    ContinuationReceipt,
    OutputInvalidation,
    OutputLease,
)
from voice_agent.processors.call_input_policy import InputIntent, classify_call_input
from voice_agent.processors.output_lease_frames import TTSInputLeaseGate, TTSOutputLeaseStamper
from voice_agent.processors.runtime_frames import (
    SOURCE_FINAL_SEGMENT_METADATA_KEY,
    STT_RECEIVER_BINDING_METADATA_KEY,
    FinalSegment,
    SttReceiverBinding,
)
from voice_agent.services.cycle_bound_cartesia_stt import CycleBoundCartesiaSTTService


@pytest.mark.asyncio
async def test_late_current_receiver_final_clears_before_aggregation_and_drops_started_audio(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    harness = await build_runtime_pipeline(
        monkeypatch,
        profile="mvp-core",
        transcript_texts=("Preciso falar com a atendente",),
        acknowledgements=(True,),
        call_events_dir=tmp_path,
    )
    session = harness.session
    peer = harness.twilio_peer
    assert session is not None
    assert peer is not None

    first_audio_queued = anyio.Event()
    release_first_audio = anyio.Event()
    late_context_entry = anyio.Event()
    candidate_input_processed = anyio.Event()
    pipeline_finished = anyio.Event()
    clear_at_context_entry: list[bool] = []
    wire_at_context_entry: list[tuple[str, ...]] = []
    invalidations: list[OutputInvalidation] = []
    invalidation_results: list[tuple[int, int, int]] = []
    first_lease: OutputLease | None = None
    receiver_close: anyio.Event | None = None
    cycle_stt = next(
        processor for processor in harness.pipeline.processors
        if isinstance(processor, CycleBoundCartesiaSTTService)
    )

    aggregator = next(
        processor for processor in harness.pipeline.processors
        if isinstance(processor, CallAwareLLMUserAggregator)
    )
    input_gate = next(
        processor for processor in harness.pipeline.processors
        if isinstance(processor, TTSInputLeaseGate)
    )
    stamper = next(
        processor for processor in harness.pipeline.processors
        if isinstance(processor, TTSOutputLeaseStamper)
    )

    async def hold_first_audio(_processor: FrameProcessor, frame: Frame) -> None:
        if isinstance(frame, TTSAudioRawFrame) and not first_audio_queued.is_set():
            first_audio_queued.set()
            await release_first_audio.wait()

    async def capture_first_lease(_processor: FrameProcessor, frame: Frame) -> None:
        nonlocal first_lease
        if first_lease is None and isinstance(frame, LLMFullResponseStartFrame):
            first_lease = harness.coordinator.output_lease_for_frame(frame)

    handle_transcription = aggregator._handle_transcription

    async def wire_clear_before_context(frame: TranscriptionFrame) -> None:
        if frame.text == "aham":
            observed_wire = wire_events(peer.messages[message_count_before_final[0] :])
            wire_at_context_entry.append(observed_wire)
            clear_at_context_entry.append("clear" in observed_wire)
            late_context_entry.set()
        await handle_transcription(frame)

    message_count_before_final = [0]
    input_gate.add_event_handler("on_before_process_frame", capture_first_lease)
    stamper.add_event_handler("on_before_process_frame", hold_first_audio)
    monkeypatch.setattr(aggregator, "_handle_transcription", wire_clear_before_context)
    @harness.task.event_handler("on_pipeline_finished")
    async def note_pipeline_finished(_task: PipelineTask, _frame: Frame) -> None:
        pipeline_finished.set()

    try:
        async with anyio.create_task_group() as task_group:
            await start_pipeline(harness, task_group)
            assert await harness.sockets.stt_connected.receive() == 0
            socket = harness.sockets.stt_sockets[0]
            close_started, close_release = hold_receiver_close(monkeypatch, socket)
            receiver_close = close_release
            sample_offset = 0
            for _voice_index in range(8):
                await harness.task.queue_frame(synthetic_voice_frame(sample_offset))
                sample_offset += 256
            for _silence_index in range(16):
                await harness.task.queue_frame(silence_frame())
            with anyio.fail_after(8):
                await first_audio_queued.wait()
                await close_started.wait()
                initial_final = await harness.transcription_receive.receive()

            initial_state = harness.coordinator.turn_state
            assert initial_state is not None and initial_state.committed
            assert initial_final.text == "Preciso falar com a atendente"
            lease = first_lease
            assert lease is not None
            assert receiver_close is not None
            assert harness.coordinator._started_output_lease == lease
            assert harness.coordinator.owns_output_lease(lease)
            assert classify_call_input(
                "aham", harness.coordinator.input_policy_context(),
            ).intent is InputIntent.AMBIGUOUS
            message_count_before_final[0] = len(peer.messages)
            generation_count = sum(
                event.event == "generation_requested"
                for event in harness.continuation_events
            )
            invalidation_handler = harness.coordinator.on_output_invalidated
            assert invalidation_handler is not None

            async def observe_invalidation(invalidation: OutputInvalidation) -> None:
                result = invalidation_handler(invalidation)
                if isinstance(result, Awaitable):
                    await result
                invalidations.append(invalidation)
                invalidation_results.append((
                    int(session.observer.epoch),
                    int(session.ledger.snapshot().epoch),
                    len(peer.messages),
                ))

            harness.coordinator.on_output_invalidated = observe_invalidation
            event_handler = harness.coordinator.on_event
            assert event_handler is not None

            def observe_candidate_event(receipt: ContinuationReceipt) -> None:
                event_handler(receipt)
                if receipt.event in {"contextual_input", "clarification_waiting"}:
                    candidate_input_processed.set()

            harness.coordinator.on_event = observe_candidate_event
            await socket._respond({"type": "transcript", "text": "aham", "is_final": True})
            late_final = await harness.transcription_receive.receive()
            assert late_final.text == "aham"
            binding = late_final.metadata.get(STT_RECEIVER_BINDING_METADATA_KEY)
            segment = late_final.metadata.get(SOURCE_FINAL_SEGMENT_METADATA_KEY)
            assert isinstance(binding, SttReceiverBinding)
            assert binding == cycle_stt.receiver_binding
            assert isinstance(segment, FinalSegment)
            assert segment.connection == binding.source.connection
            assert segment.cycle == binding.source.cycle

            with anyio.fail_after(3):
                await late_context_entry.wait()
                await candidate_input_processed.wait()
            corrected_state = harness.coordinator.turn_state
            assert corrected_state is not None
            assert corrected_state.committed
            assert corrected_state.revision == initial_state.revision + 1
            assert corrected_state.epoch == initial_state.epoch + 1
            assert corrected_state.segments[-1].text == "aham"
            assert len(invalidations) == 1
            assert clear_at_context_entry == [True], (
                wire_at_context_entry,
                invalidations,
                invalidation_results,
                int(session.observer.epoch),
                int(session.ledger.snapshot().epoch),
            )
            assert wire_at_context_entry == [("clear",)]
            assert not harness.coordinator.owns_output_lease(lease)
            assert session.observer.epoch == corrected_state.epoch
            assert invalidation_results == [(
                int(corrected_state.epoch),
                int(corrected_state.epoch),
                message_count_before_final[0] + 1,
            )]
            assert sum(
                event.event == "generation_requested"
                for event in harness.continuation_events
            ) == generation_count
            assert len(harness.llm_contexts) == 1

            release_first_audio.set()
            receiver_close.set()
            await end_pipeline(harness)
            with anyio.fail_after(5):
                await pipeline_finished.wait()
            assert harness.output.audio_frames == []
            assert wire_events(peer.messages[message_count_before_final[0] :]) == ("clear",)
    finally:
        release_first_audio.set()
        if receiver_close is not None:
            receiver_close.set()
        harness.close()

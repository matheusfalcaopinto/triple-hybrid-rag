from __future__ import annotations

import json
from pathlib import Path

import anyio
import pytest
from pipecat.frames.frames import Frame, LLMFullResponseStartFrame, TTSAudioRawFrame
from pipecat.processors.frame_processor import FrameProcessor
from runtime_turn_pipeline_audio import silence_frame, synthetic_voice_frame
from runtime_turn_pipeline_support import build_runtime_pipeline, end_pipeline, start_pipeline

from voice_agent.processors.call_continuation import OutputLease
from voice_agent.processors.output_lease_frames import TTSInputLeaseGate, TTSOutputLeaseStamper
from voice_agent.processors.runtime_frames import (
    SOURCE_FINAL_SEGMENT_METADATA_KEY,
    STT_RECEIVER_BINDING_METADATA_KEY,
    FinalSegment,
    SttReceiverBinding,
)
from voice_agent.transports.playback_ledger import EpochState


async def exercise_current_cycle_gate(
    monkeypatch: pytest.MonkeyPatch,
    call_events_dir: Path,
) -> None:
    harness = await build_runtime_pipeline(
        monkeypatch,
        profile="mvp-core",
        transcript_texts=("Preciso falar com a atendente", "Outra fala"),
        acknowledgements=(True, True),
        call_events_dir=call_events_dir,
    )
    first_audio_queued = anyio.Event()
    release_first_audio = anyio.Event()
    first_lease: OutputLease | None = None
    try:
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

        input_gate.add_event_handler("on_before_process_frame", capture_first_lease)
        stamper.add_event_handler("on_before_process_frame", hold_first_audio)
        async with anyio.create_task_group() as task_group:
            await start_pipeline(harness, task_group)
            try:
                assert await harness.sockets.stt_connected.receive() == 0
                for sample_offset in range(0, 8 * 256, 256):
                    await harness.task.queue_frame(synthetic_voice_frame(sample_offset))
                for _silence_index in range(16):
                    await harness.task.queue_frame(silence_frame())
                with anyio.fail_after(8):
                    await first_audio_queued.wait()
                state = harness.coordinator.turn_state
                assert state is not None
                assert not state.speaking
                assert state.cycle == 1
                assert tuple(segment.text for segment in state.segments) == (
                    "Preciso falar com a atendente",
                )
                final_frame = harness.transcription_frames[0]
                receiver_binding = final_frame.metadata.get(STT_RECEIVER_BINDING_METADATA_KEY)
                final_segment = final_frame.metadata.get(SOURCE_FINAL_SEGMENT_METADATA_KEY)
                assert isinstance(receiver_binding, SttReceiverBinding)
                assert receiver_binding.source.connection == state.connection
                assert receiver_binding.source.cycle == state.cycle
                assert isinstance(final_segment, FinalSegment)
                assert final_segment == state.segments[-1]
                current_ranges = [
                    sample_range
                    for source, sample_range in harness.source_audio_ranges
                    if source.cycle == state.cycle
                ]
                assert current_ranges
                assert all(
                    previous.end == current.start
                    for previous, current in zip(
                        current_ranges,
                        current_ranges[1:],
                        strict=False,
                    )
                )
                ordered_ranges = sorted(
                    (sample_range for _, sample_range in harness.source_audio_ranges),
                    key=lambda sample_range: sample_range.start,
                )
                assert all(
                    previous.end <= current.start
                    for previous, current in zip(
                        ordered_ranges,
                        ordered_ranges[1:],
                        strict=False,
                    )
                )
                assert len(harness.normalized_receipts) == 1
                receipt = harness.normalized_receipts[0]
                assert receipt.ready
                assert receipt.ticket == state.last_finalize
                assert receipt.covered_segment_sequence == state.last_segment
                requests = [
                    event for event in harness.continuation_events
                    if event.event == "generation_requested"
                ]
                assert len(requests) == 1
                assert len(harness.llm_contexts) == 1
                assert "Preciso falar com a atendente" in harness.llm_contexts[0]
                lease = first_lease
                assert lease is not None
                assert lease.cycle == state.cycle
                assert harness.coordinator.owns_output_lease(lease)

                sample_offset = 24 * 256
                for _voice_index in range(8):
                    await harness.task.queue_frame(synthetic_voice_frame(sample_offset))
                    sample_offset += 256
                assert await harness.sockets.stt_connected.receive() == 1
                current_state = harness.coordinator.turn_state
                assert current_state is not None and current_state.cycle == 2
                assert not harness.coordinator.owns_output_lease(lease)
                release_first_audio.set()
                for _silence_index in range(16):
                    await harness.task.queue_frame(silence_frame())
                with anyio.fail_after(3):
                    audio_frame = await harness.output.audio_receive.receive()
                assert len(harness.output.audio_frames) == 1
                assert harness.twilio_peer is not None
                with anyio.fail_after(3):
                    while not any(
                        json.loads(message)["event"] == "media"
                        for message in harness.twilio_peer.messages
                    ):
                        await harness.twilio_peer.wire_receive.receive()
                assert sum(
                    json.loads(message)["event"] == "media"
                    for message in harness.twilio_peer.messages
                ) == 1
                current_lease = harness.coordinator.output_lease_for_frame(audio_frame)
                assert current_lease is not None
                assert current_lease.cycle == current_state.cycle
                assert harness.coordinator.owns_output_lease(current_lease)
                current_turn_state = harness.coordinator.turn_state
                assert current_turn_state is not None
                assert harness.session is not None
                assert harness.session.observer.epoch == current_turn_state.epoch
                assert harness.session.ledger.snapshot().epoch_state is EpochState.ACTIVE
            finally:
                release_first_audio.set()
                await end_pipeline(harness)
    finally:
        release_first_audio.set()
        harness.close()

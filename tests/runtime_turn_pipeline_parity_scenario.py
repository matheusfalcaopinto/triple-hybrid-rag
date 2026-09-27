from __future__ import annotations

from pathlib import Path

import anyio
import pytest
from pipecat.turns.user_start import TranscriptionUserTurnStartStrategy
from runtime_turn_pipeline_audio import silence_frame, synthetic_voice_frame
from runtime_turn_pipeline_support import build_runtime_pipeline, end_pipeline, start_pipeline

from voice_agent.processors.call_continuation import CallAwareLLMUserAggregator
from voice_agent.processors.runtime_frames import (
    STT_RECEIVER_BINDING_METADATA_KEY,
    SttReceiverBinding,
)
from voice_agent.services.cartesia_stt_receipts import FinalizeFailure
from voice_agent.services.cycle_bound_cartesia_stt import CycleBoundCartesiaSTTService


async def exercise_old_cycle_fence_and_baseline_parity(
    monkeypatch: pytest.MonkeyPatch,
    call_events_dir: Path,
) -> None:
    candidate = await build_runtime_pipeline(
        monkeypatch,
        profile="mvp-core",
        transcript_texts=("aham", "Preciso de ajuda agora"),
        acknowledgements=(True, False),
        call_events_dir=call_events_dir,
    )
    try:
        async with anyio.create_task_group() as task_group:
            await start_pipeline(candidate, task_group)
            assert await candidate.sockets.stt_connected.receive() == 0
            sample_offset = 0
            for _voice_index in range(8):
                await candidate.task.queue_frame(synthetic_voice_frame(sample_offset))
                sample_offset += 256
            for _silence_index in range(16):
                await candidate.task.queue_frame(silence_frame())
            old_final = await candidate.transcription_receive.receive()
            assert old_final.text == "aham"
            old_binding = old_final.metadata.get(STT_RECEIVER_BINDING_METADATA_KEY)
            assert isinstance(old_binding, SttReceiverBinding)
            assert old_binding.source.cycle == 1
            await candidate.sockets.stt_sockets[0].closed.wait()

            for _voice_index in range(8):
                await candidate.task.queue_frame(synthetic_voice_frame(sample_offset))
                sample_offset += 256
            assert await candidate.sockets.stt_connected.receive() == 1
            current_state = candidate.coordinator.turn_state
            assert current_state is not None and current_state.cycle == 2
            stt_service = next(
                processor for processor in candidate.pipeline.processors
                if isinstance(processor, CycleBoundCartesiaSTTService)
            )
            await stt_service.push_frame(old_final)
            assert stt_service._receipts.last_failure is FinalizeFailure.STALE_IDENTITY
            assert candidate.llm_contexts == []
            assert candidate.sockets.tts_sockets[0].tts_texts == []

            for _silence_index in range(16):
                await candidate.task.queue_frame(silence_frame())
            with anyio.fail_after(8):
                audio_frame = await candidate.output.audio_receive.receive()
            generation_requests = [
                event for event in candidate.continuation_events
                if event.event == "generation_requested"
            ]
            assert len(generation_requests) == 1
            assert len(candidate.llm_contexts) == 1
            assert "Preciso de ajuda agora" in candidate.llm_contexts[0]
            assert "aham" not in candidate.llm_contexts[0]
            assert len(candidate.normalized_receipts) == 1
            assert candidate.normalized_receipts[0].ticket.cycle == 1
            assert candidate.coordinator.output_lease_for_frame(audio_frame) is not None
            await end_pipeline(candidate)
    finally:
        candidate.close()

    baseline = await build_runtime_pipeline(
        monkeypatch,
        profile="baseline",
        transcript_texts=("Quero confirmar o horário",),
        acknowledgements=(True,),
        call_events_dir=call_events_dir,
    )
    try:
        user = next(
            processor for processor in baseline.pipeline.processors
            if isinstance(processor, CallAwareLLMUserAggregator)
        )
        strategies = user._params.user_turn_strategies
        assert strategies is not None and strategies.start is not None
        assert len(strategies.start) == 1
        assert isinstance(strategies.start[0], TranscriptionUserTurnStartStrategy)
        assert not baseline.coordinator.uses_contextual_input_policy
        assert all(
            type(processor).__name__ not in {
                "SourceAudioCycleProcessor",
                "TTSInputLeaseGate",
                "TTSOutputLeaseStamper",
                "OutputLeaseGate",
            }
            for processor in baseline.pipeline.processors
        )
        async with anyio.create_task_group() as task_group:
            await start_pipeline(baseline, task_group)
            assert await baseline.sockets.stt_connected.receive() == 0
            for sample_offset in range(0, 8 * 256, 256):
                await baseline.task.queue_frame(synthetic_voice_frame(sample_offset))
            for _silence_index in range(16):
                await baseline.task.queue_frame(silence_frame())
            with anyio.fail_after(8):
                _ = await baseline.output.audio_receive.receive()
            assert len(baseline.llm_contexts) == 1
            assert "Quero confirmar o horário" in baseline.llm_contexts[0]
            await end_pipeline(baseline)
    finally:
        baseline.close()

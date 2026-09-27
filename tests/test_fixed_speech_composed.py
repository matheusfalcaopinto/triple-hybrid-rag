from __future__ import annotations

from pathlib import Path

import anyio
import pytest
from pipecat.frames.frames import (
    EndFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    TextFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from runtime_mvp_lifecycle_support import (
    _TwilioEvent,
    acknowledge_twilio_mark,
    build_idle_pipeline,
    cleanup_idle_pipeline,
    idle_handler_for,
    receive_twilio_event,
)
from runtime_turn_pipeline_support import start_pipeline
from runtime_turn_pipeline_twilio import InertInputObservedOutputTransport
from test_fixed_speech_pipeline import _bind_coordinator_to_lease, _patch_fixed_speech

from voice_agent.call_lifecycle import CallTerminationHandle, IdleDrainStatus
from voice_agent.processors.call_continuation import OUTPUT_LEASE_METADATA_KEY
from voice_agent.processors.fixed_speech import FIXED_UTTERANCE_ID_METADATA_KEY, FixedSpeechOutcome
from voice_agent.services.fixed_utterances import FixedUtteranceId


async def _run_pipeline_to_end(harness: any) -> None:
    finished = anyio.Event()

    @harness.task.event_handler("on_pipeline_finished")
    async def _observe_finished(_task: object, _frame: object) -> None:
        finished.set()

    await harness.task.queue_frames([EndFrame()])
    with anyio.fail_after(5):
        await finished.wait()


def _fixed_speech_receipts(harness: object) -> list:
    fixed_speech = _find_fixed_speech(harness)
    receipts: list = []
    fixed_speech._on_receipt = receipts.append
    return receipts, fixed_speech


def _find_fixed_speech(harness: object) -> object:
    for processor in harness.pipeline.processors:
        if getattr(processor, "name", None) == "fixed-speech-dispatcher":
            return processor
    raise AssertionError("fixed-speech-dispatcher not in pipeline")


async def run_silent_tool_scenario(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Silent-on-success tool completion produces no voice while fixed assets are active."""
    _patch_fixed_speech(monkeypatch, tmp_path)
    termination = CallTerminationHandle(call_sid="CA-FIXED-SILENT-TOOL")
    harness, _tts = await build_idle_pipeline(monkeypatch, tmp_path, termination)
    assert isinstance(harness.transport, InertInputObservedOutputTransport)
    peer = harness.twilio_peer
    assert peer is not None
    receipts, fixed_speech = _fixed_speech_receipts(harness)

    async with anyio.create_task_group() as task_group:
        await start_pipeline(harness, task_group)
        fixed_speech._identity = _mismatched_voice()
        harness.coordinator.record_tool_started(
            FunctionCallInProgressFrame("add_customer_fact", "silent-1", {}),
        )
        result = FunctionCallResultFrame(
            "add_customer_fact",
            "silent-1",
            {},
            {"success": True, "fact_id": "fact-1"},
            properties=harness.coordinator.properties_for_tool_result(
                function_name="add_customer_fact",
                tool_call_id="silent-1",
                result={"success": True, "fact_id": "fact-1"},
                response_mode="silent_on_success",
            ),
        )
        await harness.task.queue_frames([result])
        await _run_pipeline_to_end(harness)

    for raw in peer.messages:
        message = _TwilioEvent.model_validate_json(raw)
        assert message.event != "media"
        assert message.event != "mark"

    assert not any(r.outcome == FixedSpeechOutcome.PREPARED for r in receipts)
    assert not any(r.outcome == FixedSpeechOutcome.TEXT_FALLBACK for r in receipts)
    assert len(harness.llm_contexts) == 0
    await cleanup_idle_pipeline(harness)


async def run_empty_response_scenario(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Empty LLM completion yields exactly one empty-response notice and no extra LLM round."""
    from runtime_turn_pipeline_audio import silence_frame, synthetic_voice_frame

    _patch_fixed_speech(monkeypatch, tmp_path)
    termination = CallTerminationHandle(call_sid="CA-FIXED-EMPTY-RESPONSE")
    harness, _tts = await build_idle_pipeline(
        monkeypatch,
        tmp_path,
        termination,
        transcript_texts=("Preciso de ajuda",),
        acknowledgements=(True,),
    )
    assert isinstance(harness.transport, InertInputObservedOutputTransport)
    peer = harness.twilio_peer
    assert peer is not None
    session = harness.session
    assert session is not None
    receipts, fixed_speech = _fixed_speech_receipts(harness)

    from pipecat.services.openai.llm import OpenAILLMService

    llm_started = anyio.Event()

    async def _empty_complete(_service: OpenAILLMService, context: object) -> object:
        harness.llm_contexts.append(str(getattr(context, "messages", "")))
        llm_started.set()
        await anyio.sleep(0.5)
        from openai.types.chat import ChatCompletionChunk
        from openai.types.chat.chat_completion_chunk import Choice, ChoiceDelta

        _done = False

        class _EmptyStream:
            def __aiter__(self) -> "_EmptyStream":
                return self

            async def __anext__(self) -> ChatCompletionChunk:
                nonlocal _done
                if _done:
                    raise StopAsyncIteration
                _done = True
                return ChatCompletionChunk(
                    id="offline-empty",
                    choices=[
                        Choice(
                            delta=ChoiceDelta(content=""),
                            finish_reason="stop",
                            index=0,
                        )
                    ],
                    created=0,
                    model="offline-empty",
                    object="chat.completion.chunk",
                )

            async def close(self) -> None:
                return None

            async def aclose(self) -> None:
                return None

        return _EmptyStream()

    monkeypatch.setattr(OpenAILLMService, "get_chat_completions", _empty_complete)

    async with anyio.create_task_group() as task_group:
        await start_pipeline(harness, task_group)

        assert await harness.sockets.stt_connected.receive() == 0
        sample_offset = 0
        for _ in range(8):
            await harness.task.queue_frame(synthetic_voice_frame(sample_offset))
            sample_offset += 256
        for _ in range(16):
            await harness.task.queue_frame(silence_frame())

        _ = await harness.transcription_receive.receive()
        await llm_started.wait()
        await harness.task.queue_frame(UserStoppedSpeakingFrame())
        await anyio.sleep(0.2)
        await receive_twilio_event(peer, "media")
        mark = await receive_twilio_event(peer, "mark")
        assert mark.mark is not None
        await acknowledge_twilio_mark(session, mark.mark.name)

        await _run_pipeline_to_end(harness)

    assert len(harness.llm_contexts) == 1
    assert any(r.outcome == FixedSpeechOutcome.PREPARED for r in receipts)
    assert not any(r.outcome == FixedSpeechOutcome.TEXT_FALLBACK for r in receipts)

    mark_count = sum(
        1 for raw in peer.messages if _TwilioEvent.model_validate_json(raw).event == "mark"
    )
    media_count = sum(
        1 for raw in peer.messages if _TwilioEvent.model_validate_json(raw).event == "media"
    )
    assert mark_count == 1
    assert media_count == 2
    await cleanup_idle_pipeline(harness)


async def run_fallback_tts_failure_scenario(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Fallback TTS synthesis failure produces UNAVAILABLE and cancels the idle output."""
    _patch_fixed_speech(monkeypatch, tmp_path)
    termination = CallTerminationHandle(call_sid="CA-FIXED-FALLBACK-FAILURE-REAL")
    harness, _tts = await build_idle_pipeline(
        monkeypatch,
        tmp_path,
        termination,
        tts_fail=True,
    )
    assert isinstance(harness.transport, InertInputObservedOutputTransport)
    peer = harness.twilio_peer
    assert peer is not None
    idle = idle_handler_for(harness)
    receipts, fixed_speech = _fixed_speech_receipts(harness)
    fixed_speech._identity = _mismatched_voice()

    async with anyio.create_task_group() as task_group:
        await start_pipeline(harness, task_group)
        idle._warning_seconds = 0
        idle._max_warnings = 1
        idle._bot_has_spoken = True
        idle.notify_activity()

        await anyio.sleep(1.0)
        await _run_pipeline_to_end(harness)

    for raw in peer.messages:
        message = _TwilioEvent.model_validate_json(raw)
        assert message.event != "media"
        assert message.event != "mark"

    assert any(r.outcome == FixedSpeechOutcome.UNAVAILABLE for r in receipts)
    session = harness.session
    assert session is not None
    assert session.idle_output_drain.last_outcome is not None
    assert session.idle_output_drain.last_outcome.status is IdleDrainStatus.CANCELLED
    await cleanup_idle_pipeline(harness)


async def run_stale_queue_scenario(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A prepared frame whose lease was revoked is dropped and does not emit audio."""
    _patch_fixed_speech(monkeypatch, tmp_path)
    termination = CallTerminationHandle(call_sid="CA-FIXED-STALE-QUEUE")
    harness, _tts = await build_idle_pipeline(monkeypatch, tmp_path, termination)
    assert isinstance(harness.transport, InertInputObservedOutputTransport)
    peer = harness.twilio_peer
    assert peer is not None
    receipts, fixed_speech = _fixed_speech_receipts(harness)

    from test_fixed_speech_pipeline import _revoke_lease_in_coordinator

    from voice_agent.processors.output_lease import OutputLease
    from voice_agent.processors.runtime_frames import OutputEpoch

    lease = OutputLease(
        generation=0,
        context_revision=0,
        output_epoch=OutputEpoch(1),
        turn=None,
        cycle=None,
        revision=None,
        idle_output_id="stale",
    )
    _bind_coordinator_to_lease(harness.coordinator, lease)
    _revoke_lease_in_coordinator(harness.coordinator, lease)

    frame = TextFrame(text="warning")
    frame.metadata[FIXED_UTTERANCE_ID_METADATA_KEY] = FixedUtteranceId.IDLE_WARNING
    frame.metadata[OUTPUT_LEASE_METADATA_KEY] = lease
    fixed_speech._FrameProcessor__started = True  # type: ignore[attr-defined]

    async with anyio.create_task_group() as task_group:
        await start_pipeline(harness, task_group)
        await fixed_speech.process_frame(frame, FrameDirection.DOWNSTREAM)
        await _run_pipeline_to_end(harness)

    assert any(r.outcome == FixedSpeechOutcome.REVOKED for r in receipts)

    for raw in peer.messages:
        message = _TwilioEvent.model_validate_json(raw)
        assert message.event != "media"
        assert message.event != "mark"

    await cleanup_idle_pipeline(harness)


def _mismatched_voice() -> object:
    from voice_agent.services.fixed_audio import FixedVoiceIdentity

    return FixedVoiceIdentity("other-voice", "other-model", "b" * 64)

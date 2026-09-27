from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import anyio
import pytest
from anyio.abc import TaskGroup
from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream
from pipecat.frames.frames import (
    EndFrame,
    Frame,
    InputAudioRawFrame,
    TranscriptionFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.websocket_service import WebsocketService
from runtime_turn_pipeline_providers import (
    AudioOutput,
    ChatStream,
    InertTransport,
    OfflineCartesiaSocket,
    OfflineSocketFactory,
)
from runtime_turn_pipeline_twilio import (
    InertInputObservedOutputTransport,
    InertTwilioPeer,
    create_observed_twilio_boundary,
)

from voice_agent.call_lifecycle import CallTerminationHandle
from voice_agent.processors.call_continuation import (
    CallContinuationCoordinator,
    ContinuationReceipt,
)
from voice_agent.processors.runtime_frames import (
    SOURCE_CYCLE_METADATA_KEY,
    SOURCE_RANGE_METADATA_KEY,
    AcousticCycleSource,
    AudioSampleRange,
    CallId,
    CallScope,
    RunId,
    StreamId,
)
from voice_agent.runtime_mvp_session import MvpCallContinuationCoordinator, RuntimeMvpSession
from voice_agent.runtime_profiles import load_runtime_profile
from voice_agent.services.cartesia_stt_receipts import FinalizeReceipt
from voice_agent.tools._execution import ToolExecutionSession
from voice_agent.tools.policy import ToolRuntimeContext


@dataclass(frozen=True, slots=True)
class RuntimePipelineHarness:
    task: PipelineTask
    output: AudioOutput
    transport: InertTransport | InertInputObservedOutputTransport
    execution: ToolExecutionSession
    session: RuntimeMvpSession | None
    coordinator: CallContinuationCoordinator
    pipeline: Pipeline
    sockets: OfflineSocketFactory
    llm_contexts: list[str]
    continuation_events: list[ContinuationReceipt]
    transcription_frames: list[TranscriptionFrame]
    source_audio_ranges: list[tuple[AcousticCycleSource, AudioSampleRange]]
    normalized_receipts: list[FinalizeReceipt]
    transcription_send: MemoryObjectSendStream[TranscriptionFrame]
    transcription_receive: MemoryObjectReceiveStream[TranscriptionFrame]
    twilio_peer: InertTwilioPeer | None

    def close(self) -> None:
        self.execution.close()
        if self.session is not None:
            self.session.close()


async def build_runtime_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    *,
    profile: str,
    transcript_texts: Sequence[str],
    acknowledgements: Sequence[bool],
    call_events_dir: Path,
    termination_handle: CallTerminationHandle | None = None,
    tts_chunk_hook: Callable[[str, str, int], Awaitable[None]] | None = None,
    tts_fail: bool = False,
) -> RuntimePipelineHarness:
    from voice_agent import bot as bot_module
    from voice_agent.processors.source_audio_cycles import SourceAudioCycleProcessor
    from voice_agent.services.cycle_bound_cartesia_stt import CycleBoundCartesiaSTTService

    sockets = OfflineSocketFactory(
        tuple(transcript_texts),
        tuple(acknowledgements),
        tts_chunk_hook=tts_chunk_hook,
        fail_tts=tts_fail,
    )

    async def connect(
        service: WebsocketService,
        uri: str,
        **kwargs: str | float | Mapping[str, str],
    ) -> OfflineCartesiaSocket:
        return await sockets.connect(service, uri, **kwargs)

    monkeypatch.setattr(WebsocketService, "_websocket_connect", connect)
    contexts: list[str] = []

    monkeypatch.setattr(OpenAILLMService, "create_client", lambda *_args, **_kwargs: None)

    async def complete(_service: OpenAILLMService, context: LLMContext) -> ChatStream:
        contexts.append(str(context.messages))
        return ChatStream("A resposta atual está pronta.")

    monkeypatch.setattr(OpenAILLMService, "get_chat_completions", complete)
    analyzer = bot_module._build_vad_analyzer()
    monkeypatch.setattr(bot_module, "_build_vad_analyzer", lambda: analyzer)
    for name, value in (
        ("recording_enabled", False),
        ("parallel_context_prefetch", False),
        ("stt_ambiguous_ack_guard", False),
        ("cartesia_stt_ttfs_p99_latency", 0.0),
        ("user_idle_warning_seconds", 60.0),
        ("call_events_dir", call_events_dir),
    ):
        monkeypatch.setattr(bot_module.SETTINGS, name, value)

    call_sid = f"CA-TASK16-{profile}"
    execution = ToolExecutionSession.from_runtime_context(
        ToolRuntimeContext(),
        call_sid=call_sid,
    )
    session = None
    if profile == "mvp-core":
        session = RuntimeMvpSession(
            load_runtime_profile("mvp-core"),
            CallScope(RunId("offline"), CallId(call_sid), StreamId(f"MZ-{profile}")),
        )
        coordinator = MvpCallContinuationCoordinator(
            session,
            execution.session_id,
            ambiguous_ack_guard=False,
        )
    else:
        coordinator = CallContinuationCoordinator(call_id=call_sid)

    twilio_peer = None
    if session is not None:
        boundary = await create_observed_twilio_boundary(session)
        transport: InertTransport | InertInputObservedOutputTransport = (
            InertInputObservedOutputTransport(boundary.transport)
        )
        twilio_peer = boundary.peer
    else:
        transport = InertTransport()
    output_capture: AudioOutput | None = None
    if isinstance(transport, InertTransport):
        output_capture = transport.output()
    pipelines: list[Pipeline] = []
    native_pipeline = bot_module.Pipeline

    def capture_pipeline(processors: Sequence[FrameProcessor]) -> Pipeline:
        nonlocal output_capture
        pipeline_processors = list(processors)
        if twilio_peer is not None:
            output_capture = AudioOutput()
            output_processor = transport.output()
            output_index = next(
                index for index, processor in enumerate(pipeline_processors)
                if processor is output_processor
            )
            pipeline_processors.insert(output_index, output_capture)
        pipeline = native_pipeline(pipeline_processors)
        pipelines.append(pipeline)
        return pipeline

    with monkeypatch.context() as pipeline_patch:
        pipeline_patch.setattr(bot_module, "Pipeline", capture_pipeline)
        task, _audio_buffer, _context = await bot_module.create_bot_pipeline(
            transport,
            call_sid=call_sid,
            execution_session=execution,
            continuation_coordinator=coordinator,
            mvp_session=session,
            termination_handle=termination_handle,
            enable_prefetch=False,
        )
    continuation_events: list[ContinuationReceipt] = []
    def record_continuation(receipt: ContinuationReceipt) -> None:
        continuation_events.append(receipt)

    coordinator.on_event = record_continuation
    transcription_frames: list[TranscriptionFrame] = []
    source_audio_ranges: list[tuple[AcousticCycleSource, AudioSampleRange]] = []
    normalized_receipts: list[FinalizeReceipt] = []
    transcription_send, transcription_receive = (
        anyio.create_memory_object_stream[TranscriptionFrame](32)
    )
    for processor in pipelines[0].processors:
        if isinstance(processor, CycleBoundCartesiaSTTService):
            async def capture(_service: FrameProcessor, frame: Frame) -> None:
                if isinstance(frame, TranscriptionFrame):
                    transcription_frames.append(frame)
                    await transcription_send.send(frame)

            async def capture_input(
                _service: FrameProcessor,
                frame: Frame,
            ) -> None:
                if not isinstance(frame, InputAudioRawFrame):
                    return
                source = frame.metadata.get(SOURCE_CYCLE_METADATA_KEY)
                sample_range = frame.metadata.get(SOURCE_RANGE_METADATA_KEY)
                if isinstance(source, AcousticCycleSource) and isinstance(
                    sample_range,
                    AudioSampleRange,
                ):
                    source_audio_ranges.append((source, sample_range))

            async def capture_receipt(
                service: CycleBoundCartesiaSTTService,
                receipt: FinalizeReceipt,
            ) -> None:
                normalized = service.normalize_receipt(receipt)
                if normalized is not None:
                    normalized_receipts.append(normalized)

            processor.add_event_handler("on_after_push_frame", capture)
            processor.add_event_handler("on_before_process_frame", capture_input)
            processor.add_event_handler("on_finalize_receipt", capture_receipt)
    if session is not None:
        assert any(
            isinstance(processor, SourceAudioCycleProcessor)
            for processor in pipelines[0].processors
        )
    assert output_capture is not None
    return RuntimePipelineHarness(
        task,
        output_capture,
        transport,
        execution,
        session,
        coordinator,
        pipelines[0],
        sockets,
        contexts,
        continuation_events,
        transcription_frames,
        source_audio_ranges,
        normalized_receipts,
        transcription_send,
        transcription_receive,
        twilio_peer,
    )


async def start_pipeline(harness: RuntimePipelineHarness, task_group: TaskGroup) -> None:
    started = anyio.Event()

    @harness.task.event_handler("on_pipeline_started")
    async def pipeline_started(_task: PipelineTask, _frame: Frame) -> None:
        started.set()

    task_group.start_soon(PipelineRunner(handle_sigint=False).run, harness.task)
    with anyio.fail_after(5):
        await started.wait()


async def end_pipeline(harness: RuntimePipelineHarness) -> None:
    await harness.task.queue_frames([EndFrame()])

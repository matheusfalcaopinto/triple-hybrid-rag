"""
Pipecat Bot - Main Pipeline Definition

This module defines the core Pipecat pipeline that replaces the custom SessionActor.
It uses:
- Cartesia or the ai-local gateway for text-to-speech
- CartesiaSTTService for speech-to-text  
- OpenAILLMService for LLM with function calling
- SileroVADAnalyzer for voice activity detection
"""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import closing, nullcontext, suppress
from dataclasses import asdict, replace
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple, cast

from pipecat.adapters.schemas.tools_schema import AdapterType, ToolsSchema
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADAnalyzer, VADParams
from pipecat.frames.frames import TextFrame
from pipecat.observers.user_bot_latency_observer import UserBotLatencyObserver
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.services.cartesia.stt import CartesiaSTTSettings
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.openai.base_llm import OpenAILLMSettings
from pipecat.turns.user_start import (
    MinWordsUserTurnStartStrategy,
    TranscriptionUserTurnStartStrategy,
)
from pipecat.turns.user_turn_strategies import UserTurnStrategies

from .call_interaction import CallInteractionHandle
from .call_lifecycle import (
    CallTerminationHandle,
    activate_call_termination_handle,
    reset_call_termination_handle,
)
from .config import SETTINGS
from .context import (
    CustomerContext,
    apply_voice_language_policy,
    build_system_prompt_with_context,
    prefetch_customer_context,
)
from .llm_config import completion_options
from .observability.call_events import JsonlCallEventObserver, default_call_events_path
from .observability.latency_viz import ResponseLatencyVisualizer
from .observability.pipecat_latency import JsonlUserBotLatencyObserver
from .processors.call_continuation import (
    CallAwareOpenAILLMService as OpenAILLMService,
)
from .processors.call_continuation import (
    CallContinuationCoordinator,
    create_call_aware_context_aggregator,
)
from .processors.call_turn_start import StopCommandUserTurnStartStrategy
from .processors.call_turn_stop import CurrentCycleTurnStopStrategy
from .processors.dtmf import DTMFCollectorProcessor
from .processors.fixed_speech import FIXED_UTTERANCE_ID_METADATA_KEY
from .processors.idle_handler import IdleHandlerProcessor
from .processors.llm_empty_response import LLMEmptyResponseRecoveryProcessor
from .processors.output_lease import IdleOutputAdmission
from .processors.stt_input_capture import SentAudioCaptureProcessor, STTInputCaptureProcessor
from .processors.tts_leading_silence import TTSLeadingSilenceProcessor
from .runtime_profiles import ProfilePreparationError
from .services.cartesia_stt import CartesiaSTTService
from .services.fixed_utterances import FixedUtteranceId
from .services.post_call import (
    POST_CALL_SOURCE_MODULE,
    POST_CALL_SUMMARY_INVOCATION_ID,
    POST_CALL_TRANSCRIPT_INVOCATION_ID,
    PostCallOutcome,
    process_post_call,
)
from .tools._execution import ToolExecutionSession, validate_handler_provenance
from .tools.policy import build_runtime_context

if TYPE_CHECKING:
    from pipecat.processors.audio.audio_buffer_processor import AudioBufferProcessor
    from pipecat.services.tts_service import TTSService

    from .call_validation.scope import CallTestScope
    from .runtime_mvp_session import RuntimeMvpSession
    from .services.recording import FinalAudioCapture
    from .tools._crm_scope import ResolvedCrmScope

_RuntimeAudioBufferProcessor: Any = None
try:
    from pipecat.processors.audio.audio_buffer_processor import (
        AudioBufferProcessor as ImportedAudioBufferProcessor,
    )
    _RuntimeAudioBufferProcessor = ImportedAudioBufferProcessor
    AUDIO_BUFFER_AVAILABLE = True
except ImportError:
    AUDIO_BUFFER_AVAILABLE = False

LLMContextAggregatorPair: Any = None
LLMUserAggregatorParams: Any = None
try:
    from pipecat.processors.aggregators.openai_llm_context import (
        OpenAILLMContext,
        OpenAILLMContextFrame,
    )
except ImportError:
    from pipecat.frames.frames import LLMContextFrame as OpenAILLMContextFrame
    from pipecat.processors.aggregators.llm_context import LLMContext as OpenAILLMContext
    from pipecat.processors.aggregators.llm_response_universal import (
        LLMContextAggregatorPair as RuntimeLLMContextAggregatorPair,
    )
    from pipecat.processors.aggregators.llm_response_universal import (
        LLMUserAggregatorParams as RuntimeLLMUserAggregatorParams,
    )
    LLMContextAggregatorPair = RuntimeLLMContextAggregatorPair
    LLMUserAggregatorParams = RuntimeLLMUserAggregatorParams

logger = logging.getLogger("voice_agent_pipecat.bot")

POST_CALL_PROCESSING_TIMEOUT_SECONDS = 10.0
FINAL_AUDIO_CAPTURE_ATTR = "_voice_agent_final_audio_capture"
IDLE_HANDLER_ATTR = "_voice_agent_idle_handler"
EMPTY_RESPONSE_HANDLER_ATTR = "_voice_agent_empty_response_handler"
CALL_EVENTS_ATTR = "_voice_agent_call_events"
PREFETCH_TASKS_ATTR = "_voice_agent_prefetch_tasks"
INTERACTION_ATTR = "_voice_agent_call_interaction"
CONTINUATION_ATTR = "_voice_agent_call_continuation"
DTMF_ATTR = "_voice_agent_dtmf_collector"
SUITE_EVIDENCE_ATTR = "_voice_agent_suite_evidence"
SUITE_WATCHDOG_ATTR = "_voice_agent_suite_watchdog"
SUITE_WATCHDOG_TASK_ATTR = "_voice_agent_suite_watchdog_task"
MULAW_SAMPLE_RATE = 8000


def _build_vad_analyzer() -> VADAnalyzer:
    """Build the VAD analyzer used for turn detection and interruptions."""
    analyzer = SileroVADAnalyzer(
        params=VADParams(
            confidence=SETTINGS.vad_threshold,
            start_secs=0.2,
            stop_secs=SETTINGS.vad_min_silence_ms / 1000,
            min_volume=SETTINGS.vad_min_volume,
        ),
    )
    analyzer.set_sample_rate(SETTINGS.twilio_sample_rate)
    return analyzer


async def _decode_mulaw_frames_to_pcm(frames: List[bytes]) -> List[bytes]:
    """Decode 8 kHz µ-law frames into 16-bit mono PCM frames for Pipecat output."""
    from pipecat.audio.utils import create_stream_resampler, ulaw_to_pcm

    resampler = create_stream_resampler()
    pcm_frames: List[bytes] = []
    for frame in frames:
        pcm_audio = await ulaw_to_pcm(frame, MULAW_SAMPLE_RATE, MULAW_SAMPLE_RATE, resampler)
        pcm_frames.append(pcm_audio)
    return pcm_frames


def _create_context_aggregator(
    context: "OpenAILLMContext",
    llm: Any,
    *,
    vad_analyzer: Optional[VADAnalyzer] = None,
    current_cycle_stop_strategy: CurrentCycleTurnStopStrategy | None = None,
) -> Any:
    """Create the context aggregator supported by the installed Pipecat version."""
    if LLMContextAggregatorPair is not None:
        if current_cycle_stop_strategy is None:
            user_strategies = UserTurnStrategies(
                start=(
                    [
                        StopCommandUserTurnStartStrategy(),
                        MinWordsUserTurnStartStrategy(min_words=3, use_interim=False),
                    ]
                    if SETTINGS.stt_ambiguous_ack_guard
                    else [TranscriptionUserTurnStartStrategy()]
                ),
            )
        else:
            coordinator = getattr(llm, "continuation_coordinator", None)
            if coordinator is None:
                raise ProfilePreparationError("mvp-core", "turn coordinator is unavailable")
            from .processors.call_turn_start import CandidateCallInputUserTurnStartStrategy

            user_strategies = UserTurnStrategies(
                start=[CandidateCallInputUserTurnStartStrategy(coordinator.input_policy_context)],
                stop=[current_cycle_stop_strategy],
            )
        user_params = LLMUserAggregatorParams(
            vad_analyzer=vad_analyzer,
            audio_idle_timeout=1.0,
            user_turn_strategies=user_strategies,
        )
        return create_call_aware_context_aggregator(
            context,
            user_params=user_params,
            continuation_coordinator=getattr(llm, "continuation_coordinator", None),
        )
    return llm.create_context_aggregator(context)


def _build_latency_observer(
    *,
    call_sid: str,
    trace_id: str,
    on_interruption: Optional[Callable[[], None]] = None,
) -> UserBotLatencyObserver:
    """Persist Pipecat user-to-bot latency measurements into app metrics/logs."""
    return JsonlUserBotLatencyObserver(
        call_sid=call_sid,
        trace_id=trace_id,
        jsonl_path=SETTINGS.latency_metrics_jsonl,
        on_interruption=on_interruption,
    )


def _build_context_tools(
    tools: Optional[List[Dict[str, Any]]],
) -> ToolsSchema | List[Any]:
    """Wrap OpenAI-formatted tool dictionaries for Pipecat's universal context."""
    if not tools:
        return []

    return ToolsSchema(
        standard_tools=[],
        custom_tools={AdapterType.OPENAI: tools},
    )


def _apply_voice_language_policy(prompt: str) -> str:
    """Keep the runtime's voice language policy explicit and idempotent."""
    return apply_voice_language_policy(prompt)


def _merge_customer_prompt(context: Any, enhanced_prompt: str) -> None:
    """Refresh only the system message; preserve already received dialogue and tools."""
    for message in context.messages:
        if message.get("role") == "system":
            message["content"] = enhanced_prompt
            return
    context.messages.insert(0, {"role": "system", "content": enhanced_prompt})


async def _cancel_prefetch_tasks(task: Any) -> None:
    owned = list(getattr(task, PREFETCH_TASKS_ATTR, ()))
    setattr(task, PREFETCH_TASKS_ATTR, [])
    for pending in owned:
        if not pending.done():
            pending.cancel()
    if owned:
        await asyncio.gather(*owned, return_exceptions=True)


def _build_llm_settings(
    *,
    model: str,
    base_url: str,
    max_output_tokens: int,
    thinking_enabled: bool,
) -> OpenAILLMSettings:
    """Build provider-aware Pipecat settings for the OpenAI-compatible LLM."""
    options = completion_options(
        model=model, base_url=base_url, max_output_tokens=max_output_tokens,
        thinking_enabled=thinking_enabled,
    )
    extra = {key: options.pop(key) for key in ("extra_body", "reasoning_effort") if key in options}
    return OpenAILLMService.Settings(model=model, extra=extra, **options)


def _wrap_tool_handlers_for_call_termination(
    tool_handlers: Dict[str, Callable[..., Any]],
    termination_handle: CallTerminationHandle,
    execution_session: ToolExecutionSession,
    interaction: CallInteractionHandle | None = None,
) -> Dict[str, Callable[..., Any]]:
    """Expose the owned call termination handle only while Pipecat tools run."""
    wrapped: Dict[str, Callable[..., Any]] = {}

    for name, handler in tool_handlers.items():
        if not validate_handler_provenance(handler, execution_session):
            raise RuntimeError("tool_handler_invalid_execution_provenance")

        @wraps(handler)
        async def wrapped_handler(params: Any, *, _handler: Callable[..., Any] = handler) -> None:
            token = activate_call_termination_handle(termination_handle)
            try:
                with (
                    interaction.active(invocation_id=str(getattr(params, "tool_call_id", "")))
                    if interaction is not None else nullcontext()
                ):
                    result = _handler(params)
                    if asyncio.iscoroutine(result):
                        await result
            finally:
                reset_call_termination_handle(token)

            await termination_handle.stop_if_requested()

        wrapped_handler.__name__ = getattr(handler, "__name__", f"handler_{name}")
        mutable_wrapped_handler = cast(Any, wrapped_handler)
        mutable_wrapped_handler._voice_agent_execution_session = execution_session
        mutable_wrapped_handler._voice_agent_execution_session_id = execution_session.session_id
        wrapped[name] = wrapped_handler

    return wrapped


def _post_call_outcome_fields(outcome: PostCallOutcome) -> Dict[str, Any]:
    """Return bounded post-call outcome metadata safe for runtime logs."""
    return {
        "status": outcome.status.value,
        "reason": outcome.reason,
        "call_id": outcome.call_id,
        "summary_attempt_id": outcome.summary.attempt_id if outcome.summary else None,
        "summary_status": outcome.summary.status if outcome.summary else None,
        "summary_operation_status": outcome.summary.operation_status if outcome.summary else None,
        "summary_effect_status": outcome.summary.effect_status if outcome.summary else None,
        "summary_error": outcome.summary.error if outcome.summary else None,
        "transcript_attempt_id": outcome.transcript.attempt_id if outcome.transcript else None,
        "transcript_status": outcome.transcript.status if outcome.transcript else None,
        "transcript_operation_status": (
            outcome.transcript.operation_status if outcome.transcript else None
        ),
        "transcript_effect_status": (
            outcome.transcript.effect_status if outcome.transcript else None
        ),
        "transcript_error": outcome.transcript.error if outcome.transcript else None,
    }


def _post_call_session_fields(execution_session: ToolExecutionSession) -> Dict[str, Any]:
    """Return bounded post-call attempt metadata when the outcome task did not finish."""
    summary = execution_session.get_attempt(
        POST_CALL_SUMMARY_INVOCATION_ID,
        POST_CALL_SOURCE_MODULE,
        "save_call_summary",
    )
    transcript = execution_session.get_attempt(
        POST_CALL_TRANSCRIPT_INVOCATION_ID,
        POST_CALL_SOURCE_MODULE,
        "update_call_transcript",
    )
    return {
        "summary_attempt_id": summary.attempt_id if summary else None,
        "summary_operation_status": summary.operation_status if summary else None,
        "summary_effect_status": summary.effect_status if summary else None,
        "transcript_attempt_id": transcript.attempt_id if transcript else None,
        "transcript_operation_status": transcript.operation_status if transcript else None,
        "transcript_effect_status": transcript.effect_status if transcript else None,
    }


async def _stop_suite_watchdog(task: Any) -> None:
    watchdog = getattr(task, SUITE_WATCHDOG_ATTR, None)
    if watchdog is not None:
        watchdog.close()
    monitor = getattr(task, SUITE_WATCHDOG_TASK_ATTR, None)
    if monitor is not None and monitor is not asyncio.current_task():
        monitor.cancel()
        with suppress(asyncio.CancelledError):
            await monitor


async def create_bot_pipeline(
    transport: Any,
    *,
    caller_phone: str = "",
    call_sid: str = "",
    trace_id: str = "",
    tools: Optional[List[Dict[str, Any]]] = None,
    tool_handlers: Optional[Dict[str, Callable[..., Any]]] = None,
    execution_session: ToolExecutionSession | None = None,
    enable_prefetch: bool = True,
    on_interruption: Optional[Callable[[], None]] = None,
    call_type: str = "inbound_support",
    crm_scope: ResolvedCrmScope | None = None,
    termination_handle: CallTerminationHandle | None = None,
    call_test_scope: CallTestScope | None = None,
    interaction: CallInteractionHandle | None = None,
    continuation_coordinator: CallContinuationCoordinator | None = None,
    mvp_session: RuntimeMvpSession | None = None,
) -> Tuple[
    PipelineTask,
    Optional["AudioBufferProcessor"],
    "OpenAILLMContext",
]:
    """
    Create a Pipecat pipeline for voice agent processing.
    
    Args:
        transport: The transport layer (e.g., TwilioTransport)
        caller_phone: The phone number of the caller
        call_sid: The unique call identifier
        trace_id: Trace ID for observability
        tools: List of tool definitions for function calling
        tool_handlers: Dict mapping tool names to handler functions
        enable_prefetch: Whether to prefetch customer context
        on_interruption: Optional callback invoked when Pipecat detects barge-in.
        
    Returns:
        Tuple of (PipelineTask, Optional[AudioBufferProcessor]) - task and audio buffer if enabled
    """
    if execution_session is None:
        raise RuntimeError("tool_execution_context_required")
    if execution_session.is_closed:
        raise RuntimeError("tool_execution_session_closed")
    if mvp_session is not None and (
        not mvp_session.active or mvp_session.scope.call != call_sid
        or mvp_session.coordinator is not continuation_coordinator
    ):
        raise RuntimeError("mvp_session_authority_mismatch")
    runtime_context = build_runtime_context(
        crm_scope=crm_scope,
        execution_session=execution_session,
        **({"call_test_scope": call_test_scope} if call_test_scope is not None else {}),
    )
    if not execution_session.validate_context(runtime_context):
        raise RuntimeError("tool_execution_authority_mismatch")
    if call_test_scope is not None:
        from .call_validation.store import SuiteStore

        with closing(SuiteStore(call_test_scope.run_dir)) as store:
            store.claim_execution(call_test_scope, execution_session.session_id)
    for handler in (tool_handlers or {}).values():
        if not validate_handler_provenance(handler, execution_session):
            raise RuntimeError("tool_handler_invalid_execution_provenance")

    start_time = time.monotonic()
    interaction = interaction or CallInteractionHandle(call_id=call_sid)
    if continuation_coordinator is None:
        if mvp_session is not None:
            from .runtime_mvp_session import MvpCallContinuationCoordinator

            continuation_coordinator = MvpCallContinuationCoordinator(
                mvp_session, execution_session.session_id,
                ambiguous_ack_guard=SETTINGS.stt_ambiguous_ack_guard,
            )
        else:
            continuation_coordinator = CallContinuationCoordinator(
                call_id=call_sid,
                session_id=execution_session.session_id,
                ambiguous_ack_guard=SETTINGS.stt_ambiguous_ack_guard,
            )
    candidate_components = None
    if mvp_session is not None:
        from .runtime_mvp_pipeline import create_candidate_pipeline_components

        candidate_components = create_candidate_pipeline_components(
            mvp_session,
            continuation_coordinator,
        )
    suite_evidence = None
    if call_test_scope is not None:
        from .call_validation.evidence import CallSuiteEvidence

        suite_evidence = CallSuiteEvidence(
            call_test_scope, execution_session.session_id, caller_phone,
        )
        continuation_coordinator.on_event = suite_evidence.on_continuation
        continuation_coordinator.on_tool_receipt = lambda payload: suite_evidence.record(
            "tool_delivery", payload,
        )
        interaction._on_event = lambda event: suite_evidence.record("wait", asdict(event))
    logger.info(
        "Creating Pipecat pipeline for call_sid=%s, caller=%s",
        call_sid,
        caller_phone,
    )
    
    # ──────────────────────────────────────────────────────────────────────────
    # Customer Context Prefetch (Parallel or Blocking based on config)
    # ──────────────────────────────────────────────────────────────────────────
    
    customer_context: Optional[CustomerContext] = None
    prefetch_task: Optional[asyncio.Task] = None
    start_parallel_prefetch = False
    prefetch_options: dict[str, Any] = {"crm_scope": crm_scope}
    if call_test_scope is not None:
        prefetch_options["tool_context"] = replace(runtime_context, operation_origin="prefetch")
    
    if enable_prefetch and caller_phone:
        if SETTINGS.parallel_context_prefetch:
            # Start only after the owning task exists, so a provider setup
            # failure cannot leave an unowned lookup running.
            start_parallel_prefetch = True
        else:
            # BLOCKING: Wait for prefetch to complete (legacy behavior)
            try:
                customer_context = await asyncio.wait_for(
                    prefetch_customer_context(caller_phone, **prefetch_options),
                    timeout=SETTINGS.prefetch_timeout,
                )
                logger.info(
                    "Customer context prefetched: known=%s, name=%s",
                    customer_context.is_known,
                    customer_context.name or "N/A",
                )
            except asyncio.TimeoutError:
                logger.warning("Customer prefetch timed out")
            except Exception as e:
                logger.warning("Customer prefetch failed: %s", e)
    
    # ──────────────────────────────────────────────────────────────────────────
    # Initialize AI Services
    # ──────────────────────────────────────────────────────────────────────────
    
    # Speech-to-Text (Cartesia Ink Whisper)
    stt = (
        candidate_components.stt
        if candidate_components is not None
        else CartesiaSTTService(
            api_key=SETTINGS.cartesia_api_key,
            settings=CartesiaSTTSettings(
                model=SETTINGS.cartesia_stt_model,
                language=SETTINGS.cartesia_stt_language,
            ),
            sample_rate=8000,
            ttfs_p99_latency=SETTINGS.cartesia_stt_ttfs_p99_latency,
        )
    )

    tts: TTSService
    if candidate_components is not None:
        tts = candidate_components.tts
    elif SETTINGS.tts_provider == "ai-local":
        from .services.local_tts import LocalTTSService

        tts = LocalTTSService.from_settings(SETTINGS)
        logger.info(
            "Local TTS configured: model=%s, endpoint=%s",
            SETTINGS.local_tts_model,
            SETTINGS.local_tts_base_url,
        )
    else:
        from pipecat.services.tts_service import TextAggregationMode
        from pipecat.transcriptions.language import Language

        aggregation_mode = TextAggregationMode(SETTINGS.cartesia_text_aggregation_mode)
        # TOKEN's provider default is 3000 ms. Bound it explicitly, and avoid
        # stacking provider buffering on top of client sentence aggregation.
        buffer_delay_ms = (
            SETTINGS.cartesia_max_buffer_delay_ms
            if aggregation_mode == TextAggregationMode.TOKEN else 0
        )
        tts = CartesiaTTSService(
            api_key=SETTINGS.cartesia_api_key,
            voice_id=SETTINGS.cartesia_voice_id,
            model=SETTINGS.cartesia_tts_model,
            sample_rate=SETTINGS.cartesia_sample_rate,
            params=CartesiaTTSService.InputParams(language=Language.PT),
            text_aggregation_mode=aggregation_mode,
            max_buffer_delay_ms=buffer_delay_ms,
        )
        logger.info(
            "Cartesia TTS text mode=%s buffer_delay_ms=%d",
            aggregation_mode.value, buffer_delay_ms,
        )
    
    # LLM (OpenAI with function calling)
    llm_settings = _build_llm_settings(
        model=SETTINGS.openai_model,
        base_url=SETTINGS.openai_base_url,
        max_output_tokens=SETTINGS.openai_max_output_tokens,
        thinking_enabled=SETTINGS.llm_thinking_enabled,
    )
    llm = OpenAILLMService(
        api_key=SETTINGS.openai_api_key,
        base_url=SETTINGS.openai_base_url,
        settings=llm_settings,
        continuation_coordinator=continuation_coordinator,
        enable_async_tool_cancellation=False,
        function_call_timeout_secs=None,
    )
    logger.info(
        "LLM configured: model=%s, max_output_tokens=%d, thinking_requested=%s",
        SETTINGS.openai_model,
        SETTINGS.openai_max_output_tokens,
        "enabled" if SETTINGS.llm_thinking_enabled else "disabled",
    )
    
    # Register tools for function calling
    if tools and tool_handlers:
        exposed_tool_names = {
            tool.get("function", {}).get("name")
            for tool in tools
            if tool.get("type") == "function"
        }
        tool_handlers = {
            name: handler
            for name, handler in tool_handlers.items()
            if name in exposed_tool_names
        }
        for tool in tools:
            tool_name = tool.get("function", {}).get("name")
            if tool_name and tool_name in tool_handlers:
                llm.register_function(
                    tool_name,
                    tool_handlers[tool_name],
                    cancel_on_interruption=tool_name not in {
                        "get_customer_facts", "get_pending_tasks",
                    },
                    timeout_secs=None,
                )
        logger.info("Registered %d tools with LLM", len(tool_handlers))

    context_tools = _build_context_tools(tools)
    
    # ──────────────────────────────────────────────────────────────────────────
    # Context Management
    # ──────────────────────────────────────────────────────────────────────────
    
    # Load and enhance system prompt
    base_prompt = SETTINGS.get_system_prompt()
    if call_test_scope is not None:
        with closing(SuiteStore(call_test_scope.run_dir)) as store:
            base_prompt += "\n\n" + store.context_text(call_test_scope)
    system_prompt = _apply_voice_language_policy(
        build_system_prompt_with_context(
            base_prompt,
            customer_context=customer_context,
            caller_phone=caller_phone,
            service_timezone=SETTINGS.timezone,
        )
    )
    
    # Create LLM context with system message
    # Note: Initial greeting uses pre-recorded audio, not LLM-generated
    messages = [
        {"role": "system", "content": system_prompt},
    ]
    
    context = OpenAILLMContext(messages=messages, tools=context_tools)
    continuation_coordinator.bind_context(context)
    if suite_evidence is not None:
        suite_evidence.context = context
    vad_analyzer = _build_vad_analyzer()
    source_audio_processor = None
    current_cycle_stop_strategy = None
    if candidate_components is not None:
        from .runtime_mvp_pipeline import (
            bind_current_cycle_receipts,
            create_current_cycle_stop_strategy,
            create_source_audio_processor,
        )

        source_audio_processor = create_source_audio_processor(
            candidate_components,
            vad_analyzer,
        )
        current_cycle_stop_strategy = create_current_cycle_stop_strategy(
            continuation_coordinator,
        )
        bind_current_cycle_receipts(candidate_components, current_cycle_stop_strategy)
    context_aggregator = _create_context_aggregator(
        context,
        llm,
        vad_analyzer=None if source_audio_processor is not None else vad_analyzer,
        current_cycle_stop_strategy=current_cycle_stop_strategy,
    )
    logger.info(
        "Silero VAD configured: sample_rate=%d, confidence=%.2f, stop_secs=%.3f, min_volume=%.3f",
        SETTINGS.twilio_sample_rate,
        SETTINGS.vad_threshold,
        SETTINGS.vad_min_silence_ms / 1000,
        SETTINGS.vad_min_volume,
    )
    
    # ──────────────────────────────────────────────────────────────────────────
    # Audio Recording Buffer (optional)
    # ──────────────────────────────────────────────────────────────────────────
    
    audio_buffer: Optional["AudioBufferProcessor"] = None
    final_audio_capture: Optional["FinalAudioCapture"] = None
    if (
        SETTINGS.recording_enabled
        and AUDIO_BUFFER_AVAILABLE
        and _RuntimeAudioBufferProcessor is not None
    ):
        from .services.recording import FinalAudioCapture

        audio_buffer = _RuntimeAudioBufferProcessor(
            sample_rate=SETTINGS.recording_sample_rate,
            num_channels=1,
        )
        final_audio_capture = FinalAudioCapture()
        final_audio_capture.attach(audio_buffer)
        setattr(audio_buffer, FINAL_AUDIO_CAPTURE_ATTR, final_audio_capture)
        # Start recording immediately
        await audio_buffer.start_recording()
        logger.info("Audio recording enabled for call_sid=%s", call_sid)
    elif SETTINGS.recording_enabled and not AUDIO_BUFFER_AVAILABLE:
        logger.warning("Recording enabled but AudioBufferProcessor not available")
    
    # ──────────────────────────────────────────────────────────────────────────
    # Idle Handler (User Inactivity Detection)
    # ──────────────────────────────────────────────────────────────────────────
    
    idle_handler = IdleHandlerProcessor(
        warning_seconds=SETTINGS.user_idle_warning_seconds,
        timeout_seconds=SETTINGS.user_idle_timeout_seconds,
        max_warnings=SETTINGS.user_idle_max_warnings,
        warning_message="Você ainda está aí? Posso ajudar em algo mais?",
        goodbye_message=(
            "Como não recebi resposta, vou encerrar a ligação. Até logo!"
            if candidate_components is not None
            else "Como não recebi resposta, vou encerrar a ligação. Obrigado por ligar!"
        ),
        idle_output_admitter=(
            continuation_coordinator.admit_idle_output
            if candidate_components is not None
            else None
        ),
        idle_output_drainer=(
            mvp_session.drain_idle_output
            if candidate_components is not None and mvp_session is not None
            else None
        ),
        idle_terminal_claim=(
            termination_handle.claim_idle_termination
            if candidate_components is not None and termination_handle is not None
            else None
        ),
        idle_terminal_stop=(
            termination_handle.stop_if_requested
            if candidate_components is not None and termination_handle is not None
            else None
        ),
        idle_output_revoker=(
            (
                lambda admission, reopen_terminal: continuation_coordinator.revoke_idle_output(
                    admission,
                    reopen_terminal=reopen_terminal,
                )
            )
            if candidate_components is not None else None
        ),
        idle_output_completer=(
            lambda admission: continuation_coordinator.complete_idle_output(admission)
            if candidate_components is not None
            else None
        ),
    )
    interaction.attach_idle(idle_handler)
    if candidate_components is not None:
        continuation_coordinator.on_candidate_input_settled = (
            idle_handler.candidate_input_settled
        )

        def on_clarification_ready(request: Any) -> None:
            frame = TextFrame("Não entendi bem. Pode repetir?")
            frame.metadata[FIXED_UTTERANCE_ID_METADATA_KEY] = FixedUtteranceId.CLARIFICATION
            frame.metadata["source"] = "clarification"
            task.queue_frames([frame])

        continuation_coordinator.on_clarification_ready = on_clarification_ready
        previous_idle_completion = continuation_coordinator.on_idle_output_completed

        def on_idle_output_completed(admission: IdleOutputAdmission) -> None:
            if previous_idle_completion is not None:
                previous_idle_completion(admission)
            idle_handler.candidate_output_completed(admission)

        continuation_coordinator.on_idle_output_completed = on_idle_output_completed
    continuation_coordinator.on_silent_complete = lambda _receipt: interaction.silent_completion()

    async def observe_activity(_processor: Any, frame: Any, _direction: Any = None) -> None:
        from pipecat.frames.frames import TranscriptionFrame, UserStartedSpeakingFrame

        if isinstance(frame, (UserStartedSpeakingFrame, TranscriptionFrame)):
            interaction.notify_activity("voice")
        if suite_evidence is not None and isinstance(frame, TranscriptionFrame):
            suite_evidence.record("transcription", {"text": frame.text, "frame_id": frame.id})

    idle_handler.add_event_handler("on_before_process_frame", observe_activity)

    async def on_keypad_code(payload: Any) -> None:
        if suite_evidence is not None:
            suite_evidence.record("dtmf_code", payload.as_dict())
        result = continuation_coordinator.submit_dtmf(payload.as_dict())
        if asyncio.iscoroutine(result):
            await result

    dtmf_collector = DTMFCollectorProcessor(on_code=on_keypad_code, interaction=interaction)
    logger.info(
        "Idle handler configured: warn=%.1fs, legacy_timeout_unused=%.1fs, max_warnings=%d",
        SETTINGS.user_idle_warning_seconds,
        SETTINGS.user_idle_timeout_seconds,
        SETTINGS.user_idle_max_warnings,
    )
    
    response_recovery = LLMEmptyResponseRecoveryProcessor(
        call_sid=call_sid,
        can_recover=lambda: (
            not execution_session.is_closed
            and interaction.is_active
            and (termination_handle is None or not termination_handle.is_ending)
        ),
    )
    llm.add_event_handler("on_before_process_frame", response_recovery.observe_llm_frame)
    
    # ──────────────────────────────────────────────────────────────────────────
    # Build Pipeline
    # ──────────────────────────────────────────────────────────────────────────
    
    # The pipeline flows:
    # Input -> STT -> IdleHandler -> Context(user)
    # -> LLM -> EmptyResponseRecovery -> TTS -> LeadingSilence -> Output
    # -> [AudioBuffer] -> Context(assistant)
    # Note: VAD is handled by the user context aggregator so it can emit
    # Pipecat interruption frames for barge-in and user-turn boundaries.
    
    pipeline_processors = [
        transport.input(),                # Receive audio from Twilio (via WebSocket)
    ]
    if SETTINGS.stt_diagnostic_capture_dir:
        pipeline_processors.append(
            STTInputCaptureProcessor(
                directory=Path(SETTINGS.stt_diagnostic_capture_dir),
                call_sid=call_sid,
            )
        )

    pipeline_processors.append(dtmf_collector)
    if source_audio_processor is not None:
        pipeline_processors.append(source_audio_processor)
    pipeline_processors.extend([
        stt,                             # Speech-to-text
        idle_handler,                    # User inactivity detection
        context_aggregator.user(),       # Add user message to context
        llm,                             # LLM processing (with function calling)
        response_recovery,               # Audible recovery for empty completions
    ])
    if candidate_components is not None:
        pipeline_processors.append(candidate_components.fixed_speech)
    if candidate_components is not None:
        pipeline_processors.append(candidate_components.tts_input_gate)
    pipeline_processors.append(tts)
    if candidate_components is not None:
        pipeline_processors.append(candidate_components.fixed_speech_emitter)
        pipeline_processors.append(candidate_components.tts_stamper)
    pipeline_processors.append(TTSLeadingSilenceProcessor(
        enabled=SETTINGS.tts_trim_leading_silence,
    ))
    if candidate_components is not None:
        pipeline_processors.append(candidate_components.output_gate)
    pipeline_processors.append(transport.output())
    if SETTINGS.stt_diagnostic_capture_dir:
        pipeline_processors.append(
            SentAudioCaptureProcessor(
                directory=Path(SETTINGS.stt_diagnostic_capture_dir),
                call_sid=call_sid,
            )
        )

    if audio_buffer:
        pipeline_processors.append(audio_buffer)  # Capture caller + transmitted bot audio

    pipeline_processors.append(context_aggregator.assistant())  # Add assistant response to context

    
    pipeline = Pipeline(pipeline_processors)
    
    # ──────────────────────────────────────────────────────────────────────────
    # Create Pipeline Task
    # ──────────────────────────────────────────────────────────────────────────
    
    response_latency = ResponseLatencyVisualizer(
        call_sid=call_sid,
        enabled=SETTINGS.enable_latency_viz,
    )

    suite_watchdog = None

    def on_pipeline_event(event: dict[str, Any]) -> None:
        response_latency.on_event(event)
        event_name = event.get("event")
        if suite_watchdog is not None:
            if event_name == "audio_chunk_sent":
                suite_watchdog.observe_audio(
                    useful=bool(event.get("audio", {}).get("is_non_silent")),
                )
            elif event_name == "vad_user_started":
                suite_watchdog.observe_user_speech(True)
            elif event_name in {"vad_user_stopped", "user_turn_stopped"}:
                suite_watchdog.observe_user_speech(False)
        # Chunk callbacks are live-only. Persist milestones and summaries,
        # keeping synchronous SQLite writes off the 50-chunks/second media path.
        if suite_evidence is not None and not str(event_name).startswith("audio_chunk_"):
            suite_evidence.record("pipeline_event", event)

    call_events = JsonlCallEventObserver(
        call_sid=call_sid,
        trace_id=trace_id or call_sid,
        jsonl_path=default_call_events_path(call_sid, base_dir=SETTINGS.call_events_dir),
        output_processor=transport.output(),
        tts_processor=tts,
        on_event=on_pipeline_event,
    )
    response_latency.on_report = lambda report: call_events.write_lifecycle(
        "response_latency", **report,
    )
    tts.add_event_handler("on_tts_request", call_events.on_tts_request)
    tts.add_event_handler("on_before_process_frame", call_events.on_before_tts_process_frame)
    stt.add_event_handler(
        "on_finalize_submitted",
        lambda _service: call_events.write_lifecycle("stt_finalize_submitted"),
    )
    stt.add_event_handler(
        "on_flush_done",
        lambda _service, _data: call_events.write_lifecycle("stt_flush_done"),
    )
    if suite_evidence is not None:
        async def record_synthetic_tts_text(_service: Any, context_id: str, text: str) -> None:
            suite_evidence.record("tts_request", {"context_id": context_id, "text": text})

        tts.add_event_handler("on_tts_request", record_synthetic_tts_text)
    task = PipelineTask(
        pipeline,
        observers=[
            call_events,
            _build_latency_observer(
                call_sid=call_sid,
                trace_id=trace_id or call_sid,
                on_interruption=on_interruption,
            ),
        ],
        params=PipelineParams(
            audio_in_sample_rate=8000,    # Twilio uses 8kHz
            audio_out_sample_rate=8000,   # Twilio uses 8kHz
            enable_metrics=SETTINGS.enable_metrics,
            enable_usage_metrics=SETTINGS.enable_usage_metrics,
        ),
    )
    setattr(task, IDLE_HANDLER_ATTR, idle_handler)
    setattr(task, EMPTY_RESPONSE_HANDLER_ATTR, response_recovery)
    setattr(task, CALL_EVENTS_ATTR, call_events)
    setattr(task, INTERACTION_ATTR, interaction)
    setattr(task, CONTINUATION_ATTR, continuation_coordinator)
    setattr(task, DTMF_ATTR, dtmf_collector)
    setattr(task, SUITE_EVIDENCE_ATTR, suite_evidence)

    async def queue_continuation(_receipt: Any) -> None:
        if interaction.is_active and not execution_session.is_closed:
            await task.queue_frames([OpenAILLMContextFrame(context)])

    continuation_coordinator.on_generation_ready = queue_continuation

    if call_test_scope is not None:
        from .call_validation.watchdog import CallSuiteWatchdog

        with closing(SuiteStore(call_test_scope.run_dir)) as store:
            limits = store.call_limits(call_test_scope)
        if not limits["is_rehearsal"]:
            async def stop_at_suite_limit(receipt: Any) -> None:
                suite_evidence.record("call_limit_reached", asdict(receipt))
                interaction.close()
                continuation_coordinator.close()
                dtmf_collector.close()
                response_recovery.deactivate()
                await idle_handler.deactivate()
                with closing(SuiteStore(call_test_scope.run_dir)) as store:
                    store.close_call(call_sid, reason=receipt.reason)
                await task.cancel()

            suite_watchdog = CallSuiteWatchdog(
                call_name=limits["case_group"],
                remaining_total_seconds=limits["remaining_connected_seconds"],
                interaction=interaction,
                on_stop=stop_at_suite_limit,
            )
            setattr(task, SUITE_WATCHDOG_ATTR, suite_watchdog)

            @task.event_handler("on_pipeline_started")
            async def start_suite_watchdog(_task: Any, _frame: Any) -> None:
                with closing(SuiteStore(call_test_scope.run_dir)) as store:
                    current_limits = store.call_limits(call_test_scope)
                suite_watchdog.start(
                    connected_elapsed_seconds=current_limits["local_duration_seconds"],
                )
                suite_evidence.record("call_limits", current_limits)

                async def monitor_limits() -> None:
                    while interaction.is_active:
                        if await suite_watchdog.tick() is not None:
                            return
                        await asyncio.sleep(0.25)

                setattr(task, SUITE_WATCHDOG_TASK_ATTR, asyncio.create_task(monitor_limits()))

    @task.event_handler("on_pipeline_finished")
    async def close_call_controls(_task: Any, _frame: Any) -> None:
        interaction.close()
        continuation_coordinator.close()
        dtmf_collector.close()
        await idle_handler.deactivate()
        await _stop_suite_watchdog(task)
        await _cancel_prefetch_tasks(task)
    
    # ──────────────────────────────────────────────────────────────────────────
    # Background Context Injection (for parallel prefetch)
    # ──────────────────────────────────────────────────────────────────────────
    
    if start_parallel_prefetch:
        prefetch_task = asyncio.create_task(
            prefetch_customer_context(caller_phone, **prefetch_options),
            name=f"prefetch-{call_sid[:8]}",
        )

        async def inject_customer_context() -> None:
            """Inject customer context when prefetch completes."""
            try:
                customer_ctx = await asyncio.wait_for(
                    prefetch_task,
                    timeout=SETTINGS.prefetch_timeout
                )
                
                if customer_ctx and customer_ctx.is_known:
                    logger.info(
                        "Injecting customer context: id=%s, name=%s",
                        customer_ctx.customer_id,
                        customer_ctx.name or "Unknown"
                    )
                    
                    # Build enhanced prompt with customer data
                    enhanced_prompt = _apply_voice_language_policy(
                        build_system_prompt_with_context(
                            base_prompt,
                            customer_context=customer_ctx,
                            caller_phone=caller_phone,
                            service_timezone=SETTINGS.timezone,
                        )
                    )
                    
                    # Do not replace the live context or trigger an unsolicited
                    # completion when a slow lookup finishes after caller input.
                    _merge_customer_prompt(context, enhanced_prompt)
                    call_events.write_lifecycle("prefetch_context_updated")
                    logger.info("Customer context injected successfully")
                else:
                    logger.info("No customer context to inject (unknown caller)")
                    
            except asyncio.TimeoutError:
                logger.warning(
                    "Customer prefetch timed out for %s",
                    caller_phone[:6] + "****" if len(caller_phone) > 6 else caller_phone
                )
            except asyncio.CancelledError:
                logger.debug("Customer prefetch cancelled")
            except Exception as e:
                logger.error("Failed to inject customer context: %s", e)
        
        injection_task = asyncio.create_task(
            inject_customer_context(),
            name=f"inject-{call_sid[:8]}"
        )
        setattr(task, PREFETCH_TASKS_ATTR, [prefetch_task, injection_task])
    
    setup_time = (time.monotonic() - start_time) * 1000
    logger.info(
        "Pipecat pipeline created in %.1fms for call_sid=%s%s",
        setup_time,
        call_sid,
        " (context loading in background)" if prefetch_task else "",
    )
    
    return task, audio_buffer, context


async def run_bot(
    transport: Any,
    caller_phone: str = "",
    call_sid: str = "",
    tools: Optional[List[Dict[str, Any]]] = None,
    tool_handlers: Optional[Dict[str, Callable[..., Any]]] = None,
    skip_greeting: bool = False,
    trace_id: str = "",
    on_interruption: Optional[Callable[[], None]] = None,
    call_type: str = "inbound_support",
    crm_scope: ResolvedCrmScope | None = None,
    call_test_scope: CallTestScope | None = None,
    mvp_session: RuntimeMvpSession | None = None,
) -> None:
    """
    Run the bot pipeline to completion.
    
    Args:
        transport: The transport layer
        caller_phone: Caller's phone number
        call_sid: Call identifier
        tools: Pre-cached tool definitions (from app.state)
        tool_handlers: Pre-cached tool handlers (from app.state)
        skip_greeting: If True, skip playing greeting (already sent via direct injection)
        on_interruption: Optional callback invoked when Pipecat detects barge-in.
    """
    # Tool definitions can be safely cached, but handlers capture their runtime
    # context. Rebuild built-in handlers for each invocation so a missing CRM
    # scope cannot reuse callbacks previously bound to another call/org.
    from .tools import get_all_tools, get_tool_handlers

    if mvp_session is not None and (
        not mvp_session.active or mvp_session.scope.call != call_sid
    ):
        raise RuntimeError("mvp_session_authority_mismatch")
    suite_options = {"call_test_scope": call_test_scope} if call_test_scope is not None else {}
    runtime_context = build_runtime_context(crm_scope=crm_scope, **suite_options)
    execution_session = ToolExecutionSession.from_runtime_context(
        runtime_context,
        call_sid=call_sid,
    )
    interaction = CallInteractionHandle(call_id=call_sid)
    if mvp_session is not None:
        from .runtime_mvp_session import MvpCallContinuationCoordinator

        continuation_coordinator = MvpCallContinuationCoordinator(
            mvp_session, execution_session.session_id,
            ambiguous_ack_guard=SETTINGS.stt_ambiguous_ack_guard,
        )
    else:
        continuation_coordinator = CallContinuationCoordinator(
            call_id=call_sid,
            session_id=execution_session.session_id,
            ambiguous_ack_guard=SETTINGS.stt_ambiguous_ack_guard,
        )

    try:
        if mvp_session is not None:
            required_names = mvp_session.profile.tool_names
            tools = get_all_tools(
                crm_scope=crm_scope, execution_session=execution_session,
                allowlist=list(required_names), call_test_scope=call_test_scope,
            )
            available_names = tuple(tool["function"]["name"] for tool in tools)
            if len(available_names) != len(required_names) or set(available_names) != set(
                required_names
            ):
                raise ProfilePreparationError("mvp-core", "required call tools are unavailable")
            tools = sorted(tools, key=lambda tool: required_names.index(tool["function"]["name"]))
        elif tools is None or call_test_scope is not None:
            tools = get_all_tools(crm_scope=crm_scope, **suite_options)

        # Startup-cached handlers do not carry per-call authority. Rebuild all
        # executable callbacks for the current owned session.
        tool_handlers = get_tool_handlers(
            crm_scope=crm_scope,
            execution_session=execution_session,
            continuation_coordinator=continuation_coordinator,
            allowlist=list(mvp_session.profile.tool_names) if mvp_session is not None else None,
            call_test_scope=call_test_scope,
        )
        if mvp_session is not None and set(tool_handlers) != set(mvp_session.profile.tool_names):
            raise ProfilePreparationError("mvp-core", "required call handlers are unavailable")

        if crm_scope is not None:
            logger.info("Tools bound with explicit CRM scope for call_sid=%s", call_sid)
        elif tool_handlers:
            logger.info("Tools bound without CRM scope for call_sid=%s", call_sid)
        else:
            logger.info("No tool handlers available for call_sid=%s", call_sid)

        logger.info(
            "Starting bot with %d tools for call_sid=%s",
            len(tools), call_sid,
        )

        # Track call start time for duration calculation
        call_start_time = time.monotonic()

        termination_handle = CallTerminationHandle(call_sid=call_sid)
    except BaseException:
        interaction.close()
        continuation_coordinator.close()
        execution_session.close()
        if mvp_session is not None:
            mvp_session.close()
        raise
    try:
        active_tool_handlers = _wrap_tool_handlers_for_call_termination(
            dict(tool_handlers),
            termination_handle,
            execution_session,
            interaction,
        )
        task, audio_buffer, llm_context = await create_bot_pipeline(
            transport,
            caller_phone=caller_phone,
            call_sid=call_sid,
            trace_id=trace_id,
            tools=tools,
            tool_handlers=active_tool_handlers,
            execution_session=execution_session,
            on_interruption=on_interruption,
            call_type=call_type,
            crm_scope=crm_scope,
            termination_handle=termination_handle,
            interaction=interaction,
            continuation_coordinator=continuation_coordinator,
            mvp_session=mvp_session,
            call_test_scope=call_test_scope,
        )
    except BaseException:
        interaction.close()
        continuation_coordinator.close()
        execution_session.close()
        if mvp_session is not None:
            mvp_session.close()
        raise
    final_audio_capture = (
        getattr(audio_buffer, FINAL_AUDIO_CAPTURE_ATTR, None) if audio_buffer is not None else None
    )
    call_events = getattr(task, CALL_EVENTS_ATTR, None)
    try:
        termination_handle.attach_task(task)
    except BaseException:
        interaction.close()
        continuation_coordinator.close()
        getattr(task, DTMF_ATTR).close()
        await getattr(task, IDLE_HANDLER_ATTR).deactivate()
        await _stop_suite_watchdog(task)
        await _cancel_prefetch_tasks(task)
        execution_session.close()
        if mvp_session is not None:
            mvp_session.close()
        raise
    
    try:
        runner = PipelineRunner(handle_sigint=False)
        
        client_disconnected = False

        # Disarm the timer before slow STT/provider shutdown can delay CancelFrame.
        @transport.event_handler("on_client_disconnected")
        async def on_client_disconnected(transport: Any, client: Any) -> None:
            nonlocal client_disconnected
            client_disconnected = True
            interaction.close()
            continuation_coordinator.close()
            await _stop_suite_watchdog(task)
            dtmf_collector = getattr(task, DTMF_ATTR, None)
            if dtmf_collector is not None:
                dtmf_collector.close()
            if call_test_scope is not None:
                from .call_validation.store import SuiteStore

                store = SuiteStore(call_test_scope.run_dir)
                try:
                    store.close_call(call_sid)
                finally:
                    store.close()
            logger.info("Client disconnected for call_sid=%s", call_sid)
            if call_events is not None:
                call_events.write_lifecycle("client_disconnected")
            idle_handler = getattr(task, IDLE_HANDLER_ATTR, None)
            if idle_handler is not None:
                await idle_handler.deactivate()
            response_recovery = getattr(task, EMPTY_RESPONSE_HANDLER_ATTR, None)
            if response_recovery is not None:
                response_recovery.deactivate()
            await _cancel_prefetch_tasks(task)
            await task.cancel()

        from pipecat.frames.frames import (
            LLMRunFrame,
            TTSAudioRawFrame,
            TTSStartedFrame,
            TTSStoppedFrame,
        )
        
        # Play pre-recorded greeting through the pipeline when configured.
        greeting_scheduled = skip_greeting
        if SETTINGS.greeting_audio_enabled and not skip_greeting:
            try:
                from .services.pre_recorded import get_clip_frames
                frames = get_clip_frames(SETTINGS.greeting_audio_clip)
                
                if not frames:
                    raise FileNotFoundError(
                        f"Audio clip contained no frames: {SETTINGS.greeting_audio_clip}"
                    )

                pcm_frames = await _decode_mulaw_frames_to_pcm(frames)
                greeting_context_id = f"greeting-{call_sid}"
                audio_frames = [
                    TTSAudioRawFrame(
                        audio=audio_data,
                        sample_rate=MULAW_SAMPLE_RATE,
                        num_channels=1,
                        context_id=greeting_context_id,
                    )
                    for audio_data in pcm_frames
                ]
                greeting_frames = [
                    TTSStartedFrame(context_id=greeting_context_id),
                    *audio_frames,
                    TTSStoppedFrame(context_id=greeting_context_id),
                ]
                for greeting_frame in greeting_frames:
                    greeting_frame.metadata.update({
                        "source": "prerecorded",
                        "clip": SETTINGS.greeting_audio_clip,
                    })

                # Audio queued at task entry also reaches STT: its AudioRawFrame
                # dispatcher accepts output audio. Wait for transport readiness,
                # then use its normal paced, interruptible output queue directly.
                @task.event_handler("on_pipeline_started")
                async def send_greeting(started_task: Any, frame: Any) -> None:
                    if client_disconnected:
                        return
                    try:
                        if call_events is not None:
                            call_events.write_lifecycle(
                                "greeting_queued", clip=SETTINGS.greeting_audio_clip,
                                context_id=greeting_context_id, media_source="prerecorded",
                                duration_ms=len(audio_frames) * 20, played=False,
                            )
                        for greeting_frame in greeting_frames:
                            if client_disconnected:
                                return
                            await transport.output().queue_frame(greeting_frame)
                        logger.info(
                            "Pre-recorded greeting queued to output: call_sid=%s clip=%s "
                            "frames=%d duration_ms=%d",
                            call_sid, SETTINGS.greeting_audio_clip,
                            len(audio_frames), len(audio_frames) * 20,
                        )
                    except Exception:
                        logger.exception("Greeting output failed for call_sid=%s", call_sid)
                        if not client_disconnected:
                            await started_task.queue_frames([LLMRunFrame()])

                greeting_scheduled = True
                    
            except Exception as e:
                logger.warning(
                    "pre-recorded greeting unavailable; falling back to LLM greeting: %s",
                    e,
                )
        
        # If no pre-recorded greeting, trigger LLM greeting
        if not greeting_scheduled and not client_disconnected:
            logger.info("Triggering LLM greeting")
            await task.queue_frames([LLMRunFrame()])

        # Just run the pipeline - FastAPIWebsocketTransport handles WebSocket internally
        await runner.run(task)
    except asyncio.CancelledError:
        logger.info("Bot pipeline cancelled for call_sid=%s", call_sid)
    except Exception as e:
        logger.exception("Bot pipeline error for call_sid=%s: %s", call_sid, e)
        raise
    finally:
        try:
            interaction.close()
            continuation_coordinator.close()
            await _stop_suite_watchdog(task)
            await _cancel_prefetch_tasks(task)
            suite_evidence = getattr(task, SUITE_EVIDENCE_ATTR, None)
            if call_test_scope is not None:
                from .call_validation.store import SuiteStore

                store = SuiteStore(call_test_scope.run_dir)
                try:
                    store.close_call(call_sid, reason="pipeline_finished")
                finally:
                    store.close()
            # Calculate call duration
            call_duration = time.monotonic() - call_start_time

            # Save recording on call end
            if audio_buffer and SETTINGS.recording_enabled:
                try:
                    from .services.recording import get_recording_service

                    if (
                        final_audio_capture is not None
                        and getattr(audio_buffer, "_recording", False)
                    ):
                        await audio_buffer.stop_recording()
                        captured_audio = await final_audio_capture.wait_for_audio(timeout=0.1)
                    elif final_audio_capture is not None:
                        captured_audio = final_audio_capture.captured_audio
                    else:
                        await audio_buffer.stop_recording()
                        captured_audio = None

                    recording_service = get_recording_service()
                    recording_path = await recording_service.save_captured_recording(
                        captured_audio,
                        call_sid=call_sid,
                        caller_phone=caller_phone,
                    )
                    if recording_path:
                        logger.info("Recording saved: %s", recording_path)
                        if suite_evidence is not None:
                            suite_evidence.record("recording", {"path": str(recording_path)})
                except Exception as e:
                    logger.error("Failed to save recording: %s", e)

            # Post-call processing: Save call summary to CRM
            if SETTINGS.auto_save_call_summary:
                try:
                    # Extract messages from LLM context
                    messages = (
                        list(llm_context.messages)
                        if llm_context and hasattr(llm_context, "messages")
                        else []
                    )

                    logger.info(
                        "Starting post-call processing: call_sid=%s, duration=%.1fs, messages=%d",
                        call_sid,
                        call_duration,
                        len(messages),
                    )

                    post_call_task = asyncio.create_task(
                        process_post_call(
                            call_sid=call_sid,
                            caller_phone=caller_phone,
                            duration=call_duration,
                            messages=messages,
                            customer_id=None,  # Will be looked up by phone
                            call_type=call_type,
                            crm_scope=crm_scope,
                            execution_session=execution_session,
                            **suite_options,
                        ),
                        name=f"post-call-{call_sid[:8]}",
                    )
                    try:
                        post_call_outcome = await asyncio.wait_for(
                            post_call_task,
                            timeout=POST_CALL_PROCESSING_TIMEOUT_SECONDS,
                        )
                        if suite_evidence is not None:
                            suite_evidence.record(
                                "post_call", _post_call_outcome_fields(post_call_outcome),
                            )
                        logger.info(
                            "Post-call processing completed for call_sid=%s metadata=%s",
                            call_sid,
                            _post_call_outcome_fields(post_call_outcome),
                        )
                    except asyncio.CancelledError:
                        post_call_task.cancel()
                        with suppress(asyncio.CancelledError):
                            await post_call_task
                        logger.warning(
                            "Post-call processing cancelled for call_sid=%s metadata=%s",
                            call_sid,
                            _post_call_session_fields(execution_session),
                        )
                        raise
                    except asyncio.TimeoutError:
                        post_call_task.cancel()
                        with suppress(asyncio.CancelledError):
                            await post_call_task
                        logger.warning(
                            "Post-call processing timed out after %.1fs "
                            "for call_sid=%s metadata=%s",
                            POST_CALL_PROCESSING_TIMEOUT_SECONDS,
                            call_sid,
                            _post_call_session_fields(execution_session),
                        )

                except Exception as e:
                    logger.error("Failed to start post-call processing: %s", e)

            logger.info("Bot pipeline completed for call_sid=%s", call_sid)
        finally:
            if call_events is not None:
                call_events.close("run_bot_finished")
            execution_session.close()
            if mvp_session is not None:
                mvp_session.close()
            if call_test_scope is not None:
                from .call_validation.store import SuiteStore

                store = SuiteStore(call_test_scope.run_dir)
                try:
                    store.invalidate_call(call_sid)
                finally:
                    store.close()

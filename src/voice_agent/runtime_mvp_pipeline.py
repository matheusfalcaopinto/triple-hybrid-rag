from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.vad_analyzer import VADAnalyzer
from pipecat.services.cartesia.stt import CartesiaSTTSettings
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.tts_service import TextAggregationMode, TTSService
from pipecat.transcriptions.language import Language

from voice_agent.config import SETTINGS
from voice_agent.processors.call_continuation import CallContinuationCoordinator
from voice_agent.processors.call_turn_stop import (
    CurrentCycleTurnStopStrategy,
    TurnStopStrategyOptions,
)
from voice_agent.processors.fixed_speech import FixedSpeechDispatcher
from voice_agent.processors.fixed_speech_emitter import FixedSpeechEmitter
from voice_agent.processors.output_lease_frames import (
    OutputLeaseGate,
    TTSInputLeaseGate,
    TTSOutputLeaseStamper,
)
from voice_agent.processors.source_audio_cycles import SourceAudioCycleProcessor
from voice_agent.processors.source_cycle_owner import SourceCycleOwner
from voice_agent.runtime_mvp_session import RuntimeMvpSession
from voice_agent.services.cartesia_stt_receipts import FinalizeReceipt
from voice_agent.services.cycle_bound_cartesia_stt import (
    CycleBoundCartesiaSTTConfig,
    CycleBoundCartesiaSTTService,
)
from voice_agent.services.fixed_audio import FixedAudioCache, FixedVoiceIdentity
from voice_agent.services.local_tts import LocalTTSService
from voice_agent.services.local_tts_config import local_tts_config_from_settings


@dataclass(frozen=True, slots=True)
class CandidatePipelineComponents:
    owner: SourceCycleOwner
    stt: CycleBoundCartesiaSTTService
    tts: TTSService
    tts_input_gate: TTSInputLeaseGate
    tts_stamper: TTSOutputLeaseStamper
    output_gate: OutputLeaseGate
    fixed_speech: FixedSpeechDispatcher
    fixed_speech_emitter: FixedSpeechEmitter


def create_candidate_pipeline_components(
    session: RuntimeMvpSession,
    coordinator: CallContinuationCoordinator,
) -> CandidatePipelineComponents:
    owner = SourceCycleOwner(session.scope, coordinator)
    stt = CycleBoundCartesiaSTTService(
        owner,
        CycleBoundCartesiaSTTConfig(
            api_key=SETTINGS.cartesia_api_key,
            settings=CartesiaSTTSettings(
                model=SETTINGS.cartesia_stt_model,
                language=SETTINGS.cartesia_stt_language,
            ),
            sample_rate=8000,
            ttfs_p99_latency=SETTINGS.cartesia_stt_ttfs_p99_latency,
        ),
    )
    tts = _build_candidate_tts()
    tts_input_gate = TTSInputLeaseGate(coordinator)
    tts_stamper = TTSOutputLeaseStamper(coordinator)
    output_gate = OutputLeaseGate(coordinator)
    fixed_speech_emitter = FixedSpeechEmitter(coordinator)
    fixed_speech = FixedSpeechDispatcher(
        coordinator,
        fixed_speech_emitter,
        _build_fixed_audio_cache(),
        _build_fixed_voice_identity(),
    )
    tts.add_event_handler("on_before_process_frame", tts_stamper.on_tts_input)
    tts.add_event_handler("on_after_process_frame", tts_stamper.after_tts_input)
    tts.add_event_handler("on_tts_request", tts_stamper.bind_tts_request)
    tts.add_event_handler("on_tts_request", fixed_speech.on_tts_request)
    tts.add_event_handler("on_after_push_frame", fixed_speech.on_tts_output)
    return CandidatePipelineComponents(
        owner,
        stt,
        tts,
        tts_input_gate,
        tts_stamper,
        output_gate,
        fixed_speech,
        fixed_speech_emitter,
    )


def create_source_audio_processor(
    components: CandidatePipelineComponents,
    analyzer: VADAnalyzer,
) -> SourceAudioCycleProcessor:
    return SourceAudioCycleProcessor(
        analyzer,
        components.owner,
        sample_rate=SETTINGS.twilio_sample_rate,
    )


def create_current_cycle_stop_strategy(
    coordinator: CallContinuationCoordinator,
) -> CurrentCycleTurnStopStrategy:
    return CurrentCycleTurnStopStrategy(
        turn_analyzer=LocalSmartTurnAnalyzerV3(),
        readiness_snapshot=coordinator.turn_readiness_snapshot,
        options=TurnStopStrategyOptions(wait_for_transcript=True),
    )


def bind_current_cycle_receipts(
    components: CandidatePipelineComponents,
    strategy: CurrentCycleTurnStopStrategy,
) -> None:
    async def on_finalize_receipt(
        service: CycleBoundCartesiaSTTService,
        receipt: FinalizeReceipt,
    ) -> None:
        normalized = service.normalize_receipt(receipt)
        if normalized is not None:
            await strategy.notify_finalize_receipt(normalized)

    components.stt.add_event_handler("on_finalize_receipt", on_finalize_receipt)


def _build_candidate_tts() -> TTSService:
    if SETTINGS.tts_provider == "ai-local":
        return LocalTTSService(local_tts_config_from_settings(SETTINGS))
    aggregation_mode = TextAggregationMode(SETTINGS.cartesia_text_aggregation_mode)
    buffer_delay_ms = (
        SETTINGS.cartesia_max_buffer_delay_ms
        if aggregation_mode is TextAggregationMode.TOKEN
        else 0
    )
    return CartesiaTTSService(
        api_key=SETTINGS.cartesia_api_key,
        voice_id=SETTINGS.cartesia_voice_id,
        model=SETTINGS.cartesia_tts_model,
        sample_rate=SETTINGS.cartesia_sample_rate,
        params=CartesiaTTSService.InputParams(language=Language.PT),
        text_aggregation_mode=aggregation_mode,
        max_buffer_delay_ms=buffer_delay_ms,
    )


def _build_fixed_audio_cache() -> FixedAudioCache:
    # Anchor to the repository root so the effective manifest path is always
    # <REPO_ROOT>/audio_assets/runtime-mvp/manifest.json, regardless of cwd.
    repo_root = Path(__file__).resolve().parents[2]
    preset_path = repo_root / "profiles" / "voice-runtime" / "mvp-core.json"
    try:
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        manifest = preset.get("fixed_audio_manifest", "audio_assets/runtime-mvp/manifest.json")
    except (OSError, json.JSONDecodeError):
        manifest = "audio_assets/runtime-mvp/manifest.json"
    return FixedAudioCache(repo_root, manifest)


def _build_fixed_voice_identity() -> FixedVoiceIdentity:
    config = (
        f"{SETTINGS.cartesia_voice_id}:"
        f"{SETTINGS.cartesia_tts_model}:"
        f"{SETTINGS.cartesia_sample_rate}:"
        f"{SETTINGS.cartesia_text_aggregation_mode}"
    )
    return FixedVoiceIdentity(
        voice_id=SETTINGS.cartesia_voice_id,
        model_id=SETTINGS.cartesia_tts_model,
        config_sha256=sha256(config.encode("utf-8")).hexdigest(),
    )

"""
Pipecat Voice Agent Configuration

Unified configuration for the standalone Pipecat voice agent.
All settings are loaded from environment variables via .env file.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Optional

from pydantic import AliasChoices, Field, field_validator, model_validator
from pydantic.fields import FieldInfo
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

from .config_env import canonical_env_values, env_names

if TYPE_CHECKING:
    from .runtime_profiles import RuntimeProfile

logger = logging.getLogger("voice_agent.config")


class _CanonicalSettingsSource(PydanticBaseSettingsSource):
    """Preserve source priority when a variable has old and new spellings."""

    def __init__(self, source: PydanticBaseSettingsSource) -> None:
        super().__init__(source.settings_cls)
        self.source = source

    def get_field_value(self, field: FieldInfo, field_name: str) -> tuple[Any, str, bool]:
        return self.source.get_field_value(field, field_name)

    def __call__(self) -> dict[str, Any]:
        self.source._set_current_state(self.current_state)
        self.source._set_settings_sources_data(self.settings_sources_data)
        return canonical_env_values(self.source())


def _settings_env_file() -> str | None:
    configured = os.getenv("VOICE_AGENT_SETTINGS_ENV_FILE")
    if configured == "__voice_agent_no_implicit_env_file__":
        return None
    return configured or ".env"


class Settings(BaseSettings):
    """Settings for Pipecat-based voice agent."""
    
    model_config = SettingsConfigDict(
        env_file=_settings_env_file(),
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
        case_sensitive=False,
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return tuple(_CanonicalSettingsSource(source) for source in (
            init_settings, env_settings, dotenv_settings, file_secret_settings,
        ))

    @model_validator(mode="before")
    @classmethod
    def _report_unused_voice_settings(cls, values: Any) -> Any:
        if isinstance(values, dict):
            known = {name.upper() for name in cls.model_fields}
            for field in cls.model_fields.values():
                if field.alias:
                    known.update(env_names(field.alias))
            # The OpenAI SDK reads this directly; it is not an unused setting.
            known.add("OPENAI_ORG_ID")
            suspicious_prefixes = (
                "LLM_", "OPENAI_", "LMSTUDIO_", "CARTESIA_", "VAD_", "RAG_", "RAG2_",
                "MUTE_", "INTERRUPT_", "DIRECT_GREETING_",
            )
            unused = sorted({str(key).upper() for key in values
                             if str(key).upper().startswith(suspicious_prefixes)
                             and str(key).upper() not in known})
            unused.extend(sorted({str(key).upper() for key in values} & {
                "VOICEMAIL_MESSAGE_FILE", "WHATSAPP_MEDIA_ROOT", "WHATSAPP_BUSINESS_ACCOUNT_ID",
                "WEBRTC_STUN_SERVER", "WEBRTC_AUDIO_CODEC",
            }))
            if unused:
                logger.warning("Configuração de voz sem uso: %s", ", ".join(unused))
        return values

    # ──────────────────────────────────────────────────────────────────────────
    # LLM using the OpenAI-compatible protocol. Keep Python attribute names
    # stable for existing consumers; environment configuration uses LLM_*.
    # ──────────────────────────────────────────────────────────────────────────
    openai_api_key: str = Field(
        "", alias="LLM_API_KEY", validation_alias=AliasChoices(*env_names("LLM_API_KEY")),
        repr=False,
    )
    openai_model: str = Field(
        "gpt-5-nano", alias="LLM_MODEL", validation_alias=AliasChoices(*env_names("LLM_MODEL")),
    )
    openai_base_url: str = Field(
        "https://api.openai.com/v1", alias="LLM_BASE_URL",
        validation_alias=AliasChoices(*env_names("LLM_BASE_URL")),
    )
    openai_max_output_tokens: int = Field(
        150, alias="LLM_MAX_OUTPUT_TOKENS",
        validation_alias=AliasChoices(*env_names("LLM_MAX_OUTPUT_TOKENS")),
    )
    llm_thinking_enabled: bool = Field(
        False, alias="LLM_THINKING_ENABLED",
        validation_alias=AliasChoices(*env_names("LLM_THINKING_ENABLED")),
    )
    llm_service_tier: Literal["auto", "default", "fast"] = Field(
        "auto", alias="LLM_SERVICE_TIER",
        description="OpenAI processing tier; auto preserves the provider/project default.",
    )

    @property
    def deepseek_thinking_enabled(self) -> bool:
        """Compatibility access for older Python consumers; one shared value."""
        return self.llm_thinking_enabled

    @deepseek_thinking_enabled.setter
    def deepseek_thinking_enabled(self, value: bool) -> None:
        self.llm_thinking_enabled = value
    
    # ──────────────────────────────────────────────────────────────────────────
    # Cartesia TTS/STT Configuration
    # ──────────────────────────────────────────────────────────────────────────
    cartesia_api_key: str = Field("", alias="CARTESIA_API_KEY")
    cartesia_voice_id: str = Field("", alias="CARTESIA_VOICE_ID")
    cartesia_tts_model: str = Field("sonic-2", alias="CARTESIA_TTS_MODEL")
    cartesia_stt_model: str = Field("ink-whisper", alias="CARTESIA_STT_MODEL")
    cartesia_stt_language: str = Field("pt", alias="CARTESIA_STT_LANGUAGE")
    stt_diagnostic_capture_dir: str = Field("", alias="STT_DIAGNOSTIC_CAPTURE_DIR")
    stt_ambiguous_ack_guard: bool = Field(False, alias="STT_AMBIGUOUS_ACK_GUARD")
    cartesia_stt_ttfs_p99_latency: float = Field(
        1.5, alias="CARTESIA_STT_TTFS_P99_LATENCY", gt=0, le=5, allow_inf_nan=False,
    )
    latency_correlated_turns: bool = Field(False, alias="LATENCY_CORRELATED_TURNS")
    latency_parallel_startup: bool = Field(False, alias="LATENCY_PARALLEL_STARTUP")
    latency_playback_telemetry: bool = Field(False, alias="LATENCY_PLAYBACK_TELEMETRY")
    cartesia_sample_rate: int = Field(
        8000, alias="CARTESIA_TTS_SAMPLE_RATE",
        validation_alias=AliasChoices(*env_names("CARTESIA_TTS_SAMPLE_RATE")),
    )
    cartesia_text_aggregation_mode: Literal["token", "sentence"] = Field(
        "token", alias="CARTESIA_TEXT_AGGREGATION_MODE",
    )
    cartesia_max_buffer_delay_ms: int = Field(
        100, alias="CARTESIA_MAX_BUFFER_DELAY_MS", ge=0, le=5000,
    )

    # TTS selection is independent of STT. Existing installations keep Cartesia.
    tts_provider: Literal["cartesia", "ai-local"] = Field("cartesia", alias="TTS_PROVIDER")
    tts_trim_leading_silence: bool = Field(True, alias="TTS_TRIM_LEADING_SILENCE")
    local_tts_base_url: str = Field("http://127.0.0.1:8000/v1", alias="LOCAL_TTS_BASE_URL")
    local_tts_model: str = Field("", alias="LOCAL_TTS_MODEL")
    local_tts_api_key: str = Field("", alias="LOCAL_TTS_API_KEY", repr=False)
    local_tts_voice_mode: str = Field("auto", alias="LOCAL_TTS_VOICE_MODE")
    local_tts_language: str = Field("pt", alias="LOCAL_TTS_LANGUAGE")
    local_tts_reference_audio: str = Field("", alias="LOCAL_TTS_REFERENCE_AUDIO", repr=False)
    local_tts_reference_text: str = Field("", alias="LOCAL_TTS_REFERENCE_TEXT", repr=False)
    local_tts_instruct: str = Field("", alias="LOCAL_TTS_INSTRUCT", repr=False)
    local_tts_timeout_seconds: float = Field(
        120.0, alias="LOCAL_TTS_TIMEOUT_SECONDS", gt=0, le=600, allow_inf_nan=False,
    )
    
    # ──────────────────────────────────────────────────────────────────────────
    # VAD (Silero) Configuration
    # ──────────────────────────────────────────────────────────────────────────
    vad_threshold: float = Field(0.4, alias="VAD_SILERO_THRESHOLD")
    vad_min_silence_ms: int = Field(300, alias="VAD_SILERO_MIN_SILENCE_MS")
    vad_min_volume: float = Field(0.005, alias="VAD_SILERO_MIN_VOLUME")
    
    # ──────────────────────────────────────────────────────────────────────────
    # Turn Detection Configuration
    # ──────────────────────────────────────────────────────────────────────────
    # Legacy compatibility knob: the active idle policy uses warning_seconds
    # windows and max_warnings; this field remains loadable but is not consumed.
    user_idle_timeout_seconds: float = Field(15.0, alias="USER_IDLE_TIMEOUT_SECONDS")
    user_idle_warning_seconds: float = Field(8.0, alias="USER_IDLE_WARNING_SECONDS")
    user_idle_max_warnings: int = Field(2, alias="USER_IDLE_MAX_WARNINGS")
    
    # ──────────────────────────────────────────────────────────────────────────
    # Twilio Configuration
    # ──────────────────────────────────────────────────────────────────────────
    twilio_ws_path: str = Field("/media-stream", alias="TWILIO_WS_PATH")
    twilio_sample_rate: int = Field(
        8000, alias="TWILIO_MEDIA_SAMPLE_RATE_HZ", ge=8000, le=8000,
        validation_alias=AliasChoices(*env_names("TWILIO_MEDIA_SAMPLE_RATE_HZ")),
    )
    twilio_account_sid: str = Field("", alias="TWILIO_ACCOUNT_SID")
    twilio_auth_token: str = Field("", alias="TWILIO_AUTH_TOKEN")
    twilio_phone_number: str = Field("", alias="TWILIO_PHONE_NUMBER")
    
    # ──────────────────────────────────────────────────────────────────────────
    # Voicemail Detection (Twilio AMD)
    # ──────────────────────────────────────────────────────────────────────────
    voicemail_detection_enabled: bool = Field(False, alias="VOICEMAIL_DETECTION_ENABLED")
    voicemail_detection_timeout: int = Field(5, alias="VOICEMAIL_DETECTION_TIMEOUT")
    voicemail_speech_threshold: int = Field(2500, alias="VOICEMAIL_SPEECH_THRESHOLD")
    # Reserved values below stay loadable for compatibility; no runtime consumer.
    voicemail_message_file: str = Field("VOICEMAIL_PROMPT.md", alias="VOICEMAIL_MESSAGE_FILE")
    
    # ──────────────────────────────────────────────────────────────────────────
    # Greeting Audio Configuration
    # ──────────────────────────────────────────────────────────────────────────
    greeting_audio_enabled: bool = Field(True, alias="GREETING_AUDIO_ENABLED")
    greeting_audio_clip: str = Field("greetings", alias="GREETING_AUDIO_CLIP")
    
    # ──────────────────────────────────────────────────────────────────────────
    # Silence Fill Configuration
    # ──────────────────────────────────────────────────────────────────────────
    silence_fill_enabled: bool = Field(False, alias="ENABLE_SILENCE_FILL")
    silence_fill_audio_clip: str = Field("random_silence_filling", alias="SILENCE_FILL_AUDIO_CLIP")
    
    # ──────────────────────────────────────────────────────────────────────────
    # Pipeline Settings
    # ──────────────────────────────────────────────────────────────────────────
    enable_metrics: bool = Field(True, alias="PIPECAT_ENABLE_METRICS")
    enable_usage_metrics: bool = Field(True, alias="PIPECAT_ENABLE_USAGE_METRICS")
    enable_latency_viz: bool = Field(True, alias="ENABLE_LATENCY_VIZ")
    latency_metrics_jsonl: Optional[str] = Field(
        "logs/pipecat_latency.jsonl",
        alias="LATENCY_METRICS_JSONL",
    )
    log_level: str = Field("INFO", alias="LOG_LEVEL")
    log_json_file: Optional[str] = Field("logs/voice_agent.log", alias="LOG_JSON_FILE")
    call_events_dir: str = Field("logs/calls", alias="CALL_EVENTS_DIR")
    log_color: str = Field("auto", alias="LOG_COLOR")
    
    # ──────────────────────────────────────────────────────────────────────────
    # Supabase Database
    # ──────────────────────────────────────────────────────────────────────────
    supabase_url: str = Field("", alias="SUPABASE_URL")
    supabase_service_role_key: str = Field("", alias="SERVICE_ROLE_KEY")
    crm_default_org_id: Optional[str] = Field(None, alias="CRM_DEFAULT_ORG_ID")
    establishment_id: Optional[str] = Field(None, alias="ESTABLISHMENT_ID")
    
    # ──────────────────────────────────────────────────────────────────────────
    # System Prompt
    # ──────────────────────────────────────────────────────────────────────────
    custom_prompt_file: str = Field("PROMPT.md", alias="CUSTOM_PROMPT_FILE")

    runtime_profile_id: str = Field("baseline", alias="VOICE_AGENT_RUNTIME_PROFILE")
    runtime_profile_file: Path | None = Field(None, alias="VOICE_AGENT_RUNTIME_PROFILE_FILE")
    runtime_evidence_dir: Path | None = Field(None, alias="VOICE_AGENT_RUNTIME_EVIDENCE_DIR")
    
    @property
    def prompts_dir(self) -> Path:
        """Get the prompts directory (relative to package or project root)."""
        # Try package-relative first
        pkg_prompts = Path(__file__).resolve().parents[2] / "prompts"
        if pkg_prompts.exists():
            return pkg_prompts
        # Fallback to cwd
        return Path.cwd() / "prompts"
    
    # ──────────────────────────────────────────────────────────────────────────
    # Evolution API (WhatsApp)
    # ──────────────────────────────────────────────────────────────────────────
    evolution_api_url: str = Field("", alias="EVOLUTION_API_URL")
    evolution_api_key: str = Field("", alias="EVOLUTION_API_KEY")
    evolution_instance_name: str = Field("ai_agent_01", alias="EVOLUTION_INSTANCE_NAME")
    evolution_instance_token: str = Field("", alias="EVOLUTION_INSTANCE_TOKEN")
    evolution_whatsapp_from: str = Field("", alias="EVOLUTION_WHATSAPP_FROM")
    
    # ──────────────────────────────────────────────────────────────────────────
    # WhatsApp Settings
    # ──────────────────────────────────────────────────────────────────────────
    whatsapp_backend: str = Field("evolution", alias="WHATSAPP_BACKEND")
    whatsapp_media_base_url: str = Field("", alias="WHATSAPP_MEDIA_BASE_URL")
    # Reserved: the current media service does not read this path.
    whatsapp_media_root: str = Field("data/media/whatsapp", alias="WHATSAPP_MEDIA_ROOT")
    communication_webhook_base: str = Field("", alias="COMMUNICATION_WEBHOOK_BASE")

    @property
    def twilio_media_sample_rate_hz(self) -> int:
        """Compatibility accessor; the Twilio format has one settings field."""
        return self.twilio_sample_rate
    
    # ──────────────────────────────────────────────────────────────────────────
    # WhatsApp Calling (Meta Business API with WebRTC)
    # ──────────────────────────────────────────────────────────────────────────
    whatsapp_calling_enabled: bool = Field(False, alias="WHATSAPP_CALLING_ENABLED")
    whatsapp_phone_number_id: str = Field("", alias="WHATSAPP_PHONE_NUMBER_ID")
    # Reserved compatibility field; Meta calling uses whatsapp_phone_number_id.
    whatsapp_business_account_id: str = Field("", alias="WHATSAPP_BUSINESS_ACCOUNT_ID")
    meta_access_token: str = Field("", alias="META_ACCESS_TOKEN")
    meta_app_secret: str = Field("", alias="META_APP_SECRET")
    whatsapp_calling_webhook_verify_token: str = Field(
        "",
        alias="WHATSAPP_CALLING_WEBHOOK_VERIFY_TOKEN",
    )
    # Reserved: the transport currently negotiates/configures these independently.
    webrtc_stun_server: str = Field("stun:stun.l.google.com:19302", alias="WEBRTC_STUN_SERVER")
    webrtc_audio_codec: str = Field("opus", alias="WEBRTC_AUDIO_CODEC")
    
    # ──────────────────────────────────────────────────────────────────────────
    # Google Calendar
    # ──────────────────────────────────────────────────────────────────────────
    google_service_account_path: str = Field(
        "data/google_calendar_service_account.json", 
        alias="GOOGLE_SERVICE_ACCOUNT_PATH"
    )
    google_calendar_default_org_id: str = Field("", alias="GOOGLE_CALENDAR_DEFAULT_ORG_ID")
    google_calendar_auth_mode: str = Field("service_account", alias="GOOGLE_CALENDAR_AUTH_MODE")
    google_calendar_delegation_email: str = Field("", alias="GOOGLE_CALENDAR_DELEGATION_EMAIL")
    google_calendar_enable_meet: bool = Field(False, alias="GOOGLE_CALENDAR_ENABLE_MEET")
    google_calendar_enable_attendee_invites: bool = Field(
        False,
        alias="GOOGLE_CALENDAR_ENABLE_ATTENDEE_INVITES",
    )
    
    # ──────────────────────────────────────────────────────────────────────────
    # Timezone
    # ──────────────────────────────────────────────────────────────────────────
    timezone: str = Field("America/Sao_Paulo", alias="TIMEZONE")
    
    # ──────────────────────────────────────────────────────────────────────────
    # Timeouts
    # ──────────────────────────────────────────────────────────────────────────
    prefetch_timeout: float = Field(2.0, alias="PREFETCH_TIMEOUT")
    smtp_timeout: float = Field(15.0, alias="SMTP_TIMEOUT")
    evolution_timeout: float = Field(30.0, alias="EVOLUTION_TIMEOUT")
    
    # ──────────────────────────────────────────────────────────────────────────
    # Startup Optimization Flags
    # ──────────────────────────────────────────────────────────────────────────
    eager_tool_loading: bool = Field(True, alias="EAGER_TOOL_LOADING")
    parallel_context_prefetch: bool = Field(True, alias="PARALLEL_CONTEXT_PREFETCH")
    
    # ──────────────────────────────────────────────────────────────────────────
    # Infrastructure / Networking
    # ──────────────────────────────────────────────────────────────────────────
    app_env: str = Field("production", alias="APP_ENV")
    app_public_domain: Optional[str] = Field(None, alias="APP_PUBLIC_DOMAIN")
    app_scheme_override: Optional[str] = Field(None, alias="APP_SCHEME_OVERRIDE")
    service_api_bearer_token: str = Field("", alias="SERVICE_API_BEARER_TOKEN")
    legacy_twilio_runtime_enabled: bool = Field(False, alias="LEGACY_TWILIO_RUNTIME_ENABLED")
    twilio_validate_signature: bool = Field(True, alias="TWILIO_VALIDATE_SIGNATURE")
    twilio_signature_bypass: bool = Field(False, alias="TWILIO_SIGNATURE_BYPASS")
    
    # ──────────────────────────────────────────────────────────────────────────
    # Recording Configuration
    # ──────────────────────────────────────────────────────────────────────────
    recording_enabled: bool = Field(False, alias="RECORDING_ENABLED")
    recording_path: str = Field("data/recordings", alias="RECORDING_PATH")
    recording_format: str = Field("wav", alias="RECORDING_FORMAT")
    recording_sample_rate: int = Field(16000, alias="RECORDING_SAMPLE_RATE")
    recording_include_bot_audio: bool = Field(True, alias="RECORDING_INCLUDE_BOT_AUDIO")
    
    # ──────────────────────────────────────────────────────────────────────────
    # Post-Call Processing Configuration
    # ──────────────────────────────────────────────────────────────────────────
    auto_save_call_summary: bool = Field(True, alias="AUTO_SAVE_CALL_SUMMARY")
    min_call_duration_to_save: float = Field(5.0, alias="MIN_CALL_DURATION_TO_SAVE")
    use_ai_summary_generation: bool = Field(True, alias="USE_AI_SUMMARY_GENERATION")
    
    # ──────────────────────────────────────────────────────────────────────────
    # Derived Properties
    # ──────────────────────────────────────────────────────────────────────────
    @property
    def system_prompt_path(self) -> Path:
        """Get the full path to the system prompt file."""
        return self.prompts_dir / Path(self.custom_prompt_file).expanduser()
    
    def get_system_prompt(self) -> str:
        """Load and return the system prompt content."""
        prompt_path = self.system_prompt_path
        if not prompt_path.is_file():
            raise FileNotFoundError(f"System prompt file not found: {prompt_path}")
        prompt = prompt_path.read_text(encoding="utf-8")
        if not prompt.strip():
            raise ValueError(f"System prompt file is empty: {prompt_path}")
        return prompt

    @field_validator("tts_provider")
    @classmethod
    def _validate_tts_provider(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"cartesia", "ai-local"}:
            raise ValueError("TTS_PROVIDER must be cartesia or ai-local")
        return normalized

    @field_validator("local_tts_voice_mode")
    @classmethod
    def _validate_local_tts_voice_mode(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"auto", "clone", "design"}:
            raise ValueError("LOCAL_TTS_VOICE_MODE must be auto, clone, or design")
        return normalized


# Global settings instance
SETTINGS = Settings()
RUNTIME_PROFILE: RuntimeProfile | None = None

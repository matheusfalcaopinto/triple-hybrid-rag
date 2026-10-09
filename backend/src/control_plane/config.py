"""Application configuration and settings."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "control-plane"
    app_env: Literal["development", "staging", "production"] = "development"
    debug: bool = False
    secret_key: SecretStr = Field(default=SecretStr("change-me-in-production"))

    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: str = Field("", alias="CORS_ORIGINS")

    # Database
    database_url: str = Field(
        default="postgresql+asyncpg://postgres:postgres@localhost:5432/control_plane"
    )
    db_echo: bool = False
    db_pool_size: int = 5
    db_max_overflow: int = 10

    # Supabase (alternative to direct PostgreSQL)
    supabase_url: str | None = None
    supabase_service_role_key: SecretStr | None = None

    # Redis (optional, for caching)
    redis_url: str | None = None

    # JWT Settings
    jwt_secret_key: SecretStr = Field(default=SecretStr("jwt-secret-change-me"))
    jwt_algorithm: str = "HS256"
    jwt_access_token_expire_minutes: int = 60
    login_attempts_per_minute_by_account: int = Field(default=5, ge=1, le=120)
    login_attempts_per_minute_by_ip: int = Field(default=20, ge=1, le=600)
    login_password_verify_concurrency: int = Field(default=4, ge=1, le=32)
    login_password_verify_timeout_seconds: float = Field(default=5.0, gt=0, le=30)
    login_memory_rate_limit_max_keys: int = Field(default=4096, ge=16, le=1_000_000)

    # Docker Settings (for runtime management)
    docker_host: str = "unix:///var/run/docker.sock"
    runtime_image: str = "voice-agent-runtime:latest"
    runtime_environment: dict[str, SecretStr] = Field(default_factory=dict)
    runtime_network: str = "control_plane_network"
    runtime_internal_port: int = 8000
    runtime_service_bearer_token: str = Field("", alias="RUNTIME_SERVICE_BEARER_TOKEN")
    runtime_port_start: int = 18000
    runtime_port_end: int = 18999

    # Call engine integration
    call_engine_mode: Literal["fake", "http", "disabled"] = "fake"
    call_engine_base_url: str | None = None
    call_engine_service_bearer_token: str = Field("", alias="CALL_ENGINE_SERVICE_BEARER_TOKEN")
    call_engine_timeout_seconds: float = 5.0
    call_engine_connect_timeout_seconds: float = 2.0
    call_engine_read_timeout_seconds: float = 10.0
    call_engine_total_timeout_seconds: float = 15.0
    call_engine_max_attempts: int = 3
    call_engine_recording_max_bytes: int = 50 * 1024 * 1024

    # Twilio Settings
    twilio_account_sid: str | None = None
    twilio_auth_token: SecretStr | None = None
    control_plane_public_base_url: str | None = Field(
        default=None,
        alias="CONTROL_PLANE_PUBLIC_BASE_URL",
    )
    twilio_validate_signature: bool = True
    twilio_signature_bypass: bool = False
    legacy_twilio_webhooks_enabled: bool = False

    # OpenAI (for summary generation)
    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-4.1-mini"

    # Post-call artifact processing
    post_call_mode: Literal["disabled", "fake", "openai"] = "fake"
    post_call_max_attempts: int = 3
    post_call_retry_backoff_seconds: int = 60
    post_call_batch_size: int = 10
    post_call_lease_seconds: int = 120

    # Storage (for recordings)
    s3_bucket: str | None = None
    s3_access_key: SecretStr | None = None
    s3_secret_key: SecretStr | None = None
    s3_region: str = "us-east-1"
    s3_endpoint: str | None = None

    # Logging
    log_level: str = "INFO"

    # Polling intervals (seconds)
    runtime_health_poll_interval: int = 30
    sentiment_compute_interval: int = 60
    summary_generate_delay: int = 30

    # Launch-gated product workflows
    campaign_dialer_enabled: bool = False
    campaign_live_approved: bool = False
    campaign_establishment_allowlist: str = ""
    campaign_destination_allowlist: str = ""
    campaign_default_calls_per_minute: int = Field(default=2, ge=1, le=60)
    campaign_default_max_concurrent: int = Field(default=2, ge=1, le=20)
    campaign_lease_seconds: int = Field(default=60, ge=15, le=600)
    campaign_lease_heartbeat_seconds: int = Field(default=20, ge=5, le=300)
    agent_simulation_live_provider_enabled: bool = False

    # Native CRM tool gateway. OpenCall authenticates with the dedicated token;
    # it never receives Supabase credentials or selects an organization itself.
    tool_gateway_service_token: SecretStr | None = None
    tool_gateway_read_timeout_seconds: float = Field(default=3.0, gt=0, le=30)
    tool_gateway_write_timeout_seconds: float = Field(default=5.0, gt=0, le=30)
    crm_tools_read_enabled: bool = False
    crm_tools_write_enabled: bool = False

    # Browser operator handoff / TURN. The shared secret is used only to mint
    # short-lived TURN credentials and is never returned to the browser.
    operator_handoff_enabled: bool = False
    handoff_queue_timeout_seconds: int = Field(default=45, ge=5, le=300)
    handoff_claim_lease_seconds: int = Field(default=30, ge=5, le=120)
    handoff_connect_timeout_seconds: int = Field(default=20, ge=5, le=120)
    handoff_intro_timeout_seconds: int = Field(default=15, ge=5, le=60)
    handoff_fallback_max_attempts: int = Field(default=3, ge=1, le=10)
    handoff_fallback_retry_seconds: int = Field(default=60, ge=1, le=3600)
    handoff_fallback_lease_seconds: int = Field(default=60, ge=5, le=600)
    handoff_fallback_worker_interval_seconds: int = Field(default=10, ge=1, le=300)
    turn_urls: str = ""
    turn_shared_secret: SecretStr | None = None
    turn_credential_ttl_seconds: int = Field(default=300, ge=60, le=3600)

    # Calling permission requests are a system operation, not a general-purpose
    # WhatsApp messaging tool exposed to the conversation model.
    whatsapp_permission_requests_enabled: bool = False

    @property
    def is_development(self) -> bool:
        return self.app_env == "development"

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"

    @property
    def cors_allowed_origins(self) -> list[str]:
        """Return normalized explicit CORS origins from CORS_ORIGINS."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def campaign_allowed_establishments(self) -> set[str]:
        """Return the explicit establishment allowlist for the controlled pilot."""
        return {
            value.strip()
            for value in self.campaign_establishment_allowlist.split(",")
            if value.strip()
        }

    @property
    def campaign_allowed_destinations(self) -> set[str]:
        """Return normalized destinations explicitly approved for live pilot calls."""
        return {
            value.strip()
            for value in self.campaign_destination_allowlist.split(",")
            if value.strip()
        }

    @property
    def configured_turn_urls(self) -> list[str]:
        """Return the configured STUN/TURN endpoints without credentials."""
        return [value.strip() for value in self.turn_urls.split(",") if value.strip()]


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


settings = get_settings()

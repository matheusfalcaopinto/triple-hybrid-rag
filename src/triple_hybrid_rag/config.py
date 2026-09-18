"""
Triple-Hybrid-RAG Configuration

Pydantic-based settings with environment variable support.
All settings can be overridden via environment variables or .env file.
"""

import re
import warnings
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from os import environ
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic_settings.sources import TomlConfigSettingsSource

# Env-var to settings-field map used by provider availability checks. Keeping
# this explicit prevents local developer secrets from contaminating tests that
# pass a keyless RAGConfig.
CONFIG_ENV_FIELD_MAP: dict[str, str] = {
    "JINA_API_KEY": "jina_api_key",
    "OPENAI_API_KEY": "openai_api_key",
    "DATABASE_URL": "database_url",
    "NEO4J_URI": "neo4j_uri",
    "NEO4J_USERNAME": "neo4j_username",
    "NEO4J_PASSWORD": "neo4j_password",
    "QDRANT_URL": "qdrant_url",
    "LANGFUSE_HOST": "langfuse_host",
    "LANGFUSE_PUBLIC_KEY": "langfuse_public_key",
    "LANGFUSE_SECRET_KEY": "langfuse_secret_key",
    "TEMPORAL_ADDRESS": "temporal_address",
}

LEGACY_CONFIG_KEY_MAP: dict[str, str] = {
    "RAG_DATABASE_URL": "DATABASE_URL",
    "RAG_EMBEDDING_MODEL": "RAG_EMBED_MODEL",
    "LOCAL_VRAG_BASE_URL": "LOCAL_VRAG_API_BASE",
    "RAG_LOCAL_VRAG_API_BASE": "LOCAL_VRAG_API_BASE",
}


@dataclass(frozen=True)
class ConfigMigrationWarning:
    legacy_key: str
    current_key: str
    message: str


@dataclass(frozen=True)
class RuntimeConfigValidationResult:
    persisted: bool
    updated_keys: tuple[str, ...]
    rejected_keys: tuple[str, ...]
    errors: dict[str, str]
    message: str


@dataclass(frozen=True)
class ConfigOverrideRecord:
    id: str
    tenant_id: str
    config_key: str
    config_value: Any
    actor: str
    set_at: datetime
    expires_at: datetime | None
    previous_value: Any = None


@dataclass(frozen=True)
class ConfigAuditLogRecord:
    id: str
    tenant_id: str
    config_key: str
    old_value: Any
    new_value: Any
    actor: str
    set_at: datetime
    expires_at: datetime | None


def normalize_local_llm_api_base(url: str) -> str:
    """Normalize an OpenAI-compatible local base without changing transport."""

    parsed = urlsplit(str(url).strip())
    if not parsed.scheme or not parsed.netloc:
        msg = "local LLM API base must include scheme and host"
        raise ValueError(msg)
    path = parsed.path.rstrip("/")
    if not path.endswith("/v1"):
        path = f"{path}/v1" if path else "/v1"
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def normalize_local_vrag_api_base(url: str) -> str:
    """Normalize Local VRAG service roots while preserving custom prefixes."""

    url_str = str(url).strip().rstrip("/")
    if not url_str:
        return ""
    parsed = urlsplit(url_str)
    if not parsed.scheme or not parsed.netloc:
        msg = "local_vrag_api_base must include scheme and host"
        raise ValueError(msg)
    normalized_path = parsed.path.rstrip("/")
    if normalized_path in {"", "/", "/v1", "/api", "/api/v1"}:
        return urlunsplit((parsed.scheme, parsed.netloc, "", "", ""))
    return urlunsplit(
        (
            parsed.scheme,
            parsed.netloc,
            normalized_path,
            "",
            "",
        )
    )


def _redact_config_value(value: Any) -> str:
    return "redacted" if str(value) else ""


def migrate_legacy_config_keys(
    values: dict[str, Any],
) -> tuple[dict[str, Any], list[ConfigMigrationWarning]]:
    """Map deprecated environment keys to current keys without leaking values."""

    migrated: dict[str, Any] = {}
    migration_warnings: list[ConfigMigrationWarning] = []
    for legacy_key, current_key in LEGACY_CONFIG_KEY_MAP.items():
        if legacy_key not in values or current_key in values:
            continue
        migrated[current_key] = values[legacy_key]
        migration_warnings.append(
            ConfigMigrationWarning(
                legacy_key=legacy_key,
                current_key=current_key,
                message=(
                    f"{legacy_key} is deprecated; use {current_key}. "
                    f"Value {_redact_config_value(values[legacy_key])} was migrated."
                ),
            )
        )
    return migrated, migration_warnings


def _env_key_to_field_name(env_key: str) -> str | None:
    normalized = env_key.lower()
    if normalized in RAGConfig.model_fields:
        return normalized
    return None


def _field_name_to_env_key(field_name: str) -> str:
    return field_name.upper()


def _runtime_key_to_field_name(raw_key: str) -> str | None:
    key = str(raw_key).strip()
    if key in RAGConfig.model_fields:
        return key
    current_key = LEGACY_CONFIG_KEY_MAP.get(key.upper(), key.upper())
    return _env_key_to_field_name(current_key)


def _is_secret_like_config_key(key: str) -> bool:
    normalized = key.lower()
    secret_suffixes = (
        "_api_key",
        "_secret_key",
        "_secret",
        "_password",
        "_token",
        "_webhook_url",
    )
    return normalized in {"provider_secret_key"} or normalized.endswith(secret_suffixes)


class ChangedetectionConnectionConfig(BaseModel):
    """Operator-provisioned connection restricted to one tenant."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    tenant_id: str = Field(min_length=1, max_length=128)
    base_url: str = Field(min_length=1, max_length=8192)
    api_key: str = ""
    allow_private_endpoint: bool = False

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        parsed = urlsplit(value)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError(
                "changedetection base URL must be HTTP(S) without credentials or query"
            )
        _ = parsed.port
        return value.rstrip("/")


class BudgetModelPricingConfig(BaseModel):
    """Explicit per-model dollar costs; endpoint location never implies a price."""

    model_config = ConfigDict(extra="forbid")
    prompt_per_1k: float = Field(ge=0, allow_inf_nan=False)
    completion_per_1k: float = Field(ge=0, allow_inf_nan=False)


class RAGConfig(BaseSettings):
    """
    Configuration for Triple-Hybrid-RAG.

    All settings can be overridden via environment variables.
    Prefix: RAG_ for most settings, or use the exact variable name.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        toml_file="triple-hybrid-rag.toml",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # TOML CONFIG FILE
    # ═══════════════════════════════════════════════════════════════════════════
    rag_config_toml_path: str = Field(
        default="triple-hybrid-rag.toml",
        description="Path to TOML config file. TOML values override .env values when both present.",
    )

    rag_dashboard_allowed_origins: tuple[str, ...] = Field(
        default=tuple(
            f"{scheme}://{host}:{port}"
            for scheme in ("http", "https")
            for host in ("localhost", "127.0.0.1", "[::1]")
            for port in (5173, 8009)
        ),
        description="Explicit browser origins allowed to use dashboard credentials; restart required.",
    )

    @field_validator("rag_dashboard_allowed_origins")
    @classmethod
    def validate_dashboard_origins(cls, origins: tuple[str, ...]) -> tuple[str, ...]:
        validated: list[str] = []
        for origin in origins:
            parsed = urlsplit(origin)
            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.hostname
                or parsed.username is not None
                or parsed.password is not None
                or parsed.path
                or parsed.query
                or parsed.fragment
                or "*" in origin
                or any(character.isspace() for character in origin)
            ):
                raise ValueError("Dashboard origins must be explicit HTTP(S) origins without paths")
            # Accessing port also rejects malformed ports before middleware startup.
            _ = parsed.port
            validated.append(origin)
        return tuple(dict.fromkeys(validated))

    # ═══════════════════════════════════════════════════════════════════════════
    # DATABASE
    # ═══════════════════════════════════════════════════════════════════════════
    database_url: str = Field(
        default="postgresql://postgres:postgres@localhost:54332/rag_db",
        description="PostgreSQL connection URL",
    )
    auth_database_url: str = Field(
        default="",
        description="Separate identity administration connection; never use a content role for identity mutations",
    )
    database_pool_size: int = Field(default=10, description="Connection pool size")
    database_max_overflow: int = Field(default=20, description="Max overflow connections")

    default_tenant_id: str = Field(
        default="default",
        description="Default tenant ID for multi-tenant isolation",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # OPENAI API
    # ═══════════════════════════════════════════════════════════════════════════
    openai_api_key: str = Field(default="", description="OpenAI API key")
    openai_base_url: str = Field(
        default="https://localhost:8087/v1",
        description="OpenAI API base URL",
    )
    openai_model: str = Field(
        default="Qwen3.5-4B-Q4_K_M.gguf",
        description="Default OpenAI-compatible local model",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # JINA AI API
    # ═══════════════════════════════════════════════════════════════════════════
    jina_api_key: str = Field(default="", description="Jina AI API key")
    jina_api_base: str = Field(
        default="https://api.jina.ai/v1",
        description="Jina API base URL",
    )

    # Jina Embedding
    jina_embed_model: str = Field(
        default="jina-embeddings-v4",
        description="Jina embedding model",
    )
    jina_embed_dimensions: int = Field(
        default=1024,
        description="Output embedding dimensions (Matryoshka truncation)",
    )
    jina_embed_task_query: str = Field(
        default="retrieval.query",
        description="Task parameter for query embeddings",
    )
    jina_embed_task_passage: str = Field(
        default="retrieval.passage",
        description="Task parameter for document/passage embeddings",
    )
    jina_embed_batch_size: int = Field(
        default=100,
        description="Batch size for Jina embeddings",
    )
    jina_embed_timeout: float = Field(
        default=60.0,
        description="Jina embedding request timeout",
    )

    # Jina Reranker
    jina_rerank_model: str = Field(
        default="jina-reranker-v3",
        description="Jina reranker model",
    )
    jina_rerank_top_n: int = Field(
        default=20,
        description="Top N results to return from Jina reranker",
    )
    jina_rerank_timeout: float = Field(
        default=30.0,
        description="Jina reranker request timeout",
    )

    # Provider Selection
    rag_embed_provider: str = Field(
        default="local_vrag",
        description="Embedding provider: 'local_vrag' (local baseline), 'jina' (cloud), 'local' (legacy alias), or a provider profile UUID (e.g. '550e8400-e29b-41d4-a716-446655440000')",
    )
    rag_rerank_provider: str = Field(
        default="local_vrag",
        description="Reranker provider: 'local_vrag' (local baseline), 'jina' (cloud), 'local' (legacy alias), or a provider profile UUID",
    )
    rag_observability_provider: str = Field(
        default="db_otel",
        description="Dashboard observability provider",
    )
    rag_workflow_provider: str = Field(
        default="db",
        description="Workflow provider: 'db' by default, or 'temporal' when explicitly configured",
    )
    langfuse_host: str = Field(default="", description="Langfuse API host")
    langfuse_public_key: str = Field(default="", description="Langfuse public key")
    langfuse_secret_key: str = Field(default="", description="Langfuse secret key")
    langfuse_timeout: float = Field(default=5.0, ge=0.1, description="Langfuse request timeout")
    langfuse_batch_size: int = Field(
        default=50,
        ge=1,
        description="Maximum redacted Langfuse payloads retained in memory",
    )
    langfuse_flush_at: int = Field(
        default=10,
        ge=1,
        description="Langfuse client flush threshold",
    )
    langfuse_flush_interval: float = Field(
        default=1.0,
        ge=0.1,
        description="Langfuse client flush interval in seconds",
    )

    # Image Ingestion Mode — DEPRECATED: use rag_ocr_mode instead
    rag_image_ingestion_mode: str | None = Field(
        default=None,
        exclude=True,
        description="DEPRECATED. Use rag_ocr_mode instead. Maps 'direct'→'direct', 'ocr'→'qwen', 'auto'/'off'→'auto'.",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # EMBEDDING API
    # ═══════════════════════════════════════════════════════════════════════════
    rag_embed_api_base: str = Field(
        default="https://localhost:9443/v1",
        description="Embedding API base URL",
    )
    rag_embed_model: str = Field(
        default="qwen3-vl-embedding-2b",
        description="Embedding model name",
    )
    rag_embed_api_key: str = Field(
        default="",
        description="Embedding endpoint credential; OpenAI-compatible clients fall back to openai_api_key",
    )
    rag_embed_model_revision: str = Field(
        default="",
        description="Verified immutable embedding model revision; empty disables embedding reuse",
    )
    rag_embed_batch_size: int = Field(default=200, description="Batch size for embeddings")
    rag_embed_concurrent_batches: int = Field(
        default=8,
        description="Number of concurrent embedding batches",
    )
    rag_embed_timeout: float = Field(default=60.0, description="Embedding request timeout")
    rag_embed_dim_model: int = Field(
        default=2048,
        description="Full model embedding dimension",
    )
    rag_embed_dim_store: int = Field(
        default=1024,
        description="Truncated dimension for storage (Matryoshka)",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # RERANKING API
    # ═══════════════════════════════════════════════════════════════════════════
    rag_rerank_api_base: str = Field(
        default="https://localhost:9443/v1",
        description="Reranking API base URL",
    )
    rag_rerank_model: str = Field(
        default="qwen3-vl-reranker-2b",
        description="Reranking model name",
    )
    rag_rerank_timeout: float = Field(default=30.0, description="Reranking request timeout")

    # ═══════════════════════════════════════════════════════════════════════════
    # OCR API
    # ═══════════════════════════════════════════════════════════════════════════
    rag_ocr_api_base: str = Field(
        default="http://127.0.0.1:1234/v1",
        description="OCR API base URL",
    )
    rag_ocr_model: str = Field(default="qwen3-vl-8b", description="OCR model name")
    rag_ocr_timeout: float = Field(default=60.0, description="OCR request timeout")

    # DeepSeek OCR (optional)
    rag_deepseek_ocr_api_base: str = Field(
        default="http://127.0.0.1:8000/v1",
        description="DeepSeek OCR API base URL",
    )
    rag_deepseek_ocr_model: str = Field(
        default="deepseek-ocr",
        description="DeepSeek OCR model name",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # OCR INGESTION MODE
    # ═══════════════════════════════════════════════════════════════════════════
    rag_ocr_mode: str = Field(
        default="auto",
        description="OCR ingestion mode: 'qwen' (Qwen3-VL), 'deepseek' (DeepSeek OCR), 'off' (text extraction only), 'auto' (system decides based on file analysis)",
    )
    rag_ocr_auto_preferred: str = Field(
        default="qwen",
        description="Preferred OCR provider when AUTO mode decides OCR is needed: 'qwen' or 'deepseek'",
    )
    rag_ocr_auto_threshold: float = Field(
        default=0.3,
        description="Score threshold (0-1) for AUTO mode to enable OCR. Lower = more aggressive OCR usage.",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # PUPPYGRAPH
    # ═══════════════════════════════════════════════════════════════════════════
    puppygraph_bolt_url: str = Field(
        default="bolt://localhost:7697",
        description="PuppyGraph Bolt protocol URL",
    )
    puppygraph_http_url: str = Field(
        default="http://localhost:8192",
        description="PuppyGraph HTTP API URL",
    )
    puppygraph_web_ui_url: str = Field(
        default="http://localhost:8091",
        description="PuppyGraph Web UI URL",
    )
    puppygraph_username: str = Field(default="admin", description="PuppyGraph username")
    puppygraph_password: str = Field(default="puppygraph123", description="PuppyGraph password")
    puppygraph_timeout: float = Field(default=30.0, description="PuppyGraph request timeout")
    rag_sql_fallback_timeout_seconds: float = Field(
        default=30.0,
        description="Timeout in seconds for SQL fallback graph operations",
    )
    rag_graph_backend: str = Field(
        default="sql_fallback",
        description="Graph backend: sql_fallback/postgres baseline, puppygraph, neo4j, tigergraph, or networkx",
    )
    rag_graph_store_provider: str = Field(
        default="postgres",
        description="Graph store provider: postgres, neo4j, tigergraph, puppygraph, networkx, or graphiti",
    )
    rag_vector_store_provider: str = Field(
        default="postgres",
        description="Vector store provider",
    )
    rag_embedding_index_mode: Literal["legacy", "artifacts"] = Field(
        default="legacy",
        description="Embedding index mode: legacy 1024 child vectors or identity-filtered artifact vectors",
    )
    rag_lexical_store_provider: str = Field(
        default="postgres",
        description="Lexical store provider",
    )
    rag_lexical_backend: str = Field(
        default="",
        description="Legacy lexical selection override; empty uses rag_lexical_store_provider",
    )
    rag_memory_store_provider: str = Field(
        default="postgres",
        description="Memory store provider",
    )
    rag_temporal_memory_enabled: bool = Field(
        default=False, description="Enable tenant memory API operations"
    )
    rag_object_storage_provider: str = Field(
        default="local",
        description="Object storage provider",
    )
    rag_object_storage_root: str = Field(
        default="./storage/objects",
        description="Durable local source objects for textual/feed ingestion",
    )
    rag_parser_provider: str = Field(
        default="local",
        description="Document parser provider",
    )
    rag_graph_traversal_engine: str = Field(
        default="cte",
        description="Graph traversal engine: cte or networkx",
    )
    neo4j_uri: str = Field(default="bolt://localhost:7687", description="Neo4j Bolt URI")
    neo4j_username: str = Field(default="neo4j", description="Neo4j username")
    neo4j_password: str = Field(default="", description="Neo4j password")
    neo4j_database: str = Field(default="neo4j", description="Neo4j database name")
    neo4j_timeout: float = Field(default=10.0, gt=0, description="Neo4j request timeout")
    graphiti_base_url: str = Field(
        default="http://localhost:8000",
        description="Graphiti service base URL",
    )
    graphiti_api_key: str = Field(default="", description="Graphiti API key")
    graphiti_timeout: float = Field(default=10.0, gt=0, description="Graphiti request timeout")
    graphiti_use_sdk: bool = Field(default=False, description="Use the Graphiti Python SDK")
    graphiti_sdk_config: dict[str, Any] = Field(
        default_factory=dict,
        description="Explicit Graphiti SDK config; local SDK mode must supply graph and model clients",
    )
    graphiti_allow_cloud_sdk: bool = Field(
        default=False,
        description="Allow Graphiti SDK config that may call external cloud providers",
    )
    mem0_base_url: str = Field(default="http://localhost:8001", description="Mem0 service base URL")
    mem0_api_key: str = Field(default="", description="Mem0 API key")
    mem0_timeout: float = Field(default=10.0, gt=0, description="Mem0 request timeout")
    mem0_use_sdk: bool = Field(default=False, description="Use the Mem0 OSS Python SDK")
    mem0_sdk_config: dict[str, Any] = Field(
        default_factory=dict,
        description="Explicit Mem0 SDK config with local llm, embedder, and vector_store",
    )
    mem0_allow_cloud_sdk: bool = Field(
        default=False,
        description="Allow Mem0 SDK config that may call external cloud providers",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # FEATURE FLAGS
    # ═══════════════════════════════════════════════════════════════════════════

    # Master switches
    rag_enabled: bool = Field(default=True, description="Master enable/disable")
    rag_feature_rollback_enabled: bool = Field(
        default=False,
        description="Global feature rollback switch — when enabled, capabilities in rollback state are disabled",
    )
    rag_graph_write_queue_enabled: bool = Field(
        default=False,
        description="Serialize canonical graph writes through the durable tenant queue; requires current evaluation evidence",
    )
    rag_bm25_enabled: bool = Field(default=False, description="Enable BM25 retrieval")
    rag_splade_enabled: bool = Field(default=False, description="Enable SPLADE retrieval")
    rag_splade_model: str = Field(
        default="naver/splade-cocondenser-ensembledistil",
        description="Local SPLADE model name/path",
    )
    rag_splade_model_cache_dir: str = Field(default="", description="SPLADE model cache dir")
    rag_splade_local_files_only: bool = Field(
        default=True,
        description="Require SPLADE model files to exist locally",
    )
    rag_splade_allow_fallback: bool = Field(
        default=True,
        description="Allow deterministic sparse fallback when SPLADE model is unavailable",
    )
    rag_splade_cache_enabled: bool = Field(default=True, description="Enable SPLADE encode cache")
    rag_splade_cache_max_entries: int = Field(
        default=2048,
        ge=1,
        description="Maximum SPLADE encode-cache entries",
    )
    rag_code_ingestion_enabled: bool = Field(
        default=False,
        description="Enable explicit code-aware ingestion",
    )
    rag_code_ingestion_mode: str = Field(
        default="disabled",
        description="Code ingestion mode: disabled or code",
    )
    rag_code_allowed_roots: str = Field(
        default="",
        description="Comma-separated roots allowed for local code ingestion",
    )
    rag_code_ignore_globs: str = Field(
        default="node_modules/**,.git/**,dist/**,build/**,__pycache__/**,.venv/**,venv/**",
        description="Comma-separated glob patterns ignored by code ingestion",
    )
    rag_code_max_files: int = Field(default=1000, ge=1, description="Max code files")
    rag_code_max_file_bytes: int = Field(
        default=262144,
        ge=1,
        description="Max bytes per code file",
    )
    rag_code_max_total_bytes: int = Field(
        default=52428800,
        ge=1,
        description="Max total bytes per code source",
    )
    rag_code_max_archive_uncompressed_bytes: int = Field(
        default=104857600,
        ge=1,
        description="Max expanded bytes for uploaded code archives",
    )
    rag_code_max_depth: int = Field(default=16, ge=1, description="Max code tree depth")
    rag_code_parser_dependency_mode: str = Field(
        default="contract_only",
        description="Dependency parsing mode for code ingestion",
    )
    rag_code_parser_fallback_mode: str = Field(
        default="skip",
        description="Fallback mode when code parsing is unavailable",
    )

    # Infrastructure
    rag_ipc_enabled: bool = Field(
        default=False,
        description="Enable file-based IPC for worker processes",
    )

    # Config governance
    rag_config_governance_enabled: bool = Field(
        default=False,
        description="Enable config governance validation to detect risky or contradictory configuration combinations",
    )
    rag_budget_enforcer_enabled: bool = Field(
        default=False,
        description="Enable runtime budget enforcement",
    )
    rag_runtime_audit_trail_enabled: bool = Field(
        default=False,
        description="Enable runtime audit trail capture",
    )
    rag_session_state_management_enabled: bool = Field(
        default=False,
        description="Enable session state management",
    )
    rag_session_state_backend: str = Field(
        default="memory",
        description="Session state backend: memory, sqlite, supabase, or disabled",
    )
    rag_session_state_table_name: str = Field(
        default="rag_session_state",
        description="Table name for persistent session state backends",
    )
    rag_session_state_sqlite_path: str = Field(
        default=".thr/session_state.sqlite3",
        description="SQLite database path for local durable session state",
    )
    rag_session_state_supabase_url: str = Field(
        default="",
        description="Supabase project URL for session state storage",
    )
    rag_session_state_supabase_key: str = Field(
        default="",
        description="Supabase key for session state storage",
    )
    rag_brier_calibration_enabled: bool = Field(
        default=False,
        description="Enable Brier calibration helpers",
    )
    rag_evidence_chain_confidence_enabled: bool = Field(
        default=False,
        description="Enable evidence-chain confidence scoring",
    )
    rag_model_swap_enabled: bool = Field(
        default=False,
        description="Enable model variant swapping",
    )
    rag_model_swap_allowed_models: str = Field(
        default="",
        description="Comma-separated allowed model variants for model swapping",
    )
    rag_active_model_variant: str = Field(
        default="",
        description="Active model variant override for model swapping",
    )
    rag_model_swap_drain_timeout: float = Field(
        default=30.0,
        gt=0,
        description="Seconds to wait for model-swap drain",
    )

    # Retrieval channels
    rag_lexical_enabled: bool = Field(default=True, description="Enable lexical (BM25) search")
    rag_semantic_enabled: bool = Field(default=True, description="Enable semantic (vector) search")
    rag_graph_enabled: bool = Field(default=True, description="Enable graph search")
    rag_graph_provider_probes_enabled: bool = Field(
        default=False,
        description="Allow explicit health probes of configured external graph providers",
    )
    rag_provenance_http_checks_enabled: bool = Field(
        default=False,
        description="Allow bounded public HTTP provenance URL checks for the effective tenant",
    )

    # Processing features
    rag_rerank_enabled: bool = Field(default=True, description="Enable reranking")
    rag_denoise_enabled: bool = Field(default=True, description="Enable conformal denoising")
    rag_query_planner_enabled: bool = Field(default=True, description="Enable query planner")

    # Ingestion features
    rag_entity_extraction_enabled: bool = Field(
        default=True,
        description="Enable entity extraction during ingestion",
    )
    rag_entity_extraction_allow_fallback: bool = Field(
        default=False,
        description="Allow heuristic fallback when LLM extraction fails",
    )
    rag_entity_extraction_profile_id: UUID | None = Field(
        default=None,
        description="Tenant LLM profile bound only to entity extraction, not answer generation",
    )
    rag_entity_extraction_expected_fingerprint: str = Field(
        default="", description="Internal accepted-job extraction profile fingerprint"
    )
    rag_graph_promotion_policy: Literal["corroborated_v1", "manual_single_source_v1"] = Field(
        default="corroborated_v1",
        description="Graph publication policy; single-source publication requires audited human review",
    )
    rag_ocr_enabled: bool = Field(default=True, description="Enable OCR for images")
    rag_deepseek_ocr_enabled: bool = Field(
        default=False,
        description="Use DeepSeek OCR instead of Qwen3-VL",
    )
    rag_multimodal_embedding_enabled: bool = Field(
        default=False,
        description="Enable gated direct image embeddings",
    )
    rag_ingest_max_file_bytes: int = Field(
        default=25 * 1024 * 1024, ge=1, description="Maximum uploaded/source file bytes"
    )
    rag_ingest_max_batch_files: int = Field(
        default=100, ge=1, le=10000, description="Maximum files admitted in an ingestion batch"
    )
    rag_ingest_max_batch_bytes: int = Field(
        default=250 * 1024 * 1024,
        ge=1,
        description="Maximum total source bytes per ingestion batch",
    )
    rag_ingest_upload_concurrency: int = Field(
        default=2,
        ge=1,
        le=8,
        description="Concurrent browser uploads within the installation limit",
    )
    rag_ingest_max_concurrent_jobs: int = Field(
        default=1, ge=1, le=16, description="Installation-wide active ingestion limit"
    )
    rag_ingest_max_pages: int = Field(
        default=100, ge=1, description="Maximum pages, sheets, or image frames per ingestion"
    )
    rag_ingest_max_image_pixels: int = Field(
        default=20_000_000, ge=1, description="Maximum decoded/rendered pixels per source image"
    )
    rag_ingest_image_max_edge: int = Field(
        default=1536, ge=1, description="Maximum edge of the visual artifact sent to models"
    )
    rag_ingest_max_image_bytes: int = Field(
        default=6 * 1024 * 1024, ge=1, description="Maximum encoded bytes per visual artifact"
    )

    # Ingestion retry settings
    rag_ingest_embed_retry_attempts: int = Field(
        default=3,
        description="Retry attempts for embedding API calls during ingestion",
    )
    rag_ingest_db_retry_attempts: int = Field(
        default=3,
        description="Retry attempts for database writes during ingestion",
    )
    rag_ingest_retry_backoff_min: float = Field(
        default=1.0,
        description="Minimum backoff (seconds) for ingestion retries",
    )
    rag_ingest_retry_backoff_max: float = Field(
        default=10.0,
        description="Maximum backoff (seconds) for ingestion retries",
    )
    rag_db_batch_size: int = Field(
        default=1000,
        description="Batch size for database inserts (reduces network round-trips)",
    )

    # Ingestion deduplication
    rag_dedup_enabled: bool = Field(
        default=True,
        description="Enable ingestion deduplication",
    )
    rag_dedup_tier1_enabled: bool = Field(
        default=True,
        description="Enable Tier 1 exact-hash dedup",
    )
    rag_dedup_tier2_enabled: bool = Field(
        default=True,
        description="Enable Tier 2 MinHash near-duplicate dedup",
    )
    rag_dedup_tier3_enabled: bool = Field(
        default=False,
        description="Enable Tier 3 semantic dedup",
    )
    rag_dedup_tier2_threshold: float = Field(
        default=0.82,
        description="Tier 2 MinHash similarity threshold",
    )
    rag_dedup_tier3_threshold: float = Field(
        default=0.90,
        description="Tier 3 semantic similarity threshold",
    )
    rag_dedup_minhash_num_perm: int = Field(
        default=128,
        description="Number of permutations for MinHash LSH",
    )
    rag_dedup_semantic_limit: int = Field(
        default=5,
        description="Max semantic duplicate results",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # EMBEDDING CACHE
    # ═══════════════════════════════════════════════════════════════════════════
    rag_embedding_cache_enabled: bool = Field(
        default=True,
        description="Enable embedding cache to skip re-embedding identical content",
    )
    rag_embedding_cache_backend: str = Field(
        default="memory",
        description="Cache backend: 'memory' (in-process) or 'redis' (distributed)",
    )
    rag_embedding_cache_max_size: int = Field(
        default=100_000,
        description="Max embeddings to cache (memory backend only)",
    )
    rag_embedding_cache_ttl: int = Field(
        default=604800,  # 7 days
        description="Cache TTL in seconds (redis backend only)",
    )
    rag_query_cache_enabled: bool = Field(
        default=True, description="Enable in-process canonical retrieval query cache"
    )
    rag_query_cache_ttl_seconds: int = Field(
        default=3600, ge=1, description="Canonical retrieval cache TTL in seconds"
    )
    rag_embedding_cache_redis_url: str = Field(
        default="redis://localhost:6379",
        description="Redis URL for distributed embedding cache",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # PIPELINED INGESTION
    # ═══════════════════════════════════════════════════════════════════════════
    rag_pipeline_enabled: bool = Field(
        default=True,
        description="Enable pipelined (overlapping) ingestion for large documents",
    )
    rag_pipeline_queue_size: int = Field(
        default=10,
        description="Max batches to buffer between pipeline stages",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # BATCH INFERENCE (OpenAI Batch API for ingestion)
    # ═══════════════════════════════════════════════════════════════════════════
    rag_batch_inference_enabled: bool = Field(
        default=False,
        description="Enable OpenAI Batch API for NER during ingestion. 50% cheaper but 24h completion window.",
    )
    rag_batch_inference_threshold: int = Field(
        default=10,
        description="Minimum number of chunks to trigger batch inference instead of real-time API.",
    )
    rag_batch_inference_check_interval: int = Field(
        default=60,
        description="Seconds between batch status checks.",
    )
    rag_batch_inference_max_wait: int = Field(
        default=86400,
        description="Maximum seconds to wait for batch completion (default: 24 hours).",
    )

    # Chunking features
    rag_parent_child_chunking: bool = Field(
        default=True,
        description="Enable hierarchical parent/child chunking",
    )
    rag_matryoshka_embeddings: bool = Field(
        default=True,
        description="Enable Matryoshka embedding truncation",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # CHUNKING CONFIGURATION
    # ═══════════════════════════════════════════════════════════════════════════
    rag_parent_chunk_tokens: int = Field(
        default=800,
        ge=64,
        description="Target parent chunk size in tokens",
    )
    rag_parent_chunk_max_tokens: int = Field(
        default=1000,
        description="Maximum parent chunk size in tokens",
    )
    rag_child_chunk_tokens: int = Field(
        default=200,
        ge=1,
        le=1000,
        description="Target child chunk size in tokens",
    )
    rag_chunk_overlap_tokens: int = Field(
        default=50,
        description="Overlap between chunks in tokens",
    )
    rag_semantic_chunking_enabled: bool = Field(
        default=False,
        description="Enable semantic boundary-aware chunking",
    )
    rag_semantic_chunking_strategy: str = Field(
        default="boundary_planner",
        description="Semantic chunking strategy",
    )
    rag_semantic_chunking_min_tokens: int = Field(
        default=32,
        description="Minimum semantic chunk size in tokens",
    )
    rag_semantic_chunking_max_tokens: int = Field(
        default=800,
        description="Maximum semantic chunk size in tokens",
    )
    rag_semantic_chunking_sentence_boundary_required: bool = Field(
        default=True,
        description="Require sentence boundaries for semantic chunking",
    )
    rag_semantic_chunking_preserve_code_blocks: bool = Field(
        default=True,
        description="Preserve code blocks while semantic chunking",
    )
    rag_semantic_chunking_preserve_tables: bool = Field(
        default=True,
        description="Preserve markdown tables while semantic chunking",
    )
    rag_semantic_chunking_embedding_boundary_enabled: bool = Field(
        default=False,
        description="Use embedding distances as semantic chunk boundaries",
    )
    rag_semantic_chunking_boundary_threshold: float = Field(
        default=0.78,
        ge=0.0,
        le=1.0,
        description="Embedding distance threshold for semantic boundaries",
    )
    rag_ontology_review_enabled: bool = Field(
        default=True,
        description="Enable ontology label review for graph extraction",
    )
    rag_ontology_unknown_label_policy: str = Field(
        default="concept",
        description="Policy for ontology labels outside the allow-list: concept or suggestion",
    )
    rag_ontology_allowed_entity_types: list[str] = Field(
        default_factory=lambda: [
            "PERSON",
            "ORGANIZATION",
            "PRODUCT",
            "LOCATION",
            "MATERIAL",
        ],
        description="Allowed ontology entity labels",
    )
    rag_ontology_allowed_relation_types: list[str] = Field(
        default_factory=lambda: [
            "SUPPLIES",
            "OWNS",
            "LOCATED_IN",
            "MENTIONS",
        ],
        description="Allowed ontology relation labels",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # RETRIEVAL CONFIGURATION
    # ═══════════════════════════════════════════════════════════════════════════

    # Weights
    rag_lexical_weight: float = Field(default=0.7, description="Lexical channel RRF weight")
    rag_semantic_weight: float = Field(default=0.8, description="Semantic channel RRF weight")
    rag_graph_weight: float = Field(default=1.0, description="Graph channel RRF weight")

    # Safety & Denoising
    rag_safety_threshold: float = Field(
        default=0.6,
        description="Minimum similarity threshold",
    )
    rag_denoise_alpha: float = Field(default=0.6, description="Conformal denoising alpha")

    # Top-K settings
    rag_lexical_top_k: int = Field(default=50, description="Max results from FTS")
    rag_semantic_top_k: int = Field(default=100, description="Max results from vector search")
    rag_graph_top_k: int = Field(default=50, description="Max results from graph search")
    rag_rerank_top_k: int = Field(default=20, description="Results to rerank")
    rag_final_top_k: int = Field(default=5, description="Final results after rerank")
    rag_batch_coalesce_window_ms: int = Field(
        default=0,
        ge=0,
        description="Batch retrieval coalescing window in milliseconds; 0 disables coalescing.",
    )
    rag_runtime_max_total_candidates: int = Field(default=120, ge=1)
    rag_runtime_max_candidates_per_route: int = Field(default=50, ge=1)
    rag_runtime_max_rerank_candidates: int = Field(default=40, ge=1)
    rag_runtime_max_graph_depth: int = Field(default=2, ge=1)
    rag_runtime_max_graph_paths: int = Field(default=25, ge=1)
    rag_runtime_max_agent_steps: int = Field(default=5, ge=1)
    rag_runtime_provider_timeout_ms: int = Field(default=2500, ge=1)
    rag_runtime_max_web_results: int = Field(default=5, ge=1)
    rag_runtime_max_workflow_concurrency: int = Field(default=1, ge=1)
    rag_runtime_max_estimated_cost: float = Field(default=0.05, gt=0.0)
    rag_runtime_max_embedding_tokens: int = Field(default=8192, ge=1)
    rag_runtime_max_llm_calls: int = Field(default=2, ge=1)
    rag_runtime_max_api_calls: int = Field(default=8, ge=1)
    rag_runtime_max_latency_ms: int = Field(default=5000, ge=1)
    rag_budget_audit_path: str = Field(
        default=".sisyphus/audit/budget_enforcer.jsonl",
        description="Local runtime-budget audit path",
    )

    # Strategy selection
    rag_strategy: str = Field(
        default="self_rag",
        description="RAG strategy to use: 'self_rag', 'agentic_rag', or 'corrective_rag'",
    )

    # RAG strategy feature flags (used by capability registry)
    rag_self_rag_enabled: bool = Field(
        default=False,
        description="Enable Self-RAG self-reflective retrieval with relevance assessment",
    )
    rag_corrective_rag_enabled: bool = Field(
        default=False,
        description="Enable Corrective RAG dynamic knowledge refinement and correction",
    )
    rag_agentic_rag_enabled: bool = Field(
        default=False,
        description="Enable Agentic RAG tool-using agents with ReAct reasoning",
    )
    rag_agentic_rag_checkpointing_enabled: bool = Field(
        default=False,
        description="Persist Agentic RAG and chat checkpoints through the configured store",
    )
    rag_agentic_require_langgraph_checkpoint_dependency: bool = Field(
        default=False,
        description="Require the optional LangGraph dependency for checkpoint execution",
    )
    rag_agentic_max_iterations: int = Field(default=5, ge=1)
    rag_adversarial_prompt_max_bytes: int = Field(
        default=16384,
        ge=2048,
        le=262144,
        description="Maximum serialized adversarial phase prompt bytes; oversized input fails before inference",
    )
    rag_agentic_max_tool_calls: int = Field(default=10, ge=0)
    rag_agentic_tool_timeout_seconds: float = Field(default=30.0, gt=0, allow_inf_nan=False)
    rag_workforce_visual_enabled: bool = Field(
        default=False, description="Enable explicitly configured visual description for workforce"
    )
    rag_workforce_visual_provider: str = Field(default="ollama")
    rag_workforce_ollama_visual_base_url: str = Field(
        default="", description="Explicit local Ollama endpoint for visual inference"
    )
    rag_workforce_ollama_visual_model: str = Field(
        default="", description="Explicit vision-capable model for workforce image description"
    )
    rag_workforce_ollama_visual_timeout: float = Field(
        default=30.0, gt=0, le=300.0, allow_inf_nan=False
    )
    rag_workforce_ollama_visual_response_format: Literal["json", "text"] = Field(
        default="json", description="Vision model response contract; text models opt in explicitly"
    )
    rag_budget_max_tokens_per_session: int | None = Field(default=None, ge=1)
    rag_budget_max_cost_per_session: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    rag_budget_model_pricing: dict[str, BudgetModelPricingConfig] = Field(default_factory=dict)
    rag_budget_llm_max_output_tokens: int = Field(default=1024, ge=1, le=65536)
    rag_auto_approve_threshold: float = Field(default=0.85, ge=0, le=1)
    rag_auto_reject_threshold: float = Field(default=0.30, ge=0, le=1)
    rag_human_review_lower: float = Field(default=0.30, ge=0, le=1)

    # Analytics feature flags default to offline compatibility contracts only.
    rag_monte_carlo_enhanced_enabled: bool = Field(default=False)
    rag_evt_enhanced_enabled: bool = Field(
        default=False,
        description="Enable enhanced EVT analytics contracts.",
    )
    rag_hmm_enhanced_enabled: bool = Field(
        default=False,
        description="Enable enhanced HMM regime analytics contracts.",
    )
    rag_infotheory_enhanced_enabled: bool = Field(
        default=False,
        description="Enable enhanced information-theory analytics contracts.",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # QUERY PLANNER
    # ═══════════════════════════════════════════════════════════════════════════
    rag_query_planner_model: str = Field(default="gpt-5", description="Query planner model")
    rag_query_planner_temperature: float = Field(
        default=0.0,
        description="Query planner temperature",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # ENTITY EXTRACTION
    # ═══════════════════════════════════════════════════════════════════════════
    rag_entity_extraction_max_chunks: int = Field(
        default=0, ge=0, description="Maximum chunks per extraction; zero keeps the full document"
    )
    rag_ner_model: str = Field(default="gpt-5", description="NER model")
    rag_ner_temperature: float = Field(default=0.0, description="NER temperature")
    rag_ner_max_output_tokens: int = Field(
        default=2048, ge=128, le=8192, description="Maximum structured extraction output tokens"
    )
    rag_ner_timeout: float = Field(
        default=120.0,
        description="Timeout in seconds for NER extraction",
    )
    rag_ner_max_chunks_per_request: int = Field(
        default=8,
        description="Max chunks per NER request",
    )
    rag_ner_max_chars_per_chunk: int = Field(
        default=2000,
        description="Max characters per chunk sent to NER",
    )
    rag_ner_reasoning_effort: str = Field(
        default="low",
        description="Reasoning effort for NER with gpt-5-nano/o1/o3 models: 'low', 'medium', 'high'. 'low' is faster and cheaper.",
    )
    rag_entity_types: str = Field(
        default="PERSON,ORGANIZATION,PRODUCT,CLAUSE,DATE,MONEY,LOCATION,TECHNICAL_TERM",
        description="Comma-separated list of entity types to extract",
    )

    @field_validator("rag_entity_types")
    @classmethod
    def validate_entity_types(cls, v: str) -> str:
        """Validate entity types are comma-separated."""
        if not v:
            return "PERSON,ORGANIZATION"
        return v.upper()

    @field_validator("rag_ocr_mode")
    @classmethod
    def validate_ocr_mode(cls, v: str) -> str:
        """Validate OCR mode is one of the supported choices."""
        allowed = {"qwen", "deepseek", "off", "auto", "direct"}
        normalized = v.lower()
        if normalized not in allowed:
            raise ValueError(f"rag_ocr_mode must be one of {allowed}, got {v!r}")
        return normalized

    @field_validator("rag_ocr_backend")
    @classmethod
    def validate_ocr_backend(cls, v: str) -> str:
        """Validate OCR backend switcher choices."""
        allowed = {"local_vrag", "lighton", "nemotron", "glm", "auto"}
        normalized = v.lower()
        if normalized not in allowed:
            raise ValueError(f"rag_ocr_backend must be one of {allowed}, got {v!r}")
        return normalized

    @field_validator("rag_graph_backend")
    @classmethod
    def validate_graph_backend(cls, v: str) -> str:
        """Validate graph backend is one of the supported choices."""
        allowed = {"puppygraph", "neo4j", "sql_fallback", "postgres", "networkx", "tigergraph"}
        normalized = v.lower()
        if normalized not in allowed:
            raise ValueError(f"rag_graph_backend must be one of {allowed}, got {v!r}")
        return normalized

    @field_validator("rag_session_state_backend")
    @classmethod
    def validate_session_state_backend(cls, v: str) -> str:
        """Validate session state backend choices."""
        allowed = {"memory", "sqlite", "supabase", "disabled", "none"}
        normalized = v.lower()
        if normalized not in allowed:
            raise ValueError(f"rag_session_state_backend must be one of {allowed}, got {v!r}")
        return normalized

    @field_validator("rag_session_state_table_name")
    @classmethod
    def validate_session_state_table_name(cls, v: str) -> str:
        """Validate persistent session table names remain simple identifiers."""
        if not v or not v.replace("_", "").isalnum() or v[0].isdigit():
            raise ValueError("rag_session_state_table_name must be a simple SQL identifier")
        return v

    @field_validator("rag_graph_traversal_engine")
    @classmethod
    def validate_graph_traversal_engine(cls, v: str) -> str:
        """Validate graph traversal implementation choices."""
        allowed = {"cte", "networkx"}
        normalized = v.lower()
        if normalized not in allowed:
            raise ValueError(f"Graph traversal engine must be one of {allowed}, got {v!r}")
        return normalized

    @field_validator("rag_context_compression_method")
    @classmethod
    def validate_context_compression_method(cls, v: str) -> str:
        """Validate context compression methods."""
        allowed = {"extractive", "abstractive", "truncate"}
        normalized = v.lower()
        if normalized not in allowed:
            raise ValueError(
                "rag_context_compression_method must be extractive, abstractive, or truncate"
            )
        return normalized

    @field_validator("rag_diversity_method")
    @classmethod
    def validate_diversity_method(cls, v: str) -> str:
        """Validate diversity optimization methods."""
        allowed = {"mmr", "dpp", "source"}
        normalized = v.lower()
        if normalized not in allowed:
            raise ValueError(f"rag_diversity_method must be one of {allowed}, got {v!r}")
        return normalized

    @field_validator("rag_code_ingestion_mode")
    @classmethod
    def validate_code_ingestion_mode(cls, v: str) -> str:
        """Validate explicit code ingestion mode."""
        allowed = {"disabled", "code"}
        normalized = v.lower()
        if normalized not in allowed:
            raise ValueError(f"rag_code_ingestion_mode must be one of {allowed}, got {v!r}")
        return normalized

    @field_validator("local_vrag_api_base")
    @classmethod
    def validate_local_vrag_api_base(cls, v: str) -> str:
        """Store the Local VRAG origin unless a custom prefix is configured."""

        return normalize_local_vrag_api_base(v)

    @field_validator("rag_ontology_allowed_entity_types", "rag_ontology_allowed_relation_types")
    @classmethod
    def validate_ontology_labels(cls, v: list[str]) -> list[str]:
        """Reject untrusted ontology labels before they reach prompts or graph writes."""

        safe_label = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")
        normalized: list[str] = []
        for label in v:
            text = str(label).strip().upper()
            if not safe_label.fullmatch(text):
                msg = f"Unsafe ontology label: {label!r}"
                raise ValueError(msg)
            if text.startswith(("SK_", "DROP_", "HTTP")) or "__" in text:
                msg = f"Unsafe ontology label: {label!r}"
                raise ValueError(msg)
            normalized.append(text)
        return normalized

    @model_validator(mode="before")
    @classmethod
    def _migrate_deprecated_fields(cls, data: Any) -> Any:
        """Map deprecated rag_image_ingestion_mode values to rag_ocr_mode."""
        if not isinstance(data, dict):
            return data
        legacy = data.pop("rag_image_ingestion_mode", None)
        if legacy is not None and "rag_ocr_mode" not in data:
            mapping = {"direct": "direct", "ocr": "qwen", "auto": "auto", "off": "auto"}
            data["rag_ocr_mode"] = mapping.get(str(legacy).lower(), "auto")
        return data

    @model_validator(mode="after")
    def _validate_semantic_chunk_bounds(self) -> "RAGConfig":
        if self.rag_diversity_lambda != 0.7 and self.rag_diversity_mmr_lambda == 0.7:
            self.rag_diversity_mmr_lambda = self.rag_diversity_lambda
        return self

    def __getattribute__(self, name: str) -> Any:
        """Emit DeprecationWarning when the deprecated rag_image_ingestion_mode is accessed."""
        if name == "rag_image_ingestion_mode":
            warnings.warn(
                "rag_image_ingestion_mode is deprecated. Use rag_ocr_mode instead.",
                DeprecationWarning,
                stacklevel=2,
            )
        return super().__getattribute__(name)

    @property
    def entity_types_list(self) -> list[str]:
        """Get entity types as a list."""
        return [t.strip() for t in self.rag_entity_types.split(",") if t.strip()]

    # ─── Settings source priority ────────────────────────────────────────────
    # Priority (highest to lowest): __init__ kwargs > env vars > TOML > .env > secrets
    # TOML values override .env values when both present.
    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: Any,
        env_settings: Any,
        dotenv_settings: Any,
        file_secret_settings: Any,
    ) -> tuple[Any, ...]:
        def legacy_env_settings() -> dict[str, Any]:
            migrated_env, migration_warnings = migrate_legacy_config_keys(dict(environ))
            resolved: dict[str, Any] = {}
            for env_key, value in migrated_env.items():
                field_name = _env_key_to_field_name(env_key)
                if field_name is None:
                    continue
                resolved[field_name] = value
            for migration_warning in migration_warnings:
                warnings.warn(
                    migration_warning.message,
                    DeprecationWarning,
                    stacklevel=3,
                )
            return resolved

        toml_path = settings_cls.model_config.get("toml_file")
        for source in (init_settings, env_settings, dotenv_settings):
            values = source()
            if "rag_config_toml_path" in values:
                toml_path = values["rag_config_toml_path"]
                break
        selected_toml_settings = TomlConfigSettingsSource(settings_cls, toml_file=toml_path or [])

        return (
            init_settings,
            env_settings,
            legacy_env_settings,
            selected_toml_settings,
            dotenv_settings,
            file_secret_settings,
        )

    # ═══════════════════════════════════════════════════════════════════════════
    # GUNDAM TILING OCR
    # ═══════════════════════════════════════════════════════════════════════════
    rag_gundam_tiling_enabled: bool = Field(
        default=True,
        description="Enable Gundam Tiling for large images",
    )
    rag_gundam_min_image_size: int = Field(
        default=1500,
        description="Min dimension (px) to trigger tiling",
    )
    rag_gundam_tile_size: int = Field(default=1024, description="Tile size in pixels")
    rag_gundam_overlap: int = Field(default=128, description="Overlap between tiles")
    rag_gundam_max_tiles: int = Field(default=16, description="Max tiles per image")
    rag_gundam_merge_strategy: str = Field(
        default="fuzzy",
        description="Merge strategy: fuzzy, concat, vote",
    )
    rag_gundam_fuzzy_threshold: float = Field(
        default=0.85,
        description="Similarity threshold for fuzzy merge",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # HYDE (HYPOTHETICAL DOCUMENT EMBEDDINGS)
    # ═══════════════════════════════════════════════════════════════════════════
    rag_hyde_enabled: bool = Field(
        default=False,
        description="Enable gated HyDE query transformation",
    )
    rag_hyde_model: str = Field(
        default="gpt-4o-mini",
        description="LLM model for HyDE generation",
    )
    rag_hyde_temperature: float = Field(
        default=0.7,
        description="Temperature for HyDE generation",
    )
    rag_hyde_num_hypotheticals: int = Field(
        default=1,
        description="Number of hypothetical documents to generate",
    )
    rag_hyde_cache_enabled: bool = Field(
        default=True,
        description="Enable caching of HyDE results",
    )
    rag_hyde_use_intent_prompts: bool = Field(
        default=True,
        description="Use intent-specific prompt templates",
    )
    rag_hyde_fallback_to_original: bool = Field(
        default=True,
        description="Fall back to original query on generation failure",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # QUERY EXPANSION
    # ═══════════════════════════════════════════════════════════════════════════
    rag_query_expansion_enabled: bool = Field(
        default=False,
        description="Enable gated query expansion for improved recall",
    )
    rag_query_expansion_num_variants: int = Field(
        default=3,
        description="Number of query variants to generate",
    )
    rag_query_expansion_model: str = Field(
        default="gpt-4o-mini",
        description="LLM model for query expansion",
    )
    rag_query_expansion_temperature: float = Field(
        default=0.7,
        description="Temperature for query expansion",
    )
    rag_query_prf_enabled: bool = Field(
        default=True,
        description="Enable Pseudo-Relevance Feedback",
    )
    rag_query_prf_top_k: int = Field(
        default=3,
        description="Top-k documents to use for PRF",
    )
    rag_query_prf_num_terms: int = Field(
        default=10,
        description="Number of expansion terms from PRF",
    )
    rag_query_decomposition_enabled: bool = Field(
        default=True,
        description="Enable query decomposition for complex queries",
    )
    rag_query_decomposition_threshold: int = Field(
        default=5,
        description="Word count threshold for decomposition",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # MULTI-STAGE RERANKING
    # ═══════════════════════════════════════════════════════════════════════════
    rag_multistage_rerank_enabled: bool = Field(
        default=False,
        description="Enable gated multi-stage reranking pipeline",
    )
    rag_rerank_stage1_enabled: bool = Field(
        default=True,
        description="Enable Stage 1 (bi-encoder filtering)",
    )
    rag_rerank_stage1_top_k: int = Field(
        default=100,
        description="Top-k results after Stage 1",
    )
    rag_rerank_stage2_enabled: bool = Field(
        default=True,
        description="Enable Stage 2 (cross-encoder scoring)",
    )
    rag_rerank_stage2_top_k: int = Field(
        default=30,
        description="Top-k results after Stage 2",
    )
    rag_rerank_stage2_model: str = Field(
        default="gpt-4o-mini",
        description="LLM model for cross-encoder reranking",
    )
    rag_rerank_stage2_batch_size: int = Field(
        default=10,
        description="Batch size for Stage 2 reranking",
    )
    rag_rerank_stage3_enabled: bool = Field(
        default=True,
        description="Enable Stage 3 (MMR diversity)",
    )
    rag_rerank_mmr_lambda: float = Field(
        default=0.7,
        description="MMR lambda (0=diversity, 1=relevance)",
    )
    rag_rerank_stage4_enabled: bool = Field(
        default=True,
        description="Enable Stage 4 (score calibration)",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # DIVERSITY OPTIMIZATION
    # ═══════════════════════════════════════════════════════════════════════════
    rag_diversity_enabled: bool = Field(
        default=False,
        description="Enable gated diversity optimization",
    )
    rag_diversity_mmr_lambda: float = Field(
        default=0.7,
        description="MMR lambda for diversity (0=max diversity, 1=max relevance)",
    )
    rag_diversity_max_per_document: int = Field(
        default=3,
        description="Maximum results from a single document",
    )
    rag_diversity_max_per_page: int = Field(
        default=2,
        description="Maximum results from a single page",
    )
    rag_diversity_min_similarity_threshold: float = Field(
        default=0.95,
        description="Min similarity to consider as duplicate",
    )
    rag_diversity_method: str = Field(
        default="mmr",
        description="Diversity method: mmr, dpp, or source",
    )
    rag_diversity_lambda: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Alias for MMR diversity lambda",
    )

    # Context compression
    rag_context_compression_enabled: bool = Field(
        default=False,
        description="Enable retrieval context compression",
    )
    rag_context_compression_method: str = Field(
        default="extractive",
        description="Context compression method: extractive, abstractive, or truncate",
    )
    rag_context_compression_max_tokens: int = Field(
        default=4096,
        ge=1,
        description="Maximum compressed context tokens",
    )
    rag_context_compression_target_ratio: float = Field(
        default=0.5,
        gt=0.0,
        le=1.0,
        description="Target context compression ratio",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # LLM-AS-JUDGE EVALUATION
    # ═══════════════════════════════════════════════════════════════════════════
    rag_judge_enabled: bool = Field(
        default=False,
        description="Enable LLM-as-Judge for evaluation",
    )
    rag_judge_model: str = Field(
        default="gpt-4o-mini",
        description="LLM model for judging",
    )
    rag_judge_temperature: float = Field(
        default=0.0,
        description="Temperature for judge (low for consistency)",
    )
    rag_judge_max_concurrent: int = Field(
        default=5,
        description="Max concurrent judge requests",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # OBSERVABILITY
    # ═══════════════════════════════════════════════════════════════════════════
    rag_metrics_enabled: bool = Field(default=False, description="Enable Prometheus metrics")
    rag_metrics_port: int = Field(default=9190, description="Metrics endpoint port")
    rag_retrieval_observability_export_enabled: bool = Field(
        default=False,
        description="Enable redacted retrieval observability export sinks.",
    )
    rag_retrieval_observability_export_sinks: str = Field(
        default="",
        description="Comma-separated retrieval observability export sinks.",
    )
    rag_retrieval_observability_export_service_name: str = Field(
        default="triple-hybrid-rag",
        description="Service name used in retrieval observability payloads.",
    )
    rag_retrieval_observability_export_environment: str = Field(
        default="local",
        description="Environment label used in retrieval observability payloads.",
    )

    # GPU Telemetry
    rag_gpu_telemetry_enabled: bool = Field(
        default=False,
        description="Enable GPU telemetry SSE streaming (requires pynvml)",
    )
    rag_memory_compression_enabled: bool = Field(
        default=False,
        description="Enable memory compression",
    )
    rag_temporal_decay_enabled: bool = Field(
        default=False,
        description="Enable temporal decay scoring",
    )
    rag_file_back_synthesis_enabled: bool = Field(
        default=False,
        description="Enable file-backed answer synthesis",
    )
    rag_redis_cache_enabled: bool = Field(default=False, description="Enable Redis L2 cache")
    rag_redis_url: str = Field(
        default="redis://localhost:6379",
        description="Redis URL for optional L2 cache",
    )

    # Pipeline Flow Editor
    rag_flow_editor_enabled: bool = Field(
        default=False,
        description="Enable the React Flow-based pipeline editor in the dashboard",
    )

    # Bidirectional Chat
    rag_bidirectional_chat_enabled: bool = Field(
        default=False,
        description="Enable the bidirectional multi-agent chat interface with SSE streaming",
    )
    rag_adversarial_synthesis_enabled: bool = Field(
        default=False,
        description="Enable adversarial synthesis passes for answer refinement",
    )

    # HTMX Dashboard
    rag_htmx_enabled: bool = Field(
        default=False,
        description="Enable the HTMX server-rendered dashboard pages",
    )

    # Wizard Flow
    rag_wizard_enabled: bool = Field(
        default=False,
        description="Enable the multi-step setup wizard flow in the dashboard",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # WEB PAGE FETCHING
    # ═══════════════════════════════════════════════════════════════════════════
    rag_web_fetch_enabled: bool = Field(
        default=False,
        description="Enable Playwright-based web page fetching for JS-rendered content extraction",
    )
    rag_web_fetch_timeout_ms: int = Field(
        default=30000,
        description="Timeout in milliseconds for Playwright page navigation",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # WEB SEARCH
    # ═══════════════════════════════════════════════════════════════════════════
    rag_web_search_enabled: bool = Field(
        default=False,
        description="Enable web search provider integration (Brave, Exa, SearXNG)",
    )
    rag_web_search_provider: str = Field(
        default="auto",
        description="Web search provider: 'searxng', 'brave', 'exa', or 'auto' (tries brave→exa→searxng based on available keys)",
    )
    rag_web_search_searxng_base_url: str = Field(
        default="",
        description="SearXNG instance base URL (required when provider is searxng)",
    )
    rag_web_search_timeout: float = Field(
        default=10.0,
        description="Web search request timeout in seconds",
    )
    rag_web_search_result_cap: int = Field(
        default=5,
        description="Maximum web search results to return per query",
    )
    rag_web_search_allowed_hosts: str = Field(
        default="",
        description="Comma-separated allowed hosts for web search result URLs (empty = allow all non-blocked)",
    )
    rag_web_search_blocked_hosts: str = Field(
        default="",
        description="Comma-separated blocked hosts for web search result URLs",
    )
    rag_web_search_allow_http: bool = Field(
        default=False,
        description="Allow HTTP (non-HTTPS) result URLs from web search providers",
    )

    # Brave Search API
    brave_api_key: str = Field(
        default="",
        description="Brave Search API key (https://brave.com/search/api/)",
    )
    brave_search_base_url: str = Field(
        default="https://api.search.brave.com/res/v1/web/search",
        description="Brave Search API endpoint",
    )

    # Exa Search API
    exa_api_key: str = Field(
        default="",
        description="Exa Search API key (https://exa.ai)",
    )
    exa_search_base_url: str = Field(
        default="https://api.exa.ai/search",
        description="Exa Search API endpoint",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # VAULT EXPORT
    # ═══════════════════════════════════════════════════════════════════════════
    rag_vault_export_enabled: bool = Field(
        default=False,
        description="Enable Obsidian-compatible markdown vault export",
    )
    rag_vault_export_dir: str = Field(
        default="./vault",
        description="Default output directory for vault exports",
    )
    rag_vault_lint_enabled: bool = Field(
        default=False,
        description="Enable vault linting for broken links, stale content, and structure issues",
    )
    rag_vault_answer_filing_enabled: bool = Field(
        default=False,
        description="Enable filing RAG answers as .md notes in the vault with tags, query, and source links",
    )
    rag_vault_governance_enabled: bool = Field(
        default=False,
        description="Enable vault governance: rule-based linting and policy enforcement for vault exports",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # INDEX / OPERATION LOG
    # ═══════════════════════════════════════════════════════════════════════════
    rag_index_log_enabled: bool = Field(
        default=False,
        description="Enable index.md (content catalog) and log.md (append-only operation history)",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # PREDICTION MARKETS
    # ═══════════════════════════════════════════════════════════════════════════
    rag_prediction_markets_enabled: bool = Field(
        default=False,
        description="Enable prediction market odds ingestion (Polymarket, Kalshi)",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # GDELT EVENT INGESTION
    # ═══════════════════════════════════════════════════════════════════════════
    rag_gdelt_enabled: bool = Field(
        default=False,
        description="Enable GDELT event ingestion with CAMEO-coded event polling",
    )
    rag_gdelt_poll_interval_seconds: int = Field(
        default=900,
        ge=1,
        description="Polling interval in seconds for GDELT API (minimum 1 second)",
    )
    rag_gdelt_query: str = Field(
        default="*",
        description="GDELT API query filter (default '*' for all events)",
    )
    rag_gdelt_api_endpoint: str = Field(
        default="https://api.gdeltproject.org/api/v2/doc/doc",
        description="GDELT API endpoint URL",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # ANSWER-TO-CORPUS (High-confidence answers become searchable facts)
    # ═══════════════════════════════════════════════════════════════════════════
    rag_answer_corpus_enabled: bool = Field(
        default=False,
        description="Enable Answer-to-Corpus ingestion — high-confidence answers become searchable facts",
    )
    rag_answer_corpus_confidence_threshold: float = Field(
        default=0.7,
        description="Minimum confidence score for an answer to be searchable in the corpus",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # FEED INGESTION (RSS/Atom)
    # ═══════════════════════════════════════════════════════════════════════════
    rag_feed_ingestion_enabled: bool = Field(
        default=False,
        description="Enable RSS/Atom feed ingestion with fastfeedparser and trafilatura",
    )
    rag_feed_default_poll_seconds: int = Field(
        default=3600,
        description="Default polling interval in seconds for feed sources",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # FEED COORDINATOR
    # ═══════════════════════════════════════════════════════════════════════════
    feed_rss_enabled: bool = Field(
        default=False,
        description="Enable RSS/Atom feed source in the unified feed coordinator pipeline",
    )
    feed_gdelt_enabled: bool = Field(
        default=False,
        description="Enable GDELT event source in the unified feed coordinator pipeline",
    )
    feed_bluesky_enabled: bool = Field(
        default=False,
        description="Enable Bluesky Jetstream source in the unified feed coordinator pipeline",
    )
    feed_markets_enabled: bool = Field(
        default=False,
        description="Enable prediction markets source in the unified feed coordinator pipeline",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # BLUESKY JETSTREAM
    # ═══════════════════════════════════════════════════════════════════════════
    rag_bluesky_jetstream_enabled: bool = Field(
        default=False,
        description="Enable Bluesky Jetstream real-time social media firehose ingestion",
    )
    rag_bluesky_topics: list[str] = Field(
        default_factory=list,
        description="Topic/keyword filter list for Bluesky Jetstream posts",
    )
    rag_bluesky_jetstream_endpoint: str = Field(
        default="wss://jetstream1.us-east.bsky.network/subscribe",
        description="Bluesky Jetstream WebSocket endpoint URL",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # INSTITUTIONAL MONITORING
    # ═══════════════════════════════════════════════════════════════════════════
    rag_institutional_monitor_enabled: bool = Field(
        default=False,
        description="Enable Docker+Playwright-based institutional page change monitoring",
    )
    rag_institutional_monitor_check_interval_seconds: int = Field(
        default=3600,
        description="Default check interval in seconds for institutional page monitoring",
    )
    rag_institutional_monitor_webhook_url: str = Field(
        default="",
        description="Webhook URL for institutional monitor change notifications",
    )
    rag_changedetection_profiles_secret: dict[str, ChangedetectionConnectionConfig] = Field(
        default_factory=dict,
        description=(
            "Server-only changedetection profiles keyed by profile ID, each with an explicit "
            "tenant_id, base_url, api_key and optional allow_private_endpoint. Never expose "
            "or accept this credential mapping through runtime overrides."
        ),
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # MEMORY MANAGEMENT (Selective Forgetting)
    # ═══════════════════════════════════════════════════════════════════════════
    rag_selective_forgetting_enabled: bool = Field(
        default=False,
        description="Enable access-pattern-based memory pruning and cold archiving",
    )
    rag_memory_max_age_days: int = Field(
        default=90,
        description="Maximum age in days before memory records are eligible for pruning",
    )
    rag_memory_cold_threshold_days: int = Field(
        default=30,
        description="Days since last access before a record is considered cold and archived",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # ZEP CLOUD (Episodic Memory)
    # ═══════════════════════════════════════════════════════════════════════════
    rag_zep_enabled: bool = Field(
        default=False,
        description="Enable Zep Cloud episodic memory adapter",
    )
    rag_zep_api_url: str = Field(
        default="",
        description="Zep Cloud API base URL (e.g. https://api.zep.ai/api/v1)",
    )
    rag_zep_api_key: str = Field(
        default="",
        description="Zep Cloud API key",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # CONTINUOUS LOOP MANAGER
    # ═══════════════════════════════════════════════════════════════════════════
    rag_loop_enabled: bool = Field(
        default=False,
        description="Enable the 24/7 continuous loop manager for recurring background tasks",
    )
    rag_loop_interval_seconds: float = Field(
        default=60.0,
        description="Default interval in seconds for loop tasks",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # PROJECT ORACLE INTEGRATION
    # ═══════════════════════════════════════════════════════════════════════════
    rag_project_oracle_enabled: bool = Field(
        default=False,
        description="Enable ProjectOracle integration adapter for exporting ingested documents in Oracle-compatible format",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # MCP (Model Context Protocol) Adapter
    # ═══════════════════════════════════════════════════════════════════════════
    rag_mcp_enabled: bool = Field(
        default=False,
        description="Enable the MCP adapter server (stdio or HTTP)",
    )
    rag_mcp_transport: str = Field(
        default="stdio",
        description="MCP transport: stdio or http",
    )
    rag_mcp_http_enabled: bool = Field(
        default=False,
        description="Enable HTTP/SSE transport for MCP (requires rag_mcp_enabled and rag_mcp_transport=http)",
    )
    rag_mcp_http_path: str = Field(
        default="/mcp",
        description="HTTP path for MCP SSE endpoint",
    )
    rag_mcp_max_top_k: int = Field(
        default=10,
        description="Hard cap on top_k for MCP query tool",
    )
    rag_mcp_max_chunk_bytes: int = Field(
        default=8192,
        description="Max bytes per chunk content returned by MCP text tools",
    )
    rag_mcp_max_image_bytes: int = Field(
        default=524_288,
        ge=1,
        description="Max raw image bytes returned by MCP image tools before base64 transport encoding",
    )
    rag_mcp_max_multi_get_count: int = Field(
        default=20,
        description="Max chunk IDs per multi_get MCP call",
    )
    rag_mcp_max_graph_depth: int = Field(
        default=2,
        description="Max graph traversal depth for MCP graph tool",
    )
    rag_mcp_max_graph_nodes: int = Field(
        default=100,
        description="Max graph nodes returned by MCP graph tool",
    )
    rag_mcp_max_graph_edges: int = Field(
        default=200,
        description="Max graph edges returned by MCP graph tool",
    )
    rag_mcp_timeout_ms: int = Field(
        default=2500,
        description="MCP tool call timeout in milliseconds",
    )
    rag_mcp_max_response_bytes: int = Field(
        default=1_000_000,
        description="Max MCP response size in bytes before truncation error",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # PROVIDER SECRETS & LOCAL VRAG
    # ═══════════════════════════════════════════════════════════════════════════
    provider_secret_key: str = Field(
        default="",
        description="Fernet key for encrypting provider secrets at rest. Generate with: python -c 'from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())'",
    )
    rag_llm_provider: str = Field(
        default="local_vrag",
        description="Default LLM provider type for answer synthesis",
    )
    rag_answer_timeout: float = Field(
        default=5.0,
        description="Timeout in seconds for answer synthesis",
    )
    rag_answer_streaming_enabled: bool = Field(
        default=False,
        description="Enable SSE streaming for answer generation via /v1/query/stream",
    )
    rag_llm_cheap_model: str = Field(
        default="Qwen3.5-4B-Q4_K_M.gguf",
        description="Cheap local model for cost routing",
    )
    rag_llm_expensive_model: str = Field(
        default="Qwen3.5-4B-Q4_K_M.gguf",
        description="Expensive/reasoning model for cost routing",
    )
    rag_llm_cost_routing_enabled: bool = Field(
        default=True,
        description="Enable deterministic LLM cost routing",
    )
    rag_llm_cost_route_overrides: str = Field(
        default="",
        description="JSON operation-to-tier overrides for LLM cost routing",
    )
    local_vrag_api_base: str = Field(
        default="https://localhost:9443",
        description="Base URL for Local VRAG embed/rerank/OCR API",
    )
    local_vrag_llm_model: str = Field(
        default="Qwen3.5-4B-Q4_K_M.gguf",
        description="Model name for Local VRAG LLM provider",
    )
    local_vrag_timeout: float = Field(
        default=120.0,
        description="Timeout in seconds for Local VRAG API calls",
    )
    local_vrag_rerank_batch_size: int = Field(
        default=2,
        ge=1,
        description="Maximum documents per Local VRAG rerank request",
    )
    temporal_address: str = Field(
        default="",
        description="Optional Temporal service address for the workflow provider",
    )
    temporal_namespace: str = Field(default="default", description="Temporal namespace")
    temporal_task_queue: str = Field(
        default="triple-hybrid-rag",
        description="Temporal task queue for workflow execution",
    )
    temporal_api_key: str = Field(default="", description="Temporal API key")
    temporal_tls: bool = Field(default=False, description="Enable TLS for Temporal client")
    temporal_connect_timeout: float = Field(
        default=5.0,
        description="Temporal client connection timeout in seconds",
    )
    temporal_start_timeout: float = Field(
        default=10.0,
        description="Temporal workflow start timeout in seconds",
    )
    temporal_workflow_run_timeout: float = Field(
        default=3600.0,
        description="Temporal workflow run timeout in seconds",
    )
    temporal_workflow_execution_timeout: float = Field(
        default=86400.0,
        description="Temporal workflow execution timeout in seconds",
    )
    rag_ocr_backend: str = Field(
        default="local_vrag",
        description="Preferred OCR backend for backend switching: local_vrag, lighton, nemotron, glm, or auto",
    )
    rag_ocr_quality_threshold: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Minimum accepted OCR quality score before retry or fallback",
    )
    rag_ocr_provider: str = Field(default="local_vrag", description="OCR provider")
    rag_ocr_per_page_threshold_char: int = Field(
        default=20,
        ge=0,
        description="Minimum chars per PDF page before OCR fallback",
    )
    rag_ocr_non_alpha_ratio: float = Field(
        default=0.8,
        ge=0.0,
        le=1.0,
        description="Non-alpha ratio threshold before OCR fallback",
    )
    rag_ollama_base_url: str = Field(
        default="http://127.0.0.1:11434",
        description="Ollama API base URL",
    )
    rag_ollama_model: str = Field(default="llama3.1", description="Ollama chat model")
    rag_ollama_embed_model: str = Field(
        default="nomic-embed-text",
        description="Ollama embedding model",
    )
    rag_ollama_timeout: float = Field(
        default=2.5,
        gt=0,
        description="Ollama local REST request timeout in seconds",
    )
    rag_hitl_auto_approve_threshold: float = Field(default=0.9, ge=0.0, le=1.0)
    rag_hitl_auto_reject_threshold: float = Field(default=0.2, ge=0.0, le=1.0)
    rag_hitl_review_routing_enabled: bool = Field(default=True)

    # ═══════════════════════════════════════════════════════════════════════════
    # TIGERGRAPH
    # ═══════════════════════════════════════════════════════════════════════════
    tigergraph_base_url: str = Field(
        default="http://localhost:14240",
        description="TigerGraph RESTPP base URL",
    )
    tigergraph_graph_name: str = Field(
        default="MyGraph",
        description="TigerGraph graph name",
    )
    tigergraph_username: str = Field(
        default="tigergraph",
        description="TigerGraph username",
    )
    tigergraph_password: str = Field(
        default="tigergraph",
        description="TigerGraph password",
    )
    tigergraph_secret: str = Field(
        default="",
        description="TigerGraph secret (alternative to password)",
    )
    tigergraph_token: str = Field(
        default="",
        description="TigerGraph authentication token",
    )
    tigergraph_timeout: int = Field(
        default=30,
        description="TigerGraph request timeout in seconds",
    )
    tigergraph_retry_attempts: int = Field(
        default=3,
        description="TigerGraph retry attempts for transient failures",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # OBSIDIAN VAULT INTEGRATION
    # ═══════════════════════════════════════════════════════════════════════════
    rag_obsidian_ingestion_enabled: bool = Field(
        default=False,
        description="Enable Obsidian vault ingestion into the RAG pipeline",
    )
    rag_obsidian_vault_path: str = Field(
        default="",
        description="Default local path to the Obsidian vault directory",
    )
    rag_obsidian_sync_enabled: bool = Field(
        default=False,
        description="Enable automatic Obsidian vault synchronization",
    )
    rag_obsidian_graph_enabled: bool = Field(
        default=False,
        description="Enable Obsidian graph materialization (entities and link relations)",
    )
    rag_obsidian_export_enabled: bool = Field(
        default=False,
        description="Enable Obsidian vault export functionality",
    )
    rag_obsidian_wiki_links_enabled: bool = Field(
        default=False,
        description="Enable Obsidian wiki-link resolution during parsing",
    )
    rag_obsidian_frontmatter_enabled: bool = Field(
        default=False,
        description="Enable Obsidian YAML frontmatter extraction",
    )
    rag_obsidian_allowed_roots: str = Field(
        default="",
        description="Comma-separated list of allowed root directories for Obsidian vault paths",
    )
    rag_obsidian_supported_extensions: str = Field(
        default=".md,.markdown,.txt,.png",
        description="Comma-separated list of supported file extensions for Obsidian vault snapshots",
    )
    rag_obsidian_max_files: int = Field(
        default=10000,
        description="Maximum number of files allowed in an Obsidian vault snapshot",
    )
    rag_obsidian_max_file_bytes: int = Field(
        default=1048576,
        description="Maximum size in bytes for a single Obsidian vault file",
    )
    rag_obsidian_max_archive_bytes: int = Field(
        default=104857600,
        description="Maximum size in bytes for an uploaded Obsidian vault archive",
    )
    rag_obsidian_max_expanded_bytes: int = Field(
        default=262144000,
        description="Maximum total expanded size in bytes for an Obsidian vault snapshot",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # LOGGING
    # ═══════════════════════════════════════════════════════════════════════════
    log_level: str = Field(default="INFO", description="Log level")
    log_format: str = Field(default="json", description="Log format: json or text")


def get_feature_flag_report(
    config: RAGConfig | None = None,
    *,
    eval_gate_status: dict[str, Any] | None = None,
    eval_gate_binding: Any | None = None,
) -> dict[str, Any]:
    """Return configured and effective feature-flag states."""

    if config is None:
        config = get_settings()

    flags = {
        name: {
            "configured_enabled": bool(getattr(config, name)),
            "config_env_var": _field_name_to_env_key(name),
        }
        for name, field in RAGConfig.model_fields.items()
        if field.annotation is bool and name.startswith("rag_")
    }

    from triple_hybrid_rag.capabilities import (
        CAPABILITY_REGISTRY,
        CapabilityKind,
        resolve_capability,
    )

    capabilities: dict[str, dict[str, Any]] = {}
    for capability_id, capability in CAPABILITY_REGISTRY.items():
        if capability.kind != CapabilityKind.FEATURE:
            continue
        resolution = resolve_capability(
            capability_id,
            config=config,
            eval_gate_status=eval_gate_status,
            eval_gate_binding=eval_gate_binding,
        )
        capabilities[capability_id] = {
            "effective_enabled": resolution.enabled,
            "reason": resolution.reason,
            "requested_enabled": resolution.requested_enabled,
            "config_enabled": resolution.config_enabled,
            "tenant_override": resolution.tenant_override,
            "gate_id": resolution.gate_id,
            "gate_status": resolution.gate_status,
            "config_flag": capability.config_flag,
            "lifecycle_state": capability.lifecycle_state.value,
            "rollback_state": (
                capability.rollback_state.value if capability.rollback_state is not None else None
            ),
        }

    return {
        "global_rollback_enabled": config.rag_feature_rollback_enabled,
        "feature_count": len(flags),
        "flags": flags,
        "capabilities": capabilities,
    }


def validate_runtime_config_overrides(
    config: RAGConfig,
    overrides: dict[str, Any],
) -> tuple[dict[str, Any], RuntimeConfigValidationResult]:
    """Validate dashboard/runtime overrides without writing secrets to disk."""

    valid_updates: dict[str, Any] = {}
    rejected_keys: list[str] = []
    errors: dict[str, str] = {}

    from triple_hybrid_rag.capabilities import CAPABILITY_REGISTRY

    scaffold_only_flags = {
        capability.config_flag
        for capability in CAPABILITY_REGISTRY.values()
        if capability.config_flag is not None
        and (
            capability.metadata.get("contract_status") == "implemented_gated_no_infra"
            if capability.metadata
            else False
        )
    }
    scaffold_only_flags.add("rag_code_ingestion_enabled")

    current_values = config.model_dump()
    canonical_ocr_override = any(
        _runtime_key_to_field_name(key) == "rag_ocr_mode" for key in overrides
    )
    for raw_key, value in overrides.items():
        field_name = _runtime_key_to_field_name(raw_key)
        if field_name is None:
            rejected_keys.append(raw_key)
            errors[raw_key] = "Unknown configuration field"
            continue

        # Persisted legacy rows remain readable. The migration validator consumes
        # this alias, so return its effective field instead of the removed value.
        legacy_image_mode = field_name == "rag_image_ingestion_mode"
        if legacy_image_mode and canonical_ocr_override:
            continue

        if _is_secret_like_config_key(field_name):
            rejected_keys.append(raw_key)
            errors[raw_key] = (
                "Secret-like runtime overrides are rejected; update .env or secret storage instead"
            )
            continue

        if field_name in scaffold_only_flags and bool(value):
            rejected_keys.append(raw_key)
            errors[raw_key] = "Cannot enable scaffold_only runtime feature through config overrides"
            continue

        try:
            candidate_values = {**current_values, field_name: value}
            if legacy_image_mode:
                # A legacy override may replace the base mode, while an explicit
                # canonical override in this request already takes precedence.
                candidate_values.pop("rag_ocr_mode", None)
            candidate = RAGConfig.model_validate(candidate_values)
        except ValueError as exc:
            rejected_keys.append(raw_key)
            errors[raw_key] = str(exc)
            continue

        if legacy_image_mode:
            field_name = "rag_ocr_mode"
        coerced_value = getattr(candidate, field_name)
        if isinstance(coerced_value, UUID):
            coerced_value = str(coerced_value)
        valid_updates[field_name] = coerced_value
        current_values[field_name] = coerced_value

    updated_keys = tuple(sorted(valid_updates))
    result = RuntimeConfigValidationResult(
        persisted=bool(valid_updates),
        updated_keys=updated_keys,
        rejected_keys=tuple(rejected_keys),
        errors=errors,
        message=(
            "Runtime overrides validated for in-memory persistence; .env was not modified."
            if valid_updates
            else "No runtime overrides were persisted; .env was not modified."
        ),
    )
    return valid_updates, result


class ConfigOverrideStore:
    """Ephemeral Beta runtime override store with an in-memory audit trail.

    Durable database persistence is intentionally outside the no-migration
    baseline. Callers that need persistence must provide a separate adapter.
    """

    persistence_mode = "memory"

    def __init__(self) -> None:
        self._active: dict[tuple[str, str], ConfigOverrideRecord] = {}
        self._audit: list[ConfigAuditLogRecord] = []

    async def set_override(
        self,
        *,
        tenant_id: str,
        config_key: str,
        config_value: Any,
        actor: str,
        expires_at: datetime | None = None,
    ) -> ConfigOverrideRecord:
        if _is_secret_like_config_key(config_key):
            msg = "Secret-like runtime overrides are rejected"
            raise ValueError(msg)
        active_key = (tenant_id, config_key)
        existing = self._active.get(active_key)
        now = datetime.now(UTC)
        record = ConfigOverrideRecord(
            id=existing.id if existing is not None else uuid4().hex,
            tenant_id=tenant_id,
            config_key=config_key,
            config_value=config_value,
            actor=actor,
            set_at=now,
            expires_at=expires_at,
            previous_value=existing.config_value if existing is not None else None,
        )
        self._active[active_key] = record
        self._audit.insert(
            0,
            ConfigAuditLogRecord(
                id=uuid4().hex,
                tenant_id=tenant_id,
                config_key=config_key,
                old_value=record.previous_value,
                new_value=config_value,
                actor=actor,
                set_at=now,
                expires_at=expires_at,
            ),
        )
        return record

    async def clear_override(
        self,
        *,
        tenant_id: str,
        config_key: str,
        actor: str,
    ) -> None:
        active_key = (tenant_id, config_key)
        existing = self._active.pop(active_key, None)
        if existing is None:
            return
        self._audit.insert(
            0,
            ConfigAuditLogRecord(
                id=uuid4().hex,
                tenant_id=tenant_id,
                config_key=config_key,
                old_value=existing.config_value,
                new_value=None,
                actor=actor,
                set_at=datetime.now(UTC),
                expires_at=existing.expires_at,
            ),
        )

    async def list_active_overrides(
        self,
        tenant_id: str,
        *,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        effective_now = now or datetime.now(UTC)
        return {
            config_key: record.config_value
            for (record_tenant, config_key), record in self._active.items()
            if record_tenant == tenant_id
            and (record.expires_at is None or record.expires_at > effective_now)
        }

    async def audit_log(
        self,
        tenant_id: str,
        since: datetime | None = None,
    ) -> list[ConfigAuditLogRecord]:
        return [
            record
            for record in self._audit
            if record.tenant_id == tenant_id and (since is None or record.set_at >= since)
        ]


_DEFAULT_CONFIG_OVERRIDE_STORE = ConfigOverrideStore()


async def get_config_audit_log(
    tenant_id: str,
    since: datetime | None = None,
    *,
    store: ConfigOverrideStore | None = None,
) -> list[ConfigAuditLogRecord]:
    return await (store or _DEFAULT_CONFIG_OVERRIDE_STORE).audit_log(tenant_id, since)


_UUID_PATTERN = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)


def is_profile_uuid(value: str) -> bool:
    """Return True if value looks like a provider profile UUID.

    UUIDs are 36-char strings with dashes in the standard 8-4-4-4-12 format.
    Legacy provider strings like 'jina' or 'local' return False.
    """
    return bool(_UUID_PATTERN.match(value))


# Singleton instance
_settings: RAGConfig | None = None


@lru_cache
def get_settings() -> RAGConfig:
    """
    Get the singleton settings instance.

    Uses lru_cache to ensure only one instance is created.
    Call get_settings.cache_clear() to reload settings.
    """
    global _settings
    if _settings is None:
        _settings = RAGConfig()
    return _settings


def reset_settings() -> None:
    """Reset the settings singleton (useful for testing)."""
    global _settings
    _settings = None
    get_settings.cache_clear()


def should_verify_tls_for_url(url: str) -> bool:
    """Return False for local/loopback URLs where self-signed certs are common.

    Used by httpx and aiohttp clients as the ``verify`` parameter.
    """
    import urllib.parse

    host = urllib.parse.urlparse(url).hostname or ""
    return not (host in ("localhost", "127.0.0.1", "0.0.0.0", "::1") or host.endswith(".local"))


# Convenience alias
SETTINGS = get_settings()

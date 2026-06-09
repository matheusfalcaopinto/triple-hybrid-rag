"""
Triple-Hybrid-RAG Configuration

Pydantic-based settings with environment variable support.
All settings can be overridden via environment variables or .env file.
"""

import re
import warnings
from functools import lru_cache
from typing import Any

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic_settings.sources import TomlConfigSettingsSource

# Populated by provider modules for env-var-based availability checks.
CONFIG_ENV_FIELD_MAP: dict[str, str] = {}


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

    # ═══════════════════════════════════════════════════════════════════════════
    # DATABASE
    # ═══════════════════════════════════════════════════════════════════════════
    database_url: str = Field(
        default="postgresql://postgres:postgres@localhost:54332/rag_db",
        description="PostgreSQL connection URL",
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
        default="https://api.openai.com/v1",
        description="OpenAI API base URL",
    )
    openai_model: str = Field(default="gpt-5", description="Default OpenAI model")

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
        default="jina",
        description="Embedding provider: 'jina' (cloud), 'local' (Qwen3-VL), or a provider profile UUID (e.g. '550e8400-e29b-41d4-a716-446655440000')",
    )
    rag_rerank_provider: str = Field(
        default="jina",
        description="Reranker provider: 'jina' (cloud), 'local' (Qwen3-VL), or a provider profile UUID",
    )
    rag_observability_provider: str = Field(
        default="db_otel",
        description="Dashboard observability provider",
    )
    langfuse_host: str = Field(default="", description="Langfuse API host")
    langfuse_public_key: str = Field(default="", description="Langfuse public key")
    langfuse_secret_key: str = Field(default="", description="Langfuse secret key")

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
        default="http://127.0.0.1:1234/v1",
        description="Embedding API base URL",
    )
    rag_embed_model: str = Field(
        default="qwen3-vl-embedding-2b",
        description="Embedding model name",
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
        default="http://127.0.0.1:1234/v1",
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
        default="puppygraph",
        description="Default graph backend: 'puppygraph', 'neo4j', or 'sql_fallback'",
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

    # Retrieval channels
    rag_lexical_enabled: bool = Field(default=True, description="Enable lexical (BM25) search")
    rag_semantic_enabled: bool = Field(default=True, description="Enable semantic (vector) search")
    rag_graph_enabled: bool = Field(default=True, description="Enable graph (PuppyGraph) search")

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
    rag_ocr_enabled: bool = Field(default=True, description="Enable OCR for images")
    rag_deepseek_ocr_enabled: bool = Field(
        default=False,
        description="Use DeepSeek OCR instead of Qwen3-VL",
    )
    rag_multimodal_embedding_enabled: bool = Field(
        default=True,
        description="Enable direct image embeddings",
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
        description="Target parent chunk size in tokens",
    )
    rag_parent_chunk_max_tokens: int = Field(
        default=1000,
        description="Maximum parent chunk size in tokens",
    )
    rag_child_chunk_tokens: int = Field(
        default=200,
        description="Target child chunk size in tokens",
    )
    rag_chunk_overlap_tokens: int = Field(
        default=50,
        description="Overlap between chunks in tokens",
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
    rag_ner_model: str = Field(default="gpt-5", description="NER model")
    rag_ner_temperature: float = Field(default=0.0, description="NER temperature")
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

    @field_validator("rag_graph_backend")
    @classmethod
    def validate_graph_backend(cls, v: str) -> str:
        """Validate graph backend is one of the supported choices."""
        allowed = {"puppygraph", "neo4j", "sql_fallback"}
        normalized = v.lower()
        if normalized not in allowed:
            raise ValueError(f"rag_graph_backend must be one of {allowed}, got {v!r}")
        return normalized

    @model_validator(mode="before")
    @classmethod
    def _migrate_deprecated_fields(cls, data: Any) -> Any:
        """Map deprecated rag_image_ingestion_mode values to rag_ocr_mode."""
        if not isinstance(data, dict):
            return data
        legacy = data.pop("rag_image_ingestion_mode", None)
        if legacy is not None:
            mapping = {"direct": "direct", "ocr": "qwen", "auto": "auto", "off": "auto"}
            data["rag_ocr_mode"] = mapping.get(str(legacy).lower(), "auto")
        return data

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
        toml_path = settings_cls.model_config.get("toml_file")
        if toml_path:
            toml_settings = TomlConfigSettingsSource(settings_cls, toml_file=toml_path)
            return (
                init_settings,
                env_settings,
                toml_settings,
                dotenv_settings,
                file_secret_settings,
            )
        return (
            init_settings,
            env_settings,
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
        default=True,
        description="Enable HyDE for query transformation",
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
        default=True,
        description="Enable query expansion for improved recall",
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
        default=True,
        description="Enable multi-stage reranking pipeline",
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
        default=True,
        description="Enable diversity optimization",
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

    # GPU Telemetry
    rag_gpu_telemetry_enabled: bool = Field(
        default=False,
        description="Enable GPU telemetry SSE streaming (requires pynvml)",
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

    # Exa Search API
    exa_api_key: str = Field(
        default="",
        description="Exa Search API key (https://exa.ai)",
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
        description="Max bytes per chunk content returned by MCP tools",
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
        default="",
        description="Default LLM provider type for answer synthesis",
    )
    rag_answer_streaming_enabled: bool = Field(
        default=False,
        description="Enable SSE streaming for answer generation via /v1/query/stream",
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
        default=".md,.markdown,.txt",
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


def get_feature_flag_report(config: RAGConfig | None = None) -> dict[str, bool]:
    """Return a dict of all bool feature flags starting with ``rag_``.

    Introspects ``RAGConfig.model_fields``, filters for ``bool`` fields whose
    name starts with ``rag_``, and returns ``{field_name: current_value}``.
    """
    if config is None:
        config = get_settings()
    return {
        name: getattr(config, name)
        for name, field in RAGConfig.model_fields.items()
        if field.annotation is bool and name.startswith("rag_")
    }


def validate_runtime_config_overrides(
    overrides: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Validate runtime config overrides against known field names.

    Checks each override key against ``RAGConfig.model_fields`` and rejects
    unknown keys. Returns ``(valid_overrides, invalid_keys)``.
    """
    valid: dict[str, Any] = {}
    invalid: list[str] = []
    for key, value in overrides.items():
        if key in RAGConfig.model_fields:
            valid[key] = value
        else:
            invalid.append(key)
    return valid, invalid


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


# Convenience alias
SETTINGS = get_settings()


def should_verify_tls_for_url(url: str) -> bool:
    """Return False for local/loopback URLs where self-signed certs are common.

    Used by httpx and aiohttp clients as the ``verify`` parameter.
    """
    import urllib.parse

    host = urllib.parse.urlparse(url).hostname or ""
    return not (host in ("localhost", "127.0.0.1", "0.0.0.0", "::1") or host.endswith(".local"))


def normalize_local_llm_api_base(url: str) -> str:
    """Normalize a local LLM API base URL to always end with ``/v1``."""
    url_str = str(url).rstrip("/")
    if not url_str.endswith("/v1"):
        return f"{url_str}/v1"
    return url_str


def normalize_local_vrag_api_base(url: str) -> str:
    """Normalize a local VRAG API base URL to always end with ``/api``."""
    url_str = str(url).rstrip("/")
    if not url_str.endswith("/api"):
        return f"{url_str}/api"
    return url_str

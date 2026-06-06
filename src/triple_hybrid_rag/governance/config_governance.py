"""Config governance for Triple-Hybrid RAG.

Validates config coherence, detects risky configuration combinations,
and enforces best practices. Zero external dependencies — uses only
stdlib + project config types.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from triple_hybrid_rag.config import RAGConfig

IssueLevel = Literal["error", "warning", "info"]


@dataclass(frozen=True)
class ConfigIssue:
    """A single config governance finding."""

    level: IssueLevel
    field: str | None
    message: str


@dataclass
class ConfigGovernance:
    """Validate, assess risk, and suggest improvements for RAGConfig.

    Usage:
        governance = ConfigGovernance()
        issues = governance.validate(config)
        risky = governance.is_risky(config)
        tips = governance.suggest(config)
    """

    # ── Rules ──────────────────────────────────────────────────────────────

    def validate(self, config: RAGConfig) -> list[ConfigIssue]:
        """Run all governance checks and return detected issues."""
        issues: list[ConfigIssue] = []

        for rule in self._rules():
            issue = rule(config)
            if issue is not None:
                issues.append(issue)

        return issues

    def is_risky(self, config: RAGConfig) -> bool:
        """Return True if the config has any error-level issues."""
        return any(issue.level == "error" for issue in self.validate(config))

    def suggest(self, config: RAGConfig) -> list[str]:
        """Return actionable improvement suggestions (info-level only)."""
        return [
            issue.message
            for issue in self.validate(config)
            if issue.level == "info"
        ]

    # ------------------------------------------------------------------
    # Internal: rule implementations
    # ------------------------------------------------------------------

    @staticmethod
    def _rules() -> list[Callable[[RAGConfig], ConfigIssue | None]]:
        return [
            _check_master_switch_off,
            _check_all_channels_disabled,
            _check_graph_enabled_no_store,
            _check_rerank_disabled_with_retrieval,
            _check_multistage_without_rerank,
            _check_rerank_top_k_exceeds_semantic,
            _check_semantic_top_k_below_final,
            _check_hyde_query_expansion_synergy,
            _check_entity_extraction_no_model,
            _check_ocr_contradiction,
            _check_deepseek_ocr_no_endpoint,
            _check_matryoshka_dim_mismatch,
            _check_pipeline_queue_size,
            _check_metrics_port,
            _check_web_fetch_timeout,
            _check_batch_inference_threshold,
            _check_redis_cache_no_url,
            _check_jina_embed_no_key,
            _check_jina_rerank_no_key,
            _check_judge_no_model,
            _check_parent_child_token_order,
            _check_dims_store_positive,
            _check_safety_threshold_range,
        ]


# ── Individual rule functions ──────────────────────────────────────────


def _check_master_switch_off(config: RAGConfig) -> ConfigIssue | None:
    if not config.rag_enabled:
        return ConfigIssue(
            level="info",
            field="rag_enabled",
            message="Master switch rag_enabled=False — all RAG functionality is disabled. "
            "Set to True to enable the system.",
        )
    return None


def _check_all_channels_disabled(config: RAGConfig) -> ConfigIssue | None:
    if not config.rag_enabled:
        return None
    if not (config.rag_lexical_enabled or config.rag_semantic_enabled or config.rag_graph_enabled):
        return ConfigIssue(
            level="warning",
            field="rag_lexical_enabled",
            message="All retrieval channels disabled (lexical, semantic, graph) while "
            "rag_enabled=True. No search results will be produced. Enable at least "
            "one retrieval channel.",
        )
    return None


def _check_graph_enabled_no_store(config: RAGConfig) -> ConfigIssue | None:
    if config.rag_graph_enabled:
        url = config.puppygraph_bolt_url
        if not url or url == "bolt://localhost:7697":
            return ConfigIssue(
                level="warning",
                field="puppygraph_bolt_url",
                message="Graph search enabled (rag_graph_enabled=True) but "
                "puppygraph_bolt_url is the default value. Ensure PuppyGraph "
                "is running and reachable, or disable graph search.",
            )
    return None


def _check_rerank_disabled_with_retrieval(config: RAGConfig) -> ConfigIssue | None:
    if not config.rag_rerank_enabled and config.rag_enabled:
        if config.rag_semantic_enabled or config.rag_lexical_enabled:
            return ConfigIssue(
                level="warning",
                field="rag_rerank_enabled",
                message="Reranking disabled (rag_rerank_enabled=False) but retrieval "
                "channels are active. Reranking significantly improves result quality — "
                "consider enabling it.",
            )
    return None


def _check_multistage_without_rerank(config: RAGConfig) -> ConfigIssue | None:
    if config.rag_multistage_rerank_enabled and not config.rag_rerank_enabled:
        return ConfigIssue(
            level="error",
            field="rag_multistage_rerank_enabled",
            message="Multi-stage reranking enabled (rag_multistage_rerank_enabled=True) "
            "but rag_rerank_enabled=False. Multi-stage pipeline requires the base "
            "reranker to be enabled.",
        )
    return None


def _check_rerank_top_k_exceeds_semantic(config: RAGConfig) -> ConfigIssue | None:
    if config.rag_rerank_enabled and config.rag_semantic_enabled:
        if config.rag_rerank_top_k > config.rag_semantic_top_k:
            return ConfigIssue(
                level="warning",
                field="rag_rerank_top_k",
                message=f"rag_rerank_top_k ({config.rag_rerank_top_k}) exceeds "
                f"rag_semantic_top_k ({config.rag_semantic_top_k}). The reranker "
                "cannot receive more results than semantic retrieval produces.",
            )
    return None


def _check_semantic_top_k_below_final(config: RAGConfig) -> ConfigIssue | None:
    if config.rag_semantic_top_k < config.rag_final_top_k:
        return ConfigIssue(
            level="warning",
            field="rag_semantic_top_k",
            message=f"rag_semantic_top_k ({config.rag_semantic_top_k}) is less than "
            f"rag_final_top_k ({config.rag_final_top_k}). You may not get enough "
            "results to meet the final top-k target.",
        )
    return None


def _check_hyde_query_expansion_synergy(config: RAGConfig) -> ConfigIssue | None:
    if config.rag_query_expansion_enabled and not config.rag_hyde_enabled:
        return ConfigIssue(
            level="info",
            field="rag_hyde_enabled",
            message="Query expansion enabled (rag_query_expansion_enabled=True) but "
            "HyDE is disabled (rag_hyde_enabled=False). Enabling HyDE alongside "
            "query expansion improves recall through complementary strategies.",
        )
    return None


def _check_entity_extraction_no_model(config: RAGConfig) -> ConfigIssue | None:
    if config.rag_entity_extraction_enabled and not config.rag_ner_model:
        return ConfigIssue(
            level="warning",
            field="rag_ner_model",
            message="Entity extraction enabled (rag_entity_extraction_enabled=True) but "
            "rag_ner_model is empty. NER requires a valid model to extract entities.",
        )
    return None


def _check_ocr_contradiction(config: RAGConfig) -> ConfigIssue | None:
    if config.rag_ocr_enabled and config.rag_ocr_mode == "off":
        return ConfigIssue(
            level="warning",
            field="rag_ocr_mode",
            message="OCR enabled (rag_ocr_enabled=True) but rag_ocr_mode='off'. "
            "Set rag_ocr_mode to 'auto', 'qwen', or 'deepseek' for OCR to function.",
        )
    return None


def _check_deepseek_ocr_no_endpoint(config: RAGConfig) -> ConfigIssue | None:
    if config.rag_deepseek_ocr_enabled:
        url = config.rag_deepseek_ocr_api_base
        if not url or url == "http://127.0.0.1:8000/v1":
            return ConfigIssue(
                level="warning",
                field="rag_deepseek_ocr_api_base",
                message="DeepSeek OCR enabled (rag_deepseek_ocr_enabled=True) but "
                "rag_deepseek_ocr_api_base uses the default endpoint. Verify the "
                "DeepSeek OCR service is running at this URL, or set a custom endpoint.",
            )
    return None


def _check_matryoshka_dim_mismatch(config: RAGConfig) -> ConfigIssue | None:
    if config.rag_matryoshka_embeddings and config.rag_embed_dim_store > config.rag_embed_dim_model:
        return ConfigIssue(
            level="error",
            field="rag_embed_dim_store",
            message=f"Matryoshka truncation dimension (rag_embed_dim_store="
            f"{config.rag_embed_dim_store}) exceeds model dimension "
            f"(rag_embed_dim_model={config.rag_embed_dim_model}). "
            "Storage dimension must be ≤ model dimension.",
        )
    return None


def _check_pipeline_queue_size(config: RAGConfig) -> ConfigIssue | None:
    if config.rag_pipeline_enabled and config.rag_pipeline_queue_size < 1:
        return ConfigIssue(
            level="error",
            field="rag_pipeline_queue_size",
            message=f"Pipeline queue size ({config.rag_pipeline_queue_size}) must be ≥ 1.",
        )
    return None


def _check_metrics_port(config: RAGConfig) -> ConfigIssue | None:
    if config.rag_metrics_enabled and config.rag_metrics_port <= 0:
        return ConfigIssue(
            level="warning",
            field="rag_metrics_port",
            message=f"Metrics enabled but port ({config.rag_metrics_port}) is invalid. "
            "Set rag_metrics_port to a valid port number (e.g., 9190).",
        )
    return None


def _check_web_fetch_timeout(config: RAGConfig) -> ConfigIssue | None:
    if config.rag_web_fetch_enabled and config.rag_web_fetch_timeout_ms <= 0:
        return ConfigIssue(
            level="warning",
            field="rag_web_fetch_timeout_ms",
            message=f"Web fetch enabled but timeout ({config.rag_web_fetch_timeout_ms}ms) "
            "is zero or negative. Set a positive timeout value.",
        )
    return None


def _check_batch_inference_threshold(config: RAGConfig) -> ConfigIssue | None:
    if config.rag_batch_inference_enabled and config.rag_batch_inference_threshold < 1:
        return ConfigIssue(
            level="warning",
            field="rag_batch_inference_threshold",
            message=f"Batch inference threshold ({config.rag_batch_inference_threshold}) "
            "must be ≥ 1.",
        )
    return None


def _check_redis_cache_no_url(config: RAGConfig) -> ConfigIssue | None:
    if config.rag_embedding_cache_enabled and config.rag_embedding_cache_backend == "redis":
        url = config.rag_embedding_cache_redis_url
        if not url or "redis://" not in url:
            return ConfigIssue(
                level="warning",
                field="rag_embedding_cache_redis_url",
                message="Redis cache backend selected but rag_embedding_cache_redis_url "
                "is missing or invalid. Set a valid redis:// URL or switch to "
                "'memory' backend.",
            )
    return None


def _check_jina_embed_no_key(config: RAGConfig) -> ConfigIssue | None:
    if config.rag_embed_provider == "jina" and not config.jina_api_key:
        return ConfigIssue(
            level="warning",
            field="jina_api_key",
            message="Jina embed provider selected (rag_embed_provider='jina') but "
            "jina_api_key is empty. Embedding calls will fail without a valid API key.",
        )
    return None


def _check_jina_rerank_no_key(config: RAGConfig) -> ConfigIssue | None:
    if config.rag_rerank_provider == "jina" and not config.jina_api_key:
        return ConfigIssue(
            level="warning",
            field="jina_api_key",
            message="Jina rerank provider selected (rag_rerank_provider='jina') but "
            "jina_api_key is empty. Reranking calls will fail without a valid API key.",
        )
    return None


def _check_judge_no_model(config: RAGConfig) -> ConfigIssue | None:
    if config.rag_judge_enabled and not config.rag_judge_model:
        return ConfigIssue(
            level="warning",
            field="rag_judge_model",
            message="Judge evaluation enabled (rag_judge_enabled=True) but "
            "rag_judge_model is empty. Set a model for LLM-as-Judge to function.",
        )
    return None


def _check_parent_child_token_order(config: RAGConfig) -> ConfigIssue | None:
    if config.rag_parent_child_chunking:
        if config.rag_child_chunk_tokens >= config.rag_parent_chunk_tokens:
            return ConfigIssue(
                level="warning",
                field="rag_child_chunk_tokens",
                message=f"Child chunk size ({config.rag_child_chunk_tokens}) is ≥ parent "
                f"chunk size ({config.rag_parent_chunk_tokens}). For hierarchical "
                "chunking, child chunks should be smaller than parent chunks.",
            )
    return None


def _check_dims_store_positive(config: RAGConfig) -> ConfigIssue | None:
    if config.rag_embed_dim_store <= 0:
        return ConfigIssue(
            level="error",
            field="rag_embed_dim_store",
            message=f"Storage embedding dimension ({config.rag_embed_dim_store}) "
            "must be positive.",
        )
    return None


def _check_safety_threshold_range(config: RAGConfig) -> ConfigIssue | None:
    threshold = config.rag_safety_threshold
    if not (0.0 <= threshold <= 1.0):
        return ConfigIssue(
            level="error",
            field="rag_safety_threshold",
            message=f"Safety threshold ({threshold}) must be between 0.0 and 1.0.",
        )
    return None


__all__ = [
    "ConfigGovernance",
    "ConfigIssue",
    "IssueLevel",
]

"""Tests for config governance — validates RAGConfig coherence detection."""

from __future__ import annotations

from typing import Any

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.governance.config_governance import ConfigGovernance, ConfigIssue


# ── Helpers ────────────────────────────────────────────────────────────────


def _make_config(**overrides: Any) -> RAGConfig:
    """Create a RAGConfig with all feature flags enabled and overrides applied."""
    defaults: dict[str, Any] = {
        "rag_enabled": True,
        "rag_lexical_enabled": True,
        "rag_semantic_enabled": True,
        "rag_graph_enabled": True,
        "rag_rerank_enabled": True,
        "rag_multistage_rerank_enabled": True,
        "rag_hyde_enabled": True,
        "rag_query_expansion_enabled": True,
        "rag_entity_extraction_enabled": True,
        "rag_ner_model": "gpt-5",
        "rag_ocr_enabled": True,
        "rag_ocr_mode": "auto",
        "rag_deepseek_ocr_enabled": False,
        "rag_matryoshka_embeddings": True,
        "rag_embed_dim_model": 2048,
        "rag_embed_dim_store": 1024,
        "rag_pipeline_enabled": True,
        "rag_pipeline_queue_size": 10,
        "rag_metrics_enabled": False,
        "rag_web_fetch_enabled": False,
        "rag_batch_inference_enabled": False,
        "rag_embedding_cache_enabled": True,
        "rag_embedding_cache_backend": "memory",
        "rag_embed_provider": "jina",
        "rag_rerank_provider": "jina",
        "jina_api_key": "jina_test_key",
        "rag_judge_enabled": False,
        "rag_parent_child_chunking": True,
        "rag_child_chunk_tokens": 200,
        "rag_parent_chunk_tokens": 800,
        "rag_rerank_top_k": 20,
        "rag_semantic_top_k": 100,
        "rag_final_top_k": 5,
        "rag_safety_threshold": 0.6,
        "rag_metrics_port": 9190,
        "rag_web_fetch_timeout_ms": 30000,
        "rag_batch_inference_threshold": 10,
        "rag_embedding_cache_redis_url": "",
        "puppygraph_bolt_url": "bolt://puppygraph:7697",
        "rag_deepseek_ocr_api_base": "http://deepseek:8000/v1",
    }
    defaults.update(overrides)
    return RAGConfig(**defaults)


# ── Basic interface tests ──────────────────────────────────────────────────


def test_validate_returns_list() -> None:
    gov = ConfigGovernance()
    config = _make_config()
    issues = gov.validate(config)
    assert isinstance(issues, list)
    assert all(isinstance(i, ConfigIssue) for i in issues)


def test_validate_clean_config_no_issues() -> None:
    """A healthy config should produce zero issues."""
    gov = ConfigGovernance()
    config = _make_config()
    issues = gov.validate(config)
    # Filter out info-level synergy suggestions (those are expected)
    errors = [i for i in issues if i.level != "info"]
    assert len(errors) == 0, f"Unexpected issues: {errors}"


def test_is_risky_returns_false_on_clean_config() -> None:
    gov = ConfigGovernance()
    config = _make_config()
    assert gov.is_risky(config) is False


def test_is_risky_returns_true_on_error() -> None:
    gov = ConfigGovernance()
    config = _make_config(
        rag_rerank_enabled=False,
        rag_multistage_rerank_enabled=True,
    )
    assert gov.is_risky(config) is True


def test_suggest_returns_info_only() -> None:
    """suggest() should only return info-level messages."""
    gov = ConfigGovernance()
    config = _make_config(rag_query_expansion_enabled=True, rag_hyde_enabled=False)
    tips = gov.suggest(config)
    assert isinstance(tips, list)
    assert all(isinstance(t, str) for t in tips)


def test_config_governance_enabled_flag_exists() -> None:
    """The config flag for governance should be present."""
    config = _make_config()
    assert hasattr(config, "rag_config_governance_enabled")
    assert isinstance(config.rag_config_governance_enabled, bool)
    assert config.rag_config_governance_enabled is False


# ── Rule detection tests ───────────────────────────────────────────────────


class TestMasterSwitch:
    def test_detects_when_disabled(self) -> None:
        gov = ConfigGovernance()
        config = _make_config(rag_enabled=False)
        issues = gov.validate(config)
        match = [i for i in issues if i.field == "rag_enabled"]
        assert len(match) == 1
        assert match[0].level == "info"


class TestAllChannelsDisabled:
    def test_detects_when_all_channels_off(self) -> None:
        gov = ConfigGovernance()
        config = _make_config(
            rag_lexical_enabled=False,
            rag_semantic_enabled=False,
            rag_graph_enabled=False,
        )
        issues = gov.validate(config)
        match = [i for i in issues if "All retrieval channels disabled" in i.message]
        assert len(match) == 1
        assert match[0].level == "warning"

    def test_skips_when_master_off(self) -> None:
        gov = ConfigGovernance()
        config = _make_config(
            rag_enabled=False,
            rag_lexical_enabled=False,
            rag_semantic_enabled=False,
            rag_graph_enabled=False,
        )
        issues = gov.validate(config)
        match = [i for i in issues if "All retrieval channels disabled" in i.message]
        assert len(match) == 0


class TestGraphEnabledNoStore:
    def test_detects_default_url(self) -> None:
        gov = ConfigGovernance()
        config = _make_config(
            rag_graph_enabled=True,
            puppygraph_bolt_url="bolt://localhost:7697",
        )
        issues = gov.validate(config)
        match = [i for i in issues if i.field == "puppygraph_bolt_url"]
        assert len(match) == 1
        assert match[0].level == "warning"

    def test_skips_when_graph_disabled(self) -> None:
        gov = ConfigGovernance()
        config = _make_config(rag_graph_enabled=False)
        issues = gov.validate(config)
        match = [i for i in issues if i.field == "puppygraph_bolt_url"]
        assert len(match) == 0


class TestRerankDisabledWithRetrieval:
    def test_detects_when_rerank_off_and_retrieval_on(self) -> None:
        gov = ConfigGovernance()
        config = _make_config(
            rag_rerank_enabled=False,
            rag_semantic_enabled=True,
            rag_lexical_enabled=True,
        )
        issues = gov.validate(config)
        match = [i for i in issues if i.field == "rag_rerank_enabled"]
        assert len(match) == 1
        assert match[0].level == "warning"

    def test_skips_when_master_off(self) -> None:
        gov = ConfigGovernance()
        config = _make_config(
            rag_enabled=False,
            rag_rerank_enabled=False,
        )
        issues = gov.validate(config)
        match = [i for i in issues if i.field == "rag_rerank_enabled"]
        assert len(match) == 0


class TestMultistageWithoutRerank:
    def test_detects_as_error(self) -> None:
        gov = ConfigGovernance()
        config = _make_config(
            rag_rerank_enabled=False,
            rag_multistage_rerank_enabled=True,
        )
        issues = gov.validate(config)
        match = [i for i in issues if i.field == "rag_multistage_rerank_enabled"]
        assert len(match) == 1
        assert match[0].level == "error"


class TestRerankTopKExceedsSemantic:
    def test_detects_when_rerank_k_bigger(self) -> None:
        gov = ConfigGovernance()
        config = _make_config(rag_rerank_top_k=200, rag_semantic_top_k=100)
        issues = gov.validate(config)
        match = [i for i in issues if i.field == "rag_rerank_top_k"]
        assert len(match) == 1
        assert match[0].level == "warning"

    def test_skips_when_rerank_disabled(self) -> None:
        gov = ConfigGovernance()
        config = _make_config(
            rag_rerank_enabled=False,
            rag_rerank_top_k=200,
            rag_semantic_top_k=100,
        )
        issues = gov.validate(config)
        match = [i for i in issues if i.field == "rag_rerank_top_k"]
        assert len(match) == 0


class TestSemanticTopKBelowFinal:
    def test_detects_when_semantic_k_less_than_final(self) -> None:
        gov = ConfigGovernance()
        config = _make_config(rag_semantic_top_k=3, rag_final_top_k=5)
        issues = gov.validate(config)
        match = [i for i in issues if i.field == "rag_semantic_top_k"]
        assert len(match) == 1
        assert match[0].level == "warning"


class TestHydeQueryExpansionSynergy:
    def test_info_when_expansion_on_hyde_off(self) -> None:
        gov = ConfigGovernance()
        config = _make_config(
            rag_query_expansion_enabled=True,
            rag_hyde_enabled=False,
        )
        issues = gov.validate(config)
        match = [i for i in issues if i.field == "rag_hyde_enabled"]
        assert len(match) == 1
        assert match[0].level == "info"


class TestEntityExtractionNoModel:
    def test_detects_no_ner_model(self) -> None:
        gov = ConfigGovernance()
        config = _make_config(
            rag_entity_extraction_enabled=True,
            rag_ner_model="",
        )
        issues = gov.validate(config)
        match = [i for i in issues if i.field == "rag_ner_model"]
        assert len(match) == 1
        assert match[0].level == "warning"


class TestOCRContradiction:
    def test_detects_ocr_on_mode_off(self) -> None:
        gov = ConfigGovernance()
        config = _make_config(rag_ocr_enabled=True, rag_ocr_mode="off")
        issues = gov.validate(config)
        match = [i for i in issues if i.field == "rag_ocr_mode"]
        assert len(match) == 1
        assert match[0].level == "warning"


class TestDeepSeekOCRNoEndpoint:
    def test_detects_default_url(self) -> None:
        gov = ConfigGovernance()
        config = _make_config(
            rag_deepseek_ocr_enabled=True,
            rag_deepseek_ocr_api_base="http://127.0.0.1:8000/v1",
        )
        issues = gov.validate(config)
        match = [i for i in issues if i.field == "rag_deepseek_ocr_api_base"]
        assert len(match) == 1
        assert match[0].level == "warning"

    def test_skips_when_disabled(self) -> None:
        gov = ConfigGovernance()
        config = _make_config(rag_deepseek_ocr_enabled=False)
        issues = gov.validate(config)
        match = [i for i in issues if i.field == "rag_deepseek_ocr_api_base"]
        assert len(match) == 0


class TestMatryoshkaDimMismatch:
    def test_error_when_store_exceeds_model(self) -> None:
        gov = ConfigGovernance()
        config = _make_config(
            rag_matryoshka_embeddings=True,
            rag_embed_dim_model=1024,
            rag_embed_dim_store=2048,
        )
        issues = gov.validate(config)
        match = [i for i in issues if i.field == "rag_embed_dim_store"]
        assert len(match) == 1
        assert match[0].level == "error"

    def test_skips_when_dims_ok(self) -> None:
        gov = ConfigGovernance()
        config = _make_config(
            rag_matryoshka_embeddings=True,
            rag_embed_dim_model=2048,
            rag_embed_dim_store=1024,
        )
        issues = gov.validate(config)
        match = [i for i in issues if i.field == "rag_embed_dim_store"]
        assert len(match) == 0


class TestPipelineQueueSize:
    def test_error_when_queue_zero(self) -> None:
        gov = ConfigGovernance()
        config = _make_config(rag_pipeline_enabled=True, rag_pipeline_queue_size=0)
        issues = gov.validate(config)
        match = [i for i in issues if i.field == "rag_pipeline_queue_size"]
        assert len(match) == 1
        assert match[0].level == "error"


class TestMetricsPort:
    def test_warning_when_port_zero(self) -> None:
        gov = ConfigGovernance()
        config = _make_config(rag_metrics_enabled=True, rag_metrics_port=0)
        issues = gov.validate(config)
        match = [i for i in issues if i.field == "rag_metrics_port"]
        assert len(match) == 1
        assert match[0].level == "warning"

    def test_skips_when_metrics_disabled(self) -> None:
        gov = ConfigGovernance()
        config = _make_config(rag_metrics_enabled=False, rag_metrics_port=0)
        issues = gov.validate(config)
        match = [i for i in issues if i.field == "rag_metrics_port"]
        assert len(match) == 0


class TestWebFetchTimeout:
    def test_warning_when_timeout_zero(self) -> None:
        gov = ConfigGovernance()
        config = _make_config(rag_web_fetch_enabled=True, rag_web_fetch_timeout_ms=0)
        issues = gov.validate(config)
        match = [i for i in issues if i.field == "rag_web_fetch_timeout_ms"]
        assert len(match) == 1
        assert match[0].level == "warning"


class TestBatchInferenceThreshold:
    def test_warning_when_threshold_zero(self) -> None:
        gov = ConfigGovernance()
        config = _make_config(
            rag_batch_inference_enabled=True,
            rag_batch_inference_threshold=0,
        )
        issues = gov.validate(config)
        match = [i for i in issues if i.field == "rag_batch_inference_threshold"]
        assert len(match) == 1
        assert match[0].level == "warning"


class TestRedisCacheNoURL:
    def test_warning_when_redis_backend_no_url(self) -> None:
        gov = ConfigGovernance()
        config = _make_config(
            rag_embedding_cache_enabled=True,
            rag_embedding_cache_backend="redis",
            rag_embedding_cache_redis_url="",
        )
        issues = gov.validate(config)
        match = [i for i in issues if i.field == "rag_embedding_cache_redis_url"]
        assert len(match) == 1
        assert match[0].level == "warning"

    def test_skips_for_memory_backend(self) -> None:
        gov = ConfigGovernance()
        config = _make_config(
            rag_embedding_cache_enabled=True,
            rag_embedding_cache_backend="memory",
        )
        issues = gov.validate(config)
        match = [i for i in issues if i.field == "rag_embedding_cache_redis_url"]
        assert len(match) == 0


class TestJinaEmbedNoKey:
    def test_warning_when_jina_embed_no_key(self) -> None:
        gov = ConfigGovernance()
        config = _make_config(rag_embed_provider="jina", jina_api_key="")
        issues = gov.validate(config)
        match = [i for i in issues if "jina_api_key" in (i.field or "")]
        assert len(match) >= 1
        assert any(i.level == "warning" for i in match)


class TestJinaRerankNoKey:
    def test_warning_when_jina_rerank_no_key(self) -> None:
        gov = ConfigGovernance()
        config = _make_config(rag_rerank_provider="jina", jina_api_key="")
        issues = gov.validate(config)
        match = [i for i in issues if "jina_api_key" in (i.field or "")]
        assert len(match) >= 1
        assert any(i.level == "warning" for i in match)


class TestJudgeNoModel:
    def test_warning_when_judge_enabled_no_model(self) -> None:
        gov = ConfigGovernance()
        config = _make_config(rag_judge_enabled=True, rag_judge_model="")
        issues = gov.validate(config)
        match = [i for i in issues if i.field == "rag_judge_model"]
        assert len(match) == 1
        assert match[0].level == "warning"


class TestParentChildTokenOrder:
    def test_warning_when_child_larger_than_parent(self) -> None:
        gov = ConfigGovernance()
        config = _make_config(
            rag_parent_child_chunking=True,
            rag_child_chunk_tokens=900,
            rag_parent_chunk_tokens=800,
        )
        issues = gov.validate(config)
        match = [i for i in issues if i.field == "rag_child_chunk_tokens"]
        assert len(match) == 1
        assert match[0].level == "warning"

    def test_skips_when_chunking_disabled(self) -> None:
        gov = ConfigGovernance()
        config = _make_config(
            rag_parent_child_chunking=False,
            rag_child_chunk_tokens=900,
            rag_parent_chunk_tokens=800,
        )
        issues = gov.validate(config)
        match = [i for i in issues if i.field == "rag_child_chunk_tokens"]
        assert len(match) == 0


class TestDimsStorePositive:
    def test_error_when_dim_store_zero(self) -> None:
        gov = ConfigGovernance()
        config = _make_config(rag_embed_dim_store=0)
        issues = gov.validate(config)
        match = [i for i in issues if i.field == "rag_embed_dim_store"]
        assert len(match) == 1
        assert match[0].level == "error"


class TestSafetyThresholdRange:
    def test_error_when_out_of_range(self) -> None:
        gov = ConfigGovernance()
        config = _make_config(rag_safety_threshold=1.5)
        issues = gov.validate(config)
        match = [i for i in issues if i.field == "rag_safety_threshold"]
        assert len(match) == 1
        assert match[0].level == "error"

    def test_ok_when_in_range(self) -> None:
        gov = ConfigGovernance()
        config = _make_config(rag_safety_threshold=0.5)
        issues = gov.validate(config)
        match = [i for i in issues if i.field == "rag_safety_threshold"]
        assert len(match) == 0

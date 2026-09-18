"""Compatibility tests for legacy configuration migration shims."""

from __future__ import annotations

import warnings
from datetime import UTC, datetime, timedelta

import pytest

from triple_hybrid_rag.config import (
    LEGACY_CONFIG_KEY_MAP,
    ConfigOverrideStore,
    RAGConfig,
    get_config_audit_log,
    migrate_legacy_config_keys,
    normalize_local_llm_api_base,
    normalize_local_vrag_api_base,
    reset_settings,
    validate_runtime_config_overrides,
)


def test_legacy_config_keys_are_documented_and_redacted() -> None:
    migrated, migration_warnings = migrate_legacy_config_keys(
        {
            "RAG_DATABASE_URL": "postgresql://user:raw-secret@db.internal/rag",
            "RAG_EMBEDDING_MODEL": "legacy-embed",
        }
    )

    assert migrated == {
        "DATABASE_URL": "postgresql://user:raw-secret@db.internal/rag",
        "RAG_EMBED_MODEL": "legacy-embed",
    }
    assert LEGACY_CONFIG_KEY_MAP["RAG_DATABASE_URL"] == "DATABASE_URL"
    assert {warning.current_key for warning in migration_warnings} == {
        "DATABASE_URL",
        "RAG_EMBED_MODEL",
    }
    assert all("raw-secret" not in warning.message for warning in migration_warnings)
    assert all("postgresql" not in warning.message for warning in migration_warnings)
    assert all("legacy-embed" not in warning.message for warning in migration_warnings)
    assert all("redacted" in warning.message for warning in migration_warnings)


def test_current_config_key_takes_precedence_over_legacy_alias() -> None:
    migrated, migration_warnings = migrate_legacy_config_keys(
        {
            "RAG_EMBEDDING_MODEL": "legacy-embed",
            "RAG_EMBED_MODEL": "current-embed",
        }
    )

    assert migrated == {}
    assert migration_warnings == []


def test_rag_config_reads_legacy_environment_aliases(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_settings()
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("RAG_EMBED_MODEL", raising=False)
    monkeypatch.setenv("RAG_DATABASE_URL", "postgresql://user:secret-password@db.internal/rag")
    monkeypatch.setenv("RAG_EMBEDDING_MODEL", "legacy-embed")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        config = RAGConfig()

    messages = [str(item.message) for item in caught]
    assert config.database_url == "postgresql://user:secret-password@db.internal/rag"
    assert config.rag_embed_model == "legacy-embed"
    assert any(
        "RAG_DATABASE_URL is deprecated; use DATABASE_URL" in message for message in messages
    )
    assert any(
        "RAG_EMBEDDING_MODEL is deprecated; use RAG_EMBED_MODEL" in message for message in messages
    )
    assert all("secret-password" not in message for message in messages)


def test_rag_config_current_environment_overrides_legacy_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_settings()
    monkeypatch.setenv("RAG_EMBEDDING_MODEL", "legacy-embed")
    monkeypatch.setenv("RAG_EMBED_MODEL", "current-embed")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        config = RAGConfig()

    assert config.rag_embed_model == "current-embed"
    assert caught == []


def test_local_vrag_api_base_normalization_is_origin_safe() -> None:
    assert normalize_local_vrag_api_base("https://localhost:9443/") == "https://localhost:9443"
    assert normalize_local_vrag_api_base("https://localhost:9443/v1") == "https://localhost:9443"
    assert normalize_local_vrag_api_base("https://localhost:9443/api") == "https://localhost:9443"
    assert (
        normalize_local_vrag_api_base("https://localhost:9443/api/v1?token=raw#frag")
        == "https://localhost:9443"
    )
    assert (
        normalize_local_vrag_api_base("https://localhost:9443/custom/api?token=raw#frag")
        == "https://localhost:9443/custom/api"
    )


def test_local_vrag_api_base_normalization_rejects_relative_urls() -> None:
    with pytest.raises(ValueError, match="scheme and host"):
        normalize_local_vrag_api_base("/api/v1")


def test_local_llm_api_base_normalization_preserves_https_transport() -> None:
    assert (
        normalize_local_llm_api_base("https://localhost:8087?token=raw#fragment")
        == "https://localhost:8087/v1"
    )
    assert (
        normalize_local_llm_api_base("https://localhost:8087/custom/v1/")
        == "https://localhost:8087/custom/v1"
    )


def test_runtime_config_overrides_are_typed_and_structured() -> None:
    config = RAGConfig(rag_embed_provider="local_vrag")

    valid_updates, result = validate_runtime_config_overrides(
        config,
        {
            "RAG_EMBED_PROVIDER": "jina",
            "rag_embed_dim_store": "1536",
            "jina_api_key": "jina_super-secret-provider-token",
            "not_a_config_key": "ignored",
        },
    )

    assert valid_updates == {"rag_embed_provider": "jina", "rag_embed_dim_store": 1536}
    assert result.persisted is True
    assert result.updated_keys == ("rag_embed_dim_store", "rag_embed_provider")
    assert result.rejected_keys == ("jina_api_key", "not_a_config_key")
    assert result.errors["not_a_config_key"] == "Unknown configuration field"
    assert "Secret-like runtime overrides are rejected" in result.errors["jina_api_key"]
    assert ".env was not modified" in result.message


def test_rag_config_defaults_and_env_override_are_safe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_settings()
    for env_key in (
        "RAG_SEMANTIC_CHUNKING_ENABLED",
        "RAG_SEMANTIC_CHUNKING_EMBEDDING_BOUNDARY_ENABLED",
        "RAG_SEMANTIC_CHUNKING_STRATEGY",
        "RAG_ONTOLOGY_REVIEW_ENABLED",
        "RAG_ONTOLOGY_ALLOWED_ENTITY_TYPES",
        "RAG_ONTOLOGY_ALLOWED_RELATION_TYPES",
        "OPENAI_API_BASE",
        "OPENAI_BASE_URL",
        "OPENAI_MODEL",
        "LOCAL_VRAG_API_BASE",
        "LOCAL_VRAG_BASE_URL",
        "RAG_LOCAL_VRAG_API_BASE",
        "LOCAL_VRAG_LLM_MODEL",
        "RAG_EMBED_API_BASE",
        "RAG_RERANK_API_BASE",
        "RAG_LLM_PROVIDER",
        "RAG_ANSWER_TIMEOUT",
        "RAG_NER_TIMEOUT",
    ):
        monkeypatch.delenv(env_key, raising=False)

    config = RAGConfig(_env_file=None)
    assert config.rag_semantic_chunking_enabled is False
    assert config.rag_semantic_chunking_embedding_boundary_enabled is False
    assert config.rag_semantic_chunking_strategy == "boundary_planner"
    assert config.rag_ontology_review_enabled is True
    assert "MATERIAL" in config.rag_ontology_allowed_entity_types
    assert "SUPPLIES" in config.rag_ontology_allowed_relation_types
    assert config.openai_base_url == "https://localhost:8087/v1"
    assert config.local_vrag_api_base == "https://localhost:9443"
    assert config.rag_llm_provider == "local_vrag"
    assert config.openai_model == "Qwen3.5-4B-Q4_K_M.gguf"
    assert config.local_vrag_llm_model == "Qwen3.5-4B-Q4_K_M.gguf"
    assert config.rag_embed_api_base == "https://localhost:9443/v1"
    assert config.rag_rerank_api_base == "https://localhost:9443/v1"
    assert config.rag_answer_timeout == 5.0
    assert config.rag_ner_timeout == 120.0

    monkeypatch.setenv("RAG_SEMANTIC_CHUNKING_EMBEDDING_BOUNDARY_ENABLED", "true")
    reset_settings()
    config_with_env = RAGConfig()
    assert config_with_env.rag_semantic_chunking_embedding_boundary_enabled is True


@pytest.mark.asyncio
async def test_config_override_store_set_update_deduplicates_and_audits() -> None:
    store = ConfigOverrideStore()

    created = await store.set_override(
        tenant_id="default",
        config_key="rag_hyde_enabled",
        config_value=True,
        actor="admin",
    )
    updated = await store.set_override(
        tenant_id="default",
        config_key="rag_hyde_enabled",
        config_value=False,
        actor="operator",
    )

    active = await store.list_active_overrides("default")
    audit_log = await get_config_audit_log("default", store=store)
    since_update = await get_config_audit_log("default", updated.set_at, store=store)

    assert created.id == updated.id
    assert updated.previous_value is True
    assert active == {"rag_hyde_enabled": False}
    assert len(audit_log) == 2
    assert audit_log[0].old_value is True
    assert audit_log[0].new_value is False
    assert audit_log[0].actor == "operator"
    assert audit_log[1].old_value is None
    assert audit_log[1].new_value is True
    assert since_update == [audit_log[0]]


@pytest.mark.asyncio
async def test_config_override_store_filters_expired_overrides_without_losing_audit() -> None:
    store = ConfigOverrideStore()
    expires_at = datetime.now(UTC) + timedelta(minutes=5)

    await store.set_override(
        tenant_id="default",
        config_key="rag_query_expansion_enabled",
        config_value=True,
        actor="admin",
        expires_at=expires_at,
    )

    assert await store.list_active_overrides("default", now=datetime.now(UTC)) == {
        "rag_query_expansion_enabled": True
    }
    assert await store.list_active_overrides("default", now=expires_at + timedelta(seconds=1)) == {}
    audit_log = await get_config_audit_log("default", store=store)
    assert audit_log[0].expires_at == expires_at


@pytest.mark.asyncio
async def test_config_override_store_clear_records_audit_and_removes_active_value() -> None:
    store = ConfigOverrideStore()

    await store.set_override(
        tenant_id="default",
        config_key="rag_bm25_enabled",
        config_value=True,
        actor="admin",
    )
    await store.clear_override(
        tenant_id="default",
        config_key="rag_bm25_enabled",
        actor="operator",
    )

    assert await store.list_active_overrides("default") == {}
    audit_log = await get_config_audit_log("default", store=store)
    assert len(audit_log) == 2
    assert audit_log[0].old_value is True
    assert audit_log[0].new_value is None
    assert audit_log[0].actor == "operator"


@pytest.mark.asyncio
async def test_config_override_store_rejects_secret_like_persisted_overrides() -> None:
    store = ConfigOverrideStore()

    with pytest.raises(ValueError, match="Secret-like runtime overrides are rejected"):
        await store.set_override(
            tenant_id="default",
            config_key="openai_api_key",
            config_value="sk-plaintext-secret",
            actor="admin",
        )

    assert await store.list_active_overrides("default") == {}
    assert await get_config_audit_log("default", store=store) == []


@pytest.mark.parametrize(
    "labels",
    [
        ["http://evil"],
        ["<script>alert(1)</script>"],
        ["DROP_TABLE"],
        ["../etc/passwd"],
        ["sk-secret-token-123"],
        ["X" * 65],
    ],
)
def test_unsafe_ontology_labels_are_rejected(labels: list[str]) -> None:
    with pytest.raises(ValueError):
        RAGConfig(rag_ontology_allowed_entity_types=labels)


@pytest.mark.parametrize(
    ("overrides", "expected_message"),
    [
        ({"rag_parent_chunk_tokens": 40}, "rag_parent_chunk_tokens"),
        ({"rag_child_chunk_tokens": 1500}, "rag_child_chunk_tokens"),
    ],
)
def test_semantic_chunk_token_bounds_reject_invalid_overrides(
    overrides: dict[str, int], expected_message: str
) -> None:
    with pytest.raises(ValueError, match=expected_message):
        RAGConfig(**overrides)

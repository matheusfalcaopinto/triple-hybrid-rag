from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from triple_hybrid_rag.config import (
    ConfigOverrideStore,
    RAGConfig,
    get_config_audit_log,
    validate_runtime_config_overrides,
)


@pytest.mark.asyncio
async def test_config_override_store_deduplicates_active_override_and_audits_changes() -> None:
    store = ConfigOverrideStore()

    first = await store.set_override(
        tenant_id="default",
        config_key="rag_hyde_enabled",
        config_value=True,
        actor="admin",
    )
    second = await store.set_override(
        tenant_id="default",
        config_key="rag_hyde_enabled",
        config_value=False,
        actor="operator",
    )

    active = await store.list_active_overrides("default")
    audit = await get_config_audit_log("default", store=store)

    assert first.id == second.id
    assert active == {"rag_hyde_enabled": False}
    assert len(audit) == 2
    assert audit[0].config_key == "rag_hyde_enabled"
    assert audit[0].old_value is True
    assert audit[0].new_value is False
    assert audit[0].actor == "operator"
    assert audit[1].old_value is None
    assert audit[1].new_value is True
    assert audit[1].actor == "admin"


@pytest.mark.asyncio
async def test_config_override_store_filters_expired_overrides_but_keeps_audit() -> None:
    store = ConfigOverrideStore()
    expires_at = datetime.now(UTC) + timedelta(minutes=5)

    await store.set_override(
        tenant_id="default",
        config_key="rag_query_expansion_enabled",
        config_value=True,
        actor="admin",
        expires_at=expires_at,
    )

    active_before_expiry = await store.list_active_overrides("default", now=datetime.now(UTC))
    active_after_expiry = await store.list_active_overrides(
        "default",
        now=expires_at + timedelta(seconds=1),
    )
    audit = await get_config_audit_log("default", store=store)

    assert active_before_expiry == {"rag_query_expansion_enabled": True}
    assert active_after_expiry == {}
    assert audit[0].expires_at == expires_at


@pytest.mark.asyncio
async def test_config_override_store_rejects_secret_keys_before_persistence() -> None:
    store = ConfigOverrideStore()

    with pytest.raises(ValueError, match="Secret-like runtime overrides are rejected"):
        await store.set_override(
            tenant_id="default",
            config_key="jina_api_key",
            config_value="jina_plaintext_secret",
            actor="admin",
        )

    assert await store.list_active_overrides("default") == {}
    assert await get_config_audit_log("default", store=store) == []


def test_runtime_override_validation_rejects_security_critical_plaintext_secret() -> None:
    valid_updates, result = validate_runtime_config_overrides(
        RAGConfig(),
        {"OPENAI_API_KEY": "sk-plaintext-secret"},
    )

    assert valid_updates == {}
    assert result.persisted is False
    assert result.rejected_keys == ("OPENAI_API_KEY",)
    assert "Secret-like runtime overrides are rejected" in result.errors["OPENAI_API_KEY"]


def test_runtime_config_schema_exposes_override_and_audit_contracts() -> None:
    schema = (Path(__file__).resolve().parents[1] / "database" / "schema.sql").read_text(
        encoding="utf-8"
    )

    assert "CREATE TABLE IF NOT EXISTS runtime_config_overrides" in schema
    assert "CREATE TABLE IF NOT EXISTS config_audit_log" in schema
    for column in (
        "id TEXT PRIMARY KEY",
        "tenant_id TEXT NOT NULL",
        "config_key TEXT NOT NULL",
        "config_value JSONB NOT NULL",
        "set_by TEXT NOT NULL",
        "set_at TIMESTAMPTZ",
        "expires_at TIMESTAMPTZ",
        "previous_value JSONB",
    ):
        assert column in schema
    assert "runtime_config_overrides_active_key_uq" in schema
    assert "old_value JSONB" in schema
    assert "new_value JSONB" in schema

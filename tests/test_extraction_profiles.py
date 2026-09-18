from __future__ import annotations

import json
from collections.abc import Sequence
from contextlib import asynccontextmanager
from typing import Any, cast
from uuid import UUID, uuid4

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.extraction_profiles import (
    ExtractionProfileError,
    check_extraction_readiness,
    extraction_profile_fingerprint,
    resolve_extraction_profile,
)
from triple_hybrid_rag.ingestion.config_snapshot import (
    ingestion_config_snapshot,
    restore_ingestion_config,
)


class _Tx:
    async def __aenter__(self) -> _Tx:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class _ProfileConn:
    def __init__(self, row: dict[str, Any]) -> None:
        self.row = dict(row)
        self.updated_payloads: list[dict[str, Any]] = []
        self.executed: list[tuple[str, tuple[Any, ...]]] = []

    def transaction(self) -> _Tx:
        return _Tx()

    async def execute(self, sql: str, *args: Any) -> str:
        self.executed.append((sql, args))
        if "UPDATE rag_llm_provider_profiles" in sql:
            payload = json.loads(str(args[2]))
            self.updated_payloads.append(payload)
            self.row["readiness_payload"] = payload
        return "OK"

    async def fetchval(self, sql: str, *args: Any) -> bool:
        if "FROM pg_roles" in sql:
            return False
        raise AssertionError(f"unexpected fetchval: {sql}")

    async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any] | None:
        if "rag_llm_provider_profiles" not in sql:
            raise AssertionError(f"unexpected fetchrow: {sql}")
        tenant_id = str(args[0])
        profile_id = str(args[1])
        if tenant_id != str(self.row["tenant_id"]) or profile_id != str(self.row["id"]):
            return None
        return dict(self.row)


class _ProfilePool:
    def __init__(self, conn: _ProfileConn) -> None:
        self.conn = conn

    @asynccontextmanager
    async def acquire(self, **_kwargs: Any):
        yield self.conn


class _StructuredProvider:
    def __init__(self, payloads: list[Any]) -> None:
        self.payloads = list(payloads)
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    async def generate_json_schema(
        self,
        prompt: str,
        schema: dict[str, Any],
        *,
        tenant_id: str,
        context: Sequence[str],
        max_output_tokens: int,
    ) -> Any:
        self.calls.append(
            {
                "prompt": prompt,
                "schema": schema,
                "tenant_id": tenant_id,
                "context": context,
                "max_output_tokens": max_output_tokens,
            }
        )
        if not self.payloads:
            raise AssertionError("provider called more times than expected")
        payload = self.payloads.pop(0)
        if callable(payload):
            return payload(context)
        return payload

    async def close(self) -> None:
        self.closed = True


def _config(**values: Any) -> RAGConfig:
    return cast(RAGConfig, cast(Any, RAGConfig)(_env_file=None, rag_config_toml_path="", **values))


def _profile_row(*, tenant_id: str = "tenant-a", profile_id: UUID | None = None) -> dict[str, Any]:
    return {
        "id": profile_id or uuid4(),
        "tenant_id": tenant_id,
        "provider_kind": "llm",
        "provider_type": "openai_compatible",
        "provider_name": "ai-local",
        "base_url": "http://127.0.0.1:8087/v1",
        "model": "chat_gguf_qwen3",
        "has_api_key": False,
        "secret_ciphertext": None,
        "secret_updated_at": None,
        "config": {"model_revision": "qwen3-rev-a"},
        "readiness_payload": {},
    }


def _positive_payload(context: Sequence[str]) -> dict[str, Any]:
    provenance = json.loads(context[1])
    source_id = str(provenance["source_ids"][0])
    return {
        "entities": [
            {
                "source_id": source_id,
                "name": "Orion Labs",
                "canonical_name": "orion labs",
                "entity_type": "ORGANIZATION",
                "mention_text": "Orion Labs",
                "confidence": 0.91,
            }
        ],
        "relations": [
            {
                "source_id": source_id,
                "subject": "Orion Labs",
                "object": "Recife",
                "relation_type": "HEADQUARTERED_IN",
                "confidence": 0.87,
                "evidence": "Orion Labs is headquartered in Recife.",
            }
        ],
    }


def _negative_empty_payload(_context: Sequence[str]) -> dict[str, Any]:
    return {"entities": [], "relations": []}


@pytest.mark.asyncio
async def test_resolve_extraction_profile_is_tenant_bound_and_does_not_activate_extraction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = _profile_row()
    conn = _ProfileConn(profile)
    provider = _StructuredProvider([])
    factory_calls: list[dict[str, Any]] = []

    def fake_factory(**kwargs: Any) -> _StructuredProvider:
        factory_calls.append(kwargs)
        return provider

    monkeypatch.setattr("triple_hybrid_rag.providers.create_llm_provider_for_profile", fake_factory)
    config = _config(
        rag_entity_extraction_enabled=False,
        rag_entity_extraction_profile_id=profile["id"],
    )

    effective, resolved_provider, info = await resolve_extraction_profile(
        config, _ProfilePool(conn), "tenant-a", require_ready=False
    )

    assert resolved_provider is provider
    assert info["profile_id"] == str(profile["id"])
    assert effective.rag_ner_model == "chat_gguf_qwen3"
    assert effective.rag_entity_extraction_enabled is False
    assert config.rag_entity_extraction_enabled is False
    assert factory_calls[0]["tenant_id"] == "tenant-a"
    assert factory_calls[0]["context_id"] == f"extraction:{profile['id']}"

    with pytest.raises(ExtractionProfileError, match="extraction_profile_not_found_for_tenant"):
        await resolve_extraction_profile(
            config, _ProfilePool(conn), "tenant-b", require_ready=False
        )


@pytest.mark.asyncio
async def test_resolve_extraction_profile_rejects_stale_expected_fingerprint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = _profile_row()
    conn = _ProfileConn(profile)
    monkeypatch.setattr(
        "triple_hybrid_rag.providers.create_llm_provider_for_profile",
        lambda **_kwargs: _StructuredProvider([]),
    )
    config = _config(
        rag_entity_extraction_profile_id=profile["id"],
        rag_entity_extraction_expected_fingerprint="stale-fingerprint",
    )

    with pytest.raises(ExtractionProfileError, match="extraction_profile_changed_since_acceptance"):
        await resolve_extraction_profile(
            config, _ProfilePool(conn), "tenant-a", require_ready=False
        )


@pytest.mark.asyncio
async def test_check_extraction_readiness_persists_positive_and_empty_contracts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = _profile_row()
    conn = _ProfileConn(profile)
    provider = _StructuredProvider([_positive_payload, _negative_empty_payload])
    monkeypatch.setattr(
        "triple_hybrid_rag.providers.create_llm_provider_for_profile",
        lambda **_kwargs: provider,
    )
    config = _config(rag_entity_extraction_profile_id=profile["id"])
    expected_fingerprint = extraction_profile_fingerprint(profile, config)

    proof = await check_extraction_readiness(config, _ProfilePool(conn), "tenant-a")

    assert proof["status"] == "ready"
    assert proof["fingerprint"] == expected_fingerprint
    assert proof["positive_contract"] is True
    assert proof["negative_contract"] is True
    assert proof["source_identity_preserved"] is True
    assert conn.updated_payloads[-1]["entity_extraction"]["fingerprint"] == expected_fingerprint
    assert provider.closed is True
    assert [call["tenant_id"] for call in provider.calls] == ["tenant-a", "tenant-a"]
    assert config.rag_entity_extraction_enabled is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("payload", "reason"),
    [
        (_negative_empty_payload, "extraction_positive_contract_failed"),
        ("not json", "extraction_positive_contract_failed"),
    ],
)
async def test_check_extraction_readiness_records_contract_failures_with_fakes(
    monkeypatch: pytest.MonkeyPatch,
    payload: Any,
    reason: str,
) -> None:
    profile = _profile_row()
    conn = _ProfileConn(profile)
    provider = _StructuredProvider([payload])
    monkeypatch.setattr(
        "triple_hybrid_rag.providers.create_llm_provider_for_profile",
        lambda **_kwargs: provider,
    )
    config = _config(rag_entity_extraction_profile_id=profile["id"])

    proof = await check_extraction_readiness(config, _ProfilePool(conn), "tenant-a")

    assert proof["status"] == "not_ready"
    assert proof["reason"] == reason
    assert conn.updated_payloads[-1]["entity_extraction"]["status"] == "not_ready"
    assert provider.closed is True


def test_ingestion_config_snapshot_strips_secrets_and_restores_non_secret_values() -> None:
    config = _config(
        openai_api_key="secret-openai",
        database_url="postgresql://user:secret@localhost/db",
        rag_embed_api_key="secret-embed",
        rag_ner_model="chat_gguf_qwen3",
        rag_entity_extraction_profile_id=uuid4(),
    )

    snapshot = ingestion_config_snapshot(config)
    encoded = json.dumps(snapshot, sort_keys=True)

    assert "secret-openai" not in encoded
    assert "secret-embed" not in encoded
    assert "postgresql://user:secret@localhost/db" not in encoded
    assert "openai_api_key" not in snapshot["values"]
    assert "database_url" not in snapshot["values"]
    restored = restore_ingestion_config(_config(rag_ner_model="other-model"), snapshot)
    assert restored.rag_ner_model == "chat_gguf_qwen3"
    assert restored.rag_entity_extraction_profile_id == config.rag_entity_extraction_profile_id

    broken = dict(snapshot)
    broken["fingerprint"] = "wrong"
    with pytest.raises(ValueError, match="ingestion_config_snapshot_checksum_mismatch"):
        restore_ingestion_config(_config(), broken)

"""Explicit tenant profile binding and inference proof for entity extraction.

This binding never activates an answer-generation profile. Proof is invalidated
by a change to the profile, model revision or extraction contract/configuration.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.provider_secrets import decrypt_secret
from triple_hybrid_rag.tenant import TenantScopedPool, assert_tenant_scope


class ExtractionProfileError(ValueError):
    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


def _object(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        value = json.loads(value)
    return dict(value) if isinstance(value, Mapping) else {}


def extraction_profile_fingerprint(profile: Mapping[str, Any], config: RAGConfig) -> str:
    from triple_hybrid_rag.core.entity_extractor import EXTRACTOR_VERSION

    values = {
        key: profile.get(key)
        for key in (
            "id",
            "tenant_id",
            "provider_kind",
            "provider_type",
            "provider_name",
            "base_url",
            "model",
            "secret_updated_at",
        )
    }
    values["profile_config"] = _object(profile.get("config"))
    values["extractor_version"] = EXTRACTOR_VERSION
    values["extraction_config"] = {
        key: value
        for key, value in config.model_dump(mode="json").items()
        if (key.startswith(("rag_ner_", "rag_ontology_")) and key != "rag_ner_model")
        or key in {"rag_entity_types", "rag_relation_types", "rag_entity_extraction_max_chunks"}
    }
    return hashlib.sha256(json.dumps(values, sort_keys=True, default=str).encode()).hexdigest()


async def load_extraction_profile(
    pool: Any, tenant_id: str, profile_id: UUID | str
) -> dict[str, Any]:
    tenant_id = assert_tenant_scope(tenant_id)
    if pool is None:
        raise ExtractionProfileError("extraction_profile_store_unavailable")
    scoped = (
        pool.for_tenant(tenant_id)
        if isinstance(pool, TenantScopedPool)
        else TenantScopedPool(pool, tenant_id)
    )
    async with scoped.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT * FROM rag_llm_provider_profiles WHERE tenant_id=$1 AND id=$2 "
            "AND deleted_at IS NULL AND provider_kind='llm'",
            tenant_id,
            UUID(str(profile_id)),
        )
    if row is None or str(row["tenant_id"]) != tenant_id:
        raise ExtractionProfileError("extraction_profile_not_found_for_tenant")
    profile = dict(row)
    if not profile.get("model") or not profile.get("base_url"):
        raise ExtractionProfileError("extraction_profile_model_and_endpoint_required")
    return profile


async def resolve_extraction_profile(
    config: RAGConfig,
    pool: Any,
    tenant_id: str,
    *,
    require_ready: bool = True,
) -> tuple[RAGConfig, Any | None, dict[str, Any]]:
    profile_id = config.rag_entity_extraction_profile_id
    if profile_id is None:
        return config, None, {}
    profile = await load_extraction_profile(pool, tenant_id, profile_id)
    fingerprint = extraction_profile_fingerprint(profile, config)
    expected = config.rag_entity_extraction_expected_fingerprint
    if expected and expected != fingerprint:
        raise ExtractionProfileError("extraction_profile_changed_since_acceptance")
    proof = _object(_object(profile.get("readiness_payload")).get("entity_extraction"))
    if require_ready and (
        proof.get("status") != "ready" or proof.get("fingerprint") != fingerprint
    ):
        raise ExtractionProfileError("extraction_readiness_required")
    api_key = None
    if profile.get("has_api_key"):
        ciphertext = profile.get("secret_ciphertext")
        if not ciphertext:
            raise ExtractionProfileError("extraction_profile_secret_unavailable")
        api_key = decrypt_secret(str(ciphertext), config)
    from triple_hybrid_rag.providers import create_llm_provider_for_profile

    profile_config = _object(profile.get("config"))
    effective = config.model_copy(
        update={
            "rag_ner_model": str(profile["model"]),
            "rag_entity_extraction_allow_fallback": False,
            "rag_answer_timeout": config.rag_ner_timeout,
            "rag_runtime_provider_timeout_ms": int(config.rag_ner_timeout * 1000),
        }
    )
    provider = create_llm_provider_for_profile(
        provider_type=str(profile.get("provider_type") or "openai_compatible"),
        provider_name=str(profile.get("provider_name") or profile.get("provider_type") or "openai"),
        model=str(profile["model"]),
        base_url=str(profile["base_url"]),
        api_key=api_key,
        config=effective,
        tenant_id=tenant_id,
        context_id=f"extraction:{profile_id}",
        profile_config={
            **profile_config,
            "temperature": config.rag_ner_temperature,
            "timeout": config.rag_ner_timeout,
        },
    )
    if not callable(getattr(provider, "generate_json_schema", None)):
        raise ExtractionProfileError("extraction_structured_output_unavailable")
    return (
        effective,
        provider,
        {
            "profile_id": str(profile_id),
            "model": profile["model"],
            "model_revision": profile_config.get("model_revision", ""),
            "base_url": profile["base_url"],
            "fingerprint": fingerprint,
            "readiness": proof,
        },
    )


async def check_extraction_readiness(
    config: RAGConfig, pool: Any, tenant_id: str
) -> dict[str, Any]:
    from triple_hybrid_rag.core.entity_extractor import EXTRACTOR_VERSION, EntityRelationExtractor
    from triple_hybrid_rag.types import ChildChunk

    effective, provider, info = await resolve_extraction_profile(
        config, pool, tenant_id, require_ready=False
    )
    if provider is None:
        raise ExtractionProfileError("extraction_profile_required")
    extractor = EntityRelationExtractor(
        config=effective.model_copy(update={"rag_entity_extraction_enabled": True}),
        llm_provider=provider,
        model_revision=info["model_revision"],
    )
    source_id = UUID("11111111-1111-4111-8111-111111111111")
    chunk = ChildChunk(
        id=source_id,
        occurrence_id=source_id,
        tenant_id=tenant_id,
        text="Orion Labs is headquartered in Recife.",
    )
    proof: dict[str, Any] = {
        "purpose": "entity_extraction",
        "fingerprint": info["fingerprint"],
        "model": info["model"],
        "model_revision": info["model_revision"],
        "extractor_version": EXTRACTOR_VERSION,
        "checked_at": datetime.now(UTC).isoformat(),
        "status": "not_ready",
    }
    try:
        positive = await extractor.extract([chunk])
        if positive.status == "failed" or not positive.entities or not positive.relations:
            raise ExtractionProfileError("extraction_positive_contract_failed")
        if any(
            str(getattr(item, "chunk_id", "")) != str(source_id)
            for item in [*positive.entities, *positive.relations]
        ):
            raise ExtractionProfileError("extraction_source_identity_not_preserved")
        negative = await extractor.extract(
            [
                ChildChunk(
                    id=source_id,
                    occurrence_id=source_id,
                    tenant_id=tenant_id,
                    text="There are no named entities or factual relationships in this text.",
                )
            ]
        )
        if negative.status == "failed" or not negative.is_empty:
            raise ExtractionProfileError("extraction_negative_contract_failed")
        proof.update(
            status="ready",
            positive_contract=True,
            negative_contract=True,
            source_identity_preserved=True,
        )
    except Exception as exc:
        proof["reason"] = (
            exc.reason if isinstance(exc, ExtractionProfileError) else "extraction_inference_failed"
        )
        proof["error_type"] = type(exc).__name__
    finally:
        close = getattr(provider, "close", None)
        if close is not None:
            await close()
    scoped = (
        pool.for_tenant(tenant_id)
        if isinstance(pool, TenantScopedPool)
        else TenantScopedPool(pool, tenant_id)
    )
    async with scoped.acquire() as conn:
        async with conn.transaction():
            current = await conn.fetchrow(
                "SELECT * FROM rag_llm_provider_profiles WHERE tenant_id=$1 AND id=$2 "
                "AND deleted_at IS NULL FOR UPDATE",
                tenant_id,
                config.rag_entity_extraction_profile_id,
            )
            if (
                current is None
                or extraction_profile_fingerprint(dict(current), config) != info["fingerprint"]
            ):
                raise ExtractionProfileError("extraction_profile_changed_during_readiness")
            payload = _object(current["readiness_payload"])
            payload["entity_extraction"] = proof
            await conn.execute(
                "UPDATE rag_llm_provider_profiles SET readiness_payload=$3::jsonb "
                "WHERE tenant_id=$1 AND id=$2",
                tenant_id,
                config.rag_entity_extraction_profile_id,
                json.dumps(payload),
            )
    return proof

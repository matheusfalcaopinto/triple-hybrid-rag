"""Tenant-scoped dashboard provider factory resolution.

This module is intentionally independent from ``dashboard.backend.main`` so agent,
workforce, adversarial, and loop runtimes can share the same active-profile
binding without importing the FastAPI app module.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from fastapi import HTTPException

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.provider_secrets import ProviderSecretUnavailableError, decrypt_secret
from triple_hybrid_rag.providers import config_with_profile_overrides

ProviderFactory = Callable[..., object]

_SECRET_CONFIG_MARKERS = (
    "api_key",
    "apikey",
    "authorization",
    "bearer",
    "password",
    "secret",
    "token",
)
_READINESS_FRESH_SECONDS = 900


def validated_config_with_fields_set(
    values: Mapping[str, Any],
    fields_set: set[str],
    *,
    normalize_local_vrag_query_planner: bool = True,
) -> RAGConfig:
    """Validate RAGConfig values while preserving explicit effective fields."""

    effective_values = dict(values)
    effective_fields_set = set(fields_set)
    if (
        normalize_local_vrag_query_planner
        and str(effective_values.get("rag_llm_provider") or "").strip().lower() == "local_vrag"
        and "rag_query_planner_model" not in effective_fields_set
    ):
        effective_values["rag_query_planner_model"] = effective_values.get(
            "local_vrag_llm_model", effective_values.get("rag_query_planner_model")
        )
    validated = RAGConfig.model_validate(effective_values)
    return RAGConfig.model_construct(
        _fields_set=effective_fields_set, **validated.model_dump(mode="python")
    )


def _row_get(row: Any, key: str, default: Any = None) -> Any:
    if isinstance(row, Mapping):
        return row.get(key, default)
    try:
        return row[key]
    except (KeyError, TypeError, IndexError):
        return getattr(row, key, default)


def _llm_profile_factory_name(provider_type: Any, provider_name: Any) -> str:
    for candidate in (provider_name, provider_type):
        normalized = str(candidate or "").strip().lower().replace("-", "_")
        if normalized in {"openai", "local_vrag", "ollama", "anthropic", "fake"}:
            return normalized
        if normalized == "openai_compatible":
            return "openai"
    return str(provider_name or provider_type or "").strip().lower().replace("-", "_")


def _profile_is_fresh(profile: Mapping[str, Any]) -> bool:
    checked_at = profile.get("readiness_checked_at")
    if profile.get("readiness_status") != "ready" or checked_at is None:
        return False
    if profile.get("provider_kind", "llm") == "llm":
        payload = profile.get("readiness_payload")
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except json.JSONDecodeError:
                return False
        details = payload.get("details") if isinstance(payload, Mapping) else None
        probe = details.get("contract_probe") if isinstance(details, Mapping) else None
        if not isinstance(probe, Mapping) or probe.get("ready") is not True:
            return False
    if isinstance(checked_at, str):
        try:
            checked_at = datetime.fromisoformat(checked_at.replace("Z", "+00:00"))
        except ValueError:
            return False
    if not isinstance(checked_at, datetime):
        return False
    if checked_at.tzinfo is None:
        checked_at = checked_at.replace(tzinfo=UTC)
    age_seconds = (datetime.now(UTC) - checked_at).total_seconds()
    return 0 <= age_seconds <= _READINESS_FRESH_SECONDS


def _strip_profile_config_secrets(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            value = {}
    if not isinstance(value, Mapping):
        return {}
    result: dict[str, Any] = {}
    for key, item in value.items():
        normalized = str(key).lower()
        if any(marker in normalized for marker in _SECRET_CONFIG_MARKERS):
            continue
        if isinstance(item, Mapping):
            result[str(key)] = _strip_profile_config_secrets(item)
        else:
            result[str(key)] = item
    return result


async def load_active_provider_profiles(
    pool: Any | None,
    tenant_id: str,
    provider_kinds: Sequence[str] = ("embedding", "reranker", "llm"),
) -> dict[str, dict[str, Any]]:
    """Return active tenant provider profiles by kind with DB errors failing closed."""

    if pool is None or not hasattr(pool, "acquire"):
        return {}
    kinds = tuple(str(kind) for kind in provider_kinds if str(kind).strip())
    if not kinds:
        return {}
    try:
        async with pool.acquire() as conn:
            fetch = getattr(conn, "fetch", None)
            if callable(fetch):
                rows = await fetch(
                    """
                    SELECT * FROM rag_llm_provider_profiles
                    WHERE tenant_id = $1 AND deleted_at IS NULL AND is_active = TRUE
                      AND provider_kind = ANY($2::text[])
                    ORDER BY provider_kind ASC, updated_at DESC, created_at DESC
                    """,
                    tenant_id,
                    list(kinds),
                )
            else:
                rows = []
                for kind in kinds:
                    row = await conn.fetchrow(
                        """
                        SELECT * FROM rag_llm_provider_profiles
                        WHERE tenant_id = $1 AND deleted_at IS NULL AND is_active = TRUE
                          AND provider_kind = $2
                        ORDER BY updated_at DESC, created_at DESC
                        LIMIT 1
                        """,
                        tenant_id,
                        kind,
                    )
                    if row is not None:
                        rows.append(row)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail={"reason": "provider_profiles_unavailable"},
        ) from exc
    profiles: dict[str, dict[str, Any]] = {}
    for row in rows:
        profile = dict(row)
        kind = str(_row_get(profile, "provider_kind", "") or "").strip()
        if kind not in kinds or kind in profiles:
            continue
        if str(_row_get(profile, "tenant_id", "") or "") != tenant_id:
            raise HTTPException(
                status_code=503,
                detail={"reason": "provider_profile_tenant_mismatch", "provider_kind": kind},
            )
        profiles[kind] = profile
    return profiles


async def load_active_llm_profile(pool: Any | None, tenant_id: str) -> dict[str, Any] | None:
    """Return the active tenant LLM profile, ignoring embedding/reranker profiles."""

    return (await load_active_provider_profiles(pool, tenant_id, ("llm",))).get("llm")


def _profile_provider_name(profile: Mapping[str, Any]) -> str:
    for key in ("provider_name", "provider_type"):
        value = str(_row_get(profile, key, "") or "").strip().lower().replace("-", "_")
        if value:
            return "openai" if value == "openai_compatible" else value
    return ""


def _profile_positive_int(profile: Mapping[str, Any], key: str) -> int | None:
    value = _row_get(profile, key)
    if value is None or value == "":
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=503,
            detail={"reason": "active_provider_profile_invalid", "field": key},
        ) from exc
    if parsed <= 0:
        raise HTTPException(
            status_code=503,
            detail={"reason": "active_provider_profile_invalid", "field": key},
        )
    return parsed


def _profile_resolved_overrides(
    profile: Mapping[str, Any],
    *,
    provider_kind: str,
    config: RAGConfig,
) -> dict[str, Any]:
    provider_name = _profile_provider_name(profile)
    model = str(_row_get(profile, "model", "") or "").strip()
    if not provider_name or not model:
        raise HTTPException(
            status_code=503,
            detail={
                "reason": "active_provider_profile_invalid",
                "provider_kind": provider_kind,
            },
        )
    resolved: dict[str, Any] = {
        "profile_id": str(_row_get(profile, "id", "") or ""),
        "provider_kind": provider_kind,
        "provider_name": provider_name,
        "provider_type": str(_row_get(profile, "provider_type", provider_name) or provider_name),
        "model": model,
    }
    base_url = str(_row_get(profile, "base_url", "") or "").strip()
    if base_url:
        resolved["api_base"] = base_url
    api_key = _api_key_for_profile(profile, config)
    if api_key is not None:
        resolved["api_key"] = api_key
    dimensions = _profile_positive_int(profile, "dimensions")
    if dimensions is not None:
        resolved["dimensions"] = dimensions
    top_n = _profile_positive_int(profile, "top_n")
    if top_n is not None:
        resolved["top_n"] = top_n
    for output_key, row_key in (("task_query", "task_query"), ("task_passage", "task_passage")):
        value = str(_row_get(profile, row_key, "") or "").strip()
        if value:
            resolved[output_key] = value
    return resolved


def _apply_profile_config_supplements(
    config: RAGConfig, provider_kind: str, resolved: Mapping[str, Any]
) -> RAGConfig:
    provider_name = str(resolved.get("provider_name") or "").strip().lower().replace("-", "_")
    updates: dict[str, Any] = {}
    model = resolved.get("model")
    api_base = resolved.get("api_base")
    dimensions = resolved.get("dimensions")
    if provider_kind == "embedding":
        if model is not None:
            updates["rag_embed_model"] = model
        if dimensions is not None:
            updates["rag_embed_dim_store"] = dimensions
        if provider_name in {"local_vrag", "local"} and api_base is not None:
            updates["rag_embed_api_base"] = api_base
        if provider_name == "ollama" and model is not None:
            updates["rag_embed_model"] = model
    elif provider_kind == "reranker":
        if model is not None:
            updates["rag_rerank_model"] = model
        if api_base is not None and provider_name in {"local_vrag", "local"}:
            updates["rag_rerank_api_base"] = api_base
    elif provider_kind == "ocr":
        if model is not None:
            updates["rag_ocr_model"] = model
        if provider_name in {"local_vrag", "local"} and api_base is not None:
            updates["rag_ocr_api_base"] = api_base
    elif provider_kind == "llm":
        return config
    return config.model_copy(update=updates) if updates else config


async def hydrate_effective_provider_profiles(
    config: RAGConfig,
    pool: Any | None,
    tenant_id: str,
    provider_kinds: Sequence[str] = ("embedding", "reranker", "llm"),
) -> RAGConfig:
    """Apply fresh active provider profiles to an already-overridden tenant config."""

    profiles = await load_active_provider_profiles(pool, tenant_id, provider_kinds)
    if not profiles:
        return validated_config_with_fields_set(
            config.model_dump(mode="python"), set(getattr(config, "model_fields_set", set()))
        )
    hydrated = config
    for provider_kind in provider_kinds:
        profile = profiles.get(provider_kind)
        if profile is None:
            continue
        if not _profile_is_fresh(profile):
            raise HTTPException(
                status_code=503,
                detail={
                    "reason": "profile_readiness_not_fresh",
                    "provider_kind": provider_kind,
                },
            )
        resolved = _profile_resolved_overrides(
            profile, provider_kind=provider_kind, config=hydrated
        )
        hydrated = config_with_profile_overrides(hydrated, provider_kind, resolved)
        hydrated = _apply_profile_config_supplements(hydrated, provider_kind, resolved)
    return validated_config_with_fields_set(
        hydrated.model_dump(mode="python"), set(getattr(hydrated, "model_fields_set", set()))
    )


def _api_key_for_profile(profile: Mapping[str, Any], config: RAGConfig) -> str | None:
    if not bool(profile.get("has_api_key")):
        return None
    ciphertext = _row_get(profile, "secret_ciphertext")
    if ciphertext:
        try:
            plaintext = decrypt_secret(str(ciphertext), config)
            return str(plaintext)
        except ProviderSecretUnavailableError as exc:
            raise HTTPException(
                status_code=503,
                detail={"reason": "provider_secret_unavailable"},
            ) from exc
    legacy_api_key = _row_get(profile, "api_key")
    if legacy_api_key:
        return str(legacy_api_key)
    raise HTTPException(
        status_code=503,
        detail={"reason": "provider_secret_unavailable"},
    )


async def resolve_dashboard_llm_factory(
    *,
    config: RAGConfig,
    tenant_id: str = "default",
    pool: Any | None = None,
    provider_factory: ProviderFactory | None = None,
    default_provider_factory: ProviderFactory | None = None,
) -> ProviderFactory:
    """Resolve a synchronous tenant-bound LLM provider factory.

    If a fresh active LLM profile exists, the returned factory materializes that
    profile through ``providers.create_llm_provider_for_profile``. If no active
    LLM profile exists, it delegates to ``providers.create_llm_provider`` using
    the injected effective tenant config. Lookup failures fail closed so callers
    do not silently fall back to process-global provider settings.
    """

    profile = await load_active_llm_profile(pool, tenant_id)

    if provider_factory is None or default_provider_factory is None:
        from triple_hybrid_rag import providers  # noqa: PLC0415

        provider_factory = provider_factory or providers.create_llm_provider_for_profile
        default_provider_factory = default_provider_factory or providers.create_llm_provider

    if profile is None:

        def default_factory(**kwargs: Any) -> object:
            requested_tenant = str(kwargs.pop("tenant_id", tenant_id) or tenant_id)
            if requested_tenant != tenant_id:
                raise ValueError("provider factory tenant does not match active dashboard tenant")
            kwargs.pop("config", None)
            return default_provider_factory(config=config, tenant_id=tenant_id, **kwargs)

        return default_factory

    if not _profile_is_fresh(profile):
        raise HTTPException(
            status_code=503,
            detail={"reason": "profile_readiness_not_fresh"},
        )

    api_key = _api_key_for_profile(profile, config)
    provider_name = _llm_profile_factory_name(
        _row_get(profile, "provider_type"), _row_get(profile, "provider_name")
    )
    provider_type = str(_row_get(profile, "provider_type") or "")
    profile_config = _strip_profile_config_secrets(_row_get(profile, "config") or {})
    profile_tenant = str(_row_get(profile, "tenant_id", tenant_id) or tenant_id)
    profile_id = str(_row_get(profile, "id", "") or "")

    def profile_factory(**kwargs: Any) -> object:
        requested_tenant = str(kwargs.pop("tenant_id", tenant_id) or tenant_id)
        if requested_tenant != tenant_id or profile_tenant != tenant_id:
            raise ValueError("provider profile tenant does not match active dashboard tenant")
        kwargs.pop("config", None)
        return provider_factory(
            provider_name=provider_name,
            provider_type=provider_type,
            base_url=str(_row_get(profile, "base_url") or ""),
            model=str(_row_get(profile, "model") or ""),
            api_key=api_key,
            config=config,
            tenant_id=tenant_id,
            provider_kind="llm",
            profile_config=profile_config,
            context_id=profile_id or tenant_id,
            **kwargs,
        )

    return profile_factory


__all__ = [
    "hydrate_effective_provider_profiles",
    "load_active_llm_profile",
    "load_active_provider_profiles",
    "resolve_dashboard_llm_factory",
]

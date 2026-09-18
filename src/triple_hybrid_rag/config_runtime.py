"""Tenant-effective runtime configuration loading.

Shared by API and CLI surfaces that opt into persisted runtime overrides.
Plain ``RAGConfig`` callers keep their explicit local semantics by not calling
this module.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError

from triple_hybrid_rag.config import (
    RAGConfig,
    _is_secret_like_config_key,
    _runtime_key_to_field_name,
    get_settings,
    validate_runtime_config_overrides,
)
from triple_hybrid_rag.tenant import TenantScopedPool, assert_tenant_scope

RUNTIME_IMMUTABLE_CONFIG_KEYS = frozenset(
    {
        "auth_database_url",
        "database_url",
        "rag_changedetection_profiles_secret",
        "rag_config_toml_path",
        "rag_dashboard_allowed_origins",
        "rag_budget_audit_path",
        "rag_metrics_enabled",
        "rag_ingest_max_concurrent_jobs",
        "rag_entity_extraction_expected_fingerprint",
        "rag_obsidian_allowed_roots",
        "rag_vault_root",
        "rag_vault_export_dir",
        "vault_storage_path",
    }
)

# These keys were accepted by earlier tenant-runtime override surfaces but never
# controlled tenant-effective behavior safely. Keep the rows/audit history in
# place, ignore them during effective-config loads, and reject new writes through
# ``RUNTIME_IMMUTABLE_CONFIG_KEYS``.
LEGACY_IGNORED_RUNTIME_CONFIG_KEYS = frozenset({"rag_metrics_enabled"})


class RuntimeConfigOverrideError(RuntimeError):
    """Raised when persisted tenant runtime config cannot be safely used."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


async def load_tenant_runtime_config_overrides(
    pool: Any,
    *,
    tenant_id: str,
    base_config: RAGConfig | None = None,
    fail_on_unavailable: bool = True,
) -> dict[str, Any]:
    """Load active persisted overrides for one tenant and validate them.

    The database clock decides expiry. Invalid persisted keys or values fail
    closed with a redacted reason and without exposing stored values.
    """

    tenant_id = assert_tenant_scope(tenant_id)
    if pool is None or not hasattr(pool, "acquire"):
        if fail_on_unavailable:
            raise RuntimeConfigOverrideError("runtime_config_unavailable")
        return {}
    try:
        scoped_pool = TenantScopedPool(pool, tenant_id)
        async with scoped_pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT tenant_id, config_key, value_json, metadata
                FROM rag_runtime_config_overrides
                WHERE tenant_id = $1
                  AND (expires_at IS NULL OR expires_at > clock_timestamp())
                """,
                tenant_id,
            )
    except RuntimeConfigOverrideError:
        raise
    except Exception as exc:
        if fail_on_unavailable:
            raise RuntimeConfigOverrideError("runtime_config_unavailable") from exc
        return {}

    raw_overrides: dict[str, Any] = {}
    for row in rows:
        key = str(_row_value(row, "config_key"))
        field_name = _runtime_key_to_field_name(key)
        if field_name is None or key != field_name:
            raise RuntimeConfigOverrideError("invalid_runtime_config_overrides")
        if field_name in LEGACY_IGNORED_RUNTIME_CONFIG_KEYS:
            continue
        if field_name in RUNTIME_IMMUTABLE_CONFIG_KEYS or _is_secret_like_config_key(field_name):
            raise RuntimeConfigOverrideError("invalid_runtime_config_overrides")
        if field_name in raw_overrides:
            raise RuntimeConfigOverrideError("invalid_runtime_config_overrides")
        raw_overrides[field_name] = _decode_value(_row_value(row, "value_json"))

    base = base_config or get_settings()
    accepted, validation = validate_runtime_config_overrides(base, raw_overrides)
    if validation.errors or validation.rejected_keys:
        raise RuntimeConfigOverrideError("invalid_runtime_config_overrides")
    return accepted


async def effective_tenant_runtime_config(
    pool: Any,
    *,
    tenant_id: str,
    base_config: RAGConfig | None = None,
    fail_on_unavailable: bool = True,
) -> RAGConfig:
    """Return ``base_config`` merged with active persisted tenant overrides."""

    base = base_config or get_settings()
    overrides = await load_tenant_runtime_config_overrides(
        pool,
        tenant_id=tenant_id,
        base_config=base,
        fail_on_unavailable=fail_on_unavailable,
    )
    if not overrides:
        return base
    try:
        values = {**base.model_dump(mode="python"), **overrides}
        fields_set = set(getattr(base, "model_fields_set", set())) | set(overrides)
        validated = RAGConfig.model_validate(values)
        return RAGConfig.model_construct(
            _fields_set=fields_set, **validated.model_dump(mode="python")
        )
    except ValidationError as exc:
        raise RuntimeConfigOverrideError("invalid_runtime_config_overrides") from exc


def _decode_value(value: object) -> object:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError as exc:
            raise RuntimeConfigOverrideError("invalid_runtime_config_overrides") from exc
    return value


def overrides_diverge_from_config(config: RAGConfig, overrides: Mapping[str, Any]) -> bool:
    """Return True when persisted overrides disagree with ``config`` values.

    Overrides are stored as JSON scalars (the extraction profile id, for
    example, is a string) while ``RAGConfig`` coerces them into richer types
    such as ``UUID``. Comparing raw values flagged equivalent overrides as
    stale, so the merged document is validated first and only genuine
    divergences are reported.
    """

    if not overrides:
        return False
    try:
        merged = RAGConfig.model_validate({**config.model_dump(mode="python"), **overrides})
    except ValidationError:
        return True
    return any(getattr(merged, key, None) != getattr(config, key, None) for key in overrides)


def _row_value(row: Any, key: str) -> object:
    return row[key]


__all__ = [
    "LEGACY_IGNORED_RUNTIME_CONFIG_KEYS",
    "RUNTIME_IMMUTABLE_CONFIG_KEYS",
    "RuntimeConfigOverrideError",
    "effective_tenant_runtime_config",
    "load_tenant_runtime_config_overrides",
]

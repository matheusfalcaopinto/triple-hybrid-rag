from __future__ import annotations

import json
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from triple_hybrid_rag.config import RAGConfig  # noqa: E402
from triple_hybrid_rag.config_runtime import (  # noqa: E402
    LEGACY_IGNORED_RUNTIME_CONFIG_KEYS,
    RUNTIME_IMMUTABLE_CONFIG_KEYS,
    RuntimeConfigOverrideError,
    effective_tenant_runtime_config,
    load_tenant_runtime_config_overrides,
)
from triple_hybrid_rag.tenant import TenantScopedPool, get_current_tenant_id  # noqa: E402


class FakeTransaction:
    async def __aenter__(self) -> FakeTransaction:
        return self

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        return None


class FakeConnection:
    def __init__(self, pool: FakeRuntimeConfigPool) -> None:
        self.pool = pool
        self.tenant_id: str | None = None

    def transaction(self) -> FakeTransaction:
        return FakeTransaction()

    async def execute(self, query: str, *args: Any) -> str:
        normalized = " ".join(query.lower().split())
        if "set_config('app.tenant_id'" in normalized or "set_config($1" in normalized:
            tenant = args[0] if "set_config('app.tenant_id'" in normalized else args[1]
            self.tenant_id = str(tenant)
            self.pool.bound_tenants.append(str(tenant))
            return "SELECT 1"
        return "OK"

    async def fetchval(self, query: str, *args: Any) -> object:
        normalized = " ".join(query.lower().split())
        if "has_table_privilege" in normalized or "rolbypassrls" in normalized:
            return False
        raise AssertionError(f"unexpected fetchval: {query}")

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        normalized = " ".join(query.lower().split())
        if "from rag_runtime_config_overrides" not in normalized:
            raise AssertionError(f"unexpected fetch: {query}")
        assert "where tenant_id = $1" in normalized
        assert "expires_at is null or expires_at > clock_timestamp()" in normalized
        tenant_id = str(args[0])
        self.pool.fetch_tenants.append(tenant_id)
        rows: list[dict[str, Any]] = []
        for row in self.pool.rows:
            if row["tenant_id"] != tenant_id:
                continue
            expires_at = row.get("expires_at")
            if expires_at is not None and expires_at <= self.pool.now:
                continue
            rows.append(dict(row))
        return rows


class FakeRuntimeConfigPool:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []
        self.now = datetime(2026, 9, 11, 22, 0, tzinfo=UTC)
        self.bound_tenants: list[str] = []
        self.fetch_tenants: list[str] = []

    @asynccontextmanager
    async def acquire(self):
        yield FakeConnection(self)

    def set_override(
        self,
        tenant_id: str,
        key: str,
        value: object,
        *,
        expires_at: datetime | None = None,
    ) -> None:
        self.rows = [
            row
            for row in self.rows
            if not (row["tenant_id"] == tenant_id and row["config_key"] == key)
        ]
        self.rows.append(
            {
                "tenant_id": tenant_id,
                "config_key": key,
                "value_json": json.dumps(value),
                "metadata": {},
                "expires_at": expires_at,
            }
        )

    def reset_override(self, tenant_id: str, key: str) -> None:
        self.rows = [
            row
            for row in self.rows
            if not (row["tenant_id"] == tenant_id and row["config_key"] == key)
        ]


class FailingRuntimeConfigPool:
    @asynccontextmanager
    async def acquire(self):
        raise RuntimeError("storage unavailable with secret-token")
        yield  # pragma: no cover


@pytest.fixture
def base_config() -> RAGConfig:
    return RAGConfig(_env_file=None)  # type: ignore[call-arg]


@pytest.mark.asyncio
async def test_loads_active_overrides_for_only_requested_tenant(base_config: RAGConfig) -> None:
    pool = FakeRuntimeConfigPool()
    pool.set_override("tenant-a", "rag_graph_write_queue_enabled", True)
    pool.set_override("tenant-b", "rag_graph_write_queue_enabled", False)

    overrides = await load_tenant_runtime_config_overrides(
        pool, tenant_id="tenant-a", base_config=base_config
    )
    effective = await effective_tenant_runtime_config(
        pool, tenant_id="tenant-a", base_config=base_config
    )

    assert overrides == {"rag_graph_write_queue_enabled": True}
    assert effective.rag_graph_write_queue_enabled is True
    assert pool.fetch_tenants == ["tenant-a", "tenant-a"]
    assert set(pool.bound_tenants) == {"tenant-a"}
    assert get_current_tenant_id() is None


@pytest.mark.asyncio
async def test_reset_removes_effective_override_without_cache(base_config: RAGConfig) -> None:
    pool = FakeRuntimeConfigPool()
    pool.set_override("tenant-a", "rag_graph_write_queue_enabled", True)
    enabled = await effective_tenant_runtime_config(
        pool, tenant_id="tenant-a", base_config=base_config
    )
    pool.reset_override("tenant-a", "rag_graph_write_queue_enabled")
    reset = await effective_tenant_runtime_config(
        pool, tenant_id="tenant-a", base_config=base_config
    )

    assert enabled.rag_graph_write_queue_enabled is True
    assert reset.rag_graph_write_queue_enabled is base_config.rag_graph_write_queue_enabled


@pytest.mark.asyncio
async def test_expired_database_override_is_ignored(base_config: RAGConfig) -> None:
    pool = FakeRuntimeConfigPool()
    pool.set_override(
        "tenant-a",
        "rag_graph_write_queue_enabled",
        True,
        expires_at=pool.now - timedelta(seconds=1),
    )
    pool.set_override(
        "tenant-a",
        "rag_feature_rollback_enabled",
        True,
        expires_at=pool.now + timedelta(seconds=60),
    )

    effective = await effective_tenant_runtime_config(
        pool, tenant_id="tenant-a", base_config=base_config
    )

    assert effective.rag_graph_write_queue_enabled is base_config.rag_graph_write_queue_enabled
    assert effective.rag_feature_rollback_enabled is True


@pytest.mark.asyncio
async def test_fail_closed_for_unavailable_store_and_no_queue_call(base_config: RAGConfig) -> None:
    queue_called = False

    async def maybe_call_queue() -> None:
        nonlocal queue_called
        await effective_tenant_runtime_config(
            None, tenant_id="tenant-a", base_config=base_config, fail_on_unavailable=True
        )
        queue_called = True

    with pytest.raises(RuntimeConfigOverrideError) as exc_info:
        await maybe_call_queue()

    assert exc_info.value.reason == "runtime_config_unavailable"
    assert queue_called is False
    assert (
        await load_tenant_runtime_config_overrides(
            None, tenant_id="tenant-a", base_config=base_config, fail_on_unavailable=False
        )
        == {}
    )


@pytest.mark.asyncio
async def test_unavailable_store_can_degrade_to_empty_overrides_without_leaking_storage_error(
    base_config: RAGConfig,
) -> None:
    overrides = await load_tenant_runtime_config_overrides(
        FailingRuntimeConfigPool(),
        tenant_id="tenant-a",
        base_config=base_config,
        fail_on_unavailable=False,
    )

    assert overrides == {}

    with pytest.raises(RuntimeConfigOverrideError) as exc_info:
        await load_tenant_runtime_config_overrides(
            FailingRuntimeConfigPool(),
            tenant_id="tenant-a",
            base_config=base_config,
            fail_on_unavailable=True,
        )

    assert exc_info.value.reason == "runtime_config_unavailable"
    assert str(exc_info.value) == "runtime_config_unavailable"
    assert "secret-token" not in str(exc_info.value)


@pytest.mark.asyncio
async def test_bound_pool_requested_tenant_mismatch_fails_closed_before_sql(
    base_config: RAGConfig,
) -> None:
    raw_pool = FakeRuntimeConfigPool()
    raw_pool.set_override("tenant-a", "rag_graph_write_queue_enabled", True)
    bound_a = TenantScopedPool(raw_pool, "tenant-a")

    with pytest.raises(RuntimeConfigOverrideError) as exc_info:
        await load_tenant_runtime_config_overrides(
            bound_a, tenant_id="tenant-b", base_config=base_config
        )

    assert exc_info.value.reason == "runtime_config_unavailable"
    assert raw_pool.fetch_tenants == []
    assert raw_pool.bound_tenants == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("database_url", "postgres://secret@example/db"),
        ("openai_api_key", "sk-secret"),
        ("unknown_runtime_key", True),
        ("rag_graph_write_queue_enabled", "not-a-bool"),
    ],
)
async def test_invalid_persisted_rows_fail_closed_with_redacted_reason(
    base_config: RAGConfig, key: str, value: object
) -> None:
    pool = FakeRuntimeConfigPool()
    pool.set_override("tenant-a", key, value)

    with pytest.raises(RuntimeConfigOverrideError) as exc_info:
        await load_tenant_runtime_config_overrides(
            pool, tenant_id="tenant-a", base_config=base_config
        )

    assert exc_info.value.reason == "invalid_runtime_config_overrides"
    assert str(exc_info.value) == "invalid_runtime_config_overrides"
    assert "secret" not in str(exc_info.value).lower()


@pytest.mark.asyncio
async def test_persisted_alias_or_duplicate_canonical_key_fails_closed(
    base_config: RAGConfig,
) -> None:
    alias_pool = FakeRuntimeConfigPool()
    alias_pool.rows.append(
        {
            "tenant_id": "tenant-a",
            "config_key": "RAG_GRAPH_WRITE_QUEUE_ENABLED",
            "value_json": json.dumps(True),
            "metadata": {},
            "expires_at": None,
        }
    )
    with pytest.raises(RuntimeConfigOverrideError) as alias_error:
        await load_tenant_runtime_config_overrides(
            alias_pool, tenant_id="tenant-a", base_config=base_config
        )
    assert alias_error.value.reason == "invalid_runtime_config_overrides"

    duplicate_pool = FakeRuntimeConfigPool()
    duplicate_pool.rows.extend(
        [
            {
                "tenant_id": "tenant-a",
                "config_key": "rag_graph_write_queue_enabled",
                "value_json": json.dumps(True),
                "metadata": {},
                "expires_at": None,
            },
            {
                "tenant_id": "tenant-a",
                "config_key": "rag_graph_write_queue_enabled",
                "value_json": json.dumps(True),
                "metadata": {},
                "expires_at": None,
            },
        ]
    )
    with pytest.raises(RuntimeConfigOverrideError) as duplicate_error:
        await load_tenant_runtime_config_overrides(
            duplicate_pool, tenant_id="tenant-a", base_config=base_config
        )
    assert duplicate_error.value.reason == "invalid_runtime_config_overrides"


@pytest.mark.asyncio
async def test_legacy_metrics_enabled_override_is_ignored_without_blocking_siblings(
    base_config: RAGConfig,
) -> None:
    pool = FakeRuntimeConfigPool()
    pool.set_override("tenant-a", "rag_metrics_enabled", not base_config.rag_metrics_enabled)
    pool.set_override("tenant-a", "rag_graph_write_queue_enabled", True)

    overrides = await load_tenant_runtime_config_overrides(
        pool, tenant_id="tenant-a", base_config=base_config
    )
    effective = await effective_tenant_runtime_config(
        pool, tenant_id="tenant-a", base_config=base_config
    )

    assert overrides == {"rag_graph_write_queue_enabled": True}
    assert effective.rag_metrics_enabled is base_config.rag_metrics_enabled
    assert effective.rag_graph_write_queue_enabled is True
    assert pool.rows[0]["config_key"] == "rag_metrics_enabled"


@pytest.mark.asyncio
async def test_legacy_metrics_enabled_is_the_only_ignored_immutable_override(
    base_config: RAGConfig,
) -> None:
    assert LEGACY_IGNORED_RUNTIME_CONFIG_KEYS == frozenset({"rag_metrics_enabled"})
    assert LEGACY_IGNORED_RUNTIME_CONFIG_KEYS < RUNTIME_IMMUTABLE_CONFIG_KEYS

    pool = FakeRuntimeConfigPool()
    pool.set_override("tenant-a", "database_url", "postgresql://ignored")

    with pytest.raises(RuntimeConfigOverrideError) as exc_info:
        await load_tenant_runtime_config_overrides(
            pool, tenant_id="tenant-a", base_config=base_config
        )

    assert exc_info.value.reason == "invalid_runtime_config_overrides"


@pytest.mark.asyncio
async def test_immutable_denylist_matches_backend_runtime_keys() -> None:
    assert RUNTIME_IMMUTABLE_CONFIG_KEYS == frozenset(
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

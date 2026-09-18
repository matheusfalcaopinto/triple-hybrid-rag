from __future__ import annotations

import importlib.util
import json
import sys
import types
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import pytest
from fastapi import HTTPException

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.tenant import TenantScopedPool


def _load_dashboard_main() -> types.ModuleType:
    module_name = "dashboard_backend_tenant_runtime_config_release_under_test"
    sys.modules.pop(module_name, None)
    module_path = Path(__file__).resolve().parents[1] / "dashboard" / "backend" / "main.py"

    # Optional dashboard imports are irrelevant to these runtime-config seams.
    sys.modules.setdefault(
        "tiktoken",
        types.SimpleNamespace(
            get_encoding=lambda _name: types.SimpleNamespace(encode=lambda text: [])
        ),
    )
    multipart_module = types.ModuleType("multipart")
    multipart_module.__version__ = "0.0.test"
    sys.modules.setdefault("multipart", multipart_module)
    python_multipart_module = types.ModuleType("python_multipart")
    python_multipart_module.__version__ = "0.0.test"
    sys.modules.setdefault("python_multipart", python_multipart_module)

    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load dashboard backend from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


class _FakeRuntimeConfigTransaction:
    def __init__(self, conn: _FakeRuntimeConfigConn) -> None:
        self.conn = conn

    async def __aenter__(self) -> None:
        self.conn.transaction_depth += 1
        return None

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> bool:
        self.conn.transaction_depth -= 1
        return False


class _FakeRuntimeConfigConn:
    def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
        self.rows = list(rows or [])
        self.bound_tenants: list[str] = []
        self.fetch_tenants: list[str] = []
        self.deleted: list[tuple[str, tuple[str, ...]]] = []
        self.transaction_depth = 0

    def transaction(self) -> _FakeRuntimeConfigTransaction:
        return _FakeRuntimeConfigTransaction(self)

    async def execute(self, query: str, *args: Any) -> str:
        normalized = " ".join(query.lower().split())
        if "set_config('app.tenant_id'" in normalized:
            self.bound_tenants.append(str(args[0]))
        return "OK"

    async def fetchval(self, query: str, *args: Any) -> bool:
        # TenantScopedPool.validate_content_role asks whether the role can bypass
        # isolation. False means the fake behaves like a restricted runtime role.
        normalized = " ".join(query.lower().split())
        if "rolbypassrls" in normalized or "has_table_privilege" in normalized:
            return False
        return False

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        normalized = " ".join(query.lower().split())
        tenant_id = str(args[0])
        if "delete from rag_runtime_config_overrides" in normalized:
            keys = tuple(str(key) for key in args[1])
            self.deleted.append((tenant_id, keys))
            deleted: list[dict[str, Any]] = []
            kept: list[dict[str, Any]] = []
            for row in self.rows:
                if row["tenant_id"] == tenant_id and row["config_key"] in keys:
                    deleted.append({"config_key": row["config_key"]})
                    continue
                kept.append(row)
            self.rows = kept
            return deleted
        if "from rag_runtime_config_overrides" in normalized:
            self.fetch_tenants.append(tenant_id)
            now = datetime.now(UTC)
            return [
                dict(row)
                for row in self.rows
                if row["tenant_id"] == tenant_id
                and (row.get("expires_at") is None or row["expires_at"] > now)
            ]
        if "from rag_audit_events" in normalized:
            return []
        return []

    async def fetchrow(self, _query: str, *_args: Any) -> dict[str, Any] | None:
        return {"role": "admin"}


class _FakeRuntimeConfigPool:
    def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
        self.conn = _FakeRuntimeConfigConn(rows)

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[_FakeRuntimeConfigConn]:
        yield self.conn


class _ProductionRuntimeConfigPool(_FakeRuntimeConfigPool):
    pass


_ProductionRuntimeConfigPool.__module__ = "release_runtime_config_fake"


class _FailingRuntimeConfigPool:
    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[_FakeRuntimeConfigConn]:
        raise RuntimeError("storage offline")
        yield  # pragma: no cover


def _row(
    tenant_id: str, key: str, value: Any, *, expires_at: datetime | None = None
) -> dict[str, Any]:
    return {
        "tenant_id": tenant_id,
        "config_key": key,
        "value_json": json.dumps(value),
        "metadata": json.dumps({"source": "release-test"}),
        "expires_at": expires_at,
    }


def _base_config() -> RAGConfig:
    return RAGConfig(
        _env_file=None,
        rag_graph_write_queue_enabled=False,
        rag_embed_provider="fake",
        rag_rerank_provider="fake",
        rag_llm_provider="fake",
    )


def _clear_dashboard_state(main: types.ModuleType) -> None:
    cast(dict[str, Any], main._runtime_config_overrides).clear()
    if hasattr(main, "app"):
        main.app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_effective_tenant_config_applies_active_overrides_and_ignores_expired() -> None:
    main = _load_dashboard_main()
    rows = [
        _row("tenant-a", "rag_loop_enabled", True),
        _row(
            "tenant-a",
            "rag_loop_enabled",
            True,
            expires_at=datetime.now(UTC) - timedelta(minutes=1),
        ),
    ]
    pool = _FakeRuntimeConfigPool(rows)
    main.get_settings = _base_config
    _clear_dashboard_state(main)

    try:
        effective = await main._effective_tenant_config(
            pool,
            "tenant-a",
            provider_kinds=(),
        )
    finally:
        _clear_dashboard_state(main)

    assert effective.rag_loop_enabled is True
    assert effective.rag_graph_write_queue_enabled is False
    assert pool.conn.bound_tenants == ["tenant-a"]
    assert pool.conn.fetch_tenants == ["tenant-a"]


@pytest.mark.asyncio
async def test_effective_tenant_config_isolates_tenants_and_reset_removes_only_target_keys() -> (
    None
):
    main = _load_dashboard_main()
    rows = [
        _row("tenant-a", "rag_loop_enabled", True),
        _row("tenant-b", "rag_loop_enabled", True),
    ]
    pool = _FakeRuntimeConfigPool(rows)
    main.get_settings = _base_config
    _clear_dashboard_state(main)

    try:
        tenant_a_before = await main._effective_tenant_config(pool, "tenant-a", provider_kinds=())
        tenant_b_before = await main._effective_tenant_config(pool, "tenant-b", provider_kinds=())
        reset = await main._clear_runtime_config_overrides(
            pool,
            tenant_id="tenant-a",
            config_keys=["rag_loop_enabled"],
            actor="release-test",
        )
        tenant_a_after = await main._effective_tenant_config(pool, "tenant-a", provider_kinds=())
        tenant_b_after = await main._effective_tenant_config(pool, "tenant-b", provider_kinds=())
    finally:
        _clear_dashboard_state(main)

    assert tenant_a_before.rag_loop_enabled is True
    assert tenant_b_before.rag_loop_enabled is True
    assert tenant_b_before.rag_graph_write_queue_enabled is False
    assert reset["cleared_keys"] == ["rag_loop_enabled"]
    assert tenant_a_after.rag_loop_enabled is False
    assert tenant_b_after.rag_loop_enabled is True
    assert pool.conn.deleted == [("tenant-a", ("rag_loop_enabled",))]
    assert pool.conn.fetch_tenants == ["tenant-a", "tenant-b", "tenant-a", "tenant-b"]


@pytest.mark.asyncio
async def test_load_runtime_config_overrides_accepts_id45_graph_queue_flag() -> None:
    main = _load_dashboard_main()
    pool = _FakeRuntimeConfigPool([_row("tenant-a", "rag_graph_write_queue_enabled", True)])
    main.get_settings = _base_config
    _clear_dashboard_state(main)

    try:
        overrides = await main._load_runtime_config_overrides(
            pool,
            tenant_id="tenant-a",
            fail_on_unavailable=True,
        )
    finally:
        _clear_dashboard_state(main)

    assert overrides == {"rag_graph_write_queue_enabled": True}


@pytest.mark.asyncio
async def test_load_runtime_config_overrides_maps_invalid_persisted_values_to_api_503() -> None:
    main = _load_dashboard_main()
    pool = _FakeRuntimeConfigPool([_row("tenant-a", "database_url", "postgresql://secret")])
    main.get_settings = _base_config
    _clear_dashboard_state(main)

    try:
        with pytest.raises(HTTPException) as exc_info:
            await main._load_runtime_config_overrides(
                pool,
                tenant_id="tenant-a",
                fail_on_unavailable=True,
            )
    finally:
        _clear_dashboard_state(main)

    assert exc_info.value.status_code == 503
    assert (
        cast(dict[str, Any], exc_info.value.detail)["reason"] == "invalid_runtime_config_overrides"
    )
    assert pool.conn.bound_tenants == ["tenant-a"]


@pytest.mark.asyncio
async def test_effective_tenant_config_maps_storage_failures_to_api_503() -> None:
    main = _load_dashboard_main()
    main.get_settings = _base_config
    _clear_dashboard_state(main)

    try:
        with pytest.raises(HTTPException) as exc_info:
            await main._effective_tenant_config(
                _FailingRuntimeConfigPool(),
                "tenant-a",
                provider_kinds=(),
            )
    finally:
        _clear_dashboard_state(main)

    assert exc_info.value.status_code == 503
    assert cast(dict[str, Any], exc_info.value.detail)["reason"] == "runtime_config_unavailable"


@pytest.mark.asyncio
async def test_effective_tenant_config_retains_explicit_local_no_db_override_branch() -> None:
    main = _load_dashboard_main()
    main.get_settings = _base_config
    _clear_dashboard_state(main)

    try:
        cast(dict[str, Any], main._runtime_config_overrides)["rag_graph_write_queue_enabled"] = True
        effective = await main._effective_tenant_config(None, "tenant-a", provider_kinds=())
    finally:
        _clear_dashboard_state(main)

    assert effective.rag_graph_write_queue_enabled is True


@pytest.mark.asyncio
async def test_provider_config_db_backed_read_does_not_apply_process_global_local_overrides() -> (
    None
):
    main = _load_dashboard_main()
    pool = _ProductionRuntimeConfigPool([])
    request = types.SimpleNamespace(query_params={})
    base = RAGConfig(
        _env_file=None,
        rag_embed_provider="local_vrag",
        rag_rerank_provider="disabled",
        rag_llm_provider="disabled",
    )

    async def fake_authorized_route_tenant(_request: object, *, pool: object | None = None) -> str:
        return "tenant-a"

    async def fake_load_runtime_config_overrides(
        _pool: object, *, tenant_id: str, fail_on_unavailable: bool = False
    ) -> dict[str, Any]:
        assert tenant_id == "tenant-a"
        return {}

    main.get_settings = lambda: base
    main._authorized_route_tenant = fake_authorized_route_tenant
    main._load_runtime_config_overrides = fake_load_runtime_config_overrides
    _clear_dashboard_state(main)

    try:
        cast(dict[str, Any], main._runtime_config_overrides)["rag_embed_provider"] = "ollama"
        payload = await main.v1_providers_config(request, db_pool=pool)
    finally:
        _clear_dashboard_state(main)

    assert payload["providers"]["embedding"]["selected"] == "local_vrag"


@pytest.mark.asyncio
async def test_provider_readiness_db_backed_request_does_not_apply_process_global_local_overrides() -> (
    None
):
    main = _load_dashboard_main()
    pool = _ProductionRuntimeConfigPool([])
    request = types.SimpleNamespace(query_params={})
    base = RAGConfig(
        _env_file=None,
        rag_config_toml_path="",
        rag_embed_provider="local_vrag",
        rag_embed_api_base="",
        rag_rerank_provider="disabled",
        rag_llm_provider="disabled",
        local_vrag_api_base="https://local-vrag.example.test/v1",
        rag_ollama_base_url="http://ollama.example.test:11434",
    )
    seen: dict[str, Any] = {}

    async def fake_authorized_route_tenant(_request: object, *, pool: object | None = None) -> str:
        return "tenant-a"

    async def fake_require_admin_or_owner_role(
        _request: object, _pool: object | None = None
    ) -> None:
        seen["admin_checked"] = True

    async def fake_load_runtime_config_overrides(
        _pool: object, *, tenant_id: str, fail_on_unavailable: bool = False
    ) -> dict[str, Any]:
        assert tenant_id == "tenant-a"
        return {}

    async def fake_local_vrag_core_health_check(
        provider_kind: str, effective_config: RAGConfig
    ) -> dict[str, Any]:
        seen["local_vrag_provider_kind"] = provider_kind
        seen["local_vrag_base"] = effective_config.local_vrag_api_base
        return {"ready": True, "status": "ready"}

    async def fake_probe_provider_readiness(**kwargs: Any) -> dict[str, Any]:
        seen["probed_provider"] = kwargs.get("provider_name")
        return {"ready": True, "status": "ready"}

    main.get_settings = lambda: base
    main._authorized_route_tenant = fake_authorized_route_tenant
    main._require_admin_or_owner_role = fake_require_admin_or_owner_role
    main._load_runtime_config_overrides = fake_load_runtime_config_overrides
    main._local_vrag_core_health_check = fake_local_vrag_core_health_check
    main.probe_provider_readiness = fake_probe_provider_readiness
    _clear_dashboard_state(main)

    try:
        cast(dict[str, Any], main._runtime_config_overrides)["rag_embed_provider"] = "ollama"
        payload = await main.v1_providers_readiness(
            request,
            main.ProviderReadinessRequest(provider_kind="embedding"),
            db_pool=pool,
        )
    finally:
        _clear_dashboard_state(main)

    readiness = payload["readiness"]
    assert readiness["endpoint_url"] == "https://local-vrag.example.test"
    assert seen == {"admin_checked": True}


@pytest.mark.asyncio
async def test_runtime_config_loader_rejects_mismatched_tenant_scoped_pool_without_sql() -> None:
    main = _load_dashboard_main()
    pool = _FakeRuntimeConfigPool([_row("tenant-a", "rag_graph_write_queue_enabled", True)])
    tenant_a_pool = TenantScopedPool(pool, "tenant-a")
    main.get_settings = _base_config
    _clear_dashboard_state(main)

    try:
        with pytest.raises(HTTPException) as exc_info:
            await main._load_runtime_config_overrides(
                tenant_a_pool,
                tenant_id="tenant-b",
                fail_on_unavailable=True,
            )
    finally:
        _clear_dashboard_state(main)

    assert exc_info.value.status_code == 503
    assert cast(dict[str, Any], exc_info.value.detail)["reason"] == "runtime_config_unavailable"
    assert pool.conn.fetch_tenants == []
    assert pool.conn.bound_tenants == []

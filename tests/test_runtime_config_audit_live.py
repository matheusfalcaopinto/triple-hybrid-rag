"""Live PostgreSQL proof for runtime config audit retention on synthetic 55439."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, cast
from uuid import uuid4

import asyncpg
import pytest

from triple_hybrid_rag.tenant import TenantScopedPool

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]

_DEFAULT_DSN = (
    "postgresql://thr_completion_login:thr_synthetic_runtime_only@127.0.0.1:55439/thr_completion"
)


class _FakeEncoding:
    def encode(self, text: str) -> list[str]:
        return text.split()


def _install_optional_dependency_stubs() -> None:
    if "tiktoken" not in sys.modules:
        fake_tiktoken = ModuleType("tiktoken")
        fake_tiktoken_any = cast(Any, fake_tiktoken)
        fake_tiktoken_any.encoding_for_model = lambda _model: _FakeEncoding()
        fake_tiktoken_any.get_encoding = lambda _encoding: _FakeEncoding()
        sys.modules["tiktoken"] = fake_tiktoken
    if "python_multipart" not in sys.modules:
        fake_python_multipart = ModuleType("python_multipart")
        cast(Any, fake_python_multipart).__version__ = "0.0.13"
        sys.modules["python_multipart"] = fake_python_multipart


def _load_dashboard_main() -> ModuleType:
    _install_optional_dependency_stubs()
    module_path = Path(__file__).resolve().parents[1] / "dashboard" / "backend" / "main.py"
    spec = importlib.util.spec_from_file_location(
        "dashboard_runtime_config_audit_live_under_test", module_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _dsn() -> str:
    if os.getenv("THR_RUN_LIVE_RUNTIME_CONFIG_AUDIT") != "1":
        pytest.skip("set THR_RUN_LIVE_RUNTIME_CONFIG_AUDIT=1 for synthetic 55439 check")
    dsn = (
        os.environ.get("THR_RUNTIME_CONFIG_AUDIT_LIVE_DSN")
        or os.environ.get("THR_COMPLETION_DATABASE_URL")
        or _DEFAULT_DSN
    )
    if ":55439/" not in dsn:
        pytest.skip("runtime config audit live test only runs against synthetic PostgreSQL 55439")
    return dsn


@pytest.mark.asyncio
async def test_runtime_config_audit_retains_update_and_reset_after_reopen() -> None:
    main = _load_dashboard_main()
    tenant_a = f"runtime-config-audit-a-{uuid4().hex}"
    tenant_b = f"runtime-config-audit-b-{uuid4().hex}"
    pool = await asyncpg.create_pool(_dsn(), min_size=1, max_size=2)
    reopened_pool: asyncpg.Pool | None = None
    scoped_a = TenantScopedPool(pool, tenant_a)
    scoped_b = TenantScopedPool(pool, tenant_b)
    try:
        persist_result = await main._persist_runtime_config_overrides(
            scoped_a,
            tenant_id=tenant_a,
            overrides={"rag_ollama_model": "synthetic-live-model"},
            actor="runtime-config-live-test",
        )
        assert persist_result["persisted"] is True
        assert persist_result["applied"] is True
        assert await main._load_runtime_config_overrides(scoped_a, tenant_id=tenant_a) == {
            "rag_ollama_model": "synthetic-live-model"
        }
        assert await main._load_runtime_config_overrides(scoped_b, tenant_id=tenant_b) == {}

        reset_result = await main._clear_runtime_config_overrides(
            scoped_a,
            tenant_id=tenant_a,
            config_keys=["rag_ollama_model"],
            actor="runtime-config-live-test",
        )
        assert reset_result["persisted"] is True
        assert reset_result["applied"] is True
        assert reset_result["cleared_keys"] == ["rag_ollama_model"]
        assert await main._load_runtime_config_overrides(scoped_a, tenant_id=tenant_a) == {}

        await pool.close()
        pool = None  # type: ignore[assignment]
        reopened_pool = await asyncpg.create_pool(_dsn(), min_size=1, max_size=2)
        reopened_scoped_a = TenantScopedPool(reopened_pool, tenant_a)
        reopened_scoped_b = TenantScopedPool(reopened_pool, tenant_b)

        audit_a = await main._get_runtime_config_audit_history(
            reopened_scoped_a, tenant_id=tenant_a
        )
        audit_b = await main._get_runtime_config_audit_history(
            reopened_scoped_b, tenant_id=tenant_b
        )

        assert [record["action"] for record in audit_a] == [
            "runtime_config_reset",
            "runtime_config_update",
        ]
        assert {record["tenant_id"] for record in audit_a} == {tenant_a}
        assert {record["config_key"] for record in audit_a} == {"rag_ollama_model"}
        assert audit_b == []
    finally:
        cleanup_pool = reopened_pool or pool
        if cleanup_pool is not None:
            try:
                async with cleanup_pool.acquire() as conn:
                    for tenant_id in (tenant_a, tenant_b):
                        async with conn.transaction():
                            await conn.execute(
                                "SELECT set_config('app.tenant_id', $1, true)", tenant_id
                            )
                            await conn.execute(
                                "DELETE FROM rag_runtime_config_overrides WHERE tenant_id = $1",
                                tenant_id,
                            )
                            await conn.execute(
                                """
                                DELETE FROM rag_audit_events
                                WHERE tenant_id = $1
                                  AND target_table = 'rag_runtime_config_overrides'
                                  AND COALESCE(action, event_type) IN (
                                      'runtime_config_update', 'runtime_config_reset'
                                  )
                                """,
                                tenant_id,
                            )
            finally:
                await cleanup_pool.close()

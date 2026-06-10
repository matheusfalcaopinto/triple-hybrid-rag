"""Admin model setup dashboard API tests."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, cast

from fastapi.testclient import TestClient

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.policy import TenantPolicyService

TENANT_HEADERS = {
    "X-Tenant-ID": "tenant-a",
    "X-Subject-ID": "alice",
    "X-Subject-Tenants": "tenant-a",
    "X-Subject-Roles": "admin",
}


def _load_dashboard_main() -> ModuleType:
    module_path = Path(__file__).resolve().parents[1] / "main.py"
    spec = importlib.util.spec_from_file_location("dashboard_admin_models_under_test", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _configure_app(monkeypatch: Any, main_module: Any) -> None:
    config = RAGConfig(
        default_tenant_id="default",
        rag_llm_provider="local_vrag",
        openai_model="Qwen3.5-4B-Q4_K_M.gguf",
    )
    monkeypatch.setattr(main_module, "get_settings", lambda: config)
    cast(Any, main_module)._policy_service = TenantPolicyService(
        config=config,
        tenant_configs={"default": {}, "tenant-a": {}},
    )
    main_module.app.dependency_overrides[main_module.get_db_pool] = lambda: object()
    main_module.app.dependency_overrides[main_module.get_optional_db_pool] = lambda: None


def _clear_app(main_module: Any) -> None:
    main_module.app.dependency_overrides.clear()
    cast(Any, main_module)._policy_service = None
    cast(Any, main_module)._runtime_config_overrides.clear()


def test_admin_models_get_lists_models_and_filtered_audit(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)

    async def fake_audit(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        return [
            {
                "id": "audit-1",
                "tenant_id": "tenant-a",
                "config_key": "openai_model",
                "old_value": "Qwen3.5-4B-Q4_K_M.gguf",
                "new_value": "Qwen3.5-8B-Q4_K_M.gguf",
                "actor": "alice",
                "set_at": "2026-05-15T00:00:00+00:00",
                "expires_at": None,
            },
        ]

    monkeypatch.setattr(main, "_get_runtime_config_audit_history", fake_audit)

    try:
        response = TestClient(main.app).get("/v1/admin/models", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert response.status_code == 200
    payload = response.json()
    assert payload["tenant_id"] == "tenant-a"
    assert {model["id"] for model in payload["models"]} == {"llm"}
    assert payload["models"][0]["values"]["openai_model"] == "Qwen3.5-4B-Q4_K_M.gguf"
    assert [record["config_key"] for record in payload["audit_history"]] == ["openai_model"]
    assert payload["connection_attempted"] is False

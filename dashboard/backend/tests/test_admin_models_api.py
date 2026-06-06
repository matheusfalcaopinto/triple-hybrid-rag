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
        rag_embed_provider="local_vrag",
        rag_rerank_provider="local_vrag",
        rag_llm_provider="local_vrag",
        rag_embed_model="embed",
        rag_rerank_model="rerank",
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


def test_admin_models_requires_admin_role(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)

    try:
        response = TestClient(main.app).put(
            "/v1/admin/models/embedding",
            json={"updates": {"rag_embed_model": "embed-v2"}},
            headers={
                key: value for key, value in TENANT_HEADERS.items() if key != "X-Subject-Roles"
            },
        )
    finally:
        _clear_app(main)

    assert response.status_code == 403
    assert response.json()["detail"]["reason"] == "admin_role_required"


def test_admin_models_get_lists_models_and_filtered_audit(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)

    async def fake_audit(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        return [
            {
                "id": "audit-1",
                "tenant_id": "tenant-a",
                "config_key": "rag_embed_model",
                "old_value": "embed",
                "new_value": "embed-v2",
                "actor": "alice",
                "set_at": "2026-05-15T00:00:00+00:00",
                "expires_at": None,
            },
            {
                "id": "audit-2",
                "tenant_id": "tenant-a",
                "config_key": "rag_graph_enabled",
                "old_value": True,
                "new_value": False,
                "actor": "alice",
                "set_at": "2026-05-15T00:00:01+00:00",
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
    assert {model["id"] for model in payload["models"]} >= {"embedding", "reranker", "llm"}
    assert payload["models"][0]["values"]["rag_embed_model"] == "embed"
    assert [record["config_key"] for record in payload["audit_history"]] == ["rag_embed_model"]
    assert payload["connection_attempted"] is False


def test_admin_models_validate_is_preflight_only(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)

    try:
        response = TestClient(main.app).post(
            "/v1/admin/models/validate",
            json={"updates": {"rag_embed_model": "", "openai_api_key": "sk-live"}},
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    validation = response.json()["validation"]
    assert validation["valid"] is False
    assert validation["connection_attempted"] is False
    assert validation["checked_without_lifecycle"] is True
    assert validation["errors"]["rag_embed_model"] == "Model identifier must not be empty"
    assert validation["errors"]["openai_api_key"] == "Field is not admin-model editable"


def test_admin_models_update_persists_runtime_override(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    persisted: dict[str, Any] = {}

    async def fake_persist(
        _pool: object,
        *,
        tenant_id: str,
        overrides: dict[str, Any],
        actor: str = "dashboard-admin",
        expires_at: object | None = None,
    ) -> None:
        assert tenant_id == "tenant-a"
        assert actor == "alice"
        assert expires_at is None
        persisted.update(overrides)

    async def fake_audit(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        return []

    monkeypatch.setattr(main, "_persist_runtime_config_overrides", fake_persist)
    monkeypatch.setattr(main, "_get_runtime_config_audit_history", fake_audit)

    try:
        response = TestClient(main.app).put(
            "/v1/admin/models/embedding",
            json={"updates": {"rag_embed_model": "embed-v2"}},
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    assert persisted == {"rag_embed_model": "embed-v2"}
    assert response.json()["model_id"] == "embedding"


def test_admin_models_update_rejects_out_of_group_field(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)

    try:
        response = TestClient(main.app).put(
            "/v1/admin/models/embedding",
            json={"updates": {"rag_rerank_model": "rerank-v2"}},
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 422
    validation = response.json()["detail"]["validation"]
    assert validation["valid"] is False
    assert validation["errors"]["rag_rerank_model"] == "Field is not part of this model group"


def test_admin_models_reset_clears_selected_model_keys(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    cleared: list[str] = []
    cast(Any, main)._runtime_config_overrides.update(
        {"rag_embed_model": "embed-v2", "rag_rerank_model": "rerank-v2"}
    )

    async def fake_clear(
        _pool: object,
        *,
        tenant_id: str,
        config_keys: list[str],
        actor: str = "dashboard-admin",
    ) -> None:
        assert tenant_id == "tenant-a"
        assert actor == "alice"
        cleared.extend(config_keys)

    async def fake_audit(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        return []

    monkeypatch.setattr(main, "_clear_runtime_config_overrides", fake_clear)
    monkeypatch.setattr(main, "_get_runtime_config_audit_history", fake_audit)

    try:
        response = TestClient(main.app).post(
            "/v1/admin/models/reset",
            json={"model_ids": ["embedding"]},
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    assert "rag_embed_model" in cleared
    assert "rag_rerank_model" not in cleared
    assert "rag_embed_model" in response.json()["reset_keys"]

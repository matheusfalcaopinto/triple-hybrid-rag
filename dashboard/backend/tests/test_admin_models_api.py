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
    main_module.app.state.allow_header_auth_fallback = True


def _clear_app(main_module: Any) -> None:
    main_module.app.dependency_overrides.clear()
    cast(Any, main_module)._policy_service = None
    cast(Any, main_module)._runtime_config_overrides.clear()
    main_module.app.state.allow_header_auth_fallback = False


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


MEMBER_HEADERS = {
    "X-Tenant-ID": "tenant-a",
    "X-Subject-ID": "bob",
    "X-Subject-Tenants": "tenant-a",
    "X-Subject-Roles": "member",
}


def _success_admin_models_response(tenant_id: str = "tenant-a") -> dict[str, Any]:
    return {
        "tenant_id": tenant_id,
        "models": [],
        "audit_history": [],
        "connection_attempted": False,
    }


def test_admin_models_save_rejects_empty_updates(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)

    try:
        response = TestClient(main.app).put(
            "/v1/admin/models/llm", json={"updates": {}}, headers=TENANT_HEADERS
        )
    finally:
        _clear_app(main)

    assert response.status_code == 422
    assert response.json()["detail"]["reason"] == "empty_model_updates"


def test_admin_models_save_returns_503_when_no_persistence_pool(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)

    try:
        response = TestClient(main.app).put(
            "/v1/admin/models/llm",
            json={"updates": {"openai_model": "Qwen3.5-8B-Q4_K_M.gguf"}},
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 503
    assert response.json()["detail"]["reason"] == "config_persistence_unavailable"


def test_admin_models_save_returns_503_when_persistence_reports_not_applied(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    persist_calls: list[dict[str, Any]] = []

    async def fake_persist_runtime_config_overrides(
        pool: object,
        *,
        tenant_id: str,
        overrides: dict[str, Any],
        actor: str = "dashboard-admin",
        expires_at: object | None = None,
    ) -> dict[str, Any]:
        persist_calls.append(
            {
                "pool": pool,
                "tenant_id": tenant_id,
                "overrides": overrides,
                "actor": actor,
                "expires_at": expires_at,
            }
        )
        return {"mode": "test", "persisted": True, "durable": True, "applied": False}

    monkeypatch.setattr(
        main, "_persist_runtime_config_overrides", fake_persist_runtime_config_overrides
    )
    main.app.dependency_overrides[main.get_optional_db_pool] = lambda: object()

    try:
        response = TestClient(main.app).put(
            "/v1/admin/models/llm",
            json={"updates": {"openai_model": "Qwen3.5-8B-Q4_K_M.gguf"}},
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 503
    assert response.json()["detail"]["reason"] == "config_persistence_unavailable"
    assert persist_calls[0]["tenant_id"] == "tenant-a"
    assert persist_calls[0]["actor"] == "alice"
    assert persist_calls[0]["overrides"] == {"openai_model": "Qwen3.5-8B-Q4_K_M.gguf"}


def test_admin_models_reset_returns_503_when_no_persistence_pool(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)

    try:
        response = TestClient(main.app).post(
            "/v1/admin/models/reset", json={"model_ids": ["llm"]}, headers=TENANT_HEADERS
        )
    finally:
        _clear_app(main)

    assert response.status_code == 503
    assert response.json()["detail"]["reason"] == "config_persistence_unavailable"


def test_admin_models_reset_returns_503_when_clear_reports_not_applied(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    clear_calls: list[dict[str, Any]] = []

    async def fake_clear_runtime_config_overrides(
        pool: object,
        *,
        tenant_id: str,
        config_keys: list[str],
        actor: str = "dashboard-admin",
    ) -> dict[str, Any]:
        clear_calls.append(
            {"pool": pool, "tenant_id": tenant_id, "config_keys": config_keys, "actor": actor}
        )
        return {"mode": "test", "persisted": True, "durable": True, "applied": False}

    monkeypatch.setattr(
        main, "_clear_runtime_config_overrides", fake_clear_runtime_config_overrides
    )
    main.app.dependency_overrides[main.get_optional_db_pool] = lambda: object()

    try:
        response = TestClient(main.app).post(
            "/v1/admin/models/reset", json={"model_ids": ["llm"]}, headers=TENANT_HEADERS
        )
    finally:
        _clear_app(main)

    assert response.status_code == 503
    assert response.json()["detail"]["reason"] == "config_persistence_unavailable"
    assert clear_calls[0]["tenant_id"] == "tenant-a"
    assert clear_calls[0]["actor"] == "alice"
    assert "openai_model" in clear_calls[0]["config_keys"]


def test_admin_models_save_rejects_tenant_mismatch_before_persistence_helper(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    persist_calls: list[dict[str, Any]] = []

    async def fake_persist_runtime_config_overrides(*args: Any, **kwargs: Any) -> dict[str, Any]:
        persist_calls.append({"args": args, "kwargs": kwargs})
        return {"mode": "test", "persisted": True, "durable": True, "applied": True}

    monkeypatch.setattr(
        main, "_persist_runtime_config_overrides", fake_persist_runtime_config_overrides
    )
    headers = {**TENANT_HEADERS, "X-Tenant-ID": "tenant-b"}

    try:
        response = TestClient(main.app).put(
            "/v1/admin/models/llm",
            json={"updates": {"openai_model": "Qwen3.5-8B-Q4_K_M.gguf"}},
            headers=headers,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 403
    assert response.json()["detail"]["reason"] == "subject_tenant_not_allowed"
    assert persist_calls == []


def test_admin_models_reset_rejects_tenant_mismatch_before_clear_helper(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    clear_calls: list[dict[str, Any]] = []

    async def fake_clear_runtime_config_overrides(*args: Any, **kwargs: Any) -> dict[str, Any]:
        clear_calls.append({"args": args, "kwargs": kwargs})
        return {"mode": "test", "persisted": True, "durable": True, "applied": True}

    monkeypatch.setattr(
        main, "_clear_runtime_config_overrides", fake_clear_runtime_config_overrides
    )
    headers = {**TENANT_HEADERS, "X-Tenant-ID": "tenant-b"}

    try:
        response = TestClient(main.app).post(
            "/v1/admin/models/reset", json={"model_ids": ["llm"]}, headers=headers
        )
    finally:
        _clear_app(main)

    assert response.status_code == 403
    assert response.json()["detail"]["reason"] == "subject_tenant_not_allowed"
    assert clear_calls == []


def test_admin_models_save_persists_scoped_tenant_on_success(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    persist_calls: list[dict[str, Any]] = []

    async def fake_persist_runtime_config_overrides(
        pool: object,
        *,
        tenant_id: str,
        overrides: dict[str, Any],
        actor: str = "dashboard-admin",
        expires_at: object | None = None,
    ) -> dict[str, Any]:
        persist_calls.append(
            {
                "pool": pool,
                "tenant_id": tenant_id,
                "overrides": overrides,
                "actor": actor,
                "expires_at": expires_at,
            }
        )
        return {"mode": "test", "persisted": True, "durable": True, "applied": True}

    async def fake_admin_models_response(request: object, db_pool: object = None) -> dict[str, Any]:
        return _success_admin_models_response()

    monkeypatch.setattr(
        main, "_persist_runtime_config_overrides", fake_persist_runtime_config_overrides
    )
    monkeypatch.setattr(main, "_admin_models_response", fake_admin_models_response)
    main.app.dependency_overrides[main.get_optional_db_pool] = lambda: object()

    try:
        response = TestClient(main.app).put(
            "/v1/admin/models/llm",
            json={"updates": {"openai_model": "Qwen3.5-8B-Q4_K_M.gguf"}},
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "saved"
    assert body["model_id"] == "llm"
    assert body["tenant_id"] == "tenant-a"
    assert persist_calls[0]["tenant_id"] == "tenant-a"
    assert persist_calls[0]["actor"] == "alice"
    assert persist_calls[0]["overrides"] == {"openai_model": "Qwen3.5-8B-Q4_K_M.gguf"}


def test_admin_models_reset_persists_scoped_tenant_on_success(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    clear_calls: list[dict[str, Any]] = []

    async def fake_clear_runtime_config_overrides(
        pool: object,
        *,
        tenant_id: str,
        config_keys: list[str],
        actor: str = "dashboard-admin",
    ) -> dict[str, Any]:
        clear_calls.append(
            {"pool": pool, "tenant_id": tenant_id, "config_keys": config_keys, "actor": actor}
        )
        return {"mode": "test", "persisted": True, "durable": True, "applied": True}

    async def fake_admin_models_response(request: object, db_pool: object = None) -> dict[str, Any]:
        return _success_admin_models_response()

    monkeypatch.setattr(
        main, "_clear_runtime_config_overrides", fake_clear_runtime_config_overrides
    )
    monkeypatch.setattr(main, "_admin_models_response", fake_admin_models_response)
    main.app.dependency_overrides[main.get_optional_db_pool] = lambda: object()

    try:
        response = TestClient(main.app).post(
            "/v1/admin/models/reset", json={"model_ids": ["llm"]}, headers=TENANT_HEADERS
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "reset"
    assert body["tenant_id"] == "tenant-a"
    assert "openai_model" in body["reset_keys"]
    assert clear_calls[0]["tenant_id"] == "tenant-a"
    assert clear_calls[0]["actor"] == "alice"
    assert "openai_model" in clear_calls[0]["config_keys"]


def test_admin_models_get_exposes_all_llm_model_keys(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)

    try:
        response = TestClient(main.app).get("/v1/admin/models", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert response.status_code == 200
    payload = response.json()
    values = payload["models"][0]["values"]
    assert "openai_model" in values
    assert "rag_ollama_model" in values
    assert "local_vrag_llm_model" in values


def test_admin_models_save_accepts_ollama_model_key(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    persist_calls: list[dict[str, Any]] = []

    async def fake_persist_runtime_config_overrides(
        pool: object,
        *,
        tenant_id: str,
        overrides: dict[str, Any],
        actor: str = "dashboard-admin",
        expires_at: object | None = None,
    ) -> dict[str, Any]:
        persist_calls.append(
            {
                "pool": pool,
                "tenant_id": tenant_id,
                "overrides": overrides,
                "actor": actor,
                "expires_at": expires_at,
            }
        )
        return {"mode": "test", "persisted": True, "durable": True, "applied": True}

    async def fake_admin_models_response(request: object, db_pool: object = None) -> dict[str, Any]:
        return _success_admin_models_response()

    monkeypatch.setattr(
        main, "_persist_runtime_config_overrides", fake_persist_runtime_config_overrides
    )
    monkeypatch.setattr(main, "_admin_models_response", fake_admin_models_response)
    main.app.dependency_overrides[main.get_optional_db_pool] = lambda: object()

    try:
        response = TestClient(main.app).put(
            "/v1/admin/models/llm",
            json={"updates": {"rag_ollama_model": "qwen3:8b"}},
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    assert response.json()["status"] == "saved"
    assert persist_calls[0]["overrides"] == {"rag_ollama_model": "qwen3:8b"}


def test_admin_models_save_accepts_local_vrag_llm_model_key(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    persist_calls: list[dict[str, Any]] = []

    async def fake_persist_runtime_config_overrides(
        pool: object,
        *,
        tenant_id: str,
        overrides: dict[str, Any],
        actor: str = "dashboard-admin",
        expires_at: object | None = None,
    ) -> dict[str, Any]:
        persist_calls.append(
            {
                "pool": pool,
                "tenant_id": tenant_id,
                "overrides": overrides,
                "actor": actor,
                "expires_at": expires_at,
            }
        )
        return {"mode": "test", "persisted": True, "durable": True, "applied": True}

    async def fake_admin_models_response(request: object, db_pool: object = None) -> dict[str, Any]:
        return _success_admin_models_response()

    monkeypatch.setattr(
        main, "_persist_runtime_config_overrides", fake_persist_runtime_config_overrides
    )
    monkeypatch.setattr(main, "_admin_models_response", fake_admin_models_response)
    main.app.dependency_overrides[main.get_optional_db_pool] = lambda: object()

    try:
        response = TestClient(main.app).put(
            "/v1/admin/models/llm",
            json={"updates": {"local_vrag_llm_model": "local-qwen3-8b"}},
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    assert response.json()["status"] == "saved"
    assert persist_calls[0]["overrides"] == {"local_vrag_llm_model": "local-qwen3-8b"}


def test_admin_models_save_rejects_member_before_persistence_helper(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    persist_calls: list[dict[str, Any]] = []

    async def fake_persist_runtime_config_overrides(*args: Any, **kwargs: Any) -> dict[str, Any]:
        persist_calls.append({"args": args, "kwargs": kwargs})
        return {"mode": "test", "persisted": True, "durable": True, "applied": True}

    monkeypatch.setattr(
        main, "_persist_runtime_config_overrides", fake_persist_runtime_config_overrides
    )

    try:
        response = TestClient(main.app).put(
            "/v1/admin/models/llm",
            json={"updates": {"openai_model": "Qwen3.5-8B-Q4_K_M.gguf"}},
            headers=MEMBER_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 403
    assert response.json()["detail"]["reason"] == "admin_role_required"
    assert persist_calls == []


def test_admin_models_reset_rejects_member_before_clear_helper(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    clear_calls: list[dict[str, Any]] = []

    async def fake_clear_runtime_config_overrides(*args: Any, **kwargs: Any) -> dict[str, Any]:
        clear_calls.append({"args": args, "kwargs": kwargs})
        return {"mode": "test", "persisted": True, "durable": True, "applied": True}

    monkeypatch.setattr(
        main, "_clear_runtime_config_overrides", fake_clear_runtime_config_overrides
    )

    try:
        response = TestClient(main.app).post(
            "/v1/admin/models/reset", json={"model_ids": ["llm"]}, headers=MEMBER_HEADERS
        )
    finally:
        _clear_app(main)

    assert response.status_code == 403
    assert response.json()["detail"]["reason"] == "admin_role_required"
    assert clear_calls == []

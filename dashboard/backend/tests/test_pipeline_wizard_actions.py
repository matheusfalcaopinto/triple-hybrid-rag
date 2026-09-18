from __future__ import annotations

import importlib.util
import sys
from datetime import datetime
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

MEMBER_HEADERS = {
    "X-Tenant-ID": "tenant-a",
    "X-Subject-ID": "bob",
    "X-Subject-Tenants": "tenant-a",
    "X-Subject-Roles": "member",
}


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
    module_path = Path(__file__).resolve().parents[1] / "main.py"
    spec = importlib.util.spec_from_file_location(
        "dashboard_backend_pipeline_wizard_under_test", module_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    cast(Any, module)._policy_service = TenantPolicyService(
        config=cast(Any, RAGConfig)(_env_file=None),
        tenant_configs={"tenant-a": {}, "tenant-b": {}},
    )
    module.app.state.allow_header_auth_fallback = True
    return module


def _clear_app(main_module: Any) -> None:
    main_module.app.dependency_overrides.clear()
    cast(Any, main_module)._runtime_config_overrides.clear()
    cast(Any, main_module)._policy_service = None
    main_module.app.state.allow_header_auth_fallback = False


def _pipeline_payload() -> dict[str, Any]:
    return {
        "nodes": [
            {"id": "1", "type": "ingest", "label": "Ingest", "position": {"x": 100, "y": 50}},
            {"id": "2", "type": "chunk", "label": "Chunk", "position": {"x": 100, "y": 180}},
        ],
        "edges": [{"id": "e1-2", "source": "1", "target": "2"}],
    }


def _wizard_payload() -> dict[str, Any]:
    return {
        "ingestion": {
            "sourceType": "file",
            "fileTypes": ["pdf", "txt"],
            "chunkSize": 512,
            "chunkOverlap": 64,
        },
        "embedding": {
            "embedProvider": "jina",
            "embedModel": "jina-embeddings-v4",
            "embedDimensions": 1024,
            "taskType": "retrieval.passage",
        },
        "graph": {
            "graphEnabled": True,
            "entityExtractionModel": "gpt-4o-mini",
            "maxEntities": 100,
        },
        "retrieval": {
            "lexicalWeight": 0.7,
            "semanticWeight": 0.8,
            "graphWeight": 1.0,
            "topK": 10,
            "fusionMethod": "rrf",
        },
        "reranking": {
            "rerankEnabled": True,
            "rerankProvider": "jina",
            "mmrDiversity": 0.7,
            "maxResults": 10,
        },
    }


def test_pipeline_export_returns_backend_artifact() -> None:
    main = _load_dashboard_main()
    client = TestClient(main.app)

    try:
        response = client.post("/v1/pipelines/export", json=_pipeline_payload())
    finally:
        _clear_app(main)

    assert response.status_code == 200
    body = response.json()
    assert body["version"] == "1.0"
    assert body["source"] == "dashboard-pipeline-editor"
    assert body["status"] == "exported"
    assert body["artifact_id"].startswith("pipeline-")
    assert body["nodes"] == [
        {"id": "1", "type": "ingest", "label": "Ingest", "position": {"x": 100.0, "y": 50.0}},
        {"id": "2", "type": "chunk", "label": "Chunk", "position": {"x": 100.0, "y": 180.0}},
    ]
    assert body["edges"] == [{"id": "e1-2", "source": "1", "target": "2"}]
    datetime.fromisoformat(body["created_at"])


def test_pipeline_export_rejects_empty_and_partial_graphs() -> None:
    main = _load_dashboard_main()
    client = TestClient(main.app)

    try:
        empty_response = client.post("/v1/pipelines/export", json={"nodes": [], "edges": []})
        partial_payload = _pipeline_payload()
        partial_payload["edges"] = [{"id": "missing", "source": "1", "target": "404"}]
        partial_response = client.post("/v1/pipelines/export", json=partial_payload)
    finally:
        _clear_app(main)

    assert empty_response.status_code == 422
    assert empty_response.json()["detail"]["reason"] == "invalid_pipeline_graph"
    assert partial_response.status_code == 422
    detail = partial_response.json()["detail"]
    assert detail["reason"] == "invalid_pipeline_graph"
    assert "unknown target" in detail["errors"][0]["message"]


def test_wizard_deploy_applies_safe_runtime_draft(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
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

    monkeypatch.setattr(
        main, "_persist_runtime_config_overrides", fake_persist_runtime_config_overrides
    )
    main.app.dependency_overrides[main.get_optional_db_pool] = lambda: object()
    main.app.state.allow_header_auth_fallback = True
    client = TestClient(main.app)

    try:
        response = client.post("/v1/wizard/deploy", json=_wizard_payload(), headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"deployment_id", "status", "applied_keys", "warnings", "audit_record"}
    assert body["deployment_id"].startswith("wizard-")
    assert body["status"] == "applied"
    assert "jina_api_key" not in body["applied_keys"]
    assert "rag_embed_provider" in body["applied_keys"]
    assert "rag_parent_chunk_tokens" in body["applied_keys"]
    assert body["audit_record"]["tenant_id"] == "tenant-a"
    assert body["audit_record"]["actor"] == "alice"
    assert body["audit_record"]["env_mutated"] is False
    assert body["audit_record"]["external_services_started"] is False
    assert persist_calls[0]["tenant_id"] == "tenant-a"
    assert persist_calls[0]["actor"] == "alice"
    assert persist_calls[0]["overrides"]["rag_embed_provider"] == "jina"
    assert persist_calls[0]["overrides"]["rag_rerank_provider"] == "jina"


def test_wizard_deploy_rejects_invalid_draft_without_success_state() -> None:
    main = _load_dashboard_main()
    client = TestClient(main.app)
    invalid_payload = _wizard_payload()
    invalid_payload["ingestion"]["sourceType"] = ""
    invalid_payload["embedding"]["embedProvider"] = ""

    try:
        response = client.post("/v1/wizard/deploy", json=invalid_payload, headers=TENANT_HEADERS)
        runtime_overrides = dict(cast(Any, main)._runtime_config_overrides)
    finally:
        _clear_app(main)

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["reason"] == "invalid_wizard_deploy_draft"
    assert {error["field"] for error in detail["errors"]} == {
        "ingestion.sourceType",
        "embedding.embedProvider",
    }
    assert runtime_overrides == {}


def test_wizard_deploy_returns_503_when_persistence_pool_unavailable() -> None:
    main = _load_dashboard_main()
    client = TestClient(main.app)

    try:
        response = client.post("/v1/wizard/deploy", json=_wizard_payload(), headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert response.status_code == 503
    assert response.json()["detail"]["reason"] == "config_persistence_unavailable"


def test_wizard_deploy_returns_503_when_persistence_reports_not_applied(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    persist_calls: list[dict[str, Any]] = []

    async def fake_persist_runtime_config_overrides(
        pool: object,
        *,
        tenant_id: str,
        overrides: dict[str, Any],
        actor: str = "dashboard-admin",
        expires_at: object | None = None,
    ) -> dict[str, Any]:
        persist_calls.append({"pool": pool, "tenant_id": tenant_id, "actor": actor})
        return {"mode": "test", "persisted": True, "durable": True, "applied": False}

    monkeypatch.setattr(
        main, "_persist_runtime_config_overrides", fake_persist_runtime_config_overrides
    )
    main.app.dependency_overrides[main.get_optional_db_pool] = lambda: object()
    client = TestClient(main.app)

    try:
        response = client.post("/v1/wizard/deploy", json=_wizard_payload(), headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert response.status_code == 503
    assert response.json()["detail"]["reason"] == "config_persistence_unavailable"
    assert persist_calls[0]["tenant_id"] == "tenant-a"


def test_wizard_deploy_rejects_tenant_mismatch_before_persistence_helper(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    persist_calls: list[dict[str, Any]] = []

    async def fake_persist_runtime_config_overrides(*args: Any, **kwargs: Any) -> dict[str, Any]:
        persist_calls.append({"args": args, "kwargs": kwargs})
        return {"mode": "test", "persisted": True, "durable": True, "applied": True}

    monkeypatch.setattr(
        main, "_persist_runtime_config_overrides", fake_persist_runtime_config_overrides
    )
    headers = {**TENANT_HEADERS, "X-Tenant-ID": "tenant-b"}
    client = TestClient(main.app)

    try:
        response = client.post("/v1/wizard/deploy", json=_wizard_payload(), headers=headers)
    finally:
        _clear_app(main)

    assert response.status_code == 403
    assert response.json()["detail"]["reason"] == "subject_tenant_not_allowed"
    assert persist_calls == []


def test_wizard_deploy_rejects_member_before_persistence_helper(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    persist_calls: list[dict[str, Any]] = []

    async def fake_persist_runtime_config_overrides(*args: Any, **kwargs: Any) -> dict[str, Any]:
        persist_calls.append({"args": args, "kwargs": kwargs})
        return {"mode": "test", "persisted": True, "durable": True, "applied": True}

    monkeypatch.setattr(
        main, "_persist_runtime_config_overrides", fake_persist_runtime_config_overrides
    )
    client = TestClient(main.app)

    try:
        response = client.post("/v1/wizard/deploy", json=_wizard_payload(), headers=MEMBER_HEADERS)
    finally:
        _clear_app(main)

    assert response.status_code == 403
    assert response.json()["detail"]["reason"] == "admin_role_required"
    assert persist_calls == []

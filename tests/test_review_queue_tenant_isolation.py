from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

from fastapi.testclient import TestClient

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.policy import TenantPolicyService


def _load_review_queue_test_helpers() -> ModuleType:
    module_path = (
        Path(__file__).resolve().parents[1]
        / "dashboard"
        / "backend"
        / "tests"
        / "test_ingestion_review_queue_api.py"
    )
    spec = importlib.util.spec_from_file_location("review_queue_api_helpers", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load review queue API test helpers")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_HELPERS = _load_review_queue_test_helpers()
FACT_ID = _HELPERS.FACT_ID
FakePool = _HELPERS.FakePool
_candidate_row = _HELPERS._candidate_row
_clear_app = _HELPERS._clear_app
_configure_app = _HELPERS._configure_app
_load_dashboard_main = _HELPERS._load_dashboard_main


def test_review_queue_denies_subject_outside_requested_tenant(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    _configure_app(monkeypatch, main, pool)
    client = TestClient(main.app)

    try:
        response = client.post(
            f"/v1/ingestion/review/candidate-facts/{FACT_ID}/approve",
            json={"reason": "cross tenant attempt"},
            headers={
                "X-Tenant-ID": "tenant-a",
                "X-Subject-ID": "mallory",
                "X-Subject-Tenants": "tenant-b",
            },
        )
    finally:
        _clear_app(main)

    assert response.status_code == 403
    assert pool.connection.rows[FACT_ID]["status"] == "review_required"
    assert pool.connection.audit_events == []


def test_review_queue_hides_rows_from_other_resolved_tenants(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    _configure_app(monkeypatch, main, pool)
    main._policy_service = TenantPolicyService(
        config=RAGConfig(default_tenant_id="default"),
        tenant_configs={"default": {}, "tenant-a": {}, "tenant-b": {}},
    )
    client = TestClient(main.app)

    try:
        listed = client.get(
            "/v1/ingestion/review/candidate-facts",
            headers={
                "X-Tenant-ID": "tenant-b",
                "X-Subject-ID": "bob",
                "X-Subject-Tenants": "tenant-b",
            },
        )
        detail = client.get(
            f"/v1/ingestion/review/candidate-facts/{FACT_ID}",
            headers={
                "X-Tenant-ID": "tenant-b",
                "X-Subject-ID": "bob",
                "X-Subject-Tenants": "tenant-b",
            },
        )
    finally:
        _clear_app(main)

    assert listed.status_code == 200
    assert listed.json()["candidate_facts"] == []
    assert detail.status_code == 404


def test_review_queue_object_filter_hides_wrong_tenant_matches(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    pool.connection.rows.clear()
    pool.connection.rows["tenant-a-object"] = _candidate_row(
        status="candidate_pending",
        fact_id="tenant-a-object",
        tenant_id="tenant-a",
        subject="Alice",
        predicate="WORKS_AT",
        object_value="Acme Corp",
        canonical_subject="alice",
        canonical_predicate="WORKS_AT",
        canonical_object="acme corp",
    )
    pool.connection.rows["tenant-b-object"] = _candidate_row(
        status="candidate_pending",
        fact_id="tenant-b-object",
        tenant_id="tenant-b",
        subject="Bob",
        predicate="WORKS_AT",
        object_value="Acme Corp",
        canonical_subject="bob",
        canonical_predicate="WORKS_AT",
        canonical_object="acme corp",
    )
    _configure_app(monkeypatch, main, pool)
    main._policy_service = TenantPolicyService(
        config=RAGConfig(default_tenant_id="default"),
        tenant_configs={"default": {}, "tenant-a": {}, "tenant-b": {}},
    )
    client = TestClient(main.app)

    try:
        response = client.get(
            "/v1/ingestion/review/candidate-facts",
            params={"entity": "acme corp"},
            headers={
                "X-Tenant-ID": "tenant-b",
                "X-Subject-ID": "bob",
                "X-Subject-Tenants": "tenant-b",
            },
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    assert [fact["fact_id"] for fact in response.json()["candidate_facts"]] == ["tenant-b-object"]

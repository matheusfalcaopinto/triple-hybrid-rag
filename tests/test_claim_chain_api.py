from __future__ import annotations

import importlib.util
import sys
import uuid
from contextlib import AbstractAsyncContextManager
from datetime import UTC, datetime, timedelta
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
}
DOCUMENT_ID = uuid.UUID("00000000-0000-0000-0000-000000000171")
CHUNK_ID = uuid.UUID("00000000-0000-0000-0000-000000000271")
NOW = datetime(2026, 5, 7, 12, 0, 0, tzinfo=UTC)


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
    spec = importlib.util.spec_from_file_location("dashboard_backend_claim_chain_api", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.app.state.allow_header_auth_fallback = True
    return module


def _claim_row(
    claim_id: str, tenant_id: str = "tenant-a", metadata: dict[str, Any] | None = None
) -> dict[str, Any]:
    return {
        "claim_id": claim_id,
        "tenant_id": tenant_id,
        "claim_text": f"Claim text for {claim_id}",
        "normalized_claim_text": f"claim text for {claim_id}",
        "source_document_id": DOCUMENT_ID,
        "source_chunk_id": CHUNK_ID,
        "source_span_id": f"span-{claim_id}",
        "evidence_ids": [f"ev-{claim_id}"],
        "source_checksum": f"checksum-{claim_id}",
        "extractor_id": "chain-api-test",
        "extractor_version": "v1",
        "compiler_model": "gpt-5-nano",
        "model_id": "gpt-5-nano",
        "provider": "openai",
        "provider_version": "chat-completions",
        "extraction_strategy": "claim_chain_api_fixture",
        "confidence": 0.9,
        "review_status": "pending_review",
        "supersedes_claim_id": None,
        "contradicts_claim_id": None,
        "metadata": metadata or {},
        "created_at": NOW,
        "updated_at": NOW,
    }


def _chain_row(
    chain_id: str,
    source_claim_id: str,
    target_claim_id: str,
    link_type: str,
    *,
    minutes_old: int,
    source_type: str = "review_action",
    reviewer_subject_id: str | None = "alice",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    effects = {"supersedes": "superseded", "contradicts": "disputed", "invalidates": "invalidated"}
    created_at = NOW - timedelta(minutes=minutes_old)
    return {
        "tenant_id": "tenant-a",
        "chain_id": chain_id,
        "source_claim_id": source_claim_id,
        "target_claim_id": target_claim_id,
        "link_type": link_type,
        "status_effect": effects[link_type],
        "source_type": source_type,
        "source_event_id": f"event-{chain_id}",
        "reviewer_subject_id": reviewer_subject_id,
        "confidence": 0.8,
        "metadata": metadata or {"reason": f"reason {chain_id}"},
        "created_at": created_at,
        "updated_at": created_at,
        "canonical_payload_hash": f"hash-{chain_id}",
    }


class FakeConnection:
    def __init__(self) -> None:
        self.claims: dict[str, dict[str, Any]] = {"claim-current": _claim_row("claim-current")}
        self.chains: list[dict[str, Any]] = []

    async def fetch(self, *args: Any) -> list[dict[str, Any]]:
        sql = str(args[0]).lower()
        tenant_id = args[1]
        if "from rag_claim_chains" in sql:
            return [chain for chain in self.chains if chain["tenant_id"] == tenant_id]
        if "from rag_claims" in sql:
            return [claim for claim in self.claims.values() if claim["tenant_id"] == tenant_id]
        return []

    async def fetchrow(self, *args: Any) -> dict[str, Any] | None:
        sql = str(args[0]).lower()
        tenant_id = args[1]
        if "from rag_claims" in sql:
            claim_id = args[2] if len(args) > 2 else None
            row = self.claims.get(str(claim_id)) if claim_id is not None else None
            return row if row and row["tenant_id"] == tenant_id else None
        return None


class FakeAcquire(AbstractAsyncContextManager[FakeConnection]):
    def __init__(self, connection: FakeConnection) -> None:
        self.connection = connection

    async def __aenter__(self) -> FakeConnection:
        return self.connection

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        return None


class FakePool:
    def __init__(self) -> None:
        self.connection = FakeConnection()

    def acquire(self) -> FakeAcquire:
        return FakeAcquire(self.connection)


def _configure_app(monkeypatch: Any, main_module: Any, pool: FakePool) -> None:
    config = RAGConfig(default_tenant_id="default")
    monkeypatch.setattr(main_module, "get_settings", lambda: config)
    main_module._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, "tenant-a": {}}
    )
    main_module.app.dependency_overrides[main_module.get_db_pool] = lambda: pool


def _clear_app(main_module: Any) -> None:
    main_module.app.dependency_overrides.clear()
    cast(Any, main_module)._policy_service = None


def _client(monkeypatch: Any, pool: FakePool) -> tuple[Any, TestClient]:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main, pool)
    return main, TestClient(main.app)


def test_claim_detail_returns_empty_chain_summary(monkeypatch: Any) -> None:
    pool = FakePool()
    main, client = _client(monkeypatch, pool)

    try:
        response = client.get("/v1/provenance/claims/claim-current", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert response.status_code == 200
    summary = response.json()["claim"]["chain_summary"]
    assert summary == {
        "current_claim_id": "claim-current",
        "lifecycle_status": "active",
        "superseded_by": None,
        "disputed_by": [],
        "invalidated_by": [],
        "incoming": [],
        "outgoing": [],
        "depth": 2,
        "has_more": False,
        "next_cursor": None,
    }


def test_claim_detail_returns_single_chain_summary(monkeypatch: Any) -> None:
    pool = FakePool()
    pool.connection.claims["claim-old"] = _claim_row("claim-old")
    pool.connection.chains.append(
        _chain_row(
            "chain-001",
            "claim-current",
            "claim-old",
            "supersedes",
            minutes_old=1,
            metadata={"reason": "reviewed replacement", "hidden_evidence_spans": ["secret span"]},
        )
    )
    main, client = _client(monkeypatch, pool)

    try:
        response = client.get("/v1/provenance/claims/claim-old", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert response.status_code == 200
    summary = response.json()["claim"]["chain_summary"]
    assert summary["lifecycle_status"] == "superseded"
    assert summary["current_claim_id"] == "claim-current"
    assert summary["superseded_by"] == "claim-current"
    assert summary["incoming"][0]["chain_id"] == "chain-001"
    assert summary["incoming"][0]["metadata"] == {"reason": "reviewed replacement"}


def test_claim_detail_returns_multi_chain_summary_in_deterministic_order(monkeypatch: Any) -> None:
    pool = FakePool()
    for claim_id in ["claim-old", "claim-disputed", "claim-invalidator", "claim-older"]:
        pool.connection.claims[claim_id] = _claim_row(claim_id)
    pool.connection.chains.extend(
        [
            _chain_row("chain-020", "claim-current", "claim-old", "supersedes", minutes_old=2),
            _chain_row("chain-010", "claim-disputed", "claim-old", "contradicts", minutes_old=1),
            _chain_row(
                "chain-005", "claim-invalidator", "claim-old", "invalidates", minutes_old=20
            ),
            _chain_row("chain-030", "claim-old", "claim-older", "supersedes", minutes_old=3),
        ]
    )
    main, client = _client(monkeypatch, pool)

    try:
        response = client.get("/v1/provenance/claims/claim-old", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert response.status_code == 200
    summary = response.json()["claim"]["chain_summary"]
    assert summary["lifecycle_status"] == "invalidated"
    assert [link["chain_id"] for link in summary["incoming"]] == [
        "chain-005",
        "chain-020",
        "chain-010",
    ]
    assert [link["chain_id"] for link in summary["outgoing"]] == ["chain-030"]
    assert summary["disputed_by"] == ["claim-disputed"]
    assert summary["invalidated_by"] == ["claim-invalidator"]


def test_claim_detail_caps_chain_traversal_with_cursor(monkeypatch: Any) -> None:
    pool = FakePool()
    for index in range(55):
        claim_id = f"claim-target-{index:02d}"
        pool.connection.claims[claim_id] = _claim_row(claim_id)
        pool.connection.chains.append(
            _chain_row(
                f"chain-{index:03d}",
                "claim-current",
                claim_id,
                "supersedes",
                minutes_old=index,
            )
        )
    main, client = _client(monkeypatch, pool)

    try:
        first = client.get("/v1/provenance/claims/claim-current", headers=TENANT_HEADERS)
        second = client.get("/v1/provenance/claims/claim-current?cursor=50", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert first.status_code == 200
    first_summary = first.json()["claim"]["chain_summary"]
    assert len(first_summary["outgoing"]) == 50
    assert first_summary["has_more"] is True
    assert first_summary["next_cursor"] == "50"
    assert first_summary["outgoing"][0]["chain_id"] == "chain-000"
    assert second.status_code == 200
    second_summary = second.json()["claim"]["chain_summary"]
    assert len(second_summary["outgoing"]) == 5
    assert second_summary["has_more"] is False
    assert second_summary["next_cursor"] is None
    assert second_summary["outgoing"][0]["chain_id"] == "chain-050"

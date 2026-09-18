"""Candidate fact ingestion review queue API tests."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import uuid
from contextlib import AbstractAsyncContextManager
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import asyncpg
import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.contracts import ArtifactKind, EvidenceLink, SpanOffsets
from triple_hybrid_rag.graph.fact_promotion import (
    CandidateFactRecord,
    CandidateFactStatus,
    stable_candidate_fact_id,
)
from triple_hybrid_rag.graph.fact_promotion_db import AsyncPostgresGraphFactStore
from triple_hybrid_rag.policy import TenantPolicyService
from triple_hybrid_rag.tenant import TenantScopedPool

TENANT_HEADERS = {
    "X-Tenant-ID": "tenant-a",
    "X-Subject-ID": "alice",
    "X-Subject-Tenants": "tenant-a",
}
TENANT_OWNER_HEADERS = {**TENANT_HEADERS, "X-Subject-Roles": "owner"}
FACT_ID = "candidate-1"
OBJECT_FACT_ID = "candidate-object-1"
DOCUMENT_ID = uuid.UUID("00000000-0000-0000-0000-000000000101")
CHUNK_ID = uuid.UUID("00000000-0000-0000-0000-000000000201")


def _live_dsn() -> str:
    if os.getenv("THR_RUN_LIVE_REVIEW_QUEUE") != "1":
        pytest.skip("set THR_RUN_LIVE_REVIEW_QUEUE=1 to run live review queue API tests")
    dsn = os.getenv("THR_COMPLETION_DATABASE_URL")
    if not dsn:
        pytest.skip("set THR_COMPLETION_DATABASE_URL to the synthetic 55439 database")
    assert dsn is not None
    if ":55439/" not in dsn:
        pytest.skip("review queue API live test only runs against synthetic 55439 database")
    return dsn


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
    spec = importlib.util.spec_from_file_location("dashboard_backend_review_queue", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _candidate_row(
    status: str = "review_required",
    metadata: dict[str, Any] | None = None,
    *,
    fact_id: str = FACT_ID,
    tenant_id: str = "tenant-a",
    subject: str = "Acme",
    predicate: str = "RELATED_TO",
    object_value: str = "Project Atlas",
    canonical_subject: str = "acme",
    canonical_predicate: str = "RELATED_TO",
    canonical_object: str = "project atlas",
) -> dict[str, Any]:
    now = datetime(2026, 5, 6, 12, 0, 0, tzinfo=UTC)
    return {
        "fact_id": fact_id,
        "tenant_id": tenant_id,
        "document_id": DOCUMENT_ID,
        "owner_id": fact_id,
        "fact_text": f"{subject} {predicate} {object_value}",
        "subject": subject,
        "predicate": predicate,
        "object_value": object_value,
        "confidence": 0.91,
        "extractor_id": "entity-relation-extractor",
        "status": status,
        "canonical_subject": canonical_subject,
        "canonical_predicate": canonical_predicate,
        "canonical_object": canonical_object,
        "promoted_relation_id": None,
        "review_required": status == "review_required",
        "reviewed_by": None,
        "reviewed_at": None,
        "metadata": metadata or {"evidence_ids": ["ev-1", "ev-2"]},
        "created_at": now,
        "updated_at": now,
    }


def _evidence_row(
    evidence_id: str,
    owner_id: str,
    owner_type: str,
    chunk_id: uuid.UUID,
    *,
    document_id: uuid.UUID = DOCUMENT_ID,
) -> dict[str, Any]:
    quote = "Alice works at Acme Corp."
    return {
        "evidence_id": evidence_id,
        "tenant_id": "tenant-a",
        "owner_type": owner_type,
        "owner_id": owner_id,
        "document_id": document_id,
        "chunk_id": chunk_id,
        "occurrence_id": f"occ-{evidence_id}",
        "page_start": 1,
        "page_end": 1,
        "char_start": 0,
        "char_end": len(quote),
        "weight": 0.88,
        "extractor_id": "entity-relation-extractor",
        "model_id": "local-test-model",
        "provider": "local-test",
        "provider_version": "v1",
        "citation_label": f"[{evidence_id}]",
        "metadata": {"quote": quote},
        "chunk_text": quote,
        "content_hash": f"checksum-{evidence_id}",
        "source_file_name": "people.md",
        "source_title": "People notes",
        "created_at": datetime(2026, 5, 6, 12, 0, 0, tzinfo=UTC),
    }


def _claim_row(owner_id: str, claim_id: str = "claim-1") -> dict[str, Any]:
    now = datetime(2026, 5, 6, 12, 0, 0, tzinfo=UTC)
    return {
        "claim_id": claim_id,
        "tenant_id": "tenant-a",
        "claim_text": "Alice WORKS_AT Acme Corp",
        "normalized_claim_text": "alice works_at acme corp",
        "source_document_id": DOCUMENT_ID,
        "source_chunk_id": CHUNK_ID,
        "source_span_id": "candidate-span-1",
        "evidence_ids": ["ev-object-1"],
        "source_checksum": "checksum-1",
        "extractor_id": "entity-relation-extractor",
        "extractor_version": "candidate-fact-v1",
        "compiler_model": "model-1",
        "model_id": "model-1",
        "provider": "local-heuristic",
        "provider_version": "heuristic-fallback-v1",
        "extraction_strategy": "relation_extraction",
        "confidence": 0.88,
        "review_status": "pending_review",
        "supersedes_claim_id": None,
        "contradicts_claim_id": None,
        "metadata": {"candidate_fact_id": owner_id},
        "created_at": now,
        "updated_at": now,
        "owner_id": owner_id,
    }


class FakeTransaction(AbstractAsyncContextManager[None]):
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        return None


class FakeConnection:
    def __init__(self) -> None:
        self.rows: dict[str, dict[str, Any]] = {FACT_ID: _candidate_row()}
        self.fetch_calls: list[tuple[Any, ...]] = []
        self.fetchrow_calls: list[tuple[Any, ...]] = []
        self.execute_calls: list[tuple[Any, ...]] = []
        self.claim_rows: dict[str, dict[str, Any]] = {}
        self.evidence_rows: dict[str, dict[str, Any]] = {
            "ev-1": _evidence_row("ev-1", FACT_ID, "candidate_fact", CHUNK_ID),
            "ev-2": _evidence_row(
                "ev-2",
                FACT_ID,
                "candidate_fact",
                uuid.UUID("00000000-0000-0000-0000-000000000202"),
                document_id=uuid.UUID("00000000-0000-0000-0000-000000000102"),
            ),
            "ev-object-1": _evidence_row("ev-object-1", OBJECT_FACT_ID, "relation", CHUNK_ID),
        }
        self.audit_events: list[dict[str, Any]] = []
        self.relation_inserts: list[str] = []
        self.evidence_count = 2
        self.source_count = 2

    def transaction(self) -> FakeTransaction:
        return FakeTransaction()

    async def fetch(self, *args: Any) -> list[dict[str, Any]]:
        self.fetch_calls.append(args)
        sql = str(args[0]).lower()
        if "from rag_claim_chains" in sql:
            return []
        if "from rag_evidence_links" in sql:
            tenant_id = args[1]
            evidence_ids = {str(evidence_id) for evidence_id in args[2]}
            return [
                row
                for row in self.evidence_rows.values()
                if row["tenant_id"] == tenant_id and row["evidence_id"] in evidence_ids
            ]
        if "from rag_claim_links" in sql:
            tenant_id = args[1]
            owner_ids = {str(owner_id) for owner_id in args[3]}
            return [
                row
                for row in self.claim_rows.values()
                if row["tenant_id"] == tenant_id and row["owner_id"] in owner_ids
            ]
        if "from rag_candidate_facts" not in sql:
            return []
        tenant_id = args[1]
        rows = [row for row in self.rows.values() if row["tenant_id"] == tenant_id]
        for value in args[2:-1]:
            if isinstance(value, list):
                rows = [row for row in rows if row["status"] in value]
            elif value in {
                "candidate_pending",
                "review_required",
                "approved",
                "rejected",
                "promoted",
                "conflict_detected",
                "superseded",
                "invalidated",
                "deleted",
            }:
                rows = [row for row in rows if row["status"] == value]
            elif isinstance(value, str) and value == value.upper() and "canonical_predicate" in sql:
                rows = [row for row in rows if row["canonical_predicate"] == value]
            elif isinstance(value, str) and "canonical_object" in sql:
                rows = [
                    row
                    for row in rows
                    if row["canonical_subject"] == value or row["canonical_object"] == value
                ]
        return rows

    async def fetchrow(self, *args: Any) -> dict[str, Any] | None:
        self.fetchrow_calls.append(args)
        sql = str(args[0]).lower()
        if "count(*) as evidence_count" in sql:
            return {"evidence_count": self.evidence_count, "source_count": self.source_count}
        if "from rag_documents" in sql:
            tenant_id = args[1] if len(args) > 1 else None
            document_id = args[2] if len(args) > 2 else None
            if tenant_id == "tenant-a" and document_id == DOCUMENT_ID:
                return {"id": DOCUMENT_ID}
            return None
        if "from rag_entities" in sql:
            tenant_id = args[1] if len(args) > 1 else None
            if tenant_id != "tenant-a":
                return None
            if "and id =" in sql:
                return {"id": uuid.UUID(str(args[2]))}
            canonical = str(args[2])
            return {"id": uuid.uuid5(uuid.NAMESPACE_URL, f"entity:{canonical}")}
        if "insert into rag_entities" in sql:
            name = str(args[4])
            return {"id": uuid.uuid5(uuid.NAMESPACE_URL, f"entity:{name}")}
        if "select id from rag_relations" in sql:
            relation_id = self.rows[FACT_ID].get("promoted_relation_id")
            return {"id": relation_id} if relation_id else None
        if "update rag_candidate_facts" in sql:
            is_promotion = "promoted_relation_id = $2" in sql
            fact_id = args[6] if is_promotion else args[5]
            row = self.rows[fact_id]
            status_precondition_index = 7 if is_promotion else 6
            updated_at_precondition_index = 8 if is_promotion else 7
            if (
                f"status = ${status_precondition_index}" in sql
                and row["status"] != args[status_precondition_index]
            ):
                return None
            if (
                f"coalesce(updated_at, created_at) = ${status_precondition_index}" in sql
                and row["updated_at"] != args[status_precondition_index]
            ):
                return None
            if (
                f"coalesce(updated_at, created_at) = ${updated_at_precondition_index}" in sql
                and row["updated_at"] != args[updated_at_precondition_index]
            ):
                return None
            if is_promotion:
                row["status"] = args[1]
                row["promoted_relation_id"] = uuid.UUID(str(args[2]))
                row["reviewed_by"] = args[3]
                row["metadata"] = json.loads(args[4])
            else:
                row["status"] = args[1]
                row["reviewed_by"] = args[2]
                row["metadata"] = json.loads(args[3])
            row["review_required"] = False
            row["reviewed_at"] = datetime(2026, 5, 6, 12, 1, 0, tzinfo=UTC)
            row["updated_at"] = datetime(2026, 5, 6, 12, 1, 0, tzinfo=UTC)
            return row
        if "from rag_candidate_facts" in sql:
            tenant_id = args[1] if len(args) > 1 else None
            fact_id = args[2] if len(args) > 2 else None
            if fact_id is None:
                return None
            candidate_row = self.rows.get(fact_id)
            if candidate_row is None or candidate_row["tenant_id"] != tenant_id:
                return None
            return candidate_row
        if "from rag_claims" in sql:
            return {"review_status": "pending_review", "metadata": {}}
        return None

    async def execute(self, *args: Any) -> str:
        self.execute_calls.append(args)
        sql = str(args[0]).lower()
        if "insert into rag_audit_events" in sql:
            self.audit_events.append(json.loads(args[7]))
        if "insert into rag_relations" in sql:
            relation_id = str(args[1])
            if relation_id not in self.relation_inserts:
                self.relation_inserts.append(relation_id)
        return "INSERT 0 1"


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
    config = cast(Any, RAGConfig)(
        _env_file=None, rag_config_toml_path="", default_tenant_id="default"
    )
    monkeypatch.setattr(main_module, "get_settings", lambda: config)
    main_module._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, "tenant-a": {}}
    )
    main_module.app.dependency_overrides[main_module.get_db_pool] = lambda: pool
    main_module.app.state.allow_header_auth_fallback = True


def _clear_app(main_module: Any) -> None:
    main_module.app.dependency_overrides.clear()
    cast(Any, main_module)._policy_service = None
    main_module.app.state.allow_header_auth_fallback = False


def test_review_queue_list_detail_and_openapi_paths(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    _configure_app(monkeypatch, main, pool)
    client = TestClient(main.app)

    try:
        listed = client.get(
            "/v1/ingestion/review/candidate-facts",
            params={"status": "review_required", "entity": "Acme", "relation_type": "RELATED_TO"},
            headers=TENANT_HEADERS,
        )
        detail = client.get(
            f"/v1/ingestion/review/candidate-facts/{FACT_ID}", headers=TENANT_HEADERS
        )
        paths = main.app.openapi()["paths"]
    finally:
        _clear_app(main)

    assert listed.status_code == 200
    listed_fact = listed.json()["candidate_facts"][0]
    assert listed_fact["fact_id"] == FACT_ID
    assert listed_fact["evidence_fingerprint"]
    assert listed_fact["source_count"] == 2
    assert listed_fact["independent_evidence_count"] == 2
    assert listed_fact["promotion_policy"]["name"] == "corroborated_v1"
    assert listed_fact["metadata"]["evidence_fingerprint"] == listed_fact["evidence_fingerprint"]
    assert listed_fact["metadata"]["source_count"] == 2
    assert [item["owner_type"] for item in listed_fact["metadata"]["evidence_links"]] == [
        "relation",
        "relation",
    ]
    assert detail.status_code == 200
    detail_fact = detail.json()["candidate_fact"]
    assert detail_fact["tenant_id"] == "tenant-a"
    assert detail_fact["evidence_fingerprint"] == listed_fact["evidence_fingerprint"]
    assert detail_fact["source_count"] == 2
    assert "/v1/ingestion/review/candidate-facts" in paths
    assert "/v1/ingestion/review/candidate-facts/{fact_id}/approve" in paths
    assert "/v1/ingestion/review/candidate-facts/{fact_id}/promote" in paths
    assert "/v1/review/queue" in paths
    assert "/v1/review/decide" in paths


def test_short_review_queue_endpoint_lists_only_human_review_items(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    pool.connection.rows["candidate-pending"] = _candidate_row(
        status="candidate_pending", fact_id="candidate-pending"
    )
    _configure_app(monkeypatch, main, pool)
    client = TestClient(main.app)

    try:
        response = client.get("/v1/review/queue", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert response.status_code == 200
    body = response.json()["candidate_facts"]
    assert [fact["fact_id"] for fact in body] == [FACT_ID]
    assert body[0]["tenant_id"] == "tenant-a"
    assert body[0]["evidence_fingerprint"]
    assert body[0]["source_count"] == 2
    assert body[0]["promotion_policy"]["name"] == "corroborated_v1"


def test_short_review_queue_endpoint_returns_empty_state(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    pool.connection.rows.clear()
    _configure_app(monkeypatch, main, pool)
    client = TestClient(main.app)

    try:
        response = client.get("/v1/review/queue", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert response.status_code == 200
    assert response.json() == {"candidate_facts": []}


def test_review_approve_route_uses_runtime_seam_and_preserves_metadata_offline(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    _configure_app(monkeypatch, main, pool)
    observed: dict[str, Any] = {}

    async def fake_transition(**kwargs: Any) -> dict[str, Any]:
        observed.update(kwargs)
        return {
            "candidate_fact": {
                "fact_id": kwargs["fact_id"],
                "tenant_id": kwargs["tenant_id"],
                "status": kwargs["new_status"],
                "reviewed_by": kwargs["reviewed_by"],
                "metadata": {
                    "source_span_id": "span-api-approve",
                    "review_reason": kwargs["reason"],
                    "override": {"reason": kwargs["override_reason"]},
                },
            }
        }

    monkeypatch.setattr(main, "_review_transition", fake_transition)
    client = TestClient(main.app)

    try:
        response = client.post(
            f"/v1/ingestion/review/candidate-facts/{FACT_ID}/approve",
            json={
                "reason": "manual source review",
                "reviewed_by": "mallory",
                "expected_status": "review_required",
                "override_reason": "reviewed source quote",
            },
            headers=TENANT_OWNER_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    body = response.json()["candidate_fact"]
    assert body["status"] == "approved"
    assert body["reviewed_by"] == "alice"
    assert body["metadata"]["source_span_id"] == "span-api-approve"
    assert observed == {
        "fact_id": FACT_ID,
        "tenant_id": "tenant-a",
        "new_status": "approved",
        "reviewed_by": "alice",
        "reason": "manual source review",
        "expected_status": "review_required",
        "override_reason": "reviewed source quote",
        "expected_fingerprint": None,
    }


def test_short_review_decide_forwards_override_reason_offline(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    _configure_app(monkeypatch, main, pool)
    observed: dict[str, Any] = {}

    async def fake_transition(**kwargs: Any) -> dict[str, Any]:
        observed.update(kwargs)
        return {
            "candidate_fact": {
                "fact_id": kwargs["fact_id"],
                "tenant_id": kwargs["tenant_id"],
                "status": kwargs["new_status"],
                "reviewed_by": kwargs["reviewed_by"],
            }
        }

    monkeypatch.setattr(main, "_review_transition", fake_transition)
    client = TestClient(main.app)

    try:
        response = client.post(
            "/v1/review/decide",
            json={
                "fact_id": FACT_ID,
                "decision": "approve",
                "reason": "manual source review",
                "override_reason": "reviewed source quote",
                "expected_fingerprint": "fingerprint-v1",
            },
            headers=TENANT_OWNER_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    assert observed == {
        "fact_id": FACT_ID,
        "tenant_id": "tenant-a",
        "new_status": "approved",
        "reviewed_by": "alice",
        "reason": "manual source review",
        "override_reason": "reviewed source quote",
        "expected_fingerprint": "fingerprint-v1",
    }


def test_review_reject_route_expected_status_conflict_offline(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    _configure_app(monkeypatch, main, pool)
    observed: dict[str, Any] = {}

    async def fake_transition(**kwargs: Any) -> dict[str, Any]:
        observed.update(kwargs)
        raise HTTPException(
            status_code=409,
            detail={
                "reason": "precondition_failed",
                "expected": kwargs["expected_status"],
                "actual": "approved",
            },
        )

    monkeypatch.setattr(main, "_review_transition", fake_transition)
    client = TestClient(main.app)

    try:
        response = client.post(
            f"/v1/ingestion/review/candidate-facts/{FACT_ID}/reject",
            json={"reason": "unsupported", "expected_status": "review_required"},
            headers=TENANT_OWNER_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 409
    assert response.json()["detail"] == {
        "reason": "precondition_failed",
        "expected": "review_required",
        "actual": "approved",
    }
    assert observed == {
        "fact_id": FACT_ID,
        "tenant_id": "tenant-a",
        "new_status": "rejected",
        "reviewed_by": "alice",
        "reason": "unsupported",
        "expected_status": "review_required",
        "expected_fingerprint": None,
    }


def test_review_transition_route_auth_blocks_before_runtime_offline(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    _configure_app(monkeypatch, main, pool)
    called = False

    async def fake_transition(**_kwargs: Any) -> dict[str, Any]:
        nonlocal called
        called = True
        return {"candidate_fact": {"fact_id": FACT_ID}}

    monkeypatch.setattr(main, "_review_transition", fake_transition)
    client = TestClient(main.app)
    forbidden_headers = {
        "X-Tenant-ID": "tenant-a",
        "X-Subject-ID": "alice",
        "X-Subject-Tenants": "other-tenant",
    }

    try:
        response = client.post(
            f"/v1/ingestion/review/candidate-facts/{FACT_ID}/approve",
            json={"reason": "reviewed"},
            headers=forbidden_headers,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 403
    assert response.json()["detail"]["reason"] == "subject_tenant_not_allowed"
    assert called is False


def _real_headers(tenant_id: str) -> dict[str, str]:
    return {
        "X-Tenant-ID": tenant_id,
        "X-Subject-ID": "alice",
        "X-Subject-Tenants": tenant_id,
    }


def _real_evidence(tenant_id: str, evidence_id: str, source: str) -> EvidenceLink:
    quote = f"Acme relation evidence {source}."
    return EvidenceLink(
        evidence_id=evidence_id,
        tenant_id=tenant_id,
        owner_type=ArtifactKind.RELATION,
        owner_id=f"owner:{evidence_id}",
        document_id=f"doc:{source}",
        chunk_id=f"chunk:{source}",
        span_offsets=SpanOffsets(page_start=1, page_end=1, char_start=0, char_end=len(quote)),
        weight=0.9,
        extractor_id="entity-relation-extractor",
        model_id="local-test-model",
        provider="local-test",
        provider_version="v1",
        citation_label=f"[{evidence_id}]",
        created_at=datetime(2026, 5, 6, 12, 0, 0, tzinfo=UTC),
        metadata={"quote": quote, "source_uri": f"fixture://{tenant_id}/{source}"},
    )


def _real_candidate(
    tenant_id: str,
    source: str,
    evidence_links: list[EvidenceLink],
    *,
    status: CandidateFactStatus = CandidateFactStatus.REVIEW_REQUIRED,
    subject: str = "Acme Corp",
    predicate: str = "RELATED_TO",
    object_value: str = "Project Atlas",
) -> CandidateFactRecord:
    return CandidateFactRecord(
        fact_id=stable_candidate_fact_id(
            tenant_id=tenant_id,
            subject=subject,
            predicate=predicate,
            object_value=object_value,
            chunk_id=source,
        ),
        tenant_id=tenant_id,
        document_id=f"doc:{source}",
        chunk_id=f"chunk:{source}",
        subject=subject,
        predicate=predicate,
        object_value=object_value,
        confidence=0.91,
        evidence_links=evidence_links,
        extractor_id="entity-relation-extractor",
        extractor_version="candidate-fact-v1",
        model_id="local-test-model",
        provider="local-test",
        provider_version="v1",
        status=status,
        review_required=status == CandidateFactStatus.REVIEW_REQUIRED,
        metadata={"source_span_id": f"span:{source}"},
    )


def _configure_real_app(monkeypatch: Any, main_module: Any, raw_pool: Any) -> None:
    config = cast(Any, RAGConfig)(
        _env_file=None, rag_config_toml_path="", default_tenant_id="default"
    )
    monkeypatch.setattr(main_module, "get_settings", lambda: config)
    main_module._db_pool = None
    main_module._policy_service = TenantPolicyService(config=config, tenant_configs={})
    main_module.app.dependency_overrides[main_module.get_db_pool] = lambda: raw_pool
    main_module.app.state.allow_header_auth_fallback = True


@pytest.mark.integration
@pytest.mark.asyncio
async def test_review_approve_override_preserves_actor_and_metadata_pg(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    raw_pool = await asyncpg.create_pool(_live_dsn(), min_size=1, max_size=2)
    tenant_id = f"api-review-approve-{uuid.uuid4().hex}"
    _configure_real_app(monkeypatch, main, raw_pool)
    store = AsyncPostgresGraphFactStore(TenantScopedPool(raw_pool, tenant_id))
    candidate = _real_candidate(tenant_id, "api-approve-no-evidence", [])
    candidate.metadata.update(
        {
            "source_span_id": "span-api-approve",
            "provenance": {"document_id": str(DOCUMENT_ID)},
        }
    )
    await store.save_candidate(candidate)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=main.app), base_url="http://testserver"
        ) as client:
            blocked = await client.post(
                f"/v1/ingestion/review/candidate-facts/{candidate.fact_id}/approve",
                json={"reason": "looks good", "reviewed_by": "mallory"},
                headers=_real_headers(tenant_id),
            )
            approved = await client.post(
                f"/v1/ingestion/review/candidate-facts/{candidate.fact_id}/approve",
                json={"reason": "manual source review", "override_reason": "reviewed source quote"},
                headers=_real_headers(tenant_id),
            )
    finally:
        _clear_app(main)
        await raw_pool.close()

    assert blocked.status_code == 409
    assert blocked.json()["detail"] == {
        "reason": "override_required",
        "failed_gates": ["missing_evidence", "needs_corroboration"],
    }
    assert approved.status_code == 200, approved.text
    body = approved.json()["candidate_fact"]
    assert body["status"] == "approved"
    assert body["reviewed_by"] == "alice"
    assert body["metadata"]["source_span_id"] == "span-api-approve"
    assert body["metadata"]["provenance"] == {"document_id": str(DOCUMENT_ID)}
    assert body["metadata"]["review_reason"] == "manual source review"
    assert body["metadata"]["override"] == {
        "reason": "reviewed source quote",
        "failed_gates": ["missing_evidence", "needs_corroboration"],
    }


@pytest.mark.integration
@pytest.mark.asyncio
async def test_review_reject_is_terminal_and_expected_status_blocks_pg(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    raw_pool = await asyncpg.create_pool(_live_dsn(), min_size=1, max_size=2)
    tenant_id = f"api-review-reject-{uuid.uuid4().hex}"
    _configure_real_app(monkeypatch, main, raw_pool)
    store = AsyncPostgresGraphFactStore(TenantScopedPool(raw_pool, tenant_id))
    stale_candidate = _real_candidate(
        tenant_id,
        "api-stale",
        [
            _real_evidence(tenant_id, f"ev-stale-a-{uuid.uuid4().hex}", "stale-a"),
            _real_evidence(tenant_id, f"ev-stale-b-{uuid.uuid4().hex}", "stale-b"),
        ],
    )
    reject_candidate = _real_candidate(
        tenant_id,
        "api-reject",
        [
            _real_evidence(tenant_id, f"ev-reject-a-{uuid.uuid4().hex}", "reject-a"),
            _real_evidence(tenant_id, f"ev-reject-b-{uuid.uuid4().hex}", "reject-b"),
        ],
    )
    await store.save_candidate(stale_candidate)
    await store.save_candidate(reject_candidate)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=main.app), base_url="http://testserver"
        ) as client:
            stale = await client.post(
                f"/v1/ingestion/review/candidate-facts/{stale_candidate.fact_id}/approve",
                json={"reason": "reviewed", "expected_status": "candidate_pending"},
                headers=_real_headers(tenant_id),
            )
            rejected = await client.post(
                f"/v1/ingestion/review/candidate-facts/{reject_candidate.fact_id}/reject",
                json={"reason": "unsupported", "expected_status": "review_required"},
                headers=_real_headers(tenant_id),
            )
            repeated = await client.post(
                f"/v1/ingestion/review/candidate-facts/{reject_candidate.fact_id}/approve",
                json={"reason": "try again"},
                headers=_real_headers(tenant_id),
            )
    finally:
        _clear_app(main)
        await raw_pool.close()

    assert stale.status_code == 409
    assert stale.json()["detail"] == {
        "reason": "precondition_failed",
        "expected": "candidate_pending",
        "actual": "review_required",
    }
    assert rejected.status_code == 200, rejected.text
    assert rejected.json()["candidate_fact"]["status"] == "rejected"
    assert rejected.json()["candidate_fact"]["reviewed_by"] == "alice"
    assert repeated.status_code == 409
    assert repeated.json()["detail"]["reason"] == "terminal_status"

    verify_pool = await asyncpg.create_pool(_live_dsn(), min_size=1, max_size=2)
    try:
        restarted = AsyncPostgresGraphFactStore(TenantScopedPool(verify_pool, tenant_id))
        stale_reloaded = await restarted.get_candidate(stale_candidate.fact_id)
        reject_reloaded = await restarted.get_candidate(reject_candidate.fact_id)
        assert stale_reloaded is not None
        assert stale_reloaded.status == CandidateFactStatus.REVIEW_REQUIRED
        assert reject_reloaded is not None
        assert reject_reloaded.status == CandidateFactStatus.REJECTED
    finally:
        await verify_pool.close()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_review_routes_enforce_header_membership_before_transition_pg(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    raw_pool = await asyncpg.create_pool(_live_dsn(), min_size=1, max_size=2)
    tenant_id = f"api-review-auth-{uuid.uuid4().hex}"
    _configure_real_app(monkeypatch, main, raw_pool)
    store = AsyncPostgresGraphFactStore(TenantScopedPool(raw_pool, tenant_id))
    candidate = _real_candidate(
        tenant_id,
        "api-auth",
        [
            _real_evidence(tenant_id, f"ev-auth-a-{uuid.uuid4().hex}", "auth-a"),
            _real_evidence(tenant_id, f"ev-auth-b-{uuid.uuid4().hex}", "auth-b"),
        ],
    )
    await store.save_candidate(candidate)
    forbidden_headers = {
        "X-Tenant-ID": tenant_id,
        "X-Subject-ID": "alice",
        "X-Subject-Tenants": "other-tenant",
    }
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=main.app), base_url="http://testserver"
        ) as client:
            forbidden = await client.post(
                f"/v1/ingestion/review/candidate-facts/{candidate.fact_id}/reject",
                json={"reason": "unsupported"},
                headers=forbidden_headers,
            )
    finally:
        _clear_app(main)
        await raw_pool.close()

    assert forbidden.status_code == 403
    assert forbidden.json()["detail"]["reason"] == "subject_tenant_not_allowed"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_review_promote_without_provenance_does_not_materialize_pg(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    raw_pool = await asyncpg.create_pool(_live_dsn(), min_size=1, max_size=2)
    tenant_id = f"api-review-no-prov-{uuid.uuid4().hex}"
    _configure_real_app(monkeypatch, main, raw_pool)
    store = AsyncPostgresGraphFactStore(TenantScopedPool(raw_pool, tenant_id))
    candidate = _real_candidate(
        tenant_id,
        "api-no-prov",
        [],
        status=CandidateFactStatus.APPROVED,
    )
    await store.save_candidate(candidate)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=main.app), base_url="http://testserver"
        ) as client:
            response = await client.post(
                f"/v1/ingestion/review/candidate-facts/{candidate.fact_id}/promote",
                json={"reason": "approved by reviewer", "expected_status": "approved"},
                headers=_real_headers(tenant_id),
            )
    finally:
        _clear_app(main)
        await raw_pool.close()

    assert response.status_code == 409
    assert response.json()["detail"]["reason"] == "promotion_provenance_required"
    verify_pool = await asyncpg.create_pool(_live_dsn(), min_size=1, max_size=2)
    try:
        restarted = AsyncPostgresGraphFactStore(TenantScopedPool(verify_pool, tenant_id))
        reloaded = await restarted.get_candidate(candidate.fact_id)
        assert reloaded is not None
        assert reloaded.status == CandidateFactStatus.APPROVED
        assert reloaded.promoted_relation_id is None
        async with TenantScopedPool(verify_pool, tenant_id).acquire() as conn:
            relation_count = await conn.fetchval(
                """
                SELECT count(*) FROM rag_relations
                WHERE tenant_id = $1 AND metadata->>'graph_fact_promotion' = 'true'
                """,
                tenant_id,
            )
        assert relation_count == 0
    finally:
        await verify_pool.close()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_review_conflict_override_and_promote_keepboth_pg(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    raw_pool = await asyncpg.create_pool(_live_dsn(), min_size=1, max_size=2)
    tenant_id = f"api-review-conflict-{uuid.uuid4().hex}"
    _configure_real_app(monkeypatch, main, raw_pool)
    store = AsyncPostgresGraphFactStore(TenantScopedPool(raw_pool, tenant_id))
    conflict_review = _real_candidate(
        tenant_id,
        "api-conflict-review",
        [
            _real_evidence(tenant_id, f"ev-conflict-review-a-{uuid.uuid4().hex}", "conflict-ra"),
            _real_evidence(tenant_id, f"ev-conflict-review-b-{uuid.uuid4().hex}", "conflict-rb"),
        ],
        status=CandidateFactStatus.CONFLICT_DETECTED,
        subject="Alice",
        predicate="WORKS_FOR",
        object_value="Acme",
    )
    conflict_review.metadata["failed_gates"] = ["conflict_detected"]
    promoted_source = _real_candidate(
        tenant_id,
        "api-conflict-source",
        [
            _real_evidence(tenant_id, f"ev-conflict-source-a-{uuid.uuid4().hex}", "conflict-sa"),
            _real_evidence(tenant_id, f"ev-conflict-source-b-{uuid.uuid4().hex}", "conflict-sb"),
        ],
        status=CandidateFactStatus.APPROVED,
        subject="Bob",
        predicate="WORKS_FOR",
        object_value="Acme",
    )
    conflicting_candidate = _real_candidate(
        tenant_id,
        "api-conflict-candidate",
        [
            _real_evidence(tenant_id, f"ev-conflict-cand-a-{uuid.uuid4().hex}", "conflict-ca"),
            _real_evidence(tenant_id, f"ev-conflict-cand-b-{uuid.uuid4().hex}", "conflict-cb"),
        ],
        status=CandidateFactStatus.APPROVED,
        subject="Bob",
        predicate="WORKS_FOR",
        object_value="Contoso",
    )
    await store.save_candidate(conflict_review)
    await store.save_candidate(promoted_source)
    await store.save_candidate(conflicting_candidate)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=main.app), base_url="http://testserver"
        ) as client:
            blocked = await client.post(
                f"/v1/ingestion/review/candidate-facts/{conflict_review.fact_id}/approve",
                json={"reason": "conflict reviewed"},
                headers=_real_headers(tenant_id),
            )
            approved = await client.post(
                f"/v1/ingestion/review/candidate-facts/{conflict_review.fact_id}/approve",
                json={"reason": "conflict reviewed", "override_reason": "source conflict accepted"},
                headers=_real_headers(tenant_id),
            )
            promoted = await client.post(
                f"/v1/ingestion/review/candidate-facts/{promoted_source.fact_id}/promote",
                json={"reason": "canonical source", "expected_status": "approved"},
                headers=_real_headers(tenant_id),
            )
            conflict = await client.post(
                f"/v1/ingestion/review/candidate-facts/{conflicting_candidate.fact_id}/promote",
                json={"reason": "conflicting source", "expected_status": "approved"},
                headers=_real_headers(tenant_id),
            )
    finally:
        _clear_app(main)
        await raw_pool.close()

    assert blocked.status_code == 409
    assert blocked.json()["detail"]["failed_gates"] == ["conflict_detected"]
    assert approved.status_code == 200, approved.text
    assert approved.json()["candidate_fact"]["status"] == "approved"
    assert approved.json()["candidate_fact"]["metadata"]["override"]["failed_gates"] == [
        "conflict_detected"
    ]
    assert promoted.status_code == 200, promoted.text
    assert conflict.status_code == 409
    assert conflict.json()["detail"]["reason"] == "conflict_detected"
    verify_pool = await asyncpg.create_pool(_live_dsn(), min_size=1, max_size=2)
    try:
        restarted = AsyncPostgresGraphFactStore(TenantScopedPool(verify_pool, tenant_id))
        reloaded = await restarted.get_candidate(conflicting_candidate.fact_id)
        assert reloaded is not None
        assert reloaded.status == CandidateFactStatus.CONFLICT_DETECTED
        assert reloaded.metadata["keep_both"] is True
        assert (
            reloaded.metadata["conflicting_relation_id"]
            == promoted.json()["candidate_fact"]["promoted_relation_id"]
        )
    finally:
        await verify_pool.close()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_review_promote_routes_use_real_graph_service_pg_and_tenant_isolation(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    raw_pool = await asyncpg.create_pool(_live_dsn(), min_size=1, max_size=2)
    tenant_a = f"api-review-a-{uuid.uuid4().hex}"
    tenant_b = f"api-review-b-{uuid.uuid4().hex}"
    _configure_real_app(monkeypatch, main, raw_pool)
    store_a = AsyncPostgresGraphFactStore(TenantScopedPool(raw_pool, tenant_a))
    store_b = AsyncPostgresGraphFactStore(TenantScopedPool(raw_pool, tenant_b))
    candidate_a = _real_candidate(
        tenant_a,
        "api-promote",
        [
            _real_evidence(tenant_a, f"ev-api-a-{uuid.uuid4().hex}", "api-a"),
            _real_evidence(tenant_a, f"ev-api-b-{uuid.uuid4().hex}", "api-b"),
        ],
        status=CandidateFactStatus.APPROVED,
    )
    candidate_b = _real_candidate(
        tenant_b,
        "api-promote",
        [
            _real_evidence(tenant_b, f"ev-api-c-{uuid.uuid4().hex}", "api-c"),
            _real_evidence(tenant_b, f"ev-api-d-{uuid.uuid4().hex}", "api-d"),
        ],
        status=CandidateFactStatus.APPROVED,
    )
    await store_a.save_candidate(candidate_a)
    await store_b.save_candidate(candidate_b)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=main.app), base_url="http://testserver"
        ) as client:
            promoted = await client.post(
                f"/v1/ingestion/review/candidate-facts/{candidate_a.fact_id}/promote",
                json={"reason": "approved by reviewer", "expected_status": "approved"},
                headers=_real_headers(tenant_a),
            )
            repeated = await client.post(
                f"/v1/ingestion/review/candidate-facts/{candidate_a.fact_id}/promote",
                json={"reason": "retry", "expected_status": "promoted"},
                headers=_real_headers(tenant_a),
            )
            cross_tenant = await client.post(
                f"/v1/ingestion/review/candidate-facts/{candidate_a.fact_id}/promote",
                json={"reason": "wrong tenant", "expected_status": "approved"},
                headers=_real_headers(tenant_b),
            )
    finally:
        _clear_app(main)
        await raw_pool.close()

    assert promoted.status_code == 200, promoted.text
    assert repeated.status_code == 200, repeated.text
    first = promoted.json()["candidate_fact"]
    second = repeated.json()["candidate_fact"]
    assert first["status"] == "promoted"
    assert first["reviewed_by"] == "alice"
    assert second["promoted_relation_id"] == first["promoted_relation_id"]
    assert cross_tenant.status_code == 404

    verify_pool = await asyncpg.create_pool(_live_dsn(), min_size=1, max_size=2)
    try:
        restarted_a = AsyncPostgresGraphFactStore(TenantScopedPool(verify_pool, tenant_a))
        restarted_b = AsyncPostgresGraphFactStore(TenantScopedPool(verify_pool, tenant_b))
        reloaded_a = await restarted_a.get_candidate(candidate_a.fact_id)
        reloaded_b = await restarted_b.get_candidate(candidate_b.fact_id)
        assert reloaded_a is not None
        assert reloaded_a.status == CandidateFactStatus.PROMOTED
        assert reloaded_a.promoted_relation_id == first["promoted_relation_id"]
        assert reloaded_b is not None
        assert reloaded_b.status == CandidateFactStatus.APPROVED
        async with TenantScopedPool(verify_pool, tenant_a).acquire() as conn:
            relation_count = await conn.fetchval(
                """
                SELECT count(*) FROM rag_relations
                WHERE tenant_id = $1 AND metadata->>'graph_fact_promotion' = 'true'
                """,
                tenant_a,
            )
            review_audit_count = await conn.fetchval(
                """
                SELECT count(*) FROM rag_audit_events
                WHERE tenant_id = $1 AND resource_id = $2
                  AND metadata->>'contract' = 'graph_fact_promotion.review_audit.v1'
                """,
                tenant_a,
                candidate_a.fact_id,
            )
        assert relation_count == 1
        assert review_audit_count >= 1
    finally:
        await verify_pool.close()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_review_promote_api_rolls_back_late_relation_failure(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    raw_pool = await asyncpg.create_pool(_live_dsn(), min_size=1, max_size=2)
    tenant_id = f"api-review-rollback-{uuid.uuid4().hex}"
    _configure_real_app(monkeypatch, main, raw_pool)
    store = AsyncPostgresGraphFactStore(TenantScopedPool(raw_pool, tenant_id))
    candidate = _real_candidate(
        tenant_id,
        "api-rollback",
        [
            _real_evidence(tenant_id, f"ev-api-rb-a-{uuid.uuid4().hex}", "api-rb-a"),
            _real_evidence(tenant_id, f"ev-api-rb-b-{uuid.uuid4().hex}", "api-rb-b"),
        ],
        status=CandidateFactStatus.APPROVED,
    )
    await store.save_candidate(candidate)
    from triple_hybrid_rag.graph.puppygraph import PostgresCanonicalGraphWriter

    original_create_relation = PostgresCanonicalGraphWriter.create_relation

    async def fail_after_create_relation(self: Any, relation: Any) -> Any:
        await original_create_relation(self, relation)
        raise RuntimeError("late failure after canonical relation write")

    monkeypatch.setattr(PostgresCanonicalGraphWriter, "create_relation", fail_after_create_relation)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=main.app), base_url="http://testserver"
        ) as client:
            with pytest.raises(RuntimeError, match="late failure"):
                await client.post(
                    f"/v1/ingestion/review/candidate-facts/{candidate.fact_id}/promote",
                    json={"reason": "approved by reviewer", "expected_status": "approved"},
                    headers=_real_headers(tenant_id),
                )
    finally:
        _clear_app(main)
        await raw_pool.close()

    verify_pool = await asyncpg.create_pool(_live_dsn(), min_size=1, max_size=2)
    try:
        restarted = AsyncPostgresGraphFactStore(TenantScopedPool(verify_pool, tenant_id))
        reloaded = await restarted.get_candidate(candidate.fact_id)
        assert reloaded is not None
        assert reloaded.status == CandidateFactStatus.APPROVED
        assert reloaded.promoted_relation_id is None
        async with TenantScopedPool(verify_pool, tenant_id).acquire() as conn:
            relation_count = await conn.fetchval(
                """
                SELECT count(*) FROM rag_relations
                WHERE tenant_id = $1 AND metadata->>'graph_fact_promotion' = 'true'
                """,
                tenant_id,
            )
            event_count = await conn.fetchval(
                """
                SELECT count(*) FROM rag_audit_events
                WHERE tenant_id = $1 AND action = 'graph.fact_event.appended'
                """,
                tenant_id,
            )
        assert relation_count == 0
        assert event_count == 0
    finally:
        await verify_pool.close()

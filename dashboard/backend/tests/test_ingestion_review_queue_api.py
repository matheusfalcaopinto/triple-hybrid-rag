"""Candidate fact ingestion review queue API tests."""

from __future__ import annotations

import importlib.util
import json
import sys
import uuid
from contextlib import AbstractAsyncContextManager
from datetime import UTC, datetime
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
FACT_ID = "candidate-1"
OBJECT_FACT_ID = "candidate-object-1"
DOCUMENT_ID = uuid.UUID("00000000-0000-0000-0000-000000000101")
CHUNK_ID = uuid.UUID("00000000-0000-0000-0000-000000000201")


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
            "ev-object-1": {
                "evidence_id": "ev-object-1",
                "tenant_id": "tenant-a",
                "owner_type": "relation",
                "owner_id": OBJECT_FACT_ID,
                "document_id": DOCUMENT_ID,
                "chunk_id": CHUNK_ID,
                "page_start": 1,
                "page_end": 1,
                "char_start": 0,
                "char_end": 26,
                "weight": 0.88,
                "citation_label": "[candidate-1]",
                "metadata": {"quote": "Alice works at Acme Corp."},
                "chunk_text": "Alice works at Acme Corp.",
                "content_hash": "checksum-1",
                "source_file_name": "people.md",
                "source_title": "People notes",
            }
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
            row = self.rows.get(fact_id)
            return row if row and row["tenant_id"] == tenant_id else None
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
    config = RAGConfig(default_tenant_id="default")
    monkeypatch.setattr(main_module, "get_settings", lambda: config)
    main_module._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, "tenant-a": {}}
    )
    main_module.app.dependency_overrides[main_module.get_db_pool] = lambda: pool


def _clear_app(main_module: Any) -> None:
    main_module.app.dependency_overrides.clear()
    cast(Any, main_module)._policy_service = None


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
    assert listed.json()["candidate_facts"][0]["fact_id"] == FACT_ID
    assert detail.status_code == 200
    assert detail.json()["candidate_fact"]["tenant_id"] == "tenant-a"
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
    assert [fact["fact_id"] for fact in response.json()["candidate_facts"]] == [FACT_ID]
    assert response.json()["candidate_facts"][0]["tenant_id"] == "tenant-a"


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


def test_short_review_decide_rejects_and_appends_audit(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    _configure_app(monkeypatch, main, pool)
    client = TestClient(main.app)

    try:
        response = client.post(
            "/v1/review/decide",
            json={"fact_id": FACT_ID, "decision": "reject", "reason": "below source standard"},
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    assert response.json()["candidate_fact"]["status"] == "rejected"
    assert response.json()["candidate_fact"]["reviewed_by"] == "alice"
    assert pool.connection.audit_events[-1]["actor"] == "alice"
    assert pool.connection.audit_events[-1]["to_status"] == "rejected"


def test_review_queue_list_accepts_object_filter_without_losing_tenant_or_status(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    _configure_app(monkeypatch, main, pool)
    client = TestClient(main.app)

    try:
        response = client.get(
            "/v1/ingestion/review/candidate-facts",
            params={"status": "review_required", "object": "Project Atlas"},
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    fact = response.json()["candidate_facts"][0]
    assert fact["tenant_id"] == "tenant-a"
    assert fact["status"] == "review_required"
    assert fact["object_value"] == "Project Atlas"
    assert any("project atlas" in call for call in pool.connection.fetch_calls)


def test_review_queue_entity_filter_matches_mixed_case_object_and_claims(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    pool.connection.rows[OBJECT_FACT_ID] = _candidate_row(
        status="candidate_pending",
        metadata={"claim_ids": ["claim-object-1"], "evidence_ids": ["ev-object-1"]},
        fact_id=OBJECT_FACT_ID,
        subject="Alice",
        predicate="WORKS_AT",
        object_value="Acme Corp",
        canonical_subject="alice",
        canonical_predicate="WORKS_AT",
        canonical_object="acme corp",
    )
    pool.connection.claim_rows["claim-object-1"] = _claim_row(
        owner_id=OBJECT_FACT_ID, claim_id="claim-object-1"
    )
    _configure_app(monkeypatch, main, pool)
    client = TestClient(main.app)

    try:
        response = client.get(
            "/v1/ingestion/review/candidate-facts",
            params={"entity": "acme corp"},
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    facts = response.json()["candidate_facts"]
    object_fact = next(fact for fact in facts if fact["fact_id"] == OBJECT_FACT_ID)
    assert object_fact["object_value"] == "Acme Corp"
    assert object_fact["canonical_object"] == "acme corp"
    assert object_fact["claim_ids"] == ["claim-object-1"]
    assert object_fact["claims"][0]["metadata"] == {"candidate_fact_id": OBJECT_FACT_ID}
    assert object_fact["claims"][0]["evidence_state"] == "linked"
    assert object_fact["claims"][0]["evidence"][0]["evidence_id"] == "ev-object-1"
    assert object_fact["claims"][0]["citations"][0]["label"] == "[candidate-1]"


def test_review_queue_default_status_excludes_terminal_facts_until_filtered(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    pool.connection.rows["candidate-pending"] = _candidate_row(
        status="candidate_pending", fact_id="candidate-pending"
    )
    pool.connection.rows["candidate-rejected"] = _candidate_row(
        status="rejected", fact_id="candidate-rejected"
    )
    pool.connection.rows["candidate-promoted"] = _candidate_row(
        status="promoted", fact_id="candidate-promoted"
    )
    _configure_app(monkeypatch, main, pool)
    client = TestClient(main.app)

    try:
        default_response = client.get(
            "/v1/ingestion/review/candidate-facts", headers=TENANT_HEADERS
        )
        rejected_response = client.get(
            "/v1/ingestion/review/candidate-facts",
            params={"status": "rejected"},
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert default_response.status_code == 200
    default_ids = {fact["fact_id"] for fact in default_response.json()["candidate_facts"]}
    assert "candidate-pending" in default_ids
    assert "candidate-rejected" not in default_ids
    assert "candidate-promoted" not in default_ids
    assert rejected_response.status_code == 200
    assert [fact["fact_id"] for fact in rejected_response.json()["candidate_facts"]] == [
        "candidate-rejected"
    ]


def test_approve_uses_header_actor_and_requires_override_for_failed_gates(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    pool.connection.rows[FACT_ID] = _candidate_row(metadata={"evidence_ids": []})
    pool.connection.evidence_count = 0
    pool.connection.source_count = 0
    _configure_app(monkeypatch, main, pool)
    client = TestClient(main.app)

    try:
        blocked = client.post(
            f"/v1/ingestion/review/candidate-facts/{FACT_ID}/approve",
            json={"reason": "looks good", "reviewed_by": "mallory"},
            headers=TENANT_HEADERS,
        )
        approved = client.post(
            f"/v1/ingestion/review/candidate-facts/{FACT_ID}/approve",
            json={"reason": "manual source review", "override_reason": "reviewed source quote"},
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert blocked.status_code == 409
    assert blocked.json()["detail"]["reason"] == "override_required"
    assert approved.status_code == 200
    body = approved.json()["candidate_fact"]
    assert body["status"] == "approved"
    assert body["reviewed_by"] == "alice"
    assert pool.connection.audit_events[-1]["actor"] == "alice"
    assert pool.connection.audit_events[-1]["override"]["failed_gates"] == [
        "missing_evidence",
        "needs_corroboration",
    ]


def test_reject_is_terminal_without_deleting_candidate(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    _configure_app(monkeypatch, main, pool)
    client = TestClient(main.app)

    try:
        rejected = client.post(
            f"/v1/ingestion/review/candidate-facts/{FACT_ID}/reject",
            json={"reason": "unsupported"},
            headers=TENANT_HEADERS,
        )
        repeated = client.post(
            f"/v1/ingestion/review/candidate-facts/{FACT_ID}/approve",
            json={"reason": "try again"},
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert rejected.status_code == 200
    assert rejected.json()["candidate_fact"]["status"] == "rejected"
    assert FACT_ID in pool.connection.rows
    assert repeated.status_code == 409
    assert repeated.json()["detail"]["reason"] == "terminal_status"


def test_promote_requires_approval_and_is_idempotent(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    pool.connection.rows[FACT_ID] = _candidate_row(status="approved")
    _configure_app(monkeypatch, main, pool)
    client = TestClient(main.app)

    try:
        promoted = client.post(
            f"/v1/ingestion/review/candidate-facts/{FACT_ID}/promote",
            json={"reason": "approved by reviewer"},
            headers=TENANT_HEADERS,
        )
        repeated = client.post(
            f"/v1/ingestion/review/candidate-facts/{FACT_ID}/promote",
            json={"reason": "retry"},
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert promoted.status_code == 200
    assert promoted.json()["candidate_fact"]["status"] == "promoted"
    assert repeated.status_code == 200
    assert (
        repeated.json()["candidate_fact"]["promoted_relation_id"]
        == promoted.json()["candidate_fact"]["promoted_relation_id"]
    )
    assert len(pool.connection.relation_inserts) == 1


def test_stale_precondition_blocks_review_transition(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    _configure_app(monkeypatch, main, pool)
    client = TestClient(main.app)

    try:
        response = client.post(
            f"/v1/ingestion/review/candidate-facts/{FACT_ID}/approve",
            json={"reason": "reviewed", "expected_status": "candidate_pending"},
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 409
    assert response.json()["detail"]["reason"] == "precondition_failed"
    assert pool.connection.rows[FACT_ID]["status"] == "review_required"
    assert pool.connection.audit_events == []


def test_conflict_candidate_requires_override_before_approval(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    pool.connection.rows[FACT_ID] = _candidate_row(
        status="conflict_detected",
        metadata={"evidence_ids": ["ev-1", "ev-2"], "failed_gates": ["conflict_detected"]},
    )
    _configure_app(monkeypatch, main, pool)
    client = TestClient(main.app)

    try:
        blocked = client.post(
            f"/v1/ingestion/review/candidate-facts/{FACT_ID}/approve",
            json={"reason": "conflict reviewed"},
            headers=TENANT_HEADERS,
        )
        approved = client.post(
            f"/v1/ingestion/review/candidate-facts/{FACT_ID}/approve",
            json={"reason": "conflict reviewed", "override_reason": "source conflict accepted"},
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert blocked.status_code == 409
    assert blocked.json()["detail"]["failed_gates"] == ["conflict_detected"]
    assert approved.status_code == 200
    assert approved.json()["candidate_fact"]["status"] == "approved"
    assert pool.connection.audit_events[-1]["override"]["failed_gates"] == ["conflict_detected"]


def test_supersede_is_terminal_without_deleting_or_materializing(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    _configure_app(monkeypatch, main, pool)
    client = TestClient(main.app)

    try:
        superseded = client.post(
            f"/v1/ingestion/review/candidate-facts/{FACT_ID}/supersede",
            json={"reason": "newer candidate exists", "supersedes_fact_id": "candidate-older"},
            headers=TENANT_HEADERS,
        )
        promoted = client.post(
            f"/v1/ingestion/review/candidate-facts/{FACT_ID}/promote",
            json={"reason": "try promote"},
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert superseded.status_code == 200
    assert superseded.json()["candidate_fact"]["status"] == "superseded"
    assert FACT_ID in pool.connection.rows
    assert promoted.status_code == 409
    assert promoted.json()["detail"]["reason"] == "approval_required"
    assert pool.connection.relation_inserts == []

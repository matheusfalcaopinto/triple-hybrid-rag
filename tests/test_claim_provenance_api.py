from __future__ import annotations

import importlib.util
import json
import sys
import uuid
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.policy import TenantPolicyService

TENANT_HEADERS = {
    "X-Tenant-ID": "tenant-a",
    "X-Subject-ID": "alice",
    "X-Subject-Tenants": "tenant-a",
}
CLAIM_ID = "claim_v1:sha256:test"
FACT_ID = "candidate-1"
DOCUMENT_ID = uuid.UUID("00000000-0000-0000-0000-000000000101")
CHUNK_ID = uuid.UUID("00000000-0000-0000-0000-000000000201")
OCCURRENCE_ID = uuid.UUID("00000000-0000-0000-0000-000000000301")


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
    spec = importlib.util.spec_from_file_location("dashboard_backend_claim_api", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.app.state.allow_header_auth_fallback = True
    return module


def _claim_row(claim_id: str = CLAIM_ID, tenant_id: str = "tenant-a") -> dict[str, Any]:
    now = datetime(2026, 5, 6, 12, 0, 0, tzinfo=UTC)
    return {
        "claim_id": claim_id,
        "tenant_id": tenant_id,
        "claim_text": "Acme supports Project Atlas.",
        "normalized_claim_text": "acme supports project atlas.",
        "source_document_id": DOCUMENT_ID,
        "source_chunk_id": CHUNK_ID,
        "source_span_id": "ev-1",
        "occurrence_id": str(OCCURRENCE_ID),
        "evidence_ids": ["ev-1"],
        "source_checksum": "checksum-1",
        "extractor_id": "entity-relation-extractor",
        "extractor_version": "candidate-fact-v1",
        "compiler_model": "gpt-5-nano",
        "model_id": "gpt-5-nano",
        "provider": "openai",
        "provider_version": "chat-completions",
        "extraction_strategy": "relation_extraction",
        "confidence": 0.91,
        "review_status": "pending_review",
        "supersedes_claim_id": None,
        "contradicts_claim_id": None,
        "metadata": {"source": "test"},
        "created_at": now,
        "updated_at": now,
    }


def _candidate_row() -> dict[str, Any]:
    now = datetime(2026, 5, 6, 12, 0, 0, tzinfo=UTC)
    return {
        "fact_id": FACT_ID,
        "tenant_id": "tenant-a",
        "document_id": DOCUMENT_ID,
        "chunk_id": CHUNK_ID,
        "occurrence_id": OCCURRENCE_ID,
        "owner_id": FACT_ID,
        "fact_text": "Acme RELATED_TO Project Atlas",
        "subject": "Acme",
        "predicate": "RELATED_TO",
        "object_value": "Project Atlas",
        "confidence": 0.91,
        "extractor_id": "entity-relation-extractor",
        "status": "review_required",
        "canonical_subject": "acme",
        "canonical_predicate": "RELATED_TO",
        "canonical_object": "project atlas",
        "promoted_relation_id": None,
        "review_required": True,
        "reviewed_by": None,
        "reviewed_at": None,
        "metadata": {"evidence_ids": ["ev-1"], "claim_ids": [CLAIM_ID]},
        "created_at": now,
        "updated_at": now,
    }


class FakeTransaction(AbstractAsyncContextManager[None]):
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        return None


class FakeConnection:
    def __init__(self) -> None:
        self.runtime_config_tenants: list[str] = []
        self.claims: dict[str, dict[str, Any]] = {CLAIM_ID: _claim_row()}
        self.candidate_rows: dict[str, dict[str, Any]] = {FACT_ID: _candidate_row()}
        self.claim_links: dict[str, dict[str, Any]] = {
            f"claim-link:tenant-a:candidate_fact:{FACT_ID}:{CLAIM_ID}:supports": {
                "link_id": f"claim-link:tenant-a:candidate_fact:{FACT_ID}:{CLAIM_ID}:supports",
                "tenant_id": "tenant-a",
                "owner_type": "candidate_fact",
                "owner_id": FACT_ID,
                "claim_id": CLAIM_ID,
                "link_type": "supports",
                "weight": 1.0,
                "metadata": {},
                "created_at": datetime(2026, 5, 6, 12, 0, 0, tzinfo=UTC),
            }
        }
        self.evidence_rows: dict[str, dict[str, Any]] = {
            "ev-1": {
                "evidence_id": "ev-1",
                "tenant_id": "tenant-a",
                "owner_type": "relation",
                "owner_id": FACT_ID,
                "document_id": DOCUMENT_ID,
                "chunk_id": CHUNK_ID,
                "occurrence_id": OCCURRENCE_ID,
                "page_start": 1,
                "page_end": 1,
                "char_start": 0,
                "char_end": 28,
                "weight": 0.91,
                "citation_label": "[candidate-1]",
                "metadata": {"quote": "Acme supports Project Atlas."},
                "chunk_text": "Acme supports Project Atlas. Additional context.",
                "content_hash": "checksum-1",
                "source_file_name": "atlas.md",
                "source_title": "Atlas notes",
            }
        }

    def transaction(self) -> FakeTransaction:
        return FakeTransaction()

    async def execute(self, sql: str, *args: Any) -> str:
        assert sql == "SELECT set_config('app.tenant_id', $1, $2)"
        assert args[1] is True
        return "SELECT 1"

    async def fetch(self, *args: Any) -> list[dict[str, Any]]:
        sql = str(args[0]).lower()
        tenant_id = args[1]
        if "from rag_runtime_config_overrides" in sql:
            self.runtime_config_tenants.append(tenant_id)
            return []
        if "from rag_evidence_links" in sql:
            evidence_ids = set(args[2])
            return [
                row
                for row in self.evidence_rows.values()
                if row["tenant_id"] == tenant_id and row["evidence_id"] in evidence_ids
            ]
        if "from rag_claim_links" in sql:
            owner_ids = set(args[3])
            rows = []
            for link in self.claim_links.values():
                if link["tenant_id"] == tenant_id and link["owner_id"] in owner_ids:
                    public_id = link.get("public_claim_id", link["claim_id"])
                    rows.append({**self.claims[public_id], "owner_id": link["owner_id"]})
            return rows
        if "from rag_claims" in sql:
            return [row for row in self.claims.values() if row["tenant_id"] == tenant_id]
        if "from rag_candidate_facts" in sql:
            return [row for row in self.candidate_rows.values() if row["tenant_id"] == tenant_id]
        return []

    async def fetchrow(self, *args: Any) -> dict[str, Any] | None:
        sql = str(args[0]).lower()
        tenant_id = args[1]
        if "from rag_chunk_occurrences" in sql:
            return (
                {"exists": 1}
                if tuple(args[1:]) == ("tenant-a", OCCURRENCE_ID, DOCUMENT_ID, CHUNK_ID)
                else None
            )
        if "insert into rag_claim_links" in sql:
            link = {
                "link_id": args[1],
                "tenant_id": args[2],
                "owner_type": args[3],
                "owner_id": args[4],
                "claim_id": args[5],
                "public_claim_id": args[9],
                "link_type": args[6],
                "weight": args[7],
                "metadata": json.loads(args[8]),
                "created_at": datetime(2026, 5, 6, 12, 0, 0, tzinfo=UTC),
            }
            self.claim_links[str(link["link_id"])] = link
            return link
        if "insert into rag_claims" in sql:
            row = _claim_row(args[1], args[2])
            row.update(
                {
                    "claim_text": args[3],
                    "normalized_claim_text": args[4],
                    "evidence_ids": args[8],
                    "review_status": args[18],
                    "metadata": json.loads(args[21]),
                    "occurrence_id": args[22],
                }
            )
            self.claims[row["claim_id"]] = row
            return row
        if "from rag_claims" in sql:
            claim_id = args[2] if len(args) > 2 else None
            if claim_id is None:
                return None
            found_claim = self.claims.get(claim_id)
            return found_claim if found_claim and found_claim["tenant_id"] == tenant_id else None
        if "from rag_candidate_facts" in sql:
            fact_id = args[2]
            found_fact = self.candidate_rows.get(fact_id)
            return found_fact if found_fact and found_fact["tenant_id"] == tenant_id else None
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
    config = RAGConfig(_env_file=None, rag_config_toml_path="", default_tenant_id="default")
    monkeypatch.setattr(main_module, "get_settings", lambda: config)
    main_module._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, "tenant-a": {}}
    )
    main_module.app.dependency_overrides[main_module.get_db_pool] = lambda: pool


def _clear_app(main_module: Any) -> None:
    main_module.app.dependency_overrides.clear()
    cast(Any, main_module)._policy_service = None


def test_claim_api_put_get_list_link_and_candidate_detail(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    _configure_app(monkeypatch, main, pool)
    client = TestClient(main.app)
    claim_payload = _claim_row()
    claim_payload.pop("tenant_id")
    claim_payload["source_document_id"] = str(claim_payload["source_document_id"])
    claim_payload["source_chunk_id"] = str(claim_payload["source_chunk_id"])
    claim_payload["created_at"] = claim_payload["created_at"].isoformat()
    claim_payload["updated_at"] = claim_payload["updated_at"].isoformat()

    try:
        put = client.put(
            f"/v1/provenance/claims/{CLAIM_ID}", json=claim_payload, headers=TENANT_HEADERS
        )
        got = client.get(f"/v1/provenance/claims/{CLAIM_ID}", headers=TENANT_HEADERS)
        listed = client.get("/v1/provenance/claims", headers=TENANT_HEADERS)
        linked = client.post(
            f"/v1/provenance/claims/{CLAIM_ID}/links",
            json={"owner_type": "candidate_fact", "owner_id": FACT_ID},
            headers=TENANT_HEADERS,
        )
        candidate = client.get(
            f"/v1/ingestion/review/candidate-facts/{FACT_ID}", headers=TENANT_HEADERS
        )
    finally:
        _clear_app(main)

    assert put.status_code == 200
    assert got.json()["claim"]["claim_id"] == CLAIM_ID
    assert put.json()["claim"]["occurrence_id"] == str(OCCURRENCE_ID)
    assert got.json()["claim"]["occurrence_id"] == str(OCCURRENCE_ID)
    assert got.json()["claim"]["evidence"][0]["occurrence_id"] == str(OCCURRENCE_ID)
    assert got.json()["claim"]["citations"][0]["occurrence_id"] == str(OCCURRENCE_ID)
    assert listed.json()["claims"][0]["tenant_id"] == "tenant-a"
    assert linked.json()["claim_link"]["owner_type"] == "candidate_fact"
    assert candidate.status_code == 200, candidate.text
    assert pool.connection.runtime_config_tenants == ["tenant-a"]
    candidate_fact = candidate.json()["candidate_fact"]
    assert candidate_fact["claim_ids"] == [CLAIM_ID]
    assert candidate_fact["occurrence_id"] == str(OCCURRENCE_ID)
    assert candidate_fact["claims"][0]["claim_id"] == CLAIM_ID
    assert candidate_fact["metadata"]["evidence_ids"] == ["ev-1"]


def test_claim_api_rejects_unproven_occurrence_without_modifying_claim(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    _configure_app(monkeypatch, main, pool)
    client = TestClient(main.app)
    try:
        response = client.put(
            f"/v1/provenance/claims/{CLAIM_ID}",
            json={
                "claim_text": "must not be stored",
                "source_document_id": str(DOCUMENT_ID),
                "source_chunk_id": str(CHUNK_ID),
                "occurrence_id": str(uuid.uuid4()),
            },
            headers=TENANT_HEADERS,
        )
        assert response.status_code == 422
        current = client.get(f"/v1/provenance/claims/{CLAIM_ID}", headers=TENANT_HEADERS)
        assert current.json()["claim"]["claim_text"] == "Acme supports Project Atlas."
    finally:
        _clear_app(main)


@pytest.mark.parametrize(
    "table", ["rag_claim_links", "rag_evidence_links", "rag_runtime_config_overrides"]
)
@pytest.mark.parametrize(
    "path",
    [
        "/v1/ingestion/review/candidate-facts",
        f"/v1/ingestion/review/candidate-facts/{FACT_ID}",
        "/v1/review/queue",
    ],
)
def test_review_reports_unavailable_provenance_instead_of_empty_results(
    monkeypatch: Any, table: str, path: str
) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    original_fetch = pool.connection.fetch

    async def unavailable(*args: Any) -> list[dict[str, Any]]:
        if f"from {table}" in str(args[0]).lower():
            raise RuntimeError("synthetic repository failure")
        return await original_fetch(*args)

    monkeypatch.setattr(pool.connection, "fetch", unavailable)
    _configure_app(monkeypatch, main, pool)
    try:
        response = TestClient(main.app).get(path, headers=TENANT_HEADERS)
        assert response.status_code == 503, response.text
        assert "synthetic repository failure" not in response.text
    finally:
        _clear_app(main)


@pytest.mark.parametrize(
    "path",
    [
        "/v1/ingestion/review/candidate-facts",
        f"/v1/ingestion/review/candidate-facts/{FACT_ID}",
        "/v1/review/queue",
    ],
)
def test_review_does_not_hold_connection_while_loading_runtime_config(
    monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    acquired = False

    @asynccontextmanager
    async def acquire():
        nonlocal acquired
        if acquired:
            raise RuntimeError("nested pool acquisition would exhaust a bounded pool")
        acquired = True
        try:
            yield pool.connection
        finally:
            acquired = False

    monkeypatch.setattr(pool, "acquire", acquire)
    _configure_app(monkeypatch, main, pool)
    try:
        response = TestClient(main.app).get(path, headers=TENANT_HEADERS)
        assert response.status_code == 200, response.text
        assert pool.connection.runtime_config_tenants == ["tenant-a"]
        assert acquired is False
    finally:
        _clear_app(main)


def test_claim_detail_hydrates_evidence_and_declares_explicit_no_evidence_state(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    no_evidence_claim_id = "claim_v1:sha256:no-evidence"
    pool.connection.claims[no_evidence_claim_id] = {
        **_claim_row(no_evidence_claim_id),
        "evidence_ids": [],
        "source_span_id": None,
    }
    _configure_app(monkeypatch, main, pool)
    client = TestClient(main.app)

    try:
        supported = client.get(f"/v1/provenance/claims/{CLAIM_ID}", headers=TENANT_HEADERS)
        no_evidence = client.get(
            f"/v1/provenance/claims/{no_evidence_claim_id}", headers=TENANT_HEADERS
        )
    finally:
        _clear_app(main)

    assert supported.status_code == 200
    supported_claim = supported.json()["claim"]
    assert "evidence" in supported_claim
    assert supported_claim["evidence"][0]["evidence_id"] == "ev-1"
    assert supported_claim["evidence"][0]["text"] == "Acme supports Project Atlas."
    assert supported_claim["evidence_state"] == "linked"
    assert supported_claim["citations"][0]["evidence_id"] == "ev-1"
    assert supported_claim["citations"][0]["label"] == "[candidate-1]"
    assert no_evidence.status_code == 200
    no_evidence_claim = no_evidence.json()["claim"]
    assert no_evidence_claim["evidence_state"] == "no_evidence"
    assert no_evidence_claim["evidence"] == []
    assert no_evidence_claim["citations"] == []


def test_claim_detail_declares_missing_evidence_without_fabricating_text(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    missing_evidence_claim_id = "claim_v1:sha256:missing-evidence"
    pool.connection.claims[missing_evidence_claim_id] = {
        **_claim_row(missing_evidence_claim_id),
        "evidence_ids": ["ev-missing"],
        "source_span_id": "ev-missing",
    }
    _configure_app(monkeypatch, main, pool)
    client = TestClient(main.app)

    try:
        response = client.get(
            f"/v1/provenance/claims/{missing_evidence_claim_id}", headers=TENANT_HEADERS
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    claim = response.json()["claim"]
    assert claim["evidence_ids"] == ["ev-missing"]
    assert claim["evidence_state"] == "missing_evidence"
    assert claim["evidence"] == []
    assert claim["citations"] == []


def test_claim_link_rejects_candidate_fact_owner_absent_from_tenant(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    _configure_app(monkeypatch, main, pool)
    client = TestClient(main.app)

    try:
        response = client.post(
            f"/v1/provenance/claims/{CLAIM_ID}/links",
            json={"owner_type": "candidate_fact", "owner_id": "candidate-from-other-tenant"},
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 404
    assert response.json()["detail"] == "candidate fact owner not found"
    assert all(
        link["owner_id"] != "candidate-from-other-tenant"
        for link in pool.connection.claim_links.values()
    )

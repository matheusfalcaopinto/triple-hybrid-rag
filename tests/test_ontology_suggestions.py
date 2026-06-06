from __future__ import annotations

import importlib.util
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any, cast
from uuid import UUID

from fastapi.testclient import TestClient

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.graph.ontology_suggestions import (  # pyright: ignore[reportMissingImports]
    OntologySuggestionSource,
)
from triple_hybrid_rag.policy import TenantPolicyService
from triple_hybrid_rag.types import ChildChunk

TENANT_HEADERS = {
    "X-Tenant-ID": "tenant-a",
    "X-Subject-ID": "alice",
    "X-Subject-Tenants": "tenant-a",
}
SUGGESTION_ID = UUID("11111111-1111-4111-8111-111111111111")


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
    spec = importlib.util.spec_from_file_location("dashboard_backend_ontology_api", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class FakeConnection:
    def __init__(self) -> None:
        self.execute_calls: list[tuple[Any, ...]] = []

    async def execute(self, *args: Any) -> str:
        self.execute_calls.append(args)
        return "INSERT 0 1"


class FakeAcquire:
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


class FakeOntologyRepository:
    def __init__(self, main: Any) -> None:
        now = datetime(2026, 5, 7, 12, 0, 0, tzinfo=UTC)
        self.main = main
        self.rows: dict[str, Any] = {
            str(SUGGESTION_ID): main.OntologySuggestion(
                id=SUGGESTION_ID,
                tenant_id="tenant-a",
                label="MATERIAL",
                label_kind=main.OntologySuggestionLabelKind.ENTITY,
                normalized_label="material",
                confidence=0.82,
                status=main.OntologySuggestionStatus.PENDING,
                source=OntologySuggestionSource.LLM,
                source_chunk_id="chunk-1",
                metadata={"status_transitions": []},
                created_at=now,
                updated_at=now,
            ),
            "22222222-2222-4222-8222-222222222222": main.OntologySuggestion(
                id=UUID("22222222-2222-4222-8222-222222222222"),
                tenant_id="tenant-b",
                label="SUPPLIES",
                label_kind=main.OntologySuggestionLabelKind.RELATION,
                normalized_label="supplies",
                confidence=0.91,
                status=main.OntologySuggestionStatus.PENDING,
                source=OntologySuggestionSource.LLM,
                metadata={},
                created_at=now,
                updated_at=now,
            ),
        }

    async def list_suggestions(self, tenant_id: str, *, status: Any = None) -> list[Any]:
        rows = [row for row in self.rows.values() if row.tenant_id == tenant_id]
        if status is not None:
            rows = [row for row in rows if row.status == status]
        return rows

    async def update_status(
        self,
        *,
        tenant_id: str,
        suggestion_id: str,
        status: Any,
        actor: str,
        reason: str,
        metadata: dict[str, Any] | None = None,
    ) -> Any | None:
        row = self.rows.get(str(suggestion_id))
        if row is None or row.tenant_id != tenant_id:
            return None
        transitions = list(row.metadata.get("status_transitions") or [])
        transitions.append(
            {"from": row.status.value, "to": status.value, "actor": actor, "reason": reason}
        )
        next_metadata = (
            dict(row.metadata) | dict(metadata or {}) | {"status_transitions": transitions}
        )
        updated = self.main.OntologySuggestion(
            id=row.id,
            tenant_id=row.tenant_id,
            label=row.label,
            label_kind=row.label_kind,
            normalized_label=row.normalized_label,
            definition=row.definition,
            examples=row.examples,
            confidence=row.confidence,
            status=status,
            source=row.source,
            source_chunk_id=row.source_chunk_id,
            ontology_version=row.ontology_version,
            metadata=next_metadata,
            created_at=row.created_at,
            updated_at=datetime(2026, 5, 7, 12, 1, 0, tzinfo=UTC),
        )
        self.rows[str(row.id)] = updated
        return updated

    async def create_suggestion(self, **kwargs: Any) -> Any:
        suggestion_id = UUID("33333333-3333-4333-8333-333333333333")
        suggestion = self.main.OntologySuggestion(
            id=suggestion_id,
            tenant_id=str(kwargs["tenant_id"]),
            label=str(kwargs["label"]),
            label_kind=self.main.OntologySuggestionLabelKind(str(kwargs["label_kind"])),
            normalized_label=str(kwargs["label"]).strip().lower(),
            confidence=float(kwargs.get("confidence", 0.0)),
            status=self.main.OntologySuggestionStatus.PENDING,
            source=OntologySuggestionSource(str(kwargs.get("source", "llm"))),
            source_chunk_id=kwargs.get("source_chunk_id"),
            metadata=dict(kwargs.get("metadata") or {}),
            created_at=datetime(2026, 5, 7, 12, 2, 0, tzinfo=UTC),
            updated_at=datetime(2026, 5, 7, 12, 2, 0, tzinfo=UTC),
        )
        self.rows[str(suggestion_id)] = suggestion
        return suggestion


class FakeExtractor:
    def __init__(self, *, repository: FakeOntologyRepository) -> None:
        self.repository = repository

    async def extract(self, chunks: list[ChildChunk]) -> Any:
        await self.repository.create_suggestion(
            tenant_id=chunks[0].tenant_id,
            label="REFINES",
            label_kind="relation",
            confidence=0.88,
            source="llm",
            source_chunk_id=str(chunks[0].id),
            metadata={"raw_label": "refines"},
        )
        return type(
            "FakeExtractionResult",
            (),
            {"status": "completed", "fallback_used": False, "warnings": []},
        )()


def _configure_app(monkeypatch: Any, main: Any, repository: FakeOntologyRepository) -> None:
    config = RAGConfig(default_tenant_id="default", rag_llm_provider="openai")
    monkeypatch.setattr(main, "get_settings", lambda: config)
    monkeypatch.setattr(main, "_get_runtime_settings", lambda: config)
    monkeypatch.setattr(main, "create_ontology_suggestion_repository", lambda _pool: repository)
    main._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, "tenant-a": {}, "tenant-b": {}}
    )
    main.app.dependency_overrides[main.get_db_pool] = lambda: object()


def _clear_app(main: Any) -> None:
    main.app.dependency_overrides.clear()
    cast(Any, main)._policy_service = None


def test_dashboard_schema_bootstraps_ontology_suggestions_table() -> None:
    main = _load_dashboard_main()
    pool = FakePool()

    import asyncio

    asyncio.run(main._ensure_dashboard_schema(pool))

    schema_calls = "\n".join(str(call[0]).lower() for call in pool.connection.execute_calls)

    assert "create table if not exists rag_ontology_suggestions" in schema_calls
    assert "rag_ontology_suggestions_label_uq" in schema_calls
    assert "rag_ontology_suggestions_status_idx" in schema_calls
    assert "alter table rag_ontology_suggestions enable row level security" in schema_calls
    assert "alter table rag_ontology_suggestions force row level security" in schema_calls
    assert "do $$" in schema_calls
    assert "pg_policies" in schema_calls
    assert "create policy rag_ontology_suggestions_tenant_isolation" in schema_calls


def test_ontology_suggestion_review_and_labels_are_tenant_scoped(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    repository = FakeOntologyRepository(main)
    _configure_app(monkeypatch, main, repository)
    client = TestClient(main.app)

    try:
        listed = client.get("/v1/ontology/suggestions", headers=TENANT_HEADERS)
        approved = client.post(
            f"/v1/ontology/suggestions/{SUGGESTION_ID}/approve",
            json={"reason": "reviewed label"},
            headers=TENANT_HEADERS,
        )
        labels = client.get("/v1/ontology/labels", headers=TENANT_HEADERS)
        other_tenant = client.get(
            "/v1/ontology/suggestions",
            headers={
                "X-Tenant-ID": "tenant-b",
                "X-Subject-ID": "bob",
                "X-Subject-Tenants": "tenant-b",
            },
        )
    finally:
        _clear_app(main)

    assert listed.status_code == 200
    assert [row["tenant_id"] for row in listed.json()["suggestions"]] == ["tenant-a"]
    assert approved.status_code == 200
    assert approved.json()["suggestion"]["status"] == "approved"
    assert approved.json()["suggestion"]["metadata"]["status_transitions"][-1]["actor"] == "alice"
    assert labels.status_code == 200
    assert "MATERIAL" in labels.json()["entity_labels"]
    assert other_tenant.status_code == 200
    assert [row["tenant_id"] for row in other_tenant.json()["suggestions"]] == ["tenant-b"]


def test_manual_ontology_induction_is_capped_policy_gated_and_pending(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    repository = FakeOntologyRepository(main)
    sampled_limits: list[tuple[str | None, int]] = []
    _configure_app(monkeypatch, main, repository)

    async def fake_sample_chunks(
        _pool: Any, *, tenant_id: str, collection: str | None, limit: int
    ) -> list[ChildChunk]:
        sampled_limits.append((collection, limit))
        return [
            ChildChunk(
                id=UUID("44444444-4444-4444-8444-444444444444"),
                parent_id=UUID("55555555-5555-4555-8555-555555555555"),
                document_id=UUID("66666666-6666-4666-8666-666666666666"),
                tenant_id=tenant_id,
                text="Acme refines rare earth material.",
            )
        ]

    monkeypatch.setattr(main, "_sample_ontology_induction_chunks", fake_sample_chunks)
    monkeypatch.setattr(
        main,
        "create_ontology_induction_extractor",
        lambda *, config, repository: FakeExtractor(repository=repository),
    )
    client = TestClient(main.app)

    try:
        response = client.post(
            "/v1/ontology/suggestions/induce",
            json={"collection": "general", "sample_limit": 25},
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    assert sampled_limits == [("general", 25)]
    body = response.json()
    assert body["sampled_chunks"] == 1
    assert body["policy"]["decision"] == "allow"
    assert any(row["label"] == "REFINES" for row in body["suggestions"])
    assert {row["status"] for row in body["suggestions"]} == {"pending"}


def test_induction_denies_sensitive_external_provider_without_allowlist(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    repository = FakeOntologyRepository(main)
    _configure_app(monkeypatch, main, repository)
    cast(Any, main)._policy_service = TenantPolicyService(
        config=RAGConfig(default_tenant_id="default", rag_llm_provider="openai"),
        tenant_configs={"tenant-a": {"policy": {"sensitive_collections": ["secret-collection"]}}},
    )
    client = TestClient(main.app)

    try:
        response = client.post(
            "/v1/ontology/suggestions/induce",
            json={"collection": "secret-collection", "sample_limit": 1},
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 403
    assert response.json()["detail"]["reason"] == "sensitive_external_provider_blocked"


# ── New tests for enhanced suggestion quality features ─────────────────────


def test_suggestion_has_domain_field() -> None:
    from uuid import UUID

    from triple_hybrid_rag.graph.ontology_suggestions import (
        OntologySuggestion,
        OntologySuggestionLabelKind,
        OntologySuggestionSource,
    )

    suggestion = OntologySuggestion(
        id=UUID("11111111-1111-4111-8111-111111111111"),
        tenant_id="tenant-a",
        label="MATERIAL",
        label_kind=OntologySuggestionLabelKind.ENTITY,
        normalized_label="material",
        confidence=0.82,
        source=OntologySuggestionSource.LLM,
        ontology_version="v1",
        metadata={},
        created_at=None,
        updated_at=None,
    )
    assert suggestion.domain == "general"
    assert isinstance(suggestion.domain, str)


def test_suggestion_domain_can_be_set() -> None:
    from uuid import UUID

    from triple_hybrid_rag.graph.ontology_suggestions import (
        OntologySuggestion,
        OntologySuggestionLabelKind,
        OntologySuggestionSource,
    )

    suggestion = OntologySuggestion(
        id=UUID("11111111-1111-4111-8111-111111111111"),
        tenant_id="tenant-a",
        label="MATERIAL",
        label_kind=OntologySuggestionLabelKind.ENTITY,
        normalized_label="material",
        confidence=0.82,
        source=OntologySuggestionSource.LLM,
        domain="manufacturing",
    )
    assert suggestion.domain == "manufacturing"


def test_suggestion_entity_type_property() -> None:
    from uuid import UUID

    from triple_hybrid_rag.graph.ontology_suggestions import (
        OntologySuggestion,
        OntologySuggestionLabelKind,
        OntologySuggestionSource,
    )

    entity = OntologySuggestion(
        id=UUID("11111111-1111-4111-8111-111111111111"),
        tenant_id="tenant-a",
        label="MATERIAL",
        label_kind=OntologySuggestionLabelKind.ENTITY,
        normalized_label="material",
        source=OntologySuggestionSource.LLM,
    )
    relation = OntologySuggestion(
        id=UUID("22222222-2222-4222-8222-222222222222"),
        tenant_id="tenant-a",
        label="SUPPLIES",
        label_kind=OntologySuggestionLabelKind.RELATION,
        normalized_label="supplies",
        source=OntologySuggestionSource.LLM,
    )
    assert entity.entity_type == "entity"
    assert relation.entity_type == "relation"
    assert isinstance(entity.entity_type, str)


def test_compute_suggestion_confidence_base_by_source() -> None:
    from triple_hybrid_rag.graph.ontology_suggestions import (
        OntologySuggestionSource,
        compute_suggestion_confidence,
    )

    llm_conf = compute_suggestion_confidence(OntologySuggestionSource.LLM)
    heur_conf = compute_suggestion_confidence(OntologySuggestionSource.HEURISTIC)
    manual_conf = compute_suggestion_confidence(OntologySuggestionSource.MANUAL)

    assert llm_conf == 0.75
    assert heur_conf == 0.50
    assert manual_conf == 0.95


def test_compute_suggestion_confidence_frequency_boost() -> None:
    from triple_hybrid_rag.graph.ontology_suggestions import (
        OntologySuggestionSource,
        compute_suggestion_confidence,
    )

    base = compute_suggestion_confidence(OntologySuggestionSource.LLM, frequency=1)
    boosted = compute_suggestion_confidence(OntologySuggestionSource.LLM, frequency=5)
    capped = compute_suggestion_confidence(OntologySuggestionSource.MANUAL, frequency=10)

    assert base == 0.75
    assert abs(boosted - 0.87) < 1e-9
    assert capped == 1.0


def test_compute_suggestion_confidence_accepts_string_source() -> None:
    from triple_hybrid_rag.graph.ontology_suggestions import compute_suggestion_confidence

    assert compute_suggestion_confidence("llm") == 0.75
    assert compute_suggestion_confidence("heuristic") == 0.50
    assert compute_suggestion_confidence("manual") == 0.95


def test_validate_entity_type_accepts_enum() -> None:
    from triple_hybrid_rag.graph.ontology_suggestions import (
        OntologySuggestionLabelKind,
        validate_entity_type,
    )

    assert validate_entity_type(OntologySuggestionLabelKind.ENTITY) is True
    assert validate_entity_type(OntologySuggestionLabelKind.RELATION) is True


def test_validate_entity_type_accepts_string() -> None:
    from triple_hybrid_rag.graph.ontology_suggestions import validate_entity_type

    assert validate_entity_type("entity") is True
    assert validate_entity_type("relation") is True


def test_validate_entity_type_rejects_invalid() -> None:
    from triple_hybrid_rag.graph.ontology_suggestions import validate_entity_type

    assert validate_entity_type("not_a_type") is False
    assert validate_entity_type("") is False
    assert validate_entity_type("123") is False


def test_infer_domain_from_label() -> None:
    from triple_hybrid_rag.graph.ontology_suggestions import infer_domain

    assert infer_domain("raw_material") == "manufacturing"
    assert infer_domain("user_account") == "user_management"
    assert infer_domain("invoice_payment") == "finance"
    assert infer_domain("document_metadata") == "content_management"
    assert infer_domain("audit_policy") == "compliance"


def test_infer_domain_falls_back_to_definition() -> None:
    from triple_hybrid_rag.graph.ontology_suggestions import infer_domain

    result = infer_domain("CUST_REQ", definition="Customer product requirement")
    assert result == "manufacturing"


def test_infer_domain_default_when_no_match() -> None:
    from triple_hybrid_rag.graph.ontology_suggestions import infer_domain

    assert infer_domain("FOOBAR") == "general"
    assert infer_domain("XYZ123", definition="nothing relevant here") == "general"


def test_infer_domain_case_insensitive() -> None:
    from triple_hybrid_rag.graph.ontology_suggestions import infer_domain

    assert infer_domain("MATERIAL") == "manufacturing"
    assert infer_domain("User") == "user_management"


def test_group_suggestions_by_domain() -> None:
    from uuid import UUID

    from triple_hybrid_rag.graph.ontology_suggestions import (
        OntologySuggestion,
        OntologySuggestionLabelKind,
        OntologySuggestionSource,
        group_suggestions_by_domain,
    )

    suggestions = [
        OntologySuggestion(
            id=UUID("11111111-1111-4111-8111-111111111111"),
            tenant_id="tenant-a",
            label="MATERIAL",
            label_kind=OntologySuggestionLabelKind.ENTITY,
            normalized_label="material",
            source=OntologySuggestionSource.LLM,
            domain="manufacturing",
        ),
        OntologySuggestion(
            id=UUID("22222222-2222-4222-8222-222222222222"),
            tenant_id="tenant-a",
            label="PRODUCT",
            label_kind=OntologySuggestionLabelKind.ENTITY,
            normalized_label="product",
            source=OntologySuggestionSource.LLM,
            domain="manufacturing",
        ),
        OntologySuggestion(
            id=UUID("33333333-3333-4333-8333-333333333333"),
            tenant_id="tenant-a",
            label="USER",
            label_kind=OntologySuggestionLabelKind.ENTITY,
            normalized_label="user",
            source=OntologySuggestionSource.LLM,
            domain="user_management",
        ),
    ]

    grouped = group_suggestions_by_domain(suggestions)

    assert set(grouped.keys()) == {"manufacturing", "user_management"}
    assert len(grouped["manufacturing"]) == 2
    assert len(grouped["user_management"]) == 1
    assert grouped["manufacturing"][0].label == "MATERIAL"
    assert grouped["manufacturing"][1].label == "PRODUCT"


def test_group_suggestions_by_domain_empty() -> None:
    from triple_hybrid_rag.graph.ontology_suggestions import group_suggestions_by_domain

    assert group_suggestions_by_domain([]) == {}


def test_group_suggestions_by_domain_default_general() -> None:
    from uuid import UUID

    from triple_hybrid_rag.graph.ontology_suggestions import (
        OntologySuggestion,
        OntologySuggestionLabelKind,
        OntologySuggestionSource,
        group_suggestions_by_domain,
    )

    suggestions = [
        OntologySuggestion(
            id=UUID("11111111-1111-4111-8111-111111111111"),
            tenant_id="tenant-a",
            label="FOO",
            label_kind=OntologySuggestionLabelKind.ENTITY,
            normalized_label="foo",
            source=OntologySuggestionSource.HEURISTIC,
        ),
    ]

    grouped = group_suggestions_by_domain(suggestions)
    assert "general" in grouped
    assert len(grouped["general"]) == 1
    assert grouped["general"][0].label == "FOO"

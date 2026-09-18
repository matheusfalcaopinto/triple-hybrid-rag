from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import uuid
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from triple_hybrid_rag.contracts import (
    ArtifactKind,
    Claim,
    ClaimReviewStatus,
    EvidenceLink,
    SpanOffsets,
)
from triple_hybrid_rag.graph.fact_promotion import (
    CandidateFactRecord,
    CanonicalGraphFact,
    GraphFactPromotionService,
    InMemoryGraphFactStore,
    PromotionPolicy,
    _canonical_claim_metadata,
)
from triple_hybrid_rag.provenance import (
    AsyncDBProvenanceRepository,
    AuditEvent,
    ProvenanceRepository,
)

CREATED_AT = datetime(2026, 5, 7, 10, 0, 0)


class FailingAuditRepository(ProvenanceRepository):
    async def put_audit_event(self, event: AuditEvent) -> None:
        raise RuntimeError("audit insert failed")


class FakeAdminInvalidationTransaction:
    def __init__(self, connection: FakeAdminInvalidationConnection) -> None:
        self.connection = connection
        self.snapshot: dict[tuple[str, str], dict[str, Any]] = {}

    async def __aenter__(self) -> None:
        self.connection.transaction_depth += 1
        self.snapshot = {key: dict(value) for key, value in self.connection.claim_rows.items()}
        return None

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.connection.transaction_depth -= 1
        if exc_type is not None:
            self.connection.claim_rows = {key: dict(value) for key, value in self.snapshot.items()}
        return None


class FakeAdminInvalidationConnection:
    def __init__(self, *, fail_audit: bool = False) -> None:
        self.claim_rows: dict[tuple[str, str], dict[str, Any]] = {
            ("tenant-a", "claim-admin"): {"metadata": {"source": "fake-db"}}
        }
        self.audit_rows: list[dict[str, Any]] = []
        self.operations: list[tuple[str, bool]] = []
        self.transaction_depth = 0
        self.fail_audit = fail_audit

    def transaction(self) -> FakeAdminInvalidationTransaction:
        return FakeAdminInvalidationTransaction(self)

    async def fetchrow(self, sql: str, *args: object) -> dict[str, Any] | None:
        normalized_sql = " ".join(sql.lower().split())
        if "from rag_claims" not in normalized_sql:
            return None
        tenant_id = str(args[0])
        claim_id = str(args[1])
        row = self.claim_rows.get((tenant_id, claim_id))
        if row is None:
            return None
        if "select metadata" in normalized_sql:
            return {"metadata": dict(row.get("metadata") or {})}
        return {"exists": 1}

    async def fetch(self, sql: str, *args: object) -> list[dict[str, Any]]:
        if "from rag_claim_chains" in sql.lower():
            return []
        return []

    async def execute(self, sql: str, *args: object) -> str:
        normalized_sql = " ".join(sql.lower().split())
        if "update rag_claims" in normalized_sql:
            self.operations.append(("update_claim", self.transaction_depth > 0))
            row = self.claim_rows[(str(args[0]), str(args[1]))]
            metadata = dict(row.get("metadata") or {})
            metadata.update(cast(dict[str, Any], json.loads(str(args[2]))))
            row["metadata"] = metadata
            return "UPDATE 1"
        if "insert into rag_audit_events" in normalized_sql:
            self.operations.append(("insert_audit", self.transaction_depth > 0))
            if self.fail_audit:
                raise RuntimeError("audit insert failed")
            self.audit_rows.append({"event_id": str(args[0]), "resource_id": str(args[3])})
            return "INSERT 0 1"
        return "OK"


def _claim(claim_id: str, *, tenant_id: str = "tenant-a") -> Claim:
    return Claim(
        claim_id=claim_id,
        tenant_id=tenant_id,
        claim_text=f"Claim text for {claim_id}.",
        normalized_claim_text=f"claim text for {claim_id}",
        source_document_id="11111111-7070-4000-8000-000000000001",
        source_chunk_id="11111111-7070-4000-8000-000000000002",
        source_span_id=f"span:{claim_id}",
        evidence_ids=[f"evidence:{claim_id}"],
        source_checksum=f"checksum:{claim_id}",
        extractor_id="claim-extractor",
        extractor_version="2026.05",
        compiler_model="claim-compiler-v1",
        model_id="claim-model",
        provider="local",
        provider_version="v1",
        extraction_strategy="sentence-boundary-v1",
        confidence=0.9,
        review_status=ClaimReviewStatus.APPROVED,
        metadata={"source": "workflow-test"},
        created_at=CREATED_AT,
        updated_at=CREATED_AT,
    )


def _evidence(evidence_id: str, chunk_id: str) -> EvidenceLink:
    return EvidenceLink(
        evidence_id=evidence_id,
        tenant_id="tenant-a",
        owner_type=ArtifactKind.CHUNK,
        owner_id=chunk_id,
        document_id=f"doc-{chunk_id}",
        chunk_id=chunk_id,
        span_offsets=SpanOffsets(char_start=0, char_end=12),
        weight=1.0,
        extractor_id="test-extractor",
        model_id="test-model",
        provider="local",
        provider_version="v1",
        citation_label=f"[{evidence_id}]",
    )


async def _seed_claims(repository: ProvenanceRepository, *claim_ids: str) -> None:
    for claim_id in claim_ids:
        await repository.put_claim(_claim(claim_id))


@pytest.mark.asyncio
async def test_review_supersede_creates_one_audited_link() -> None:
    repository = ProvenanceRepository()
    await _seed_claims(repository, "claim-new", "claim-old")

    first = await repository.create_audited_claim_chain(
        tenant_id="tenant-a",
        source_claim_id="claim-new",
        target_claim_id="claim-old",
        link_type="supersedes",
        source_type="review_action",
        source_event_id="review-event-70-supersede",
        reviewer_subject_id="alice",
        reason="newer reviewed source supersedes stale claim",
        metadata={"candidate_fact_id": "candidate-70"},
    )
    second = await repository.create_audited_claim_chain(
        tenant_id="tenant-a",
        source_claim_id="claim-new",
        target_claim_id="claim-old",
        link_type="supersedes",
        source_type="review_action",
        source_event_id="review-event-70-supersede",
        reviewer_subject_id="alice",
        reason="newer reviewed source supersedes stale claim",
        metadata={"candidate_fact_id": "candidate-70"},
    )

    chains = await repository.list_claim_chains("tenant-a")
    audit = await repository.get_audit_event(
        "tenant-a", "claim-chain-audit:review-event-70-supersede"
    )
    assert first == second
    assert chains == [first]
    assert first.link_type.value == "supersedes"
    assert first.reviewer_subject_id == "alice"
    assert audit is not None
    assert audit.actor == "alice"
    assert audit.metadata["reason"] == "newer reviewed source supersedes stale claim"


@pytest.mark.asyncio
async def test_review_actions_create_contradicts_and_invalidates_links() -> None:
    repository = ProvenanceRepository()
    await _seed_claims(repository, "claim-a", "claim-b", "claim-c", "claim-d")

    contradiction = await repository.create_audited_claim_chain(
        tenant_id="tenant-a",
        source_claim_id="claim-a",
        target_claim_id="claim-b",
        link_type="contradicts",
        source_type="review_action",
        source_event_id="review-event-70-contradicts",
        reviewer_subject_id="alice",
        reason="reviewed sources disagree",
    )
    invalidation = await repository.create_audited_claim_chain(
        tenant_id="tenant-a",
        source_claim_id="claim-c",
        target_claim_id="claim-d",
        link_type="invalidates",
        source_type="review_action",
        source_event_id="review-event-70-invalidates",
        reviewer_subject_id="alice",
        reason="source correction invalidates the old claim",
    )

    chains = await repository.list_claim_chains("tenant-a")
    assert {chain.link_type.value for chain in chains} == {"contradicts", "invalidates"}
    assert contradiction.status_effect.value == "disputed"
    assert invalidation.status_effect.value == "invalidated"


@pytest.mark.asyncio
async def test_promotion_conflict_creates_same_tenant_contradiction_link() -> None:
    repository = ProvenanceRepository()
    await _seed_claims(repository, "claim-source", "claim-target")
    store = InMemoryGraphFactStore()
    service = GraphFactPromotionService(store=store, provenance_repository=repository)
    conflict = CanonicalGraphFact(
        relation_id="relation-existing",
        tenant_id="tenant-a",
        subject="acme",
        predicate="LOCATED_IN",
        object_value="paris",
        confidence=0.9,
        evidence_links=[_evidence("ev-existing", "chunk-existing")],
        candidate_fact_ids=["candidate-existing"],
        metadata={"claim_id": "claim-target"},
    )
    await store.upsert_canonical(conflict)
    await service.submit_candidate(
        CandidateFactRecord(
            fact_id="candidate-conflict",
            tenant_id="tenant-a",
            document_id="doc-new",
            chunk_id="chunk-new",
            subject="Acme",
            predicate="LOCATED_IN",
            object_value="Berlin",
            confidence=0.95,
            evidence_links=[_evidence("ev-1", "chunk-1"), _evidence("ev-2", "chunk-2")],
            extractor_id="extractor",
            extractor_version="v1",
            model_id="model",
            provider="local",
            provider_version="v1",
            metadata={"claim_id": "claim-source"},
        )
    )

    result = await service.promote_candidate("candidate-conflict", manual_review_approved=True)

    chains = await repository.list_claim_chains("tenant-a", link_type="contradicts")
    assert result.reason == "conflict_detected"
    assert len(chains) == 1
    assert {chains[0].source_claim_id, chains[0].target_claim_id} == {
        "claim-source",
        "claim-target",
    }
    assert chains[0].source_type.value == "promotion_conflict"
    assert chains[0].metadata["keep_both"] is True
    assert chains[0].metadata["resolution"] == "both_preserved"


def test_canonical_claim_metadata_preserves_only_explicit_ordered_claim_ids() -> None:
    metadata = _canonical_claim_metadata(
        [
            CandidateFactRecord(
                fact_id="candidate-multi",
                tenant_id="tenant-a",
                document_id="doc-a",
                chunk_id="chunk-a",
                subject="Acme",
                predicate="LOCATED_IN",
                object_value="Paris",
                confidence=0.95,
                evidence_links=[],
                extractor_id="extractor",
                extractor_version="v1",
                model_id="model",
                provider="local",
                provider_version="v1",
                metadata={
                    "claim_id": "claim-current",
                    "source_claim_id": "claim-source",
                    "claim_ids": [
                        "claim-extra",
                        "claim-source",
                        "",
                        None,
                        7,
                    ],
                    "target_claim_id": "claim-not-collected",
                },
            ),
            CandidateFactRecord(
                fact_id="candidate-missing",
                tenant_id="tenant-a",
                document_id="doc-b",
                chunk_id="chunk-b",
                subject="Acme",
                predicate="LOCATED_IN",
                object_value="Paris",
                confidence=0.95,
                evidence_links=[],
                extractor_id="extractor",
                extractor_version="v1",
                model_id="model",
                provider="local",
                provider_version="v1",
                metadata={"claim_ids": ["claim-extra-2", None], "claim_id": None},
            ),
        ],
        existing_metadata={
            "claim_id": "claim-existing",
            "claim_ids": ["claim-existing-extra", "", object()],
        },
    )

    assert metadata == {
        "claim_id": "claim-existing",
        "claim_ids": [
            "claim-existing",
            "claim-existing-extra",
            "claim-current",
            "claim-source",
            "claim-extra",
            "claim-extra-2",
        ],
    }


@pytest.mark.asyncio
async def test_promoted_canonical_metadata_keeps_claim_id_for_later_conflict_chain() -> None:
    repository = ProvenanceRepository()
    await _seed_claims(repository, "claim-source", "claim-target")
    store = InMemoryGraphFactStore()
    service = GraphFactPromotionService(store=store, provenance_repository=repository)
    await service.submit_candidate(
        CandidateFactRecord(
            fact_id="candidate-target-a",
            tenant_id="tenant-a",
            document_id="doc-target-a",
            chunk_id="chunk-target-a",
            subject="Acme",
            predicate="LOCATED_IN",
            object_value="Paris",
            confidence=0.95,
            evidence_links=[
                _evidence("ev-target-a", "chunk-target-a"),
                _evidence("ev-target-b", "chunk-target-b"),
            ],
            extractor_id="extractor",
            extractor_version="v1",
            model_id="model",
            provider="local",
            provider_version="v1",
            metadata={
                "claim_id": "claim-target",
                "claim_ids": ["claim-target", "claim-target-extra"],
            },
        )
    )
    first = await service.promote_candidate("candidate-target-a", manual_review_approved=True)
    assert first.promoted_fact is not None
    assert first.promoted_fact.metadata["claim_id"] == "claim-target"
    assert first.promoted_fact.metadata["claim_ids"] == [
        "claim-target",
        "claim-target-extra",
    ]

    await service.submit_candidate(
        CandidateFactRecord(
            fact_id="candidate-conflict",
            tenant_id="tenant-a",
            document_id="doc-new",
            chunk_id="chunk-new",
            subject="Acme",
            predicate="LOCATED_IN",
            object_value="Berlin",
            confidence=0.95,
            evidence_links=[_evidence("ev-1", "chunk-1"), _evidence("ev-2", "chunk-2")],
            extractor_id="extractor",
            extractor_version="v1",
            model_id="model",
            provider="local",
            provider_version="v1",
            metadata={"claim_id": "claim-source"},
        )
    )

    result = await service.promote_candidate("candidate-conflict", manual_review_approved=True)

    chains = await repository.list_claim_chains("tenant-a", link_type="contradicts")
    assert result.reason == "conflict_detected"
    assert len(chains) == 1
    assert {chains[0].source_claim_id, chains[0].target_claim_id} == {
        "claim-source",
        "claim-target",
    }
    assert chains[0].metadata["keep_both"] is True
    assert chains[0].metadata["resolution"] == "both_preserved"


@pytest.mark.asyncio
async def test_invalidation_with_and_without_source_claim() -> None:
    repository = ProvenanceRepository()
    await _seed_claims(repository, "claim-source", "claim-target", "claim-admin")
    store = InMemoryGraphFactStore()
    service = GraphFactPromotionService(store=store, provenance_repository=repository)
    await store.upsert_canonical(
        CanonicalGraphFact(
            relation_id="relation-target",
            tenant_id="tenant-a",
            subject="acme",
            predicate="LOCATED_IN",
            object_value="paris",
            confidence=0.9,
            evidence_links=[_evidence("ev-target", "chunk-target")],
            candidate_fact_ids=[],
            metadata={"claim_id": "claim-target"},
        )
    )
    await store.upsert_canonical(
        CanonicalGraphFact(
            relation_id="relation-admin",
            tenant_id="tenant-a",
            subject="beta",
            predicate="LOCATED_IN",
            object_value="rome",
            confidence=0.9,
            evidence_links=[_evidence("ev-admin", "chunk-admin")],
            candidate_fact_ids=[],
            metadata={"claim_id": "claim-admin"},
        )
    )

    with_source = await service.invalidate_promoted_fact(
        "relation-target",
        reason="correcting source invalidates claim",
        source_claim_id="claim-source",
        source_event_id="invalidation-event-70-source",
        reviewer_subject_id="alice",
    )
    without_source = await service.invalidate_promoted_fact(
        "relation-admin",
        reason="administrative lifecycle invalidation",
        source_event_id="invalidation-event-70-admin",
        reviewer_subject_id="alice",
    )

    chains = await repository.list_claim_chains("tenant-a")
    admin_audit = await repository.get_audit_event("tenant-a", "invalidation-event-70-admin")
    assert with_source is True
    assert without_source is True
    assert [chain.link_type.value for chain in chains] == ["invalidates"]
    assert chains[0].source_claim_id == "claim-source"
    assert chains[0].target_claim_id == "claim-target"
    assert admin_audit is not None
    assert admin_audit.action == "claim_invalidated"


@pytest.mark.asyncio
async def test_admin_invalidation_rolls_back_override_when_audit_insert_fails() -> None:
    repository = FailingAuditRepository()
    await _seed_claims(repository, "claim-admin")

    with pytest.raises(RuntimeError, match="audit insert failed"):
        await repository.invalidate_claim_administratively(
            tenant_id="tenant-a",
            target_claim_id="claim-admin",
            source_event_id="admin-invalidation-70-rollback",
            reviewer_subject_id="alice",
            metadata={"reason": "audit failure should roll back lifecycle"},
        )

    assert (
        await repository.derive_claim_lifecycle_status(tenant_id="tenant-a", claim_id="claim-admin")
    ).value == "active"
    assert await repository.get_audit_event("tenant-a", "admin-invalidation-70-rollback") is None
    assert await repository.list_claim_chains("tenant-a") == []


@pytest.mark.asyncio
async def test_db_admin_invalidation_persists_lifecycle_metadata_atomically() -> None:
    connection = FakeAdminInvalidationConnection()
    repository = AsyncDBProvenanceRepository(connection)

    status = await repository.invalidate_claim_administratively(
        tenant_id="tenant-a",
        target_claim_id="claim-admin",
        source_event_id="admin-invalidation-70-db",
        reviewer_subject_id="alice",
        metadata={"reason": "durable admin invalidation"},
    )
    durable_repository = AsyncDBProvenanceRepository(connection)

    assert status.value == "invalidated"
    assert connection.claim_rows[("tenant-a", "claim-admin")]["metadata"] == {
        "source": "fake-db",
        "lifecycle_status": "invalidated",
    }
    assert connection.audit_rows == [
        {"event_id": "admin-invalidation-70-db", "resource_id": "claim-admin"}
    ]
    assert connection.operations == [("update_claim", True), ("insert_audit", True)]
    assert (
        await durable_repository.derive_claim_lifecycle_status(
            tenant_id="tenant-a", claim_id="claim-admin"
        )
    ).value == "invalidated"


@pytest.mark.asyncio
async def test_db_admin_invalidation_audit_failure_rolls_back_metadata() -> None:
    connection = FakeAdminInvalidationConnection(fail_audit=True)
    repository = AsyncDBProvenanceRepository(connection)

    with pytest.raises(RuntimeError, match="audit insert failed"):
        await repository.invalidate_claim_administratively(
            tenant_id="tenant-a",
            target_claim_id="claim-admin",
            source_event_id="admin-invalidation-70-db-rollback",
            reviewer_subject_id="alice",
        )

    assert connection.claim_rows[("tenant-a", "claim-admin")]["metadata"] == {"source": "fake-db"}
    assert connection.audit_rows == []
    assert connection.operations == [("update_claim", True), ("insert_audit", True)]


@pytest.mark.asyncio
async def test_chain_action_rolls_back_when_audit_insert_fails() -> None:
    repository = FailingAuditRepository()
    await _seed_claims(repository, "claim-new", "claim-old")

    with pytest.raises(RuntimeError, match="audit insert failed"):
        await repository.create_audited_claim_chain(
            tenant_id="tenant-a",
            source_claim_id="claim-new",
            target_claim_id="claim-old",
            link_type="supersedes",
            source_type="review_action",
            source_event_id="review-event-70-rollback",
            reviewer_subject_id="alice",
            reason="audit must be atomic",
        )

    assert await repository.list_claim_chains("tenant-a") == []


@pytest.mark.asyncio
async def test_concurrent_duplicate_chain_action_creates_one_row() -> None:
    repository = ProvenanceRepository()
    await _seed_claims(repository, "claim-new", "claim-old")

    async def create_chain() -> None:
        await repository.create_audited_claim_chain(
            tenant_id="tenant-a",
            source_claim_id="claim-new",
            target_claim_id="claim-old",
            link_type="supersedes",
            source_type="review_action",
            source_event_id="review-event-70-concurrent",
            reviewer_subject_id="alice",
            reason="same request replayed concurrently",
        )

    await asyncio.gather(*(create_chain() for _ in range(8)))

    chains = await repository.list_claim_chains("tenant-a")
    assert len(chains) == 1
    assert chains[0].source_event_id == "review-event-70-concurrent"


@pytest.mark.asyncio
async def test_missing_claims_and_mismatched_idempotent_replay_fail_safely() -> None:
    repository = ProvenanceRepository()
    await _seed_claims(repository, "claim-new", "claim-old", "claim-other")

    with pytest.raises(ValueError, match="target claim must exist"):
        await repository.create_audited_claim_chain(
            tenant_id="tenant-a",
            source_claim_id="claim-new",
            target_claim_id="claim-missing",
            link_type="supersedes",
            source_type="review_action",
            source_event_id="review-event-70-missing",
            reviewer_subject_id="alice",
            reason="missing claim should fail",
        )

    await repository.create_audited_claim_chain(
        tenant_id="tenant-a",
        source_claim_id="claim-new",
        target_claim_id="claim-old",
        link_type="supersedes",
        source_type="review_action",
        source_event_id="review-event-70-replay",
        reviewer_subject_id="alice",
        reason="original payload",
    )
    with pytest.raises(ValueError, match="replay conflicts"):
        await repository.create_audited_claim_chain(
            tenant_id="tenant-a",
            source_claim_id="claim-other",
            target_claim_id="claim-old",
            link_type="supersedes",
            source_type="review_action",
            source_event_id="review-event-70-replay",
            reviewer_subject_id="alice",
            reason="different payload",
        )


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
    spec = importlib.util.spec_from_file_location("dashboard_backend_chain_workflows", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.app.state.allow_header_auth_fallback = True
    return module


@pytest.mark.parametrize(
    ("identity_headers", "status_code", "reason"),
    [
        ({}, 403, "admin_or_owner_role_required"),
        ({"X-Subject-ID": "alice"}, 403, "admin_or_owner_role_required"),
        ({"X-Subject-Roles": "owner"}, 401, "subject_required"),
    ],
)
def test_unauthorized_reviewer_session_attempt_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    identity_headers: dict[str, str],
    status_code: int,
    reason: str,
) -> None:
    main = _load_dashboard_main()
    main.app.dependency_overrides[main.get_db_pool] = lambda: object()
    main.app.dependency_overrides[main.get_tenant_id] = lambda: "tenant-a"
    client = TestClient(main.app)
    transition = AsyncMock()
    monkeypatch.setattr(main, "_review_transition", transition)

    response = client.post(
        f"/v1/ingestion/review/candidate-facts/{uuid.uuid4()}/supersede",
        json={
            "reason": "review source",
            "source_claim_id": "claim-new",
            "target_claim_id": "claim-old",
            "claim_chain_link_type": "supersedes",
            "claim_chain_source_event_id": "review-event-70-unauthorized",
        },
        headers={
            "X-Tenant-ID": "tenant-a",
            "X-Subject-Tenants": "tenant-a",
            **identity_headers,
        },
    )

    main.app.dependency_overrides.clear()
    client.close()
    assert response.status_code == status_code
    assert response.json()["detail"]["reason"] == reason
    transition.assert_not_awaited()


@pytest.mark.asyncio
async def test_same_signature_promotions_preserve_claim_ids_for_later_conflict_chain() -> None:
    repository = ProvenanceRepository()
    await _seed_claims(repository, "claim-a", "claim-b", "claim-c")
    store = InMemoryGraphFactStore()
    service = GraphFactPromotionService(
        store,
        PromotionPolicy(min_confidence=0.8, min_independent_evidence=1),
        provenance_repository=repository,
    )

    first = CandidateFactRecord(
        fact_id="fact-a",
        tenant_id="tenant-a",
        document_id="doc-a",
        chunk_id="chunk-a",
        subject="Paris",
        predicate="LOCATED_IN",
        object_value="France",
        confidence=0.95,
        evidence_links=[_evidence("ev-a", "chunk-a")],
        extractor_id="test-extractor",
        extractor_version="v1",
        model_id="test-model",
        provider="local",
        provider_version="v1",
        metadata={"claim_id": "claim-a", "target_claim_id": "ignored-target"},
    )
    second = CandidateFactRecord(
        fact_id="fact-b",
        tenant_id="tenant-a",
        document_id="doc-b",
        chunk_id="chunk-b",
        subject="Paris",
        predicate="LOCATED_IN",
        object_value="France",
        confidence=0.94,
        evidence_links=[_evidence("ev-b", "chunk-b")],
        extractor_id="test-extractor",
        extractor_version="v1",
        model_id="test-model",
        provider="local",
        provider_version="v1",
        metadata={"claim_id": "claim-b"},
    )
    conflict = CandidateFactRecord(
        fact_id="fact-c",
        tenant_id="tenant-a",
        document_id="doc-c",
        chunk_id="chunk-c",
        subject="Paris",
        predicate="LOCATED_IN",
        object_value="Texas",
        confidence=0.96,
        evidence_links=[_evidence("ev-c", "chunk-c")],
        extractor_id="test-extractor",
        extractor_version="v1",
        model_id="test-model",
        provider="local",
        provider_version="v1",
        metadata={"claim_id": "claim-c"},
    )

    await store.save_candidate(first)
    await service.promote_candidate("fact-a")
    await store.save_candidate(second)
    second_result = await service.promote_candidate("fact-b")

    assert second_result.promoted_fact is not None
    assert second_result.promoted_fact.metadata["claim_id"] == "claim-a"
    assert second_result.promoted_fact.metadata["claim_ids"] == ["claim-a", "claim-b"]
    assert "ignored-target" not in second_result.promoted_fact.metadata["claim_ids"]

    await store.save_candidate(conflict)
    conflict_result = await service.promote_candidate("fact-c")

    assert conflict_result.reason == "conflict_detected"
    chains = await repository.list_claim_chains("tenant-a")
    assert len(chains) == 1
    assert {chains[0].source_claim_id, chains[0].target_claim_id} == {"claim-a", "claim-c"}

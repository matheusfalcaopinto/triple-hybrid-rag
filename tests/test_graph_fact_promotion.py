from __future__ import annotations

import importlib.util
import sys
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import Any, cast
from uuid import UUID

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.contracts import ArtifactKind, EvidenceLink, SpanOffsets
from triple_hybrid_rag.graph.fact_promotion import (
    CandidateFactRecord,
    CandidateFactStatus,
    GraphFactPromotionService,
    InMemoryGraphFactStore,
    stable_candidate_fact_id,
)


def _load_ontology_suggestions_module() -> ModuleType:
    module_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "triple_hybrid_rag"
        / "graph"
        / "ontology_suggestions.py"
    )
    spec = importlib.util.spec_from_file_location(
        "triple_hybrid_rag.graph.ontology_suggestions", module_path
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ontology_suggestions = _load_ontology_suggestions_module()
AsyncDBOntologySuggestionRepository = cast(
    Any, ontology_suggestions
).AsyncDBOntologySuggestionRepository
OntologySuggestionLabelKind = cast(Any, ontology_suggestions).OntologySuggestionLabelKind
OntologySuggestionSource = cast(Any, ontology_suggestions).OntologySuggestionSource
OntologySuggestionStatus = cast(Any, ontology_suggestions).OntologySuggestionStatus


class FakeOntologySuggestionConn:
    """Fake async DB connection for ontology suggestion rows."""

    def __init__(self) -> None:
        self.rows: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.created_at = datetime(2026, 5, 7, 12, 0, 0)
        self.updated_at = datetime(2026, 5, 7, 12, 1, 0)

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        normalized_sql = " ".join(query.lower().split())
        if "insert into rag_ontology_suggestions" in normalized_sql:
            key = (str(args[1]), str(args[3]), str(args[4]))
            existing = self.rows.get(key)
            if existing is None:
                self.rows[key] = {
                    "id": args[0],
                    "tenant_id": args[1],
                    "label": args[2],
                    "label_kind": args[3],
                    "normalized_label": args[4],
                    "definition": args[5],
                    "examples": args[6],
                    "confidence": args[7],
                    "status": args[8],
                    "source": args[9],
                    "source_chunk_id": args[10],
                    "ontology_version": args[11],
                    "metadata": args[12],
                    "created_at": self.created_at,
                    "updated_at": self.updated_at,
                }
            else:
                existing.update(
                    {
                        "label": args[2],
                        "definition": args[5] or existing["definition"],
                        "examples": args[6],
                        "confidence": max(float(existing["confidence"]), float(args[7])),
                        "source": args[9],
                        "source_chunk_id": args[10] or existing["source_chunk_id"],
                        "ontology_version": args[11],
                        "metadata": args[12],
                        "updated_at": self.updated_at,
                    }
                )
            return dict(self.rows[key])
        if "select status, metadata from rag_ontology_suggestions" in normalized_sql:
            row = self._row_by_tenant_and_id(str(args[0]), str(args[1]))
            if row is None:
                return None
            return {"status": row["status"], "metadata": row["metadata"]}
        if "update rag_ontology_suggestions" in normalized_sql:
            row = self._row_by_tenant_and_id(str(args[0]), str(args[1]))
            if row is None:
                return None
            row["status"] = args[2]
            row["metadata"] = args[3]
            row["updated_at"] = self.updated_at
            return dict(row)
        if "from rag_ontology_suggestions" in normalized_sql:
            return self._row_by_tenant_and_id(str(args[0]), str(args[1]))
        return None

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        normalized_sql = " ".join(query.lower().split())
        if "from rag_ontology_suggestions" not in normalized_sql:
            return []
        tenant_id = str(args[0])
        status = str(args[1]) if len(args) > 1 else None
        rows = [row for row in self.rows.values() if row["tenant_id"] == tenant_id]
        if status is not None:
            rows = [row for row in rows if row["status"] == status]
        return [dict(row) for row in rows]

    def _row_by_tenant_and_id(self, tenant_id: str, suggestion_id: str) -> dict[str, Any] | None:
        for row in self.rows.values():
            if row["tenant_id"] == tenant_id and str(row["id"]) == suggestion_id:
                return row
        return None


def _evidence(evidence_id: str, document_id: str, chunk_id: str) -> EvidenceLink:
    return EvidenceLink(
        evidence_id=evidence_id,
        tenant_id="tenant-a",
        owner_type=ArtifactKind.RELATION,
        owner_id="candidate-owner",
        document_id=document_id,
        chunk_id=chunk_id,
        span_offsets=SpanOffsets(page_start=1, page_end=1, char_start=0, char_end=32),
        weight=0.9,
        extractor_id="entity-relation-extractor",
        model_id="gpt-5-nano",
        provider="openai",
        provider_version="chat-completions",
        citation_label="[candidate-1]",
        created_at=datetime(2026, 4, 29, 12, 0, 0),
        metadata={"quote": "Acme supports Project Atlas."},
    )


def _candidate(
    chunk_id: str,
    evidence_links: list[EvidenceLink],
    *,
    predicate: str = "RELATED_TO",
    object_value: str = "Project Atlas",
    confidence: float = 0.91,
    tenant_id: str = "tenant-a",
) -> CandidateFactRecord:
    fact_id = stable_candidate_fact_id(
        tenant_id=tenant_id,
        subject="Acme Corp",
        predicate=predicate,
        object_value=object_value,
        chunk_id=chunk_id,
    )
    return CandidateFactRecord(
        fact_id=fact_id,
        tenant_id=tenant_id,
        document_id="doc-1",
        chunk_id=chunk_id,
        subject="Acme Corp",
        predicate=predicate,
        object_value=object_value,
        confidence=confidence,
        evidence_links=evidence_links,
        extractor_id="entity-relation-extractor",
        extractor_version="candidate-fact-v1",
        model_id="gpt-5-nano",
        provider="openai",
        provider_version="chat-completions",
    )


@pytest.mark.asyncio
async def test_pending_ontology_suggestion_persists_for_rare_earth_tenant() -> None:
    conn = FakeOntologySuggestionConn()
    repository = AsyncDBOntologySuggestionRepository(conn)

    stored = await repository.create_suggestion(
        tenant_id="rare-earth",
        label="Critical Mineral",
        label_kind=OntologySuggestionLabelKind.ENTITY,
        definition="A mineral material with supply-chain risk.",
        examples=["neodymium", "dysprosium"],
        confidence=0.82,
        source=OntologySuggestionSource.LLM,
        source_chunk_id="chunk-rare-1",
        metadata={"actor": "ontology-extractor"},
    )
    loaded = await repository.get_suggestion("rare-earth", stored.id)

    assert loaded is not None
    assert loaded.tenant_id == "rare-earth"
    assert loaded.label == "Critical Mineral"
    assert loaded.label_kind == OntologySuggestionLabelKind.ENTITY
    assert loaded.normalized_label == "critical_mineral"
    assert loaded.status == OntologySuggestionStatus.PENDING
    assert loaded.examples == ["neodymium", "dysprosium"]
    assert loaded.source_chunk_id == "chunk-rare-1"
    assert loaded.metadata["status_transitions"][0]["to"] == "pending"


@pytest.mark.asyncio
async def test_ontology_suggestion_duplicate_upsert_is_deterministic() -> None:
    conn = FakeOntologySuggestionConn()
    repository = AsyncDBOntologySuggestionRepository(conn)
    stable_id = UUID("11111111-1111-4111-8111-111111111111")
    first = await repository.create_suggestion(
        tenant_id="rare-earth",
        label="SUPPLIES",
        label_kind="relation",
        confidence=0.44,
        source="heuristic",
        suggestion_id=stable_id,
    )

    duplicate = await repository.create_suggestion(
        tenant_id="rare-earth",
        label=" supplies ",
        label_kind="relation",
        confidence=0.9,
        source="llm",
    )

    assert duplicate.id == first.id == stable_id
    assert duplicate.normalized_label == "supplies"
    assert duplicate.confidence == pytest.approx(0.9)
    assert duplicate.status == OntologySuggestionStatus.PENDING
    assert len(conn.rows) == 1


@pytest.mark.asyncio
async def test_ontology_suggestions_are_isolated_between_rare_earth_and_default() -> None:
    conn = FakeOntologySuggestionConn()
    repository = AsyncDBOntologySuggestionRepository(conn)
    rare = await repository.create_suggestion(
        tenant_id="rare-earth",
        label="Refines",
        label_kind="relation",
        source="manual",
    )
    default = await repository.create_suggestion(
        tenant_id="default",
        label="Refines",
        label_kind="relation",
        source="manual",
    )

    rare_rows = await repository.list_suggestions("rare-earth")
    default_rows = await repository.list_suggestions("default")
    rare_approved = await repository.update_status(
        tenant_id="rare-earth",
        suggestion_id=rare.id,
        status="approved",
        actor="reviewer-a",
        reason="validated label",
    )

    assert [row.id for row in rare_rows] == [rare.id]
    assert [row.id for row in default_rows] == [default.id]
    assert rare.id != default.id
    assert rare_approved is not None
    assert rare_approved.status == OntologySuggestionStatus.APPROVED
    assert rare_approved.metadata["status_transitions"][-1] == {
        "from": "pending",
        "to": "approved",
        "actor": "reviewer-a",
        "reason": "validated label",
        "at": rare_approved.metadata["status_transitions"][-1]["at"],
    }
    assert (await repository.get_suggestion("default", rare.id)) is None


@pytest.mark.asyncio
async def test_llm_extracted_fact_starts_pending() -> None:
    store = InMemoryGraphFactStore()
    service = GraphFactPromotionService(store=store)
    candidate = _candidate("chunk-1", [_evidence("ev-1", "doc-1", "chunk-1")])

    stored = await service.submit_candidate(candidate)
    result = await service.promote_candidate(stored.fact_id)

    assert stored.status == CandidateFactStatus.PENDING
    assert result.status == CandidateFactStatus.PENDING
    assert result.reason == "needs_corroboration"
    assert stored.evidence_refs == ["ev-1"]
    assert stored.confidence == pytest.approx(0.91)
    assert stored.extractor_version == "candidate-fact-v1"
    assert store.canonical_facts == {}


@pytest.mark.asyncio
async def test_corroborated_fact_promotes_with_evidence() -> None:
    store = InMemoryGraphFactStore()
    service = GraphFactPromotionService(store=store)
    first = await service.submit_candidate(
        _candidate("chunk-1", [_evidence("ev-1", "doc-1", "chunk-1")])
    )
    await service.submit_candidate(_candidate("chunk-2", [_evidence("ev-2", "doc-2", "chunk-2")]))

    result = await service.promote_candidate(first.fact_id)

    assert result.promoted
    assert result.status == CandidateFactStatus.PROMOTED
    assert result.promoted_fact is not None
    assert result.promoted_fact.status == "canonical"
    assert result.promoted_fact.valid_from is not None
    assert result.promoted_fact.confidence == pytest.approx(0.91)
    assert result.promoted_fact.evidence_refs == ["ev-1", "ev-2"]
    assert len(store.canonical_facts) == 1

    duplicate = await service.promote_candidate(first.fact_id)
    assert duplicate.promoted_fact is not None
    assert duplicate.promoted_fact.relation_id == result.promoted_fact.relation_id
    assert len(store.canonical_facts) == 1


@pytest.mark.asyncio
async def test_candidate_without_evidence_cannot_be_promoted_to_canonical_graph() -> None:
    store = InMemoryGraphFactStore()
    service = GraphFactPromotionService(store=store)
    candidate = await service.submit_candidate(_candidate("chunk-1", []))

    result = await service.promote_candidate(candidate.fact_id)

    assert not result.promoted
    assert result.status == CandidateFactStatus.REVIEW_REQUIRED
    assert result.reason == "missing_evidence"
    assert candidate.review_required is True
    assert store.canonical_facts == {}


@pytest.mark.asyncio
async def test_conflicting_candidate_does_not_silently_overwrite_canonical_fact() -> None:
    store = InMemoryGraphFactStore()
    service = GraphFactPromotionService(store=store)
    first = await service.submit_candidate(
        _candidate("chunk-1", [_evidence("ev-1", "doc-1", "chunk-1")], predicate="LOCATED_IN")
    )
    await service.submit_candidate(
        _candidate("chunk-2", [_evidence("ev-2", "doc-2", "chunk-2")], predicate="LOCATED_IN")
    )
    promoted = await service.promote_candidate(first.fact_id)
    assert promoted.promoted

    conflict = await service.submit_candidate(
        _candidate(
            "chunk-3",
            [_evidence("ev-3", "doc-3", "chunk-3"), _evidence("ev-4", "doc-4", "chunk-4")],
            predicate="LOCATED_IN",
            object_value="Paris",
        )
    )
    result = await service.promote_candidate(conflict.fact_id)

    assert not result.promoted
    assert result.status == CandidateFactStatus.CONFLICT_DETECTED
    assert result.reason == "conflict_detected"
    assert len(store.canonical_facts) == 1


@pytest.mark.asyncio
async def test_invalidation_propagates_to_promoted_candidate_facts() -> None:
    store = InMemoryGraphFactStore()
    service = GraphFactPromotionService(store=store)
    first = await service.submit_candidate(
        _candidate("chunk-1", [_evidence("ev-1", "doc-1", "chunk-1")])
    )
    second = await service.submit_candidate(
        _candidate("chunk-2", [_evidence("ev-2", "doc-2", "chunk-2")])
    )
    result = await service.promote_candidate(first.fact_id)
    assert result.promoted_fact is not None

    invalidated = await service.invalidate_promoted_fact(
        result.promoted_fact.relation_id, reason="source_document_deleted"
    )

    assert invalidated is True
    assert result.promoted_fact.status == "invalidated"
    assert first.status == CandidateFactStatus.INVALIDATED
    assert second.status == CandidateFactStatus.INVALIDATED


def test_review_queue_statuses_are_explicit() -> None:
    assert CandidateFactStatus.APPROVED.value == "approved"
    assert CandidateFactStatus.REJECTED.value == "rejected"
    assert CandidateFactStatus.SUPERSEDED.value == "superseded"


@pytest.mark.asyncio
async def test_approved_candidate_does_not_auto_materialize_graph_fact() -> None:
    store = InMemoryGraphFactStore()
    service = GraphFactPromotionService(store=store)
    candidate = await service.submit_candidate(
        _candidate("chunk-approved", [_evidence("ev-a1", "doc-a1", "chunk-approved")])
    )

    candidate.status = CandidateFactStatus.APPROVED

    assert await store.get_candidate(candidate.fact_id) is candidate
    assert store.canonical_facts == {}


@pytest.mark.asyncio
async def test_rejected_and_superseded_candidates_do_not_materialize_graph_facts() -> None:
    store = InMemoryGraphFactStore()
    service = GraphFactPromotionService(store=store)
    rejected = await service.submit_candidate(
        _candidate("chunk-rejected", [_evidence("ev-r1", "doc-r1", "chunk-rejected")])
    )
    superseded = await service.submit_candidate(
        _candidate(
            "chunk-superseded",
            [_evidence("ev-s1", "doc-s1", "chunk-superseded")],
            object_value="Project Borealis",
        )
    )

    rejected.status = CandidateFactStatus.REJECTED
    superseded.status = CandidateFactStatus.SUPERSEDED

    assert await store.get_candidate(rejected.fact_id) is rejected
    assert await store.get_candidate(superseded.fact_id) is superseded
    assert store.canonical_facts == {}


@pytest.mark.asyncio
async def test_hitl_routing_auto_approves_high_confidence_with_audit() -> None:
    store = InMemoryGraphFactStore()
    service = GraphFactPromotionService(store=store)
    candidate = _candidate(
        "chunk-auto-approve",
        [_evidence("ev-aa", "doc-aa", "chunk-auto-approve")],
        confidence=0.86,
    )

    result = await service.route_candidate(candidate)

    assert result.status == CandidateFactStatus.APPROVED
    assert result.reason == "auto_approved_high_confidence"
    assert candidate.review_required is False
    routing = cast(dict[str, object], candidate.metadata["review_routing"])
    assert routing["explanation"] == "confidence_above_auto_approve_threshold"
    assert store.canonical_facts == {}
    assert store.review_audit_events[-1].to_status == CandidateFactStatus.APPROVED


@pytest.mark.asyncio
async def test_hitl_routing_queues_mid_confidence_with_review_context() -> None:
    store = InMemoryGraphFactStore()
    service = GraphFactPromotionService(store=store)
    candidate = _candidate(
        "chunk-review",
        [_evidence("ev-review", "doc-review", "chunk-review")],
        confidence=0.30,
    )

    result = await service.route_candidate(candidate)
    queue = await service.review_queue("tenant-a")

    assert result.status == CandidateFactStatus.REVIEW_REQUIRED
    assert result.reason == "queued_for_human_review"
    assert queue == [candidate]
    context = cast(dict[str, object], candidate.metadata["review_context"])
    routing = cast(dict[str, object], candidate.metadata["review_routing"])
    assert context["evidence_ids"] == ["ev-review"]
    assert routing["auto_approve_threshold"] == pytest.approx(0.85)
    assert routing["auto_reject_threshold"] == pytest.approx(0.30)


@pytest.mark.asyncio
async def test_hitl_routing_auto_rejects_low_confidence_with_machine_explanation() -> None:
    store = InMemoryGraphFactStore()
    service = GraphFactPromotionService(store=store)
    candidate = _candidate(
        "chunk-auto-reject",
        [_evidence("ev-ar", "doc-ar", "chunk-auto-reject")],
        confidence=0.29,
    )

    result = await service.route_candidate(candidate)

    assert result.status == CandidateFactStatus.REJECTED
    assert result.reason == "auto_rejected_low_confidence"
    assert candidate.metadata["rejection_explanation"] == (
        "confidence_below_auto_reject_threshold"
    )
    assert candidate.review_required is False
    assert await service.review_queue("tenant-a") == []
    assert store.review_audit_events[-1].explanation == "confidence_below_auto_reject_threshold"


@pytest.mark.asyncio
async def test_hitl_routing_thresholds_are_configurable_and_tenant_safe() -> None:
    store = InMemoryGraphFactStore()
    config = RAGConfig(
        _env_file=None,
        rag_hitl_auto_approve_threshold=0.70,
        rag_hitl_auto_reject_threshold=0.20,
    )
    service = GraphFactPromotionService(store=store, config=config)
    tenant_a = _candidate(
        "chunk-tenant-a",
        [_evidence("ev-ta", "doc-ta", "chunk-tenant-a")],
        confidence=0.65,
        tenant_id="tenant-a",
    )
    tenant_b = _candidate(
        "chunk-tenant-b",
        [_evidence("ev-tb", "doc-tb", "chunk-tenant-b")],
        confidence=0.65,
        tenant_id="tenant-b",
    )

    await service.route_candidate(tenant_a)
    await service.route_candidate(tenant_b)
    decided = await service.decide_review(
        tenant_a.fact_id,
        tenant_id="tenant-a",
        decision="approve",
        actor="reviewer-a",
        reason="source checked",
    )

    assert decided.status == CandidateFactStatus.APPROVED
    assert [item.fact_id for item in await service.review_queue("tenant-a")] == []
    assert [item.fact_id for item in await service.review_queue("tenant-b")] == [
        tenant_b.fact_id
    ]
    assert store.review_audit_events[-1].action == "candidate_fact.human_approve"

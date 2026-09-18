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
    candidate_evidence_fingerprint,
    stable_candidate_fact_id,
)


def _config(**values: Any) -> RAGConfig:
    return cast(RAGConfig, cast(Any, RAGConfig)(_env_file=None, rag_config_toml_path="", **values))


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


def _evidence(
    evidence_id: str,
    document_id: str,
    chunk_id: str,
    *,
    occurrence_id: str | None = None,
    tenant_id: str = "tenant-a",
) -> EvidenceLink:
    return EvidenceLink(
        evidence_id=evidence_id,
        tenant_id=tenant_id,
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
        occurrence_id=occurrence_id,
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
    occurrence_id: str | None = None,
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
        occurrence_id=occurrence_id,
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
async def test_corroborated_fact_requires_distinct_documents_not_distinct_chunks() -> None:
    store = InMemoryGraphFactStore()
    service = GraphFactPromotionService(store=store)
    first = await service.submit_candidate(
        _candidate("chunk-1", [_evidence("ev-1", "doc-same", "chunk-1")])
    )
    await service.submit_candidate(
        _candidate("chunk-2", [_evidence("ev-2", "doc-same", "chunk-2")])
    )

    result = await service.promote_candidate(first.fact_id)

    assert not result.promoted
    assert result.reason == "needs_corroboration"
    assert result.status == CandidateFactStatus.PENDING
    assert store.canonical_facts == {}


@pytest.mark.asyncio
async def test_identical_chunk_ids_in_distinct_documents_remain_independent_sources() -> None:
    store = InMemoryGraphFactStore()
    service = GraphFactPromotionService(store=store)
    first = await service.submit_candidate(
        _candidate("shared-content-chunk", [_evidence("ev-1", "doc-a", "shared-content-chunk")])
    )
    await service.submit_candidate(
        _candidate("other-candidate-chunk", [_evidence("ev-2", "doc-b", "shared-content-chunk")])
    )

    result = await service.promote_candidate(first.fact_id)

    assert result.promoted
    assert result.promoted_fact is not None
    assert result.promoted_fact.evidence_refs == ["ev-1", "ev-2"]
    assert result.promoted_fact.metadata["document_id"] == "doc-a"


@pytest.mark.asyncio
async def test_manual_single_source_policy_requires_audited_review() -> None:
    store = InMemoryGraphFactStore()
    service = GraphFactPromotionService(
        store=store, config=_config(rag_graph_promotion_policy="manual_single_source_v1")
    )
    candidate = await service.submit_candidate(
        _candidate("chunk-manual", [_evidence("ev-manual", "doc-manual", "chunk-manual")])
    )

    result = await service.promote_candidate(candidate.fact_id, manual_review_approved=True)

    assert not result.promoted
    assert result.status == CandidateFactStatus.REVIEW_REQUIRED
    assert result.reason == "manual_review_required"
    assert store.canonical_facts == {}


@pytest.mark.asyncio
async def test_manual_single_source_policy_promotes_after_fingerprinted_review() -> None:
    store = InMemoryGraphFactStore()
    service = GraphFactPromotionService(
        store=store, config=_config(rag_graph_promotion_policy="manual_single_source_v1")
    )
    candidate = _candidate(
        "chunk-reviewed", [_evidence("ev-reviewed", "doc-reviewed", "chunk-reviewed")]
    )
    routed = await service.route_candidate(candidate)

    assert routed.status == CandidateFactStatus.REVIEW_REQUIRED
    expected_fingerprint = candidate_evidence_fingerprint(routed.candidate)
    reviewed = await service.decide_review(
        routed.candidate.fact_id,
        tenant_id="tenant-a",
        decision="approve",
        actor="owner-a",
        reason="checked source",
        expected_fingerprint=expected_fingerprint,
    )
    promoted = await service.promote_candidate(reviewed.candidate.fact_id)

    assert promoted.promoted
    assert promoted.promoted_fact is not None
    assert promoted.promoted_fact.metadata["promotion_policy"] == "manual_single_source_v1"
    audit = store.review_audit_events[-2]
    assert audit.action == "candidate_fact.human_approve"
    assert audit.actor == "owner-a"
    assert audit.metadata["evidence_fingerprint"] == expected_fingerprint
    assert audit.metadata["evidence_ids"] == ["ev-reviewed"]
    assert audit.metadata["independent_evidence_count"] == 1


@pytest.mark.asyncio
async def test_manual_single_source_review_ignores_pending_sibling_candidate_evidence() -> None:
    store = InMemoryGraphFactStore()
    service = GraphFactPromotionService(
        store=store, config=_config(rag_graph_promotion_policy="manual_single_source_v1")
    )
    routed = await service.route_candidate(
        _candidate("chunk-reviewed-a", [_evidence("ev-reviewed-a", "doc-a", "chunk-reviewed-a")])
    )
    expected_fingerprint = candidate_evidence_fingerprint(routed.candidate)
    reviewed = await service.decide_review(
        routed.candidate.fact_id,
        tenant_id="tenant-a",
        decision="approve",
        actor="owner-a",
        reason="checked source",
        expected_fingerprint=expected_fingerprint,
    )
    sibling = await service.submit_candidate(
        _candidate("chunk-reviewed-b", [_evidence("ev-reviewed-b", "doc-b", "chunk-reviewed-b")])
    )

    promoted = await service.promote_candidate(reviewed.candidate.fact_id)

    assert promoted.promoted
    assert promoted.reason == "promoted"
    assert promoted.promoted_fact is not None
    assert promoted.promoted_fact.evidence_refs == ["ev-reviewed-a"]
    assert promoted.promoted_fact.candidate_fact_ids == [reviewed.candidate.fact_id]
    assert store.candidates[reviewed.candidate.fact_id].status == CandidateFactStatus.PROMOTED
    assert store.candidates[sibling.fact_id].status == CandidateFactStatus.PENDING


@pytest.mark.asyncio
async def test_manual_single_source_does_not_promote_rejected_sibling_candidate() -> None:
    store = InMemoryGraphFactStore()
    service = GraphFactPromotionService(
        store=store, config=_config(rag_graph_promotion_policy="manual_single_source_v1")
    )
    approved = await service.route_candidate(
        _candidate("chunk-approved", [_evidence("ev-approved", "doc-a", "chunk-approved")])
    )
    rejected = await service.route_candidate(
        _candidate("chunk-rejected", [_evidence("ev-rejected", "doc-b", "chunk-rejected")])
    )
    reviewed = await service.decide_review(
        approved.candidate.fact_id,
        tenant_id="tenant-a",
        decision="approve",
        actor="owner-a",
        reason="checked source",
        expected_fingerprint=candidate_evidence_fingerprint(approved.candidate),
    )
    rejected_decision = await service.decide_review(
        rejected.candidate.fact_id,
        tenant_id="tenant-a",
        decision="reject",
        actor="owner-a",
        reason="bad source",
        expected_fingerprint=candidate_evidence_fingerprint(rejected.candidate),
    )

    promoted = await service.promote_candidate(reviewed.candidate.fact_id)

    assert promoted.promoted
    assert promoted.promoted_fact is not None
    assert promoted.promoted_fact.evidence_refs == ["ev-approved"]
    assert store.candidates[reviewed.candidate.fact_id].status == CandidateFactStatus.PROMOTED
    assert (
        store.candidates[rejected_decision.candidate.fact_id].status == CandidateFactStatus.REJECTED
    )


@pytest.mark.asyncio
async def test_manual_single_source_later_approved_sibling_adds_only_own_evidence() -> None:
    store = InMemoryGraphFactStore()
    service = GraphFactPromotionService(
        store=store, config=_config(rag_graph_promotion_policy="manual_single_source_v1")
    )
    first = await service.route_candidate(
        _candidate("chunk-first", [_evidence("ev-first", "doc-a", "chunk-first")])
    )
    second = await service.route_candidate(
        _candidate("chunk-second", [_evidence("ev-second", "doc-b", "chunk-second")])
    )
    first_review = await service.decide_review(
        first.candidate.fact_id,
        tenant_id="tenant-a",
        decision="approve",
        actor="owner-a",
        reason="checked first",
        expected_fingerprint=candidate_evidence_fingerprint(first.candidate),
    )
    first_promoted = await service.promote_candidate(first_review.candidate.fact_id)
    assert first_promoted.promoted_fact is not None
    first_relation_id = first_promoted.promoted_fact.relation_id
    first_evidence_refs = list(first_promoted.promoted_fact.evidence_refs)
    second_review = await service.decide_review(
        second.candidate.fact_id,
        tenant_id="tenant-a",
        decision="approve",
        actor="owner-a",
        reason="checked second",
        expected_fingerprint=candidate_evidence_fingerprint(second.candidate),
    )

    second_promoted = await service.promote_candidate(second_review.candidate.fact_id)

    assert first_evidence_refs == ["ev-first"]
    assert second_promoted.promoted_fact is not None
    assert second_promoted.promoted_fact.relation_id == first_relation_id
    assert second_promoted.promoted_fact.evidence_refs == ["ev-first", "ev-second"]
    assert second_promoted.promoted_fact.candidate_fact_ids == [
        first_review.candidate.fact_id,
        second_review.candidate.fact_id,
    ]
    assert store.candidates[first_review.candidate.fact_id].status == CandidateFactStatus.PROMOTED
    assert store.candidates[second_review.candidate.fact_id].status == CandidateFactStatus.PROMOTED


@pytest.mark.asyncio
async def test_manual_single_source_policy_rejects_stale_review_fingerprint() -> None:
    store = InMemoryGraphFactStore()
    service = GraphFactPromotionService(
        store=store, config=_config(rag_graph_promotion_policy="manual_single_source_v1")
    )
    routed = await service.route_candidate(
        _candidate("chunk-stale", [_evidence("ev-stale", "doc-stale", "chunk-stale")])
    )
    expected_fingerprint = candidate_evidence_fingerprint(routed.candidate)
    reviewed = await service.decide_review(
        routed.candidate.fact_id,
        tenant_id="tenant-a",
        decision="approve",
        actor="owner-a",
        reason="checked source",
        expected_fingerprint=expected_fingerprint,
    )
    reviewed.candidate.evidence_links.append(_evidence("ev-new", "doc-new", "chunk-new"))
    await store.save_candidate(reviewed.candidate)

    promoted = await service.promote_candidate(reviewed.candidate.fact_id)

    assert not promoted.promoted
    assert promoted.status == CandidateFactStatus.REVIEW_REQUIRED
    assert promoted.reason == "manual_review_fingerprint_stale"
    assert promoted.candidate.metadata["review_conflict"] == "manual_review_fingerprint_stale"


@pytest.mark.asyncio
async def test_legacy_corroborated_policy_still_requires_two_sources_for_tenant_b() -> None:
    store = InMemoryGraphFactStore()
    service = GraphFactPromotionService(store=store, config=_config())
    first = await service.submit_candidate(
        _candidate(
            "chunk-b1",
            [_evidence("ev-b1", "doc-b1", "chunk-b1", tenant_id="tenant-b")],
            tenant_id="tenant-b",
        )
    )

    blocked = await service.promote_candidate(first.fact_id, manual_review_approved=True)
    assert blocked.reason == "needs_corroboration"
    assert not blocked.promoted

    await service.submit_candidate(
        _candidate(
            "chunk-b2",
            [_evidence("ev-b2", "doc-b2", "chunk-b2", tenant_id="tenant-b")],
            tenant_id="tenant-b",
        )
    )
    promoted = await service.promote_candidate(first.fact_id, manual_review_approved=True)

    assert promoted.promoted
    assert promoted.promoted_fact is not None
    assert promoted.promoted_fact.tenant_id == "tenant-b"
    assert promoted.promoted_fact.metadata["promotion_policy"] == "corroborated_v1"


@pytest.mark.asyncio
async def test_manual_single_source_promotion_is_idempotent_after_concurrent_retry() -> None:
    store = InMemoryGraphFactStore()
    service = GraphFactPromotionService(
        store=store, config=_config(rag_graph_promotion_policy="manual_single_source_v1")
    )
    routed = await service.route_candidate(
        _candidate("chunk-idem", [_evidence("ev-idem", "doc-idem", "chunk-idem")])
    )
    reviewed = await service.decide_review(
        routed.candidate.fact_id,
        tenant_id="tenant-a",
        decision="approve",
        actor="owner-a",
        reason="checked source",
        expected_fingerprint=candidate_evidence_fingerprint(routed.candidate),
    )

    first = await service.promote_candidate(reviewed.candidate.fact_id)
    second = await service.promote_candidate(reviewed.candidate.fact_id)

    assert first.promoted_fact is not None
    assert second.promoted_fact is not None
    assert second.reason == "already_promoted"
    assert second.promoted_fact.relation_id == first.promoted_fact.relation_id
    assert len(store.canonical_facts) == 1


@pytest.mark.asyncio
async def test_candidate_occurrence_id_is_carried_into_review_context_and_canonical_provenance() -> (
    None
):
    store = InMemoryGraphFactStore()
    service = GraphFactPromotionService(store=store)
    first = await service.submit_candidate(
        _candidate(
            "chunk-1",
            [_evidence("ev-1", "doc-1", "chunk-1", occurrence_id="occurrence-1")],
            occurrence_id="occurrence-1",
        )
    )
    await service.submit_candidate(
        _candidate(
            "chunk-2",
            [_evidence("ev-2", "doc-2", "chunk-2", occurrence_id="occurrence-2")],
            occurrence_id="occurrence-2",
        )
    )

    routed = await service.route_candidate(first)
    result = await service.promote_candidate(first.fact_id)

    review_context = cast(dict[str, object], routed.candidate.metadata["review_context"])
    assert review_context["occurrence_id"] == "occurrence-1"
    assert result.promoted_fact is not None
    assert result.promoted_fact.metadata["occurrence_id"] == "occurrence-1"


@pytest.mark.asyncio
async def test_repeated_occurrences_do_not_count_as_independent_corroboration() -> None:
    store = InMemoryGraphFactStore()
    service = GraphFactPromotionService(store=store)
    first = await service.submit_candidate(
        _candidate(
            "chunk-1",
            [_evidence("ev-1", "doc-1", "chunk-1", occurrence_id="occurrence-1")],
            occurrence_id="occurrence-1",
        )
    )
    await service.submit_candidate(
        _candidate(
            "chunk-1-repeat",
            [_evidence("ev-2", "doc-1", "chunk-1", occurrence_id="occurrence-2")],
            occurrence_id="occurrence-2",
        )
    )

    result = await service.promote_candidate(first.fact_id)

    assert not result.promoted
    assert result.reason == "needs_corroboration"
    assert result.status == CandidateFactStatus.PENDING
    assert store.canonical_facts == {}


@pytest.mark.asyncio
async def test_candidate_occurrence_conflict_with_matching_evidence_is_rejected() -> None:
    store = InMemoryGraphFactStore()
    service = GraphFactPromotionService(store=store)
    first = await service.submit_candidate(
        _candidate(
            "chunk-1",
            [_evidence("ev-1", "doc-1", "chunk-1", occurrence_id="occurrence-other")],
            occurrence_id="occurrence-candidate",
        )
    )
    await service.submit_candidate(_candidate("chunk-2", [_evidence("ev-2", "doc-2", "chunk-2")]))

    with pytest.raises(ValueError, match="occurrence_id conflicts"):
        await service.promote_candidate(first.fact_id)

    assert store.canonical_facts == {}


@pytest.mark.asyncio
async def test_candidate_occurrence_without_matching_evidence_is_rejected() -> None:
    store = InMemoryGraphFactStore()
    service = GraphFactPromotionService(store=store)
    first = await service.submit_candidate(
        _candidate(
            "chunk-1",
            [_evidence("ev-1", "doc-elsewhere", "chunk-elsewhere", occurrence_id="occurrence-1")],
            occurrence_id="occurrence-1",
        )
    )
    await service.submit_candidate(_candidate("chunk-2", [_evidence("ev-2", "doc-2", "chunk-2")]))

    with pytest.raises(ValueError, match="no matching evidence"):
        await service.promote_candidate(first.fact_id)

    assert store.canonical_facts == {}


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
    assert candidate.metadata["rejection_explanation"] == ("confidence_below_auto_reject_threshold")
    assert candidate.review_required is False
    assert await service.review_queue("tenant-a") == []
    assert store.review_audit_events[-1].explanation == "confidence_below_auto_reject_threshold"


@pytest.mark.asyncio
async def test_hitl_routing_thresholds_are_configurable_and_tenant_safe() -> None:
    store = InMemoryGraphFactStore()
    config = _config(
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
    assert [item.fact_id for item in await service.review_queue("tenant-b")] == [tenant_b.fact_id]
    assert store.review_audit_events[-1].action == "candidate_fact.human_approve"

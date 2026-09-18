from __future__ import annotations

import argparse
import asyncio
import json
from typing import Any
from uuid import UUID

from triple_hybrid_rag.cli_graph import (
    graph_claim_dispute_payload,
    graph_contradictions_payload,
    graph_credibility_score_payload,
    graph_evidence_localize_payload,
    graph_extract_payload,
    graph_fact_promote_payload,
    graph_importance_score_payload,
    graph_investigation_enqueue_payload,
    graph_investigation_next_payload,
    graph_investigation_status_payload,
    graph_ontology_suggest_payload,
    graph_vote_tally_payload,
    is_graph_command,
    register_graph_commands,
)
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.core.entity_extractor import (
    EntityExtraction,
    GraphExtractionResult,
    RelationExtraction,
)
from triple_hybrid_rag.graph.fact_promotion import InMemoryGraphFactStore
from triple_hybrid_rag.types import ChildChunk


def _config(**updates: Any) -> RAGConfig:
    return RAGConfig.model_validate({}).model_copy(update=updates)


class FakeExtractor:
    def __init__(self) -> None:
        self.chunks: list[ChildChunk] = []

    async def extract(self, chunks: list[ChildChunk]) -> GraphExtractionResult:
        self.chunks.extend(chunks)
        return GraphExtractionResult(
            entities=[
                EntityExtraction(
                    chunk_id=str(chunks[0].id),
                    name="Alpha",
                    canonical_name="alpha",
                    entity_type="ORG",
                    confidence=0.9,
                )
            ],
            relations=[
                RelationExtraction(
                    chunk_id=str(chunks[0].id),
                    subject="Alpha",
                    object="Verified",
                    relation_type="STATUS",
                    confidence=0.8,
                )
            ],
            provider="test",
            extractor_id="fake-extractor",
            model_id="fake-model",
        )


def test_register_graph_commands_exposes_native_graph_completion_commands() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command")

    register_graph_commands(subparsers)
    args = parser.parse_args(
        [
            "graph-fact-promote",
            "--tenant",
            "tenant-a",
            "--candidate-json",
            '{"subject":"A","predicate":"mentions","object_value":"B","confidence":0.7,'
            '"evidence":[{"evidence_id":"ev","document_id":"11111111-1111-1111-1111-111111111111",'
            '"chunk_id":"22222222-2222-2222-2222-222222222222"}]}',
        ]
    )

    assert args.command == "graph-fact-promote"
    assert is_graph_command("graph-extract")
    assert is_graph_command("graph-credibility-score")
    assert is_graph_command("graph-evidence-localize")
    assert is_graph_command("graph-investigation-enqueue")


def test_graph_extract_uses_injected_extractor_and_flag_off_is_explicit() -> None:
    extractor = FakeExtractor()
    args = argparse.Namespace(
        tenant="tenant-a",
        subject="user-a",
        collection="docs",
        chunk_id="22222222-2222-2222-2222-222222222222",
        document_id="11111111-1111-1111-1111-111111111111",
        text="Alpha is verified.",
        source_id="source-a",
    )

    payload = asyncio.run(
        graph_extract_payload(
            args,
            extractor=extractor,
            config=_config(rag_entity_extraction_enabled=True),
        )
    )

    assert payload["status"] == "succeeded"
    assert payload["external_services_used"] is False
    assert payload["entity_count"] == 1
    assert extractor.chunks[0].tenant_id == "tenant-a"
    assert extractor.chunks[0].metadata["subject_id"] == "user-a"
    assert payload["entities"][0]["metadata"]["tenant_id"] == "tenant-a"

    disabled = asyncio.run(
        graph_extract_payload(
            args, extractor=extractor, config=_config(rag_entity_extraction_enabled=False)
        )
    )

    assert disabled["status"] == "error"
    assert "Entity extraction is disabled" in disabled["error"]["message"]


def test_graph_ontology_suggest_respects_flag_and_tenant_scope() -> None:
    args = argparse.Namespace(
        tenant="tenant-a",
        label="New Entity",
        kind="entity",
        definition="A proposed entity label",
        example=["Alpha"],
        confidence=0.7,
        source="manual",
        source_chunk_id="chunk-a",
        domain="finance",
        actor="reviewer-a",
    )

    payload = asyncio.run(
        graph_ontology_suggest_payload(args, config=_config(rag_ontology_review_enabled=True))
    )

    assert payload["status"] == "pass"
    assert payload["persisted"] is False
    assert payload["suggestion"]["tenant_id"] == "tenant-a"
    assert payload["suggestion"]["normalized_label"] == "new_entity"

    disabled = asyncio.run(
        graph_ontology_suggest_payload(args, config=_config(rag_ontology_review_enabled=False))
    )

    assert disabled["status"] == "error"
    assert "Ontology review is disabled" in disabled["error"]["message"]


def _candidate_payload(*, tenant_id: str = "tenant-a") -> str:
    return json.dumps(
        {
            "tenant_id": tenant_id,
            "subject": "Alpha",
            "predicate": "MENTIONS",
            "object_value": "Beta",
            "confidence": 0.91,
            "provider": "local-test",
            "model_id": "model-a",
            "evidence": [
                {
                    "evidence_id": "ev-1",
                    "tenant_id": tenant_id,
                    "document_id": "11111111-1111-1111-1111-111111111111",
                    "chunk_id": "22222222-2222-2222-2222-222222222222",
                    "occurrence_id": "33333333-3333-3333-3333-333333333333",
                    "span_offsets": {
                        "page_start": 1,
                        "page_end": 1,
                        "char_start": 0,
                        "char_end": 5,
                    },
                },
                {
                    "evidence_id": "ev-2",
                    "tenant_id": tenant_id,
                    "document_id": "44444444-4444-4444-4444-444444444444",
                    "chunk_id": "55555555-5555-5555-5555-555555555555",
                    "span_offsets": {"page_start": 2, "page_end": 2},
                },
            ],
        }
    )


def test_graph_fact_promote_requires_provenance_and_preserves_candidate_status() -> None:
    payload = asyncio.run(
        graph_fact_promote_payload(
            argparse.Namespace(
                tenant="tenant-a",
                candidate_json=_candidate_payload(),
                manual_review_approved=True,
            ),
            store=InMemoryGraphFactStore(),
            config=_config(),
        )
    )

    assert payload["status"] == "pass"
    assert payload["promoted"] is True
    assert payload["candidate"]["tenant_id"] == "tenant-a"
    assert payload["candidate"]["evidence_links"][0]["occurrence_id"] == str(
        UUID("33333333-3333-3333-3333-333333333333")
    )

    missing_evidence = asyncio.run(
        graph_fact_promote_payload(
            argparse.Namespace(
                tenant="tenant-a",
                candidate_json=json.dumps(
                    {
                        "subject": "Alpha",
                        "predicate": "MENTIONS",
                        "object_value": "Beta",
                        "confidence": 0.9,
                    }
                ),
                manual_review_approved=True,
            ),
            store=InMemoryGraphFactStore(),
            config=_config(),
        )
    )
    assert missing_evidence["status"] == "error"
    assert "evidence must be a non-empty array" in missing_evidence["error"]["message"]

    mismatch = asyncio.run(
        graph_fact_promote_payload(
            argparse.Namespace(
                tenant="tenant-a",
                candidate_json=_candidate_payload(tenant_id="tenant-b"),
                manual_review_approved=True,
            ),
            store=InMemoryGraphFactStore(),
            config=_config(),
        )
    )
    assert mismatch["status"] == "error"
    assert "tenant_id must match --tenant" in mismatch["error"]["message"]


class FailingAcquirePool:
    def acquire(self) -> Any:
        raise RuntimeError("persistent store required")


def test_graph_fact_promote_default_path_requires_persistent_store() -> None:
    payload = asyncio.run(
        graph_fact_promote_payload(
            argparse.Namespace(
                tenant="tenant-a",
                candidate_json=_candidate_payload(),
                manual_review_approved=True,
            ),
            pool=FailingAcquirePool(),
            config=_config(),
        )
    )

    assert payload["status"] == "error"
    assert payload["error"]["message"]


def test_graph_vote_tally_outputs_contested_keep_both_and_rejects_scope_mismatch() -> None:
    tally = graph_vote_tally_payload(
        argparse.Namespace(
            tenant="tenant-a",
            fact_id="fact-1",
            fact_type="location",
            ballot_json=[
                json.dumps(
                    {
                        "source_id": "source-a",
                        "choice": "support",
                        "submitted_at": "2026-01-01T00:00:00+00:00",
                        "source_weight": 1.0,
                    }
                ),
                json.dumps(
                    {
                        "source_id": "source-b",
                        "choice": "reject",
                        "submitted_at": "2026-01-01T00:00:00+00:00",
                        "source_weight": 1.0,
                    }
                ),
            ],
            tally_at="2026-01-02T00:00:00+00:00",
            information_type="structural",
            fact_timestamp="2026-01-01T00:00:00+00:00",
        )
    )

    assert tally["status"] == "pass"
    assert tally["tally"]["outcome"] == "contested"
    assert tally["keep_both"] is True
    assert tally["tally"]["claim_chain_records"]

    mismatch = graph_vote_tally_payload(
        argparse.Namespace(
            tenant="tenant-a",
            fact_id="fact-1",
            fact_type="location",
            ballot_json=[
                json.dumps(
                    {
                        "tenant_id": "tenant-b",
                        "source_id": "source-a",
                        "choice": "support",
                        "submitted_at": "2026-01-01T00:00:00+00:00",
                    }
                )
            ],
            tally_at="2026-01-02T00:00:00+00:00",
            information_type=None,
            fact_timestamp=None,
        )
    )
    assert mismatch["status"] == "error"
    assert "tenant_id must match --tenant" in mismatch["error"]["message"]


class FakeClaimChainService:
    async def resolve_conflict(
        self,
        tenant_id: str,
        left_claim_id: str,
        right_claim_id: str,
        reason: str,
        *,
        source_event_id: str | None = None,
    ) -> dict[str, Any]:
        return {
            "tenant_id": tenant_id,
            "left_claim_id": left_claim_id,
            "right_claim_id": right_claim_id,
            "reason": reason,
            "source_event_id": source_event_id,
            "resolution": "keep_both_disputed",
        }


def test_graph_claim_dispute_uses_service_and_keeps_both() -> None:
    payload = asyncio.run(
        graph_claim_dispute_payload(
            argparse.Namespace(
                tenant="tenant-a",
                left_claim_id="claim-a",
                right_claim_id="claim-b",
                reason="conflicting evidence",
                source_event_id="event-a",
            ),
            service=FakeClaimChainService(),
        )
    )

    assert payload["status"] == "pass"
    assert payload["keep_both"] is True
    assert payload["resolution"]["resolution"] == "keep_both_disputed"


def test_graph_contradictions_detects_conflicts_and_rejects_scope_mismatch() -> None:
    candidate = json.dumps(
        {
            "tenant_id": "tenant-a",
            "fact_id": "candidate-1",
            "subject": "Alpha",
            "predicate": "LOCATED_IN",
            "object_value": "Paris",
            "confidence": 0.9,
        }
    )
    existing = json.dumps(
        {
            "tenant_id": "tenant-a",
            "fact_id": "existing-1",
            "subject": "Alpha",
            "predicate": "LOCATED_IN",
            "object_value": "Rome",
            "confidence": 0.9,
        }
    )

    payload = graph_contradictions_payload(
        argparse.Namespace(
            tenant="tenant-a",
            candidate_json=[candidate],
            existing_json=[existing],
            range_rule_json=[],
            escalation_threshold=0.8,
        )
    )

    assert payload["status"] == "pass"
    assert payload["finding_count"] >= 1
    assert payload["findings"][0]["candidate_fact"]["tenant_id"] == "tenant-a"

    mismatch = graph_contradictions_payload(
        argparse.Namespace(
            tenant="tenant-a",
            candidate_json=[candidate.replace("tenant-a", "tenant-b")],
            existing_json=[],
            range_rule_json=[],
            escalation_threshold=0.8,
        )
    )
    assert mismatch["status"] == "error"
    assert "tenant_id must match --tenant" in mismatch["error"]["message"]


def test_graph_importance_and_credibility_score_payloads() -> None:
    importance = graph_importance_score_payload(
        argparse.Namespace(
            tenant="tenant-a",
            fact_json=json.dumps(
                {
                    "tenant_id": "tenant-a",
                    "fact_id": "fact-1",
                    "subject": "Alpha",
                    "predicate": "MENTIONS",
                    "object_value": "Beta",
                    "confidence": 0.9,
                    "source_credibility": 0.8,
                    "retrieval_layers": ["lexical", "semantic", "graph"],
                    "impacted_layers": ["graph"],
                }
            ),
            query_entity=["Alpha"],
            reference_time="2026-01-02T00:00:00+00:00",
        )
    )
    assert importance["status"] == "pass"
    assert importance["score"]["tenant_id"] == "tenant-a"
    assert importance["score"]["score"] > 0

    credibility = graph_credibility_score_payload(
        argparse.Namespace(
            tenant="tenant-a",
            source_id="source-a",
            tier="academic",
            topic="finance",
            topic_adjustment=0.05,
            metadata_json='{"reviewed_by":"cli"}',
        )
    )
    assert credibility["status"] == "pass"
    assert credibility["score"]["tenant_id"] == "tenant-a"
    assert credibility["score"]["score"] == 0.85

    invalid = graph_credibility_score_payload(
        argparse.Namespace(
            tenant="tenant-a",
            source_id="source-a",
            tier="unknown-tier",
            topic=None,
            topic_adjustment=0.0,
            metadata_json="{}",
        )
    )
    assert invalid["status"] == "error"
    assert "unsupported source credibility tier" in invalid["error"]["message"]


def test_graph_investigation_payloads_use_durable_queue_adapter() -> None:
    from triple_hybrid_rag.graph.investigation_queue import InMemoryInvestigationQueue

    queue = InMemoryInvestigationQueue()

    enqueued = asyncio.run(
        graph_investigation_enqueue_payload(
            argparse.Namespace(
                tenant="tenant-a",
                topic="Acme HQ Location",
                contradiction_count=2,
                source_credibility_gap=0.5,
                metadata_json='{"finding_ids":["finding-1"]}',
                now="2026-01-01T00:00:00+00:00",
            ),
            queue=queue,
        )
    )
    leased = asyncio.run(
        graph_investigation_next_payload(
            argparse.Namespace(
                tenant="tenant-a",
                lease_owner="tester",
                now="2026-01-01T00:01:00+00:00",
            ),
            queue=queue,
        )
    )
    status = asyncio.run(
        graph_investigation_status_payload(argparse.Namespace(tenant="tenant-a"), queue=queue)
    )

    assert enqueued["status"] == "accepted"
    assert enqueued["state_repository"] == "AsyncAuditInvestigationQueue"
    assert leased["status"] == "leased"
    assert leased["dispatch"]["metadata"]["lease_owner"] == "tester"
    assert status["queue"]["leased_count"] == 1


def test_graph_evidence_localize_reports_missing_persistent_candidate() -> None:
    payload = asyncio.run(
        graph_evidence_localize_payload(
            argparse.Namespace(tenant="tenant-a", fact_id="11111111-1111-1111-1111-111111111111"),
            pool=FailingAcquirePool(),
        )
    )

    assert payload["status"] == "error"
    assert payload["error"]["message"]

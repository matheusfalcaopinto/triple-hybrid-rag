# pyright: reportAttributeAccessIssue=false, reportArgumentType=false, reportCallIssue=false, reportPrivateUsage=false, reportExplicitAny=false, reportUnusedCallResult=false
from __future__ import annotations

import sys
from types import ModuleType
from typing import Any
from uuid import uuid4

import pytest

from triple_hybrid_rag.contracts import ArtifactKind, EvidenceLink, SpanOffsets
from triple_hybrid_rag.graph.backends import GraphBackendError, GraphEdge, SQLGraphStoreAdapter
from triple_hybrid_rag.graph.fact_promotion import (
    CandidateFactRecord,
    GraphFactPromotionService,
    PromotionPolicy,
    stable_candidate_fact_id,
)
from triple_hybrid_rag.graph.puppygraph import PuppyGraphError
from triple_hybrid_rag.types import ChildChunk, TripleProvenance


def _install_entity_extractor_stubs() -> None:
    if "openai" not in sys.modules:
        openai = ModuleType("openai")
        openai.APIStatusError = RuntimeError  # type: ignore[attr-defined]
        openai.AsyncOpenAI = object  # type: ignore[attr-defined]
        sys.modules["openai"] = openai
    if "tenacity" not in sys.modules:
        tenacity = ModuleType("tenacity")
        tenacity.retry = lambda *args, **kwargs: (lambda func: func)  # type: ignore[attr-defined]
        tenacity.stop_after_attempt = lambda *args, **kwargs: None  # type: ignore[attr-defined]
        tenacity.wait_exponential = lambda *args, **kwargs: None  # type: ignore[attr-defined]
        sys.modules["tenacity"] = tenacity


class FakeEntityConn:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []
        self.executed: list[tuple[str, tuple[Any, ...]]] = []

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any]:
        self.executed.append((query, args))
        row = {"id": uuid4(), "metadata": args[-1]}
        self.rows.append(row)
        return row

    async def execute(self, query: str, *args: Any) -> None:
        self.executed.append((query, args))


def _chunk() -> ChildChunk:
    return ChildChunk(
        id=uuid4(),
        parent_id=uuid4(),
        document_id=uuid4(),
        tenant_id="tenant-a",
        text="Acme supports Project Atlas.",
        content_hash="chunk-hash",
    )


def _evidence(evidence_id: str, document_id: str, chunk_id: str) -> EvidenceLink:
    return EvidenceLink(
        evidence_id=evidence_id,
        tenant_id="tenant-a",
        owner_type=ArtifactKind.RELATION,
        owner_id="candidate-owner",
        document_id=document_id,
        chunk_id=chunk_id,
        span_offsets=SpanOffsets(char_start=0, char_end=12),
        weight=0.9,
        extractor_id="entity-relation-extractor",
        model_id="gpt-5-nano",
        provider="openai",
        provider_version="chat-completions",
        citation_label="[candidate-1]",
    )


@pytest.mark.asyncio
async def test_entity_extraction_writes_entity_triple_provenance() -> None:
    _install_entity_extractor_stubs()
    from triple_hybrid_rag.core.entity_extractor import EntityExtraction, _upsert_entities

    chunk = _chunk()
    conn = FakeEntityConn()

    await _upsert_entities(
        conn,
        [
            EntityExtraction(
                chunk_id=str(chunk.id),
                name="Acme",
                canonical_name="acme",
                entity_type="ORGANIZATION",
                confidence=0.82,
                model_id="gpt-5-nano",
            )
        ],
        {str(chunk.id): chunk},
        "tenant-a",
        chunk.document_id,
    )

    metadata = conn.rows[0]["metadata"]
    assert '"source":' in metadata
    assert '"confidence": 0.82' in metadata
    assert '"extraction_method": "entity-relation-extractor"' in metadata
    assert f'"chunk_id": "{chunk.id}"' in metadata


@pytest.mark.asyncio
async def test_relation_extraction_rejects_missing_source_chunk() -> None:
    _install_entity_extractor_stubs()
    from triple_hybrid_rag.core.entity_extractor import (
        RelationExtraction,
        _build_chunk_provenance_lookup,
        _insert_candidate_facts,
    )

    with pytest.raises(ValueError, match="missing source chunk provenance"):
        await _insert_candidate_facts(
            FakeEntityConn(),
            [
                RelationExtraction(
                    chunk_id="missing",
                    subject="Acme",
                    object="Project Atlas",
                    relation_type="RELATED_TO",
                    confidence=0.7,
                )
            ],
            _build_chunk_provenance_lookup([]),
            "tenant-a",
            uuid4(),
        )


def test_occurrence_lookup_rejects_a_different_declared_chunk() -> None:
    _install_entity_extractor_stubs()
    from triple_hybrid_rag.core.entity_extractor import _build_chunk_provenance_lookup

    chunk = _chunk()
    chunk.occurrence_id = uuid4()
    lookup = _build_chunk_provenance_lookup([chunk])

    with pytest.raises(ValueError, match="occurrence does not match source chunk"):
        lookup.resolve(str(uuid4()), str(chunk.occurrence_id), label="relation")

    assert lookup.resolve(str(chunk.id), str(chunk.occurrence_id), label="relation") is chunk


@pytest.mark.asyncio
async def test_relation_promotion_round_trips_canonical_provenance_metadata() -> None:
    document_id = str(uuid4())
    corroborating_document_id = str(uuid4())
    chunk_a = str(uuid4())
    chunk_b = str(uuid4())
    service = GraphFactPromotionService(
        policy=PromotionPolicy(min_confidence=0.5, min_independent_evidence=2)
    )
    fact_id_a = stable_candidate_fact_id(
        tenant_id="tenant-a",
        subject="Acme",
        predicate="RELATED_TO",
        object_value="Atlas",
        chunk_id=chunk_a,
    )
    fact_id_b = stable_candidate_fact_id(
        tenant_id="tenant-a",
        subject="Acme",
        predicate="RELATED_TO",
        object_value="Atlas",
        chunk_id=chunk_b,
    )
    for fact_id, source_document_id, chunk_id, evidence_id in (
        (fact_id_a, document_id, chunk_a, "ev-a"),
        (fact_id_b, corroborating_document_id, chunk_b, "ev-b"),
    ):
        await service.submit_candidate(
            CandidateFactRecord(
                fact_id=fact_id,
                tenant_id="tenant-a",
                document_id=source_document_id,
                chunk_id=chunk_id,
                subject="Acme",
                predicate="RELATED_TO",
                object_value="Atlas",
                confidence=0.91,
                evidence_links=[_evidence(evidence_id, source_document_id, chunk_id)],
                extractor_id="entity-relation-extractor",
                extractor_version="candidate-fact-v1",
                model_id="gpt-5-nano",
                provider="openai",
                provider_version="chat-completions",
            )
        )

    result = await service.promote_candidate(fact_id_a)

    assert result.promoted_fact is not None
    provenance = TripleProvenance.from_metadata(result.promoted_fact.metadata)
    assert provenance.source == document_id
    assert provenance.confidence == pytest.approx(0.91)
    assert provenance.extraction_method == "entity-relation-extractor"
    assert provenance.evidence_ids == ["ev-a", "ev-b"]


def test_direct_relation_payload_rejects_missing_provenance() -> None:
    from triple_hybrid_rag.graph.puppygraph import _relation_to_payload
    from triple_hybrid_rag.types import Relation

    with pytest.raises(PuppyGraphError, match="provenance metadata"):
        _relation_to_payload(Relation(tenant_id="tenant-a"), "tenant-a")


@pytest.mark.asyncio
async def test_graph_read_filters_by_confidence_and_provenance() -> None:
    class Pool:
        async def acquire(self) -> Any:
            raise AssertionError("not used")

    provenance = TripleProvenance(
        source="doc-1",
        confidence=0.9,
        extraction_method="unit-test",
        document_id="doc-1",
        chunk_id="chunk-1",
    )
    store = SQLGraphStoreAdapter(Pool())
    kept = GraphEdge(
        edge_id="edge-a",
        tenant_id="tenant-a",
        source_id="a",
        target_id="b",
        relation_type="RELATED_TO",
        confidence=0.9,
        provenance=provenance,
    )
    dropped = GraphEdge(
        edge_id="edge-b",
        tenant_id="tenant-a",
        source_id="a",
        target_id="c",
        relation_type="RELATED_TO",
        confidence=0.2,
    )

    filtered = store.__class__.__dict__["__module__"]
    assert filtered == "triple_hybrid_rag.graph.backends"
    from triple_hybrid_rag.graph.backends import _filter_edges

    assert _filter_edges(
        [kept, dropped], filters={"min_confidence": 0.8, "require_provenance": True}
    ) == [kept]
    with pytest.raises(GraphBackendError, match="min_confidence"):
        _filter_edges([kept], filters={"min_confidence": 1.5})

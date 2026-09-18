import importlib.util
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from types import ModuleType

import pytest

from triple_hybrid_rag.citations import verify_answer_citations
from triple_hybrid_rag.contracts import (
    ArtifactKind,
    ChunkArtifact,
    ChunkFamily,
    Citation,
    DocumentReceipt,
    EmbeddingArtifact,
    EvidenceLink,
    PageArtifact,
    PageRange,
    QueryTrace,
    QueryTraceStep,
    SpanOffsets,
    TraceStepStatus,
)


def _load_provenance_module() -> ModuleType:
    module_path = (
        Path(__file__).resolve().parents[1] / "src" / "triple_hybrid_rag" / "provenance.py"
    )
    spec = importlib.util.spec_from_file_location("triple_hybrid_rag.provenance", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


provenance = _load_provenance_module()
AuditEvent = provenance.AuditEvent
CandidateFact = provenance.CandidateFact
ProvenanceRepository = provenance.ProvenanceRepository

CREATED_AT = datetime(2026, 4, 28, 18, 0, 0)


def _receipt() -> DocumentReceipt:
    return DocumentReceipt(
        document_id="doc-1",
        tenant_id="tenant-a",
        source_uri="file:///sources/policy.pdf",
        checksum="sha256:policy",
        mime_type="application/pdf",
        language="en",
        version="v1",
        status="completed",
        access_policy_id="policy-default",
        created_at=CREATED_AT,
    )


def _chunk() -> ChunkArtifact:
    return ChunkArtifact(
        chunk_id="chunk-1",
        document_id="doc-1",
        tenant_id="tenant-a",
        page_range=PageRange(page_start=7, page_end=7),
        heading_path=["Refunds", "Receipts"],
        family=ChunkFamily.CHILD,
        text="Refunds require an itemized receipt within 30 days.",
        span_offsets=SpanOffsets(page_start=7, page_end=7, char_start=120, char_end=169),
        token_count=9,
        content_hash="hash-chunk-1",
        parent_chunk_id="parent-1",
    )


def _evidence() -> EvidenceLink:
    return EvidenceLink(
        evidence_id="evidence-1",
        tenant_id="tenant-a",
        owner_type=ArtifactKind.RELATION,
        owner_id="fact-1",
        document_id="doc-1",
        chunk_id="chunk-1",
        span_offsets=SpanOffsets(page_start=7, page_end=7, char_start=120, char_end=169),
        weight=0.93,
        extractor_id="extractor-evidence-v1",
        model_id="fact-model-v1",
        provider="local-fake",
        provider_version="2026.04",
        citation_label="[P1]",
        created_at=CREATED_AT,
        metadata={"span_text": "itemized receipt within 30 days"},
    )


@pytest.mark.asyncio
async def test_exact_source_span_evidence_is_durable_and_queryable() -> None:
    repository = ProvenanceRepository()
    receipt = _receipt()
    chunk = _chunk()
    evidence = _evidence()
    page = PageArtifact(
        artifact_id="page-7",
        tenant_id="tenant-a",
        document_id="doc-1",
        page_number=7,
        parser="layout-parser-v1",
        ocr_engine="ocr-v1",
        layout_json={"blocks": [{"id": "b1"}]},
        ocr_confidence=0.98,
        bbox_map={"span-1": [10, 20, 100, 40]},
        created_at=CREATED_AT,
    )
    fact = CandidateFact(
        fact_id="fact-1",
        tenant_id="tenant-a",
        document_id="doc-1",
        owner_id="relation-1",
        fact_text="Refunds require itemized receipts within 30 days.",
        subject="refunds",
        predicate="require",
        object_value="itemized receipts within 30 days",
        confidence=0.91,
        extractor_id="extractor-evidence-v1",
        evidence_links=[evidence],
        created_at=CREATED_AT,
    )
    citation = Citation(
        citation_id="citation-1",
        tenant_id="tenant-a",
        label="[P1]",
        evidence_links=[evidence],
        document_id="doc-1",
        chunk_id="chunk-1",
        page_range=PageRange(page_start=7, page_end=7),
        quoted_text="itemized receipt within 30 days",
        title="Refund Policy",
        source_uri="file:///sources/policy.pdf",
        created_at=CREATED_AT,
    )
    trace = QueryTrace(
        trace_id="trace-1",
        tenant_id="tenant-a",
        query="What proof is required for a refund?",
        steps=[
            QueryTraceStep(
                step_id="retrieve-1",
                name="retrieve",
                status=TraceStepStatus.COMPLETED,
                outputs={"candidate_count": 1},
            )
        ],
        citations=[citation],
        created_at=CREATED_AT,
    )
    audit = AuditEvent(
        event_id="audit-1",
        tenant_id="tenant-a",
        actor="system:test",
        action="cite",
        resource_type=ArtifactKind.ANSWER,
        resource_id="answer-1",
        outcome="allow",
        created_at=CREATED_AT,
    )

    await repository.put_document_receipt(receipt)
    await repository.put_page_artifact(page)
    await repository.put_chunk_artifact(chunk)
    await repository.put_candidate_fact(fact)
    await repository.record_query_trace(trace)
    await repository.put_answer_citation(citation)
    await repository.put_audit_event(audit)

    stored_receipt = await repository.get_document_receipt("tenant-a", "doc-1")
    stored_page = await repository.get_page_artifact("tenant-a", "page-7")
    stored_chunk = await repository.get_chunk_artifact("tenant-a", "chunk-1")
    stored_fact = await repository.get_candidate_fact("tenant-a", "fact-1")
    stored_trace = await repository.get_query_trace("tenant-a", "trace-1")
    stored_citation = await repository.get_answer_citation("tenant-a", "citation-1")
    stored_audit = await repository.get_audit_event("tenant-a", "audit-1")
    owner_evidence = await repository.evidence_for_owner(
        tenant_id="tenant-a",
        owner_type=ArtifactKind.RELATION,
        owner_id="fact-1",
    )

    assert stored_receipt == receipt
    assert stored_page == page
    assert stored_chunk == chunk
    assert stored_fact == fact
    assert stored_trace == trace
    assert stored_citation == citation
    assert stored_audit == audit
    assert owner_evidence == [evidence]
    assert owner_evidence[0].tenant_id == "tenant-a"
    assert owner_evidence[0].document_id == "doc-1"
    assert owner_evidence[0].chunk_id == "chunk-1"
    assert owner_evidence[0].span_offsets.page_start == 7
    assert owner_evidence[0].span_offsets.char_start == 120
    assert owner_evidence[0].span_offsets.char_end == 169
    assert owner_evidence[0].extractor_id == "extractor-evidence-v1"
    assert owner_evidence[0].weight == pytest.approx(0.93)


@pytest.mark.asyncio
async def test_mixed_embedding_dimensions_coexist_and_mismatches_fail_before_scan() -> None:
    repository = ProvenanceRepository()
    small = EmbeddingArtifact(
        embedding_id="embedding-small",
        owner_type=ArtifactKind.CHUNK,
        owner_id="chunk-1",
        tenant_id="tenant-a",
        document_id="doc-1",
        chunk_id="chunk-1",
        model_id="local-small",
        dimensions=3,
        normalized=True,
        provider="fake",
        version="v1",
        created_at=CREATED_AT,
        vector=[1.0, 0.0, 0.0],
        metadata={"modality": "text"},
    )
    large = EmbeddingArtifact(
        embedding_id="embedding-large",
        owner_type=ArtifactKind.CHUNK,
        owner_id="chunk-1",
        tenant_id="tenant-a",
        document_id="doc-1",
        chunk_id="chunk-1",
        model_id="local-large",
        dimensions=5,
        normalized=True,
        provider="fake",
        version="v2",
        created_at=CREATED_AT,
        vector=[0.0, 1.0, 0.0, 0.0, 0.0],
        metadata={"modality": "text"},
    )

    await repository.upsert_embeddings([small, large])

    owner_embeddings = await repository.get_embeddings_for_owner(
        tenant_id="tenant-a",
        owner_type=ArtifactKind.CHUNK,
        owner_id="chunk-1",
    )
    small_matches = await repository.search_embeddings(
        [1.0, 0.0, 0.0],
        tenant_id="tenant-a",
        model_id="local-small",
        dimensions=3,
        top_k=5,
        provider="fake",
        model_revision="v1",
        modality="text",
    )
    large_matches = await repository.search_embeddings(
        [0.0, 1.0, 0.0, 0.0, 0.0],
        tenant_id="tenant-a",
        model_id="local-large",
        dimensions=5,
        top_k=5,
        provider="fake",
        model_revision="v2",
        modality="text",
    )
    scan_count_before_mismatch = repository.embedding_scan_count

    with pytest.raises(ValueError, match="embedding dimension mismatch"):
        await repository.search_embeddings(
            [1.0, 0.0, 0.0],
            tenant_id="tenant-a",
            model_id="local-large",
            dimensions=5,
            top_k=5,
            provider="fake",
            model_revision="v2",
            modality="text",
        )

    assert {embedding.embedding_id for embedding in owner_embeddings} == {
        "embedding-small",
        "embedding-large",
    }
    assert small_matches[0].embedding == small
    assert small_matches[0].score == pytest.approx(1.0)
    assert large_matches[0].embedding == large
    assert large_matches[0].score == pytest.approx(1.0)
    assert repository.embedding_scan_count == scan_count_before_mismatch


@pytest.mark.asyncio
async def test_embedding_search_requires_full_identity_and_excludes_adjacent_spaces() -> None:
    repository = ProvenanceRepository()
    base = EmbeddingArtifact(
        embedding_id="embedding-base",
        owner_type=ArtifactKind.CHUNK,
        owner_id="chunk-base",
        tenant_id="tenant-a",
        document_id="doc-base",
        chunk_id="chunk-base",
        model_id="shared-model",
        dimensions=3,
        normalized=True,
        provider="provider-a",
        version="rev-1",
        created_at=CREATED_AT,
        vector=[1.0, 0.0, 0.0],
        metadata={"modality": "text"},
    )
    changed_provider = replace(
        base,
        embedding_id="embedding-provider-b",
        owner_id="chunk-provider-b",
        chunk_id="chunk-provider-b",
        provider="provider-b",
        vector=[0.0, 1.0, 0.0],
    )
    changed_revision = replace(
        base,
        embedding_id="embedding-rev-2",
        owner_id="chunk-rev-2",
        chunk_id="chunk-rev-2",
        version="rev-2",
        vector=[0.0, 0.0, 1.0],
    )
    changed_modality = replace(
        base,
        embedding_id="embedding-image",
        owner_id="chunk-image",
        chunk_id="chunk-image",
        vector=[0.5, 0.5, 0.0],
        metadata={"modality": "image"},
    )

    await repository.upsert_embeddings([base, changed_provider, changed_revision, changed_modality])

    with pytest.raises(ValueError, match="provider, model_revision and modality"):
        await repository.search_embeddings(
            [1.0, 0.0, 0.0],
            tenant_id="tenant-a",
            model_id="shared-model",
            dimensions=3,
            top_k=10,
        )

    matches = await repository.search_embeddings(
        [1.0, 0.0, 0.0],
        tenant_id="tenant-a",
        model_id="shared-model",
        dimensions=3,
        top_k=10,
        provider="provider-a",
        model_revision="rev-1",
        modality="text",
    )

    assert [match.embedding.embedding_id for match in matches] == ["embedding-base"]


def test_uncited_answer_abstains() -> None:
    result = verify_answer_citations(
        "Refunds require an itemized receipt within 30 days.",
        [],
        evidence_map={},
        source_spans={},
        tenant_id="tenant-a",
    )

    assert result.status == "abstain"
    assert result.issues[0].code == "missing_factual_citation"

from __future__ import annotations

from datetime import datetime

import pytest

from triple_hybrid_rag.citations import format_citations
from triple_hybrid_rag.contracts import (
    ArtifactKind,
    Claim,
    ClaimReviewStatus,
    EvidenceLink,
    SpanOffsets,
)
from triple_hybrid_rag.provenance import (
    AsyncDBProvenanceRepository,
    CandidateFact,
    ProvenanceRepository,
)


class FakeClaimLinkConnection:
    def __init__(self) -> None:
        self.claim_rows: set[tuple[str, str]] = set()
        self.candidate_fact_rows: set[tuple[str, str]] = set()
        self.citation_rows: set[tuple[str, str]] = set()
        self.trace_rows: set[tuple[str, str]] = set()
        self.link_rows: dict[str, dict[str, object]] = {}

    async def fetchrow(self, sql: str, *args: object) -> dict[str, int] | None:
        tenant_id = str(args[0])
        row_id = str(args[1])
        normalized_sql = sql.lower()
        if "from rag_claims" in normalized_sql:
            return {"exists": 1} if (tenant_id, row_id) in self.claim_rows else None
        if "from rag_candidate_facts" in normalized_sql:
            return {"exists": 1} if (tenant_id, row_id) in self.candidate_fact_rows else None
        if "from rag_answer_citations" in normalized_sql:
            return {"exists": 1} if (tenant_id, row_id) in self.citation_rows else None
        if "from rag_query_traces" in normalized_sql:
            return {"exists": 1} if (tenant_id, row_id) in self.trace_rows else None
        return None

    async def execute(self, sql: str, *args: object) -> str:
        del sql
        link_id = str(args[0])
        self.link_rows[link_id] = {
            "tenant_id": args[1],
            "owner_type": args[2],
            "owner_id": args[3],
            "claim_id": args[4],
            "link_type": args[5],
            "weight": args[6],
        }
        return "INSERT 0 1"


def _claim(claim_id: str, tenant_id: str = "tenant-a", *, reference: str | None = None) -> Claim:
    return Claim(
        claim_id=claim_id,
        tenant_id=tenant_id,
        claim_text="Acme supports Project Atlas.",
        normalized_claim_text="acme supports project atlas.",
        source_document_id="00000000-0000-0000-0000-000000000101",
        source_chunk_id="00000000-0000-0000-0000-000000000201",
        source_span_id="span-1",
        evidence_ids=["ev-1"],
        source_checksum="checksum-1",
        extractor_id="entity-relation-extractor",
        extractor_version="candidate-fact-v1",
        compiler_model="gpt-5-nano",
        model_id="gpt-5-nano",
        provider="openai",
        provider_version="chat-completions",
        extraction_strategy="relation_extraction",
        confidence=0.91,
        review_status=ClaimReviewStatus.PENDING_REVIEW,
        supersedes_claim_id=reference,
        metadata={"source": "test"},
        created_at=datetime(2026, 5, 6, 12, 0, 0),
        updated_at=datetime(2026, 5, 6, 12, 0, 0),
    )


@pytest.mark.asyncio
async def test_repository_put_get_list_and_owner_links_are_tenant_scoped() -> None:
    repository = ProvenanceRepository()
    fact = CandidateFact(
        fact_id="candidate-1",
        tenant_id="tenant-a",
        document_id="00000000-0000-0000-0000-000000000101",
        owner_id="candidate-1",
        fact_text="Acme RELATED_TO Project Atlas",
        extractor_id="entity-relation-extractor",
        confidence=0.91,
    )
    claim = _claim("claim-1")

    await repository.put_candidate_fact(fact)
    await repository.put_claim(claim)
    first_link = await repository.link_claim_to_owner(
        tenant_id="tenant-a",
        claim_id="claim-1",
        owner_type="candidate_fact",
        owner_id="candidate-1",
    )
    second_link = await repository.link_claim_to_owner(
        tenant_id="tenant-a",
        claim_id="claim-1",
        owner_type="candidate_fact",
        owner_id="candidate-1",
    )

    assert first_link.link_id == second_link.link_id
    assert await repository.get_claim("tenant-a", "claim-1") == claim
    assert await repository.get_claim("tenant-b", "claim-1") is None
    assert await repository.list_claims("tenant-a") == [claim]
    assert await repository.list_claims("tenant-b") == []
    assert await repository.claims_for_owner(
        tenant_id="tenant-a", owner_type="candidate_fact", owner_id="candidate-1"
    ) == [claim]
    assert (
        await repository.claims_for_owner(
            tenant_id="tenant-b", owner_type="candidate_fact", owner_id="candidate-1"
        )
        == []
    )


@pytest.mark.asyncio
async def test_repository_rejects_cross_tenant_claim_references_and_owner_links() -> None:
    repository = ProvenanceRepository()
    await repository.put_claim(_claim("claim-a", tenant_id="tenant-a"))

    with pytest.raises(ValueError, match="same tenant"):
        await repository.put_claim(_claim("claim-b", tenant_id="tenant-b", reference="claim-a"))

    with pytest.raises(ValueError, match="same tenant"):
        await repository.link_claim_to_owner(
            tenant_id="tenant-b",
            claim_id="claim-a",
            owner_type="candidate_fact",
            owner_id="candidate-1",
        )


@pytest.mark.asyncio
async def test_async_repository_links_db_only_claim_and_candidate_owner() -> None:
    connection = FakeClaimLinkConnection()
    connection.claim_rows.add(("tenant-a", "claim-1"))
    connection.candidate_fact_rows.add(("tenant-a", "candidate-1"))
    repository = AsyncDBProvenanceRepository(connection)

    first_link = await repository.link_claim_to_owner(
        tenant_id="tenant-a",
        claim_id="claim-1",
        owner_type="candidate_fact",
        owner_id="candidate-1",
    )
    second_link = await repository.link_claim_to_owner(
        tenant_id="tenant-a",
        claim_id="claim-1",
        owner_type="candidate_fact",
        owner_id="candidate-1",
    )

    assert first_link.link_id == second_link.link_id
    assert first_link.link_id in connection.link_rows
    assert connection.link_rows[first_link.link_id]["tenant_id"] == "tenant-a"


@pytest.mark.asyncio
async def test_async_repository_rejects_missing_or_cross_tenant_db_owners() -> None:
    connection = FakeClaimLinkConnection()
    connection.claim_rows.add(("tenant-a", "claim-1"))
    connection.candidate_fact_rows.add(("tenant-b", "candidate-1"))
    connection.citation_rows.add(("tenant-b", "citation-1"))
    connection.trace_rows.add(("tenant-b", "trace-1"))
    repository = AsyncDBProvenanceRepository(connection)

    for owner_type, owner_id in (
        ("candidate_fact", "candidate-1"),
        ("citation", "citation-1"),
        ("trace", "trace-1"),
    ):
        with pytest.raises(ValueError, match="same tenant"):
            await repository.link_claim_to_owner(
                tenant_id="tenant-a",
                claim_id="claim-1",
                owner_type=owner_type,
                owner_id=owner_id,
            )

    assert connection.link_rows == {}


def test_answer_citations_surface_claim_ids_without_replacing_evidence_metadata() -> None:
    evidence = EvidenceLink(
        evidence_id="ev-1",
        tenant_id="tenant-a",
        owner_type=ArtifactKind.CHUNK,
        owner_id="chunk-1",
        document_id="00000000-0000-0000-0000-000000000101",
        chunk_id="00000000-0000-0000-0000-000000000201",
        span_offsets=SpanOffsets(page_start=1, page_end=1, char_start=0, char_end=32),
        weight=0.9,
        extractor_id="retrieval-service",
        model_id="retrieval-candidate",
        provider="lexical",
        provider_version="1",
        citation_label="[c1]",
        metadata={"claim_ids": ["claim-1"], "source_uri": "doc.md"},
    )

    citation = format_citations([evidence], tenant_id="tenant-a")[0]

    assert citation.metadata["claim_ids"] == ["claim-1"]
    assert citation.metadata["evidence_ids"] == ["ev-1"]
    assert citation.source_uri == "doc.md"

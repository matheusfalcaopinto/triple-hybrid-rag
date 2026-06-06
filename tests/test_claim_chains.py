"""Tests for claim chain keep-both dispute semantics."""

from __future__ import annotations

from datetime import datetime

import pytest

from triple_hybrid_rag.contracts import (
    Claim,
    ClaimLifecycleStatus,
    ClaimReviewStatus,
)
from triple_hybrid_rag.graph.claim_chains import (
    ClaimChainService,
    DisputedFact,
    DisputeResolution,
    InMemoryDisputeRegistry,
)
from triple_hybrid_rag.provenance import ProvenanceRepository

CREATED_AT = datetime(2026, 5, 7, 10, 0, 0)


def _claim(claim_id: str, *, tenant_id: str = "tenant-a") -> Claim:
    return Claim(
        claim_id=claim_id,
        tenant_id=tenant_id,
        claim_text=f"Claim text for {claim_id}.",
        normalized_claim_text=f"claim text for {claim_id}",
        source_document_id="00000000-0000-0000-0000-000000000001",
        source_chunk_id="00000000-0000-0000-0000-000000000002",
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
        metadata={"source": "chain-test"},
        created_at=CREATED_AT,
        updated_at=CREATED_AT,
    )


async def _seed_claims(repository: ProvenanceRepository, *claim_ids: str) -> None:
    for claim_id in claim_ids:
        await repository.put_claim(_claim(claim_id))


@pytest.mark.asyncio
async def test_both_preserved_conflicting_facts_with_disputed_marker() -> None:
    """When contradictory facts are found, both remain searchable with disputed=True."""
    provenance = ProvenanceRepository()
    service = ClaimChainService(provenance_repository=provenance)

    await _seed_claims(provenance, "claim-alpha", "claim-beta")

    resolution = await service.resolve_conflict(
        tenant_id="tenant-a",
        left_claim_id="claim-alpha",
        right_claim_id="claim-beta",
        reason="both sources have equal credibility but contradict each other",
    )

    # Both facts should be preserved and searchable
    disputed_facts = await service.get_disputed_facts("tenant-a")
    assert len(disputed_facts) == 2

    disputed_ids = {f.fact_id for f in disputed_facts}
    assert "claim-alpha" in disputed_ids
    assert "claim-beta" in disputed_ids

    # Both should have disputed=True and the dispute reason captured
    for fact in disputed_facts:
        assert fact.disputed is True
        assert (
            fact.dispute_reason
            == "both sources have equal credibility but contradict each other"
        )

    # Each fact should reference the other as conflicting
    alpha_fact = next(f for f in disputed_facts if f.fact_id == "claim-alpha")
    assert alpha_fact.conflicting_fact_id == "claim-beta"

    beta_fact = next(f for f in disputed_facts if f.fact_id == "claim-beta")
    assert beta_fact.conflicting_fact_id == "claim-alpha"

    # A contradicts chain should exist in the provenance repository
    chains = await provenance.list_claim_chains("tenant-a", link_type="contradicts")
    assert len(chains) == 1
    assert chains[0].status_effect is ClaimLifecycleStatus.DISPUTED
    assert chains[0].metadata.get("keep_both") is True

    # Both claims should still be retrievable from provenance (not discarded)
    alpha = await provenance.get_claim("tenant-a", "claim-alpha")
    beta = await provenance.get_claim("tenant-a", "claim-beta")
    assert alpha is not None
    assert beta is not None
    assert alpha.claim_text == "Claim text for claim-alpha."
    assert beta.claim_text == "Claim text for claim-beta."

    # DisputeResolution should confirm both_preserved
    assert resolution.resolution == "both_preserved"
    assert resolution.source_fact.fact_id == "claim-alpha"
    assert resolution.target_fact.fact_id == "claim-beta"


def test_disputed_fact_dataclass_defaults() -> None:
    """DisputedFact should default to disputed=True and capture dispute_reason."""
    fact = DisputedFact(
        fact_id="fact-1",
        tenant_id="tenant-a",
        claim_text="The sky is blue.",
        dispute_reason="conflicting evidence from sensor data",
    )
    assert fact.disputed is True
    assert fact.dispute_reason == "conflicting evidence from sensor data"
    assert fact.fact_id == "fact-1"
    assert fact.conflicting_fact_id is None


def test_dispute_resolution_both_preserved() -> None:
    """DisputeResolution should record both facts with both_preserved resolution."""
    left = DisputedFact(
        fact_id="fact-left",
        tenant_id="tenant-a",
        claim_text="Left claim.",
        dispute_reason="contradiction",
    )
    right = DisputedFact(
        fact_id="fact-right",
        tenant_id="tenant-a",
        claim_text="Right claim.",
        dispute_reason="contradiction",
    )
    resolution = DisputeResolution(
        source_fact=left,
        target_fact=right,
        dispute_id="dispute:tenant-a:fact-left:fact-right",
    )
    assert resolution.resolution == "both_preserved"
    assert resolution.source_fact.fact_id == "fact-left"
    assert resolution.target_fact.fact_id == "fact-right"


@pytest.mark.asyncio
async def test_inmemory_dispute_registry_round_trip() -> None:
    """InMemoryDisputeRegistry should store and retrieve disputed facts."""
    registry = InMemoryDisputeRegistry()

    fact = DisputedFact(
        fact_id="fact-1",
        tenant_id="tenant-a",
        claim_text="A disputed claim.",
        dispute_reason="reason",
    )
    stored = await registry.register_dispute(fact)
    assert stored == fact

    retrieved = await registry.get_disputed_fact("fact-1")
    assert retrieved is not None
    assert retrieved.fact_id == "fact-1"
    assert retrieved.disputed is True

    not_found = await registry.get_disputed_fact("fact-nonexistent")
    assert not_found is None


@pytest.mark.asyncio
async def test_inmemory_dispute_registry_list_tenant_scoped() -> None:
    """InMemoryDisputeRegistry.list_disputed should respect tenant boundaries."""
    registry = InMemoryDisputeRegistry()

    await registry.register_dispute(
        DisputedFact(fact_id="a1", tenant_id="tenant-a", claim_text="A1")
    )
    await registry.register_dispute(
        DisputedFact(fact_id="a2", tenant_id="tenant-a", claim_text="A2")
    )
    await registry.register_dispute(
        DisputedFact(fact_id="b1", tenant_id="tenant-b", claim_text="B1")
    )

    tenant_a_facts = await registry.list_disputed("tenant-a")
    assert len(tenant_a_facts) == 2
    assert all(f.tenant_id == "tenant-a" for f in tenant_a_facts)

    tenant_b_facts = await registry.list_disputed("tenant-b")
    assert len(tenant_b_facts) == 1
    assert tenant_b_facts[0].fact_id == "b1"


@pytest.mark.asyncio
async def test_mark_as_disputed_creates_chain_and_preserves_claim() -> None:
    """mark_as_disputed should create contradicts chain and keep claim searchable."""
    provenance = ProvenanceRepository()
    service = ClaimChainService(provenance_repository=provenance)

    await _seed_claims(provenance, "claim-a", "claim-b")

    disputed = await service.mark_as_disputed(
        tenant_id="tenant-a",
        claim_id="claim-a",
        reason="found contradictory evidence",
        conflicting_claim_id="claim-b",
    )

    assert disputed.disputed is True
    assert disputed.dispute_reason == "found contradictory evidence"
    assert disputed.conflicting_fact_id == "claim-b"

    # Claim still exists in provenance
    claim = await provenance.get_claim("tenant-a", "claim-a")
    assert claim is not None
    assert claim.claim_text == "Claim text for claim-a."

    # contradicts chain was created
    chains = await provenance.list_claim_chains("tenant-a", link_type="contradicts")
    assert len(chains) == 1


@pytest.mark.asyncio
async def test_mark_as_disputed_raises_for_missing_claim() -> None:
    """mark_as_disputed should raise ValueError for nonexistent claims."""
    service = ClaimChainService()

    with pytest.raises(ValueError, match="not found"):
        await service.mark_as_disputed(
            tenant_id="tenant-a",
            claim_id="claim-nonexistent",
            reason="reason",
        )


@pytest.mark.asyncio
async def test_is_disputed_returns_true_for_marked_claims() -> None:
    """is_disputed should return True only for claims that were marked."""
    provenance = ProvenanceRepository()
    service = ClaimChainService(provenance_repository=provenance)

    await _seed_claims(provenance, "claim-a", "claim-b")

    assert await service.is_disputed("claim-a") is False
    assert await service.is_disputed("claim-b") is False

    await service.mark_as_disputed(
        tenant_id="tenant-a",
        claim_id="claim-a",
        reason="disputed",
    )

    assert await service.is_disputed("claim-a") is True
    assert await service.is_disputed("claim-b") is False

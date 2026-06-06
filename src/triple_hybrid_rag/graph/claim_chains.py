"""Claim chain service with keep-both dispute semantics.

When contradictory facts are found, this service preserves BOTH conflicting facts
with a "disputed" marker rather than picking one. This enables downstream systems
to see all perspectives and make context-aware decisions.

Features:
  - DisputedFact record with dispute reason and source tracking
  - ClaimChainService for marking claims as disputed while keeping both sides
  - InMemoryDisputeRegistry for light-weight dispute tracking
  - Integration with ProvenanceRepository contradicts chains
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from triple_hybrid_rag.provenance import ProvenanceRepository

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DisputedFact:
    """A fact preserved with a dispute marker rather than discarded.

    When contradiction is detected, both conflicting facts are preserved as
    DisputedFact instances so downstream consumers can see all perspectives.

    Args:
        fact_id: Stable identifier for the disputed fact (maps to claim_id).
        tenant_id: Tenant that owns the fact.
        claim_text: The original claim text.
        disputed: Always True for disputed facts (default True).
        dispute_reason: Human-readable explanation for the dispute.
        disputed_at: Timestamp when the dispute was registered.
        conflicting_fact_id: Optional ID of the contradictory fact.
        metadata: Additional metadata carried with the dispute.
    """

    fact_id: str
    tenant_id: str
    claim_text: str
    disputed: bool = True
    dispute_reason: str | None = None
    disputed_at: datetime = field(default_factory=datetime.utcnow)
    conflicting_fact_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DisputeResolution:
    """Outcome of resolving a contradiction with keep-both semantics.

    Args:
        source_fact: First fact in the dispute (preserved with disputed marker).
        target_fact: Second fact in the dispute (preserved with disputed marker).
        dispute_id: Stable identifier for this dispute pair.
        resolution: Always 'both_preserved' for keep-both semantics.
    """

    source_fact: DisputedFact
    target_fact: DisputedFact
    dispute_id: str
    resolution: str = "both_preserved"


class InMemoryDisputeRegistry:
    """Light-weight in-memory registry for tracking disputed facts.

    Stores DisputedFact records so they remain searchable even after
    a contradiction has been detected. Designed for testing and single-node
    deployments; production systems should use a durable store.
    """

    def __init__(self) -> None:
        self._disputed_facts: dict[str, DisputedFact] = {}

    async def register_dispute(self, fact: DisputedFact) -> DisputedFact:
        """Register a fact as disputed and return it."""
        self._disputed_facts[fact.fact_id] = fact
        return fact

    async def get_disputed_fact(self, fact_id: str) -> DisputedFact | None:
        """Return a disputed fact by id, or None if not disputed."""
        return self._disputed_facts.get(fact_id)

    async def list_disputed(self, tenant_id: str) -> list[DisputedFact]:
        """Return all disputed facts for a tenant."""
        return [
            fact
            for fact in self._disputed_facts.values()
            if fact.tenant_id == tenant_id
        ]

    async def remove_resolved(self, fact_id: str) -> bool:
        """Remove a disputed fact once the underlying conflict is resolved."""
        return self._disputed_facts.pop(fact_id, None) is not None


class ClaimChainService:
    """High-level claim chain service with keep-both dispute semantics.

    Integrates with ProvenanceRepository for durable chain storage while
    implementing the "keep-both" policy: when contradictory facts are found,
    both are preserved with a disputed marker instead of discarding either.

    Args:
        provenance_repository: Repository for durable claim and chain storage.
            Defaults to a fresh in-memory ProvenanceRepository.
        dispute_registry: Registry for tracking disputed facts in memory.
            Defaults to a fresh InMemoryDisputeRegistry.
    """

    def __init__(
        self,
        provenance_repository: ProvenanceRepository | None = None,
        dispute_registry: InMemoryDisputeRegistry | None = None,
    ) -> None:
        self._provenance = provenance_repository or ProvenanceRepository()
        self._registry = dispute_registry or InMemoryDisputeRegistry()

    async def mark_as_disputed(
        self,
        tenant_id: str,
        claim_id: str,
        reason: str,
        *,
        conflicting_claim_id: str | None = None,
        source_event_id: str | None = None,
    ) -> DisputedFact:
        """Mark a claim as disputed while keeping it searchable.

        Both the source claim and the conflicting claim remain available.
        A contradicts chain link is created in the provenance repository to
        record the dispute durably.

        Args:
            tenant_id: Tenant that owns the claims.
            claim_id: The claim being marked as disputed.
            reason: Human-readable explanation for the dispute.
            conflicting_claim_id: Optional ID of the contradictory claim
                to record in the chain link.
            source_event_id: Optional source event for idempotency.
                Auto-generated if not provided.

        Returns:
            A DisputedFact record preserving the claim with dispute metadata.

        Raises:
            ValueError: If the claim does not exist in the tenant.
        """
        claim = await self._provenance.get_claim(tenant_id, claim_id)
        if claim is None:
            raise ValueError(f"Claim {claim_id} not found for tenant {tenant_id}")

        event_id = source_event_id or (
            f"dispute:{tenant_id}:{claim_id}:{datetime.utcnow().isoformat()}"
        )

        disputed_fact = DisputedFact(
            fact_id=claim_id,
            tenant_id=tenant_id,
            claim_text=claim.claim_text,
            disputed=True,
            dispute_reason=reason,
            disputed_at=datetime.utcnow(),
            conflicting_fact_id=conflicting_claim_id,
            metadata={"source_event_id": event_id},
        )

        await self._registry.register_dispute(disputed_fact)

        # Record a contradicts chain in the provenance repository for durability
        if conflicting_claim_id is not None:
            try:
                left, right = sorted([claim_id, conflicting_claim_id])
                await self._provenance.create_audited_claim_chain(
                    tenant_id=tenant_id,
                    source_claim_id=left,
                    target_claim_id=right,
                    link_type="contradicts",
                    source_type="promotion_conflict",
                    source_event_id=event_id,
                    reason=reason,
                    metadata={
                        "dispute_reason": reason,
                        "keep_both": True,
                    },
                )
            except Exception as exc:
                logger.warning(
                    "Failed to create contradicts chain for %s/%s: %s",
                    tenant_id,
                    claim_id,
                    exc,
                )

        logger.info(
            "Marked claim %s as disputed in tenant %s: %s",
            claim_id,
            tenant_id,
            reason,
        )
        return disputed_fact

    async def resolve_conflict(
        self,
        tenant_id: str,
        left_claim_id: str,
        right_claim_id: str,
        reason: str,
        *,
        source_event_id: str | None = None,
    ) -> DisputeResolution:
        """Resolve a contradiction by marking BOTH facts as disputed.

        Instead of picking one winner, both conflicting facts are preserved
        with the disputed marker. This implements the "keep-both" semantics
        required by the dispute resolution policy.

        Args:
            tenant_id: Tenant that owns both claims.
            left_claim_id: First conflicting claim.
            right_claim_id: Second conflicting claim.
            reason: Reason for the dispute.
            source_event_id: Optional source event for idempotency.

        Returns:
            DisputeResolution with both facts preserved as disputed.
        """
        event_id = source_event_id or (
            f"conflict-resolution:{tenant_id}:{left_claim_id}:{right_claim_id}:"
            f"{datetime.utcnow().isoformat()}"
        )

        left_disputed = await self.mark_as_disputed(
            tenant_id=tenant_id,
            claim_id=left_claim_id,
            reason=reason,
            conflicting_claim_id=right_claim_id,
            source_event_id=f"{event_id}:left",
        )

        right_disputed = await self.mark_as_disputed(
            tenant_id=tenant_id,
            claim_id=right_claim_id,
            reason=reason,
            conflicting_claim_id=left_claim_id,
            source_event_id=f"{event_id}:right",
        )

        dispute_id = f"dispute:{tenant_id}:{left_claim_id}:{right_claim_id}"

        return DisputeResolution(
            source_fact=left_disputed,
            target_fact=right_disputed,
            dispute_id=dispute_id,
            resolution="both_preserved",
        )

    async def get_disputed_facts(self, tenant_id: str) -> list[DisputedFact]:
        """Return all disputed facts for a tenant."""
        return await self._registry.list_disputed(tenant_id)

    async def is_disputed(self, claim_id: str) -> bool:
        """Check whether a claim is currently marked as disputed.

        Args:
            claim_id: The claim identifier to check.

        Returns:
            True if the claim has been marked as disputed.
        """
        fact = await self._registry.get_disputed_fact(claim_id)
        return fact is not None and fact.disputed


__all__ = [
    "ClaimChainService",
    "DisputedFact",
    "DisputeResolution",
    "InMemoryDisputeRegistry",
]

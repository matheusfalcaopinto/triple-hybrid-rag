"""Candidate fact lifecycle and policy-gated graph promotion.

LLM extraction writes candidate facts first. Canonical graph edges are created
only after evidence, corroboration, and conflict checks pass.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Literal, Protocol, TypeGuard, runtime_checkable
from uuid import NAMESPACE_URL, uuid5

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.contracts import EvidenceLink
from triple_hybrid_rag.provenance import ProvenanceRepository
from triple_hybrid_rag.types import TripleProvenance


class CandidateFactStatus(str, Enum):
    """Lifecycle states for extracted facts before and after promotion."""

    PENDING = "candidate_pending"
    REVIEW_REQUIRED = "review_required"
    APPROVED = "approved"
    REJECTED = "rejected"
    CONFLICT_DETECTED = "conflict_detected"
    PROMOTED = "promoted"
    SUPERSEDED = "superseded"
    INVALIDATED = "invalidated"
    DELETED = "deleted"


_TERMINAL_NON_PROMOTABLE_STATUSES = frozenset(
    {
        CandidateFactStatus.REJECTED,
        CandidateFactStatus.SUPERSEDED,
        CandidateFactStatus.INVALIDATED,
        CandidateFactStatus.DELETED,
    }
)


@dataclass(frozen=True)
class PromotionPolicy:
    """Evidence policy required before a candidate can become canonical."""

    name: Literal["corroborated_v1", "manual_single_source_v1"] = "corroborated_v1"
    min_confidence: float = 0.6
    hitl_auto_routing_enabled: bool = True
    hitl_auto_approve_threshold: float = 0.85
    hitl_auto_reject_threshold: float = 0.30
    min_independent_evidence: int = 2
    requires_human_review_for_valid_candidate: bool = False
    requires_manual_review_for_promotion: bool = False
    high_impact_predicates: frozenset[str] = frozenset(
        {"WORKS_FOR", "OWNED_BY", "CREATED_BY", "DEPENDS_ON"}
    )
    conflict_sensitive_predicates: frozenset[str] = frozenset(
        {"WORKS_FOR", "LOCATED_IN", "PART_OF", "OWNED_BY", "CREATED_BY", "DEPENDS_ON"}
    )


@dataclass
class CandidateFactRecord:
    """Extractor-produced fact candidate with provenance and review state."""

    fact_id: str
    tenant_id: str
    document_id: str
    chunk_id: str
    subject: str
    predicate: str
    object_value: str
    confidence: float
    evidence_links: list[EvidenceLink]
    extractor_id: str
    extractor_version: str
    model_id: str
    provider: str
    provider_version: str
    occurrence_id: str | None = None
    status: CandidateFactStatus = CandidateFactStatus.PENDING
    promoted_relation_id: str | None = None
    review_required: bool = False
    created_at: datetime = field(default_factory=datetime.utcnow)
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def canonical_subject(self) -> str:
        """Return the canonicalized subject endpoint."""

        return canonicalize_fact_term(self.subject)

    @property
    def canonical_predicate(self) -> str:
        """Return the canonical predicate."""

        return canonicalize_predicate(self.predicate)

    @property
    def canonical_object(self) -> str:
        """Return the canonicalized object endpoint."""

        return canonicalize_fact_term(self.object_value)

    @property
    def signature(self) -> tuple[str, str, str, str]:
        """Return the dedupe signature for canonical graph relations."""

        return (
            self.tenant_id,
            self.canonical_subject,
            self.canonical_predicate,
            self.canonical_object,
        )

    @property
    def evidence_refs(self) -> list[str]:
        """Return stable evidence ids carried by this candidate."""

        return [evidence.evidence_id for evidence in self.evidence_links]

    @property
    def independent_evidence_count(self) -> int:
        """Return the number of distinct source documents backing the fact."""

        return len({_evidence_source_key(evidence) for evidence in self.evidence_links})


@dataclass
class CanonicalGraphFact:
    """Promoted graph fact that can be materialized as a canonical relation."""

    relation_id: str
    tenant_id: str
    subject: str
    predicate: str
    object_value: str
    confidence: float
    evidence_links: list[EvidenceLink]
    candidate_fact_ids: list[str]
    valid_from: datetime = field(default_factory=datetime.utcnow)
    status: str = "canonical"
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def signature(self) -> tuple[str, str, str, str]:
        """Return the canonical dedupe signature."""

        return (
            self.tenant_id,
            canonicalize_fact_term(self.subject),
            canonicalize_predicate(self.predicate),
            canonicalize_fact_term(self.object_value),
        )

    @property
    def evidence_refs(self) -> list[str]:
        """Return stable evidence ids carried into the canonical edge."""

        return [evidence.evidence_id for evidence in self.evidence_links]


@dataclass(frozen=True)
class PromotionResult:
    """Outcome of evaluating a candidate fact for graph promotion."""

    candidate: CandidateFactRecord
    promoted_fact: CanonicalGraphFact | None
    status: CandidateFactStatus
    reason: str

    @property
    def promoted(self) -> bool:
        """Return whether a canonical relation is available."""

        return self.promoted_fact is not None


@dataclass(frozen=True)
class ReviewAuditRecord:
    """Append-only record of automatic or manual review routing decisions."""

    tenant_id: str
    fact_id: str
    action: str
    from_status: CandidateFactStatus
    to_status: CandidateFactStatus
    actor: str
    reason: str
    explanation: str
    created_at: datetime = field(default_factory=datetime.utcnow)
    metadata: dict[str, object] = field(default_factory=dict)


class ManualReviewFingerprintConflictError(ValueError):
    """Raised when a review decision targets stale candidate evidence."""


class GraphFactStore(Protocol):
    """Persistence contract used by graph fact promotion service."""

    async def put_candidate(self, candidate: CandidateFactRecord) -> CandidateFactRecord: ...

    async def save_candidate(self, candidate: CandidateFactRecord) -> CandidateFactRecord: ...

    async def get_candidate(self, fact_id: str) -> CandidateFactRecord | None: ...

    async def review_queue(self, tenant_id: str) -> list[CandidateFactRecord]: ...

    async def append_review_audit(self, event: ReviewAuditRecord) -> ReviewAuditRecord: ...

    async def audit_events_for_candidate(
        self, *, tenant_id: str, fact_id: str
    ) -> list[ReviewAuditRecord]: ...

    async def candidates_for_signature(
        self, signature: tuple[str, str, str, str]
    ) -> list[CandidateFactRecord]: ...

    async def existing_canonical_for_signature(
        self, signature: tuple[str, str, str, str]
    ) -> CanonicalGraphFact | None: ...

    async def get_canonical_fact(self, relation_id: str) -> CanonicalGraphFact | None: ...

    async def conflicting_canonical_fact(
        self, candidate: CandidateFactRecord, policy: PromotionPolicy
    ) -> CanonicalGraphFact | None: ...

    async def upsert_canonical(self, fact: CanonicalGraphFact) -> CanonicalGraphFact: ...

    async def invalidate_canonical_fact(self, relation_id: str, *, reason: str) -> bool: ...

    async def delete_canonical_fact(self, relation_id: str, *, reason: str) -> bool: ...


@runtime_checkable
class TransactionalGraphFactStore(GraphFactStore, Protocol):
    """Optional store contract for serialized, transaction-bound promotion writes."""

    def transaction(
        self, tenant_id: str
    ) -> AbstractAsyncContextManager[TransactionalGraphFactStore]: ...

    async def acquire_promotion_lock(self, signature: tuple[str, str, str, str]) -> None: ...


class InMemoryGraphFactStore:
    """No-network candidate/canonical graph fact store for tests and local adapters."""

    def __init__(self) -> None:
        self.candidates: dict[str, CandidateFactRecord] = {}
        self.candidates_by_signature: dict[tuple[str, str, str, str], list[str]] = {}
        self.canonical_facts: dict[str, CanonicalGraphFact] = {}
        self.canonical_by_signature: dict[tuple[str, str, str, str], str] = {}
        self.review_audit_events: list[ReviewAuditRecord] = []

    async def put_candidate(self, candidate: CandidateFactRecord) -> CandidateFactRecord:
        """Store or merge a candidate fact without creating a canonical relation."""

        existing = self.candidates.get(candidate.fact_id)
        if existing is not None:
            existing.evidence_links = _merge_evidence(
                existing.evidence_links, candidate.evidence_links
            )
            existing.confidence = max(existing.confidence, candidate.confidence)
            return existing

        self.candidates[candidate.fact_id] = candidate
        self.candidates_by_signature.setdefault(candidate.signature, []).append(candidate.fact_id)
        return candidate

    async def save_candidate(self, candidate: CandidateFactRecord) -> CandidateFactRecord:
        """Persist mutations made to an existing candidate lifecycle record."""

        self.candidates[candidate.fact_id] = candidate
        self.candidates_by_signature.setdefault(candidate.signature, [])
        if candidate.fact_id not in self.candidates_by_signature[candidate.signature]:
            self.candidates_by_signature[candidate.signature].append(candidate.fact_id)
        return candidate

    async def get_candidate(self, fact_id: str) -> CandidateFactRecord | None:
        """Return a candidate by id."""

        return self.candidates.get(fact_id)

    async def review_queue(self, tenant_id: str) -> list[CandidateFactRecord]:
        """Return tenant-scoped candidates waiting for human review."""

        return [
            candidate
            for candidate in self.candidates.values()
            if candidate.tenant_id == tenant_id
            and candidate.status == CandidateFactStatus.REVIEW_REQUIRED
            and candidate.review_required
        ]

    async def append_review_audit(self, event: ReviewAuditRecord) -> ReviewAuditRecord:
        """Append a tenant-scoped review audit record."""

        self.review_audit_events.append(event)
        return event

    async def audit_events_for_candidate(
        self, *, tenant_id: str, fact_id: str
    ) -> list[ReviewAuditRecord]:
        """Return audit records for a candidate without crossing tenants."""

        return [
            event
            for event in self.review_audit_events
            if event.tenant_id == tenant_id and event.fact_id == fact_id
        ]

    async def candidates_for_signature(
        self, signature: tuple[str, str, str, str]
    ) -> list[CandidateFactRecord]:
        """Return all candidates sharing one canonical fact signature."""

        return [
            self.candidates[fact_id] for fact_id in self.candidates_by_signature.get(signature, [])
        ]

    async def existing_canonical_for_signature(
        self, signature: tuple[str, str, str, str]
    ) -> CanonicalGraphFact | None:
        """Return an existing canonical fact with the same signature."""

        relation_id = self.canonical_by_signature.get(signature)
        return self.canonical_facts.get(relation_id) if relation_id else None

    async def get_canonical_fact(self, relation_id: str) -> CanonicalGraphFact | None:
        """Return a canonical fact by relation id."""

        return self.canonical_facts.get(relation_id)

    async def conflicting_canonical_fact(
        self, candidate: CandidateFactRecord, policy: PromotionPolicy
    ) -> CanonicalGraphFact | None:
        """Return a canonical fact contradicted by the candidate, if any."""

        if candidate.canonical_predicate not in policy.conflict_sensitive_predicates:
            return None
        for canonical_fact in self.canonical_facts.values():
            if canonical_fact.status != "canonical":
                continue
            tenant_id, subject, predicate, object_value = canonical_fact.signature
            if (
                tenant_id == candidate.tenant_id
                and subject == candidate.canonical_subject
                and predicate == candidate.canonical_predicate
                and object_value != candidate.canonical_object
            ):
                return canonical_fact
        return None

    async def upsert_canonical(self, fact: CanonicalGraphFact) -> CanonicalGraphFact:
        """Store or merge a canonical fact by its dedupe signature."""

        existing_relation_id = self.canonical_by_signature.get(fact.signature)
        if existing_relation_id is not None:
            existing = self.canonical_facts[existing_relation_id]
            existing.evidence_links = _merge_evidence(existing.evidence_links, fact.evidence_links)
            existing.candidate_fact_ids = _merge_strings(
                existing.candidate_fact_ids, fact.candidate_fact_ids
            )
            existing.metadata = _merge_canonical_metadata(existing.metadata, fact.metadata)
            existing.confidence = max(existing.confidence, fact.confidence)
            return existing
        self.canonical_facts[fact.relation_id] = fact
        self.canonical_by_signature[fact.signature] = fact.relation_id
        return fact

    async def invalidate_canonical_fact(self, relation_id: str, *, reason: str) -> bool:
        """Invalidate a promoted fact and propagate state to source candidates."""

        canonical_fact = self.canonical_facts.get(relation_id)
        if canonical_fact is None:
            return False
        canonical_fact.status = "invalidated"
        canonical_fact.metadata["invalidation_reason"] = reason
        for candidate_id in canonical_fact.candidate_fact_ids:
            candidate = self.candidates.get(candidate_id)
            if candidate is not None:
                candidate.status = CandidateFactStatus.INVALIDATED
        return True

    async def delete_canonical_fact(self, relation_id: str, *, reason: str) -> bool:
        """Soft-delete a promoted fact and propagate state to source candidates."""

        canonical_fact = self.canonical_facts.get(relation_id)
        if canonical_fact is None:
            return False
        canonical_fact.status = "deleted"
        canonical_fact.metadata["deletion_reason"] = reason
        for candidate_id in canonical_fact.candidate_fact_ids:
            candidate = self.candidates.get(candidate_id)
            if candidate is not None:
                candidate.status = CandidateFactStatus.DELETED
        return True


class GraphFactPromotionService:
    """Submit candidates and promote them only when policy checks pass."""

    def __init__(
        self,
        store: GraphFactStore | None = None,
        policy: PromotionPolicy | None = None,
        config: RAGConfig | None = None,
        provenance_repository: ProvenanceRepository | None = None,
    ) -> None:
        self.store: GraphFactStore = store or InMemoryGraphFactStore()
        self.policy: PromotionPolicy = policy or _policy_from_config(config)
        self.provenance_repository: ProvenanceRepository | None = provenance_repository

    async def submit_candidate(self, candidate: CandidateFactRecord) -> CandidateFactRecord:
        """Persist a candidate in pending/review state without canonical graph writes."""

        candidate.status = CandidateFactStatus.PENDING
        candidate.review_required = False
        return await self.store.put_candidate(candidate)

    async def route_candidate(
        self,
        candidate: CandidateFactRecord,
        *,
        actor: str = "hitl-auto-router",
    ) -> PromotionResult:
        """Route a candidate through double-threshold human-in-the-loop policy."""

        stored = await self.store.put_candidate(candidate)
        if not self.policy.hitl_auto_routing_enabled:
            stored.status = CandidateFactStatus.PENDING
            stored.review_required = False
            stored = await self.store.save_candidate(stored)
            return PromotionResult(stored, None, stored.status, "hitl_auto_routing_disabled")

        from_status = stored.status
        confidence = max(0.0, min(1.0, float(stored.confidence)))
        if (
            self.policy.requires_human_review_for_valid_candidate
            and confidence >= self.policy.min_confidence
        ):
            to_status = CandidateFactStatus.REVIEW_REQUIRED
            reason = "queued_for_human_review"
            explanation = "promotion_policy_requires_human_review"
            review_required = True
        elif confidence > self.policy.hitl_auto_approve_threshold:
            to_status = CandidateFactStatus.APPROVED
            reason = "auto_approved_high_confidence"
            explanation = "confidence_above_auto_approve_threshold"
            review_required = False
        elif confidence < self.policy.hitl_auto_reject_threshold:
            to_status = CandidateFactStatus.REJECTED
            reason = "auto_rejected_low_confidence"
            explanation = "confidence_below_auto_reject_threshold"
            review_required = False
        else:
            to_status = CandidateFactStatus.REVIEW_REQUIRED
            reason = "queued_for_human_review"
            explanation = "confidence_between_review_thresholds"
            review_required = True

        stored.status = to_status
        stored.review_required = review_required
        self._apply_review_routing_metadata(
            stored,
            route=reason,
            explanation=explanation,
            actor=actor,
            from_status=from_status,
            to_status=to_status,
        )
        if to_status == CandidateFactStatus.REJECTED:
            stored.metadata["rejection_explanation"] = explanation
        stored = await self.store.save_candidate(stored)
        await self._append_review_audit(
            stored,
            action=f"candidate_fact.{reason}",
            from_status=from_status,
            to_status=to_status,
            actor=actor,
            reason=reason,
            explanation=explanation,
        )
        return PromotionResult(stored, None, to_status, reason)

    async def review_queue(self, tenant_id: str) -> list[CandidateFactRecord]:
        """Return tenant-scoped facts that require human decisions."""

        return await self.store.review_queue(tenant_id)

    async def decide_review(
        self,
        fact_id: str,
        *,
        tenant_id: str,
        decision: Literal["approve", "reject"],
        actor: str,
        reason: str,
        expected_fingerprint: str | None = None,
    ) -> PromotionResult:
        """Apply a tenant-scoped human review decision and append audit metadata."""

        candidate = await self.store.get_candidate(fact_id)
        if candidate is None or candidate.tenant_id != tenant_id:
            raise ValueError(f"candidate fact not found for tenant: {fact_id}")
        if candidate.status != CandidateFactStatus.REVIEW_REQUIRED:
            raise ValueError(f"candidate fact is not awaiting review: {fact_id}")
        current_fingerprint = candidate_evidence_fingerprint(candidate)
        if expected_fingerprint is not None and expected_fingerprint != current_fingerprint:
            raise ManualReviewFingerprintConflictError("manual_review_fingerprint_stale")
        from_status = candidate.status
        to_status = (
            CandidateFactStatus.APPROVED if decision == "approve" else CandidateFactStatus.REJECTED
        )
        candidate.status = to_status
        candidate.review_required = False
        explanation = f"human_review_{decision}"
        self._append_review_decision_metadata(
            candidate,
            decision=decision,
            actor=actor,
            reason=reason,
            from_status=from_status,
            to_status=to_status,
            evidence_fingerprint=current_fingerprint,
        )
        if to_status == CandidateFactStatus.REJECTED:
            candidate.metadata["rejection_explanation"] = explanation
        candidate = await self.store.save_candidate(candidate)
        await self._append_review_audit(
            candidate,
            action=f"candidate_fact.human_{decision}",
            from_status=from_status,
            to_status=to_status,
            actor=actor,
            reason=reason,
            explanation=explanation,
            metadata=self._review_decision_audit_metadata(
                candidate, evidence_fingerprint=current_fingerprint
            ),
        )
        return PromotionResult(candidate, None, to_status, explanation)

    async def promote_candidate(
        self,
        fact_id: str,
        *,
        manual_review_approved: bool = False,
        _serialized: bool = False,
    ) -> PromotionResult:
        """Promote one candidate if evidence, corroboration, and conflict checks pass."""

        candidate = await self.store.get_candidate(fact_id)
        if candidate is None:
            raise ValueError(f"candidate fact not found: {fact_id}")

        if not _serialized and _supports_serialized_promotion(self.store):
            async with self.store.transaction(candidate.tenant_id) as tx_store:
                await tx_store.acquire_promotion_lock(candidate.signature)
                return await type(self)(
                    store=tx_store,
                    policy=self.policy,
                    provenance_repository=self.provenance_repository,
                ).promote_candidate(
                    fact_id,
                    manual_review_approved=manual_review_approved,
                    _serialized=True,
                )

        if candidate.status == CandidateFactStatus.PROMOTED and candidate.promoted_relation_id:
            promoted = await self.store.get_canonical_fact(candidate.promoted_relation_id)
            if promoted is not None:
                return PromotionResult(
                    candidate, promoted, CandidateFactStatus.PROMOTED, "already_promoted"
                )

        candidates = await self.store.candidates_for_signature(candidate.signature)
        from_status_by_fact_id = {current.fact_id: current.status for current in candidates}
        eligible_candidates = self._promotion_candidates(candidate, candidates)
        evidence_links = _merge_evidence(
            [], [evidence for current in eligible_candidates for evidence in current.evidence_links]
        )
        independent_evidence = len({_evidence_source_key(evidence) for evidence in evidence_links})

        if not evidence_links:
            candidate.status = CandidateFactStatus.REVIEW_REQUIRED
            candidate.review_required = True
            candidate = await self.store.save_candidate(candidate)
            return PromotionResult(candidate, None, candidate.status, "missing_evidence")
        provenance = _canonical_provenance(candidate, evidence_links)
        if candidate.confidence < self.policy.min_confidence:
            candidate.status = CandidateFactStatus.REVIEW_REQUIRED
            candidate.review_required = True
            candidate = await self.store.save_candidate(candidate)
            return PromotionResult(candidate, None, candidate.status, "confidence_below_threshold")
        manual_review_state = await self._manual_review_state(candidate, candidate.evidence_links)
        if independent_evidence < self.policy.min_independent_evidence:
            candidate.status = CandidateFactStatus.PENDING
            candidate.review_required = False
            candidate = await self.store.save_candidate(candidate)
            return PromotionResult(candidate, None, candidate.status, "needs_corroboration")
        if self.policy.requires_manual_review_for_promotion:
            if manual_review_state == "missing":
                candidate.status = CandidateFactStatus.REVIEW_REQUIRED
                candidate.review_required = True
                candidate = await self.store.save_candidate(candidate)
                return PromotionResult(candidate, None, candidate.status, "manual_review_required")
            if manual_review_state == "stale":
                candidate.status = CandidateFactStatus.REVIEW_REQUIRED
                candidate.review_required = True
                candidate.metadata["review_conflict"] = "manual_review_fingerprint_stale"
                candidate = await self.store.save_candidate(candidate)
                return PromotionResult(
                    candidate, None, candidate.status, "manual_review_fingerprint_stale"
                )
        if (
            candidate.canonical_predicate in self.policy.high_impact_predicates
            and not manual_review_approved
        ):
            candidate.status = CandidateFactStatus.REVIEW_REQUIRED
            candidate.review_required = True
            candidate = await self.store.save_candidate(candidate)
            return PromotionResult(candidate, None, candidate.status, "manual_review_required")

        conflict = await self.store.conflicting_canonical_fact(candidate, self.policy)
        if conflict is not None:
            candidate.status = CandidateFactStatus.CONFLICT_DETECTED
            candidate.review_required = True
            candidate.metadata["conflicting_relation_id"] = conflict.relation_id
            candidate.metadata["keep_both"] = True
            candidate = await self.store.save_candidate(candidate)
            await self._append_review_audit(
                candidate,
                action="candidate_fact.conflict_detected",
                from_status=from_status_by_fact_id.get(
                    candidate.fact_id, CandidateFactStatus.PENDING
                ),
                to_status=CandidateFactStatus.CONFLICT_DETECTED,
                actor="graph-fact-promotion",
                reason="conflict_detected",
                explanation="canonical_fact_with_different_object_exists",
            )
            await self._record_promotion_conflict_chain(candidate, conflict)
            return PromotionResult(candidate, None, candidate.status, "conflict_detected")

        existing = await self.store.existing_canonical_for_signature(candidate.signature)
        canonical_metadata = (
            provenance.to_metadata()
            | _canonical_claim_metadata(
                eligible_candidates,
                existing_metadata=existing.metadata if existing is not None else None,
            )
            | {"promotion_policy": self.policy.name}
        )
        if existing is not None:
            canonical_fact = CanonicalGraphFact(
                relation_id=existing.relation_id,
                tenant_id=candidate.tenant_id,
                subject=candidate.canonical_subject,
                predicate=candidate.canonical_predicate,
                object_value=candidate.canonical_object,
                confidence=max(current.confidence for current in eligible_candidates),
                evidence_links=evidence_links,
                candidate_fact_ids=[current.fact_id for current in eligible_candidates],
                metadata=canonical_metadata,
            )
            promoted = await self.store.upsert_canonical(canonical_fact)
        else:
            promoted = await self.store.upsert_canonical(
                CanonicalGraphFact(
                    relation_id=_stable_relation_id(candidate.signature),
                    tenant_id=candidate.tenant_id,
                    subject=candidate.canonical_subject,
                    predicate=candidate.canonical_predicate,
                    object_value=candidate.canonical_object,
                    confidence=max(current.confidence for current in eligible_candidates),
                    evidence_links=evidence_links,
                    candidate_fact_ids=[current.fact_id for current in eligible_candidates],
                    metadata=canonical_metadata,
                )
            )

        for current in eligible_candidates:
            from_status = from_status_by_fact_id.get(current.fact_id, current.status)
            current.status = CandidateFactStatus.PROMOTED
            current.review_required = False
            current.promoted_relation_id = promoted.relation_id
            saved = await self.store.save_candidate(current)
            await self._append_review_audit(
                saved,
                action="candidate_fact.promoted",
                from_status=from_status,
                to_status=CandidateFactStatus.PROMOTED,
                actor="graph-fact-promotion",
                reason="promoted",
                explanation=self.policy.name,
            )
        candidate = await self.store.get_candidate(candidate.fact_id) or candidate
        return PromotionResult(candidate, promoted, CandidateFactStatus.PROMOTED, "promoted")

    def _promotion_candidates(
        self, candidate: CandidateFactRecord, candidates: list[CandidateFactRecord]
    ) -> list[CandidateFactRecord]:
        if not self.policy.requires_manual_review_for_promotion:
            return [
                current
                for current in candidates
                if current.status not in _TERMINAL_NON_PROMOTABLE_STATUSES
            ]
        return [candidate]

    async def promote_candidate_serialized(
        self,
        fact_id: str,
        *,
        manual_review_approved: bool = False,
    ) -> PromotionResult:
        """Promote inside an already serialized outer graph-write transaction."""

        return await self.promote_candidate(
            fact_id,
            manual_review_approved=manual_review_approved,
            _serialized=True,
        )

    async def invalidate_promoted_fact(
        self,
        relation_id: str,
        *,
        reason: str,
        source_claim_id: str | None = None,
        target_claim_id: str | None = None,
        source_event_id: str | None = None,
        reviewer_subject_id: str | None = None,
    ) -> bool:
        """Invalidate a canonical fact and propagate state to candidates."""

        canonical_fact = await self.store.get_canonical_fact(relation_id)
        inferred_target_claim_id = target_claim_id
        if inferred_target_claim_id is None and canonical_fact is not None:
            inferred_target_claim_id = _first_claim_id(canonical_fact.metadata)
        if self.provenance_repository is not None and inferred_target_claim_id is not None:
            event_id = source_event_id or f"invalidation-event:{relation_id}:{reason}"
            if source_claim_id is None:
                await self.provenance_repository.invalidate_claim_administratively(
                    tenant_id=canonical_fact.tenant_id if canonical_fact is not None else "",
                    target_claim_id=inferred_target_claim_id,
                    source_event_id=event_id,
                    reviewer_subject_id=reviewer_subject_id,
                    metadata={"relation_id": relation_id, "reason": reason},
                )
            else:
                tenant_id = canonical_fact.tenant_id if canonical_fact is not None else ""
                await self.provenance_repository.create_audited_claim_chain(
                    tenant_id=tenant_id,
                    source_claim_id=source_claim_id,
                    target_claim_id=inferred_target_claim_id,
                    link_type="invalidates",
                    source_type="invalidation_event",
                    source_event_id=event_id,
                    reviewer_subject_id=reviewer_subject_id,
                    reason=reason,
                    metadata={"relation_id": relation_id},
                )
        return await self.store.invalidate_canonical_fact(relation_id, reason=reason)

    def _apply_review_routing_metadata(
        self,
        candidate: CandidateFactRecord,
        *,
        route: str,
        explanation: str,
        actor: str,
        from_status: CandidateFactStatus,
        to_status: CandidateFactStatus,
    ) -> None:
        timestamp = datetime.utcnow().isoformat()
        candidate.metadata["review_routing"] = {
            "route": route,
            "explanation": explanation,
            "confidence": candidate.confidence,
            "auto_approve_threshold": self.policy.hitl_auto_approve_threshold,
            "auto_reject_threshold": self.policy.hitl_auto_reject_threshold,
            "from_status": from_status.value,
            "to_status": to_status.value,
            "actor": actor,
            "timestamp": timestamp,
            "policy_version": "hitl_double_threshold_v1",
            "promotion_policy": self.policy.name,
        }
        candidate.metadata.setdefault("review_context", _review_context(candidate))

    def _append_review_decision_metadata(
        self,
        candidate: CandidateFactRecord,
        *,
        decision: Literal["approve", "reject"],
        actor: str,
        reason: str,
        from_status: CandidateFactStatus,
        to_status: CandidateFactStatus,
        evidence_fingerprint: str,
    ) -> None:
        candidate.metadata["review_decision"] = {
            "decision": decision,
            "reason": reason,
            "from_status": from_status.value,
            "to_status": to_status.value,
            "actor": actor,
            "timestamp": datetime.utcnow().isoformat(),
            "policy_version": "hitl_double_threshold_v1",
            "promotion_policy": self.policy.name,
            "evidence_fingerprint": evidence_fingerprint,
            "evidence_ids": candidate.evidence_refs,
            "independent_evidence_count": candidate.independent_evidence_count,
            "source_count": candidate.independent_evidence_count,
        }

    async def _append_review_audit(
        self,
        candidate: CandidateFactRecord,
        *,
        action: str,
        from_status: CandidateFactStatus,
        to_status: CandidateFactStatus,
        actor: str,
        reason: str,
        explanation: str,
        metadata: dict[str, object] | None = None,
    ) -> None:
        audit_metadata: dict[str, object] = {"review_context": _review_context(candidate)}
        if metadata:
            audit_metadata.update(metadata)
        await self.store.append_review_audit(
            ReviewAuditRecord(
                tenant_id=candidate.tenant_id,
                fact_id=candidate.fact_id,
                action=action,
                from_status=from_status,
                to_status=to_status,
                actor=actor,
                reason=reason,
                explanation=explanation,
                metadata=audit_metadata,
            )
        )

    def _review_decision_audit_metadata(
        self, candidate: CandidateFactRecord, *, evidence_fingerprint: str
    ) -> dict[str, object]:
        return {
            "promotion_policy": self.policy.name,
            "evidence_fingerprint": evidence_fingerprint,
            "evidence_ids": candidate.evidence_refs,
            "independent_evidence_count": candidate.independent_evidence_count,
            "source_count": candidate.independent_evidence_count,
            "manual_review": True,
        }

    async def _manual_review_state(
        self, candidate: CandidateFactRecord, evidence_links: list[EvidenceLink]
    ) -> Literal["accepted", "missing", "stale"]:
        if not self.policy.requires_manual_review_for_promotion:
            return "accepted"
        current_fingerprint = candidate_evidence_fingerprint(candidate, evidence_links)
        current_evidence_ids = [evidence.evidence_id for evidence in evidence_links]
        current_independent_count = len(
            {_evidence_source_key(evidence) for evidence in evidence_links}
        )
        saw_policy_review = False
        for event in await self.store.audit_events_for_candidate(
            tenant_id=candidate.tenant_id, fact_id=candidate.fact_id
        ):
            if event.action != "candidate_fact.human_approve":
                continue
            metadata = event.metadata or {}
            if metadata.get("promotion_policy") != self.policy.name:
                continue
            saw_policy_review = True
            if (
                metadata.get("evidence_fingerprint") == current_fingerprint
                and isinstance(event.actor, str)
                and event.actor.strip()
                and metadata.get("evidence_ids") == current_evidence_ids
                and metadata.get("independent_evidence_count") == current_independent_count
            ):
                return "accepted"
        return "stale" if saw_policy_review else "missing"

    async def _record_promotion_conflict_chain(
        self, candidate: CandidateFactRecord, conflict: CanonicalGraphFact
    ) -> None:
        if self.provenance_repository is None or candidate.tenant_id != conflict.tenant_id:
            return
        source_claim_id = _first_claim_id(candidate.metadata)
        target_claim_id = _first_claim_id(conflict.metadata)
        if source_claim_id is None or target_claim_id is None:
            return
        left_claim_id, right_claim_id = sorted([source_claim_id, target_claim_id])
        await self.provenance_repository.create_audited_claim_chain(
            tenant_id=candidate.tenant_id,
            source_claim_id=left_claim_id,
            target_claim_id=right_claim_id,
            link_type="contradicts",
            source_type="promotion_conflict",
            source_event_id=(
                "promotion-conflict:"
                f"{candidate.tenant_id}:{candidate.fact_id}:{conflict.relation_id}:"
                f"{left_claim_id}:{right_claim_id}"
            ),
            reason="conflict_detected",
            metadata={
                "candidate_fact_id": candidate.fact_id,
                "conflicting_relation_id": conflict.relation_id,
                "keep_both": True,
                "resolution": "both_preserved",
            },
        )

    async def delete_promoted_fact(self, relation_id: str, *, reason: str) -> bool:
        """Delete a canonical fact and propagate state to candidates."""

        return await self.store.delete_canonical_fact(relation_id, reason=reason)


def canonicalize_fact_term(value: str) -> str:
    """Canonicalize a graph endpoint for candidate/canonical dedupe."""

    return " ".join(value.strip().lower().replace("_", " ").split())


def canonicalize_predicate(value: str) -> str:
    """Canonicalize a graph predicate for candidate/canonical dedupe."""

    return "_".join(value.strip().upper().replace("-", "_").split())


def stable_candidate_fact_id(
    *, tenant_id: str, subject: str, predicate: str, object_value: str, chunk_id: str
) -> str:
    """Return a deterministic candidate id for idempotent extraction writes."""

    key = ":".join(
        [
            "candidate-fact",
            tenant_id,
            canonicalize_fact_term(subject),
            canonicalize_predicate(predicate),
            canonicalize_fact_term(object_value),
            chunk_id,
        ]
    )
    return str(uuid5(NAMESPACE_URL, key))


def _stable_relation_id(signature: tuple[str, str, str, str]) -> str:
    return str(uuid5(NAMESPACE_URL, "canonical-relation:" + ":".join(signature)))


def _supports_serialized_promotion(
    store: GraphFactStore,
) -> TypeGuard[TransactionalGraphFactStore]:
    return isinstance(store, TransactionalGraphFactStore)


def promotion_policy_from_config(config: RAGConfig | None) -> PromotionPolicy:
    if config is None:
        return PromotionPolicy()
    policy_name = str(getattr(config, "rag_graph_promotion_policy", "corroborated_v1"))
    hitl_auto_routing_enabled = bool(getattr(config, "rag_hitl_review_routing_enabled", True))
    hitl_auto_approve_threshold = float(getattr(config, "rag_hitl_auto_approve_threshold", 0.85))
    hitl_auto_reject_threshold = float(getattr(config, "rag_hitl_auto_reject_threshold", 0.30))
    if policy_name == "manual_single_source_v1":
        return PromotionPolicy(
            name="manual_single_source_v1",
            hitl_auto_routing_enabled=hitl_auto_routing_enabled,
            hitl_auto_approve_threshold=hitl_auto_approve_threshold,
            hitl_auto_reject_threshold=hitl_auto_reject_threshold,
            min_independent_evidence=1,
            requires_human_review_for_valid_candidate=True,
            requires_manual_review_for_promotion=True,
        )
    return PromotionPolicy(
        name="corroborated_v1",
        hitl_auto_routing_enabled=hitl_auto_routing_enabled,
        hitl_auto_approve_threshold=hitl_auto_approve_threshold,
        hitl_auto_reject_threshold=hitl_auto_reject_threshold,
        min_independent_evidence=2,
    )


def _policy_from_config(config: RAGConfig | None) -> PromotionPolicy:
    return promotion_policy_from_config(config)


def candidate_evidence_fingerprint(
    candidate: CandidateFactRecord, evidence_links: list[EvidenceLink] | None = None
) -> str:
    evidence = evidence_links if evidence_links is not None else candidate.evidence_links
    payload = {
        "version": "candidate_evidence_fingerprint.v1",
        "fact_id": candidate.fact_id,
        "signature": list(candidate.signature),
        "candidate_occurrence_id": candidate.occurrence_id,
        "evidence": [
            {
                "evidence_id": link.evidence_id,
                "tenant_id": link.tenant_id,
                "owner_type": getattr(link.owner_type, "value", str(link.owner_type)),
                "owner_id": link.owner_id,
                "document_id": link.document_id,
                "chunk_id": link.chunk_id,
                "occurrence_id": link.occurrence_id,
                "page_start": link.span_offsets.page_start,
                "page_end": link.span_offsets.page_end,
                "char_start": link.span_offsets.char_start,
                "char_end": link.span_offsets.char_end,
                "extractor_id": link.extractor_id,
                "model_id": link.model_id,
                "provider": link.provider,
                "provider_version": link.provider_version,
            }
            for link in sorted(evidence, key=lambda item: item.evidence_id)
        ],
        "independent_source_keys": sorted({_evidence_source_key(link) for link in evidence}),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _review_context(candidate: CandidateFactRecord) -> dict[str, object]:
    return {
        "fact_id": candidate.fact_id,
        "tenant_id": candidate.tenant_id,
        "document_id": candidate.document_id,
        "chunk_id": candidate.chunk_id,
        "occurrence_id": candidate.occurrence_id,
        "subject": candidate.subject,
        "predicate": candidate.predicate,
        "object_value": candidate.object_value,
        "canonical_subject": candidate.canonical_subject,
        "canonical_predicate": candidate.canonical_predicate,
        "canonical_object": candidate.canonical_object,
        "confidence": candidate.confidence,
        "evidence_ids": candidate.evidence_refs,
        "independent_evidence_count": candidate.independent_evidence_count,
        "source_count": candidate.independent_evidence_count,
        "evidence_fingerprint": candidate_evidence_fingerprint(candidate),
    }


def _canonical_provenance(
    candidate: CandidateFactRecord, evidence_links: list[EvidenceLink]
) -> TripleProvenance:
    primary, occurrence_id = _canonical_primary_evidence(candidate, evidence_links)
    return TripleProvenance(
        source=primary.document_id,
        confidence=candidate.confidence,
        extraction_method=candidate.extractor_id,
        document_id=primary.document_id,
        chunk_id=primary.chunk_id,
        occurrence_id=occurrence_id,
        extractor_id=candidate.extractor_id,
        model_id=candidate.model_id,
        provider=candidate.provider,
        evidence_ids=[evidence.evidence_id for evidence in evidence_links],
        metadata={"provider_version": candidate.provider_version},
    )


def _canonical_primary_evidence(
    candidate: CandidateFactRecord, evidence_links: list[EvidenceLink]
) -> tuple[EvidenceLink, str]:
    matching_evidence = [
        evidence
        for evidence in evidence_links
        if evidence.tenant_id == candidate.tenant_id
        and evidence.document_id == candidate.document_id
        and evidence.chunk_id == candidate.chunk_id
    ]
    matching_occurrence_ids = {
        evidence.occurrence_id for evidence in matching_evidence if evidence.occurrence_id
    }
    if candidate.occurrence_id:
        if candidate.occurrence_id not in matching_occurrence_ids:
            if matching_occurrence_ids:
                raise ValueError("candidate occurrence_id conflicts with matching evidence")
            raise ValueError("candidate occurrence_id has no matching evidence")
        for evidence in matching_evidence:
            if evidence.occurrence_id == candidate.occurrence_id:
                return evidence, candidate.occurrence_id
    if len(matching_occurrence_ids) > 1:
        return evidence_links[0], ""
    if matching_occurrence_ids:
        occurrence_id = next(iter(matching_occurrence_ids))
        for evidence in matching_evidence:
            if evidence.occurrence_id == occurrence_id:
                return evidence, occurrence_id
    return evidence_links[0], ""


def _evidence_source_key(evidence: EvidenceLink) -> str:
    return f"{evidence.tenant_id}:{evidence.document_id}"


def _merge_evidence(left: list[EvidenceLink], right: list[EvidenceLink]) -> list[EvidenceLink]:
    evidence_by_id = {evidence.evidence_id: evidence for evidence in left}
    for evidence in right:
        evidence_by_id.setdefault(evidence.evidence_id, evidence)
    return list(evidence_by_id.values())


def _merge_strings(left: list[str], right: list[str]) -> list[str]:
    merged = list(left)
    for value in right:
        if value not in merged:
            merged.append(value)
    return merged


def _merge_canonical_metadata(
    existing_metadata: dict[str, object], incoming_metadata: dict[str, object]
) -> dict[str, object]:
    merged = dict(existing_metadata) | dict(incoming_metadata)
    claim_ids: list[str] = []
    _append_explicit_claim_ids(existing_metadata, claim_ids)
    _append_explicit_claim_ids(incoming_metadata, claim_ids)
    if claim_ids:
        merged["claim_id"] = claim_ids[0]
        merged["claim_ids"] = claim_ids
    return merged


def _canonical_claim_metadata(
    candidates: list[CandidateFactRecord],
    *,
    existing_metadata: dict[str, object] | None = None,
) -> dict[str, object]:
    claim_ids: list[str] = []
    if existing_metadata is not None:
        _append_explicit_claim_ids(existing_metadata, claim_ids)
    for candidate in candidates:
        _append_explicit_claim_ids(candidate.metadata, claim_ids)
    if not claim_ids:
        return {}
    return {"claim_id": claim_ids[0], "claim_ids": claim_ids}


def _append_explicit_claim_ids(metadata: dict[str, object], claim_ids: list[str]) -> None:
    for key in ("claim_id", "source_claim_id"):
        value = metadata.get(key)
        if isinstance(value, str) and value and value not in claim_ids:
            claim_ids.append(value)
    values = metadata.get("claim_ids")
    if isinstance(values, list):
        for item in values:
            if isinstance(item, str) and item and item not in claim_ids:
                claim_ids.append(item)


def _first_claim_id(metadata: dict[str, object]) -> str | None:
    value = metadata.get("claim_id") or metadata.get("source_claim_id")
    if isinstance(value, str) and value:
        return value
    values = metadata.get("claim_ids")
    if isinstance(values, list):
        for item in values:
            if isinstance(item, str) and item:
                return item
    return None


__all__ = [
    "CandidateFactRecord",
    "CandidateFactStatus",
    "CanonicalGraphFact",
    "GraphFactPromotionService",
    "GraphFactStore",
    "InMemoryGraphFactStore",
    "ManualReviewFingerprintConflictError",
    "PromotionPolicy",
    "PromotionResult",
    "ReviewAuditRecord",
    "canonicalize_fact_term",
    "canonicalize_predicate",
    "candidate_evidence_fingerprint",
    "promotion_policy_from_config",
    "stable_candidate_fact_id",
]

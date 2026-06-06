"""Candidate fact lifecycle and policy-gated graph promotion.

LLM extraction writes candidate facts first. Canonical graph edges are created
only after evidence, corroboration, and conflict checks pass.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Literal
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


@dataclass(frozen=True)
class PromotionPolicy:
    """Evidence policy required before a candidate can become canonical."""

    min_confidence: float = 0.6
    hitl_auto_routing_enabled: bool = True
    hitl_auto_approve_threshold: float = 0.85
    hitl_auto_reject_threshold: float = 0.30
    min_independent_evidence: int = 2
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
        """Return the number of distinct source documents/chunks backing the fact."""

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
        store: InMemoryGraphFactStore | None = None,
        policy: PromotionPolicy | None = None,
        config: RAGConfig | None = None,
        provenance_repository: ProvenanceRepository | None = None,
    ) -> None:
        self.store: InMemoryGraphFactStore = store or InMemoryGraphFactStore()
        self.policy: PromotionPolicy = policy or _policy_from_config(config)
        self.provenance_repository: ProvenanceRepository | None = provenance_repository

    async def submit_candidate(self, candidate: CandidateFactRecord) -> CandidateFactRecord:
        """Persist a candidate in pending/review state without canonical graph writes."""

        candidate.status = CandidateFactStatus.PENDING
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
            return PromotionResult(stored, None, stored.status, "hitl_auto_routing_disabled")

        from_status = stored.status
        confidence = max(0.0, min(1.0, float(stored.confidence)))
        if confidence > self.policy.hitl_auto_approve_threshold:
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
    ) -> PromotionResult:
        """Apply a tenant-scoped human review decision and append audit metadata."""

        candidate = await self.store.get_candidate(fact_id)
        if candidate is None or candidate.tenant_id != tenant_id:
            raise ValueError(f"candidate fact not found for tenant: {fact_id}")
        if candidate.status != CandidateFactStatus.REVIEW_REQUIRED:
            raise ValueError(f"candidate fact is not awaiting review: {fact_id}")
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
        )
        if to_status == CandidateFactStatus.REJECTED:
            candidate.metadata["rejection_explanation"] = explanation
        await self._append_review_audit(
            candidate,
            action=f"candidate_fact.human_{decision}",
            from_status=from_status,
            to_status=to_status,
            actor=actor,
            reason=reason,
            explanation=explanation,
        )
        return PromotionResult(candidate, None, to_status, explanation)

    async def promote_candidate(
        self,
        fact_id: str,
        *,
        manual_review_approved: bool = False,
    ) -> PromotionResult:
        """Promote one candidate if evidence, corroboration, and conflict checks pass."""

        candidate = await self.store.get_candidate(fact_id)
        if candidate is None:
            raise ValueError(f"candidate fact not found: {fact_id}")

        candidates = await self.store.candidates_for_signature(candidate.signature)
        evidence_links = _merge_evidence(
            [], [evidence for current in candidates for evidence in current.evidence_links]
        )
        independent_evidence = len({_evidence_source_key(evidence) for evidence in evidence_links})

        if not evidence_links:
            candidate.status = CandidateFactStatus.REVIEW_REQUIRED
            candidate.review_required = True
            return PromotionResult(candidate, None, candidate.status, "missing_evidence")
        provenance = _canonical_provenance(candidate, evidence_links)
        if candidate.confidence < self.policy.min_confidence:
            candidate.status = CandidateFactStatus.REVIEW_REQUIRED
            candidate.review_required = True
            return PromotionResult(candidate, None, candidate.status, "confidence_below_threshold")
        if independent_evidence < self.policy.min_independent_evidence:
            candidate.status = CandidateFactStatus.PENDING
            return PromotionResult(candidate, None, candidate.status, "needs_corroboration")
        if (
            candidate.canonical_predicate in self.policy.high_impact_predicates
            and not manual_review_approved
        ):
            candidate.status = CandidateFactStatus.REVIEW_REQUIRED
            candidate.review_required = True
            return PromotionResult(candidate, None, candidate.status, "manual_review_required")

        conflict = await self.store.conflicting_canonical_fact(candidate, self.policy)
        if conflict is not None:
            candidate.status = CandidateFactStatus.CONFLICT_DETECTED
            candidate.metadata["conflicting_relation_id"] = conflict.relation_id
            await self._record_promotion_conflict_chain(candidate, conflict)
            return PromotionResult(candidate, None, candidate.status, "conflict_detected")

        existing = await self.store.existing_canonical_for_signature(candidate.signature)
        if existing is not None:
            canonical_fact = CanonicalGraphFact(
                relation_id=existing.relation_id,
                tenant_id=candidate.tenant_id,
                subject=candidate.canonical_subject,
                predicate=candidate.canonical_predicate,
                object_value=candidate.canonical_object,
                confidence=max(current.confidence for current in candidates),
                evidence_links=evidence_links,
                candidate_fact_ids=[current.fact_id for current in candidates],
                metadata=provenance.to_metadata() | {"promotion_policy": "evidence_corroborated_v1"},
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
                    confidence=max(current.confidence for current in candidates),
                    evidence_links=evidence_links,
                    candidate_fact_ids=[current.fact_id for current in candidates],
                    metadata=provenance.to_metadata()
                    | {"promotion_policy": "evidence_corroborated_v1"},
                )
            )

        for current in candidates:
            current.status = CandidateFactStatus.PROMOTED
            current.promoted_relation_id = promoted.relation_id
        return PromotionResult(candidate, promoted, CandidateFactStatus.PROMOTED, "promoted")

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
    ) -> None:
        candidate.metadata["review_decision"] = {
            "decision": decision,
            "reason": reason,
            "from_status": from_status.value,
            "to_status": to_status.value,
            "actor": actor,
            "timestamp": datetime.utcnow().isoformat(),
            "policy_version": "hitl_double_threshold_v1",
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
    ) -> None:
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
                metadata={"review_context": _review_context(candidate)},
            )
        )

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


def _policy_from_config(config: RAGConfig | None) -> PromotionPolicy:
    if config is None:
        return PromotionPolicy()
    return PromotionPolicy(
        hitl_auto_routing_enabled=bool(
            getattr(config, "rag_hitl_review_routing_enabled", True)
        ),
        hitl_auto_approve_threshold=float(
            getattr(config, "rag_hitl_auto_approve_threshold", 0.85)
        ),
        hitl_auto_reject_threshold=float(
            getattr(config, "rag_hitl_auto_reject_threshold", 0.30)
        ),
    )


def _review_context(candidate: CandidateFactRecord) -> dict[str, object]:
    return {
        "fact_id": candidate.fact_id,
        "tenant_id": candidate.tenant_id,
        "document_id": candidate.document_id,
        "chunk_id": candidate.chunk_id,
        "subject": candidate.subject,
        "predicate": candidate.predicate,
        "object_value": candidate.object_value,
        "canonical_subject": candidate.canonical_subject,
        "canonical_predicate": candidate.canonical_predicate,
        "canonical_object": candidate.canonical_object,
        "confidence": candidate.confidence,
        "evidence_ids": candidate.evidence_refs,
        "independent_evidence_count": candidate.independent_evidence_count,
    }


def _canonical_provenance(
    candidate: CandidateFactRecord, evidence_links: list[EvidenceLink]
) -> TripleProvenance:
    first = evidence_links[0]
    return TripleProvenance(
        source=first.document_id,
        confidence=candidate.confidence,
        extraction_method=candidate.extractor_id,
        document_id=first.document_id,
        chunk_id=first.chunk_id,
        extractor_id=candidate.extractor_id,
        model_id=candidate.model_id,
        provider=candidate.provider,
        evidence_ids=[evidence.evidence_id for evidence in evidence_links],
        metadata={"provider_version": candidate.provider_version},
    )


def _evidence_source_key(evidence: EvidenceLink) -> str:
    return f"{evidence.document_id}:{evidence.chunk_id}"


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
    "InMemoryGraphFactStore",
    "PromotionPolicy",
    "PromotionResult",
    "ReviewAuditRecord",
    "canonicalize_fact_term",
    "canonicalize_predicate",
    "stable_candidate_fact_id",
]

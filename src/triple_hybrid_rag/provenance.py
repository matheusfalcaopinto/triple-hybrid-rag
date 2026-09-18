"""
Provenance-first repository and legacy migration helpers.

This module keeps Task-2 contract dataclasses as the public domain shape while
providing a durable repository boundary for evidence, citations, traces, facts,
audit events, and dynamic embedding artifacts.  The default repository is
in-memory for deterministic tests and local adapters; database-backed adapters
can implement the same method surface against the schema in ``database/schema.sql``.
"""

from __future__ import annotations

import hashlib
import json
import math
from asyncio import Lock
from collections.abc import Iterable, Mapping, Sequence
from contextlib import asynccontextmanager, nullcontext
from dataclasses import asdict, dataclass, field, is_dataclass, replace
from datetime import UTC, datetime
from enum import Enum
from typing import Any, cast

from triple_hybrid_rag.contracts import (
    ArtifactKind,
    ChunkArtifact,
    ChunkFamily,
    Citation,
    Claim,
    ClaimChain,
    ClaimChainLinkType,
    ClaimChainSourceType,
    ClaimLifecycleStatus,
    ClaimReviewStatus,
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


@dataclass(frozen=True)
class CandidateFact:
    """Extractor-produced fact candidate tied to durable evidence links."""

    fact_id: str
    tenant_id: str
    document_id: str
    owner_id: str
    fact_text: str
    extractor_id: str
    confidence: float
    subject: str | None = None
    predicate: str | None = None
    object_value: str | None = None
    occurrence_id: str | None = None
    evidence_links: list[EvidenceLink] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.utcnow)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AuditEvent:
    """Durable audit event for provenance-sensitive actions."""

    event_id: str
    tenant_id: str
    actor: str
    action: str
    resource_type: ArtifactKind
    resource_id: str
    outcome: str
    created_at: datetime = field(default_factory=datetime.utcnow)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ClaimLink:
    """Tenant-scoped link between a claim and a provenance owner."""

    link_id: str
    tenant_id: str
    owner_type: str
    owner_id: str
    claim_id: str
    link_type: str = "supports"
    weight: float = 1.0
    created_at: datetime = field(default_factory=datetime.utcnow)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ProvenanceMigrationResult:
    """Artifacts produced from legacy ``rag_*`` rows by the fake migration harness."""

    document_receipts: list[DocumentReceipt]
    page_artifacts: list[PageArtifact]
    chunk_artifacts: list[ChunkArtifact]
    embedding_artifacts: list[EmbeddingArtifact]


@dataclass(frozen=True)
class EmbeddingSearchMatch:
    """Simple vector-search result for stored embedding artifacts."""

    embedding: EmbeddingArtifact
    score: float


class ProvenanceRepository:
    """Durable repository boundary for provenance contracts.

    The class intentionally stores every artifact in indexed dictionaries rather
    than in response-local objects.  Tests can instantiate it directly, while a
    database adapter can keep the same behavior against the additive SQL schema.
    """

    def __init__(self) -> None:
        self._document_receipts: dict[tuple[str, str], DocumentReceipt] = {}
        self._receipts_by_checksum: dict[tuple[str, str], list[str]] = {}
        self._page_artifacts: dict[tuple[str, str], PageArtifact] = {}
        self._chunk_artifacts: dict[tuple[str, str], ChunkArtifact] = {}
        self._embedding_artifacts: dict[str, EmbeddingArtifact] = {}
        self._evidence_links: dict[str, EvidenceLink] = {}
        self._claims: dict[tuple[str, str], Claim] = {}
        self._claim_chains: dict[tuple[str, str], ClaimChain] = {}
        self._claim_chains_by_event: dict[tuple[str, str], str] = {}
        self._claim_lifecycle_overrides: dict[tuple[str, str], ClaimLifecycleStatus] = {}
        self._claim_links: dict[tuple[str, str], ClaimLink] = {}
        self._candidate_facts: dict[tuple[str, str], CandidateFact] = {}
        self._query_traces: dict[tuple[str, str], QueryTrace] = {}
        self._answer_citations: dict[tuple[str, str], Citation] = {}
        self._audit_events: dict[tuple[str, str], AuditEvent] = {}
        self._embeddings_by_owner: dict[tuple[str, ArtifactKind, str], list[str]] = {}
        self._embeddings_by_identity: dict[tuple[str, str, str, str, int, str], list[str]] = {}
        self._evidence_by_owner: dict[tuple[str, ArtifactKind, str], list[str]] = {}
        self._claim_links_by_owner: dict[tuple[str, str, str], list[str]] = {}
        self._claim_links_by_claim: dict[tuple[str, str], list[str]] = {}
        self._claim_chain_lock = Lock()
        self.embedding_scan_count = 0

    async def put_document_receipt(self, receipt: DocumentReceipt) -> None:
        """Persist or replace a document receipt."""

        self._document_receipts[(receipt.tenant_id, receipt.document_id)] = receipt
        self._append_unique(
            self._receipts_by_checksum,
            (receipt.tenant_id, receipt.checksum),
            receipt.document_id,
        )

    async def get_document_receipt(
        self, tenant_id: str, document_id: str
    ) -> DocumentReceipt | None:
        """Return a previously stored document receipt."""

        return self._document_receipts.get((tenant_id, document_id))

    async def get_document_receipts_by_checksum(
        self, tenant_id: str, checksum: str
    ) -> list[DocumentReceipt]:
        """Return all receipt versions for a tenant/checksum pair."""

        document_ids = self._receipts_by_checksum.get((tenant_id, checksum), [])
        receipts = [
            self._document_receipts[(tenant_id, document_id)] for document_id in document_ids
        ]
        return sorted(
            receipts, key=lambda receipt: (_version_sort_key(receipt.version), receipt.created_at)
        )

    async def latest_document_receipt_for_checksum(
        self, tenant_id: str, checksum: str
    ) -> DocumentReceipt | None:
        """Return the latest receipt version for a tenant/checksum pair."""

        receipts = await self.get_document_receipts_by_checksum(tenant_id, checksum)
        return receipts[-1] if receipts else None

    async def put_page_artifact(self, artifact: PageArtifact) -> None:
        """Persist or replace a page-level artifact."""

        self._page_artifacts[(artifact.tenant_id, artifact.artifact_id)] = artifact

    async def get_page_artifact(self, tenant_id: str, artifact_id: str) -> PageArtifact | None:
        """Return a previously stored page artifact."""

        return self._page_artifacts.get((tenant_id, artifact_id))

    async def put_chunk_artifact(self, artifact: ChunkArtifact) -> None:
        """Persist or replace a chunk artifact."""

        self._chunk_artifacts[(artifact.tenant_id, artifact.chunk_id)] = artifact

    async def get_chunk_artifact(self, tenant_id: str, chunk_id: str) -> ChunkArtifact | None:
        """Return a previously stored chunk artifact."""

        return self._chunk_artifacts.get((tenant_id, chunk_id))

    async def upsert_embeddings(self, embeddings: Sequence[EmbeddingArtifact]) -> None:
        """Persist versioned embeddings with dynamic model/dimension indexes."""

        for embedding in embeddings:
            self._validate_embedding_artifact(embedding)
            self._embedding_artifacts[embedding.embedding_id] = embedding
            owner_key = (embedding.tenant_id, embedding.owner_type, embedding.owner_id)
            identity_key = _embedding_identity_key(
                tenant_id=embedding.tenant_id,
                provider=embedding.provider,
                model_id=embedding.model_id,
                model_revision=embedding.version,
                dimensions=embedding.dimensions,
                modality=_required_embedding_metadata(embedding, "modality"),
            )
            self._append_unique(self._embeddings_by_owner, owner_key, embedding.embedding_id)
            self._append_unique(
                self._embeddings_by_identity,
                identity_key,
                embedding.embedding_id,
            )

    async def get_embeddings_for_owner(
        self,
        *,
        tenant_id: str,
        owner_type: ArtifactKind,
        owner_id: str,
    ) -> list[EmbeddingArtifact]:
        """Return all embedding versions for an owner."""

        embedding_ids = self._embeddings_by_owner.get((tenant_id, owner_type, owner_id), [])
        return [self._embedding_artifacts[embedding_id] for embedding_id in embedding_ids]

    async def search_embeddings(
        self,
        query_vector: Sequence[float],
        *,
        tenant_id: str,
        model_id: str,
        dimensions: int,
        top_k: int,
        provider: str | None = None,
        model_revision: str | None = None,
        modality: str | None = None,
    ) -> list[EmbeddingSearchMatch]:
        """Search matching embedding artifacts after fail-fast identity validation."""

        self.assert_query_dimensions(query_vector, expected_dimensions=dimensions)
        identity_key = _embedding_identity_key(
            tenant_id=tenant_id,
            provider=provider,
            model_id=model_id,
            model_revision=model_revision,
            dimensions=dimensions,
            modality=modality,
        )
        self.embedding_scan_count += 1
        embedding_ids = self._embeddings_by_identity.get(identity_key, [])
        matches = [
            EmbeddingSearchMatch(
                embedding=self._embedding_artifacts[embedding_id],
                score=self._cosine_similarity(
                    query_vector, self._embedding_artifacts[embedding_id].vector
                ),
            )
            for embedding_id in embedding_ids
            if self._embedding_artifacts[embedding_id].vector is not None
        ]
        return sorted(matches, key=lambda match: match.score, reverse=True)[:top_k]

    def assert_query_dimensions(
        self,
        query_vector: Sequence[float],
        *,
        expected_dimensions: int,
    ) -> None:
        """Reject incompatible query dimensions before any embedding store scan."""

        if expected_dimensions <= 0:
            raise ValueError("expected_dimensions must be greater than zero")
        if len(query_vector) != expected_dimensions:
            raise ValueError(
                "embedding dimension mismatch: "
                f"query has {len(query_vector)}, expected {expected_dimensions}"
            )

    async def put_evidence_link(self, evidence: EvidenceLink) -> None:
        """Persist an evidence link and index it by owner."""

        self._evidence_links[evidence.evidence_id] = evidence
        owner_key = (evidence.tenant_id, evidence.owner_type, evidence.owner_id)
        self._append_unique(self._evidence_by_owner, owner_key, evidence.evidence_id)

    async def evidence_for_owner(
        self,
        *,
        tenant_id: str,
        owner_type: ArtifactKind,
        owner_id: str,
    ) -> list[EvidenceLink]:
        """Return durable evidence links for an owner."""

        evidence_ids = self._evidence_by_owner.get((tenant_id, owner_type, owner_id), [])
        return [self._evidence_links[evidence_id] for evidence_id in evidence_ids]

    async def put_claim(self, claim: Claim) -> None:
        """Persist or replace a tenant-scoped claim after reference validation."""

        self._validate_claim_references(claim)
        self._claims[(claim.tenant_id, claim.claim_id)] = claim

    async def get_claim(self, tenant_id: str, claim_id: str) -> Claim | None:
        """Return a claim by tenant and id."""

        return self._claims.get((tenant_id, claim_id))

    async def list_claims(self, tenant_id: str, *, review_status: str | None = None) -> list[Claim]:
        """List claims for one tenant, optionally filtered by review status."""

        claims = [claim for key, claim in self._claims.items() if key[0] == tenant_id]
        if review_status is not None:
            claims = [claim for claim in claims if claim.review_status.value == review_status]
        return sorted(claims, key=lambda claim: claim.created_at, reverse=True)

    async def put_claim_chain(self, chain: ClaimChain) -> ClaimChain:
        """Persist an idempotent explicit claim-chain link with tenant safety checks."""

        async with self._claim_chain_lock:
            existing_event_chain_id = self._claim_chains_by_event.get(
                (chain.tenant_id, chain.source_event_id)
            )
            if existing_event_chain_id is not None:
                existing = self._claim_chains[(chain.tenant_id, existing_event_chain_id)]
                if existing.canonical_payload_hash == chain.canonical_payload_hash:
                    return existing
                raise ValueError(
                    "source_event_id replay conflicts with existing claim-chain payload"
                )
            self._validate_claim_chain(chain)
            self._claim_chains[(chain.tenant_id, chain.chain_id)] = chain
            self._claim_chains_by_event[(chain.tenant_id, chain.source_event_id)] = chain.chain_id
            return chain

    async def create_audited_claim_chain(
        self,
        *,
        tenant_id: str,
        source_claim_id: str,
        target_claim_id: str,
        link_type: str,
        source_type: str,
        source_event_id: str,
        reviewer_subject_id: str | None = None,
        reason: str,
        confidence: float | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ClaimChain:
        """Create one audited claim-chain workflow event atomically."""

        workflow_metadata = {"reason": reason, **dict(metadata or {})}
        snapshot = (
            dict(self._claim_chains),
            dict(self._claim_chains_by_event),
            dict(self._audit_events),
        )
        try:
            chain = await self.create_claim_chain(
                tenant_id=tenant_id,
                source_claim_id=source_claim_id,
                target_claim_id=target_claim_id,
                link_type=link_type,
                source_type=source_type,
                source_event_id=source_event_id,
                reviewer_subject_id=reviewer_subject_id,
                confidence=confidence,
                metadata=workflow_metadata,
            )
            await self.put_audit_event(
                AuditEvent(
                    event_id=_claim_chain_audit_event_id(source_event_id),
                    tenant_id=tenant_id,
                    actor=reviewer_subject_id or "system",
                    action=f"claim_chain.{chain.link_type.value}",
                    resource_type=ArtifactKind.ANSWER,
                    resource_id=chain.chain_id,
                    outcome=chain.status_effect.value,
                    metadata={
                        "contract": "claim-chain-workflow/v1",
                        "source_event_id": source_event_id,
                        "source_claim_id": source_claim_id,
                        "target_claim_id": target_claim_id,
                        "link_type": chain.link_type.value,
                        "source_type": chain.source_type.value,
                        "reason": reason,
                        "metadata": dict(metadata or {}),
                    },
                )
            )
            return chain
        except Exception:
            self._claim_chains, self._claim_chains_by_event, self._audit_events = snapshot
            raise

    async def create_claim_chain(
        self,
        *,
        tenant_id: str,
        source_claim_id: str,
        target_claim_id: str,
        link_type: str,
        source_type: str,
        source_event_id: str,
        reviewer_subject_id: str | None = None,
        confidence: float | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ClaimChain:
        """Create and persist a Feature H v1 chain link."""

        chain = ClaimChain.create(
            tenant_id=tenant_id,
            source_claim_id=source_claim_id,
            target_claim_id=target_claim_id,
            link_type=link_type,
            source_type=source_type,
            source_event_id=source_event_id,
            reviewer_subject_id=reviewer_subject_id,
            confidence=confidence,
            metadata=metadata,
        )
        return await self.put_claim_chain(chain)

    async def list_claim_chains(
        self,
        tenant_id: str,
        *,
        claim_id: str | None = None,
        link_type: str | None = None,
    ) -> list[ClaimChain]:
        """List explicit chain links for one tenant, optionally scoped to a claim."""

        chains = [chain for key, chain in self._claim_chains.items() if key[0] == tenant_id]
        if claim_id is not None:
            chains = [
                chain
                for chain in chains
                if claim_id in {chain.source_claim_id, chain.target_claim_id}
            ]
        if link_type is not None:
            parsed_type = ClaimChainLinkType(str(link_type))
            chains = [chain for chain in chains if chain.link_type is parsed_type]
        return sorted(
            chains,
            key=lambda chain: (
                _lifecycle_precedence(chain.status_effect),
                chain.created_at,
                chain.chain_id,
            ),
            reverse=True,
        )

    async def invalidate_claim_administratively(
        self,
        *,
        tenant_id: str,
        target_claim_id: str,
        source_event_id: str,
        reviewer_subject_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ClaimLifecycleStatus:
        """Record administrative invalidation status/audit without creating a self-link."""

        if (tenant_id, target_claim_id) not in self._claims:
            raise ValueError("target claim must exist in the same tenant")
        event_key = (tenant_id, source_event_id)
        if event_key in self._claim_chains_by_event:
            raise ValueError("source_event_id already belongs to a claim-chain link")
        snapshot = (dict(self._claim_lifecycle_overrides), dict(self._audit_events))
        try:
            self._claim_lifecycle_overrides[(tenant_id, target_claim_id)] = (
                ClaimLifecycleStatus.INVALIDATED
            )
            await self.put_audit_event(
                AuditEvent(
                    event_id=source_event_id,
                    tenant_id=tenant_id,
                    actor=reviewer_subject_id or "system",
                    action="claim_invalidated",
                    resource_type=ArtifactKind.ANSWER,
                    resource_id=target_claim_id,
                    outcome=ClaimLifecycleStatus.INVALIDATED.value,
                    metadata={
                        "contract": "claim-chain-admin-invalidation/v1",
                        "metadata": dict(metadata or {}),
                    },
                )
            )
        except Exception:
            self._claim_lifecycle_overrides, self._audit_events = snapshot
            raise
        return ClaimLifecycleStatus.INVALIDATED

    async def derive_claim_lifecycle_status(
        self, *, tenant_id: str, claim_id: str
    ) -> ClaimLifecycleStatus:
        """Derive effective claim lifecycle with deleted > invalidated precedence."""

        claim = self._claims.get((tenant_id, claim_id))
        if claim is None:
            raise ValueError("claim must exist in the same tenant")
        candidates = [self._claim_metadata_lifecycle_status(claim)]
        override = self._claim_lifecycle_overrides.get((tenant_id, claim_id))
        if override is not None:
            candidates.append(override)
        for chain in self._claim_chains.values():
            if chain.tenant_id != tenant_id:
                continue
            if chain.link_type is ClaimChainLinkType.CONTRADICTS and claim_id in {
                chain.source_claim_id,
                chain.target_claim_id,
            }:
                candidates.append(ClaimLifecycleStatus.DISPUTED)
            elif chain.target_claim_id == claim_id:
                candidates.append(chain.status_effect)
        return max(candidates, key=_lifecycle_precedence)

    async def link_claim_to_owner(
        self,
        *,
        tenant_id: str,
        claim_id: str,
        owner_type: str,
        owner_id: str,
        link_type: str = "supports",
        weight: float = 1.0,
        metadata: Mapping[str, Any] | None = None,
        link_id: str | None = None,
    ) -> ClaimLink:
        """Create an idempotent link between a claim and an owner artifact."""

        if (tenant_id, claim_id) not in self._claims:
            raise ValueError("claim must exist in the same tenant before linking")
        self._validate_claim_owner(tenant_id=tenant_id, owner_type=owner_type, owner_id=owner_id)
        stable_link_id = link_id or ":".join(
            ["claim-link", tenant_id, owner_type, owner_id, claim_id, link_type]
        )
        link = ClaimLink(
            link_id=stable_link_id,
            tenant_id=tenant_id,
            owner_type=owner_type,
            owner_id=owner_id,
            claim_id=claim_id,
            link_type=link_type,
            weight=weight,
            metadata=dict(metadata or {}),
        )
        self._claim_links[(tenant_id, stable_link_id)] = link
        self._append_unique(
            self._claim_links_by_owner, (tenant_id, owner_type, owner_id), stable_link_id
        )
        self._append_unique(self._claim_links_by_claim, (tenant_id, claim_id), stable_link_id)
        return link

    async def claims_for_owner(
        self, *, tenant_id: str, owner_type: str, owner_id: str
    ) -> list[Claim]:
        """Return claims linked to one tenant-scoped owner."""

        link_ids = self._claim_links_by_owner.get((tenant_id, owner_type, owner_id), [])
        claims: list[Claim] = []
        for link_id in link_ids:
            link = self._claim_links[(tenant_id, link_id)]
            claim = self._claims.get((tenant_id, link.claim_id))
            if claim is not None:
                claims.append(claim)
        return claims

    async def put_candidate_fact(self, fact: CandidateFact) -> None:
        """Persist a candidate fact and all attached evidence links."""

        self._candidate_facts[(fact.tenant_id, fact.fact_id)] = fact
        for evidence in fact.evidence_links:
            await self.put_evidence_link(evidence)

    def _validate_claim_references(self, claim: Claim) -> None:
        for reference_id in (claim.supersedes_claim_id, claim.contradicts_claim_id):
            if reference_id is None:
                continue
            if (claim.tenant_id, reference_id) not in self._claims:
                raise ValueError("claim references must resolve inside the same tenant")

    def _validate_claim_chain(self, chain: ClaimChain) -> None:
        if (chain.tenant_id, chain.source_claim_id) not in self._claims:
            raise ValueError("source claim must exist in the same tenant")
        if (chain.tenant_id, chain.target_claim_id) not in self._claims:
            raise ValueError("target claim must exist in the same tenant")
        source_claim = self._claims[(chain.tenant_id, chain.source_claim_id)]
        if self._claim_metadata_lifecycle_status(source_claim) is ClaimLifecycleStatus.DELETED:
            raise ValueError("soft-deleted source claims cannot author claim chains")
        for existing in self._claim_chains.values():
            if existing.tenant_id != chain.tenant_id:
                continue
            if existing.chain_id == chain.chain_id:
                raise ValueError("duplicate active claim chain id")
            if (
                existing.source_claim_id == chain.source_claim_id
                and existing.target_claim_id == chain.target_claim_id
                and existing.link_type is chain.link_type
                and existing.source_event_id == chain.source_event_id
            ):
                raise ValueError("duplicate active claim chain")
            if (
                chain.link_type is ClaimChainLinkType.SUPERSEDES
                and existing.link_type is ClaimChainLinkType.SUPERSEDES
                and existing.target_claim_id == chain.target_claim_id
            ):
                raise ValueError("target claim already has an active supersedes link")
            if (
                chain.link_type is ClaimChainLinkType.CONTRADICTS
                and existing.link_type is ClaimChainLinkType.CONTRADICTS
                and {existing.source_claim_id, existing.target_claim_id}
                == {chain.source_claim_id, chain.target_claim_id}
            ):
                raise ValueError("duplicate active unordered contradiction link")
        if chain.link_type is ClaimChainLinkType.SUPERSEDES and self._has_supersession_path(
            tenant_id=chain.tenant_id,
            start_claim_id=chain.target_claim_id,
            target_claim_id=chain.source_claim_id,
        ):
            raise ValueError("active supersession cycle detected")

    def _has_supersession_path(
        self, *, tenant_id: str, start_claim_id: str, target_claim_id: str
    ) -> bool:
        frontier = [start_claim_id]
        visited: set[str] = set()
        while frontier:
            current = frontier.pop()
            if current == target_claim_id:
                return True
            if current in visited:
                continue
            visited.add(current)
            frontier.extend(
                chain.target_claim_id
                for chain in self._claim_chains.values()
                if chain.tenant_id == tenant_id
                and chain.link_type is ClaimChainLinkType.SUPERSEDES
                and chain.source_claim_id == current
            )
        return False

    @staticmethod
    def _claim_metadata_lifecycle_status(claim: Claim) -> ClaimLifecycleStatus:
        status = claim.metadata.get("lifecycle_status") or claim.metadata.get("status")
        if status is None:
            return ClaimLifecycleStatus.ACTIVE
        return ClaimLifecycleStatus(str(status))

    def _validate_claim_owner(self, *, tenant_id: str, owner_type: str, owner_id: str) -> None:
        if owner_type == "candidate_fact" and (tenant_id, owner_id) not in self._candidate_facts:
            raise ValueError("candidate fact owner must exist in the same tenant")
        if owner_type == "citation" and (tenant_id, owner_id) not in self._answer_citations:
            raise ValueError("citation owner must exist in the same tenant")
        if owner_type == "trace" and (tenant_id, owner_id) not in self._query_traces:
            raise ValueError("trace owner must exist in the same tenant")

    async def get_candidate_fact(self, tenant_id: str, fact_id: str) -> CandidateFact | None:
        """Return a candidate fact by tenant and id."""

        return self._candidate_facts.get((tenant_id, fact_id))

    async def record_query_trace(self, trace: QueryTrace) -> None:
        """Persist a query trace envelope."""

        self._query_traces[(trace.tenant_id, trace.trace_id)] = trace

    async def get_query_trace(self, tenant_id: str, trace_id: str) -> QueryTrace | None:
        """Return a stored query trace."""

        return self._query_traces.get((tenant_id, trace_id))

    async def put_answer_citation(self, citation: Citation) -> None:
        """Persist an answer citation and its evidence links."""

        self._answer_citations[(citation.tenant_id, citation.citation_id)] = citation
        for evidence in citation.evidence_links:
            await self.put_evidence_link(evidence)

    async def get_answer_citation(self, tenant_id: str, citation_id: str) -> Citation | None:
        """Return a durable answer citation."""

        return self._answer_citations.get((tenant_id, citation_id))

    async def put_audit_event(self, event: AuditEvent) -> None:
        """Persist an audit event."""

        self._audit_events[(event.tenant_id, event.event_id)] = event

    async def get_audit_event(self, tenant_id: str, event_id: str) -> AuditEvent | None:
        """Return a durable audit event."""

        return self._audit_events.get((tenant_id, event_id))

    @staticmethod
    def _append_unique(index: dict[Any, list[str]], key: Any, value: str) -> None:
        values = index.setdefault(key, [])
        if value not in values:
            values.append(value)

    @staticmethod
    def _validate_embedding_artifact(embedding: EmbeddingArtifact) -> None:
        if embedding.vector is not None and len(embedding.vector) != embedding.dimensions:
            raise ValueError("vector length must match dimensions")
        if embedding.vector is None and embedding.vector_ref is None:
            raise ValueError("either vector or vector_ref is required")

    @staticmethod
    def _cosine_similarity(
        query_vector: Sequence[float], candidate: Sequence[float] | None
    ) -> float:
        if candidate is None:
            return 0.0
        dot = sum(left * right for left, right in zip(query_vector, candidate, strict=True))
        query_norm = math.sqrt(sum(value * value for value in query_vector))
        candidate_norm = math.sqrt(sum(value * value for value in candidate))
        if query_norm == 0.0 or candidate_norm == 0.0:
            return 0.0
        return dot / (query_norm * candidate_norm)


class AsyncDBProvenanceRepository(ProvenanceRepository):
    """Database-backed provenance repository for ingestion receipts and evidence."""

    def __init__(self, pool: Any) -> None:
        super().__init__()
        self.pool = pool

    async def put_document_receipt(self, receipt: DocumentReceipt) -> None:
        source_id = str(
            receipt.metadata.get("source_id")
            or hashlib.sha256(f"{receipt.tenant_id}:{receipt.source_uri}".encode()).hexdigest()
        )
        file_name = str(receipt.metadata.get("title") or receipt.source_uri.rsplit("/", 1)[-1])
        collection = str(receipt.metadata.get("collection") or "general")
        async with _acquire_connection(self.pool) as conn:
            async with _maybe_transaction(conn):
                stored_checksum = await conn.fetchval(
                    "SELECT hash_sha256 FROM rag_documents WHERE tenant_id=$1 AND id=$2::uuid",
                    receipt.tenant_id,
                    receipt.document_id,
                )
                if stored_checksum is not None and stored_checksum != receipt.checksum:
                    raise ValueError("document_id already belongs to a different checksum")
                stored_document_id = await conn.fetchval(
                    """
                    SELECT id FROM rag_documents WHERE tenant_id = $1 AND hash_sha256 = $2
                    """,
                    receipt.tenant_id,
                    receipt.checksum,
                )
                if stored_document_id is None:
                    stored_document_id = await conn.fetchval(
                        """
                        WITH inserted AS (
                            INSERT INTO rag_documents (
                                id, tenant_id, hash_sha256, file_name, file_path, mime_type,
                                collection, title, ingestion_status, metadata
                            ) VALUES (
                                $1::uuid, $2, $3, $4, $5, $6, $7, $8, $9, $10::jsonb
                            )
                            ON CONFLICT (tenant_id, hash_sha256) DO UPDATE SET
                                hash_sha256 = EXCLUDED.hash_sha256
                            RETURNING id
                        )
                        SELECT id FROM inserted
                        UNION ALL
                        SELECT id FROM rag_documents WHERE tenant_id = $2 AND hash_sha256 = $3
                        LIMIT 1
                        """,
                        receipt.document_id,
                        receipt.tenant_id,
                        receipt.checksum,
                        file_name,
                        receipt.source_uri,
                        receipt.mime_type,
                        collection,
                        receipt.metadata.get("title"),
                        receipt.status,
                        json.dumps(receipt.metadata),
                    )
                if stored_document_id is None:
                    raise RuntimeError("failed to resolve persisted document identity")
                durable_receipt = replace(receipt, document_id=str(stored_document_id))
                if durable_receipt.status == "completed":
                    await conn.execute(
                        """
                        UPDATE rag_documents
                        SET ingestion_status = 'completed',
                            updated_at = CURRENT_TIMESTAMP
                        WHERE tenant_id = $1 AND id = $2::uuid
                        """,
                        durable_receipt.tenant_id,
                        durable_receipt.document_id,
                    )
                elif durable_receipt.status == "failed":
                    await conn.execute(
                        """
                        UPDATE rag_documents
                        SET ingestion_status = 'failed',
                            updated_at = CURRENT_TIMESTAMP
                        WHERE tenant_id = $1
                          AND id = $2::uuid
                          AND ingestion_status <> 'completed'
                        """,
                        durable_receipt.tenant_id,
                        durable_receipt.document_id,
                    )
                await conn.execute(
                    """
                    INSERT INTO rag_document_collections (tenant_id, document_id, collection)
                    VALUES ($1, $2::uuid, $3) ON CONFLICT DO NOTHING
                    """,
                    durable_receipt.tenant_id,
                    durable_receipt.document_id,
                    collection,
                )
                await conn.execute(
                    """
                    INSERT INTO rag_document_sources (
                        tenant_id, document_id, source_id, source_kind, canonical_source,
                        file_name, file_path, metadata
                    ) VALUES ($1, $2::uuid, $3, $4, $5, $6, $7, $8::jsonb)
                    ON CONFLICT (tenant_id, document_id, source_id) DO UPDATE SET
                        file_name = COALESCE(rag_document_sources.file_name, EXCLUDED.file_name),
                        file_path = COALESCE(rag_document_sources.file_path, EXCLUDED.file_path),
                        metadata = COALESCE(rag_document_sources.metadata, '{}'::jsonb)
                            || EXCLUDED.metadata
                    """,
                    durable_receipt.tenant_id,
                    durable_receipt.document_id,
                    source_id,
                    str(durable_receipt.metadata.get("source_kind") or "receipt"),
                    durable_receipt.source_uri,
                    file_name,
                    durable_receipt.source_uri,
                    json.dumps(durable_receipt.metadata),
                )
                await conn.execute(
                    """
                    INSERT INTO rag_document_receipts (
                        document_id, tenant_id, source_uri, checksum, mime_type, language,
                        version, status, access_policy_id, object_ref, metadata, created_at,
                        updated_at
                    ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11::jsonb, $12,
                              TIMEZONE('utc', NOW()))
                    ON CONFLICT (tenant_id, document_id) DO UPDATE SET
                        source_uri = EXCLUDED.source_uri,
                        checksum = EXCLUDED.checksum,
                        mime_type = EXCLUDED.mime_type,
                        language = EXCLUDED.language,
                        version = EXCLUDED.version,
                        status = EXCLUDED.status,
                        access_policy_id = EXCLUDED.access_policy_id,
                        object_ref = EXCLUDED.object_ref,
                        metadata = EXCLUDED.metadata,
                        updated_at = EXCLUDED.updated_at
                    """,
                    durable_receipt.document_id,
                    durable_receipt.tenant_id,
                    durable_receipt.source_uri,
                    durable_receipt.checksum,
                    durable_receipt.mime_type,
                    durable_receipt.language,
                    durable_receipt.version,
                    durable_receipt.status,
                    durable_receipt.access_policy_id,
                    durable_receipt.object_ref,
                    json.dumps(durable_receipt.metadata),
                    _db_timestamp_without_timezone(durable_receipt.created_at),
                )
        await super().put_document_receipt(durable_receipt)

    async def get_document_receipt(
        self, tenant_id: str, document_id: str
    ) -> DocumentReceipt | None:
        in_memory = await super().get_document_receipt(tenant_id, document_id)
        if in_memory is not None:
            return in_memory
        async with _acquire_connection(self.pool) as conn:
            row = await conn.fetchrow(
                """
                SELECT document_id, tenant_id, source_uri, checksum, mime_type, language,
                       version, status, access_policy_id, object_ref, metadata, created_at
                FROM rag_document_receipts
                WHERE tenant_id = $1 AND document_id = $2
                """,
                tenant_id,
                document_id,
            )
        return _receipt_from_row(row) if row else None

    async def get_document_receipts_by_checksum(
        self, tenant_id: str, checksum: str
    ) -> list[DocumentReceipt]:
        async with _acquire_connection(self.pool) as conn:
            rows = await conn.fetch(
                """
                SELECT document_id, tenant_id, source_uri, checksum, mime_type, language,
                       version, status, access_policy_id, object_ref, metadata, created_at
                FROM rag_document_receipts
                WHERE tenant_id = $1 AND checksum = $2
                ORDER BY created_at ASC
                """,
                tenant_id,
                checksum,
            )
        receipts = [_receipt_from_row(row) for row in rows]
        return [receipt for receipt in receipts if receipt is not None]

    async def latest_document_receipt_for_checksum(
        self, tenant_id: str, checksum: str
    ) -> DocumentReceipt | None:
        receipts = await self.get_document_receipts_by_checksum(tenant_id, checksum)
        return receipts[-1] if receipts else None

    async def put_page_artifact(self, artifact: PageArtifact) -> None:
        async with _acquire_connection(self.pool) as conn:
            await conn.execute(
                """
                INSERT INTO rag_page_artifacts (
                    tenant_id, artifact_id, document_id, payload, created_at
                ) VALUES ($1, $2, $3::uuid, $4::jsonb, $5)
                ON CONFLICT (tenant_id, artifact_id) DO UPDATE SET
                    document_id = EXCLUDED.document_id,
                    payload = EXCLUDED.payload
                """,
                artifact.tenant_id,
                artifact.artifact_id,
                artifact.document_id,
                json.dumps(_contract_payload(artifact)),
                artifact.created_at,
            )

        await super().put_page_artifact(artifact)

    async def get_page_artifact(self, tenant_id: str, artifact_id: str) -> PageArtifact | None:
        in_memory = await super().get_page_artifact(tenant_id, artifact_id)
        if in_memory is not None:
            return in_memory
        async with _acquire_connection(self.pool) as conn:
            row = await conn.fetchrow(
                """
                SELECT payload
                FROM rag_page_artifacts
                WHERE tenant_id = $1 AND artifact_id = $2
                """,
                tenant_id,
                artifact_id,
            )
        return _page_artifact_from_payload(row["payload"] if row else None)

    async def put_chunk_artifact(self, artifact: ChunkArtifact) -> None:
        occurrence_id = artifact.metadata.get("occurrence_id")
        async with _acquire_connection(self.pool) as conn:
            await conn.execute(
                """
                INSERT INTO rag_chunk_artifacts (
                    tenant_id, chunk_id, document_id, occurrence_id, payload, created_at
                ) VALUES ($1, $2, $3::uuid, $4::uuid, $5::jsonb, CURRENT_TIMESTAMP)
                ON CONFLICT (tenant_id, chunk_id) DO UPDATE SET
                    document_id = EXCLUDED.document_id,
                    occurrence_id = EXCLUDED.occurrence_id,
                    payload = EXCLUDED.payload
                """,
                artifact.tenant_id,
                artifact.chunk_id,
                artifact.document_id,
                str(occurrence_id) if occurrence_id else None,
                json.dumps(_contract_payload(artifact)),
            )

        await super().put_chunk_artifact(artifact)

    async def get_chunk_artifact(self, tenant_id: str, chunk_id: str) -> ChunkArtifact | None:
        in_memory = await super().get_chunk_artifact(tenant_id, chunk_id)
        if in_memory is not None:
            return in_memory
        async with _acquire_connection(self.pool) as conn:
            row = await conn.fetchrow(
                """
                SELECT payload
                FROM rag_chunk_artifacts
                WHERE tenant_id = $1 AND chunk_id = $2
                """,
                tenant_id,
                chunk_id,
            )
        return _chunk_artifact_from_payload(row["payload"] if row else None)

    async def upsert_embeddings(self, embeddings: Sequence[EmbeddingArtifact]) -> None:
        async with _acquire_connection(self.pool) as conn:
            for embedding in embeddings:
                content_hash = _required_embedding_metadata(embedding, "content_hash")
                modality = _required_embedding_metadata(embedding, "modality")
                await conn.execute(
                    """
                    INSERT INTO rag_embedding_artifacts (
                        tenant_id, embedding_id, chunk_id, content_hash, provider, model_id,
                        model_revision, dimensions, modality, payload, created_at
                    ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10::jsonb, $11)
                    ON CONFLICT (tenant_id, embedding_id) DO UPDATE SET
                        chunk_id = EXCLUDED.chunk_id,
                        content_hash = EXCLUDED.content_hash,
                        provider = EXCLUDED.provider,
                        model_id = EXCLUDED.model_id,
                        model_revision = EXCLUDED.model_revision,
                        dimensions = EXCLUDED.dimensions,
                        modality = EXCLUDED.modality,
                        payload = EXCLUDED.payload
                    """,
                    embedding.tenant_id,
                    embedding.embedding_id,
                    embedding.chunk_id or embedding.owner_id,
                    content_hash,
                    embedding.provider,
                    embedding.model_id,
                    embedding.version,
                    embedding.dimensions,
                    modality,
                    json.dumps(_contract_payload(embedding)),
                    embedding.created_at,
                )

        await super().upsert_embeddings(embeddings)

    async def get_embeddings_for_owner(
        self,
        *,
        tenant_id: str,
        owner_type: ArtifactKind,
        owner_id: str,
    ) -> list[EmbeddingArtifact]:
        in_memory = await super().get_embeddings_for_owner(
            tenant_id=tenant_id, owner_type=owner_type, owner_id=owner_id
        )
        if in_memory:
            return in_memory
        async with _acquire_connection(self.pool) as conn:
            rows = await conn.fetch(
                """
                SELECT payload
                FROM rag_embedding_artifacts
                WHERE tenant_id = $1
                  AND payload->>'owner_type' = $2
                  AND payload->>'owner_id' = $3
                ORDER BY created_at ASC, embedding_id ASC
                """,
                tenant_id,
                owner_type.value,
                owner_id,
            )
        return [embedding for row in rows if (embedding := _embedding_from_payload(row["payload"]))]

    async def search_embeddings(
        self,
        query_vector: Sequence[float],
        *,
        tenant_id: str,
        model_id: str,
        dimensions: int,
        top_k: int,
        provider: str | None = None,
        model_revision: str | None = None,
        modality: str | None = None,
    ) -> list[EmbeddingSearchMatch]:
        self.assert_query_dimensions(query_vector, expected_dimensions=dimensions)
        identity_key = _embedding_identity_key(
            tenant_id=tenant_id,
            provider=provider,
            model_id=model_id,
            model_revision=model_revision,
            dimensions=dimensions,
            modality=modality,
        )
        async with _acquire_connection(self.pool) as conn:
            rows = await conn.fetch(
                """
                SELECT payload
                FROM rag_embedding_artifacts
                WHERE tenant_id = $1
                  AND provider = $2
                  AND model_id = $3
                  AND model_revision = $4
                  AND dimensions = $5
                  AND modality = $6
                """,
                identity_key[0],
                identity_key[1],
                identity_key[2],
                identity_key[3],
                identity_key[4],
                identity_key[5],
            )
        self.embedding_scan_count += 1
        matches = [
            EmbeddingSearchMatch(
                embedding=embedding,
                score=self._cosine_similarity(query_vector, embedding.vector),
            )
            for row in rows
            if (embedding := _embedding_from_payload(row["payload"])) is not None
            and embedding.vector is not None
        ]
        return sorted(matches, key=lambda match: match.score, reverse=True)[:top_k]

    async def put_evidence_link(self, evidence: EvidenceLink) -> None:
        offsets = evidence.span_offsets
        async with _acquire_connection(self.pool) as conn:
            await conn.execute(
                """
                INSERT INTO rag_evidence_links (
                    tenant_id, evidence_id, owner_type, owner_public_id, document_id,
                    chunk_id, occurrence_id, page_start, page_end, char_start, char_end,
                    weight, extractor_id, model_id, provider, provider_version,
                    citation_label, metadata
                ) VALUES ($1, $2, $3, $4, $5, $6, $7::uuid, $8, $9, $10, $11, $12, $13,
                          $14, $15, $16, $17, $18::jsonb)
                ON CONFLICT (tenant_id, evidence_id) DO UPDATE SET
                    owner_type = EXCLUDED.owner_type,
                    owner_public_id = EXCLUDED.owner_public_id,
                    occurrence_id = EXCLUDED.occurrence_id,
                    page_start = EXCLUDED.page_start,
                    page_end = EXCLUDED.page_end,
                    char_start = EXCLUDED.char_start,
                    char_end = EXCLUDED.char_end,
                    metadata = EXCLUDED.metadata
                """,
                evidence.tenant_id,
                evidence.evidence_id,
                evidence.owner_type.value,
                evidence.owner_id,
                evidence.document_id,
                evidence.chunk_id,
                evidence.occurrence_id,
                offsets.page_start,
                offsets.page_end,
                offsets.char_start,
                offsets.char_end,
                evidence.weight,
                evidence.extractor_id,
                evidence.model_id,
                evidence.provider,
                evidence.provider_version,
                evidence.citation_label,
                json.dumps(evidence.metadata),
            )

        await super().put_evidence_link(evidence)

    async def put_claim(self, claim: Claim) -> None:
        async with _acquire_connection(self.pool) as conn:
            await validate_claim_occurrence_reference(
                conn,
                tenant_id=claim.tenant_id,
                occurrence_id=claim.occurrence_id,
                document_id=claim.source_document_id,
                chunk_id=claim.source_chunk_id,
            )
            await conn.execute(
                """
                INSERT INTO rag_claims (
                    claim_id, tenant_id, claim_text, normalized_claim_text, source_document_id,
                    source_chunk_id, source_span_id, evidence_ids, source_checksum, extractor_id,
                    extractor_version, compiler_model, model_id, provider, provider_version,
                    extraction_strategy, confidence, review_status, supersedes_claim_id,
                    contradicts_claim_id, metadata, created_at, updated_at, occurrence_id
                ) VALUES ($1, $2, $3, $4, $5::uuid, $6::uuid, $7, $8::text[], $9, $10,
                          $11, $12, $13, $14, $15, $16, $17, $18, $19, $20, $21::jsonb,
                          $22, $23, $24::uuid)
                ON CONFLICT (tenant_id, claim_id) DO UPDATE SET
                    claim_text = EXCLUDED.claim_text,
                    normalized_claim_text = EXCLUDED.normalized_claim_text,
                    occurrence_id = EXCLUDED.occurrence_id,
                    evidence_ids = EXCLUDED.evidence_ids,
                    confidence = EXCLUDED.confidence,
                    review_status = EXCLUDED.review_status,
                    supersedes_claim_id = EXCLUDED.supersedes_claim_id,
                    contradicts_claim_id = EXCLUDED.contradicts_claim_id,
                    metadata = EXCLUDED.metadata,
                    updated_at = EXCLUDED.updated_at
                """,
                claim.claim_id,
                claim.tenant_id,
                claim.claim_text,
                claim.normalized_claim_text,
                claim.source_document_id,
                claim.source_chunk_id,
                claim.source_span_id,
                claim.evidence_ids,
                claim.source_checksum,
                claim.extractor_id,
                claim.extractor_version,
                claim.compiler_model,
                claim.model_id,
                claim.provider,
                claim.provider_version,
                claim.extraction_strategy,
                claim.confidence,
                claim.review_status.value,
                claim.supersedes_claim_id,
                claim.contradicts_claim_id,
                json.dumps(claim.metadata),
                claim.created_at,
                claim.updated_at,
                claim.occurrence_id,
            )

        await super().put_claim(claim)

    async def get_claim(self, tenant_id: str, claim_id: str) -> Claim | None:
        in_memory = await super().get_claim(tenant_id, claim_id)
        if in_memory is not None:
            return in_memory
        async with _acquire_connection(self.pool) as conn:
            row = await conn.fetchrow(_claim_select_sql("AND claim_id = $2"), tenant_id, claim_id)
        return _claim_from_row(row)

    async def list_claims(self, tenant_id: str, *, review_status: str | None = None) -> list[Claim]:
        args: list[Any] = [tenant_id]
        where = ""
        if review_status is not None:
            args.append(review_status)
            where = f"AND review_status = ${len(args)}"
        async with _acquire_connection(self.pool) as conn:
            rows = await conn.fetch(_claim_select_sql(where) + " ORDER BY created_at DESC", *args)
        return [claim for row in rows if (claim := _claim_from_row(row)) is not None]

    async def put_claim_chain(self, chain: ClaimChain) -> ClaimChain:
        async with _acquire_connection(self.pool) as conn:
            async with _maybe_transaction(conn):
                return await self._put_claim_chain_db(conn, chain)

    async def _put_claim_chain_db(self, conn: Any, chain: ClaimChain) -> ClaimChain:
        existing = await conn.fetchrow(
            """
                SELECT chain_id, canonical_payload_hash
                FROM rag_claim_chains
                WHERE tenant_id = $1 AND source_event_id = $2
                """,
            chain.tenant_id,
            chain.source_event_id,
        )
        if existing is not None:
            existing_data = dict(existing)
            if existing_data["canonical_payload_hash"] == chain.canonical_payload_hash:
                self._claim_chains_by_event[(chain.tenant_id, chain.source_event_id)] = str(
                    existing_data["chain_id"]
                )
                self._claim_chains[(chain.tenant_id, str(existing_data["chain_id"]))] = chain
                return chain
            raise ValueError("source_event_id replay conflicts with existing claim-chain payload")
        await self._validate_claim_chain_db(conn, chain)
        await conn.execute(
            """
                INSERT INTO rag_claim_chains (
                    tenant_id, chain_id, source_claim_id, target_claim_id, link_type,
                    status_effect, source_type, source_event_id, reviewer_subject_id,
                    confidence, metadata, created_at, updated_at, canonical_payload_hash
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11::jsonb, $12, $13, $14)
                ON CONFLICT DO NOTHING
                """,
            chain.tenant_id,
            chain.chain_id,
            chain.source_claim_id,
            chain.target_claim_id,
            chain.link_type.value,
            chain.status_effect.value,
            chain.source_type.value,
            chain.source_event_id,
            chain.reviewer_subject_id,
            chain.confidence,
            json.dumps(chain.metadata),
            chain.created_at,
            chain.updated_at,
            chain.canonical_payload_hash,
        )
        replay = await conn.fetchrow(
            """
                SELECT chain_id, canonical_payload_hash
                FROM rag_claim_chains
                WHERE tenant_id = $1 AND source_event_id = $2
                """,
            chain.tenant_id,
            chain.source_event_id,
        )
        if replay is not None:
            replay_data = dict(replay)
            if replay_data["canonical_payload_hash"] != chain.canonical_payload_hash:
                raise ValueError(
                    "source_event_id replay conflicts with existing claim-chain payload"
                )
        self._claim_chains[(chain.tenant_id, chain.chain_id)] = chain
        self._claim_chains_by_event[(chain.tenant_id, chain.source_event_id)] = chain.chain_id
        return chain

    async def create_audited_claim_chain(
        self,
        *,
        tenant_id: str,
        source_claim_id: str,
        target_claim_id: str,
        link_type: str,
        source_type: str,
        source_event_id: str,
        reviewer_subject_id: str | None = None,
        reason: str,
        confidence: float | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ClaimChain:
        workflow_metadata = {"reason": reason, **dict(metadata or {})}
        chain = ClaimChain.create(
            tenant_id=tenant_id,
            source_claim_id=source_claim_id,
            target_claim_id=target_claim_id,
            link_type=link_type,
            source_type=source_type,
            source_event_id=source_event_id,
            reviewer_subject_id=reviewer_subject_id,
            confidence=confidence,
            metadata=workflow_metadata,
        )
        async with _acquire_connection(self.pool) as conn:
            async with _maybe_transaction(conn):
                persisted = await self._put_claim_chain_db(conn, chain)
                await conn.execute(
                    """
                    INSERT INTO rag_audit_events (
                        event_id, tenant_id, actor, action, resource_type, resource_id,
                        outcome, metadata, created_at
                    ) VALUES ($1, $2, $3, $4, 'answer', $5, $6, $7::jsonb, $8)
                    ON CONFLICT (tenant_id, event_id) DO NOTHING
                    """,
                    _claim_chain_audit_event_id(source_event_id),
                    tenant_id,
                    reviewer_subject_id or "system",
                    f"claim_chain.{persisted.link_type.value}",
                    persisted.chain_id,
                    persisted.status_effect.value,
                    json.dumps(
                        {
                            "contract": "claim-chain-workflow/v1",
                            "source_event_id": source_event_id,
                            "source_claim_id": source_claim_id,
                            "target_claim_id": target_claim_id,
                            "link_type": persisted.link_type.value,
                            "source_type": persisted.source_type.value,
                            "reason": reason,
                            "metadata": dict(metadata or {}),
                        }
                    ),
                    persisted.created_at,
                )
        return persisted

    async def list_claim_chains(
        self,
        tenant_id: str,
        *,
        claim_id: str | None = None,
        link_type: str | None = None,
    ) -> list[ClaimChain]:
        args: list[Any] = [tenant_id]
        where = "WHERE tenant_id = $1"
        if claim_id is not None:
            args.append(claim_id)
            where += f" AND (source_claim_id = ${len(args)} OR target_claim_id = ${len(args)})"
        if link_type is not None:
            parsed_type = ClaimChainLinkType(str(link_type))
            args.append(parsed_type.value)
            where += f" AND link_type = ${len(args)}"
        async with _acquire_connection(self.pool) as conn:
            rows = await conn.fetch(
                f"""
                SELECT tenant_id, chain_id, source_claim_id, target_claim_id, link_type,
                       status_effect, source_type, source_event_id, reviewer_subject_id,
                       confidence, metadata, created_at, updated_at, canonical_payload_hash
                FROM rag_claim_chains
                {where}
                ORDER BY created_at DESC, chain_id ASC
                """,
                *args,
            )
        return [chain for row in rows if (chain := _claim_chain_from_row(row)) is not None]

    async def invalidate_claim_administratively(
        self,
        *,
        tenant_id: str,
        target_claim_id: str,
        source_event_id: str,
        reviewer_subject_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ClaimLifecycleStatus:
        async with _acquire_connection(self.pool) as conn:
            async with _maybe_transaction(conn):
                if not await self._claim_exists(
                    conn, tenant_id=tenant_id, claim_id=target_claim_id
                ):
                    raise ValueError("target claim must exist in the same tenant")
                await conn.execute(
                    """
                    UPDATE rag_claims
                    SET metadata = COALESCE(metadata, '{}'::jsonb) || $3::jsonb,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE tenant_id = $1 AND claim_id = $2
                    """,
                    tenant_id,
                    target_claim_id,
                    json.dumps({"lifecycle_status": ClaimLifecycleStatus.INVALIDATED.value}),
                )
                await conn.execute(
                    """
                INSERT INTO rag_audit_events (
                    event_id, tenant_id, actor, action, resource_type, resource_id, outcome, metadata
                ) VALUES ($1, $2, $3, 'claim_invalidated', 'answer', $4, 'invalidated', $5::jsonb)
                ON CONFLICT (tenant_id, event_id) DO NOTHING
                """,
                    source_event_id,
                    tenant_id,
                    reviewer_subject_id or "system",
                    target_claim_id,
                    json.dumps(
                        {
                            "contract": "claim-chain-admin-invalidation/v1",
                            "metadata": dict(metadata or {}),
                        }
                    ),
                )
        self._claim_lifecycle_overrides[(tenant_id, target_claim_id)] = (
            ClaimLifecycleStatus.INVALIDATED
        )
        return ClaimLifecycleStatus.INVALIDATED

    async def derive_claim_lifecycle_status(
        self, *, tenant_id: str, claim_id: str
    ) -> ClaimLifecycleStatus:
        async with _acquire_connection(self.pool) as conn:
            candidates = [
                await self._claim_lifecycle_status_db(conn, tenant_id=tenant_id, claim_id=claim_id)
            ]
        override = self._claim_lifecycle_overrides.get((tenant_id, claim_id))
        if override is not None:
            candidates.append(override)
        for chain in await self.list_claim_chains(tenant_id, claim_id=claim_id):
            if chain.link_type is ClaimChainLinkType.CONTRADICTS and claim_id in {
                chain.source_claim_id,
                chain.target_claim_id,
            }:
                candidates.append(ClaimLifecycleStatus.DISPUTED)
            elif chain.target_claim_id == claim_id:
                candidates.append(chain.status_effect)
        return max(candidates, key=_lifecycle_precedence)

    async def link_claim_to_owner(
        self,
        *,
        tenant_id: str,
        claim_id: str,
        owner_type: str,
        owner_id: str,
        link_type: str = "supports",
        weight: float = 1.0,
        metadata: Mapping[str, Any] | None = None,
        link_id: str | None = None,
    ) -> ClaimLink:
        async with _acquire_connection(self.pool) as conn:
            if not await self._claim_exists(conn, tenant_id=tenant_id, claim_id=claim_id):
                raise ValueError("claim must exist in the same tenant before linking")
            if not await self._claim_owner_exists(
                conn, tenant_id=tenant_id, owner_type=owner_type, owner_id=owner_id
            ):
                raise ValueError(f"{owner_type} owner must exist in the same tenant")
            stable_link_id = link_id or ":".join(
                ["claim-link", tenant_id, owner_type, owner_id, claim_id, link_type]
            )
            link = ClaimLink(
                link_id=stable_link_id,
                tenant_id=tenant_id,
                owner_type=owner_type,
                owner_id=owner_id,
                claim_id=claim_id,
                link_type=link_type,
                weight=weight,
                metadata=dict(metadata or {}),
            )
            self._claim_links[(tenant_id, stable_link_id)] = link
            self._append_unique(
                self._claim_links_by_owner, (tenant_id, owner_type, owner_id), stable_link_id
            )
            self._append_unique(self._claim_links_by_claim, (tenant_id, claim_id), stable_link_id)
            await conn.execute(
                """
                INSERT INTO rag_claim_links (
                    link_id, tenant_id, owner_type, owner_id, public_claim_id, link_type, weight,
                    metadata, created_at
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8::jsonb, $9)
                ON CONFLICT (tenant_id, link_id) DO UPDATE SET
                    weight = EXCLUDED.weight,
                    metadata = EXCLUDED.metadata
                """,
                link.link_id,
                link.tenant_id,
                link.owner_type,
                link.owner_id,
                link.claim_id,
                link.link_type,
                link.weight,
                json.dumps(link.metadata),
                link.created_at,
            )
        return link

    async def evidence_for_owner(
        self,
        *,
        tenant_id: str,
        owner_type: ArtifactKind,
        owner_id: str,
    ) -> list[EvidenceLink]:
        in_memory = await super().evidence_for_owner(
            tenant_id=tenant_id, owner_type=owner_type, owner_id=owner_id
        )
        if in_memory:
            return in_memory
        async with _acquire_connection(self.pool) as conn:
            rows = await conn.fetch(
                """
                SELECT evidence_id, tenant_id, owner_type, owner_public_id, document_id, chunk_id,
                       occurrence_id, page_start, page_end, char_start, char_end, weight, extractor_id,
                       model_id, provider, provider_version, citation_label, metadata, created_at
                FROM rag_evidence_links
                WHERE tenant_id = $1 AND owner_type = $2 AND owner_public_id = $3
                ORDER BY created_at ASC, evidence_id ASC
                """,
                tenant_id,
                owner_type.value,
                owner_id,
            )
        return [evidence for row in rows if (evidence := _evidence_from_row(row)) is not None]

    async def put_candidate_fact(self, fact: CandidateFact) -> None:
        async with _acquire_connection(self.pool) as conn:
            async with _maybe_transaction(conn):
                await conn.execute(
                    """
                    INSERT INTO rag_candidate_facts (
                        tenant_id, fact_id, document_id, chunk_id, subject, predicate, object_value,
                        confidence, extractor_id, status, occurrence_id, owner_id, fact_text,
                        evidence_ids, metadata, created_at, updated_at
                    ) VALUES (
                        $1, $2::uuid, $3::uuid, $4::uuid, $5, $6, $7, $8, $9,
                        'candidate_pending', $10::uuid, $11, $12, $13::text[], $14::jsonb, $15,
                        CURRENT_TIMESTAMP
                    )
                    ON CONFLICT (tenant_id, fact_id) DO UPDATE SET
                        document_id = EXCLUDED.document_id,
                        chunk_id = EXCLUDED.chunk_id,
                        subject = EXCLUDED.subject,
                        predicate = EXCLUDED.predicate,
                        object_value = EXCLUDED.object_value,
                        confidence = EXCLUDED.confidence,
                        extractor_id = EXCLUDED.extractor_id,
                        occurrence_id = EXCLUDED.occurrence_id,
                        owner_id = EXCLUDED.owner_id,
                        fact_text = EXCLUDED.fact_text,
                        evidence_ids = EXCLUDED.evidence_ids,
                        metadata = EXCLUDED.metadata,
                        updated_at = EXCLUDED.updated_at
                    """,
                    fact.tenant_id,
                    fact.fact_id,
                    fact.document_id,
                    _fact_chunk_id(fact),
                    fact.subject or fact.fact_text,
                    fact.predicate or "unknown",
                    fact.object_value or fact.fact_text,
                    fact.confidence,
                    fact.extractor_id,
                    fact.occurrence_id,
                    fact.owner_id,
                    fact.fact_text,
                    [evidence.evidence_id for evidence in fact.evidence_links],
                    json.dumps(_candidate_fact_payload(fact)),
                    fact.created_at,
                )

        await super().put_candidate_fact(fact)

    async def get_candidate_fact(self, tenant_id: str, fact_id: str) -> CandidateFact | None:
        in_memory = await super().get_candidate_fact(tenant_id, fact_id)
        if in_memory is not None:
            return in_memory
        async with _acquire_connection(self.pool) as conn:
            row = await conn.fetchrow(
                """
                SELECT fact_id, tenant_id, document_id, chunk_id, subject, predicate, object_value,
                       confidence, extractor_id, occurrence_id, owner_id, fact_text, evidence_ids,
                       metadata, created_at
                FROM rag_candidate_facts
                WHERE tenant_id = $1 AND fact_id = $2::uuid
                """,
                tenant_id,
                fact_id,
            )
        return _candidate_fact_from_row(row)

    async def put_answer_citation(self, citation: Citation) -> None:
        trace_id = citation.metadata.get("trace_id")
        async with _acquire_connection(self.pool) as conn:
            async with _maybe_transaction(conn):
                await conn.execute(
                    """
                    INSERT INTO rag_answer_citations (
                        tenant_id, citation_id, query_trace_id, citation_label, text_snippet,
                        span_start, span_end, metadata, occurrence_id, document_id, chunk_id,
                        label, trace_id, evidence_ids, created_at
                    ) VALUES (
                        $1, $2, $3, $4, $5, $6, $7, $8::jsonb, $9::uuid, $10::uuid,
                        $11::uuid, $12, $13, $14::text[], $15
                    )
                    ON CONFLICT (tenant_id, citation_id) DO UPDATE SET
                        query_trace_id = EXCLUDED.query_trace_id,
                        citation_label = EXCLUDED.citation_label,
                        text_snippet = EXCLUDED.text_snippet,
                        span_start = EXCLUDED.span_start,
                        span_end = EXCLUDED.span_end,
                        metadata = EXCLUDED.metadata,
                        occurrence_id = EXCLUDED.occurrence_id,
                        document_id = EXCLUDED.document_id,
                        chunk_id = EXCLUDED.chunk_id,
                        label = EXCLUDED.label,
                        trace_id = EXCLUDED.trace_id,
                        evidence_ids = EXCLUDED.evidence_ids
                    """,
                    citation.tenant_id,
                    citation.citation_id,
                    str(trace_id) if trace_id else None,
                    citation.label,
                    citation.quoted_text,
                    citation.page_range.page_start,
                    citation.page_range.page_end,
                    json.dumps(_citation_payload(citation)),
                    citation.occurrence_id,
                    citation.document_id,
                    citation.chunk_id,
                    citation.label,
                    str(trace_id) if trace_id else None,
                    [evidence.evidence_id for evidence in citation.evidence_links],
                    citation.created_at,
                )

        await super().put_answer_citation(citation)

    async def get_answer_citation(self, tenant_id: str, citation_id: str) -> Citation | None:
        in_memory = await super().get_answer_citation(tenant_id, citation_id)
        if in_memory is not None:
            return in_memory
        async with _acquire_connection(self.pool) as conn:
            row = await conn.fetchrow(
                """
                SELECT citation_id, tenant_id, label, citation_label, evidence_ids, document_id,
                       chunk_id, occurrence_id, span_start, span_end, text_snippet, metadata,
                       created_at
                FROM rag_answer_citations
                WHERE tenant_id = $1 AND citation_id = $2
                """,
                tenant_id,
                citation_id,
            )
        return _citation_from_row(row)

    async def record_query_trace(self, trace: QueryTrace) -> None:
        payload = _query_trace_payload(trace)
        async with _acquire_connection(self.pool) as conn:
            async with _maybe_transaction(conn):
                existing = await conn.fetchrow(
                    """
                    SELECT id
                    FROM rag_query_traces
                    WHERE tenant_id = $1 AND trace_id = $2
                    ORDER BY created_at DESC
                    LIMIT 1
                    """,
                    trace.tenant_id,
                    trace.trace_id,
                )
                if existing is None:
                    await conn.execute(
                        """
                        INSERT INTO rag_query_traces (
                            trace_id, tenant_id, query_text, collection, top_k, results_json,
                            provider_metadata, created_at
                        ) VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7::jsonb, $8)
                        """,
                        trace.trace_id,
                        trace.tenant_id,
                        trace.query,
                        trace.metadata.get("collection"),
                        int(trace.metadata.get("top_k") or 10),
                        json.dumps(
                            {
                                "steps": payload["steps"],
                                "citations": payload["citations"],
                            }
                        ),
                        json.dumps(
                            {
                                "metadata": payload["metadata"],
                                "payload": payload,
                            }
                        ),
                        trace.created_at,
                    )
                    return
                await conn.execute(
                    """
                    UPDATE rag_query_traces
                    SET query_text = $3,
                        collection = $4,
                        top_k = $5,
                        results_json = $6::jsonb,
                        provider_metadata = $7::jsonb
                    WHERE id = $8 AND tenant_id = $1 AND trace_id = $2
                    """,
                    trace.tenant_id,
                    trace.trace_id,
                    trace.query,
                    trace.metadata.get("collection"),
                    int(trace.metadata.get("top_k") or 10),
                    json.dumps(
                        {
                            "steps": payload["steps"],
                            "citations": payload["citations"],
                        }
                    ),
                    json.dumps({"metadata": payload["metadata"], "payload": payload}),
                    existing["id"],
                )

        await super().record_query_trace(trace)

    async def get_query_trace(self, tenant_id: str, trace_id: str) -> QueryTrace | None:
        in_memory = await super().get_query_trace(tenant_id, trace_id)
        if in_memory is not None:
            return in_memory
        async with _acquire_connection(self.pool) as conn:
            row = await conn.fetchrow(
                """
                SELECT trace_id, tenant_id, query_text, results_json, provider_metadata, created_at
                FROM rag_query_traces
                WHERE tenant_id = $1 AND trace_id = $2
                ORDER BY created_at DESC
                LIMIT 1
                """,
                tenant_id,
                trace_id,
            )
        return _query_trace_from_row(row)

    async def put_audit_event(self, event: AuditEvent) -> None:
        async with _acquire_connection(self.pool) as conn:
            await conn.execute(
                """
                INSERT INTO rag_audit_events (
                    event_id, tenant_id, actor, action, resource_type, resource_id, outcome,
                    metadata, created_at
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8::jsonb, $9)
                ON CONFLICT (tenant_id, event_id) DO UPDATE SET
                    actor = EXCLUDED.actor,
                    action = EXCLUDED.action,
                    resource_type = EXCLUDED.resource_type,
                    resource_id = EXCLUDED.resource_id,
                    outcome = EXCLUDED.outcome,
                    metadata = EXCLUDED.metadata
                """,
                event.event_id,
                event.tenant_id,
                event.actor,
                event.action,
                event.resource_type.value,
                event.resource_id,
                event.outcome,
                json.dumps({"payload": _audit_event_payload(event), **dict(event.metadata)}),
                event.created_at,
            )

        await super().put_audit_event(event)

    async def get_audit_event(self, tenant_id: str, event_id: str) -> AuditEvent | None:
        in_memory = await super().get_audit_event(tenant_id, event_id)
        if in_memory is not None:
            return in_memory
        async with _acquire_connection(self.pool) as conn:
            row = await conn.fetchrow(
                """
                SELECT event_id, tenant_id, actor, action, resource_type, resource_id, outcome,
                       metadata, created_at
                FROM rag_audit_events
                WHERE tenant_id = $1 AND event_id = $2
                """,
                tenant_id,
                event_id,
            )
        return _audit_event_from_row(row)

    async def _claim_exists(self, conn: Any, *, tenant_id: str, claim_id: str) -> bool:
        if (tenant_id, claim_id) in self._claims:
            return True
        row = await conn.fetchrow(
            "SELECT 1 FROM rag_claims WHERE tenant_id = $1 AND claim_id = $2",
            tenant_id,
            claim_id,
        )
        return row is not None

    async def _claim_owner_exists(
        self, conn: Any, *, tenant_id: str, owner_type: str, owner_id: str
    ) -> bool:
        if owner_type == "candidate_fact" and (tenant_id, owner_id) in self._candidate_facts:
            return True
        if owner_type == "citation" and (tenant_id, owner_id) in self._answer_citations:
            return True
        if owner_type == "trace" and (tenant_id, owner_id) in self._query_traces:
            return True
        owner_queries = {
            "candidate_fact": "SELECT 1 FROM rag_candidate_facts WHERE tenant_id = $1 AND fact_id = $2",
            "citation": "SELECT 1 FROM rag_answer_citations WHERE tenant_id = $1 AND citation_id = $2",
            "trace": "SELECT 1 FROM rag_query_traces WHERE tenant_id = $1 AND trace_id = $2",
        }
        query = owner_queries.get(owner_type)
        if query is None:
            return True
        row = await conn.fetchrow(query, tenant_id, owner_id)
        return row is not None

    async def _validate_claim_chain_db(self, conn: Any, chain: ClaimChain) -> None:
        if not await self._claim_exists(
            conn, tenant_id=chain.tenant_id, claim_id=chain.source_claim_id
        ):
            raise ValueError("source claim must exist in the same tenant")
        if not await self._claim_exists(
            conn, tenant_id=chain.tenant_id, claim_id=chain.target_claim_id
        ):
            raise ValueError("target claim must exist in the same tenant")
        source_status = await self._claim_lifecycle_status_db(
            conn, tenant_id=chain.tenant_id, claim_id=chain.source_claim_id
        )
        if source_status is ClaimLifecycleStatus.DELETED:
            raise ValueError("soft-deleted source claims cannot author claim chains")
        duplicate_id = await conn.fetchrow(
            """
            SELECT 1 FROM rag_claim_chains
            WHERE tenant_id = $1 AND chain_id = $2
            """,
            chain.tenant_id,
            chain.chain_id,
        )
        if duplicate_id is not None:
            raise ValueError("duplicate active claim chain id")
        duplicate_link = await conn.fetchrow(
            """
            SELECT 1 FROM rag_claim_chains
            WHERE tenant_id = $1
              AND source_claim_id = $2
              AND target_claim_id = $3
              AND link_type = $4
              AND source_event_id = $5
            """,
            chain.tenant_id,
            chain.source_claim_id,
            chain.target_claim_id,
            chain.link_type.value,
            chain.source_event_id,
        )
        if duplicate_link is not None:
            raise ValueError("duplicate active claim chain")
        if chain.link_type is ClaimChainLinkType.SUPERSEDES:
            duplicate_supersedes = await conn.fetchrow(
                """
                SELECT 1 FROM rag_claim_chains
                WHERE tenant_id = $1 AND target_claim_id = $2 AND link_type = 'supersedes'
                """,
                chain.tenant_id,
                chain.target_claim_id,
            )
            if duplicate_supersedes is not None:
                raise ValueError("target claim already has an active supersedes link")
            supersession_cycle = await conn.fetchrow(
                """
                WITH RECURSIVE supersession_path(claim_id) AS (
                    SELECT $2::TEXT
                    UNION ALL
                    SELECT chain.target_claim_id
                    FROM rag_claim_chains chain
                    JOIN supersession_path path ON chain.source_claim_id = path.claim_id
                    WHERE chain.tenant_id = $1 AND chain.link_type = 'supersedes'
                )
                SELECT 1 FROM supersession_path WHERE claim_id = $3
                """,
                chain.tenant_id,
                chain.target_claim_id,
                chain.source_claim_id,
            )
            if supersession_cycle is not None:
                raise ValueError("active supersession cycle detected")
        if chain.link_type is ClaimChainLinkType.CONTRADICTS:
            duplicate_contradiction = await conn.fetchrow(
                """
                SELECT 1 FROM rag_claim_chains
                WHERE tenant_id = $1
                  AND link_type = 'contradicts'
                  AND (
                      (source_claim_id = $2 AND target_claim_id = $3) OR
                      (source_claim_id = $3 AND target_claim_id = $2)
                  )
                """,
                chain.tenant_id,
                chain.source_claim_id,
                chain.target_claim_id,
            )
            if duplicate_contradiction is not None:
                raise ValueError("duplicate active unordered contradiction link")

    async def _claim_lifecycle_status_db(
        self, conn: Any, *, tenant_id: str, claim_id: str
    ) -> ClaimLifecycleStatus:
        claim = self._claims.get((tenant_id, claim_id))
        if claim is not None:
            return self._claim_metadata_lifecycle_status(claim)
        row = await conn.fetchrow(
            "SELECT metadata FROM rag_claims WHERE tenant_id = $1 AND claim_id = $2",
            tenant_id,
            claim_id,
        )
        if row is None:
            raise ValueError("claim must exist in the same tenant")
        metadata = dict(row).get("metadata") or {}
        if isinstance(metadata, str):
            metadata = json.loads(metadata)
        status = metadata.get("lifecycle_status") or metadata.get("status")
        if status is None:
            return ClaimLifecycleStatus.ACTIVE
        return ClaimLifecycleStatus(str(status))

    async def claims_for_owner(
        self, *, tenant_id: str, owner_type: str, owner_id: str
    ) -> list[Claim]:
        in_memory = await super().claims_for_owner(
            tenant_id=tenant_id, owner_type=owner_type, owner_id=owner_id
        )
        if in_memory:
            return in_memory
        async with _acquire_connection(self.pool) as conn:
            rows = await conn.fetch(
                _claim_select_sql(
                    "AND claim_id IN ("
                    "SELECT public_claim_id FROM rag_claim_links WHERE tenant_id = $1 "
                    "AND owner_type = $2 AND owner_id = $3)"
                ),
                tenant_id,
                owner_type,
                owner_id,
            )
        return [claim for row in rows if (claim := _claim_from_row(row)) is not None]


@asynccontextmanager
async def _acquire_connection(pool: Any):
    acquire = getattr(pool, "acquire", None)
    if acquire is None:
        yield pool
        return
    async with acquire() as conn:
        yield conn


@asynccontextmanager
async def _maybe_transaction(conn: Any):
    transaction = getattr(conn, "transaction", None)
    if transaction is None:
        with nullcontext():
            yield
        return
    async with transaction():
        yield


def _claim_chain_audit_event_id(source_event_id: str) -> str:
    return f"claim-chain-audit:{source_event_id}"


def _contract_payload(value: Any) -> dict[str, Any]:
    raw = asdict(value) if is_dataclass(value) else dict(value)  # type: ignore[arg-type]
    ready = _json_ready(raw)
    return cast(dict[str, Any], ready)


def _json_ready(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return [_json_ready(item) for item in value]
    return value


def _json_payload(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, str):
        loaded = json.loads(value)
        return dict(loaded) if isinstance(loaded, Mapping) else {}
    return dict(value)


def _parse_created_at(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        return datetime.fromisoformat(value)
    return datetime.utcnow()


def _db_timestamp_without_timezone(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value
    return value.astimezone(UTC).replace(tzinfo=None)


def _page_artifact_from_payload(payload: Any) -> PageArtifact | None:
    data = _json_payload(payload)
    if not data:
        return None
    return PageArtifact(
        artifact_id=str(data["artifact_id"]),
        tenant_id=str(data["tenant_id"]),
        document_id=str(data["document_id"]),
        page_number=int(data["page_number"]),
        parser=str(data["parser"]),
        ocr_engine=str(data["ocr_engine"]),
        layout_json=dict(data.get("layout_json") or {}),
        ocr_confidence=data.get("ocr_confidence"),
        bbox_map=dict(data.get("bbox_map") or {}),
        text_ref=data.get("text_ref"),
        image_ref=data.get("image_ref"),
        created_at=_parse_created_at(data.get("created_at")),
        metadata=dict(data.get("metadata") or {}),
    )


def _chunk_artifact_from_payload(payload: Any) -> ChunkArtifact | None:
    data = _json_payload(payload)
    if not data:
        return None
    return ChunkArtifact(
        chunk_id=str(data["chunk_id"]),
        tenant_id=str(data["tenant_id"]),
        document_id=str(data["document_id"]),
        page_range=PageRange.from_dict(data["page_range"]),
        heading_path=[str(item) for item in data.get("heading_path") or []],
        family=ChunkFamily(str(data["family"])),
        text=str(data["text"]),
        span_offsets=SpanOffsets.from_dict(data["span_offsets"]),
        token_count=int(data["token_count"]),
        content_hash=str(data["content_hash"]),
        parent_chunk_id=data.get("parent_chunk_id"),
        metadata=dict(data.get("metadata") or {}),
    )


def _embedding_from_payload(payload: Any) -> EmbeddingArtifact | None:
    data = _json_payload(payload)
    if not data:
        return None
    return EmbeddingArtifact(
        embedding_id=str(data["embedding_id"]),
        owner_type=ArtifactKind(str(data["owner_type"])),
        owner_id=str(data["owner_id"]),
        tenant_id=str(data["tenant_id"]),
        model_id=str(data["model_id"]),
        dimensions=int(data["dimensions"]),
        normalized=bool(data["normalized"]),
        provider=str(data["provider"]),
        version=str(data["version"]),
        created_at=_parse_created_at(data.get("created_at")),
        document_id=data.get("document_id"),
        chunk_id=data.get("chunk_id"),
        vector=list(data["vector"]) if data.get("vector") is not None else None,
        vector_ref=data.get("vector_ref"),
        metadata=dict(data.get("metadata") or {}),
    )


def _required_embedding_metadata(embedding: EmbeddingArtifact, key: str) -> str:
    value = embedding.metadata.get(key)
    if not value:
        raise ValueError(
            f"embedding artifact {embedding.embedding_id} must include metadata['{key}'] "
            "for tenant-safe reuse; repository will not infer it"
        )
    return str(value)


def _embedding_identity_key(
    *,
    tenant_id: str,
    provider: str | None,
    model_id: str,
    model_revision: str | None,
    dimensions: int,
    modality: str | None,
) -> tuple[str, str, str, str, int, str]:
    normalized_provider = str(provider or "").strip()
    normalized_model = str(model_id or "").strip()
    normalized_revision = str(model_revision or "").strip()
    normalized_modality = str(modality or "").strip()
    if not normalized_provider or not normalized_revision or not normalized_modality:
        raise ValueError(
            "embedding search requires provider, model_revision and modality; "
            "legacy model/dimension-only searches are ambiguous"
        )
    if not normalized_model or dimensions <= 0:
        raise ValueError("embedding search requires model_id and positive dimensions")
    return (
        str(tenant_id),
        normalized_provider,
        normalized_model,
        normalized_revision,
        int(dimensions),
        normalized_modality,
    )


def _evidence_from_row(row: Mapping[str, Any] | None) -> EvidenceLink | None:
    if row is None:
        return None
    data = dict(row)
    metadata = _json_payload(data.get("metadata"))
    return EvidenceLink(
        evidence_id=str(data["evidence_id"]),
        tenant_id=str(data["tenant_id"]),
        owner_type=ArtifactKind(str(data["owner_type"])),
        owner_id=str(data.get("owner_public_id") or data.get("owner_id") or ""),
        document_id=str(data["document_id"]),
        chunk_id=str(data["chunk_id"]),
        occurrence_id=str(data["occurrence_id"]) if data.get("occurrence_id") else None,
        span_offsets=SpanOffsets(
            page_start=data.get("page_start"),
            page_end=data.get("page_end"),
            char_start=data.get("char_start"),
            char_end=data.get("char_end"),
        ),
        weight=float(data.get("weight") or 0.0),
        extractor_id=str(data.get("extractor_id") or ""),
        model_id=str(data.get("model_id") or ""),
        provider=str(data.get("provider") or ""),
        provider_version=str(data.get("provider_version") or ""),
        citation_label=str(data.get("citation_label") or ""),
        created_at=_parse_created_at(data.get("created_at")),
        metadata=metadata,
    )


def _candidate_fact_payload(fact: CandidateFact) -> dict[str, Any]:
    payload = _contract_payload(fact)
    payload["evidence_links"] = [_contract_payload(evidence) for evidence in fact.evidence_links]
    return payload


def _fact_chunk_id(fact: CandidateFact) -> str | None:
    if fact.evidence_links:
        return fact.evidence_links[0].chunk_id
    chunk_id = fact.metadata.get("chunk_id")
    return str(chunk_id) if chunk_id else None


def _candidate_fact_from_row(row: Mapping[str, Any] | None) -> CandidateFact | None:
    if row is None:
        return None
    data = dict(row)
    metadata = _json_payload(data.get("metadata"))
    payload_obj = (
        metadata.get("payload") if isinstance(metadata.get("payload"), Mapping) else metadata
    )
    payload = cast(dict[str, Any], payload_obj or {})
    evidence_payloads = payload.get("evidence_links")
    evidence_links = [
        EvidenceLink.from_dict(evidence)
        for evidence in evidence_payloads or []
        if isinstance(evidence, Mapping)
    ]
    return CandidateFact(
        fact_id=str(data["fact_id"]),
        tenant_id=str(data["tenant_id"]),
        document_id=str(data["document_id"]),
        owner_id=str(data.get("owner_id") or payload.get("owner_id") or data["fact_id"]),
        fact_text=str(data.get("fact_text") or payload.get("fact_text") or ""),
        extractor_id=str(data.get("extractor_id") or payload.get("extractor_id") or ""),
        confidence=float(data.get("confidence") or payload.get("confidence") or 0.0),
        subject=data.get("subject"),
        predicate=data.get("predicate"),
        object_value=data.get("object_value"),
        occurrence_id=str(data["occurrence_id"]) if data.get("occurrence_id") else None,
        evidence_links=evidence_links,
        created_at=_parse_created_at(data.get("created_at")),
        metadata=dict(payload.get("metadata") or metadata),
    )


def _citation_payload(citation: Citation) -> dict[str, Any]:
    payload = _contract_payload(citation)
    payload["evidence_links"] = [
        _contract_payload(evidence) for evidence in citation.evidence_links
    ]
    return {"payload": payload, **dict(citation.metadata)}


def _query_trace_payload(trace: QueryTrace) -> dict[str, Any]:
    return {
        "trace_id": trace.trace_id,
        "tenant_id": trace.tenant_id,
        "query": trace.query,
        "steps": [_contract_payload(step) for step in trace.steps],
        "citations": [_contract_payload(citation) for citation in trace.citations],
        "created_at": trace.created_at.isoformat(),
        "metadata": dict(trace.metadata),
    }


def _query_trace_from_row(row: Mapping[str, Any] | None) -> QueryTrace | None:
    if row is None:
        return None
    data = dict(row)
    provider_metadata = _json_payload(data.get("provider_metadata"))
    payload_obj = provider_metadata.get("payload")
    payload = cast(dict[str, Any], payload_obj) if isinstance(payload_obj, Mapping) else {}
    results = _json_payload(data.get("results_json"))
    step_payloads = payload.get("steps") or results.get("steps") or []
    citation_payloads = payload.get("citations") or results.get("citations") or []
    return QueryTrace(
        trace_id=str(data["trace_id"]),
        tenant_id=str(data["tenant_id"]),
        query=str(payload.get("query") or data["query_text"]),
        steps=[
            QueryTraceStep(
                step_id=str(step["step_id"]),
                name=str(step["name"]),
                status=TraceStepStatus(str(step["status"])),
                provider=step.get("provider"),
                duration_ms=float(step.get("duration_ms") or 0.0),
                inputs=dict(step.get("inputs") or {}),
                outputs=dict(step.get("outputs") or {}),
                error=step.get("error"),
            )
            for step in step_payloads
            if isinstance(step, Mapping)
        ],
        citations=[
            Citation.from_dict(citation)
            for citation in citation_payloads
            if isinstance(citation, Mapping)
        ],
        created_at=_parse_created_at(payload.get("created_at") or data.get("created_at")),
        metadata=dict(payload.get("metadata") or provider_metadata.get("metadata") or {}),
    )


def _audit_event_payload(event: AuditEvent) -> dict[str, Any]:
    return _contract_payload(event)


def _audit_event_from_row(row: Mapping[str, Any] | None) -> AuditEvent | None:
    if row is None:
        return None
    data = dict(row)
    metadata = _json_payload(data.get("metadata"))
    payload_obj = metadata.get("payload")
    payload = cast(dict[str, Any], payload_obj) if isinstance(payload_obj, Mapping) else {}
    return AuditEvent(
        event_id=str(data.get("event_id") or payload.get("event_id")),
        tenant_id=str(data.get("tenant_id") or payload.get("tenant_id")),
        actor=str(data.get("actor") or payload.get("actor") or "system"),
        action=str(data.get("action") or payload.get("action") or ""),
        resource_type=ArtifactKind(str(data.get("resource_type") or payload.get("resource_type"))),
        resource_id=str(data.get("resource_id") or payload.get("resource_id") or ""),
        outcome=str(data.get("outcome") or payload.get("outcome") or ""),
        created_at=_parse_created_at(payload.get("created_at") or data.get("created_at")),
        metadata=dict(payload.get("metadata") or metadata),
    )


def _citation_from_row(row: Mapping[str, Any] | None) -> Citation | None:
    if row is None:
        return None
    data = dict(row)
    metadata = _json_payload(data.get("metadata"))
    payload = metadata.get("payload") if isinstance(metadata.get("payload"), Mapping) else None
    if payload is not None:
        return Citation.from_dict(payload)
    return Citation(
        citation_id=str(data["citation_id"]),
        tenant_id=str(data["tenant_id"]),
        label=str(data.get("label") or data.get("citation_label") or ""),
        evidence_links=[],
        document_id=str(data["document_id"]),
        chunk_id=str(data["chunk_id"]),
        occurrence_id=str(data["occurrence_id"]) if data.get("occurrence_id") else None,
        page_range=PageRange(
            page_start=int(data.get("span_start") or 1),
            page_end=int(data.get("span_end") or data.get("span_start") or 1),
        ),
        quoted_text=str(data.get("text_snippet") or ""),
        created_at=_parse_created_at(data.get("created_at")),
        metadata=metadata,
    )


def _receipt_from_row(row: Mapping[str, Any] | None) -> DocumentReceipt | None:
    if row is None:
        return None
    row_data = dict(row)
    metadata = row_data.get("metadata") or {}
    if isinstance(metadata, str):
        metadata = json.loads(metadata)
    created_at = row_data.get("created_at")
    return DocumentReceipt(
        document_id=str(row_data["document_id"]),
        tenant_id=str(row_data["tenant_id"]),
        source_uri=str(row_data["source_uri"]),
        checksum=str(row_data["checksum"]),
        mime_type=str(row_data["mime_type"]),
        language=str(row_data["language"]),
        version=str(row_data["version"]),
        status=str(row_data["status"]),
        access_policy_id=str(row_data["access_policy_id"]),
        object_ref=row_data.get("object_ref"),
        created_at=created_at if isinstance(created_at, datetime) else datetime.utcnow(),
        metadata=dict(metadata),
    )


async def validate_claim_occurrence_reference(
    conn: Any,
    *,
    tenant_id: str,
    occurrence_id: str | None,
    document_id: str | None,
    chunk_id: str | None,
) -> None:
    """Reject provenance that attaches an occurrence to a different source."""
    if occurrence_id is None:
        return
    try:
        from uuid import UUID

        occurrence = UUID(str(occurrence_id))
        document = UUID(str(document_id))
        chunk = UUID(str(chunk_id))
    except (ValueError, TypeError) as exc:
        raise ValueError(
            "occurrence provenance requires valid occurrence, document and chunk IDs"
        ) from exc
    row = await conn.fetchrow(
        """SELECT 1 FROM rag_chunk_occurrences
           WHERE tenant_id = $1 AND id = $2::uuid
             AND document_id = $3::uuid AND chunk_id = $4::uuid""",
        tenant_id,
        occurrence,
        document,
        chunk,
    )
    if row is None:
        raise ValueError("occurrence does not match the claim source in this tenant")


def _claim_select_sql(extra_where: str = "") -> str:
    return f"""
        SELECT claim_id, tenant_id, claim_text, normalized_claim_text, source_document_id,
               source_chunk_id, source_span_id, evidence_ids, source_checksum, extractor_id,
               extractor_version, compiler_model, model_id, provider, provider_version,
               extraction_strategy, confidence, review_status, supersedes_claim_id,
               contradicts_claim_id, metadata, created_at, updated_at, occurrence_id
        FROM rag_claims
        WHERE tenant_id = $1 {extra_where}
    """


def _lifecycle_precedence(status: ClaimLifecycleStatus) -> int:
    order = {
        ClaimLifecycleStatus.ACTIVE: 0,
        ClaimLifecycleStatus.DISPUTED: 1,
        ClaimLifecycleStatus.SUPERSEDED: 2,
        ClaimLifecycleStatus.INVALIDATED: 3,
        ClaimLifecycleStatus.DELETED: 4,
    }
    return order[status]


def _claim_from_row(row: Mapping[str, Any] | None) -> Claim | None:
    if row is None:
        return None
    row_data = dict(row)
    metadata = row_data.get("metadata") or {}
    if isinstance(metadata, str):
        metadata = json.loads(metadata)
    created_at = row_data.get("created_at")
    updated_at = row_data.get("updated_at")
    return Claim(
        claim_id=str(row_data["claim_id"]),
        tenant_id=str(row_data["tenant_id"]),
        claim_text=str(row_data["claim_text"]),
        normalized_claim_text=str(row_data["normalized_claim_text"]),
        source_document_id=str(row_data["source_document_id"]),
        source_chunk_id=str(row_data["source_chunk_id"]),
        source_span_id=str(row_data["source_span_id"]),
        occurrence_id=str(row_data["occurrence_id"]) if row_data.get("occurrence_id") else None,
        evidence_ids=[str(evidence_id) for evidence_id in row_data.get("evidence_ids") or []],
        source_checksum=str(row_data["source_checksum"]),
        extractor_id=str(row_data["extractor_id"]),
        extractor_version=str(row_data["extractor_version"]),
        compiler_model=str(row_data["compiler_model"]),
        model_id=str(row_data["model_id"]),
        provider=str(row_data["provider"]),
        provider_version=str(row_data["provider_version"]),
        extraction_strategy=str(row_data["extraction_strategy"]),
        confidence=float(row_data["confidence"]),
        review_status=ClaimReviewStatus(str(row_data["review_status"])),
        supersedes_claim_id=row_data.get("supersedes_claim_id"),
        contradicts_claim_id=row_data.get("contradicts_claim_id"),
        metadata=dict(metadata),
        created_at=created_at if isinstance(created_at, datetime) else datetime.utcnow(),
        updated_at=updated_at if isinstance(updated_at, datetime) else datetime.utcnow(),
    )


def _claim_chain_from_row(row: Mapping[str, Any] | None) -> ClaimChain | None:
    if row is None:
        return None
    row_data = dict(row)
    metadata = row_data.get("metadata") or {}
    if isinstance(metadata, str):
        metadata = json.loads(metadata)
    created_at = row_data.get("created_at")
    updated_at = row_data.get("updated_at")
    return ClaimChain(
        chain_id=str(row_data["chain_id"]),
        tenant_id=str(row_data["tenant_id"]),
        source_claim_id=str(row_data["source_claim_id"]),
        target_claim_id=str(row_data["target_claim_id"]),
        link_type=ClaimChainLinkType(str(row_data["link_type"])),
        status_effect=ClaimLifecycleStatus(str(row_data["status_effect"])),
        source_type=ClaimChainSourceType(str(row_data["source_type"])),
        source_event_id=str(row_data["source_event_id"]),
        reviewer_subject_id=row_data.get("reviewer_subject_id"),
        confidence=row_data.get("confidence"),
        metadata=dict(metadata),
        created_at=created_at if isinstance(created_at, datetime) else datetime.utcnow(),
        updated_at=updated_at if isinstance(updated_at, datetime) else datetime.utcnow(),
        canonical_payload_hash=str(row_data["canonical_payload_hash"]),
    )


def migrate_legacy_rag_records(
    *,
    documents: Iterable[Mapping[str, Any]],
    parent_chunks: Iterable[Mapping[str, Any]],
    child_chunks: Iterable[Mapping[str, Any]],
) -> ProvenanceMigrationResult:
    """Convert existing ``rag_*`` row shapes into provenance contract artifacts.

    This deterministic fake harness mirrors ``rag_migrate_existing_to_provenance``
    for tests where PostgreSQL/pgvector is unavailable.
    """

    child_rows = list(child_chunks)
    document_receipts = [_document_receipt_from_legacy(row) for row in documents]
    page_artifacts = _page_artifacts_from_legacy(child_rows)
    parent_artifacts = [_parent_chunk_artifact_from_legacy(row) for row in parent_chunks]
    child_artifacts = [_child_chunk_artifact_from_legacy(row) for row in child_rows]
    embeddings = _embedding_artifacts_from_legacy(child_rows)
    return ProvenanceMigrationResult(
        document_receipts=document_receipts,
        page_artifacts=page_artifacts,
        chunk_artifacts=[*parent_artifacts, *child_artifacts],
        embedding_artifacts=embeddings,
    )


def _document_receipt_from_legacy(row: Mapping[str, Any]) -> DocumentReceipt:
    metadata = dict(row.get("metadata") or {})
    return DocumentReceipt(
        document_id=str(row["id"]),
        tenant_id=str(row["tenant_id"]),
        source_uri=str(row.get("file_path") or row.get("file_name") or row["id"]),
        checksum=str(row["hash_sha256"]),
        mime_type=str(row.get("mime_type") or "application/octet-stream"),
        language=str(metadata.get("language", "unknown")),
        version=str(metadata.get("version", "legacy")),
        status=str(row.get("ingestion_status") or "pending"),
        access_policy_id=str(metadata.get("access_policy_id", "default")),
        object_ref=metadata.get("object_ref"),
        created_at=_datetime_from_row(row, "created_at"),
        metadata=metadata,
    )


def _version_sort_key(version: str) -> tuple[int, str]:
    try:
        return (int(version), version)
    except ValueError:
        return (-1, version)


def _page_artifacts_from_legacy(child_chunks: Iterable[Mapping[str, Any]]) -> list[PageArtifact]:
    artifacts: dict[tuple[str, str, int], PageArtifact] = {}
    for row in child_chunks:
        page = row.get("page")
        if page is None or int(page) < 1:
            continue
        key = (str(row["tenant_id"]), str(row["document_id"]), int(page))
        artifacts.setdefault(
            key,
            PageArtifact(
                artifact_id=f"{row['document_id']}:page:{page}",
                tenant_id=str(row["tenant_id"]),
                document_id=str(row["document_id"]),
                page_number=int(page),
                parser="legacy",
                ocr_engine="legacy",
                created_at=_datetime_from_row(row, "created_at"),
                metadata={"migration_source": "rag_child_chunks"},
            ),
        )
    return list(artifacts.values())


def _parent_chunk_artifact_from_legacy(row: Mapping[str, Any]) -> ChunkArtifact:
    page_start = int(row.get("page_start") or 1)
    page_end = int(row.get("page_end") or page_start)
    section_heading = row.get("section_heading")
    return ChunkArtifact(
        chunk_id=str(row["id"]),
        tenant_id=str(row["tenant_id"]),
        document_id=str(row["document_id"]),
        page_range=PageRange(page_start=page_start, page_end=page_end),
        heading_path=[str(section_heading)] if section_heading else [],
        family=ChunkFamily.PARENT,
        text=str(row["text"]),
        span_offsets=SpanOffsets(page_start=page_start, page_end=page_end),
        token_count=int(row.get("token_count") or 0),
        content_hash=str(row.get("content_hash") or f"legacy-parent:{row['id']}"),
        metadata={**dict(row.get("metadata") or {}), "migration_source": "rag_parent_chunks"},
    )


def _child_chunk_artifact_from_legacy(row: Mapping[str, Any]) -> ChunkArtifact:
    page = int(row.get("page") or 1)
    return ChunkArtifact(
        chunk_id=str(row["id"]),
        tenant_id=str(row["tenant_id"]),
        document_id=str(row["document_id"]),
        page_range=PageRange(page_start=page, page_end=page),
        heading_path=[],
        family=ChunkFamily.CHILD,
        text=str(row["text"]),
        span_offsets=SpanOffsets(
            page_start=page,
            page_end=page,
            char_start=row.get("start_char_offset"),
            char_end=row.get("end_char_offset"),
        ),
        token_count=int(row.get("token_count") or 0),
        content_hash=str(row["content_hash"]),
        parent_chunk_id=str(row["parent_id"]),
        metadata={
            **dict(row.get("metadata") or {}),
            "migration_source": "rag_child_chunks",
            "modality": row.get("modality", "text"),
        },
    )


def _embedding_artifacts_from_legacy(
    child_chunks: Iterable[Mapping[str, Any]],
) -> list[EmbeddingArtifact]:
    embeddings: list[EmbeddingArtifact] = []
    for row in child_chunks:
        metadata = dict(row.get("metadata") or {})
        if row.get("embedding_1024") is not None:
            embeddings.append(
                _embedding_artifact_from_legacy(
                    row,
                    suffix="text",
                    vector_key="embedding_1024",
                    model_id=str(metadata.get("embedding_model", "legacy-text-embedding-1024")),
                    provider=str(metadata.get("embedding_provider", "legacy")),
                    version=str(metadata.get("embedding_version", "legacy")),
                )
            )
        if row.get("image_embedding_1024") is not None:
            embeddings.append(
                _embedding_artifact_from_legacy(
                    row,
                    suffix="image",
                    vector_key="image_embedding_1024",
                    model_id=str(
                        metadata.get("image_embedding_model", "legacy-image-embedding-1024")
                    ),
                    provider=str(metadata.get("image_embedding_provider", "legacy")),
                    version=str(metadata.get("image_embedding_version", "legacy")),
                )
            )
    return embeddings


def _embedding_artifact_from_legacy(
    row: Mapping[str, Any],
    *,
    suffix: str,
    vector_key: str,
    model_id: str,
    provider: str,
    version: str,
) -> EmbeddingArtifact:
    return EmbeddingArtifact(
        embedding_id=f"{row['id']}:legacy:{suffix}:1024",
        owner_type=ArtifactKind.CHUNK,
        owner_id=str(row["id"]),
        tenant_id=str(row["tenant_id"]),
        model_id=model_id,
        dimensions=1024,
        normalized=True,
        provider=provider,
        version=version,
        created_at=_datetime_from_row(row, "created_at"),
        document_id=str(row["document_id"]),
        chunk_id=str(row["id"]),
        vector_ref=f"rag_child_chunks.{vector_key}",
        metadata={"migration_source": f"rag_child_chunks.{vector_key}"},
    )


def _datetime_from_row(row: Mapping[str, Any], key: str) -> datetime:
    value = row.get(key)
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        return datetime.fromisoformat(value)
    return datetime.utcnow()


__all__ = [
    "AuditEvent",
    "CandidateFact",
    "ClaimChain",
    "ClaimLink",
    "EmbeddingSearchMatch",
    "ProvenanceMigrationResult",
    "ProvenanceRepository",
    "migrate_legacy_rag_records",
]

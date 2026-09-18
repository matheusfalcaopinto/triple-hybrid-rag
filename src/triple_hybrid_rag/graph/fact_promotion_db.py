"""PostgreSQL-backed graph fact promotion store.

This adapter persists candidate fact lifecycle state in the existing
``rag_candidate_facts`` table, evidence links in ``rag_evidence_links``, review
lifecycle audit in ``rag_audit_events``, and canonical relations through the
canonical graph writer so graph lifecycle events/provenance stay on the normal
writer path.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5

from triple_hybrid_rag.contracts import ArtifactKind, EvidenceLink
from triple_hybrid_rag.graph.fact_promotion import (
    CandidateFactRecord,
    CandidateFactStatus,
    CanonicalGraphFact,
    PromotionPolicy,
    ReviewAuditRecord,
    canonicalize_fact_term,
    canonicalize_predicate,
)
from triple_hybrid_rag.graph.puppygraph import PostgresCanonicalGraphWriter
from triple_hybrid_rag.tenant import ConnectionBoundPool, TenantContext, TenantScopedPool
from triple_hybrid_rag.types import EntityType, Relation, RelationType


class AsyncPostgresGraphFactStore:
    """Tenant-scoped asyncpg store for graph fact promotion lifecycle."""

    def __init__(
        self,
        pool: Any,
        *,
        canonical_writer: Any | None = None,
        transaction_bound: bool = False,
    ) -> None:
        self.pool = pool if isinstance(pool, TenantScopedPool) else TenantScopedPool(pool)
        self._raw_pool = self.pool.raw_pool if isinstance(self.pool, TenantScopedPool) else pool
        self._custom_canonical_writer = canonical_writer is not None
        self.canonical_writer = canonical_writer or PostgresCanonicalGraphWriter(self._raw_pool)
        self._transaction_bound = transaction_bound

    @asynccontextmanager
    async def transaction(self, tenant_id: str) -> AsyncIterator[AsyncPostgresGraphFactStore]:
        """Yield a store whose operations share one tenant-bound transaction."""

        scoped_pool = self.pool.for_tenant(tenant_id)
        raw_pool = scoped_pool.raw_pool
        scoped_tenant_id = scoped_pool.tenant_id or tenant_id
        bind_writer = getattr(self.canonical_writer, "bind_pool", None)
        if callable(bind_writer):
            canonical_writer_factory = bind_writer
        elif self._custom_canonical_writer:
            raise TypeError("transactional canonical writer must implement bind_pool(pool)")
        else:
            canonical_writer_factory = PostgresCanonicalGraphWriter
        async with raw_pool.acquire() as conn:
            async with TenantContext(scoped_tenant_id).bind_connection(conn):
                bound_pool = ConnectionBoundPool(conn)
                canonical_writer = canonical_writer_factory(bound_pool)
                yield self.__class__(
                    bound_pool,
                    canonical_writer=canonical_writer,
                    transaction_bound=True,
                )

    async def acquire_promotion_lock(self, signature: tuple[str, str, str, str]) -> None:
        """Serialize canonical promotion for one tenant/signature in the current transaction."""

        if not self._transaction_bound:
            raise RuntimeError("graph promotion lock requires a tenant-bound transaction")
        tenant_id = signature[0]
        lock_key = _promotion_lock_key(signature)
        async with self._tenant_pool(tenant_id).acquire() as conn:
            await conn.execute("SELECT pg_advisory_xact_lock($1::bigint)", lock_key)

    async def acquire_candidate_lock(self, tenant_id: str, fact_id: str) -> None:
        """Serialize lifecycle decisions for one candidate in the current transaction."""

        if not self._transaction_bound:
            raise RuntimeError("graph candidate lock requires a tenant-bound transaction")
        fact_uuid = _uuid_text(fact_id, field_name="candidate.fact_id")
        async with self._tenant_pool(tenant_id).acquire() as conn:
            await _lock_candidate_write(conn, tenant_id=tenant_id, fact_uuid=fact_uuid)

    async def put_candidate(self, candidate: CandidateFactRecord) -> CandidateFactRecord:
        """Insert or merge a candidate fact and its evidence."""

        _validate_evidence_tenant(
            candidate.tenant_id, candidate.evidence_links, field_name="candidate.evidence_links"
        )
        async with self._tenant_pool(candidate.tenant_id).acquire() as conn:
            await self._put_candidate(conn, candidate, merge_existing=True)
            stored = await self._fetch_candidate_by_id_on_connection(
                conn, tenant_id=candidate.tenant_id, fact_uuid=candidate.fact_id
            )
            if stored is None:
                raise RuntimeError(f"candidate fact was not persisted: {candidate.fact_id}")
            return _candidate_from_row(stored)

    async def save_candidate(self, candidate: CandidateFactRecord) -> CandidateFactRecord:
        """Persist service-mutated lifecycle fields for a candidate."""

        _validate_evidence_tenant(
            candidate.tenant_id, candidate.evidence_links, field_name="candidate.evidence_links"
        )
        async with self._tenant_pool(candidate.tenant_id).acquire() as conn:
            await self._put_candidate(conn, candidate, merge_existing=False)
            stored = await self._fetch_candidate_by_id_on_connection(
                conn,
                tenant_id=candidate.tenant_id,
                fact_uuid=candidate.fact_id,
                include_deleted=True,
            )
            if stored is None:
                raise RuntimeError(f"candidate fact was not persisted: {candidate.fact_id}")
            return _candidate_from_row(stored)

    async def get_candidate(self, fact_id: str) -> CandidateFactRecord | None:
        fact_uuid = _uuid_text(fact_id, field_name="fact_id")
        row = await self._fetch_candidate_by_id(fact_uuid)
        if row is None:
            return None
        return _candidate_from_row(row)

    async def review_queue(self, tenant_id: str) -> list[CandidateFactRecord]:
        async with self._tenant_pool(tenant_id).acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM rag_candidate_facts
                WHERE tenant_id = $1
                  AND status = $2
                  AND review_required IS TRUE
                  AND deleted_at IS NULL
                ORDER BY created_at, fact_id
                """,
                tenant_id,
                CandidateFactStatus.REVIEW_REQUIRED.value,
            )
        return [_candidate_from_row(row) for row in rows]

    async def append_review_audit(self, event: ReviewAuditRecord) -> ReviewAuditRecord:
        metadata = dict(event.metadata)
        metadata.update(
            {
                "contract": "graph_fact_promotion.review_audit.v1",
                "fact_id": event.fact_id,
                "from_status": event.from_status.value,
                "to_status": event.to_status.value,
                "reason": event.reason,
                "explanation": event.explanation,
            }
        )
        event_id = _audit_event_id(event)
        async with self._tenant_pool(event.tenant_id).acquire() as conn:
            await conn.execute(
                """
                INSERT INTO rag_audit_events (
                    event_id, tenant_id, actor, action, resource_type, resource_id,
                    outcome, metadata, created_at
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8::jsonb, $9)
                ON CONFLICT (tenant_id, event_id) DO UPDATE SET
                    actor = EXCLUDED.actor,
                    action = EXCLUDED.action,
                    resource_type = EXCLUDED.resource_type,
                    resource_id = EXCLUDED.resource_id,
                    outcome = EXCLUDED.outcome,
                    metadata = EXCLUDED.metadata
                """,
                event_id,
                event.tenant_id,
                event.actor,
                event.action,
                ArtifactKind.RELATION.value,
                event.fact_id,
                event.to_status.value,
                json.dumps(metadata, sort_keys=True),
                _utc_timestamptz(event.created_at),
            )
        return event

    async def audit_events_for_candidate(
        self, *, tenant_id: str, fact_id: str
    ) -> list[ReviewAuditRecord]:
        async with self._tenant_pool(tenant_id).acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT actor, action, outcome, metadata, created_at
                FROM rag_audit_events
                WHERE tenant_id = $1
                  AND resource_id = $2
                  AND metadata->>'contract' = 'graph_fact_promotion.review_audit.v1'
                ORDER BY created_at, event_id
                """,
                tenant_id,
                fact_id,
            )
        return [_audit_from_row(tenant_id=tenant_id, fact_id=fact_id, row=row) for row in rows]

    async def candidates_for_signature(
        self, signature: tuple[str, str, str, str]
    ) -> list[CandidateFactRecord]:
        tenant_id, subject, predicate, object_value = signature
        async with self._tenant_pool(tenant_id).acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM rag_candidate_facts
                WHERE tenant_id = $1
                  AND canonical_subject = $2
                  AND canonical_predicate = $3
                  AND canonical_object = $4
                  AND deleted_at IS NULL
                ORDER BY created_at, fact_id
                """,
                tenant_id,
                subject,
                predicate,
                object_value,
            )
        return [_candidate_from_row(row) for row in rows]

    async def existing_canonical_for_signature(
        self, signature: tuple[str, str, str, str]
    ) -> CanonicalGraphFact | None:
        relation_id = _stable_relation_uuid(signature)
        return await self.get_canonical_fact(str(relation_id))

    async def get_canonical_fact(self, relation_id: str) -> CanonicalGraphFact | None:
        relation_uuid = _uuid_text(relation_id, field_name="relation_id")
        row = await self._fetch_relation_by_id(relation_uuid)
        if row is None:
            return None
        return _canonical_from_relation_row(row)

    async def conflicting_canonical_fact(
        self, candidate: CandidateFactRecord, policy: PromotionPolicy
    ) -> CanonicalGraphFact | None:
        if candidate.canonical_predicate not in policy.conflict_sensitive_predicates:
            return None
        async with self._tenant_pool(candidate.tenant_id).acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT id, tenant_id, relation_type, confidence, metadata, created_at
                FROM rag_relations
                WHERE tenant_id = $1
                  AND metadata->>'graph_fact_promotion' = 'true'
                  AND metadata->>'canonical_subject' = $2
                  AND metadata->>'canonical_predicate' = $3
                  AND metadata->>'canonical_object' <> $4
                ORDER BY created_at, id
                LIMIT 1
                """,
                candidate.tenant_id,
                candidate.canonical_subject,
                candidate.canonical_predicate,
                candidate.canonical_object,
            )
        return _canonical_from_relation_row(row) if row is not None else None

    async def upsert_canonical(self, fact: CanonicalGraphFact) -> CanonicalGraphFact:
        _validate_evidence_tenant(
            fact.tenant_id, fact.evidence_links, field_name="canonical_fact.evidence_links"
        )
        if not self._transaction_bound:
            async with self.transaction(fact.tenant_id) as store:
                return await store.upsert_canonical(fact)
        relation = _relation_from_canonical_fact(fact)
        associations = [_evidence_from_dict(item) for item in relation.metadata["evidence_links"]]
        async with self._tenant_pool(fact.tenant_id).acquire() as conn:
            await _lock_evidence_writes(conn, associations)
            effective_associations = [await _upsert_evidence(conn, item) for item in associations]
        relation.metadata["evidence_links"] = [item.to_dict() for item in effective_associations]
        created = await self.canonical_writer.create_relation(relation)
        if created is None:
            raise RuntimeError(f"canonical relation was not persisted: {fact.relation_id}")
        relation_id = str(created.id)
        async with self._tenant_pool(fact.tenant_id).acquire() as conn:
            row = await self._fetch_relation_by_id_on_connection(
                conn, tenant_id=fact.tenant_id, relation_uuid=relation_id
            )
        stored = _canonical_from_relation_row(row) if row is not None else None
        if stored is None:
            raise RuntimeError(f"canonical relation was not readable: {created.id}")
        return stored

    async def invalidate_canonical_fact(self, relation_id: str, *, reason: str) -> bool:
        relation_uuid = _uuid_text(relation_id, field_name="relation_id")
        canonical = await self.get_canonical_fact(relation_id)
        if canonical is None:
            return False
        if not self._transaction_bound:
            async with self.transaction(canonical.tenant_id) as store:
                return await store._invalidate_canonical_fact(
                    canonical, relation_uuid, reason=reason
                )
        return await self._invalidate_canonical_fact(canonical, relation_uuid, reason=reason)

    async def _invalidate_canonical_fact(
        self, canonical: CanonicalGraphFact, relation_uuid: str, *, reason: str
    ) -> bool:
        updated = await self.canonical_writer.update_relation(
            UUID(relation_uuid),
            canonical.tenant_id,
            {
                "metadata": {
                    "status": "invalidated",
                    "invalidation_reason": reason,
                    "invalidated_at": datetime.now(UTC).isoformat(),
                }
            },
        )
        if updated is None:
            return False
        await self._mark_candidates_for_relation(
            canonical.tenant_id, relation_uuid, CandidateFactStatus.INVALIDATED
        )
        return True

    async def delete_canonical_fact(self, relation_id: str, *, reason: str) -> bool:
        relation_uuid = _uuid_text(relation_id, field_name="relation_id")
        canonical = await self.get_canonical_fact(relation_id)
        if canonical is None:
            return False
        if not self._transaction_bound:
            async with self.transaction(canonical.tenant_id) as store:
                return await store._delete_canonical_fact(canonical, relation_uuid, reason=reason)
        return await self._delete_canonical_fact(canonical, relation_uuid, reason=reason)

    async def _delete_canonical_fact(
        self, canonical: CanonicalGraphFact, relation_uuid: str, *, reason: str
    ) -> bool:
        deleted = await self.canonical_writer.delete_relation(
            UUID(relation_uuid), canonical.tenant_id
        )
        if not deleted:
            return False
        await self._mark_candidates_for_relation(
            canonical.tenant_id,
            relation_uuid,
            CandidateFactStatus.DELETED,
            deleted=True,
            reason=reason,
        )
        return True

    def _tenant_pool(self, tenant_id: str) -> TenantScopedPool:
        return self.pool.for_tenant(tenant_id)

    async def _put_candidate(
        self, conn: Any, candidate: CandidateFactRecord, *, merge_existing: bool
    ) -> None:
        fact_uuid = _uuid_text(candidate.fact_id, field_name="candidate.fact_id")
        document_uuid = _optional_storage_uuid_text(candidate.document_id)
        chunk_uuid = _optional_storage_uuid_text(candidate.chunk_id)
        occurrence_uuid = _optional_uuid_text(
            candidate.occurrence_id, field_name="candidate.occurrence_id"
        )
        promoted_relation_uuid = _optional_uuid_text(
            candidate.promoted_relation_id, field_name="candidate.promoted_relation_id"
        )
        _validate_evidence_tenant(
            candidate.tenant_id, candidate.evidence_links, field_name="candidate.evidence_links"
        )
        evidence_ids = [evidence.evidence_id for evidence in candidate.evidence_links]
        metadata = _candidate_metadata(candidate)
        await _lock_candidate_write(conn, tenant_id=candidate.tenant_id, fact_uuid=fact_uuid)
        row = await conn.fetchrow(
            """
            SELECT confidence, metadata, evidence_ids, occurrence_id
            FROM rag_candidate_facts
            WHERE tenant_id = $1 AND fact_id = $2::uuid
            """,
            candidate.tenant_id,
            fact_uuid,
        )
        if row is not None and occurrence_uuid is None and row["occurrence_id"]:
            occurrence_uuid = str(row["occurrence_id"])
        if merge_existing and row is not None:
            existing_metadata = _json_dict(row["metadata"])
            existing_evidence_ids = list(row["evidence_ids"] or [])
            existing_links = list(existing_metadata.get("evidence_links", []) or [])
            metadata = existing_metadata | metadata
            if occurrence_uuid is not None:
                metadata["occurrence_id"] = occurrence_uuid
            metadata["evidence_links"] = _merge_evidence_dicts(
                existing_links, metadata.get("evidence_links", [])
            )
            evidence_ids = _merge_strings(existing_evidence_ids, evidence_ids)
            candidate.confidence = max(float(row["confidence"] or 0.0), candidate.confidence)
        if occurrence_uuid is not None:
            metadata["occurrence_id"] = occurrence_uuid
        await _validate_occurrence_reference(
            conn,
            tenant_id=candidate.tenant_id,
            occurrence_id=occurrence_uuid,
            document_id=document_uuid,
            chunk_id=chunk_uuid,
            field_name="candidate.occurrence_id",
        )
        effective_evidence_links = await upsert_evidence_links_on_connection(
            conn, candidate.evidence_links
        )
        metadata["evidence_links"] = _merge_evidence_dicts(
            existing_links if merge_existing and row is not None else [],
            [evidence.to_dict() for evidence in effective_evidence_links],
        )
        await conn.execute(
            """
            INSERT INTO rag_candidate_facts (
                fact_id, tenant_id, document_id, chunk_id, occurrence_id, subject, predicate,
                object_value, confidence, extractor_id, model_id, provider, canonical_subject,
                canonical_predicate, canonical_object, status, promoted_relation_id,
                review_required, metadata, created_at, updated_at, owner_id, fact_text,
                evidence_ids
            ) VALUES (
                $1::uuid, $2, $3::uuid, $4::uuid, $5::uuid, $6, $7, $8, $9, $10,
                $11, $12, $13, $14, $15, $16, $17::uuid, $18, $19::jsonb, $20,
                CURRENT_TIMESTAMP, $21, $22, $23::text[]
            )
            ON CONFLICT (tenant_id, fact_id) DO UPDATE SET
                document_id = EXCLUDED.document_id,
                chunk_id = EXCLUDED.chunk_id,
                occurrence_id = COALESCE(EXCLUDED.occurrence_id, rag_candidate_facts.occurrence_id),
                subject = EXCLUDED.subject,
                predicate = EXCLUDED.predicate,
                object_value = EXCLUDED.object_value,
                confidence = CASE
                    WHEN $24::boolean
                    THEN GREATEST(rag_candidate_facts.confidence, EXCLUDED.confidence)
                    ELSE EXCLUDED.confidence
                END,
                extractor_id = EXCLUDED.extractor_id,
                model_id = EXCLUDED.model_id,
                provider = EXCLUDED.provider,
                canonical_subject = EXCLUDED.canonical_subject,
                canonical_predicate = EXCLUDED.canonical_predicate,
                canonical_object = EXCLUDED.canonical_object,
                status = EXCLUDED.status,
                promoted_relation_id = EXCLUDED.promoted_relation_id,
                review_required = EXCLUDED.review_required,
                metadata = COALESCE(rag_candidate_facts.metadata, '{}'::jsonb) || EXCLUDED.metadata,
                updated_at = CURRENT_TIMESTAMP,
                owner_id = EXCLUDED.owner_id,
                fact_text = EXCLUDED.fact_text,
                evidence_ids = EXCLUDED.evidence_ids,
                deleted_at = CASE WHEN EXCLUDED.status = 'deleted' THEN COALESCE(rag_candidate_facts.deleted_at, CURRENT_TIMESTAMP) ELSE rag_candidate_facts.deleted_at END
            """,
            fact_uuid,
            candidate.tenant_id,
            document_uuid,
            chunk_uuid,
            occurrence_uuid,
            candidate.subject,
            candidate.predicate,
            candidate.object_value,
            float(candidate.confidence),
            candidate.extractor_id,
            candidate.model_id,
            candidate.provider,
            candidate.canonical_subject,
            candidate.canonical_predicate,
            candidate.canonical_object,
            candidate.status.value,
            promoted_relation_uuid,
            bool(candidate.review_required),
            json.dumps(metadata, sort_keys=True),
            _utc_timestamptz(candidate.created_at),
            str(candidate.metadata.get("owner_id") or ""),
            _fact_text(candidate),
            evidence_ids,
            merge_existing,
        )

    async def _fetch_candidate_by_id(self, fact_uuid: str) -> Any | None:
        async with self.pool.acquire() as conn:
            return await conn.fetchrow(
                """
                SELECT * FROM rag_candidate_facts
                WHERE fact_id = $1::uuid AND deleted_at IS NULL
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                fact_uuid,
            )

    async def _fetch_candidate_by_id_on_connection(
        self, conn: Any, *, tenant_id: str, fact_uuid: str, include_deleted: bool = False
    ) -> Any | None:
        fact_uuid = _uuid_text(fact_uuid, field_name="candidate.fact_id")
        return await conn.fetchrow(
            """
            SELECT * FROM rag_candidate_facts
            WHERE tenant_id = $1 AND fact_id = $2::uuid
              AND ($3::boolean OR deleted_at IS NULL)
            ORDER BY updated_at DESC
            LIMIT 1
            """,
            tenant_id,
            fact_uuid,
            include_deleted,
        )

    async def _fetch_relation_by_id(self, relation_uuid: str) -> Any | None:
        async with self.pool.acquire() as conn:
            return await conn.fetchrow(
                """
                SELECT id, tenant_id, relation_type, confidence, metadata, created_at
                FROM rag_relations
                WHERE id = $1::uuid
                LIMIT 1
                """,
                relation_uuid,
            )

    async def _fetch_relation_by_id_on_connection(
        self, conn: Any, *, tenant_id: str, relation_uuid: str
    ) -> Any | None:
        relation_uuid = _uuid_text(relation_uuid, field_name="relation_id")
        return await conn.fetchrow(
            """
            SELECT id, tenant_id, relation_type, confidence, metadata, created_at
            FROM rag_relations
            WHERE tenant_id = $1 AND id = $2::uuid
            LIMIT 1
            """,
            tenant_id,
            relation_uuid,
        )

    async def _mark_candidates_for_relation(
        self,
        tenant_id: str,
        relation_uuid: str,
        status: CandidateFactStatus,
        *,
        deleted: bool = False,
        reason: str | None = None,
    ) -> None:
        metadata = {"canonical_lifecycle_reason": reason} if reason else {}
        async with self._tenant_pool(tenant_id).acquire() as conn:
            await conn.execute(
                """
                UPDATE rag_candidate_facts
                SET status = $3,
                    review_required = false,
                    deleted_at = CASE WHEN $4 THEN COALESCE(deleted_at, CURRENT_TIMESTAMP) ELSE deleted_at END,
                    metadata = COALESCE(metadata, '{}'::jsonb) || $5::jsonb,
                    updated_at = CURRENT_TIMESTAMP
                WHERE tenant_id = $1 AND promoted_relation_id = $2::uuid
                """,
                tenant_id,
                relation_uuid,
                status.value,
                deleted,
                json.dumps(metadata),
            )


# Backward-compatible alias for callers that imported the private draft facade
# before tenant.ConnectionBoundPool became public.
_ConnectionBoundPool = ConnectionBoundPool


def _validate_evidence_tenant(
    tenant_id: str, evidence_links: Sequence[EvidenceLink], *, field_name: str
) -> None:
    for evidence in evidence_links:
        if evidence.tenant_id != tenant_id:
            raise ValueError(
                f"{field_name} contains evidence for tenant {evidence.tenant_id!r}; "
                f"expected {tenant_id!r}"
            )


async def _lock_candidate_write(conn: Any, *, tenant_id: str, fact_uuid: str) -> None:
    await conn.execute(
        "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
        f"graph-fact-candidate:{tenant_id}:{fact_uuid}",
    )


async def _lock_evidence_write(conn: Any, *, tenant_id: str, evidence_id: str) -> None:
    await conn.execute(
        "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
        f"graph-fact-evidence:{tenant_id}:{evidence_id}",
    )


async def _lock_evidence_writes(conn: Any, evidence_links: Sequence[EvidenceLink]) -> None:
    lock_keys = sorted({(evidence.tenant_id, evidence.evidence_id) for evidence in evidence_links})
    for tenant_id, evidence_id in lock_keys:
        await _lock_evidence_write(conn, tenant_id=tenant_id, evidence_id=evidence_id)


async def upsert_evidence_links_on_connection(
    conn: Any, evidence_links: Sequence[EvidenceLink]
) -> list[EvidenceLink]:
    """Persist validated evidence within the caller's tenant-bound transaction."""

    await _lock_evidence_writes(conn, evidence_links)
    return [await _upsert_evidence(conn, evidence) for evidence in evidence_links]


def _candidate_metadata(candidate: CandidateFactRecord) -> dict[str, Any]:
    return dict(candidate.metadata) | {
        "graph_fact_promotion": True,
        "extractor_version": candidate.extractor_version,
        "provider_version": candidate.provider_version,
        "document_id": candidate.document_id,
        "chunk_id": candidate.chunk_id,
        "occurrence_id": candidate.occurrence_id,
        "evidence_links": [evidence.to_dict() for evidence in candidate.evidence_links],
        "public_fact_id": candidate.fact_id,
        "canonical_signature": list(candidate.signature),
    }


def _candidate_from_row(row: Any) -> CandidateFactRecord:
    metadata = _json_dict(row["metadata"])
    evidence_links = [_evidence_from_dict(item) for item in metadata.get("evidence_links", [])]
    return CandidateFactRecord(
        fact_id=str(row["fact_id"]),
        tenant_id=str(row["tenant_id"]),
        document_id=str(row["document_id"] or metadata.get("document_id") or ""),
        chunk_id=str(row["chunk_id"] or metadata.get("chunk_id") or ""),
        subject=str(row["subject"]),
        predicate=str(row["predicate"]),
        object_value=str(row["object_value"]),
        confidence=float(row["confidence"] or 0.0),
        evidence_links=evidence_links,
        extractor_id=str(row["extractor_id"] or ""),
        extractor_version=str(metadata.get("extractor_version", "")),
        model_id=str(row["model_id"] or ""),
        provider=str(row["provider"] or ""),
        provider_version=str(metadata.get("provider_version", "")),
        occurrence_id=_candidate_occurrence_id(row, metadata),
        status=CandidateFactStatus(str(row["status"])),
        promoted_relation_id=str(row["promoted_relation_id"])
        if row["promoted_relation_id"]
        else None,
        review_required=bool(row["review_required"]),
        created_at=row["created_at"],
        metadata=metadata,
    )


def _candidate_occurrence_id(row: Any, metadata: Mapping[str, Any]) -> str | None:
    try:
        row_occurrence_id = row["occurrence_id"]
    except (KeyError, IndexError):
        row_occurrence_id = None
    occurrence_id = row_occurrence_id or metadata.get("occurrence_id")
    return str(occurrence_id) if occurrence_id else None


def _canonical_from_relation_row(row: Any) -> CanonicalGraphFact:
    metadata = _json_dict(row["metadata"])
    evidence_links = [
        _evidence_from_dict(item)
        for item in metadata.get("source_evidence_links", metadata.get("evidence_links", []))
    ]
    return CanonicalGraphFact(
        relation_id=str(row["id"]),
        tenant_id=str(row["tenant_id"]),
        subject=str(metadata.get("canonical_subject") or metadata.get("subject") or ""),
        predicate=str(metadata.get("canonical_predicate") or row["relation_type"]),
        object_value=str(metadata.get("canonical_object") or metadata.get("object_value") or ""),
        confidence=float(row["confidence"] or 0.0),
        evidence_links=evidence_links,
        candidate_fact_ids=list(metadata.get("candidate_fact_ids", []) or []),
        valid_from=row["created_at"],
        status=str(metadata.get("status") or "canonical"),
        metadata=metadata,
    )


def _relation_from_canonical_fact(fact: CanonicalGraphFact) -> Relation:
    signature = fact.signature
    relation_id = UUID(fact.relation_id)
    relation_type = _relation_type(fact.predicate)
    subject_entity_id = _entity_id(fact.tenant_id, canonicalize_fact_term(fact.subject))
    object_entity_id = _entity_id(fact.tenant_id, canonicalize_fact_term(fact.object_value))
    metadata = dict(fact.metadata) | {
        "graph_fact_promotion": "true",
        "status": fact.status,
        "subject": fact.subject,
        "predicate": fact.predicate,
        "object_value": fact.object_value,
        "canonical_subject": signature[1],
        "canonical_predicate": signature[2],
        "canonical_object": signature[3],
        "subject_entity_id": str(subject_entity_id),
        "object_entity_id": str(object_entity_id),
        "subject_entity_type": EntityType.CONCEPT.value,
        "object_entity_type": EntityType.CONCEPT.value,
        "candidate_fact_ids": list(fact.candidate_fact_ids),
        "evidence_ids": fact.evidence_refs,
        "source_evidence_links": [evidence.to_dict() for evidence in fact.evidence_links],
        "evidence_links": [
            _canonical_evidence_association(fact, evidence).to_dict()
            for evidence in fact.evidence_links
        ],
    }
    document_id = _common_document_uuid(fact.evidence_links)
    return Relation(
        id=relation_id,
        tenant_id=fact.tenant_id,
        document_id=document_id,
        relation_type=relation_type,
        subject_entity_id=subject_entity_id,
        object_entity_id=object_entity_id,
        confidence=fact.confidence,
        metadata=metadata,
        created_at=fact.valid_from,
    )


def _canonical_evidence_association(
    fact: CanonicalGraphFact, evidence: EvidenceLink
) -> EvidenceLink:
    if evidence.owner_type == ArtifactKind.RELATION and evidence.owner_id == fact.relation_id:
        return evidence
    identity = json.dumps([fact.tenant_id, fact.relation_id, evidence.evidence_id])
    return replace(
        evidence,
        evidence_id=str(uuid5(NAMESPACE_URL, f"canonical-evidence-association:{identity}")),
        owner_type=ArtifactKind.RELATION,
        owner_id=fact.relation_id,
        metadata=dict(evidence.metadata)
        | {
            "source_evidence_id": evidence.evidence_id,
            "source_owner_id": evidence.owner_id,
            "source_owner_type": evidence.owner_type.value,
        },
    )


async def _upsert_evidence(conn: Any, evidence: EvidenceLink) -> EvidenceLink:
    evidence_uuid = _stable_public_uuid("evidence", evidence.tenant_id, evidence.evidence_id)
    owner_uuid = _stable_public_uuid("owner", evidence.tenant_id, evidence.owner_id)
    document_uuid = _optional_storage_uuid_text(evidence.document_id)
    chunk_uuid = _optional_storage_uuid_text(evidence.chunk_id)
    occurrence_uuid = _optional_uuid_text(
        evidence.occurrence_id, field_name="evidence.occurrence_id"
    )
    existing = await conn.fetchrow(
        """
        SELECT document_id::text AS document_id, chunk_id::text AS chunk_id,
               owner_type, owner_id::text AS owner_id, owner_public_id,
               occurrence_id::text AS occurrence_id, metadata
        FROM rag_evidence_links
        WHERE tenant_id = $1 AND evidence_id = $2
        FOR UPDATE
        """,
        evidence.tenant_id,
        evidence.evidence_id,
    )
    if existing is not None:
        occurrence_uuid = _validated_evidence_rebind_identity(
            existing,
            evidence,
            owner_uuid=owner_uuid,
            document_uuid=document_uuid,
            chunk_uuid=chunk_uuid,
            occurrence_uuid=occurrence_uuid,
        )
    await _validate_occurrence_reference(
        conn,
        tenant_id=evidence.tenant_id,
        occurrence_id=occurrence_uuid,
        document_id=document_uuid,
        chunk_id=chunk_uuid,
        field_name="evidence.occurrence_id",
    )
    await conn.execute(
        """
        INSERT INTO rag_evidence_links (
            id, tenant_id, document_id, chunk_id, span_start, span_end, evidence_text,
            owner_type, owner_id, extractor_id, confidence, checksum, evidence_id,
            owner_public_id, page_start, page_end, char_start, char_end, weight,
            model_id, provider, provider_version, citation_label, occurrence_id,
            metadata, created_at
        ) VALUES (
            $1::uuid, $2, $3::uuid, $4::uuid, $5, $6, $7, $8, $9::uuid, $10, $11,
            $12, $13, $14, $15, $16, $17, $18, $19, $20, $21, $22, $23,
            $24::uuid, $25::jsonb, $26
        )
        ON CONFLICT (tenant_id, evidence_id) DO UPDATE SET
            document_id = EXCLUDED.document_id,
            chunk_id = EXCLUDED.chunk_id,
            span_start = EXCLUDED.span_start,
            span_end = EXCLUDED.span_end,
            page_start = EXCLUDED.page_start,
            page_end = EXCLUDED.page_end,
            char_start = EXCLUDED.char_start,
            char_end = EXCLUDED.char_end,
            evidence_text = EXCLUDED.evidence_text,
            extractor_id = EXCLUDED.extractor_id,
            model_id = EXCLUDED.model_id,
            provider = EXCLUDED.provider,
            provider_version = EXCLUDED.provider_version,
            citation_label = EXCLUDED.citation_label,
            checksum = EXCLUDED.checksum,
            owner_type = EXCLUDED.owner_type,
            owner_id = EXCLUDED.owner_id,
            owner_public_id = EXCLUDED.owner_public_id,
            occurrence_id = COALESCE(EXCLUDED.occurrence_id, rag_evidence_links.occurrence_id),
            confidence = EXCLUDED.confidence,
            weight = EXCLUDED.weight,
            metadata = COALESCE(rag_evidence_links.metadata, '{}'::jsonb) || EXCLUDED.metadata
        """,
        str(evidence_uuid),
        evidence.tenant_id,
        document_uuid,
        chunk_uuid,
        evidence.span_offsets.char_start,
        evidence.span_offsets.char_end,
        str(
            evidence.metadata.get("evidence_text")
            or evidence.metadata.get("quote")
            or evidence.citation_label
        ),
        evidence.owner_type.value,
        str(owner_uuid),
        evidence.extractor_id,
        float(evidence.weight),
        _evidence_checksum(evidence),
        evidence.evidence_id,
        evidence.owner_id,
        evidence.span_offsets.page_start,
        evidence.span_offsets.page_end,
        evidence.span_offsets.char_start,
        evidence.span_offsets.char_end,
        float(evidence.weight),
        evidence.model_id,
        evidence.provider,
        evidence.provider_version,
        evidence.citation_label,
        occurrence_uuid,
        json.dumps(
            dict(evidence.metadata)
            | {"evidence_link": _evidence_payload(evidence, occurrence_uuid)}
        ),
        _utc_timestamptz(evidence.created_at),
    )
    return replace(evidence, occurrence_id=occurrence_uuid)


def _validated_evidence_rebind_identity(
    existing: Any,
    evidence: EvidenceLink,
    *,
    owner_uuid: UUID,
    document_uuid: str | None,
    chunk_uuid: str | None,
    occurrence_uuid: str | None,
) -> str | None:
    payload = _stored_evidence_payload(existing)
    if payload is None:
        return _validated_legacy_evidence_rebind_identity(
            existing,
            evidence,
            owner_uuid=owner_uuid,
            document_uuid=document_uuid,
            chunk_uuid=chunk_uuid,
            occurrence_uuid=occurrence_uuid,
        )
    _reject_payload_evidence_mismatch(payload, evidence, "evidence_id", evidence.evidence_id)
    _reject_payload_evidence_mismatch(payload, evidence, "tenant_id", evidence.tenant_id)
    _reject_payload_evidence_mismatch(payload, evidence, "owner_type", evidence.owner_type.value)
    _reject_payload_evidence_mismatch(payload, evidence, "owner_id", evidence.owner_id)
    _reject_payload_evidence_mismatch(payload, evidence, "document_id", evidence.document_id)
    _reject_payload_evidence_mismatch(payload, evidence, "chunk_id", evidence.chunk_id)

    _reject_physical_evidence_mismatch(
        evidence,
        "owner_type",
        _row_text(existing, "owner_type"),
        _compatible_physical_owner_type(_row_text(existing, "owner_type"), evidence),
    )
    owner_public_id = _row_text(existing, "owner_public_id")
    if owner_public_id is not None:
        _reject_physical_evidence_mismatch(evidence, "owner_id", owner_public_id, evidence.owner_id)
    _reject_physical_evidence_mismatch(
        evidence, "owner_id", _row_text(existing, "owner_id"), str(owner_uuid)
    )
    _reject_physical_evidence_mismatch(
        evidence, "document_id", _row_text(existing, "document_id"), document_uuid
    )
    _reject_physical_evidence_mismatch(
        evidence, "chunk_id", _row_text(existing, "chunk_id"), chunk_uuid
    )

    physical_occurrence = _row_text(existing, "occurrence_id")
    payload_occurrence = _payload_text(payload, "occurrence_id")
    if physical_occurrence is not None and payload_occurrence is not None:
        _reject_physical_evidence_mismatch(
            evidence, "occurrence_id", physical_occurrence, payload_occurrence
        )
    existing_occurrence = physical_occurrence or payload_occurrence
    if existing_occurrence is not None:
        if occurrence_uuid is not None:
            _reject_physical_evidence_mismatch(
                evidence, "occurrence_id", existing_occurrence, occurrence_uuid
            )
        return existing_occurrence
    return occurrence_uuid


def _compatible_physical_owner_type(existing_owner_type: str | None, evidence: EvidenceLink) -> str:
    expected_owner_type = evidence.owner_type.value
    if (
        existing_owner_type == "candidate_fact"
        and expected_owner_type == ArtifactKind.RELATION.value
    ):
        return existing_owner_type
    return expected_owner_type


def _validated_legacy_evidence_rebind_identity(
    existing: Any,
    evidence: EvidenceLink,
    *,
    owner_uuid: UUID,
    document_uuid: str | None,
    chunk_uuid: str | None,
    occurrence_uuid: str | None,
) -> str | None:
    existing_owner_type = _row_text(existing, "owner_type")
    expected_owner_type = _compatible_physical_owner_type(existing_owner_type, evidence)
    _reject_physical_evidence_mismatch(
        evidence, "owner_type", existing_owner_type, expected_owner_type
    )
    owner_public_id = _row_text(existing, "owner_public_id")
    if owner_public_id is not None:
        _reject_physical_evidence_mismatch(evidence, "owner_id", owner_public_id, evidence.owner_id)
    else:
        _reject_physical_evidence_mismatch(
            evidence, "owner_id", _row_text(existing, "owner_id"), str(owner_uuid)
        )
    _reject_physical_evidence_mismatch(
        evidence, "document_id", _row_text(existing, "document_id"), document_uuid
    )
    _reject_physical_evidence_mismatch(
        evidence, "chunk_id", _row_text(existing, "chunk_id"), chunk_uuid
    )
    existing_occurrence = _row_text(existing, "occurrence_id")
    if existing_occurrence is None and occurrence_uuid is not None:
        # A new occurrence cannot establish the identity of an existing link.
        # Legacy rows without public metadata may still prove it with both
        # physical source columns, checked against the incoming values above.
        if _row_text(existing, "document_id") is None or _row_text(existing, "chunk_id") is None:
            raise ValueError(
                f"evidence_id {evidence.evidence_id!r} cannot add occurrence_id without stored source identity"
            )
    if existing_occurrence is not None and occurrence_uuid is not None:
        _reject_physical_evidence_mismatch(
            evidence, "occurrence_id", existing_occurrence, occurrence_uuid
        )
    return existing_occurrence or occurrence_uuid


def _stored_evidence_payload(existing: Any) -> Mapping[str, Any] | None:
    metadata = _json_dict(_row_value(existing, "metadata"))
    payload = metadata.get("evidence_link")
    return payload if isinstance(payload, Mapping) else None


def _reject_payload_evidence_mismatch(
    payload: Mapping[str, Any], evidence: EvidenceLink, field_name: str, incoming: str
) -> None:
    if _payload_text(payload, field_name) != incoming:
        raise ValueError(
            f"evidence_id {evidence.evidence_id!r} conflicts with existing {field_name}"
        )


def _reject_physical_evidence_mismatch(
    evidence: EvidenceLink, field_name: str, existing: str | None, incoming: str | None
) -> None:
    if existing is not None and existing != incoming:
        raise ValueError(
            f"evidence_id {evidence.evidence_id!r} conflicts with existing {field_name}"
        )


def _payload_text(payload: Mapping[str, Any], key: str) -> str | None:
    value = payload.get(key)
    if value is None or value == "":
        return None
    return str(value)


def _row_text(row: Any, key: str) -> str | None:
    value = _row_value(row, key)
    if value is None or value == "":
        return None
    return str(value)


def _row_value(row: Any, key: str) -> Any:
    try:
        return row[key]
    except (KeyError, TypeError, IndexError):
        return None


def _evidence_payload(evidence: EvidenceLink, occurrence_id: str | None) -> dict[str, Any]:
    payload = evidence.to_dict()
    if occurrence_id is not None:
        payload["occurrence_id"] = occurrence_id
    return payload


def _evidence_from_dict(data: Any) -> EvidenceLink:
    if isinstance(data, EvidenceLink):
        return data
    return EvidenceLink.from_dict(data)


def _json_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, str):
        return dict(json.loads(value))
    return dict(value)


def _utc_timestamptz(value: datetime) -> datetime:
    """Return an aware UTC instant before binding values to TIMESTAMPTZ.

    Historical graph-promotion records and public contract dataclasses used
    naive ``datetime.utcnow()`` values. Treat those values as UTC so asyncpg
    does not reinterpret them in the host local timezone; aware values keep the
    same instant and are converted to UTC.
    """

    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _audit_from_row(*, tenant_id: str, fact_id: str, row: Any) -> ReviewAuditRecord:
    metadata = _json_dict(row["metadata"])
    return ReviewAuditRecord(
        tenant_id=tenant_id,
        fact_id=fact_id,
        action=str(row["action"]),
        from_status=CandidateFactStatus(str(metadata["from_status"])),
        to_status=CandidateFactStatus(str(metadata.get("to_status") or row["outcome"])),
        actor=str(row["actor"]),
        reason=str(metadata.get("reason") or ""),
        explanation=str(metadata.get("explanation") or ""),
        created_at=row["created_at"],
        metadata=metadata,
    )


def _audit_event_id(event: ReviewAuditRecord) -> str:
    payload = {
        "tenant_id": event.tenant_id,
        "fact_id": event.fact_id,
        "action": event.action,
        "from_status": event.from_status.value,
        "to_status": event.to_status.value,
        "actor": event.actor,
        "reason": event.reason,
    }
    return str(uuid5(NAMESPACE_URL, "graph-fact-review:" + json.dumps(payload, sort_keys=True)))


def _promotion_lock_key(signature: tuple[str, str, str, str]) -> int:
    payload = json.dumps(list(signature), separators=(",", ":"), ensure_ascii=False)
    lock_uuid = uuid5(NAMESPACE_URL, f"graph-fact-promotion-lock:{payload}")
    return lock_uuid.int & ((1 << 63) - 1)


def _stable_relation_uuid(signature: tuple[str, str, str, str]) -> UUID:
    return uuid5(NAMESPACE_URL, "canonical-relation:" + ":".join(signature))


def _entity_id(tenant_id: str, canonical_name: str) -> UUID:
    return uuid5(NAMESPACE_URL, f"graph-fact-entity:{tenant_id}:{canonical_name}")


def _stable_public_uuid(kind: str, tenant_id: str, public_id: str) -> UUID:
    try:
        return UUID(public_id)
    except (TypeError, ValueError):
        return uuid5(NAMESPACE_URL, f"graph-fact-{kind}:{tenant_id}:{public_id}")


def _uuid_text(value: str, *, field_name: str) -> str:
    try:
        return str(UUID(str(value)))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a UUID-compatible public id") from exc


def _optional_uuid_text(value: str | None, *, field_name: str) -> str | None:
    if value is None or value == "":
        return None
    return _uuid_text(value, field_name=field_name)


def _optional_storage_uuid_text(value: str | None) -> str | None:
    if value is None or value == "":
        return None
    try:
        return str(UUID(str(value)))
    except ValueError:
        return None


async def _validate_occurrence_reference(
    conn: Any,
    *,
    tenant_id: str,
    occurrence_id: str | None,
    document_id: str | None,
    chunk_id: str | None,
    field_name: str,
) -> None:
    if occurrence_id is None:
        return
    row = await conn.fetchrow(
        """
        SELECT document_id, chunk_id
        FROM rag_chunk_occurrences
        WHERE tenant_id = $1 AND id = $2::uuid
        """,
        tenant_id,
        occurrence_id,
    )
    if document_id is None:
        raise ValueError(f"{field_name} requires a UUID document_id")
    if chunk_id is None:
        raise ValueError(f"{field_name} requires a UUID chunk_id")
    if row is None:
        raise ValueError(f"{field_name} does not reference an occurrence in tenant {tenant_id}")
    if str(row["document_id"]) != document_id:
        raise ValueError(f"{field_name} document_id does not match the referenced occurrence")
    if str(row["chunk_id"]) != chunk_id:
        raise ValueError(f"{field_name} chunk_id does not match the referenced occurrence")


def _common_document_uuid(evidence_links: Sequence[EvidenceLink]) -> UUID | None:
    # A fact can have several corroborating sources without a primary document.
    # EvidenceLink.chunk_id identifies a child; it never supplies a parent ID.
    document_ids = {
        _optional_storage_uuid_text(evidence.document_id) for evidence in evidence_links
    }
    if len(document_ids) != 1:
        return None
    document_id = next(iter(document_ids))
    return UUID(document_id) if document_id is not None else None


def _relation_type(predicate: str) -> RelationType:
    canonical = canonicalize_predicate(predicate)
    return RelationType.__members__.get(canonical, RelationType.RELATED_TO)


def _fact_text(candidate: CandidateFactRecord) -> str:
    return f"{candidate.subject} {candidate.predicate} {candidate.object_value}"


def _evidence_checksum(evidence: EvidenceLink) -> str:
    return str(
        uuid5(
            NAMESPACE_URL,
            ":".join(
                [
                    evidence.tenant_id,
                    evidence.evidence_id,
                    evidence.document_id,
                    evidence.chunk_id,
                    str(evidence.span_offsets.char_start),
                    str(evidence.span_offsets.char_end),
                ]
            ),
        )
    )


def _merge_strings(left: list[str], right: list[str]) -> list[str]:
    merged = list(left)
    for value in right:
        if value not in merged:
            merged.append(value)
    return merged


def _merge_evidence_dicts(left: Sequence[Any], right: Sequence[Any]) -> list[Any]:
    by_id: dict[str, Any] = {}
    order: list[str] = []
    for item in [*left, *right]:
        if not isinstance(item, Mapping):
            continue
        evidence_id = str(item.get("evidence_id") or "")
        if not evidence_id:
            continue
        if evidence_id not in by_id:
            order.append(evidence_id)
        by_id[evidence_id] = dict(item)
    return [by_id[evidence_id] for evidence_id in order]


__all__ = ["AsyncPostgresGraphFactStore"]

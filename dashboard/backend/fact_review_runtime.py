"""Runtime bridge for candidate fact review routes.

The dashboard routes keep request authentication and tenant selection in
``main.py``. This module contains the side-effectful review/promote runtime so
route handlers can call the graph promotion service instead of duplicating SQL
relation writes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from fastapi import HTTPException

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.contracts import ArtifactKind, EvidenceLink, SpanOffsets
from triple_hybrid_rag.graph.fact_promotion import (
    CandidateFactRecord,
    CandidateFactStatus,
    GraphFactPromotionService,
    ManualReviewFingerprintConflictError,
    ReviewAuditRecord,
    candidate_evidence_fingerprint,
    canonicalize_fact_term,
    canonicalize_predicate,
    promotion_policy_from_config,
)
from triple_hybrid_rag.graph.fact_promotion_db import AsyncPostgresGraphFactStore

_TERMINAL_STATUSES = {
    CandidateFactStatus.REJECTED.value,
    CandidateFactStatus.PROMOTED.value,
    CandidateFactStatus.SUPERSEDED.value,
    CandidateFactStatus.INVALIDATED.value,
    CandidateFactStatus.DELETED.value,
}


@dataclass(frozen=True)
class FactReviewRuntime:
    """Authorized backend context required to review one candidate fact."""

    pool: Any
    tenant_id: str
    reviewed_by: str
    config: RAGConfig


async def enrich_candidate_fact_review_payloads(
    conn: Any,
    *,
    tenant_id: str,
    config: RAGConfig | None,
    candidate_facts: list[dict[str, Any]],
) -> None:
    """Hydrate read-only review payloads with current evidence contract fields.

    The transition path already computes ``evidence_fingerprint`` and source
    counts from canonical ``CandidateFactRecord`` evidence. Review list/detail
    routes historically returned raw ``rag_candidate_facts`` rows, so the UI
    could not submit a precise precondition token. This helper keeps reads
    side-effect free while sharing the same fingerprint calculation.
    """

    if not candidate_facts:
        return
    evidence_ids_by_fact: dict[str, list[str]] = {}
    all_evidence_ids: list[str] = []
    seen_evidence_ids: set[str] = set()
    for fact in candidate_facts:
        metadata = _metadata_dict(fact.get("metadata", {}))
        fact["metadata"] = metadata
        evidence_ids = _payload_evidence_ids(fact)
        evidence_ids_by_fact[str(fact["fact_id"])] = evidence_ids
        for evidence_id in evidence_ids:
            if evidence_id not in seen_evidence_ids:
                seen_evidence_ids.add(evidence_id)
                all_evidence_ids.append(evidence_id)

    evidence_rows_by_id: dict[str, Any] = {}
    if all_evidence_ids:
        rows = await conn.fetch(
            """
            SELECT evidence_id, tenant_id, owner_type, owner_public_id, owner_id, document_id,
                   chunk_id, occurrence_id, page_no, page_start, page_end, span_start, span_end,
                   char_start, char_end, confidence, weight, extractor_id, model_id, provider,
                   provider_version, citation_label, metadata, created_at
            FROM rag_evidence_links
            WHERE tenant_id = $1 AND evidence_id = ANY($2::text[])
            """,
            tenant_id,
            all_evidence_ids,
        )
        evidence_rows_by_id = {str(_row_get(row, "evidence_id")): row for row in rows}

    policy = promotion_policy_from_config(config)
    policy_payload = _promotion_policy_payload(policy)
    for fact in candidate_facts:
        fact_id = str(fact["fact_id"])
        candidate = _candidate_from_payload(fact, [])
        evidence_links = [
            _evidence_from_row(candidate, evidence_rows_by_id[evidence_id])
            for evidence_id in evidence_ids_by_fact.get(fact_id, [])
            if evidence_id in evidence_rows_by_id
        ]
        candidate.evidence_links = evidence_links
        evidence_fingerprint = candidate_evidence_fingerprint(candidate)
        source_count = int(candidate.independent_evidence_count)
        metadata = _metadata_dict(fact.get("metadata", {}))
        metadata["evidence_fingerprint"] = evidence_fingerprint
        metadata["independent_evidence_count"] = source_count
        metadata["source_count"] = source_count
        metadata["promotion_policy"] = policy_payload
        if evidence_links:
            metadata["evidence_links"] = [evidence.to_dict() for evidence in evidence_links]
            metadata["evidence_ids"] = [evidence.evidence_id for evidence in evidence_links]
        fact["metadata"] = metadata
        fact["evidence_fingerprint"] = evidence_fingerprint
        fact["independent_evidence_count"] = source_count
        fact["source_count"] = source_count
        fact["promotion_policy"] = policy_payload


async def build_fact_review_runtime(
    request: Any,
    *,
    db_pool: Any,
    authorize_tenant: Any,
    review_subject_from_request: Any,
    effective_config_for_tenant: Any,
    content_pool_for_tenant: Any,
) -> FactReviewRuntime:
    """Resolve tenant, subject, effective config, and tenant-scoped DB pool."""

    tenant_id = await authorize_tenant(request, pool=db_pool)
    reviewed_by = review_subject_from_request(request)
    effective_config = await effective_config_for_tenant(db_pool, tenant_id)
    scoped_pool = content_pool_for_tenant(db_pool, tenant_id)
    if scoped_pool is None:
        raise HTTPException(status_code=503, detail="Database unavailable")
    return FactReviewRuntime(
        pool=scoped_pool,
        tenant_id=tenant_id,
        reviewed_by=reviewed_by,
        config=effective_config,
    )


async def review_candidate_fact_transition(
    fact_id: str,
    *,
    runtime: FactReviewRuntime,
    new_status: Literal["approved", "rejected", "promoted", "superseded"],
    reason: str | None,
    expected_status: str | None = None,
    override_reason: str | None = None,
    supersedes_fact_id: str | None = None,
    expected_fingerprint: str | None = None,
    _queued_apply: bool = False,
) -> dict[str, Any]:
    """Apply a candidate-fact review transition through the promotion service."""

    if getattr(runtime.config, "rag_graph_write_queue_enabled", False) and not _queued_apply:
        from triple_hybrid_rag.graph.durable_queue import PostgresGraphWriteQueue
        from triple_hybrid_rag.graph.queued_writer import queued_fact_review_transition

        return await queued_fact_review_transition(
            queue=PostgresGraphWriteQueue(runtime.pool, enabled=True),
            pool=runtime.pool,
            tenant_id=runtime.tenant_id,
            reviewed_by=runtime.reviewed_by,
            config=runtime.config,
            fact_id=fact_id,
            new_status=new_status,
            reason=reason,
            expected_status=expected_status,
            override_reason=override_reason,
            supersedes_fact_id=supersedes_fact_id,
            expected_fingerprint=expected_fingerprint,
        )

    store = AsyncPostgresGraphFactStore(runtime.pool)
    post_commit_error: dict[str, Any] | None = None
    response: dict[str, Any] | None = None
    async with store.transaction(runtime.tenant_id) as tx_store:
        acquire_candidate_lock = getattr(tx_store, "acquire_candidate_lock", None)
        if callable(acquire_candidate_lock):
            await acquire_candidate_lock(runtime.tenant_id, fact_id)
        candidate = await _load_candidate(tx_store, fact_id, runtime.tenant_id)
        if candidate is None:
            raise HTTPException(status_code=404, detail="Candidate fact not found")
        current_status = candidate.status.value
        if new_status == "promoted" and current_status == CandidateFactStatus.PROMOTED.value:
            return {"candidate_fact": _candidate_fact_payload(candidate)}
        if expected_status and current_status != expected_status:
            raise HTTPException(
                status_code=409,
                detail={
                    "reason": "precondition_failed",
                    "expected": expected_status,
                    "actual": current_status,
                },
            )
        if current_status in _TERMINAL_STATUSES:
            raise HTTPException(
                status_code=409,
                detail={"reason": "terminal_status", "current_status": current_status},
            )
        policy = promotion_policy_from_config(runtime.config)
        if (
            new_status == "approved"
            and policy.requires_manual_review_for_promotion
            and not expected_fingerprint
        ):
            raise HTTPException(
                status_code=409,
                detail={
                    "reason": "expected_fingerprint_required",
                    "promotion_policy": policy.name,
                },
            )
        candidate.metadata["reviewed_by"] = runtime.reviewed_by
        candidate.metadata["reviewed_at"] = datetime.now(UTC).isoformat()
        failed_gates = await _review_failed_gates(
            tx_store, candidate, runtime.tenant_id, new_status=new_status, config=runtime.config
        )
        if new_status == "approved" and failed_gates and not override_reason:
            raise HTTPException(
                status_code=409,
                detail={"reason": "override_required", "failed_gates": failed_gates},
            )
        service = GraphFactPromotionService(store=tx_store, config=runtime.config)
        if new_status == "approved":
            _merge_review_metadata(
                candidate,
                reason=reason,
                from_status=current_status,
                to_status=new_status,
                override_reason=override_reason,
                failed_gates=failed_gates,
            )
            if candidate.status != CandidateFactStatus.REVIEW_REQUIRED:
                if candidate.status != CandidateFactStatus.CONFLICT_DETECTED:
                    raise HTTPException(
                        status_code=409,
                        detail={
                            "reason": "review_state_required",
                            "current_status": current_status,
                        },
                    )
                candidate.status = CandidateFactStatus.REVIEW_REQUIRED
                candidate.review_required = True
            await tx_store.save_candidate(candidate)
            try:
                result = await service.decide_review(
                    fact_id,
                    tenant_id=runtime.tenant_id,
                    decision="approve",
                    actor=runtime.reviewed_by,
                    reason=reason or "approved",
                    expected_fingerprint=expected_fingerprint,
                )
            except ManualReviewFingerprintConflictError as exc:
                raise HTTPException(
                    status_code=409,
                    detail={"reason": str(exc) or "manual_review_fingerprint_stale"},
                ) from exc
            candidate = result.candidate
        elif new_status == "rejected":
            _merge_review_metadata(
                candidate,
                reason=reason,
                from_status=current_status,
                to_status=new_status,
            )
            if candidate.status != CandidateFactStatus.REVIEW_REQUIRED:
                if candidate.status != CandidateFactStatus.CONFLICT_DETECTED:
                    raise HTTPException(
                        status_code=409,
                        detail={
                            "reason": "review_state_required",
                            "current_status": current_status,
                        },
                    )
                candidate.status = CandidateFactStatus.REVIEW_REQUIRED
                candidate.review_required = True
            await tx_store.save_candidate(candidate)
            result = await service.decide_review(
                fact_id,
                tenant_id=runtime.tenant_id,
                decision="reject",
                actor=runtime.reviewed_by,
                reason=reason or "rejected",
                expected_fingerprint=expected_fingerprint,
            )
            candidate = result.candidate
        elif new_status == "promoted":
            if current_status != CandidateFactStatus.APPROVED.value:
                raise HTTPException(
                    status_code=409,
                    detail={"reason": "approval_required", "current_status": current_status},
                )
            if not candidate.evidence_links:
                raise HTTPException(
                    status_code=409,
                    detail={
                        "reason": "promotion_provenance_required",
                        "missing": ["document_or_evidence"],
                    },
                )
            _merge_review_metadata(
                candidate,
                reason=reason,
                from_status=current_status,
                to_status=new_status,
            )
            await tx_store.save_candidate(candidate)
            result = await service.promote_candidate(fact_id, manual_review_approved=True)
            if not result.promoted:
                post_commit_error = {"reason": result.reason}
            candidate = result.candidate
        else:
            _merge_review_metadata(
                candidate,
                reason=reason,
                from_status=current_status,
                to_status=new_status,
            )
            if supersedes_fact_id:
                candidate.metadata["supersedes"] = supersedes_fact_id
            candidate.status = CandidateFactStatus.SUPERSEDED
            candidate.review_required = False
            candidate = await tx_store.save_candidate(candidate)
            await tx_store.append_review_audit(
                ReviewAuditRecord(
                    tenant_id=runtime.tenant_id,
                    fact_id=fact_id,
                    action="candidate_fact.human_supersede",
                    from_status=CandidateFactStatus(current_status),
                    to_status=CandidateFactStatus.SUPERSEDED,
                    actor=runtime.reviewed_by,
                    reason=reason or "superseded",
                    explanation="human_review_supersede",
                    metadata={"supersedes": supersedes_fact_id} if supersedes_fact_id else {},
                )
            )
        response = {"candidate_fact": _candidate_fact_payload(candidate)}
    if post_commit_error is not None:
        raise HTTPException(status_code=409, detail=post_commit_error)
    if response is None:
        raise HTTPException(status_code=500, detail="Candidate fact transition failed")
    return response


async def _load_candidate(
    store: AsyncPostgresGraphFactStore, fact_id: str, tenant_id: str
) -> CandidateFactRecord | None:
    candidate = await store.get_candidate(fact_id)
    if candidate is None or candidate.tenant_id != tenant_id:
        return None
    evidence_links = await _load_candidate_evidence(store, candidate)
    if evidence_links:
        candidate.evidence_links = evidence_links
        candidate.metadata["evidence_links"] = [evidence.to_dict() for evidence in evidence_links]
        candidate.metadata["evidence_ids"] = [evidence.evidence_id for evidence in evidence_links]
    return candidate


async def _load_candidate_evidence(
    store: AsyncPostgresGraphFactStore, candidate: CandidateFactRecord
) -> list[EvidenceLink]:
    evidence_ids = _metadata_evidence_ids(candidate)
    if not evidence_ids:
        return list(candidate.evidence_links)
    async with store._tenant_pool(candidate.tenant_id).acquire() as conn:  # noqa: SLF001
        rows = await conn.fetch(
            """
            SELECT evidence_id, tenant_id, owner_type, owner_public_id, owner_id, document_id,
                   chunk_id, occurrence_id, page_no, page_start, page_end, span_start, span_end,
                   char_start, char_end, confidence, weight, extractor_id, model_id, provider,
                   provider_version, citation_label, metadata, created_at
            FROM rag_evidence_links
            WHERE tenant_id = $1 AND evidence_id = ANY($2::text[])
            ORDER BY array_position($2::text[], evidence_id)
            """,
            candidate.tenant_id,
            evidence_ids,
        )
    if not rows:
        return list(candidate.evidence_links)
    return [_evidence_from_row(candidate, row) for row in rows]


async def _review_failed_gates(
    store: AsyncPostgresGraphFactStore,
    candidate: CandidateFactRecord,
    tenant_id: str,
    *,
    new_status: str,
    config: RAGConfig,
) -> list[str]:
    if new_status != "approved":
        return []
    failed: list[str] = []
    policy = promotion_policy_from_config(config)
    evidence_ids = _metadata_evidence_ids(candidate)
    if not evidence_ids:
        failed.append("missing_evidence")
    source_count = _independent_evidence_source_count(candidate.evidence_links)
    if source_count == 0 and evidence_ids:
        async with store._tenant_pool(tenant_id).acquire() as conn:  # noqa: SLF001
            source_count = int(
                await conn.fetchval(
                    """
                    SELECT count(DISTINCT tenant_id || ':' || COALESCE(document_id::text, ''))
                    FROM rag_evidence_links
                    WHERE tenant_id = $1 AND evidence_id = ANY($2::text[])
                    """,
                    tenant_id,
                    evidence_ids,
                )
                or 0
            )
    if source_count < policy.min_independent_evidence:
        failed.append("needs_corroboration")
    if candidate.status == CandidateFactStatus.CONFLICT_DETECTED or candidate.metadata.get(
        "conflict_detected"
    ):
        failed.append("conflict_detected")
    metadata_failed = candidate.metadata.get("failed_gates", [])
    if isinstance(metadata_failed, list):
        for gate in metadata_failed:
            gate_text = str(gate)
            if gate_text not in failed:
                failed.append(gate_text)
    return failed


def _metadata_evidence_ids(candidate: CandidateFactRecord) -> list[str]:
    evidence_ids = candidate.metadata.get("evidence_ids", [])
    if not evidence_ids:
        evidence_ids = [evidence.evidence_id for evidence in candidate.evidence_links]
    return (
        [str(value) for value in evidence_ids if str(value)]
        if isinstance(evidence_ids, list)
        else []
    )


def _merge_review_metadata(
    candidate: CandidateFactRecord,
    *,
    reason: str | None,
    from_status: str,
    to_status: str,
    override_reason: str | None = None,
    failed_gates: list[str] | None = None,
) -> None:
    candidate.metadata["review_reason"] = reason
    candidate.metadata["transition"] = f"{from_status} -> {to_status}"
    if override_reason:
        override: dict[str, Any] = {"reason": override_reason}
        if failed_gates:
            override["failed_gates"] = list(failed_gates)
        candidate.metadata["override"] = override


def _evidence_from_row(candidate: CandidateFactRecord, row: Any) -> EvidenceLink:
    metadata = _metadata_dict(_row_get(row, "metadata", {}))
    stored = metadata.get("evidence_link")
    if isinstance(stored, dict):
        return _evidence_link_from_stored_dict(stored)
    evidence_id = str(_row_get(row, "evidence_id"))
    return EvidenceLink(
        evidence_id=evidence_id,
        tenant_id=str(_row_get(row, "tenant_id", candidate.tenant_id)),
        owner_type=_evidence_owner_type(_row_get(row, "owner_type", ArtifactKind.RELATION.value)),
        owner_id=str(
            _row_get(row, "owner_public_id") or _row_get(row, "owner_id") or candidate.fact_id
        ),
        document_id=str(_row_get(row, "document_id") or candidate.document_id),
        chunk_id=str(_row_get(row, "chunk_id") or candidate.chunk_id),
        occurrence_id=str(_row_get(row, "occurrence_id"))
        if _row_get(row, "occurrence_id")
        else None,
        span_offsets=SpanOffsets(
            page_start=_row_get(row, "page_start", None)
            if _row_get(row, "page_start", None) is not None
            else _row_get(row, "page_no"),
            page_end=_row_get(row, "page_end", None)
            if _row_get(row, "page_end", None) is not None
            else _row_get(row, "page_no"),
            char_start=_row_get(row, "char_start", None)
            if _row_get(row, "char_start", None) is not None
            else _row_get(row, "span_start"),
            char_end=_row_get(row, "char_end", None)
            if _row_get(row, "char_end", None) is not None
            else _row_get(row, "span_end"),
        ),
        weight=_evidence_weight(row, candidate),
        extractor_id=str(
            _row_get(row, "extractor_id")
            or metadata.get("extraction_method")
            or metadata.get("extractor_id")
            or candidate.extractor_id
        ),
        model_id=str(_row_get(row, "model_id") or metadata.get("model_id") or candidate.model_id),
        provider=str(_row_get(row, "provider") or metadata.get("provider") or candidate.provider),
        provider_version=str(
            _row_get(row, "provider_version")
            or metadata.get("provider_version")
            or metadata.get("model_revision")
            or candidate.provider_version
        ),
        citation_label=str(_row_get(row, "citation_label") or evidence_id),
        created_at=_row_get(row, "created_at") or datetime.now(UTC),
        metadata=metadata,
    )


def _evidence_weight(row: Any, candidate: CandidateFactRecord) -> float:
    value = _row_get(row, "weight", None)
    if value is None:
        value = _row_get(row, "confidence", None)
    if value is None:
        value = candidate.confidence
    return float(value or 0.0)


def _independent_evidence_source_count(evidence_links: list[EvidenceLink]) -> int:
    return len({f"{evidence.tenant_id}:{evidence.document_id}" for evidence in evidence_links})


def _evidence_link_from_stored_dict(value: dict[str, Any]) -> EvidenceLink:
    stored = dict(value)
    stored["owner_type"] = _evidence_owner_type(
        stored.get("owner_type", ArtifactKind.RELATION.value)
    ).value
    return EvidenceLink.from_dict(stored)


def _evidence_owner_type(value: Any) -> ArtifactKind:
    raw = str(value or ArtifactKind.RELATION.value).strip()
    if raw == "candidate_fact":
        return ArtifactKind.RELATION
    try:
        return ArtifactKind(raw)
    except ValueError as exc:
        raise HTTPException(
            status_code=500,
            detail={"reason": "unsupported_evidence_owner_type", "owner_type": raw},
        ) from exc


def _payload_evidence_ids(fact: dict[str, Any]) -> list[str]:
    metadata = _metadata_dict(fact.get("metadata", {}))
    evidence_ids = metadata.get("evidence_ids", [])
    if not evidence_ids:
        evidence_ids = [
            item.get("evidence_id")
            for item in metadata.get("evidence_links", [])
            if isinstance(item, dict)
        ]
    return (
        [str(value) for value in evidence_ids if str(value)]
        if isinstance(evidence_ids, list)
        else []
    )


def _candidate_status(value: Any) -> CandidateFactStatus:
    try:
        return CandidateFactStatus(str(value))
    except ValueError:
        return CandidateFactStatus.REVIEW_REQUIRED


def _candidate_from_payload(
    fact: dict[str, Any], evidence_links: list[EvidenceLink]
) -> CandidateFactRecord:
    metadata = _metadata_dict(fact.get("metadata", {}))
    created_at = fact.get("created_at")
    if not isinstance(created_at, datetime):
        created_at = datetime.now(UTC)
    return CandidateFactRecord(
        fact_id=str(fact.get("fact_id", "")),
        tenant_id=str(fact.get("tenant_id", "")),
        document_id=str(fact.get("document_id") or ""),
        chunk_id=str(fact.get("chunk_id") or ""),
        occurrence_id=str(fact.get("occurrence_id")) if fact.get("occurrence_id") else None,
        subject=str(fact.get("subject") or ""),
        predicate=str(fact.get("predicate") or ""),
        object_value=str(fact.get("object_value") or ""),
        confidence=float(fact.get("confidence") or 0.0),
        evidence_links=evidence_links,
        extractor_id=str(fact.get("extractor_id") or ""),
        extractor_version=str(metadata.get("extractor_version") or ""),
        model_id=str(fact.get("model_id") or ""),
        provider=str(fact.get("provider") or ""),
        provider_version=str(
            fact.get("provider_version") or metadata.get("provider_version") or ""
        ),
        status=_candidate_status(fact.get("status")),
        promoted_relation_id=str(fact.get("promoted_relation_id"))
        if fact.get("promoted_relation_id")
        else None,
        review_required=bool(fact.get("review_required", False)),
        created_at=created_at,
        metadata=metadata,
    )


def _promotion_policy_payload(policy: Any) -> dict[str, Any]:
    return {
        "name": policy.name,
        "min_confidence": policy.min_confidence,
        "min_independent_evidence": policy.min_independent_evidence,
        "requires_human_review_for_valid_candidate": policy.requires_human_review_for_valid_candidate,
        "requires_manual_review_for_promotion": policy.requires_manual_review_for_promotion,
    }


def _candidate_fact_payload(candidate: CandidateFactRecord) -> dict[str, Any]:
    metadata = _metadata_dict(candidate.metadata)
    evidence_fingerprint = candidate_evidence_fingerprint(candidate)
    source_count = int(candidate.independent_evidence_count)
    metadata.setdefault("evidence_fingerprint", evidence_fingerprint)
    metadata.setdefault("independent_evidence_count", source_count)
    metadata.setdefault("source_count", source_count)
    return {
        "fact_id": candidate.fact_id,
        "tenant_id": candidate.tenant_id,
        "document_id": candidate.document_id or None,
        "chunk_id": candidate.chunk_id or None,
        "occurrence_id": candidate.occurrence_id,
        "owner_id": str(metadata.get("owner_id") or candidate.fact_id),
        "fact_text": str(metadata.get("fact_text") or _fact_text(candidate)),
        "subject": candidate.subject,
        "predicate": candidate.predicate,
        "object_value": candidate.object_value,
        "confidence": float(candidate.confidence),
        "extractor_id": candidate.extractor_id,
        "model_id": candidate.model_id,
        "provider": candidate.provider,
        "provider_version": candidate.provider_version,
        "status": candidate.status.value,
        "canonical_subject": canonicalize_fact_term(candidate.subject),
        "canonical_predicate": canonicalize_predicate(candidate.predicate),
        "canonical_object": canonicalize_fact_term(candidate.object_value),
        "promoted_relation_id": candidate.promoted_relation_id,
        "review_required": bool(candidate.review_required),
        "reviewed_by": metadata.get("reviewed_by"),
        "reviewed_at": metadata.get("reviewed_at"),
        "evidence_fingerprint": evidence_fingerprint,
        "independent_evidence_count": source_count,
        "source_count": source_count,
        "metadata": metadata,
        "claim_ids": [str(item) for item in metadata.get("claim_ids", [])]
        if isinstance(metadata.get("claim_ids"), list)
        else [],
        "claims": [],
        "created_at": candidate.created_at.isoformat() if candidate.created_at else None,
        "updated_at": metadata.get("updated_at"),
    }


def _metadata_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            value = {}
    metadata = dict(value) if isinstance(value, dict) else {}
    review_routing = metadata.get("review_routing")
    if not isinstance(review_routing, dict):
        metadata["review_routing"] = {
            "reason": "human_review_required",
            "explanation": "Candidate fact is awaiting reviewer decision",
        }
    return metadata


def _row_get(row: Any, key: str, default: Any = None) -> Any:
    try:
        return row.get(key, default)
    except AttributeError:
        try:
            return row[key]
        except Exception:
            return default


def _fact_text(candidate: CandidateFactRecord) -> str:
    return f"{candidate.subject} {candidate.predicate} {candidate.object_value}"


__all__ = [
    "FactReviewRuntime",
    "build_fact_review_runtime",
    "enrich_candidate_fact_review_payloads",
    "review_candidate_fact_transition",
]

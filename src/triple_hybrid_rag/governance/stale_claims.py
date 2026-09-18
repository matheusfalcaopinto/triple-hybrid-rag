# pyright: reportMissingImports=false

"""Read-only stale and suspect claim checks for governance CLI."""

from __future__ import annotations

from typing import Any

from triple_hybrid_rag.governance.read_only_db import (
    GovernanceDependencyUnavailableError,
    fetch_read_only,
    fetchrow_read_only,
    row_value,
    run_async_check,
    run_read_only_transaction,
)
from triple_hybrid_rag.governance.schema import FindingSeverity, GovernanceFinding, GovernanceReport


def run_stale_claims(*, tenant: str, collection: str | None) -> GovernanceReport:
    """Run deterministic read-only stale/suspect claim checks."""

    try:
        result = run_async_check(lambda: _run_stale_claims(tenant=tenant, collection=collection))
    except GovernanceDependencyUnavailableError as exc:
        return _unavailable_report(tenant=tenant, collection=collection, dependency=exc.dependency)
    return result


async def _run_stale_claims(*, tenant: str, collection: str | None) -> GovernanceReport:
    async def collect(connection: Any) -> tuple[dict[str, int], list[GovernanceFinding]]:
        counts = await _claim_counts(connection, tenant, collection)
        findings: list[GovernanceFinding] = []
        findings.extend(await _claim_review_status_findings(connection, tenant, collection))
        findings.extend(await _claim_checksum_findings(connection, tenant, collection))
        findings.extend(await _claim_evidence_source_findings(connection, tenant, collection))
        findings.extend(await _claim_chain_findings(connection, tenant, collection))
        findings.extend(await _linked_candidate_state_findings(connection, tenant, collection))
        findings.extend(await _candidate_promotion_findings(connection, tenant, collection))
        return counts, _sort_findings(findings)

    (counts, findings), dependency = await run_read_only_transaction(
        collect, dependency_name="postgres", tenant=tenant
    )
    error_count = sum(1 for finding in findings if finding.severity == "error")
    warning_count = sum(1 for finding in findings if finding.severity == "warning")
    return GovernanceReport(
        command="stale-claims",
        status="fail" if error_count else "pass",
        tenant=tenant,
        collection=collection,
        summary={
            "passed": error_count == 0,
            "finding_count": len(findings),
            "error_count": error_count,
            "warning_count": warning_count,
            "claim_count": counts["claim_count"],
            "candidate_fact_count": counts["candidate_fact_count"],
            "linked_candidate_fact_count": counts["linked_candidate_fact_count"],
            "message": "stale claim checks passed"
            if not findings
            else "stale claim checks found findings",
        },
        findings=findings,
        dependencies=[dependency],
        metadata={
            "framework_version": "governance.v1",
            "read_only": True,
            "check_scope": "stale_claims",
            "tenant_scoped": True,
            "collection_scoped": collection is not None,
        },
    )


async def _claim_counts(connection: Any, tenant: str, collection: str | None) -> dict[str, int]:
    row = await fetchrow_read_only(
        connection,
        """
        SELECT
          (SELECT COUNT(*) FROM rag_claims cl
           WHERE cl.tenant_id = $1
             AND ($2::text IS NULL OR EXISTS (
               SELECT 1 FROM rag_documents d
               WHERE d.id = cl.source_document_id AND d.tenant_id = cl.tenant_id AND d.collection = $2
             ))) AS claim_count,
          (SELECT COUNT(*) FROM rag_candidate_facts f
           WHERE f.tenant_id = $1
             AND ($2::text IS NULL OR EXISTS (
               SELECT 1 FROM rag_documents d
               WHERE d.id = f.document_id AND d.tenant_id = f.tenant_id AND d.collection = $2
             ))) AS candidate_fact_count,
          (SELECT COUNT(*) FROM rag_claim_links l
           JOIN rag_claims cl ON cl.tenant_id = l.tenant_id AND cl.claim_id = l.claim_id
           WHERE l.tenant_id = $1 AND l.owner_type = 'candidate_fact'
             AND ($2::text IS NULL OR EXISTS (
               SELECT 1 FROM rag_documents d
               WHERE d.id = cl.source_document_id AND d.tenant_id = cl.tenant_id AND d.collection = $2
             ))) AS linked_candidate_fact_count
        """,
        tenant,
        collection,
    )
    return {
        "claim_count": int(row_value(row, "claim_count", 0) or 0),
        "candidate_fact_count": int(row_value(row, "candidate_fact_count", 0) or 0),
        "linked_candidate_fact_count": int(row_value(row, "linked_candidate_fact_count", 0) or 0),
    }


async def _claim_review_status_findings(
    connection: Any, tenant: str, collection: str | None
) -> list[GovernanceFinding]:
    rows = await fetch_read_only(
        connection,
        """
        SELECT cl.claim_id, cl.review_status, cl.supersedes_claim_id, cl.contradicts_claim_id
        FROM rag_claims cl
        WHERE cl.tenant_id = $1
          AND ($2::text IS NULL OR EXISTS (
            SELECT 1 FROM rag_documents d
            WHERE d.id = cl.source_document_id AND d.tenant_id = cl.tenant_id AND d.collection = $2
          ))
          AND cl.review_status IN ('rejected', 'superseded', 'contradicted', 'invalidated')
        ORDER BY cl.claim_id
        """,
        tenant,
        collection,
    )
    return [
        GovernanceFinding(
            id=f"stale_claim.claim.{row_value(row, 'claim_id', 'unknown')}.review_status",
            severity="warning",
            code="STALE_CLAIM_REVIEW_STATUS",
            message="Claim review status marks the claim stale or suspect",
            resource_type="claim",
            resource_id=str(row_value(row, "claim_id", "unknown")),
            location={
                "review_status": str(row_value(row, "review_status", "")),
                "supersedes_claim_id_present": bool(row_value(row, "supersedes_claim_id")),
                "contradicts_claim_id_present": bool(row_value(row, "contradicts_claim_id")),
            },
        )
        for row in rows
    ]


async def _claim_checksum_findings(
    connection: Any, tenant: str, collection: str | None
) -> list[GovernanceFinding]:
    rows = await fetch_read_only(
        connection,
        """
        SELECT cl.claim_id, cl.source_checksum, c.content_hash, cl.source_span_id, c.id AS chunk_id
        FROM rag_claims cl
        JOIN rag_child_chunks c ON c.id = cl.source_chunk_id AND c.tenant_id = cl.tenant_id
        WHERE cl.tenant_id = $1
          AND ($2::text IS NULL OR EXISTS (
            SELECT 1 FROM rag_documents d
            WHERE d.id = cl.source_document_id AND d.tenant_id = cl.tenant_id AND d.collection = $2
          ))
          AND cl.source_checksum <> c.content_hash
        ORDER BY cl.claim_id
        """,
        tenant,
        collection,
    )
    return [
        GovernanceFinding(
            id=f"stale_claim.claim.{row_value(row, 'claim_id', 'unknown')}.checksum_mismatch",
            severity="error",
            code="STALE_CLAIM_SOURCE_CHECKSUM_MISMATCH",
            message="Claim source checksum no longer matches the current source chunk checksum",
            resource_type="claim",
            resource_id=str(row_value(row, "claim_id", "unknown")),
            location={
                "source_span_id": str(row_value(row, "source_span_id", "")),
                "source_chunk_id": str(row_value(row, "chunk_id", "")),
                "source_checksum_present": bool(row_value(row, "source_checksum")),
                "current_checksum_present": bool(row_value(row, "content_hash")),
            },
        )
        for row in rows
    ]


async def _claim_evidence_source_findings(
    connection: Any, tenant: str, collection: str | None
) -> list[GovernanceFinding]:
    rows = await fetch_read_only(
        connection,
        """
        SELECT cl.claim_id, missing.evidence_id, e.chunk_id AS evidence_chunk_id, cl.source_chunk_id
        FROM rag_claims cl
        CROSS JOIN LATERAL unnest(cl.evidence_ids) AS missing(evidence_id)
        LEFT JOIN rag_evidence_links e
          ON e.tenant_id = cl.tenant_id AND e.evidence_id = missing.evidence_id
        WHERE cl.tenant_id = $1
          AND ($2::text IS NULL OR EXISTS (
            SELECT 1 FROM rag_documents d
            WHERE d.id = cl.source_document_id AND d.tenant_id = cl.tenant_id AND d.collection = $2
          ))
          AND e.evidence_id IS NOT NULL
          AND e.chunk_id <> cl.source_chunk_id
        ORDER BY cl.claim_id, missing.evidence_id
        """,
        tenant,
        collection,
    )
    return [
        GovernanceFinding(
            id=f"stale_claim.claim.{row_value(row, 'claim_id', 'unknown')}.evidence_source.{row_value(row, 'evidence_id', 'unknown')}",
            severity="warning",
            code="STALE_CLAIM_EVIDENCE_SOURCE_MISMATCH",
            message="Claim evidence points at a different source chunk than the claim source span",
            resource_type="claim",
            resource_id=str(row_value(row, "claim_id", "unknown")),
            location={
                "evidence_id": str(row_value(row, "evidence_id", "")),
                "evidence_chunk_id": str(row_value(row, "evidence_chunk_id", "")),
                "source_chunk_id": str(row_value(row, "source_chunk_id", "")),
            },
        )
        for row in rows
    ]


async def _linked_candidate_state_findings(
    connection: Any, tenant: str, collection: str | None
) -> list[GovernanceFinding]:
    rows = await fetch_read_only(
        connection,
        """
        SELECT l.link_id, l.claim_id, f.fact_id, f.status, f.review_required,
               f.invalidated_at, f.deleted_at, f.promoted_relation_id
        FROM rag_claim_links l
        JOIN rag_claims cl ON cl.tenant_id = l.tenant_id AND cl.claim_id = l.claim_id
        JOIN rag_candidate_facts f ON f.tenant_id = l.tenant_id AND f.fact_id = l.owner_id
        WHERE l.tenant_id = $1
          AND l.owner_type = 'candidate_fact'
          AND ($2::text IS NULL OR EXISTS (
            SELECT 1 FROM rag_documents d
            WHERE d.id = cl.source_document_id AND d.tenant_id = cl.tenant_id AND d.collection = $2
          ))
          AND (
            f.status IN ('rejected', 'superseded', 'invalidated', 'deleted', 'conflict_detected')
            OR f.invalidated_at IS NOT NULL
            OR f.deleted_at IS NOT NULL
          )
        ORDER BY l.claim_id, f.fact_id
        """,
        tenant,
        collection,
    )
    return [
        GovernanceFinding(
            id=f"stale_claim.claim.{row_value(row, 'claim_id', 'unknown')}.candidate.{row_value(row, 'fact_id', 'unknown')}.state",
            severity="warning",
            code="STALE_CLAIM_LINKED_CANDIDATE_STATE",
            message="Claim is linked to a candidate fact whose current review state is stale or suspect",
            resource_type="claim",
            resource_id=str(row_value(row, "claim_id", "unknown")),
            location={
                "link_id": str(row_value(row, "link_id", "")),
                "fact_id": str(row_value(row, "fact_id", "")),
                "candidate_status": str(row_value(row, "status", "")),
                "review_required": bool(row_value(row, "review_required")),
                "invalidated": bool(row_value(row, "invalidated_at")),
                "deleted": bool(row_value(row, "deleted_at")),
                "promoted_relation_id": str(row_value(row, "promoted_relation_id", "")),
            },
        )
        for row in rows
    ]


async def _claim_chain_findings(
    connection: Any, tenant: str, collection: str | None
) -> list[GovernanceFinding]:
    rows = await fetch_read_only(
        connection,
        """
        SELECT ch.chain_id, ch.source_claim_id, ch.target_claim_id, ch.link_type,
               ch.status_effect, ch.source_type, ch.source_event_id,
               target.review_status AS target_review_status
        FROM rag_claim_chains ch
        JOIN rag_claims target
          ON target.tenant_id = ch.tenant_id AND target.claim_id = ch.target_claim_id
        WHERE ch.tenant_id = $1
          AND ($2::text IS NULL OR EXISTS (
            SELECT 1 FROM rag_documents d
            WHERE d.id = target.source_document_id
              AND d.tenant_id = target.tenant_id
              AND d.collection = $2
          ))
        ORDER BY ch.link_type, ch.target_claim_id, ch.source_claim_id, ch.chain_id
        """,
        tenant,
        collection,
    )
    findings: list[GovernanceFinding] = []
    for row in rows:
        link_type = str(row_value(row, "link_type", ""))
        lifecycle_status = _lifecycle_for_chain_row(row)
        severity: FindingSeverity = "error" if lifecycle_status == "invalidated" else "warning"
        findings.append(
            GovernanceFinding(
                id=f"stale_claim.chain.{row_value(row, 'chain_id', 'unknown')}.{link_type}",
                severity=severity,
                code="STALE_CLAIM_CHAIN_LIFECYCLE",
                message="Claim chain marks a claim lifecycle state that should be reviewed without mutation",
                resource_type="claim_chain",
                resource_id=str(row_value(row, "chain_id", "unknown")),
                location={
                    "source_claim_id": str(row_value(row, "source_claim_id", "")),
                    "target_claim_id": str(row_value(row, "target_claim_id", "")),
                    "link_type": link_type,
                    "lifecycle_status": lifecycle_status,
                    "target_review_status": str(row_value(row, "target_review_status", "")),
                    "source_type": str(row_value(row, "source_type", "")),
                    "source_event_id": str(row_value(row, "source_event_id", "")),
                    "recommended_next_action": _recommended_chain_action(lifecycle_status),
                    "mutates_state": False,
                },
            )
        )
    return findings


def _lifecycle_for_chain_row(row: Any) -> str:
    review_status = str(row_value(row, "target_review_status", ""))
    link_type = str(row_value(row, "link_type", ""))
    if review_status == "deleted":
        return "deleted"
    if review_status == "invalidated" or link_type == "invalidates":
        return "invalidated"
    if review_status == "superseded" or link_type == "supersedes":
        return "superseded"
    if review_status == "contradicted" or link_type == "contradicts":
        return "disputed"
    return "active"


def _recommended_chain_action(lifecycle_status: str) -> str:
    if lifecycle_status == "invalidated":
        return "audit_invalidated_claim_before_reuse"
    if lifecycle_status == "superseded":
        return "prefer_current_claim_and_keep_superseded_claim_auditable"
    if lifecycle_status == "disputed":
        return "send_to_review_queue_without_false_verdict"
    return "inspect_chain_context"


async def _candidate_promotion_findings(
    connection: Any, tenant: str, collection: str | None
) -> list[GovernanceFinding]:
    rows = await fetch_read_only(
        connection,
        """
        SELECT f.fact_id, f.status, f.promoted_relation_id
        FROM rag_candidate_facts f
        LEFT JOIN rag_relations r ON r.id = f.promoted_relation_id AND r.tenant_id = f.tenant_id
        WHERE f.tenant_id = $1
          AND ($2::text IS NULL OR EXISTS (
            SELECT 1 FROM rag_documents d
            WHERE d.id = f.document_id AND d.tenant_id = f.tenant_id AND d.collection = $2
          ))
          AND f.status = 'promoted'
          AND f.promoted_relation_id IS NOT NULL
          AND r.id IS NULL
        ORDER BY f.fact_id
        """,
        tenant,
        collection,
    )
    return [
        GovernanceFinding(
            id=f"stale_claim.candidate_fact.{row_value(row, 'fact_id', 'unknown')}.missing_promoted_relation",
            severity="error",
            code="STALE_CLAIM_PROMOTED_RELATION_MISSING",
            message="Promoted candidate fact references a promoted relation absent in tenant scope",
            resource_type="candidate_fact",
            resource_id=str(row_value(row, "fact_id", "unknown")),
            location={
                "candidate_status": str(row_value(row, "status", "")),
                "promoted_relation_id": str(row_value(row, "promoted_relation_id", "")),
            },
        )
        for row in rows
    ]


def _unavailable_report(
    *, tenant: str, collection: str | None, dependency: dict[str, Any]
) -> GovernanceReport:
    return GovernanceReport(
        command="stale-claims",
        status="unavailable",
        tenant=tenant,
        collection=collection,
        summary={
            "passed": False,
            "finding_count": 1,
            "dependency_count": 1,
            "message": "stale claim checks could not run because a required dependency is unavailable",
        },
        findings=[
            GovernanceFinding(
                id="stale_claim.dependency.postgres.unavailable",
                severity="error",
                code="STALE_CLAIM_DEPENDENCY_UNAVAILABLE",
                message="Required PostgreSQL dependency is unavailable for stale claim checks",
                resource_type="dependency",
                resource_id="postgres",
            )
        ],
        dependencies=[dependency],
        metadata={"framework_version": "governance.v1", "read_only": True},
    )


def _sort_findings(findings: list[GovernanceFinding]) -> list[GovernanceFinding]:
    return sorted(findings, key=lambda finding: (finding.code, finding.resource_type, finding.id))


__all__ = ["run_stale_claims"]

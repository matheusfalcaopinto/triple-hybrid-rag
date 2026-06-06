# pyright: reportMissingImports=false

"""Read-only provenance integrity checks for governance CLI."""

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
from triple_hybrid_rag.governance.schema import GovernanceFinding, GovernanceReport


def run_provenance_check(*, tenant: str, collection: str | None) -> GovernanceReport:
    """Run deterministic read-only provenance/citation/evidence checks."""

    try:
        result = run_async_check(
            lambda: _run_provenance_check(tenant=tenant, collection=collection)
        )
    except GovernanceDependencyUnavailableError as exc:
        return _unavailable_report(tenant=tenant, collection=collection, dependency=exc.dependency)
    return result


async def _run_provenance_check(*, tenant: str, collection: str | None) -> GovernanceReport:
    async def collect(connection: Any) -> tuple[dict[str, int], list[GovernanceFinding]]:
        counts = await _provenance_counts(connection, tenant, collection)
        findings: list[GovernanceFinding] = []
        findings.extend(await _evidence_reference_findings(connection, tenant, collection))
        findings.extend(await _evidence_span_findings(connection, tenant, collection))
        findings.extend(await _citation_evidence_findings(connection, tenant, collection))
        findings.extend(await _claim_evidence_findings(connection, tenant, collection))
        findings.extend(await _claim_link_findings(connection, tenant))
        return counts, _sort_findings(findings)

    (counts, findings), dependency = await run_read_only_transaction(
        collect, dependency_name="postgres", tenant=tenant
    )
    error_count = sum(1 for finding in findings if finding.severity == "error")
    warning_count = sum(1 for finding in findings if finding.severity == "warning")
    return GovernanceReport(
        command="provenance-check",
        status="fail" if findings else "pass",
        tenant=tenant,
        collection=collection,
        summary={
            "passed": not findings,
            "finding_count": len(findings),
            "error_count": error_count,
            "warning_count": warning_count,
            "evidence_count": counts["evidence_count"],
            "citation_count": counts["citation_count"],
            "claim_count": counts["claim_count"],
            "claim_link_count": counts["claim_link_count"],
            "message": "provenance checks passed"
            if not findings
            else "provenance checks found findings",
        },
        findings=findings,
        dependencies=[dependency],
        metadata={
            "framework_version": "governance.v1",
            "read_only": True,
            "check_scope": "provenance_citation_evidence",
            "tenant_scoped": True,
            "collection_scoped": collection is not None,
        },
    )


async def _provenance_counts(
    connection: Any, tenant: str, collection: str | None
) -> dict[str, int]:
    row = await fetchrow_read_only(
        connection,
        """
        SELECT
          (SELECT COUNT(*) FROM rag_evidence_links e
           WHERE e.tenant_id = $1
             AND ($2::text IS NULL OR EXISTS (
               SELECT 1 FROM rag_documents d
               WHERE d.id = e.document_id AND d.tenant_id = e.tenant_id AND d.collection = $2
             ))) AS evidence_count,
          (SELECT COUNT(*) FROM rag_answer_citations c
           WHERE c.tenant_id = $1
             AND ($2::text IS NULL OR EXISTS (
               SELECT 1 FROM rag_documents d
               WHERE d.id = c.document_id AND d.tenant_id = c.tenant_id AND d.collection = $2
             ))) AS citation_count,
          (SELECT COUNT(*) FROM rag_claims cl
           WHERE cl.tenant_id = $1
             AND ($2::text IS NULL OR EXISTS (
               SELECT 1 FROM rag_documents d
               WHERE d.id = cl.source_document_id AND d.tenant_id = cl.tenant_id AND d.collection = $2
             ))) AS claim_count,
          (SELECT COUNT(*) FROM rag_claim_links l WHERE l.tenant_id = $1) AS claim_link_count
        """,
        tenant,
        collection,
    )
    return {
        "evidence_count": int(row_value(row, "evidence_count", 0) or 0),
        "citation_count": int(row_value(row, "citation_count", 0) or 0),
        "claim_count": int(row_value(row, "claim_count", 0) or 0),
        "claim_link_count": int(row_value(row, "claim_link_count", 0) or 0),
    }


async def _evidence_reference_findings(
    connection: Any, tenant: str, collection: str | None
) -> list[GovernanceFinding]:
    rows = await fetch_read_only(
        connection,
        """
        SELECT e.evidence_id, e.document_id, e.chunk_id
        FROM rag_evidence_links e
        LEFT JOIN rag_documents d ON d.id = e.document_id AND d.tenant_id = e.tenant_id
        LEFT JOIN rag_child_chunks c ON c.id = e.chunk_id AND c.tenant_id = e.tenant_id
        WHERE e.tenant_id = $1
          AND ($2::text IS NULL OR d.collection = $2)
          AND (d.id IS NULL OR c.id IS NULL)
        ORDER BY e.evidence_id
        """,
        tenant,
        collection,
    )
    return [
        GovernanceFinding(
            id=f"provenance.evidence.{row_value(row, 'evidence_id', 'unknown')}.orphan_source",
            severity="error",
            code="PROVENANCE_EVIDENCE_ORPHAN_SOURCE",
            message="Evidence link references an absent tenant-scoped document or chunk",
            resource_type="evidence_link",
            resource_id=str(row_value(row, "evidence_id", "unknown")),
            location={
                "document_id": str(row_value(row, "document_id", "")),
                "chunk_id": str(row_value(row, "chunk_id", "")),
            },
        )
        for row in rows
    ]


async def _evidence_span_findings(
    connection: Any, tenant: str, collection: str | None
) -> list[GovernanceFinding]:
    rows = await fetch_read_only(
        connection,
        """
        SELECT e.evidence_id, e.page_start, e.page_end, e.char_start, e.char_end
        FROM rag_evidence_links e
        WHERE e.tenant_id = $1
          AND ($2::text IS NULL OR EXISTS (
            SELECT 1 FROM rag_documents d
            WHERE d.id = e.document_id AND d.tenant_id = e.tenant_id AND d.collection = $2
          ))
          AND (
            e.page_start IS NULL OR e.page_end IS NULL OR e.char_start IS NULL OR e.char_end IS NULL
            OR e.page_start < 1 OR e.page_end < e.page_start OR e.char_start < 0 OR e.char_end < e.char_start
          )
        ORDER BY e.evidence_id
        """,
        tenant,
        collection,
    )
    return [
        GovernanceFinding(
            id=f"provenance.evidence.{row_value(row, 'evidence_id', 'unknown')}.invalid_span",
            severity="warning",
            code="PROVENANCE_EVIDENCE_INVALID_SPAN",
            message="Evidence link span is incomplete or outside the expected page/character ordering",
            resource_type="evidence_link",
            resource_id=str(row_value(row, "evidence_id", "unknown")),
            location={
                "page_start": row_value(row, "page_start"),
                "page_end": row_value(row, "page_end"),
                "char_start": row_value(row, "char_start"),
                "char_end": row_value(row, "char_end"),
            },
        )
        for row in rows
    ]


async def _citation_evidence_findings(
    connection: Any, tenant: str, collection: str | None
) -> list[GovernanceFinding]:
    rows = await fetch_read_only(
        connection,
        """
        SELECT c.citation_id, c.label, missing.evidence_id
        FROM rag_answer_citations c
        CROSS JOIN LATERAL unnest(c.evidence_ids) AS missing(evidence_id)
        LEFT JOIN rag_evidence_links e
          ON e.tenant_id = c.tenant_id AND e.evidence_id = missing.evidence_id
        WHERE c.tenant_id = $1
          AND ($2::text IS NULL OR EXISTS (
            SELECT 1 FROM rag_documents d
            WHERE d.id = c.document_id AND d.tenant_id = c.tenant_id AND d.collection = $2
          ))
          AND e.evidence_id IS NULL
        ORDER BY c.citation_id, missing.evidence_id
        """,
        tenant,
        collection,
    )
    return [
        GovernanceFinding(
            id=f"provenance.citation.{row_value(row, 'citation_id', 'unknown')}.missing_evidence.{row_value(row, 'evidence_id', 'unknown')}",
            severity="error",
            code="PROVENANCE_CITATION_MISSING_EVIDENCE",
            message="Answer citation references an evidence id that is absent in the tenant scope",
            resource_type="citation",
            resource_id=str(row_value(row, "citation_id", "unknown")),
            location={
                "label": str(row_value(row, "label", "")),
                "evidence_id": str(row_value(row, "evidence_id", "")),
            },
        )
        for row in rows
    ]


async def _claim_evidence_findings(
    connection: Any, tenant: str, collection: str | None
) -> list[GovernanceFinding]:
    rows = await fetch_read_only(
        connection,
        """
        SELECT cl.claim_id, missing.evidence_id
        FROM rag_claims cl
        CROSS JOIN LATERAL unnest(cl.evidence_ids) AS missing(evidence_id)
        LEFT JOIN rag_evidence_links e
          ON e.tenant_id = cl.tenant_id AND e.evidence_id = missing.evidence_id
        WHERE cl.tenant_id = $1
          AND ($2::text IS NULL OR EXISTS (
            SELECT 1 FROM rag_documents d
            WHERE d.id = cl.source_document_id AND d.tenant_id = cl.tenant_id AND d.collection = $2
          ))
          AND e.evidence_id IS NULL
        ORDER BY cl.claim_id, missing.evidence_id
        """,
        tenant,
        collection,
    )
    return [
        GovernanceFinding(
            id=f"provenance.claim.{row_value(row, 'claim_id', 'unknown')}.missing_evidence.{row_value(row, 'evidence_id', 'unknown')}",
            severity="error",
            code="PROVENANCE_CLAIM_MISSING_EVIDENCE",
            message="Claim references an evidence id that is absent in the tenant scope",
            resource_type="claim",
            resource_id=str(row_value(row, "claim_id", "unknown")),
            location={"evidence_id": str(row_value(row, "evidence_id", ""))},
        )
        for row in rows
    ]


async def _claim_link_findings(connection: Any, tenant: str) -> list[GovernanceFinding]:
    rows = await fetch_read_only(
        connection,
        """
        SELECT l.link_id, l.owner_type, l.owner_id, l.claim_id
        FROM rag_claim_links l
        LEFT JOIN rag_claims cl ON cl.tenant_id = l.tenant_id AND cl.claim_id = l.claim_id
        LEFT JOIN rag_candidate_facts f
          ON l.owner_type = 'candidate_fact' AND f.tenant_id = l.tenant_id AND f.fact_id = l.owner_id
        LEFT JOIN rag_answer_citations c
          ON l.owner_type = 'citation' AND c.tenant_id = l.tenant_id AND c.citation_id = l.owner_id
        LEFT JOIN rag_query_traces t
          ON l.owner_type = 'trace' AND t.tenant_id = l.tenant_id AND t.trace_id = l.owner_id
        WHERE l.tenant_id = $1
          AND (
            cl.claim_id IS NULL
            OR (l.owner_type = 'candidate_fact' AND f.fact_id IS NULL)
            OR (l.owner_type = 'citation' AND c.citation_id IS NULL)
            OR (l.owner_type = 'trace' AND t.trace_id IS NULL)
          )
        ORDER BY l.link_id
        """,
        tenant,
    )
    return [
        GovernanceFinding(
            id=f"provenance.claim_link.{row_value(row, 'link_id', 'unknown')}.orphan_reference",
            severity="error",
            code="PROVENANCE_CLAIM_LINK_ORPHAN_REFERENCE",
            message="Claim link references an absent claim or tenant-scoped owner",
            resource_type="claim_link",
            resource_id=str(row_value(row, "link_id", "unknown")),
            location={
                "owner_type": str(row_value(row, "owner_type", "")),
                "owner_id": str(row_value(row, "owner_id", "")),
                "claim_id": str(row_value(row, "claim_id", "")),
            },
        )
        for row in rows
    ]


def _unavailable_report(
    *, tenant: str, collection: str | None, dependency: dict[str, Any]
) -> GovernanceReport:
    return GovernanceReport(
        command="provenance-check",
        status="unavailable",
        tenant=tenant,
        collection=collection,
        summary={
            "passed": False,
            "finding_count": 1,
            "dependency_count": 1,
            "message": "provenance checks could not run because a required dependency is unavailable",
        },
        findings=[
            GovernanceFinding(
                id="provenance.dependency.postgres.unavailable",
                severity="error",
                code="PROVENANCE_CHECK_DEPENDENCY_UNAVAILABLE",
                message="Required PostgreSQL dependency is unavailable for provenance checks",
                resource_type="dependency",
                resource_id="postgres",
            )
        ],
        dependencies=[dependency],
        metadata={"framework_version": "governance.v1", "read_only": True},
    )


def _sort_findings(findings: list[GovernanceFinding]) -> list[GovernanceFinding]:
    return sorted(findings, key=lambda finding: (finding.code, finding.resource_type, finding.id))


__all__ = ["run_provenance_check"]

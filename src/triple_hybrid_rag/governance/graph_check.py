# pyright: reportMissingImports=false

"""Read-only graph integrity checks for governance CLI."""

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


def run_graph_check(*, tenant: str, collection: str | None) -> GovernanceReport:
    """Run deterministic read-only graph integrity checks."""

    try:
        result = run_async_check(lambda: _run_graph_check(tenant=tenant, collection=collection))
    except GovernanceDependencyUnavailableError as exc:
        return _unavailable_report(tenant=tenant, collection=collection, dependency=exc.dependency)
    return result


async def _run_graph_check(*, tenant: str, collection: str | None) -> GovernanceReport:
    async def collect(connection: Any) -> tuple[dict[str, int], list[GovernanceFinding]]:
        schema_findings = await _required_table_findings(connection)
        if schema_findings:
            return _empty_counts(), _sort_findings(schema_findings)
        counts = await _graph_counts(connection, tenant, collection)
        code_counts = await _code_graph_counts(connection, tenant)
        counts.update(code_counts)
        findings: list[GovernanceFinding] = []
        findings.extend(await _orphan_relation_findings(connection, tenant, collection))
        findings.extend(await _cross_tenant_relation_findings(connection, tenant, collection))
        findings.extend(await _orphan_mention_findings(connection, tenant, collection))
        findings.extend(await _confidence_findings(connection, tenant, collection))
        findings.extend(await _code_edge_endpoint_findings(connection, tenant))
        findings.extend(await _code_edge_cross_tenant_findings(connection, tenant))
        findings.extend(await _code_edge_namespace_findings(connection, tenant))
        findings.extend(await _code_edge_quality_findings(connection, tenant))
        return counts, _sort_findings(findings)

    (counts, findings), dependency = await run_read_only_transaction(
        collect, dependency_name="postgres", tenant=tenant
    )
    error_count = sum(1 for finding in findings if finding.severity == "error")
    warning_count = sum(1 for finding in findings if finding.severity == "warning")
    return GovernanceReport(
        command="graph-check",
        status="fail" if findings else "pass",
        tenant=tenant,
        collection=collection,
        summary={
            "passed": not findings,
            "finding_count": len(findings),
            "error_count": error_count,
            "warning_count": warning_count,
            "entity_count": counts["entity_count"],
            "relation_count": counts["relation_count"],
            "mention_count": counts["mention_count"],
            "code_file_count": counts["code_file_count"],
            "code_module_count": counts["code_module_count"],
            "code_symbol_count": counts["code_symbol_count"],
            "code_edge_count": counts["code_edge_count"],
            "message": "graph integrity checks passed"
            if not findings
            else "graph integrity checks found findings",
        },
        findings=findings,
        dependencies=[dependency],
        metadata={
            "framework_version": "governance.v1",
            "read_only": True,
            "check_scope": "graph_integrity",
            "tenant_scoped": True,
            "collection_scoped": collection is not None,
        },
    )


_REQUIRED_GRAPH_TABLES: tuple[str, ...] = (
    "rag_documents",
    "rag_child_chunks",
    "rag_entities",
    "rag_relations",
    "rag_entity_mentions",
    "rag_code_files",
    "rag_code_modules",
    "rag_code_symbols",
    "rag_code_edges",
)


def _empty_counts() -> dict[str, int]:
    return {
        "entity_count": 0,
        "relation_count": 0,
        "mention_count": 0,
        "code_file_count": 0,
        "code_module_count": 0,
        "code_symbol_count": 0,
        "code_edge_count": 0,
    }


async def _required_table_findings(connection: Any) -> list[GovernanceFinding]:
    rows = await fetch_read_only(
        connection,
        """
        /* governance:graph_required_tables */
        SELECT required.table_name
        FROM unnest($1::text[]) AS required(table_name)
        WHERE to_regclass('public.' || required.table_name) IS NULL
        ORDER BY required.table_name
        """,
        list(_REQUIRED_GRAPH_TABLES),
    )
    return [
        GovernanceFinding(
            id=f"graph.schema.{row_value(row, 'table_name', 'unknown')}.missing",
            severity="error",
            code="GRAPH_CHECK_REQUIRED_TABLE_MISSING",
            message="Graph integrity check requires a schema table that is absent",
            resource_type="database_table",
            resource_id=str(row_value(row, "table_name", "unknown")),
            location={"schema": "public", "table": str(row_value(row, "table_name", "unknown"))},
        )
        for row in rows
    ]


async def _graph_counts(connection: Any, tenant: str, collection: str | None) -> dict[str, int]:
    row = await fetchrow_read_only(
        connection,
        """
        SELECT
          (SELECT COUNT(*) FROM rag_entities e
           WHERE e.tenant_id = $1
             AND ($2::text IS NULL OR EXISTS (
               SELECT 1 FROM rag_documents d
               WHERE d.id = e.document_id AND d.tenant_id = e.tenant_id AND d.collection = $2
             ))) AS entity_count,
          (SELECT COUNT(*) FROM rag_relations r
           WHERE r.tenant_id = $1
             AND ($2::text IS NULL OR EXISTS (
               SELECT 1 FROM rag_documents d
               WHERE d.id = r.document_id AND d.tenant_id = r.tenant_id AND d.collection = $2
             ))) AS relation_count,
          (SELECT COUNT(*) FROM rag_entity_mentions m
           WHERE m.tenant_id = $1
             AND ($2::text IS NULL OR EXISTS (
               SELECT 1 FROM rag_documents d
               WHERE d.id = m.document_id AND d.tenant_id = m.tenant_id AND d.collection = $2
             ))) AS mention_count
        """,
        tenant,
        collection,
    )
    return {
        "entity_count": int(row_value(row, "entity_count", 0) or 0),
        "relation_count": int(row_value(row, "relation_count", 0) or 0),
        "mention_count": int(row_value(row, "mention_count", 0) or 0),
    }


async def _code_graph_counts(connection: Any, tenant: str) -> dict[str, int]:
    row = await fetchrow_read_only(
        connection,
        """
        SELECT
          (SELECT COUNT(*) FROM rag_code_files f WHERE f.tenant_id = $1) AS code_file_count,
          (SELECT COUNT(*) FROM rag_code_modules m WHERE m.tenant_id = $1) AS code_module_count,
          (SELECT COUNT(*) FROM rag_code_symbols s WHERE s.tenant_id = $1) AS code_symbol_count,
          (SELECT COUNT(*) FROM rag_code_edges e WHERE e.tenant_id = $1) AS code_edge_count
        """,
        tenant,
    )
    return {
        "code_file_count": int(row_value(row, "code_file_count", 0) or 0),
        "code_module_count": int(row_value(row, "code_module_count", 0) or 0),
        "code_symbol_count": int(row_value(row, "code_symbol_count", 0) or 0),
        "code_edge_count": int(row_value(row, "code_edge_count", 0) or 0),
    }


async def _orphan_relation_findings(
    connection: Any, tenant: str, collection: str | None
) -> list[GovernanceFinding]:
    rows = await fetch_read_only(
        connection,
        """
        SELECT r.id AS relation_id, r.subject_entity_id, r.object_entity_id
        FROM rag_relations r
        LEFT JOIN rag_entities s ON s.id = r.subject_entity_id AND s.tenant_id = r.tenant_id
        LEFT JOIN rag_entities o ON o.id = r.object_entity_id AND o.tenant_id = r.tenant_id
        WHERE r.tenant_id = $1
          AND ($2::text IS NULL OR EXISTS (
            SELECT 1 FROM rag_documents d
            WHERE d.id = r.document_id AND d.tenant_id = r.tenant_id AND d.collection = $2
          ))
          AND (s.id IS NULL OR o.id IS NULL)
        ORDER BY r.id::text
        """,
        tenant,
        collection,
    )
    findings: list[GovernanceFinding] = []
    for row in rows:
        relation_id = str(row_value(row, "relation_id", "unknown"))
        findings.append(
            GovernanceFinding(
                id=f"graph.relation.{relation_id}.orphan_endpoint",
                severity="error",
                code="GRAPH_RELATION_ORPHAN_ENDPOINT",
                message="Graph relation references an entity endpoint that is absent in the tenant scope",
                resource_type="relation",
                resource_id=relation_id,
                location={
                    "subject_entity_id": str(row_value(row, "subject_entity_id", "")),
                    "object_entity_id": str(row_value(row, "object_entity_id", "")),
                },
            )
        )
    return findings


async def _cross_tenant_relation_findings(
    connection: Any, tenant: str, collection: str | None
) -> list[GovernanceFinding]:
    rows = await fetch_read_only(
        connection,
        """
        SELECT r.id AS relation_id, s.tenant_id AS subject_tenant, o.tenant_id AS object_tenant
        FROM rag_relations r
        JOIN rag_entities s ON s.id = r.subject_entity_id
        JOIN rag_entities o ON o.id = r.object_entity_id
        WHERE r.tenant_id = $1
          AND ($2::text IS NULL OR EXISTS (
            SELECT 1 FROM rag_documents d
            WHERE d.id = r.document_id AND d.tenant_id = r.tenant_id AND d.collection = $2
          ))
          AND (s.tenant_id <> r.tenant_id OR o.tenant_id <> r.tenant_id)
        ORDER BY r.id::text
        """,
        tenant,
        collection,
    )
    return [
        GovernanceFinding(
            id=f"graph.relation.{row_value(row, 'relation_id', 'unknown')}.cross_tenant_endpoint",
            severity="error",
            code="GRAPH_RELATION_CROSS_TENANT_ENDPOINT",
            message="Graph relation endpoint resolves outside the requested tenant scope",
            resource_type="relation",
            resource_id=str(row_value(row, "relation_id", "unknown")),
            location={
                "subject_tenant": str(row_value(row, "subject_tenant", "")),
                "object_tenant": str(row_value(row, "object_tenant", "")),
            },
        )
        for row in rows
    ]


async def _orphan_mention_findings(
    connection: Any, tenant: str, collection: str | None
) -> list[GovernanceFinding]:
    rows = await fetch_read_only(
        connection,
        """
        SELECT m.id AS mention_id, m.entity_id, m.child_chunk_id
        FROM rag_entity_mentions m
        LEFT JOIN rag_entities e ON e.id = m.entity_id AND e.tenant_id = m.tenant_id
        LEFT JOIN rag_child_chunks c ON c.id = m.child_chunk_id AND c.tenant_id = m.tenant_id
        WHERE m.tenant_id = $1
          AND ($2::text IS NULL OR EXISTS (
            SELECT 1 FROM rag_documents d
            WHERE d.id = m.document_id AND d.tenant_id = m.tenant_id AND d.collection = $2
          ))
          AND (e.id IS NULL OR (m.child_chunk_id IS NOT NULL AND c.id IS NULL))
        ORDER BY m.id::text
        """,
        tenant,
        collection,
    )
    return [
        GovernanceFinding(
            id=f"graph.mention.{row_value(row, 'mention_id', 'unknown')}.orphan_reference",
            severity="error",
            code="GRAPH_MENTION_ORPHAN_REFERENCE",
            message="Graph entity mention references an absent tenant-scoped entity or chunk",
            resource_type="entity_mention",
            resource_id=str(row_value(row, "mention_id", "unknown")),
            location={
                "entity_id": str(row_value(row, "entity_id", "")),
                "child_chunk_id": str(row_value(row, "child_chunk_id", "")),
            },
        )
        for row in rows
    ]


async def _confidence_findings(
    connection: Any, tenant: str, collection: str | None
) -> list[GovernanceFinding]:
    rows = await fetch_read_only(
        connection,
        """
        SELECT 'relation' AS resource_type, r.id::text AS resource_id, r.confidence AS confidence
        FROM rag_relations r
        WHERE r.tenant_id = $1
          AND ($2::text IS NULL OR EXISTS (
            SELECT 1 FROM rag_documents d
            WHERE d.id = r.document_id AND d.tenant_id = r.tenant_id AND d.collection = $2
          ))
          AND (r.confidence IS NULL OR r.confidence < 0 OR r.confidence > 1)
        UNION ALL
        SELECT 'entity_mention' AS resource_type, m.id::text AS resource_id, m.confidence AS confidence
        FROM rag_entity_mentions m
        WHERE m.tenant_id = $1
          AND ($2::text IS NULL OR EXISTS (
            SELECT 1 FROM rag_documents d
            WHERE d.id = m.document_id AND d.tenant_id = m.tenant_id AND d.collection = $2
          ))
          AND (m.confidence IS NULL OR m.confidence < 0 OR m.confidence > 1)
        ORDER BY resource_type, resource_id
        """,
        tenant,
        collection,
    )
    return [
        GovernanceFinding(
            id=f"graph.{row_value(row, 'resource_type', 'resource')}.{row_value(row, 'resource_id', 'unknown')}.confidence_range",
            severity="warning",
            code="GRAPH_CONFIDENCE_OUT_OF_RANGE",
            message="Graph confidence should be between 0 and 1",
            resource_type=str(row_value(row, "resource_type", "graph_resource")),
            resource_id=str(row_value(row, "resource_id", "unknown")),
            location={"confidence": row_value(row, "confidence")},
        )
        for row in rows
    ]


async def _code_edge_endpoint_findings(connection: Any, tenant: str) -> list[GovernanceFinding]:
    rows = await fetch_read_only(
        connection,
        """
        /* governance:code_edge_endpoint */
        WITH code_nodes AS (
          SELECT tenant_id, repository_id, 'code_file' AS node_type, file_id AS node_id FROM rag_code_files
          UNION ALL
          SELECT m.tenant_id, f.repository_id, 'code_module' AS node_type, m.module_id AS node_id
          FROM rag_code_modules m
          JOIN rag_code_files f ON f.tenant_id = m.tenant_id AND f.file_id = m.file_id
          UNION ALL
          SELECT s.tenant_id, f.repository_id, 'code_symbol' AS node_type, s.symbol_id AS node_id
          FROM rag_code_symbols s
          JOIN rag_code_files f ON f.tenant_id = s.tenant_id AND f.file_id = s.file_id
        ), edge_endpoints AS (
          SELECT edge_id, tenant_id, repository_id, 'source' AS endpoint_role,
                 source_node_type AS node_type, source_node_id AS node_id
          FROM rag_code_edges
          WHERE tenant_id = $1
          UNION ALL
          SELECT edge_id, tenant_id, repository_id, 'target' AS endpoint_role,
                 target_node_type AS node_type, target_node_id AS node_id
          FROM rag_code_edges
          WHERE tenant_id = $1
        )
        SELECT ep.edge_id, ep.endpoint_role, ep.node_type, ep.node_id
        FROM edge_endpoints ep
        LEFT JOIN code_nodes n
          ON n.tenant_id = ep.tenant_id
         AND n.repository_id = ep.repository_id
         AND n.node_type = ep.node_type
         AND n.node_id = ep.node_id
        WHERE n.node_id IS NULL
        ORDER BY ep.edge_id, ep.endpoint_role
        """,
        tenant,
    )
    return [
        GovernanceFinding(
            id=f"graph.code_edge.{row_value(row, 'edge_id', 'unknown')}.{row_value(row, 'endpoint_role', 'endpoint')}.orphan_endpoint",
            severity="error",
            code="GRAPH_CODE_EDGE_ORPHAN_ENDPOINT",
            message="Code graph edge references an absent endpoint in the tenant code namespace",
            resource_type="code_edge",
            resource_id=str(row_value(row, "edge_id", "unknown")),
            location={
                "endpoint_role": str(row_value(row, "endpoint_role", "")),
                "node_type": str(row_value(row, "node_type", "")),
                "node_id": str(row_value(row, "node_id", "")),
            },
        )
        for row in rows
    ]


async def _code_edge_cross_tenant_findings(connection: Any, tenant: str) -> list[GovernanceFinding]:
    rows = await fetch_read_only(
        connection,
        """
        /* governance:code_edge_cross_tenant */
        WITH code_nodes AS (
          SELECT tenant_id, repository_id, 'code_file' AS node_type, file_id AS node_id FROM rag_code_files
          UNION ALL
          SELECT m.tenant_id, f.repository_id, 'code_module' AS node_type, m.module_id AS node_id
          FROM rag_code_modules m
          JOIN rag_code_files f ON f.tenant_id = m.tenant_id AND f.file_id = m.file_id
          UNION ALL
          SELECT s.tenant_id, f.repository_id, 'code_symbol' AS node_type, s.symbol_id AS node_id
          FROM rag_code_symbols s
          JOIN rag_code_files f ON f.tenant_id = s.tenant_id AND f.file_id = s.file_id
        ), edge_endpoints AS (
          SELECT edge_id, tenant_id, repository_id, 'source' AS endpoint_role,
                 source_node_type AS node_type, source_node_id AS node_id
          FROM rag_code_edges
          WHERE tenant_id = $1
          UNION ALL
          SELECT edge_id, tenant_id, repository_id, 'target' AS endpoint_role,
                 target_node_type AS node_type, target_node_id AS node_id
          FROM rag_code_edges
          WHERE tenant_id = $1
        )
        SELECT ep.edge_id, ep.endpoint_role, ep.node_type, ep.node_id, foreign_node.tenant_id AS endpoint_tenant
        FROM edge_endpoints ep
          JOIN code_nodes foreign_node
          ON foreign_node.repository_id = ep.repository_id
         AND foreign_node.node_type = ep.node_type
         AND foreign_node.node_id = ep.node_id
         AND foreign_node.tenant_id <> ep.tenant_id
        WHERE NOT EXISTS (
          SELECT 1 FROM code_nodes local_node
          WHERE local_node.tenant_id = ep.tenant_id
            AND local_node.repository_id = ep.repository_id
            AND local_node.node_type = ep.node_type
            AND local_node.node_id = ep.node_id
        )
        ORDER BY ep.edge_id, ep.endpoint_role, foreign_node.tenant_id
        """,
        tenant,
    )
    return [
        GovernanceFinding(
            id=f"graph.code_edge.{row_value(row, 'edge_id', 'unknown')}.{row_value(row, 'endpoint_role', 'endpoint')}.cross_tenant_endpoint",
            severity="error",
            code="GRAPH_CODE_EDGE_CROSS_TENANT_ENDPOINT",
            message="Code graph edge endpoint resolves outside the requested tenant code namespace",
            resource_type="code_edge",
            resource_id=str(row_value(row, "edge_id", "unknown")),
            location={
                "endpoint_role": str(row_value(row, "endpoint_role", "")),
                "node_type": str(row_value(row, "node_type", "")),
                "node_id": str(row_value(row, "node_id", "")),
                "endpoint_tenant_mismatch": bool(row_value(row, "endpoint_tenant", "")),
            },
        )
        for row in rows
    ]


async def _code_edge_namespace_findings(connection: Any, tenant: str) -> list[GovernanceFinding]:
    rows = await fetch_read_only(
        connection,
        """
        /* governance:code_edge_namespace */
        SELECT edge_id, relation_type, source_node_type, target_node_type
        FROM rag_code_edges
        WHERE tenant_id = $1
          AND NOT (
            (relation_type = 'defines' AND source_node_type = 'code_file' AND target_node_type = 'code_module')
            OR (relation_type = 'defines' AND source_node_type = 'code_module' AND target_node_type = 'code_symbol')
            OR (relation_type = 'imports' AND source_node_type = 'code_module' AND target_node_type = 'code_module')
            OR (relation_type = 'depends_on' AND source_node_type = 'code_module' AND target_node_type = 'code_module')
          )
        ORDER BY edge_id
        """,
        tenant,
    )
    return [
        GovernanceFinding(
            id=f"graph.code_edge.{row_value(row, 'edge_id', 'unknown')}.invalid_namespace",
            severity="error",
            code="GRAPH_CODE_EDGE_INVALID_NAMESPACE",
            message="Code graph edge relation type is not compatible with its source and target node types",
            resource_type="code_edge",
            resource_id=str(row_value(row, "edge_id", "unknown")),
            location={
                "relation_type": str(row_value(row, "relation_type", "")),
                "source_node_type": str(row_value(row, "source_node_type", "")),
                "target_node_type": str(row_value(row, "target_node_type", "")),
            },
        )
        for row in rows
    ]


async def _code_edge_quality_findings(connection: Any, tenant: str) -> list[GovernanceFinding]:
    rows = await fetch_read_only(
        connection,
        """
        /* governance:code_edge_quality */
        SELECT edge_id, confidence, metadata->>'authority' AS authority,
               metadata->>'target_status' AS target_status
        FROM rag_code_edges
        WHERE tenant_id = $1
          AND (
            confidence < 0.5
            OR COALESCE(metadata->>'authority', 'authoritative') <> 'authoritative'
            OR (metadata ? 'target_status' AND metadata->>'target_status' <> 'resolved')
          )
        ORDER BY edge_id
        """,
        tenant,
    )
    return [
        GovernanceFinding(
            id=f"graph.code_edge.{row_value(row, 'edge_id', 'unknown')}.quality",
            severity="warning",
            code="GRAPH_CODE_EDGE_LOW_AUTHORITY",
            message="Code graph edge is low-confidence or marked non-authoritative by current schema metadata",
            resource_type="code_edge",
            resource_id=str(row_value(row, "edge_id", "unknown")),
            location={
                "confidence": row_value(row, "confidence"),
                "authority": str(row_value(row, "authority", "")),
                "target_status": str(row_value(row, "target_status", "")),
            },
        )
        for row in rows
    ]


def _unavailable_report(
    *, tenant: str, collection: str | None, dependency: dict[str, Any]
) -> GovernanceReport:
    return GovernanceReport(
        command="graph-check",
        status="unavailable",
        tenant=tenant,
        collection=collection,
        summary={
            "passed": False,
            "finding_count": 1,
            "dependency_count": 1,
            "message": "graph integrity checks could not run because a required dependency is unavailable",
        },
        findings=[
            GovernanceFinding(
                id="graph.dependency.postgres.unavailable",
                severity="error",
                code="GRAPH_CHECK_DEPENDENCY_UNAVAILABLE",
                message="Required PostgreSQL dependency is unavailable for graph integrity checks",
                resource_type="dependency",
                resource_id="postgres",
            )
        ],
        dependencies=[dependency],
        metadata={"framework_version": "governance.v1", "read_only": True},
    )


def _sort_findings(findings: list[GovernanceFinding]) -> list[GovernanceFinding]:
    return sorted(findings, key=lambda finding: (finding.code, finding.resource_type, finding.id))


__all__ = ["run_graph_check"]

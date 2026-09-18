"""Graph and provenance governance CLI checks."""

from __future__ import annotations

import copy
import json
import re
from typing import Any

import asyncpg
import pytest

from triple_hybrid_rag import cli

_MUTATING_SQL = re.compile(
    r"\b(ALTER|CREATE|DELETE|DROP|GRANT|INSERT|MERGE|REINDEX|REVOKE|TRUNCATE|UPDATE|VACUUM)\b",
    re.IGNORECASE,
)


class _ReadOnlyTransaction:
    def __init__(self, connection: _FakeGovernanceConnection, *, readonly: bool = False) -> None:
        self.connection = connection
        self.readonly = readonly

    async def __aenter__(self) -> _ReadOnlyTransaction:
        self.connection.transactions.append({"readonly": self.readonly})
        return self

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        return None


class _FakeGovernanceConnection:
    def __init__(self, rows: dict[str, list[dict[str, Any]]]) -> None:
        self.rows = rows
        self.executed_sql: list[str] = []
        self.transactions: list[dict[str, bool]] = []
        self.closed = False

    def transaction(self, *, readonly: bool = False) -> _ReadOnlyTransaction:
        return _ReadOnlyTransaction(self, readonly=readonly)

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any]:
        self._record(query)
        if "set_config('app.tenant_id'" in query:
            return {"tenant_context": args[0]}
        tenant = str(args[0])
        if "entity_count" in query:
            return {
                "entity_count": self._tenant_count("entities", tenant),
                "relation_count": self._tenant_count("relations", tenant),
                "mention_count": self._tenant_count("mentions", tenant),
            }
        if "code_file_count" in query:
            return {
                "code_file_count": self._tenant_count("code_files", tenant),
                "code_module_count": self._tenant_count("code_modules", tenant),
                "code_symbol_count": self._tenant_count("code_symbols", tenant),
                "code_edge_count": self._tenant_count("code_edges", tenant),
            }
        if "evidence_count" in query:
            return {
                "evidence_count": self._tenant_count("evidence", tenant),
                "citation_count": self._tenant_count("citations", tenant),
                "claim_count": self._tenant_count("claims", tenant),
                "claim_link_count": self._tenant_count("claim_links", tenant),
            }
        raise AssertionError(f"unexpected fetchrow query: {query}")

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        self._record(query)
        tenant = str(args[0])
        if "governance:graph_required_tables" in query:
            return self.rows.get("missing_graph_tables", [])
        if "governance:code_edge_endpoint" in query:
            return self._orphan_code_edge_endpoints(tenant)
        if "governance:code_edge_cross_tenant" in query:
            return self._cross_tenant_code_edge_endpoints(tenant)
        if "governance:code_edge_namespace" in query:
            return self._invalid_code_edge_namespaces(tenant)
        if "governance:code_edge_quality" in query:
            return self._low_authority_code_edges(tenant)
        if "FROM rag_relations r" in query and "LEFT JOIN rag_entities s" in query:
            return self._orphan_relations(tenant)
        if "JOIN rag_entities s ON s.id = r.subject_entity_id" in query:
            return self._cross_tenant_relations(tenant)
        if "FROM rag_entity_mentions m" in query and "LEFT JOIN rag_entities e" in query:
            return self._orphan_mentions(tenant)
        if "GRAPH_CONFIDENCE" not in query and "UNION ALL" in query:
            return self._bad_graph_confidence(tenant)
        if "FROM rag_evidence_links e" in query and "LEFT JOIN rag_documents" in query:
            return self._orphan_evidence_sources(tenant)
        if "FROM rag_evidence_links e" in query and "page_start" in query:
            return self._bad_evidence_spans(tenant)
        if "FROM rag_answer_citations c" in query and "unnest(c.evidence_ids)" in query:
            return self._citations_missing_evidence(tenant)
        if "FROM rag_claims cl" in query and "unnest(cl.evidence_ids)" in query:
            return self._claims_missing_evidence(tenant)
        if "FROM rag_claim_links l" in query:
            return self._orphan_claim_links(tenant)
        raise AssertionError(f"unexpected fetch query: {query}")

    async def close(self) -> None:
        self.closed = True

    def snapshot(self) -> dict[str, Any]:
        return copy.deepcopy(self.rows)

    def _record(self, query: str) -> None:
        assert not _MUTATING_SQL.search(query)
        self.executed_sql.append(query)

    def _tenant_count(self, table: str, tenant: str) -> int:
        return sum(1 for row in self.rows[table] if row["tenant_id"] == tenant)

    def _orphan_relations(self, tenant: str) -> list[dict[str, Any]]:
        entity_ids = {row["id"] for row in self.rows["entities"] if row["tenant_id"] == tenant}
        return sorted(
            [
                {
                    "relation_id": row["id"],
                    "subject_entity_id": row["subject_entity_id"],
                    "object_entity_id": row["object_entity_id"],
                }
                for row in self.rows["relations"]
                if row["tenant_id"] == tenant
                and (
                    row["subject_entity_id"] not in entity_ids
                    or row["object_entity_id"] not in entity_ids
                )
            ],
            key=lambda row: row["relation_id"],
        )

    def _cross_tenant_relations(self, tenant: str) -> list[dict[str, Any]]:
        entities = {row["id"]: row for row in self.rows["entities"]}
        rows: list[dict[str, Any]] = []
        for relation in self.rows["relations"]:
            if relation["tenant_id"] != tenant:
                continue
            subject = entities.get(relation["subject_entity_id"])
            obj = entities.get(relation["object_entity_id"])
            if subject and obj and (subject["tenant_id"] != tenant or obj["tenant_id"] != tenant):
                rows.append(
                    {
                        "relation_id": relation["id"],
                        "subject_tenant": subject["tenant_id"],
                        "object_tenant": obj["tenant_id"],
                    }
                )
        return sorted(rows, key=lambda row: row["relation_id"])

    def _orphan_mentions(self, tenant: str) -> list[dict[str, Any]]:
        entity_ids = {row["id"] for row in self.rows["entities"] if row["tenant_id"] == tenant}
        chunk_ids = {row["id"] for row in self.rows["chunks"] if row["tenant_id"] == tenant}
        return sorted(
            [
                {
                    "mention_id": row["id"],
                    "entity_id": row["entity_id"],
                    "child_chunk_id": row["child_chunk_id"],
                }
                for row in self.rows["mentions"]
                if row["tenant_id"] == tenant
                and (row["entity_id"] not in entity_ids or row["child_chunk_id"] not in chunk_ids)
            ],
            key=lambda row: row["mention_id"],
        )

    def _bad_graph_confidence(self, tenant: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for table, resource_type in (("relations", "relation"), ("mentions", "entity_mention")):
            for row in self.rows[table]:
                confidence = row["confidence"]
                if row["tenant_id"] == tenant and not 0 <= confidence <= 1:
                    rows.append(
                        {
                            "resource_type": resource_type,
                            "resource_id": row["id"],
                            "confidence": confidence,
                        }
                    )
        return sorted(rows, key=lambda row: (row["resource_type"], row["resource_id"]))

    def _orphan_evidence_sources(self, tenant: str) -> list[dict[str, Any]]:
        document_ids = {row["id"] for row in self.rows["documents"] if row["tenant_id"] == tenant}
        chunk_ids = {row["id"] for row in self.rows["chunks"] if row["tenant_id"] == tenant}
        return sorted(
            [
                {
                    "evidence_id": row["evidence_id"],
                    "document_id": row["document_id"],
                    "chunk_id": row["chunk_id"],
                }
                for row in self.rows["evidence"]
                if row["tenant_id"] == tenant
                and (row["document_id"] not in document_ids or row["chunk_id"] not in chunk_ids)
            ],
            key=lambda row: row["evidence_id"],
        )

    def _bad_evidence_spans(self, tenant: str) -> list[dict[str, Any]]:
        return sorted(
            [
                row
                for row in self.rows["evidence"]
                if row["tenant_id"] == tenant
                and (
                    row["page_start"] is None
                    or row["page_end"] is None
                    or row["char_start"] is None
                    or row["char_end"] is None
                    or row["page_start"] < 1
                    or row["page_end"] < row["page_start"]
                    or row["char_start"] < 0
                    or row["char_end"] < row["char_start"]
                )
            ],
            key=lambda row: row["evidence_id"],
        )

    def _citations_missing_evidence(self, tenant: str) -> list[dict[str, Any]]:
        evidence_ids = {
            row["evidence_id"] for row in self.rows["evidence"] if row["tenant_id"] == tenant
        }
        rows: list[dict[str, Any]] = []
        for citation in self.rows["citations"]:
            if citation["tenant_id"] != tenant:
                continue
            for evidence_id in citation["evidence_ids"]:
                if evidence_id not in evidence_ids:
                    rows.append(
                        {
                            "citation_id": citation["citation_id"],
                            "label": citation["label"],
                            "evidence_id": evidence_id,
                        }
                    )
        return sorted(rows, key=lambda row: (row["citation_id"], row["evidence_id"]))

    def _claims_missing_evidence(self, tenant: str) -> list[dict[str, Any]]:
        evidence_ids = {
            row["evidence_id"] for row in self.rows["evidence"] if row["tenant_id"] == tenant
        }
        rows: list[dict[str, Any]] = []
        for claim in self.rows["claims"]:
            if claim["tenant_id"] != tenant:
                continue
            for evidence_id in claim["evidence_ids"]:
                if evidence_id not in evidence_ids:
                    rows.append({"claim_id": claim["claim_id"], "evidence_id": evidence_id})
        return sorted(rows, key=lambda row: (row["claim_id"], row["evidence_id"]))

    def _orphan_claim_links(self, tenant: str) -> list[dict[str, Any]]:
        claim_ids = {row["claim_id"] for row in self.rows["claims"] if row["tenant_id"] == tenant}
        fact_ids = {row["fact_id"] for row in self.rows["facts"] if row["tenant_id"] == tenant}
        citation_ids = {
            row["citation_id"] for row in self.rows["citations"] if row["tenant_id"] == tenant
        }
        trace_ids = {row["trace_id"] for row in self.rows["traces"] if row["tenant_id"] == tenant}
        rows: list[dict[str, Any]] = []
        for link in self.rows["claim_links"]:
            if link["tenant_id"] != tenant:
                continue
            owner_type = link["owner_type"]
            owner_missing = (
                (owner_type == "candidate_fact" and link["owner_id"] not in fact_ids)
                or (owner_type == "citation" and link["owner_id"] not in citation_ids)
                or (owner_type == "trace" and link["owner_id"] not in trace_ids)
            )
            if link["claim_id"] not in claim_ids or owner_missing:
                rows.append(link)
        return sorted(rows, key=lambda row: row["link_id"])

    def _code_nodes(self) -> dict[tuple[str, str, str, str], dict[str, Any]]:
        nodes: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        file_by_id = {row["file_id"]: row for row in self.rows["code_files"]}
        for file_row in self.rows["code_files"]:
            nodes[
                (
                    file_row["tenant_id"],
                    file_row["repository_id"],
                    "code_file",
                    file_row["file_id"],
                )
            ] = file_row
        for module in self.rows["code_modules"]:
            file_row = file_by_id.get(module["file_id"])
            if file_row is not None:
                nodes[
                    (
                        module["tenant_id"],
                        file_row["repository_id"],
                        "code_module",
                        module["module_id"],
                    )
                ] = module
        for symbol in self.rows["code_symbols"]:
            file_row = file_by_id.get(symbol["file_id"])
            if file_row is not None:
                nodes[
                    (
                        symbol["tenant_id"],
                        file_row["repository_id"],
                        "code_symbol",
                        symbol["symbol_id"],
                    )
                ] = symbol
        return nodes

    def _code_edge_endpoints(self, edge: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            {
                "edge_id": edge["edge_id"],
                "tenant_id": edge["tenant_id"],
                "repository_id": edge["repository_id"],
                "endpoint_role": "source",
                "node_type": edge["source_node_type"],
                "node_id": edge["source_node_id"],
            },
            {
                "edge_id": edge["edge_id"],
                "tenant_id": edge["tenant_id"],
                "repository_id": edge["repository_id"],
                "endpoint_role": "target",
                "node_type": edge["target_node_type"],
                "node_id": edge["target_node_id"],
            },
        ]

    def _orphan_code_edge_endpoints(self, tenant: str) -> list[dict[str, Any]]:
        nodes = self._code_nodes()
        rows: list[dict[str, Any]] = []
        for edge in self.rows["code_edges"]:
            if edge["tenant_id"] != tenant:
                continue
            for endpoint in self._code_edge_endpoints(edge):
                key = (
                    endpoint["tenant_id"],
                    endpoint["repository_id"],
                    endpoint["node_type"],
                    endpoint["node_id"],
                )
                if key not in nodes:
                    rows.append(endpoint)
        return sorted(rows, key=lambda row: (row["edge_id"], row["endpoint_role"]))

    def _cross_tenant_code_edge_endpoints(self, tenant: str) -> list[dict[str, Any]]:
        nodes = self._code_nodes()
        rows: list[dict[str, Any]] = []
        for edge in self.rows["code_edges"]:
            if edge["tenant_id"] != tenant:
                continue
            for endpoint in self._code_edge_endpoints(edge):
                local_key = (
                    endpoint["tenant_id"],
                    endpoint["repository_id"],
                    endpoint["node_type"],
                    endpoint["node_id"],
                )
                if local_key in nodes:
                    continue
                for node_key in nodes:
                    if (
                        node_key[0] != tenant
                        and node_key[1] == endpoint["repository_id"]
                        and node_key[2] == endpoint["node_type"]
                        and node_key[3] == endpoint["node_id"]
                    ):
                        rows.append({**endpoint, "endpoint_tenant": node_key[0]})
        return sorted(rows, key=lambda row: (row["edge_id"], row["endpoint_role"]))

    def _invalid_code_edge_namespaces(self, tenant: str) -> list[dict[str, Any]]:
        allowed = {
            ("defines", "code_file", "code_module"),
            ("defines", "code_module", "code_symbol"),
            ("imports", "code_module", "code_module"),
            ("depends_on", "code_module", "code_module"),
        }
        return sorted(
            [
                edge
                for edge in self.rows["code_edges"]
                if edge["tenant_id"] == tenant
                and (
                    edge["relation_type"],
                    edge["source_node_type"],
                    edge["target_node_type"],
                )
                not in allowed
            ],
            key=lambda row: row["edge_id"],
        )

    def _low_authority_code_edges(self, tenant: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for edge in self.rows["code_edges"]:
            metadata = edge.get("metadata", {})
            if edge["tenant_id"] != tenant:
                continue
            if (
                edge["confidence"] < 0.5
                or metadata.get("authority", "authoritative") != "authoritative"
                or metadata.get("target_status", "resolved") != "resolved"
            ):
                rows.append(
                    {
                        "edge_id": edge["edge_id"],
                        "confidence": edge["confidence"],
                        "authority": metadata.get("authority"),
                        "target_status": metadata.get("target_status"),
                    }
                )
        return sorted(rows, key=lambda row: row["edge_id"])


def _rows() -> dict[str, list[dict[str, Any]]]:
    return {
        "documents": [
            {"id": "doc-a", "tenant_id": "tenant-a", "collection": "docs"},
            {"id": "doc-b", "tenant_id": "tenant-b", "collection": "docs"},
        ],
        "chunks": [
            {"id": "chunk-a", "tenant_id": "tenant-a", "document_id": "doc-a"},
            {"id": "chunk-b", "tenant_id": "tenant-b", "document_id": "doc-b"},
        ],
        "entities": [
            {"id": "entity-a-1", "tenant_id": "tenant-a", "document_id": "doc-a"},
            {"id": "entity-a-2", "tenant_id": "tenant-a", "document_id": "doc-a"},
            {"id": "entity-b-1", "tenant_id": "tenant-b", "document_id": "doc-b"},
        ],
        "relations": [
            {
                "id": "relation-a-orphan",
                "tenant_id": "tenant-a",
                "document_id": "doc-a",
                "subject_entity_id": "missing-a",
                "object_entity_id": "entity-a-2",
                "confidence": 0.7,
                "status": "approved",
            },
            {
                "id": "relation-a-bad-confidence",
                "tenant_id": "tenant-a",
                "document_id": "doc-a",
                "subject_entity_id": "entity-a-1",
                "object_entity_id": "entity-a-2",
                "confidence": 1.2,
                "status": "approved",
            },
            {
                "id": "relation-b-orphan",
                "tenant_id": "tenant-b",
                "document_id": "doc-b",
                "subject_entity_id": "missing-b",
                "object_entity_id": "entity-b-1",
                "confidence": 0.8,
                "status": "approved",
            },
        ],
        "mentions": [
            {
                "id": "mention-a-orphan",
                "tenant_id": "tenant-a",
                "document_id": "doc-a",
                "entity_id": "entity-a-1",
                "child_chunk_id": "missing-chunk-a",
                "confidence": 0.9,
                "status": "indexed",
            },
            {
                "id": "mention-b-orphan",
                "tenant_id": "tenant-b",
                "document_id": "doc-b",
                "entity_id": "entity-b-1",
                "child_chunk_id": "missing-chunk-b",
                "confidence": 0.9,
                "status": "indexed",
            },
        ],
        "evidence": [
            {
                "evidence_id": "ev-a-good",
                "tenant_id": "tenant-a",
                "document_id": "doc-a",
                "chunk_id": "chunk-a",
                "page_start": 1,
                "page_end": 1,
                "char_start": 0,
                "char_end": 10,
                "status": "active",
            },
            {
                "evidence_id": "ev-a-bad-span",
                "tenant_id": "tenant-a",
                "document_id": "doc-a",
                "chunk_id": "chunk-a",
                "page_start": 2,
                "page_end": 1,
                "char_start": 8,
                "char_end": 3,
                "status": "active",
            },
            {
                "evidence_id": "ev-b-bad-span",
                "tenant_id": "tenant-b",
                "document_id": "doc-b",
                "chunk_id": "chunk-b",
                "page_start": 2,
                "page_end": 1,
                "char_start": 8,
                "char_end": 3,
                "status": "active",
            },
        ],
        "citations": [
            {
                "citation_id": "citation-a",
                "tenant_id": "tenant-a",
                "document_id": "doc-a",
                "label": "[1]",
                "evidence_ids": ["ev-a-good", "ev-a-missing"],
                "status": "active",
            },
            {
                "citation_id": "citation-b",
                "tenant_id": "tenant-b",
                "document_id": "doc-b",
                "label": "[1]",
                "evidence_ids": ["ev-b-missing"],
                "status": "active",
            },
        ],
        "claims": [
            {
                "claim_id": "claim-a",
                "tenant_id": "tenant-a",
                "source_document_id": "doc-a",
                "evidence_ids": ["ev-a-good", "ev-a-claim-missing"],
                "review_status": "pending_review",
            },
            {
                "claim_id": "claim-b",
                "tenant_id": "tenant-b",
                "source_document_id": "doc-b",
                "evidence_ids": ["ev-b-missing"],
                "review_status": "pending_review",
            },
        ],
        "claim_links": [
            {
                "link_id": "link-a-orphan-owner",
                "tenant_id": "tenant-a",
                "owner_type": "citation",
                "owner_id": "citation-a-missing",
                "claim_id": "claim-a",
                "status": "active",
            },
            {
                "link_id": "link-b-orphan-owner",
                "tenant_id": "tenant-b",
                "owner_type": "citation",
                "owner_id": "citation-b-missing",
                "claim_id": "claim-b",
                "status": "active",
            },
        ],
        "code_files": [
            {
                "file_id": "code-file-a",
                "tenant_id": "tenant-a",
                "repository_id": "repo-1",
                "node_type": "code_file",
            },
            {
                "file_id": "code-file-b",
                "tenant_id": "tenant-b",
                "repository_id": "repo-1",
                "node_type": "code_file",
            },
        ],
        "code_modules": [
            {
                "module_id": "code-module-a",
                "tenant_id": "tenant-a",
                "file_id": "code-file-a",
                "node_type": "code_module",
            },
            {
                "module_id": "code-module-b",
                "tenant_id": "tenant-b",
                "file_id": "code-file-b",
                "node_type": "code_module",
            },
        ],
        "code_symbols": [
            {
                "symbol_id": "code-symbol-a",
                "tenant_id": "tenant-a",
                "file_id": "code-file-a",
                "module_id": "code-module-a",
                "node_type": "code_symbol",
            },
            {
                "symbol_id": "code-symbol-b",
                "tenant_id": "tenant-b",
                "file_id": "code-file-b",
                "module_id": "code-module-b",
                "node_type": "code_symbol",
            },
        ],
        "code_edges": [
            {
                "edge_id": "code-edge-a-orphan",
                "tenant_id": "tenant-a",
                "repository_id": "repo-1",
                "relation_type": "depends_on",
                "source_node_type": "code_module",
                "source_node_id": "code-module-a",
                "target_node_type": "code_module",
                "target_node_id": "code-module-missing-a",
                "confidence": 0.9,
                "metadata": {"target_status": "resolved"},
                "status": "active",
            },
            {
                "edge_id": "code-edge-a-cross-tenant",
                "tenant_id": "tenant-a",
                "repository_id": "repo-1",
                "relation_type": "imports",
                "source_node_type": "code_module",
                "source_node_id": "code-module-a",
                "target_node_type": "code_module",
                "target_node_id": "code-module-b",
                "confidence": 0.9,
                "metadata": {"target_status": "resolved"},
                "status": "active",
            },
            {
                "edge_id": "code-edge-a-invalid-namespace",
                "tenant_id": "tenant-a",
                "repository_id": "repo-1",
                "relation_type": "defines",
                "source_node_type": "code_symbol",
                "source_node_id": "code-symbol-a",
                "target_node_type": "code_file",
                "target_node_id": "code-file-a",
                "confidence": 0.9,
                "metadata": {"target_status": "resolved"},
                "status": "active",
            },
            {
                "edge_id": "code-edge-a-low-authority",
                "tenant_id": "tenant-a",
                "repository_id": "repo-1",
                "relation_type": "depends_on",
                "source_node_type": "code_module",
                "source_node_id": "code-module-a",
                "target_node_type": "code_module",
                "target_node_id": "code-module-a",
                "confidence": 0.4,
                "metadata": {"authority": "non_authoritative", "target_status": "unresolved"},
                "status": "active",
            },
            {
                "edge_id": "code-edge-b-orphan",
                "tenant_id": "tenant-b",
                "repository_id": "repo-1",
                "relation_type": "depends_on",
                "source_node_type": "code_module",
                "source_node_id": "code-module-b",
                "target_node_type": "code_module",
                "target_node_id": "code-module-missing-b",
                "confidence": 0.9,
                "metadata": {"target_status": "resolved"},
                "status": "active",
            },
        ],
        "facts": [],
        "traces": [],
    }


def _run_json_command(
    command: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    connection: _FakeGovernanceConnection,
) -> tuple[int, dict[str, Any]]:
    async def connect(*args: Any, **kwargs: Any) -> _FakeGovernanceConnection:
        return connection

    monkeypatch.setattr(asyncpg, "connect", connect)
    args = cli._build_parser().parse_args(
        [command, "--json", "--tenant", "tenant-a", "--collection", "docs"]
    )

    with pytest.raises(SystemExit) as exc_info:
        cli._run_governance(args)

    exit_code = exc_info.value.code
    assert isinstance(exit_code, int)
    return exit_code, json.loads(capsys.readouterr().out)


def test_graph_check_reports_missing_required_tables_as_structured_findings(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rows = _rows()
    rows["missing_graph_tables"] = [
        {"table_name": "rag_code_edges"},
        {"table_name": "rag_entity_mentions"},
    ]
    connection = _FakeGovernanceConnection(rows)
    before = connection.snapshot()

    exit_code, payload = _run_json_command("graph-check", monkeypatch, capsys, connection)

    assert exit_code == 1
    assert payload["command"] == "graph-check"
    assert payload["status"] == "fail"
    assert payload["metadata"]["read_only"] is True
    assert payload["metadata"]["tenant_scoped"] is True
    assert connection.snapshot() == before
    assert "governance:graph_required_tables" in connection.executed_sql[1]
    assert "entity_count" not in " ".join(connection.executed_sql[2:])
    assert all(not _MUTATING_SQL.search(query) for query in connection.executed_sql)
    assert [finding["code"] for finding in payload["findings"]] == [
        "GRAPH_CHECK_REQUIRED_TABLE_MISSING",
        "GRAPH_CHECK_REQUIRED_TABLE_MISSING",
    ]
    assert [finding["resource_id"] for finding in payload["findings"]] == [
        "rag_code_edges",
        "rag_entity_mentions",
    ]


def test_graph_check_reports_tenant_scoped_findings_without_mutation(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    connection = _FakeGovernanceConnection(_rows())
    before = connection.snapshot()

    exit_code, payload = _run_json_command("graph-check", monkeypatch, capsys, connection)

    assert exit_code == 1
    assert payload["command"] == "graph-check"
    assert payload["status"] == "fail"
    assert payload["metadata"]["read_only"] is True
    assert payload["metadata"]["tenant_scoped"] is True
    assert payload["dependencies"][0]["transaction"] == "readonly"
    assert payload["dependencies"][0]["tenant_context_set"] is True
    assert connection.transactions == [{"readonly": True}]
    assert connection.closed is True
    assert connection.snapshot() == before
    assert "set_config('app.tenant_id'" in connection.executed_sql[0]
    assert "entity_count" in " ".join(connection.executed_sql[1:])
    assert all(not _MUTATING_SQL.search(query) for query in connection.executed_sql)
    assert [finding["code"] for finding in payload["findings"]] == sorted(
        finding["code"] for finding in payload["findings"]
    )
    rendered = json.dumps(payload)
    assert "relation-a-orphan" in rendered
    assert "mention-a-orphan" in rendered
    assert "relation-a-bad-confidence" in rendered
    assert "code-edge-a-orphan" in rendered
    assert "code-edge-a-cross-tenant" in rendered
    assert "code-edge-a-invalid-namespace" in rendered
    assert "code-edge-a-low-authority" in rendered
    assert "relation-b-orphan" not in rendered
    assert "code-edge-b-orphan" not in rendered
    assert "tenant-b" not in rendered


def test_provenance_check_reports_tenant_scoped_findings_without_mutation(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    connection = _FakeGovernanceConnection(_rows())
    before = connection.snapshot()

    exit_code, payload = _run_json_command("provenance-check", monkeypatch, capsys, connection)

    assert exit_code == 1
    assert payload["command"] == "provenance-check"
    assert payload["status"] == "fail"
    assert payload["metadata"]["read_only"] is True
    assert payload["metadata"]["tenant_scoped"] is True
    assert payload["dependencies"][0]["transaction"] == "readonly"
    assert payload["dependencies"][0]["tenant_context_set"] is True
    assert connection.transactions == [{"readonly": True}]
    assert connection.closed is True
    assert connection.snapshot() == before
    assert "set_config('app.tenant_id'" in connection.executed_sql[0]
    assert "evidence_count" in " ".join(connection.executed_sql[1:])
    assert all(not _MUTATING_SQL.search(query) for query in connection.executed_sql)
    codes = [finding["code"] for finding in payload["findings"]]
    assert codes == sorted(codes)
    rendered = json.dumps(payload)
    assert "ev-a-bad-span" in rendered
    assert "ev-a-missing" in rendered
    assert "ev-a-claim-missing" in rendered
    assert "link-a-orphan-owner" in rendered
    assert "ev-b-missing" not in rendered
    assert "tenant-b" not in rendered


@pytest.mark.parametrize("command", ["graph-check", "provenance-check"])
def test_graph_and_provenance_dependency_unavailable_maps_to_exit_code_3(
    command: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    async def unavailable_connect(*args: Any, **kwargs: Any) -> None:
        raise OSError("could not connect to /private/socket with password=secret-token")

    monkeypatch.setattr(asyncpg, "connect", unavailable_connect)
    args = cli._build_parser().parse_args([command, "--json", "--tenant", "tenant-a"])

    with pytest.raises(SystemExit) as exc_info:
        cli._run_governance(args)

    payload = json.loads(capsys.readouterr().out)
    assert exc_info.value.code == 3
    assert payload["status"] == "unavailable"
    assert payload["summary"]["passed"] is False
    assert payload["dependencies"][0]["available"] is False
    rendered = json.dumps(payload)
    assert "/private" not in rendered
    assert "secret-token" not in rendered

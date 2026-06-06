# ruff: noqa: E402

"""Governance CLI no-mutation regression tests."""

from __future__ import annotations

import copy
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

import asyncpg
import pytest

pytestmark = pytest.mark.slow

from triple_hybrid_rag import cli
from triple_hybrid_rag.export import WikiExportBundle
from triple_hybrid_rag.export.wiki import (
    WikiDocumentSnapshot,
    WikiExportSnapshot,
    build_wiki_export_bundle,
)
from triple_hybrid_rag.governance import GOVERNANCE_COMMANDS

_MUTATING_SQL = re.compile(
    r"\b(ALTER|CREATE|DELETE|DROP|GRANT|INSERT|MERGE|REINDEX|REVOKE|TRUNCATE|UPDATE|VACUUM)\b",
    re.IGNORECASE,
)
_DB_BACKED_COMMANDS = (
    "graph-check",
    "provenance-check",
    "eval-gates",
    "stale-claims",
)


class _ReadOnlyTransaction:
    def __init__(self, connection: _NoMutationConnection, *, readonly: bool = False) -> None:
        self.connection = connection
        self.readonly = readonly

    async def __aenter__(self) -> _ReadOnlyTransaction:
        self.connection.transactions.append({"readonly": self.readonly})
        return self

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        return None


class _NoMutationConnection:
    def __init__(self, rows: dict[str, list[dict[str, Any]]]) -> None:
        self.rows = rows
        self.executed_sql: list[str] = []
        self.transactions: list[dict[str, bool]] = []
        self.closed = False

    def transaction(self, *, readonly: bool = False) -> _ReadOnlyTransaction:
        return _ReadOnlyTransaction(self, readonly=readonly)

    async def fetchval(self, query: str) -> int:
        self._record(query)
        return 1

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any]:
        self._record(query)
        if "set_config('app.tenant_id'" in query:
            return {"tenant_context": args[0]}
        tenant = str(args[0])
        if "entity_count" in query:
            return self._count_row(
                tenant,
                "entity_count",
                "entities",
                "relation_count",
                "relations",
                "mention_count",
                "mentions",
            )
        if "code_file_count" in query:
            return self._count_row(
                tenant,
                "code_file_count",
                "code_files",
                "code_module_count",
                "code_modules",
                "code_symbol_count",
                "code_symbols",
                "code_edge_count",
                "code_edges",
            )
        if "evidence_count" in query:
            return self._count_row(
                tenant,
                "evidence_count",
                "evidence",
                "citation_count",
                "citations",
                "claim_count",
                "claims",
                "claim_link_count",
                "claim_links",
            )
        if "gate_count" in query:
            return self._count_row(tenant, "gate_count", "eval_gates", "run_count", "eval_runs")
        if "candidate_fact_count" in query:
            return {
                "claim_count": self._tenant_count("claims", tenant),
                "candidate_fact_count": self._tenant_count("facts", tenant),
                "linked_candidate_fact_count": 0,
            }
        raise AssertionError(f"unexpected fetchrow query: {query}")

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        self._record(query)
        if "FROM rag_eval_gates g" in query:
            tenant = str(args[0])
            return [row for row in self.rows["eval_gates"] if row["tenant_id"] == tenant]
        if "FROM rag_claim_chains ch" in query:
            return []
        return []

    async def close(self) -> None:
        self.closed = True

    def snapshot(self) -> dict[str, Any]:
        return copy.deepcopy(self.rows)

    def status_snapshot(self) -> dict[str, list[Any]]:
        statuses: dict[str, list[Any]] = {}
        for table, rows in self.rows.items():
            statuses[table] = [row.get("status") for row in rows]
        return statuses

    def _record(self, query: str) -> None:
        assert not _MUTATING_SQL.search(query), query
        self.executed_sql.append(query)

    def _tenant_count(self, table: str, tenant: str) -> int:
        return sum(1 for row in self.rows[table] if row["tenant_id"] == tenant)

    def _count_row(self, tenant: str, *pairs: str) -> dict[str, int]:
        return {
            pairs[index]: self._tenant_count(pairs[index + 1], tenant)
            for index in range(0, len(pairs), 2)
        }


def _rows() -> dict[str, list[dict[str, Any]]]:
    return {
        "documents": [{"id": "doc-a", "tenant_id": "tenant_alpha", "status": "active"}],
        "chunks": [{"id": "chunk-a", "tenant_id": "tenant_alpha", "status": "active"}],
        "entities": [{"id": "entity-a", "tenant_id": "tenant_alpha", "status": "active"}],
        "relations": [{"id": "relation-a", "tenant_id": "tenant_alpha", "status": "approved"}],
        "mentions": [{"id": "mention-a", "tenant_id": "tenant_alpha", "status": "indexed"}],
        "evidence": [{"evidence_id": "ev-a", "tenant_id": "tenant_alpha", "status": "active"}],
        "citations": [
            {"citation_id": "citation-a", "tenant_id": "tenant_alpha", "status": "active"}
        ],
        "claims": [{"claim_id": "claim-a", "tenant_id": "tenant_alpha", "status": "approved"}],
        "claim_links": [{"link_id": "link-a", "tenant_id": "tenant_alpha", "status": "active"}],
        "claim_chains": [],
        "facts": [{"fact_id": "fact-a", "tenant_id": "tenant_alpha", "status": "approved"}],
        "traces": [{"trace_id": "trace-a", "tenant_id": "tenant_alpha", "status": "active"}],
        "eval_gates": [
            {
                "gate_id": "gate-a",
                "tenant_id": "tenant_alpha",
                "name": "retrieval_quality",
                "status": "passing",
                "required_for": [],
                "latest_run_id": None,
                "metrics": {},
                "metadata": {"no_live_external_api_keys": True},
                "updated_at": "2026-05-07T00:00:00+00:00",
                "run_id": None,
                "suite": None,
                "run_status": None,
                "run_metrics": None,
                "run_metadata": None,
                "started_at": None,
                "completed_at": None,
            }
        ],
        "eval_runs": [],
        "code_files": [],
        "code_modules": [],
        "code_symbols": [],
        "code_edges": [],
    }


def _bundle() -> WikiExportBundle:
    snapshot = WikiExportSnapshot(
        tenant_id="tenant_alpha",
        collection="docs",
        documents=(
            WikiDocumentSnapshot(
                document_id="doc-a",
                tenant_id="tenant_alpha",
                title="Governance no mutation",
                source_checksum="sha256:document",
                collection="docs",
            ),
        ),
    )
    return build_wiki_export_bundle(snapshot, generated_at="2026-05-07T00:00:00+00:00")


def test_all_governance_commands_are_covered_by_no_mutation_suite() -> None:
    assert set(GOVERNANCE_COMMANDS) == {
        "doctor",
        "lint",
        "graph-check",
        "provenance-check",
        "eval-gates",
        "export-wiki",
        "stale-claims",
    }


@pytest.mark.parametrize("command", _DB_BACKED_COMMANDS)
def test_db_backed_governance_commands_issue_no_mutations_and_preserve_rows(
    command: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    connection = _NoMutationConnection(_rows())
    before_rows = connection.snapshot()
    before_statuses = connection.status_snapshot()

    async def connect(*args: Any, **kwargs: Any) -> _NoMutationConnection:
        return connection

    monkeypatch.setattr(asyncpg, "connect", connect)
    args = cli._build_parser().parse_args(
        [command, "--json", "--tenant", "tenant_alpha", "--collection", "docs"]
    )

    with pytest.raises(SystemExit) as exc_info:
        cli._run_governance(args)

    payload = json.loads(capsys.readouterr().out)
    assert exc_info.value.code == 0
    assert payload["command"] == command
    assert payload["metadata"]["read_only"] is True
    assert connection.transactions == [{"readonly": True}]
    assert connection.closed is True
    assert connection.executed_sql[0].startswith("SELECT set_config('app.tenant_id'")
    assert all(not _MUTATING_SQL.search(query) for query in connection.executed_sql)
    assert connection.snapshot() == before_rows
    assert connection.status_snapshot() == before_statuses


def test_doctor_db_check_issues_only_select_and_preserves_rows(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    connection = _NoMutationConnection(_rows())
    before_rows = connection.snapshot()

    async def connect(*args: Any, **kwargs: Any) -> _NoMutationConnection:
        return connection

    monkeypatch.setattr(asyncpg, "connect", connect)
    args = cli._build_parser().parse_args(["doctor", "--json", "--tenant", "tenant_alpha"])

    with pytest.raises(SystemExit) as exc_info:
        cli._run_governance(args)

    payload = json.loads(capsys.readouterr().out)
    assert exc_info.value.code == 0
    assert payload["command"] == "doctor"
    assert connection.executed_sql == ["SELECT 1"]
    assert connection.snapshot() == before_rows


def test_lint_does_not_invoke_source_linters_or_mutate_files(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def forbidden_subprocess(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("governance lint must not run source-code linters")

    def forbidden_system(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("governance lint must not run shell commands")

    monkeypatch.setattr(subprocess, "run", forbidden_subprocess)
    monkeypatch.setattr(os, "system", forbidden_system)
    args = cli._build_parser().parse_args(["lint", "--json", "--tenant", "tenant_alpha"])

    with pytest.raises(SystemExit) as exc_info:
        cli._run_governance(args)

    payload = json.loads(capsys.readouterr().out)
    assert exc_info.value.code == 0
    assert payload["metadata"]["source_code_lint_invoked"] is False
    assert payload["metadata"]["mutates_files"] is False


def test_export_wiki_default_stdout_is_read_only_but_explicit_output_is_allowed_exception(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    expected = _bundle()

    class FakeWikiExportService:
        async def export(
            self, *, tenant_id: str, collection: str | None = None
        ) -> WikiExportBundle:
            assert tenant_id == "tenant_alpha"
            return expected

    import triple_hybrid_rag.export as export_module

    monkeypatch.setattr(export_module, "WikiExportService", FakeWikiExportService)
    monkeypatch.chdir(tmp_path)
    args = cli._build_parser().parse_args(
        ["export-wiki", "--json", "--tenant", "tenant_alpha", "--collection", "docs"]
    )

    with pytest.raises(SystemExit) as exc_info:
        cli._run_governance(args)

    payload = json.loads(capsys.readouterr().out)
    assert exc_info.value.code == 0
    assert payload["metadata"]["read_only"] is True
    assert payload["summary"]["output_written"] is False
    assert list(tmp_path.iterdir()) == []

    output_path = tmp_path / "wiki-json"
    output_args = cli._build_parser().parse_args(
        [
            "export-wiki",
            "--json",
            "--tenant",
            "tenant_alpha",
            "--format",
            "json",
            "--output",
            str(output_path),
        ]
    )

    with pytest.raises(SystemExit) as output_exc_info:
        cli._run_governance(output_args)

    output_payload = json.loads(capsys.readouterr().out)
    assert output_exc_info.value.code == 0
    assert output_payload["metadata"]["output_written"] is True
    assert (output_path / "manifest.json").exists()
    assert (output_path / "index.md").exists()

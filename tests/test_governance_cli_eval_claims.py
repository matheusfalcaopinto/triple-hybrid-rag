# ruff: noqa: E402

"""Eval gate and stale claim governance CLI checks."""

from __future__ import annotations

import copy
import json
import re
from typing import Any

import asyncpg
import pytest

pytestmark = pytest.mark.slow

from triple_hybrid_rag import cli
from triple_hybrid_rag.evaluation import harness

_MUTATING_SQL = re.compile(
    r"\b(ALTER|CREATE|DELETE|DROP|GRANT|INSERT|MERGE|REINDEX|REVOKE|TRUNCATE|UPDATE|VACUUM)\b",
    re.IGNORECASE,
)


class _ReadOnlyTransaction:
    def __init__(self, connection: _FakeEvalClaimConnection, *, readonly: bool = False) -> None:
        self.connection = connection
        self.readonly = readonly

    async def __aenter__(self) -> _ReadOnlyTransaction:
        self.connection.transactions.append({"readonly": self.readonly})
        return self

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        return None


class _FakeEvalClaimConnection:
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
        if "gate_count" in query and "rag_eval_gates" in query:
            return {
                "gate_count": self._tenant_count("eval_gates", tenant),
                "run_count": self._tenant_count("eval_runs", tenant),
            }
        if "claim_count" in query and "candidate_fact_count" in query:
            return {
                "claim_count": self._tenant_count("claims", tenant),
                "candidate_fact_count": self._tenant_count("facts", tenant),
                "linked_candidate_fact_count": self._tenant_linked_candidate_count(tenant),
            }
        raise AssertionError(f"unexpected fetchrow query: {query}")

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        self._record(query)
        tenant = str(args[0])
        if "FROM rag_eval_gates g" in query:
            return self._eval_gate_rows(tenant)
        if "cl.review_status IN" in query:
            return self._stale_review_claims(tenant)
        if "cl.source_checksum <> c.content_hash" in query:
            return self._checksum_mismatches(tenant)
        if "e.chunk_id <> cl.source_chunk_id" in query:
            return self._evidence_source_mismatches(tenant)
        if "FROM rag_claim_chains ch" in query:
            return self._claim_chain_rows(tenant)
        if "JOIN rag_candidate_facts f ON f.tenant_id = l.tenant_id" in query:
            return self._linked_candidate_state_rows(tenant)
        if "LEFT JOIN rag_relations r" in query:
            return self._missing_promoted_relation_rows(tenant)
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

    def _tenant_linked_candidate_count(self, tenant: str) -> int:
        claims = {row["claim_id"] for row in self.rows["claims"] if row["tenant_id"] == tenant}
        return sum(
            1
            for row in self.rows["claim_links"]
            if row["tenant_id"] == tenant
            and row["owner_type"] == "candidate_fact"
            and row["claim_id"] in claims
        )

    def _eval_gate_rows(self, tenant: str) -> list[dict[str, Any]]:
        runs = {row["run_id"]: row for row in self.rows["eval_runs"] if row["tenant_id"] == tenant}
        rows: list[dict[str, Any]] = []
        for gate in self.rows["eval_gates"]:
            if gate["tenant_id"] != tenant:
                continue
            run = runs.get(gate.get("latest_run_id"))
            rows.append(
                {
                    **gate,
                    "run_id": run["run_id"] if run else None,
                    "suite": run["suite"] if run else None,
                    "run_status": run["status"] if run else None,
                    "run_metrics": run["metrics"] if run else None,
                    "run_metadata": run["metadata"] if run else None,
                    "started_at": run["started_at"] if run else None,
                    "completed_at": run["completed_at"] if run else None,
                }
            )
        return sorted(rows, key=lambda row: (row["name"], row["gate_id"]))

    def _claims_by_id(self, tenant: str) -> dict[str, dict[str, Any]]:
        return {row["claim_id"]: row for row in self.rows["claims"] if row["tenant_id"] == tenant}

    def _stale_review_claims(self, tenant: str) -> list[dict[str, Any]]:
        stale_statuses = {"rejected", "superseded", "contradicted", "invalidated"}
        return sorted(
            [
                row
                for row in self.rows["claims"]
                if row["tenant_id"] == tenant and row["review_status"] in stale_statuses
            ],
            key=lambda row: row["claim_id"],
        )

    def _checksum_mismatches(self, tenant: str) -> list[dict[str, Any]]:
        chunks = {row["id"]: row for row in self.rows["chunks"] if row["tenant_id"] == tenant}
        rows: list[dict[str, Any]] = []
        for claim in self.rows["claims"]:
            chunk = chunks.get(claim["source_chunk_id"])
            if (
                claim["tenant_id"] == tenant
                and chunk is not None
                and claim["source_checksum"] != chunk["content_hash"]
            ):
                rows.append(
                    {
                        "claim_id": claim["claim_id"],
                        "source_checksum": claim["source_checksum"],
                        "content_hash": chunk["content_hash"],
                        "source_span_id": claim["source_span_id"],
                        "chunk_id": chunk["id"],
                    }
                )
        return sorted(rows, key=lambda row: row["claim_id"])

    def _evidence_source_mismatches(self, tenant: str) -> list[dict[str, Any]]:
        evidence = {
            row["evidence_id"]: row for row in self.rows["evidence"] if row["tenant_id"] == tenant
        }
        rows: list[dict[str, Any]] = []
        for claim in self.rows["claims"]:
            if claim["tenant_id"] != tenant:
                continue
            for evidence_id in claim["evidence_ids"]:
                evidence_row = evidence.get(evidence_id)
                if evidence_row and evidence_row["chunk_id"] != claim["source_chunk_id"]:
                    rows.append(
                        {
                            "claim_id": claim["claim_id"],
                            "evidence_id": evidence_id,
                            "evidence_chunk_id": evidence_row["chunk_id"],
                            "source_chunk_id": claim["source_chunk_id"],
                        }
                    )
        return sorted(rows, key=lambda row: (row["claim_id"], row["evidence_id"]))

    def _linked_candidate_state_rows(self, tenant: str) -> list[dict[str, Any]]:
        claims = self._claims_by_id(tenant)
        facts = {row["fact_id"]: row for row in self.rows["facts"] if row["tenant_id"] == tenant}
        stale_statuses = {"rejected", "superseded", "invalidated", "deleted", "conflict_detected"}
        rows: list[dict[str, Any]] = []
        for link in self.rows["claim_links"]:
            fact = facts.get(link["owner_id"])
            if link["tenant_id"] != tenant or link["claim_id"] not in claims or fact is None:
                continue
            if fact["status"] in stale_statuses or fact["invalidated_at"] or fact["deleted_at"]:
                rows.append({**fact, "link_id": link["link_id"], "claim_id": link["claim_id"]})
        return sorted(rows, key=lambda row: (row["claim_id"], row["fact_id"]))

    def _claim_chain_rows(self, tenant: str) -> list[dict[str, Any]]:
        claims = self._claims_by_id(tenant)
        rows: list[dict[str, Any]] = []
        for chain in self.rows["claim_chains"]:
            target = claims.get(chain["target_claim_id"])
            if chain["tenant_id"] != tenant or target is None:
                continue
            rows.append({**chain, "target_review_status": target["review_status"]})
        return sorted(
            rows,
            key=lambda row: (
                row["link_type"],
                row["target_claim_id"],
                row["source_claim_id"],
                row["chain_id"],
            ),
        )

    def _missing_promoted_relation_rows(self, tenant: str) -> list[dict[str, Any]]:
        relation_ids = {row["id"] for row in self.rows["relations"] if row["tenant_id"] == tenant}
        return sorted(
            [
                row
                for row in self.rows["facts"]
                if row["tenant_id"] == tenant
                and row["status"] == "promoted"
                and row["promoted_relation_id"]
                and row["promoted_relation_id"] not in relation_ids
            ],
            key=lambda row: row["fact_id"],
        )


def _rows() -> dict[str, list[dict[str, Any]]]:
    return {
        "eval_gates": [
            {
                "gate_id": "gate-a-retrieval",
                "tenant_id": "tenant-a",
                "name": "retrieval_quality",
                "status": "passing",
                "required_for": ["query"],
                "latest_run_id": "run-a",
                "metrics": {"recall_at_k": 1.0},
                "metadata": {"evidence_path": "/private/eval-a.json"},
                "updated_at": "2026-05-07T00:00:00+00:00",
            },
            {
                "gate_id": "gate-b-retrieval",
                "tenant_id": "tenant-b",
                "name": "tenant-b-secret-gate",
                "status": "failing",
                "required_for": ["query"],
                "latest_run_id": None,
                "metrics": {},
                "metadata": {"api_key": "tenant-b-secret"},
                "updated_at": "2026-05-07T00:00:00+00:00",
            },
        ],
        "eval_runs": [
            {
                "run_id": "run-a",
                "tenant_id": "tenant-a",
                "suite": "smoke",
                "status": "passed",
                "metrics": {"pass": True},
                "metadata": {"no_network": True},
                "started_at": "2026-05-07T00:00:00+00:00",
                "completed_at": "2026-05-07T00:00:01+00:00",
            }
        ],
        "claims": [
            {
                "claim_id": "claim-a-checksum",
                "tenant_id": "tenant-a",
                "review_status": "approved",
                "supersedes_claim_id": None,
                "contradicts_claim_id": None,
                "source_checksum": "old-hash",
                "source_span_id": "span-a",
                "source_chunk_id": "chunk-a-source",
                "evidence_ids": ["ev-a-source"],
            },
            {
                "claim_id": "claim-a-candidate",
                "tenant_id": "tenant-a",
                "review_status": "approved",
                "supersedes_claim_id": None,
                "contradicts_claim_id": None,
                "source_checksum": "hash-source",
                "source_span_id": "span-b",
                "source_chunk_id": "chunk-a-source",
                "evidence_ids": ["ev-a-other"],
            },
            {
                "claim_id": "claim-a-invalidated",
                "tenant_id": "tenant-a",
                "review_status": "invalidated",
                "supersedes_claim_id": None,
                "contradicts_claim_id": "claim-a-candidate",
                "source_checksum": "hash-source",
                "source_span_id": "span-c",
                "source_chunk_id": "chunk-a-source",
                "evidence_ids": [],
            },
            {
                "claim_id": "claim-b-stale",
                "tenant_id": "tenant-b",
                "review_status": "invalidated",
                "supersedes_claim_id": None,
                "contradicts_claim_id": None,
                "source_checksum": "hash-b",
                "source_span_id": "span-b",
                "source_chunk_id": "chunk-b-source",
                "evidence_ids": [],
            },
        ],
        "chunks": [
            {"id": "chunk-a-source", "tenant_id": "tenant-a", "content_hash": "hash-source"},
            {"id": "chunk-a-other", "tenant_id": "tenant-a", "content_hash": "hash-other"},
            {"id": "chunk-b-source", "tenant_id": "tenant-b", "content_hash": "hash-b"},
        ],
        "evidence": [
            {"evidence_id": "ev-a-source", "tenant_id": "tenant-a", "chunk_id": "chunk-a-source"},
            {"evidence_id": "ev-a-other", "tenant_id": "tenant-a", "chunk_id": "chunk-a-other"},
        ],
        "claim_links": [
            {
                "link_id": "link-a-candidate",
                "tenant_id": "tenant-a",
                "owner_type": "candidate_fact",
                "owner_id": "fact-a-rejected",
                "claim_id": "claim-a-candidate",
            },
            {
                "link_id": "link-b-candidate",
                "tenant_id": "tenant-b",
                "owner_type": "candidate_fact",
                "owner_id": "fact-b-rejected",
                "claim_id": "claim-b-stale",
            },
        ],
        "claim_chains": [
            {
                "chain_id": "chain-a-supersedes",
                "tenant_id": "tenant-a",
                "source_claim_id": "claim-a-candidate",
                "target_claim_id": "claim-a-checksum",
                "link_type": "supersedes",
                "status_effect": "superseded",
                "source_type": "review_action",
                "source_event_id": "review-event-72-supersedes",
            },
            {
                "chain_id": "chain-a-contradicts",
                "tenant_id": "tenant-a",
                "source_claim_id": "claim-a-candidate",
                "target_claim_id": "claim-a-invalidated",
                "link_type": "contradicts",
                "status_effect": "disputed",
                "source_type": "promotion_conflict",
                "source_event_id": "promotion-conflict-72",
            },
            {
                "chain_id": "chain-b-hidden",
                "tenant_id": "tenant-b",
                "source_claim_id": "claim-b-new",
                "target_claim_id": "claim-b-stale",
                "link_type": "invalidates",
                "status_effect": "invalidated",
                "source_type": "manual_import_metadata",
                "source_event_id": "tenant-b-event",
            },
        ],
        "facts": [
            {
                "fact_id": "fact-a-rejected",
                "tenant_id": "tenant-a",
                "status": "rejected",
                "review_required": True,
                "invalidated_at": None,
                "deleted_at": None,
                "promoted_relation_id": None,
            },
            {
                "fact_id": "fact-a-promoted-missing",
                "tenant_id": "tenant-a",
                "status": "promoted",
                "review_required": False,
                "invalidated_at": None,
                "deleted_at": None,
                "promoted_relation_id": "relation-a-missing",
            },
            {
                "fact_id": "fact-b-rejected",
                "tenant_id": "tenant-b",
                "status": "rejected",
                "review_required": True,
                "invalidated_at": None,
                "deleted_at": None,
                "promoted_relation_id": None,
            },
        ],
        "relations": [],
    }


def _run_json_command(
    command: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    connection: _FakeEvalClaimConnection,
) -> tuple[int, dict[str, Any]]:
    async def connect(*args: Any, **kwargs: Any) -> _FakeEvalClaimConnection:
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


def test_eval_gates_reports_persisted_and_unknown_gates_without_network_or_mutation(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def forbidden_eval(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("eval-gates must not run live eval suites")

    monkeypatch.setattr(harness, "run_eval_suite", forbidden_eval)
    connection = _FakeEvalClaimConnection(_rows())
    before = connection.snapshot()

    exit_code, payload = _run_json_command("eval-gates", monkeypatch, capsys, connection)

    assert exit_code == 0
    assert payload["command"] == "eval-gates"
    assert payload["metadata"]["read_only"] is True
    assert payload["metadata"]["live_eval_invoked"] is False
    assert payload["metadata"]["provider_calls_invoked"] is False
    assert payload["summary"]["gate_count"] == 1
    assert payload["summary"]["status_counts"] == {"passing": 1}
    assert "EVAL_GATE_UNKNOWN_FOR_CAPABILITY" in {
        finding["code"] for finding in payload["findings"]
    }
    assert connection.transactions == [{"readonly": True}]
    assert connection.closed is True
    assert connection.snapshot() == before
    assert "set_config('app.tenant_id'" in connection.executed_sql[0]
    assert all(not _MUTATING_SQL.search(query) for query in connection.executed_sql)
    rendered = json.dumps(payload)
    assert "retrieval_quality" in rendered
    assert "tenant-b-secret-gate" not in rendered
    assert "tenant-b" not in rendered
    assert "/private" not in rendered


def test_stale_claims_reports_tenant_scoped_suspect_claims_without_mutation(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    connection = _FakeEvalClaimConnection(_rows())
    before = connection.snapshot()

    exit_code, payload = _run_json_command("stale-claims", monkeypatch, capsys, connection)

    assert exit_code == 1
    assert payload["command"] == "stale-claims"
    assert payload["status"] == "fail"
    assert payload["metadata"]["read_only"] is True
    assert payload["metadata"]["tenant_scoped"] is True
    assert payload["dependencies"][0]["transaction"] == "readonly"
    assert payload["dependencies"][0]["tenant_context_set"] is True
    assert connection.transactions == [{"readonly": True}]
    assert connection.closed is True
    assert connection.snapshot() == before
    assert "set_config('app.tenant_id'" in connection.executed_sql[0]
    assert all(not _MUTATING_SQL.search(query) for query in connection.executed_sql)
    assert [finding["code"] for finding in payload["findings"]] == sorted(
        finding["code"] for finding in payload["findings"]
    )
    rendered = json.dumps(payload)
    assert "claim-a-checksum" in rendered
    assert "claim-a-candidate" in rendered
    assert "claim-a-invalidated" in rendered
    assert "fact-a-promoted-missing" in rendered
    assert "claim-b-stale" not in rendered
    assert "fact-b-rejected" not in rendered
    assert "tenant-b" not in rendered


def test_stale_claims_reports_chain_status_without_mutation(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    connection = _FakeEvalClaimConnection(_rows())
    before = connection.snapshot()

    exit_code, payload = _run_json_command("stale-claims", monkeypatch, capsys, connection)

    assert exit_code == 1
    assert payload["command"] == "stale-claims"
    assert payload["metadata"]["read_only"] is True
    assert connection.transactions == [{"readonly": True}]
    assert connection.closed is True
    assert connection.snapshot() == before
    assert "set_config('app.tenant_id'" in connection.executed_sql[0]
    assert all(not _MUTATING_SQL.search(query) for query in connection.executed_sql)

    chain_findings = [
        finding
        for finding in payload["findings"]
        if finding["code"] == "STALE_CLAIM_CHAIN_LIFECYCLE"
    ]
    assert [finding["id"] for finding in chain_findings] == [
        "stale_claim.chain.chain-a-contradicts.contradicts",
        "stale_claim.chain.chain-a-supersedes.supersedes",
    ]
    locations = {finding["resource_id"]: finding["location"] for finding in chain_findings}
    assert locations["chain-a-supersedes"] == {
        "source_claim_id": "claim-a-candidate",
        "target_claim_id": "claim-a-checksum",
        "link_type": "supersedes",
        "lifecycle_status": "superseded",
        "target_review_status": "approved",
        "source_type": "review_action",
        "source_event_id": "review-event-72-supersedes",
        "recommended_next_action": "prefer_current_claim_and_keep_superseded_claim_auditable",
        "mutates_state": False,
    }
    assert locations["chain-a-contradicts"]["link_type"] == "contradicts"
    assert locations["chain-a-contradicts"]["lifecycle_status"] == "invalidated"
    assert locations["chain-a-contradicts"]["source_event_id"] == "promotion-conflict-72"
    rendered = json.dumps(payload)
    assert "tenant-b-event" not in rendered
    assert "tenant-b" not in rendered


@pytest.mark.parametrize("command", ["eval-gates", "stale-claims"])
def test_eval_gates_and_stale_claims_dependency_unavailable_maps_to_exit_code_3(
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

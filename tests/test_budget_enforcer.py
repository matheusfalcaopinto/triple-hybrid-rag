from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from triple_hybrid_rag import cli
from triple_hybrid_rag.policy import BudgetEnforcer, RuntimeBudget, budget_report


class MonotonicClock:
    def __init__(self) -> None:
        self.value: float = 100.0

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


def test_budget_enforcer_tracks_tokens_calls_candidates_and_latency(tmp_path: Path) -> None:
    clock = MonotonicClock()
    enforcer = BudgetEnforcer(
        RuntimeBudget(
            max_total_candidates=3, max_embedding_tokens=10, max_llm_calls=2, max_api_calls=3
        ),
        audit_path=tmp_path / "budget.jsonl",
        clock=clock,
    )
    usage = enforcer.start_query(
        query_id="trace-1",
        tenant_id="tenant-a",
        subject_id="alice",
        metadata={"query": "raw sensitive query", "safe_id": "req-1"},
    )

    _ = enforcer.record_embedding(usage, tokens=4)
    _ = enforcer.record_api_call(usage, tokens=2, latency_ms=12.5)
    _ = enforcer.record_llm_call(usage, tokens=3, latency_ms=7.5)
    limited = enforcer.limit_candidates(usage, ["a", "b"])
    clock.advance(0.05)
    snapshot = enforcer.finish_query(usage)

    assert limited == ["a", "b"]
    assert usage.token_usage == 9
    assert usage.embedding_tokens == 4
    assert usage.llm_calls == 1
    assert usage.api_calls == 1
    assert usage.candidates_requested == 2
    assert usage.candidates_returned == 2
    assert usage.latency_ms == pytest.approx(50.0)
    assert usage.budget_exhausted is False
    assert snapshot["budget_exhausted"] is False
    assert not (tmp_path / "budget.jsonl").exists()
    assert usage.metadata["query"]["redacted"] is True
    assert usage.metadata["safe_id"] == "req-1"


def test_budget_exhaustion_returns_partial_results_and_writes_jsonl_snapshot(
    tmp_path: Path,
) -> None:
    audit_path = tmp_path / "budget.jsonl"
    enforcer = BudgetEnforcer(
        RuntimeBudget(max_total_candidates=2, max_embedding_tokens=3, max_llm_calls=1),
        audit_path=audit_path,
    )
    usage = enforcer.start_query(query_id="trace-2", tenant_id="tenant-a", subject_id="bob")

    _ = enforcer.record_embedding(usage, tokens=4)
    _ = enforcer.record_llm_call(usage)
    _ = enforcer.record_llm_call(usage)
    result_set = enforcer.partial_results(usage, ["r1", "r2", "r3"], metadata={"source": "unit"})
    snapshot = enforcer.finish_query(usage)

    assert result_set.results == ["r1", "r2"]
    assert result_set.metadata["source"] == "unit"
    assert result_set.metadata["budget_exhausted"] is True
    assert set(result_set.metadata["exhaustion_reasons"]) == {
        "embedding_budget_exhausted",
        "llm_call_budget_exhausted",
        "candidate_budget_exhausted",
    }
    assert snapshot["event_type"] == "budget_exhausted"

    lines = audit_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["budget_exhausted"] is True
    assert payload["usage"]["tenant_id"] == "tenant-a"
    assert payload["usage"]["subject_id"] == "bob"
    assert payload["usage"]["candidates_returned"] == 2


def test_budget_report_summarizes_jsonl_snapshots(tmp_path: Path) -> None:
    audit_path = tmp_path / "budget.jsonl"
    enforcer = BudgetEnforcer(RuntimeBudget(max_total_candidates=1), audit_path=audit_path)
    usage = enforcer.start_query(query_id="trace-3", tenant_id="tenant-a")
    _ = enforcer.partial_results(usage, ["a", "b"])
    _ = enforcer.finish_query(usage)

    report = budget_report(audit_path)

    assert report["snapshot_count"] == 1
    assert report["budget_exhausted_count"] == 1
    assert report["reason_counts"] == {"candidate_budget_exhausted": 1}
    assert report["tenant_counts"] == {"tenant-a": 1}
    assert report["latest"]["usage"]["query_id"] == "trace-3"


def test_cli_budget_report_outputs_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    audit_path = tmp_path / "budget.jsonl"
    enforcer = BudgetEnforcer(RuntimeBudget(max_total_candidates=1), audit_path=audit_path)
    usage = enforcer.start_query(query_id="trace-4", tenant_id="tenant-cli")
    _ = enforcer.partial_results(usage, ["a", "b"])
    _ = enforcer.finish_query(usage)
    monkeypatch.setattr(
        sys,
        "argv",
        ["thr", "budget-report", "--json", "--audit-path", str(audit_path)],
    )

    cli.main()

    payload = json.loads(capsys.readouterr().out)
    assert payload["snapshot_count"] == 1
    assert payload["tenant_counts"] == {"tenant-cli": 1}

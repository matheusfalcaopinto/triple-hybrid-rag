"""Tests for the deterministic Task-22 evaluation harness and release gates."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

from triple_hybrid_rag.capabilities import (
    CAPABILITY_REGISTRY,
    GateStatus,
    eval_gate_status_from_records,
    resolve_capability,
)
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.evaluation.harness import (
    EvalGateRecord,
    RegressionTestRunner,
    assert_no_regression,
    latest_gate_status,
    publish_eval_gate,
    published_eval_gates,
    run_eval_suite,
    run_feature_eval,
)

RETRIEVAL_CORPUS_DIR = Path(__file__).resolve().parent / "fixtures" / "retrieval_corpus"


def _load_fixture_module(module_name: str, filename: str) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, RETRIEVAL_CORPUS_DIR / filename)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def test_smoke_eval_emits_required_metrics_and_sections() -> None:
    result = run_eval_suite("smoke", no_network=True)
    payload = result.to_dict()

    assert payload["pass"] is True
    assert payload["metrics"]["recall_at_k"] == 1.0
    assert payload["metrics"]["ndcg_at_10"] == 1.0
    assert payload["metrics"]["mrr"] == 1.0
    assert payload["metrics"]["citation_precision"] == 1.0
    assert payload["metrics"]["abstention_rate"] == 0.0
    assert payload["metrics"]["p95_latency_ms"] <= 50.0

    assert {
        "parsing",
        "retrieval",
        "graph",
        "information_extraction",
        "citation_precision",
        "generation_faithfulness",
        "latency",
        "cost",
        "security_regressions",
    }.issubset(payload["sections"])


def test_eval_suite_script_writes_json_metrics(tmp_path: Path) -> None:
    output_path = tmp_path / "eval-smoke.json"

    completed = subprocess.run(
        [
            sys.executable,
            "scripts/run_eval_suite.py",
            "--suite",
            "smoke",
            "--no-network",
            "--output",
            str(output_path),
        ],
        check=False,
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["pass"] is True
    assert payload["metrics"]["citation_precision"] == 1.0


def test_retrieval_corpus_shape_and_ground_truth_are_auditable() -> None:
    ingest_corpus = _load_fixture_module("retrieval_ingest_corpus_test", "ingest_corpus.py")

    documents = ingest_corpus.load_documents()
    queries = ingest_corpus.load_queries()
    ingest_corpus.validate_corpus(documents, queries)

    assert len(documents) == 50
    assert len(queries) == 25
    assert {doc["topic"] for doc in documents} == {
        "science",
        "history",
        "technology",
        "law",
        "medicine",
    }
    assert all(doc["metadata"]["anchor_position"] == "sentence_2" for doc in documents)
    assert all(len(query["relevance_judgments"]) == 2 for query in queries)


def test_retrieval_corpus_baseline_metrics_match_recorded_scores() -> None:
    eval_corpus = _load_fixture_module("retrieval_eval_corpus_test", "eval_corpus.py")
    baseline = json.loads((RETRIEVAL_CORPUS_DIR / "baseline_scores.json").read_text())

    result = eval_corpus.evaluate_corpus()

    assert result["document_count"] == 50
    assert result["query_count"] == 25
    assert result["metrics"] == baseline["metrics"]
    assert result["metrics"]["ndcg@5"] > 0.5
    assert result["metrics"]["mrr"] > 0.6
    assert result["metrics"]["recall@10"] > 0.7


def test_regression_runner_returns_deterministic_retrieval_metrics() -> None:
    runner = RegressionTestRunner(corpus_dir=RETRIEVAL_CORPUS_DIR)

    metrics = runner.run()

    assert metrics["document_count"] == 50
    assert metrics["query_count"] == 25
    assert metrics["ndcg@5"] == 1.0
    assert metrics["mrr"] == 1.0
    assert metrics["recall@10"] == 1.0
    assert metrics["pass"] is True


def test_regression_runner_rejects_missing_corpus(tmp_path: Path) -> None:
    runner = RegressionTestRunner(corpus_dir=tmp_path)

    with pytest.raises(FileNotFoundError, match="Retrieval corpus is missing"):
        _ = runner.run()


def test_run_feature_eval_hyde_returns_metrics_and_publishes_gate() -> None:
    metrics = run_feature_eval("hyde", {"rag_hyde_enabled": "true"})

    assert metrics["ndcg@5"] == 1.0
    assert metrics["mrr"] == 1.0
    assert metrics["recall@10"] == 1.0
    assert latest_gate_status(published_eval_gates())["eval.hyde.retrieval_quality"] == "passing"


def test_assert_no_regression_detects_ndcg_drop_beyond_default_threshold() -> None:
    baseline = {"ndcg@5": 1.0, "mrr": 1.0, "recall@10": 1.0}
    current = {"ndcg@5": 0.97, "mrr": 1.0, "recall@10": 1.0}

    with pytest.raises(AssertionError, match="ndcg dropped"):
        assert_no_regression(baseline, current)


def test_assert_no_regression_allows_metrics_within_threshold() -> None:
    baseline = {"ndcg@5": 1.0, "mrr": 1.0, "recall@10": 1.0}
    current = {"ndcg@5": 0.981, "mrr": 0.99, "recall@10": 0.99}

    _ = assert_no_regression(baseline, current)


def test_publish_eval_gate_records_capability_eval_status() -> None:
    record = publish_eval_gate("hyde", {"ndcg@5": 1.0, "mrr": 1.0, "recall@10": 1.0})

    assert record.gate_id == "eval.hyde.retrieval_quality"
    assert record.status == "passing"
    assert record.suite == "feature_regression"
    assert record.metrics["ndcg@5"] == 1.0
    assert latest_gate_status((record,))["eval.hyde.retrieval_quality"] == "passing"


def test_latest_eval_gate_record_controls_capability_resolution() -> None:
    records = (
        EvalGateRecord(
            gate_id="eval.hyde.retrieval_quality",
            status=GateStatus.PASSING.value,
            suite="smoke",
            completed_at="2026-04-28T00:00:00Z",
        ),
        EvalGateRecord(
            gate_id="eval.hyde.retrieval_quality",
            status=GateStatus.FAILING.value,
            suite="smoke",
            completed_at="2026-04-29T00:00:00Z",
        ),
    )

    gate_status = eval_gate_status_from_records(cast(tuple[EvalGateRecord, ...], records))
    resolution = resolve_capability(
        "hyde",
        config=RAGConfig(rag_hyde_enabled=True),
        eval_gate_status=gate_status,
    )

    assert gate_status["eval.hyde.retrieval_quality"] == GateStatus.FAILING.value
    assert resolution.enabled is False
    assert resolution.reason == "eval_gate_not_passing"


def test_default_on_feature_requires_passing_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    default_on_hyde = replace(CAPABILITY_REGISTRY["hyde"], default_enabled=True, config_flag=None)
    monkeypatch.setitem(CAPABILITY_REGISTRY, "hyde", default_on_hyde)

    blocked = resolve_capability("hyde")

    assert blocked.requested_enabled is True
    assert blocked.enabled is False
    assert blocked.reason == "eval_gate_not_passing"
    assert blocked.gate_status == GateStatus.UNKNOWN.value

    allowed = resolve_capability(
        "hyde",
        eval_gate_status={"eval.hyde.retrieval_quality": GateStatus.PASSING.value},
    )
    assert allowed.enabled is True

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from typing import Any
from uuid import uuid4

import pytest

from triple_hybrid_rag import cli_evaluation
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.evaluation import harness
from triple_hybrid_rag.evaluation.gate_binding import EvalGateBinding
from triple_hybrid_rag.evaluation.graph_write_runtime import (
    CAPABILITY_ID,
    GraphWriteRuntimeEvalContext,
)


def _graph_metrics(*, passed: bool = False, recovery_failures: int = 1) -> dict[str, Any]:
    return {
        "serialization_violations": 0,
        "duplicate_effects": 0,
        "tenant_leaks": 0,
        "recovery_failures": recovery_failures,
        "provider_calls": 0,
        "p95_latency_ms": 42.0,
        "restart_recovery_verified": recovery_failures == 0,
        "controlled_degradation_detected": True,
        "feature_exercised": True,
        "real_provider_validation": True,
        "provider_calls_counted": passed,
        "validation_tier": "candidate_runtime_real_postgresql",
        "evaluation_mode": "candidate_runtime",
        "threshold_version": "graph_write_serialization.v1",
        "required_metrics": [
            "serialization_violations",
            "duplicate_effects",
            "tenant_leaks",
            "recovery_failures",
            "provider_calls",
            "p95_latency_ms",
        ],
        "promotion_eligible": passed,
        "pass": passed,
    }


def _context(binding: EvalGateBinding | None = None) -> GraphWriteRuntimeEvalContext:
    return GraphWriteRuntimeEvalContext(
        capability_id="graph_write_serialization",
        config=RAGConfig(_env_file=None, rag_graph_write_queue_enabled=True),  # type: ignore[call-arg]
        pool=object(),
        tenant_a="tenant-a",
        tenant_b="tenant-b",
        fixture_entity_id=uuid4(),
        fixture_document_id=None,
        operation_prefix="id45-integration-test",
        permitted_fixture_tenants=("tenant-a", "tenant-b"),
        trusted_evaluation_bootstrap=True,
        eval_gate_binding=binding,
    )


def test_publish_eval_gate_preserves_graph_write_required_metrics() -> None:
    record = harness.publish_eval_gate(CAPABILITY_ID, _graph_metrics())

    assert set(record.metrics) >= {
        "serialization_violations",
        "duplicate_effects",
        "tenant_leaks",
        "recovery_failures",
        "provider_calls",
        "p95_latency_ms",
    }
    assert record.metadata["threshold_version"] == "graph_write_serialization.v1"
    assert set(record.metadata["required_metrics"]) == {
        "serialization_violations",
        "duplicate_effects",
        "tenant_leaks",
        "recovery_failures",
        "provider_calls",
        "p95_latency_ms",
    }


def test_publish_eval_gate_rejects_graph_metrics_for_other_capability() -> None:
    metrics = _graph_metrics()

    with pytest.raises(ValueError, match="only be published"):
        harness.publish_eval_gate("some_other_capability", metrics)


def test_passing_graph_write_gate_requires_restart_recovery() -> None:
    metrics = _graph_metrics(passed=True, recovery_failures=0)
    metrics["restart_recovery_verified"] = False

    with pytest.raises(ValueError, match="restart recovery"):
        harness.publish_eval_gate(CAPABILITY_ID, metrics)


def test_graph_write_runtime_binding_validates_all_binding_fields() -> None:
    context = _context()
    stale = replace(context.binding(), code_revision="stale-code")

    with pytest.raises(ValueError, match="code_revision"):
        harness.run_feature_eval(CAPABILITY_ID, {}, runtime_context=_context(stale))


def test_cli_graph_write_payload_does_not_require_retrieval_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = _context()
    metrics = _graph_metrics()

    monkeypatch.setattr(harness, "run_feature_eval", lambda *_args, **_kwargs: metrics)
    args = argparse.Namespace(
        acceptance_manifest=None,
        artifact_root=None,
        persist_acceptance=False,
        output=None,
        feature=CAPABILITY_ID,
        runtime_context_factory="fixture:factory",
        config_override=[],
        candidate_provider=None,
        candidate_model=None,
        provider_kind="embedding",
        tenant="tenant-a",
        collection=None,
        suite="smoke",
        no_network=True,
    )

    result = cli_evaluation.evaluate_from_args(
        args, runtime_context_loader=lambda _path: lambda _args, _overrides: context
    )

    assert result.exit_code == 1
    required = [str(metric) for metric in metrics["required_metrics"]]
    assert result.payload["canonical_metrics"] == {metric: metrics[metric] for metric in required}
    assert result.payload["gate_eligible"] is False


def test_cli_non_graph_feature_still_requires_retrieval_metrics() -> None:
    payload = {
        "command": "eval",
        "mode": "feature",
        "feature": "hyde",
        "pass": False,
        "metrics": _graph_metrics(),
        "validation_tier": "candidate_runtime_real_postgresql",
    }

    with pytest.raises(ValueError, match="missing required metrics"):
        cli_evaluation._validate_eval_payload(payload)  # type: ignore[attr-defined]


def test_passing_graph_write_gate_requires_runtime_context_binding_and_proof() -> None:
    metrics = _graph_metrics(passed=True, recovery_failures=0)
    metrics["provider_calls_counted"] = True

    with pytest.raises(ValueError, match="runtime context binding"):
        harness.publish_eval_gate(CAPABILITY_ID, metrics)


def test_forged_passing_graph_write_gate_with_copied_binding_is_rejected() -> None:
    context = _context()
    metrics = _graph_metrics(passed=True, recovery_failures=0)
    metrics["provider_calls_counted"] = True
    metrics["graph_write_runtime_context"] = {
        "evaluator": "GraphWriteRuntimeEvalContext",
        "binding": asdict(context.binding()),
        "required_metrics": metrics["required_metrics"],
    }

    with pytest.raises(ValueError, match="actual runtime execution"):
        harness.publish_eval_gate(
            CAPABILITY_ID,
            metrics,
            eval_gate_binding=context.binding(),
            tenant_id="tenant-a",
        )


def test_id45_publish_dispatches_by_feature_not_metric_shape() -> None:
    metrics = {
        "ndcg@5": 0.0,
        "mrr": 0.0,
        "recall@10": 0.0,
        "pass": False,
    }

    with pytest.raises(ValueError, match="Graph-write eval requires required_metrics"):
        harness.publish_eval_gate(CAPABILITY_ID, metrics)


def test_cli_rejects_forged_passing_graph_write_payload_without_runtime_execution() -> None:
    metrics = _graph_metrics(passed=True, recovery_failures=0)
    metrics["provider_calls_counted"] = True
    payload = {
        "mode": "feature",
        "feature": CAPABILITY_ID,
        "metrics": metrics,
        "pass": True,
    }

    with pytest.raises(ValueError, match="runtime context execution"):
        cli_evaluation._validate_eval_payload(payload)


def test_cli_runtime_feature_path_allows_graph_write_real_postgresql_tier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metrics = _graph_metrics(passed=True, recovery_failures=0)
    metrics["provider_calls_counted"] = True
    context = _context()

    monkeypatch.setattr(harness, "run_feature_eval", lambda *_args, **_kwargs: metrics)
    args = argparse.Namespace(
        acceptance_manifest=None,
        artifact_root=None,
        persist_acceptance=False,
        output=None,
        feature=CAPABILITY_ID,
        runtime_context_factory="fixture:factory",
        config_override=[],
        candidate_provider=None,
        candidate_model=None,
        provider_kind="embedding",
        tenant="tenant-a",
        collection=None,
        suite="smoke",
        no_network=True,
    )

    result = cli_evaluation.evaluate_from_args(
        args, runtime_context_loader=lambda _path: lambda _args, _overrides: context
    )

    assert result.exit_code == 0
    assert result.payload["validation_tier"] == "candidate_runtime_real_postgresql"
    with pytest.raises(ValueError, match="runtime context execution"):
        cli_evaluation._validate_eval_payload(result.payload)  # type: ignore[attr-defined]


def test_harness_consumes_failed_runtime_graph_write_seal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metrics = _graph_metrics(passed=False, recovery_failures=1)

    async def fake_run_graph_write_runtime_eval(
        _context: GraphWriteRuntimeEvalContext,
    ) -> dict[str, Any]:
        return metrics

    monkeypatch.setattr(harness, "run_graph_write_runtime_eval", fake_run_graph_write_runtime_eval)

    before = len(harness._GRAPH_WRITE_RUNTIME_EVAL_SEALS)  # type: ignore[attr-defined]
    result = harness.run_feature_eval(CAPABILITY_ID, {}, runtime_context=_context())

    assert result is metrics
    assert len(harness._GRAPH_WRITE_RUNTIME_EVAL_SEALS) == before  # type: ignore[attr-defined]


def test_cli_consumes_failed_runtime_graph_write_payload_seal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metrics = _graph_metrics(passed=False, recovery_failures=1)

    def fake_run_feature_eval(
        _feature_id: str,
        _config_overrides: dict[str, Any],
        *,
        runtime_context: GraphWriteRuntimeEvalContext,
    ) -> dict[str, Any]:
        return metrics

    monkeypatch.setattr(cli_evaluation.harness, "run_feature_eval", fake_run_feature_eval)
    context = _context()
    args = argparse.Namespace(
        artifact_root=None,
        persist_acceptance=False,
        output=None,
        feature=CAPABILITY_ID,
        runtime_context_factory="fixture:factory",
        config_override=[],
        candidate_provider=None,
        candidate_model=None,
        provider_kind="embedding",
        tenant="tenant-a",
        collection=None,
        suite="smoke",
        no_network=True,
    )

    before = len(cli_evaluation._CLI_RUNTIME_EVAL_PAYLOAD_SEALS)  # type: ignore[attr-defined]
    result = cli_evaluation.evaluate_from_args(
        args, runtime_context_loader=lambda _path: lambda _args, _overrides: context
    )

    assert result.exit_code == 1
    assert len(cli_evaluation._CLI_RUNTIME_EVAL_PAYLOAD_SEALS) == before  # type: ignore[attr-defined]


def test_run_feature_eval_seals_graph_write_metrics_for_publication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metrics = _graph_metrics(passed=True, recovery_failures=0)
    metrics["provider_calls_counted"] = True

    async def fake_run_graph_write_runtime_eval(
        _context: GraphWriteRuntimeEvalContext,
    ) -> dict[str, Any]:
        return metrics

    monkeypatch.setattr(harness, "run_graph_write_runtime_eval", fake_run_graph_write_runtime_eval)

    result = harness.run_feature_eval(CAPABILITY_ID, {}, runtime_context=_context())

    assert result is metrics
    assert harness.published_eval_gates()[-1].status == "passing"
    with pytest.raises(ValueError, match="actual runtime execution"):
        harness.publish_eval_gate(
            CAPABILITY_ID,
            metrics,
            eval_gate_binding=_context().binding(),
            tenant_id="tenant-a",
        )


def test_harness_runtime_seal_rejects_reused_id_with_different_object() -> None:
    context = _context()
    sealed = _graph_metrics(passed=True, recovery_failures=0)
    sealed["provider_calls_counted"] = True
    forged = dict(sealed)
    harness._GRAPH_WRITE_RUNTIME_EVAL_SEALS[id(forged)] = (  # type: ignore[attr-defined]
        sealed,
        harness._metrics_digest(forged),  # type: ignore[attr-defined]
        context.binding(),
    )

    with pytest.raises(ValueError, match="identity mismatch"):
        harness.publish_eval_gate(
            CAPABILITY_ID,
            forged,
            eval_gate_binding=context.binding(),
            tenant_id="tenant-a",
        )


def test_cli_runtime_seal_rejects_reused_id_with_different_object() -> None:
    metrics = _graph_metrics(passed=True, recovery_failures=0)
    metrics["provider_calls_counted"] = True
    sealed = {
        "mode": "feature",
        "feature": CAPABILITY_ID,
        "metrics": metrics,
        "pass": True,
    }
    forged = dict(sealed)
    cli_evaluation._CLI_RUNTIME_EVAL_PAYLOAD_SEALS[id(forged)] = (  # type: ignore[attr-defined]
        sealed,
        cli_evaluation._payload_digest(forged),  # type: ignore[attr-defined]
    )

    with pytest.raises(ValueError, match="identity mismatch"):
        cli_evaluation._validate_eval_payload(forged)  # type: ignore[attr-defined]

# ruff: noqa: E402
# pyright: reportMissingTypeStubs=false, reportPrivateUsage=false, reportAny=false, reportUnusedCallResult=false

"""Contract tests for optional code-aware ingestion."""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.slow

from triple_hybrid_rag import cli
from triple_hybrid_rag.capabilities import (
    CAPABILITY_REGISTRY,
    CapabilityKind,
    CapabilityLifecycle,
    CapabilityStatus,
    GateStatus,
    capability_matrix,
    resolve_capability,
)
from triple_hybrid_rag.code_ingestion_contract import (
    CODE_GRAPH_NODE_TYPES,
    CODE_GRAPH_RELATION_TYPES,
    CODE_GRAPH_TABLES,
    CODE_INGESTION_DEPENDENCY_REVIEW_REQUIREMENT,
    CODE_INGESTION_LICENSE_REVIEW_REQUIREMENT,
    CODE_INGESTION_PARSE_STATUSES,
    CODE_INGESTION_SUPPORTED_EXTENSIONS,
    CODE_INGESTION_SUPPORTED_LANGUAGES,
)
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.evaluation.gate_binding import EvalGateBinding
from triple_hybrid_rag.retrieval.service import _resolve_code_retrieval_gate

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = PROJECT_ROOT / "database" / "schema.sql"
DASHBOARD_MAIN_PATH = PROJECT_ROOT / "dashboard" / "backend" / "main.py"


def _gate_binding() -> EvalGateBinding:
    return EvalGateBinding(
        tenant_id="default",
        config_fingerprint="config:test",
        model_fingerprint="model:test",
        corpus_fingerprint="corpus:test",
        schema_revision="schema:test",
        code_revision="code:test",
    )


def _passing_code_gate(gate_id: str) -> dict[str, dict[str, object]]:
    return {
        gate_id: {
            "status": GateStatus.PASSING.value,
            "metrics": {
                "ndcg@5": 1.0,
                "mrr": 1.0,
                "recall@10": 1.0,
                "pass": True,
                "p95_latency_ms": 1.0,
                "provider_calls": 0,
            },
            "metadata": {
                "tenant_id": "default",
                "capability_id": "code_aware_ingestion",
                "config_fingerprint": "config:test",
                "model_fingerprint": "model:test",
                "corpus_fingerprint": "corpus:test",
                "schema_revision": "schema:test",
                "code_revision": "code:test",
                "required_metrics": ["ndcg", "mrr", "recall"],
                "threshold_version": "retrieval_quality.v1",
                "metric_thresholds": {"min_ndcg": 1.0, "min_mrr": 1.0, "min_recall": 1.0},
                "pass_explicit": True,
                "validation_tier": "candidate_runtime_real_provider",
                "real_provider_validation": True,
                "promotion_eligible": True,
                "controlled_degradation_detected": True,
                "feature_exercised": True,
            },
        }
    }


def _schema_block(schema: str, start: str, end: str) -> str:
    start_index = schema.index(start)
    end_index = schema.index(end, start_index)
    return schema[start_index:end_index]


@pytest.mark.asyncio
async def test_code_ingestion_disabled_refuses_explicit_mode(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("RAG_CODE_INGESTION_ENABLED", raising=False)
    monkeypatch.delenv("RAG_CODE_INGESTION_MODE", raising=False)
    monkeypatch.setattr(cli, "_interrupted", False)

    args = cli._build_parser().parse_args(
        ["ingest", "/repo/does-not-need-to-exist", "--code-aware"]
    )

    with pytest.raises(SystemExit) as exc_info:
        await cli._run_ingest(args)

    captured = capsys.readouterr()
    assert exc_info.value.code == 2
    assert "Code-aware ingestion requires RAG_CODE_INGESTION_ENABLED=true" in captured.err
    assert "RAG_CODE_INGESTION_MODE=code" in captured.err
    assert "Scanning" not in captured.out


def test_normal_document_ingestion_contract_remains_unchanged(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    markdown = docs / "readme.md"
    python_source = docs / "module.py"
    markdown.write_text("# document", encoding="utf-8")
    python_source.write_text("def example():\n    return 1\n", encoding="utf-8")

    parser = cli._build_parser()
    args = parser.parse_args(["ingest", str(docs)])
    assert args.code_aware is False
    assert args.file == str(docs)
    assert markdown.is_file()
    assert python_source.is_file()


def test_code_ingestion_config_defaults_are_disabled_and_bounded() -> None:
    config = RAGConfig()

    assert config.rag_code_ingestion_enabled is False
    assert config.rag_code_ingestion_mode == "disabled"
    assert config.rag_code_allowed_roots == ""
    assert config.rag_code_max_files > 0
    assert config.rag_code_max_file_bytes > 0
    assert config.rag_code_max_total_bytes > config.rag_code_max_file_bytes
    assert config.rag_code_max_archive_uncompressed_bytes > 0
    assert config.rag_code_max_depth > 0
    assert config.rag_code_parser_dependency_mode == "contract_only"
    assert config.rag_code_parser_fallback_mode == "skip"
    assert "node_modules/**" in config.rag_code_ignore_globs


def test_code_ingestion_contract_constants_are_exact() -> None:
    assert CODE_INGESTION_SUPPORTED_LANGUAGES == ("python", "typescript", "javascript")
    assert CODE_INGESTION_SUPPORTED_EXTENSIONS == (".py", ".ts", ".tsx", ".js", ".jsx")
    assert CODE_INGESTION_PARSE_STATUSES == (
        "parsed",
        "degraded",
        "unsupported",
        "parse_error",
        "skipped_ignored",
        "skipped_binary",
        "skipped_oversize",
        "skipped_secret",
    )
    assert CODE_GRAPH_NODE_TYPES == ("code_file", "code_module", "code_symbol")
    assert CODE_GRAPH_RELATION_TYPES == ("defines", "imports", "depends_on")
    assert "calls" not in CODE_GRAPH_RELATION_TYPES
    assert CODE_GRAPH_TABLES == (
        "rag_code_files",
        "rag_code_modules",
        "rag_code_symbols",
        "rag_code_edges",
    )
    assert "dependency and license review" in CODE_INGESTION_DEPENDENCY_REVIEW_REQUIREMENT
    assert "source license" in CODE_INGESTION_LICENSE_REVIEW_REQUIREMENT


def test_code_aware_ingestion_capability_registry_contract() -> None:
    capability = CAPABILITY_REGISTRY["code_aware_ingestion"]
    payload = capability_matrix()["code_aware_ingestion"]
    metadata = payload["metadata"]

    assert capability.kind == CapabilityKind.FEATURE
    assert capability.name == "Code-Aware Ingestion"
    assert capability.config_flag == "rag_code_ingestion_enabled"
    assert capability.default_enabled is False
    assert capability.status == CapabilityStatus.IMPLEMENTED
    assert capability.lifecycle_state == CapabilityLifecycle.IMPLEMENTED_GATED
    assert capability.runtime_selectable is True
    assert capability.dashboard_exposure is False
    assert capability.eval_gate is not None
    assert capability.eval_gate.gate_id == "eval.code_aware_ingestion.ingestion_security"
    assert payload["status"] == CapabilityStatus.IMPLEMENTED.value
    assert payload["runtime_selectable"] is True
    assert metadata["safe_default"] == "disabled"
    assert metadata["contract_status"] == "implemented_gated_no_infra"
    assert metadata["lifecycle_evidence_source"] == "tests/test_code_ingestion.py"
    assert metadata["languages"] == ",".join(CODE_INGESTION_SUPPORTED_LANGUAGES)
    assert metadata["node_types"] == ",".join(CODE_GRAPH_NODE_TYPES)
    assert metadata["relation_types"] == ",".join(CODE_GRAPH_RELATION_TYPES)
    assert "calls" not in metadata["relation_types"].split(",")
    assert metadata["parse_statuses"] == ",".join(CODE_INGESTION_PARSE_STATUSES)
    assert metadata["graph_namespace"] == ",".join(CODE_GRAPH_TABLES)
    assert metadata["dependency_review_required"] == CODE_INGESTION_DEPENDENCY_REVIEW_REQUIREMENT
    assert metadata["license_review_required"] == CODE_INGESTION_LICENSE_REVIEW_REQUIREMENT


def test_code_aware_ingestion_capability_requires_passing_gate() -> None:
    config = RAGConfig(rag_code_ingestion_enabled=True)
    eval_gate = CAPABILITY_REGISTRY["code_aware_ingestion"].eval_gate
    assert eval_gate is not None

    without_gate = resolve_capability(
        "code_aware_ingestion",
        config=config,
    )
    with_gate = resolve_capability(
        "code_aware_ingestion",
        config=config,
        eval_gate_status={eval_gate.gate_id: GateStatus.PASSING},
    )
    with_bound_gate = resolve_capability(
        "code_aware_ingestion",
        config=config,
        eval_gate_status=_passing_code_gate(eval_gate.gate_id),
        eval_gate_binding=_gate_binding(),
    )

    assert without_gate.enabled is False
    assert without_gate.requested_enabled is True
    assert without_gate.config_enabled is True
    assert without_gate.reason == "eval_gate_not_passing"
    assert with_gate.enabled is False
    assert with_gate.reason == "eval_gate_metadata_missing"
    assert with_bound_gate.enabled is True
    assert with_bound_gate.reason == "enabled"


def test_code_retrieval_gate_honors_capability_resolution_not_raw_status() -> None:
    config = RAGConfig(rag_code_ingestion_enabled=True, rag_code_ingestion_mode="code")
    eval_gate = CAPABILITY_REGISTRY["code_aware_ingestion"].eval_gate
    assert eval_gate is not None

    gate = _resolve_code_retrieval_gate(
        config,
        eval_gate_status={eval_gate.gate_id: GateStatus.PASSING},
        tenant_overrides=None,
    )

    assert gate["gate_status"] == GateStatus.PASSING.value
    assert gate["enabled"] is False
    assert gate["reason"] == "eval_gate_metadata_missing"
    assert gate["capability_status"] == "not_evaluated"


def test_code_retrieval_gate_requires_bound_current_context() -> None:
    config = RAGConfig(rag_code_ingestion_enabled=True, rag_code_ingestion_mode="code")
    eval_gate = CAPABILITY_REGISTRY["code_aware_ingestion"].eval_gate
    assert eval_gate is not None

    gate = _resolve_code_retrieval_gate(
        config,
        eval_gate_status=_passing_code_gate(eval_gate.gate_id),
        tenant_overrides=None,
    )
    bound_gate = _resolve_code_retrieval_gate(
        config,
        eval_gate_status=_passing_code_gate(eval_gate.gate_id),
        tenant_overrides=None,
        eval_gate_binding=_gate_binding(),
    )

    assert gate["enabled"] is False
    assert gate["reason"] == "eval_gate_context_missing"
    assert bound_gate["enabled"] is True
    assert bound_gate["reason"] == "enabled"


def test_code_graph_tables_are_persisted_in_migration_baseline() -> None:
    schema = SCHEMA_PATH.read_text(encoding="utf-8")
    dashboard_schema = DASHBOARD_MAIN_PATH.read_text(encoding="utf-8")

    for table in CODE_GRAPH_TABLES:
        assert f"CREATE TABLE IF NOT EXISTS {table}" in schema
        assert f"CREATE TABLE IF NOT EXISTS {table}" not in dashboard_schema

    assert "ALTER TABLE %I ENABLE ROW LEVEL SECURITY" in schema
    assert "CREATE POLICY tenant_isolation ON %I" in schema


def test_code_graph_baseline_ships_parser_persistence_contracts() -> None:
    schema = SCHEMA_PATH.read_text(encoding="utf-8")

    assert "language TEXT" in schema
    assert "parse_status TEXT" in schema
    assert "node_type TEXT" in schema
    assert "source_node_type TEXT" in schema
    assert "target_node_type TEXT" in schema

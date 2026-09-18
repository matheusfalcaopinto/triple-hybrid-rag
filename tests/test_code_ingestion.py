# ruff: noqa: E402

"""Focused no-infrastructure tests for hardened code-aware ingestion."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from triple_hybrid_rag import cli
from triple_hybrid_rag.capabilities import (
    CAPABILITY_REGISTRY,
    CapabilityLifecycle,
    CapabilityStatus,
    GateStatus,
    capability_matrix,
    resolve_capability,
)
from triple_hybrid_rag.code_blast_radius import CodeBlastRadiusTarget
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.evaluation.gate_binding import EvalGateBinding

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CODE_AWARE_PATH = PROJECT_ROOT / "src" / "triple_hybrid_rag" / "ingestion" / "code_aware.py"


def _gate_binding(capability_id: str = "default") -> EvalGateBinding:
    _ = capability_id
    return EvalGateBinding(
        tenant_id="default",
        config_fingerprint="config:test",
        model_fingerprint="model:test",
        corpus_fingerprint="corpus:test",
        schema_revision="schema:test",
        code_revision="code:test",
    )


def _passing_gate(capability_id: str, gate_id: str) -> dict[str, dict[str, object]]:
    return {
        gate_id: {
            "status": GateStatus.PASSING.value,
            "metrics": {
                "ndcg@5": 1.0,
                "mrr": 1.0,
                "recall@10": 1.0,
                "p95_latency_ms": 1.0,
                "provider_calls": 0,
                "pass": True,
            },
            "metadata": {
                "tenant_id": "default",
                "capability_id": capability_id,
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


def _load_code_aware_module() -> Any:
    spec = importlib.util.spec_from_file_location("code_aware_under_test", CODE_AWARE_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


code_aware = _load_code_aware_module()


def _config(root: Path, **overrides: object) -> RAGConfig:
    values: dict[str, object] = {
        "rag_code_ingestion_enabled": True,
        "rag_code_ingestion_mode": "code",
        "rag_code_allowed_roots": str(root),
        "rag_code_max_files": 100,
        "rag_code_max_file_bytes": 64 * 1024,
        "rag_code_max_total_bytes": 256 * 1024,
        "rag_code_max_archive_uncompressed_bytes": 256 * 1024,
        "rag_code_max_depth": 8,
        "rag_code_ignore_globs": ".git/**,node_modules/**,dist/**,build/**,.venv/**,venv/**,__pycache__/**",
    }
    values.update(overrides)
    return RAGConfig(**cast(Any, values))


def test_python_typescript_and_javascript_chunking_is_parsed() -> None:
    python_result = code_aware.chunk_code_text(
        path="src/pkg/math_utils.py",
        text="class Calculator:\n    def add(self, left: int, right: int) -> int:\n        return left + right\n\ndef helper():\n    return 1\n",
    )
    ts_result = code_aware.chunk_code_text(
        path="web/app.ts",
        text="import { double } from './util';\nexport class Greeter {\n  greet(name: string) {\n    return double(name.length);\n  }\n}\nexport const run = () => new Greeter().greet('Ada');\n",
    )
    js_result = code_aware.chunk_code_text(
        path="web/util.js",
        text="export function double(value) {\n  return value * 2;\n}\n",
    )

    assert python_result.parse_status == "parsed"
    assert ts_result.parse_status == "parsed"
    assert js_result.parse_status == "parsed"
    assert {symbol.qualified_name for symbol in python_result.symbols} == {
        "pkg.math_utils.Calculator",
        "pkg.math_utils.Calculator.add",
        "pkg.math_utils.helper",
    }
    assert {symbol.qualified_name for symbol in ts_result.symbols} == {
        "web.app.Greeter",
        "web.app.Greeter.greet",
        "web.app.run",
    }
    assert {symbol.qualified_name for symbol in js_result.symbols} == {"web.util.double"}
    assert all(symbol.span.start_line >= 1 for symbol in [*ts_result.symbols, *js_result.symbols])


@pytest.mark.asyncio
async def test_code_aware_ingestor_builds_graph_and_blast_radius(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "math_utils.py").write_text(
        "def add(left: int, right: int) -> int:\n    return left + right\n",
        encoding="utf-8",
    )
    (repo / "app.py").write_text(
        "from math_utils import add\n\ndef main() -> int:\n    return add(1, 2)\n",
        encoding="utf-8",
    )
    (repo / "util.js").write_text(
        "export function double(value) {\n  return value * 2;\n}\n",
        encoding="utf-8",
    )
    (repo / "app.ts").write_text(
        "import { double } from './util';\nexport const run = () => double(21);\n",
        encoding="utf-8",
    )

    ingestor = code_aware.CodeAwareIngestor(_config(tmp_path))
    result = ingestor.ingest_local(
        code_aware.CodeAwareIngestionRequest(
            source_path=repo,
            tenant_id="tenant-a",
            source_root_id="repo-a",
        )
    )
    public_payload = result.to_public_dict()

    assert result.graph_namespace == (
        "rag_code_files",
        "rag_code_modules",
        "rag_code_symbols",
        "rag_code_edges",
    )
    assert set(result.parsed_paths) == {"app.py", "app.ts", "math_utils.py", "util.js"}
    assert public_payload["record_counts"] == {
        "rag_code_files": 4,
        "rag_code_modules": 4,
        "rag_code_symbols": 4,
        "rag_code_edges": 12,
    }
    assert all(file.tenant_id == "tenant-a" for file in result.graph_records.files)
    assert {edge.relation_type for edge in result.graph_records.edges} == {
        "defines",
        "imports",
        "depends_on",
    }
    assert all(edge.source_node_type.startswith("code_") for edge in result.graph_records.edges)
    assert all(edge.target_node_type.startswith("code_") for edge in result.graph_records.edges)

    report = await ingestor.blast_radius_report(
        result,
        tenant_id="tenant-a",
        target=CodeBlastRadiusTarget(kind="module", value="math_utils"),
    )
    report_payload = report.to_dict()
    impacted_paths = {
        str(item["relative_path"])
        for item in report_payload["impacted_files"]  # type: ignore[index]
    }
    assert {"app.py", "math_utils.py"}.issubset(impacted_paths)
    assert str(report_payload["report_hash"]).startswith("sha256:")
    assert "does not claim runtime behavior" in report.to_markdown()


@pytest.mark.asyncio
async def test_code_aware_persist_result_writes_graph_and_searchable_content(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("def run() -> int:\n    return 1\n", encoding="utf-8")
    ingestor = code_aware.CodeAwareIngestor(_config(tmp_path))
    result = ingestor.ingest_local(
        code_aware.CodeAwareIngestionRequest(
            source_path=repo, tenant_id="tenant-a", source_root_id="repo-a"
        )
    )
    persisted_records: dict[str, Any] = {}
    canonical_calls: list[dict[str, Any]] = []

    class Store:
        async def persist(self, records: Any) -> None:
            persisted_records["records"] = records

    class CanonicalService:
        def __init__(self, **kwargs: Any) -> None:
            canonical_calls.append({"init": kwargs})

        async def ingest_text(self, text: str, **kwargs: Any) -> Any:
            canonical_calls.append({"text": text, **kwargs})
            return SimpleNamespace(
                success=True,
                metadata={"document_id": "doc-code-app"},
                stats=SimpleNamespace(
                    documents_processed=1, parent_chunks=1, child_chunks=1, chunks_stored=1
                ),
            )

        async def close(self) -> None:
            canonical_calls.append({"closed": True})

    persisted = await ingestor.persist_result(
        result,
        pool=object(),
        tenant_id="tenant-a",
        collection="code",
        source_root_id="repo-a",
        subject_id="alice",
        job_id="job-1",
        graph_store=Store(),
        canonical_service_factory=CanonicalService,
    )

    assert persisted.graph_persisted is True
    assert persisted.documents_processed == 1
    assert persisted.documents[0]["source_uri"] == "code-archive://repo-a/app.py"
    assert persisted_records["records"].files[0].tenant_id == "tenant-a"
    ingest_call = next(call for call in canonical_calls if "source_uri" in call)
    assert ingest_call["tenant_id"] == "tenant-a"
    assert ingest_call["collection"] == "code"
    assert ingest_call["source_metadata"]["relative_path"] == "app.py"
    assert canonical_calls[-1] == {"closed": True}


def test_code_aware_cli_and_config_gate_fail_closed(capsys: pytest.CaptureFixture[str]) -> None:
    disabled = RAGConfig(rag_code_ingestion_enabled=False, rag_code_ingestion_mode="disabled")
    wrong_mode = RAGConfig(rag_code_ingestion_enabled=True, rag_code_ingestion_mode="disabled")
    enabled = RAGConfig(rag_code_ingestion_enabled=True, rag_code_ingestion_mode="code")

    assert code_aware.is_code_aware_enabled(disabled) is False
    assert code_aware.is_code_aware_enabled(wrong_mode) is False
    assert code_aware.is_code_aware_enabled(enabled) is True
    with pytest.raises(ValueError, match="RAG_CODE_INGESTION_ENABLED=true"):
        code_aware.require_code_aware_enabled(disabled)
    with pytest.raises(SystemExit) as exc_info:
        cli._refuse_code_aware_unless_enabled(wrong_mode)

    captured = capsys.readouterr()
    assert exc_info.value.code == 2
    assert "RAG_CODE_INGESTION_MODE=code" in captured.err
    cli._refuse_code_aware_unless_enabled(enabled)


@pytest.mark.asyncio
async def test_code_aware_cli_enabled_routes_to_local_ingestor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "math_utils.py").write_text(
        "def add(left: int, right: int) -> int:\n    return left + right\n",
        encoding="utf-8",
    )
    (repo / "app.ts").write_text(
        "export const run = () => 42;\n",
        encoding="utf-8",
    )
    (repo / "util.js").write_text(
        "export function double(value) {\n  return value * 2;\n}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("RAG_CODE_INGESTION_ENABLED", "true")
    monkeypatch.setenv("RAG_CODE_INGESTION_MODE", "code")
    monkeypatch.setenv("RAG_CODE_ALLOWED_ROOTS", str(tmp_path))

    from unittest.mock import AsyncMock

    import asyncpg

    from triple_hybrid_rag.ingestion.code_aware import CodeAwareIngestor
    from triple_hybrid_rag.tenant import TenantScopedPool

    pool = SimpleNamespace(close=AsyncMock())
    monkeypatch.setattr(asyncpg, "create_pool", AsyncMock(return_value=pool))
    persistence_calls = []

    async def persist(self, result, **kwargs):
        persistence_calls.append(kwargs)
        assert len(result.parsed_paths) == 3
        return code_aware.CodeAwarePersistenceResult(documents_processed=3, graph_persisted=True)

    monkeypatch.setattr(CodeAwareIngestor, "persist_result", persist)
    args = cli._build_parser().parse_args(
        ["ingest", str(repo), "--code-aware", "--tenant", "tenant-a", "--collection", "repo-a"]
    )

    await cli._run_ingest(args)

    captured = capsys.readouterr()
    assert captured.err == ""
    assert persistence_calls[0]["tenant_id"] == "tenant-a"
    assert isinstance(persistence_calls[0]["pool"], TenantScopedPool)
    assert persistence_calls[0]["pool"].tenant_id == "tenant-a"
    pool.close.assert_awaited_once()
    assert '"documents_processed":3' in captured.out
    assert "Code-aware ingestion complete" in captured.out
    assert "tenant=tenant-a source_root_id=repo-a" in captured.out
    assert "rag_code_files" in captured.out
    assert '"parsed_paths":["app.ts","math_utils.py","util.js"]' in captured.out
    assert "Ingesting " not in captured.out
    assert "Scanning " not in captured.out


def test_code_aware_capability_lifecycle_is_promoted_with_evidence() -> None:
    capability = CAPABILITY_REGISTRY["code_aware_ingestion"]
    payload = capability_matrix()["code_aware_ingestion"]
    metadata = payload["metadata"]

    assert capability.status == CapabilityStatus.IMPLEMENTED
    assert capability.lifecycle_state == CapabilityLifecycle.IMPLEMENTED_GATED
    assert capability.runtime_selectable is True
    assert metadata["contract_status"] == "implemented_gated_no_infra"
    assert metadata["lifecycle_evidence_source"] == "tests/test_code_ingestion.py"
    assert (
        metadata["graph_namespace"]
        == "rag_code_files,rag_code_modules,rag_code_symbols,rag_code_edges"
    )

    gate_id = capability.eval_gate.gate_id if capability.eval_gate is not None else ""
    blocked = resolve_capability(
        "code_aware_ingestion",
        config=RAGConfig(rag_code_ingestion_enabled=True, rag_code_ingestion_mode="code"),
    )
    enabled = resolve_capability(
        "code_aware_ingestion",
        config=RAGConfig(rag_code_ingestion_enabled=True, rag_code_ingestion_mode="code"),
        eval_gate_status=_passing_gate("code_aware_ingestion", gate_id),
        eval_gate_binding=_gate_binding("code_aware_ingestion"),
    )

    assert blocked.enabled is False
    assert blocked.reason == "eval_gate_not_passing"
    assert enabled.enabled is True
    assert enabled.reason == "enabled"

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType


def _load_parity_framework() -> ModuleType:
    module_path = Path(__file__).resolve().parent / "parity" / "framework.py"
    spec = importlib.util.spec_from_file_location("parity_framework", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


parity_framework = _load_parity_framework()
BehaviorParityTest = parity_framework.BehaviorParityTest
ParityInput = parity_framework.ParityInput
ParityTestRunner = parity_framework.ParityTestRunner
SchemaMigrationTest = parity_framework.SchemaMigrationTest


def test_parity_runner_passes_with_normalized_mapping_order_and_float_noise() -> None:
    runner = ParityTestRunner(
        name="score parity",
        old_impl=lambda payload: {"score": 1.0000001, "payload": payload},
        new_impl=lambda payload: {"payload": payload, "score": 1.0000002},
    )

    result = runner.run([ParityInput(name="case-1", payload={"query": "alpha"})])

    assert result.passed is True
    assert result.cases[0].differences == ()


def test_parity_runner_fails_with_path_qualified_diagnostics() -> None:
    runner = ParityTestRunner(
        name="payload parity",
        old_impl=lambda _payload: {"results": [{"id": "a", "score": 0.9}]},
        new_impl=lambda _payload: {"results": [{"id": "b", "score": 0.7}]},
    )

    result = runner.run([ParityInput(name="case-1", payload="query")])

    assert result.passed is False
    diagnostics = result.diagnostics()
    assert "payload parity" in diagnostics
    assert "$.results[0].id" in diagnostics
    assert "$.results[0].score" in diagnostics


def test_schema_migration_detects_missing_rows_and_fields() -> None:
    before = {
        "rag_documents": [
            {"tenant_id": "default", "id": "doc-1", "title": "Keep"},
            {"tenant_id": "default", "id": "doc-2", "title": "Missing"},
        ]
    }

    def migrate(
        _snapshot: dict[str, list[dict[str, object]]],
    ) -> dict[str, list[dict[str, object]]]:
        return {"rag_documents": [{"tenant_id": "default", "id": "doc-1"}]}

    result = SchemaMigrationTest(
        name="document migration",
        before=before,
        migrate=migrate,
        identity_keys={"rag_documents": ("tenant_id", "id")},
    ).run()

    assert result.passed is False
    diagnostics = result.diagnostics()
    assert "field missing after migration" in diagnostics
    assert "row missing after migration" in diagnostics
    assert "doc-2" in diagnostics


def test_schema_migration_allows_explicitly_changed_fields() -> None:
    before = {"rag_documents": [{"tenant_id": "default", "id": "doc-1", "status": "pending"}]}

    def migrate(snapshot: dict[str, list[dict[str, object]]]) -> dict[str, list[dict[str, object]]]:
        snapshot["rag_documents"][0]["status"] = "migrated"
        return snapshot

    result = SchemaMigrationTest(
        name="status migration",
        before=before,
        migrate=migrate,
        identity_keys={"rag_documents": ("tenant_id", "id")},
        allowed_changed_fields={"rag_documents": ("status",)},
    ).run()

    assert result.passed is True


def test_behavior_parity_detects_retrieval_id_score_and_payload_regressions() -> None:
    old_results = [
        {"id": "chunk-1", "score": 0.99, "channel": "semantic", "metadata": {"page": 1}},
        {"id": "chunk-2", "score": 0.75, "channel": "graph", "metadata": {"page": 2}},
    ]
    new_results = [
        {"id": "chunk-1", "score": 0.80, "channel": "semantic", "metadata": {"page": 1}},
        {"id": "chunk-3", "score": 0.75, "channel": "graph", "metadata": {"page": 99}},
    ]
    parity = BehaviorParityTest(
        name="retrieval payload parity",
        old_impl=lambda _payload: {"results": old_results},
        new_impl=lambda _payload: {"results": new_results},
    )

    result = parity.run([ParityInput(name="query", payload={"query": "policy"})])

    diagnostics = result.diagnostics()

    assert result.passed is False
    assert "$.results[0].score" in diagnostics
    assert "$.results[1].id" in diagnostics
    assert "$.results[1].metadata.page" in diagnostics

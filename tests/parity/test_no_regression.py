from __future__ import annotations

from .framework import BehaviorParityTest, ParityInput, ParityTestRunner, SchemaMigrationTest


def test_no_regression_detects_matching_implementation_outputs() -> None:
    def old_impl(payload: object) -> dict[str, object]:
        assert isinstance(payload, dict)
        return {"answer": str(payload["query"]).upper(), "score": 0.9000001}

    def new_impl(payload: object) -> dict[str, object]:
        assert isinstance(payload, dict)
        return {"score": 0.9000002, "answer": str(payload["query"]).upper()}

    parity = ParityTestRunner(
        name="deterministic retrieval behavior",
        old_impl=old_impl,
        new_impl=new_impl,
    )

    result = parity.run([ParityInput(name="query-alpha", payload={"query": "alpha"})])

    assert result.passed is True
    assert "1 parity case(s) passed" in result.diagnostics()


def test_no_regression_detects_retrieval_order_regression() -> None:
    def old_retrieve(_payload: object) -> list[dict[str, object]]:
        return [
            {"id": "chunk-a", "score": 0.91, "channel": "lexical"},
            {"id": "chunk-b", "score": 0.82, "channel": "semantic"},
        ]

    def new_retrieve(_payload: object) -> list[dict[str, object]]:
        return [
            {"id": "chunk-b", "score": 0.82, "channel": "semantic"},
            {"id": "chunk-a", "score": 0.91, "channel": "lexical"},
        ]

    parity = BehaviorParityTest(
        name="retrieval ordering parity",
        old_impl=old_retrieve,
        new_impl=new_retrieve,
    )

    result = parity.run([ParityInput(name="refund-query", payload={"query": "refund"})])

    assert result.passed is False
    assert "$.results[0].id" in result.diagnostics()
    assert "chunk-a" in result.diagnostics()


def test_schema_migration_preserves_rows_and_existing_fields() -> None:
    before = {
        "rag_documents": [
            {"tenant_id": "default", "id": "doc-1", "title": "Policy", "version": 1}
        ]
    }

    def migrate(snapshot: dict[str, list[dict[str, object]]]) -> dict[str, list[dict[str, object]]]:
        for row in snapshot["rag_documents"]:
            row["source_id"] = f"source://{row['id']}"
        return snapshot

    migration = SchemaMigrationTest(
        name="document identity migration",
        before=before,
        migrate=migrate,
        identity_keys={"rag_documents": ("tenant_id", "id")},
    )

    result = migration.run()

    assert result.passed is True
    assert result.after["rag_documents"][0]["source_id"] == "source://doc-1"


def test_schema_migration_detects_changed_existing_fields() -> None:
    before = {"rag_chunks": [{"tenant_id": "default", "id": "chunk-1", "text": "original"}]}

    def migrate(snapshot: dict[str, list[dict[str, object]]]) -> dict[str, list[dict[str, object]]]:
        snapshot["rag_chunks"][0]["text"] = "changed"
        return snapshot

    migration = SchemaMigrationTest(
        name="chunk migration",
        before=before,
        migrate=migrate,
        identity_keys={"rag_chunks": ("tenant_id", "id")},
    )

    result = migration.run()

    assert result.passed is False
    assert "$.rag_chunks[tenant_id='default'|id='chunk-1'].text" in result.diagnostics()
    assert "migration integrity regression detected" in result.diagnostics()

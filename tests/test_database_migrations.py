import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import cast

import pytest

from triple_hybrid_rag import cli
from triple_hybrid_rag.contracts import ChunkFamily

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "database" / "schema.sql"
CREATED_AT = datetime(2026, 4, 28, 18, 30, 0)


def _load_provenance_module() -> ModuleType:
    module_path = (
        Path(__file__).resolve().parents[1] / "src" / "triple_hybrid_rag" / "provenance.py"
    )
    spec = importlib.util.spec_from_file_location("triple_hybrid_rag.provenance", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


provenance = _load_provenance_module()
migrate_legacy_rag_records = provenance.migrate_legacy_rag_records


def test_existing_rag_tables_migrate_to_provenance_schema() -> None:
    schema = SCHEMA_PATH.read_text(encoding="utf-8")
    migrated = migrate_legacy_rag_records(
        documents=[
            {
                "id": "doc-1",
                "tenant_id": "tenant-a",
                "hash_sha256": "sha256:legacy",
                "file_name": "policy.pdf",
                "file_path": "file:///legacy/policy.pdf",
                "mime_type": "application/pdf",
                "ingestion_status": "completed",
                "metadata": {
                    "language": "en",
                    "version": "legacy-v1",
                    "access_policy_id": "policy-a",
                },
                "created_at": CREATED_AT,
            }
        ],
        parent_chunks=[
            {
                "id": "parent-1",
                "document_id": "doc-1",
                "tenant_id": "tenant-a",
                "text": "Refund policy parent context.",
                "token_count": 4,
                "page_start": 2,
                "page_end": 3,
                "section_heading": "Refunds",
                "metadata": {"legacy": "parent"},
                "created_at": CREATED_AT,
            }
        ],
        child_chunks=[
            {
                "id": "chunk-1",
                "parent_id": "parent-1",
                "document_id": "doc-1",
                "tenant_id": "tenant-a",
                "text": "Refunds require receipts.",
                "token_count": 3,
                "start_char_offset": 15,
                "end_char_offset": 41,
                "page": 3,
                "modality": "text",
                "content_hash": "hash-child-1",
                "embedding_1024": "[0.1,0.2]",
                "image_embedding_1024": "[0.3,0.4]",
                "metadata": {
                    "embedding_model": "legacy-text-model",
                    "image_embedding_model": "legacy-image-model",
                },
                "created_at": CREATED_AT,
            }
        ],
    )

    receipt = migrated.document_receipts[0]
    page = migrated.page_artifacts[0]
    parent = next(chunk for chunk in migrated.chunk_artifacts if chunk.family == ChunkFamily.PARENT)
    child = next(chunk for chunk in migrated.chunk_artifacts if chunk.family == ChunkFamily.CHILD)

    assert "CREATE TABLE IF NOT EXISTS rag_documents" in schema
    assert "CREATE TABLE IF NOT EXISTS rag_evidence_links" in schema
    assert "CREATE TABLE IF NOT EXISTS rag_candidate_facts" in schema
    assert "CREATE TABLE IF NOT EXISTS rag_claims" in schema
    assert "CREATE TABLE IF NOT EXISTS rag_claim_links" in schema
    assert "CREATE TABLE IF NOT EXISTS rag_claim_chains" in schema
    assert "CREATE TABLE IF NOT EXISTS rag_query_traces" in schema
    assert "CREATE TABLE IF NOT EXISTS rag_answer_citations" in schema
    assert "CREATE TABLE IF NOT EXISTS rag_audit_events" in schema
    assert "CREATE TABLE IF NOT EXISTS rag_document_receipts" in schema
    assert "CREATE TABLE IF NOT EXISTS rag_page_artifacts" in schema
    assert "CREATE TABLE IF NOT EXISTS rag_chunk_artifacts" in schema
    assert "CREATE TABLE IF NOT EXISTS rag_embedding_artifacts" in schema
    assert "CREATE TABLE IF NOT EXISTS rag_provider_readiness_snapshots" in schema
    assert "CREATE TABLE IF NOT EXISTS rag_eval_runs" in schema
    assert "CREATE TABLE IF NOT EXISTS rag_eval_gates" in schema
    assert "CREATE OR REPLACE FUNCTION rag_migrate_existing_to_provenance" not in schema
    assert "CREATE OR REPLACE FUNCTION rag_assert_embedding_dimensions" not in schema
    assert "DROP TABLE rag_documents" not in schema
    assert "DROP TABLE rag_parent_chunks" not in schema
    assert "DROP TABLE rag_child_chunks" not in schema
    assert "embedding_1024 VECTOR(1024)" in schema
    assert "image_embedding_1024 VECTOR(1024)" in schema

    assert receipt.document_id == "doc-1"
    assert receipt.tenant_id == "tenant-a"
    assert receipt.source_uri == "file:///legacy/policy.pdf"
    assert receipt.checksum == "sha256:legacy"
    assert receipt.language == "en"
    assert receipt.version == "legacy-v1"
    assert receipt.access_policy_id == "policy-a"
    assert page.document_id == "doc-1"
    assert page.page_number == 3
    assert parent.chunk_id == "parent-1"
    assert parent.page_range.page_start == 2
    assert parent.page_range.page_end == 3
    assert child.chunk_id == "chunk-1"
    assert child.parent_chunk_id == "parent-1"
    assert child.span_offsets.page_start == 3
    assert child.span_offsets.char_start == 15
    assert child.span_offsets.char_end == 41
    assert {embedding.model_id for embedding in migrated.embedding_artifacts} == {
        "legacy-text-model",
        "legacy-image-model",
    }
    assert {embedding.dimensions for embedding in migrated.embedding_artifacts} == {1024}
    assert all(embedding.chunk_id == "chunk-1" for embedding in migrated.embedding_artifacts)
    assert all(embedding.vector_ref for embedding in migrated.embedding_artifacts)


def test_schema_defers_materialized_provenance_helpers_to_future_migrations() -> None:
    schema = SCHEMA_PATH.read_text(encoding="utf-8")

    assert "CREATE OR REPLACE VIEW rag_provenance_document_receipts" not in schema
    assert "CREATE OR REPLACE FUNCTION rag_migrate_existing_to_provenance" not in schema
    assert "document_receipts_inserted INT" not in schema
    assert "embedding_artifacts_inserted INT" not in schema


def test_migration_docs_use_versioned_filename_convention() -> None:
    docs = (Path(__file__).resolve().parents[1] / "docs" / "DATABASE_MIGRATIONS.md").read_text(
        encoding="utf-8"
    )

    assert "V{NNN}__{description}.sql" in docs
    assert "sequential, deterministic filenames" in docs


def test_schema_provisions_dashboard_durable_state_tables() -> None:
    schema = SCHEMA_PATH.read_text(encoding="utf-8")

    assert "CREATE TABLE IF NOT EXISTS rag_provider_readiness_snapshots" in schema
    assert "CREATE TABLE IF NOT EXISTS rag_eval_runs" in schema
    assert "CREATE TABLE IF NOT EXISTS rag_eval_gates" in schema
    assert "rag_provider_readiness_latest_idx" in schema
    assert "rag_eval_runs_tenant_suite_idx" in schema
    assert "UNIQUE(tenant_id,name)" in schema
    assert "CREATE TABLE IF NOT EXISTS runtime_config_overrides" not in schema
    assert "CREATE TABLE IF NOT EXISTS config_audit_log" not in schema


def test_schema_defines_claim_level_provenance_tables_and_columns() -> None:
    schema = SCHEMA_PATH.read_text(encoding="utf-8")

    assert "CREATE TABLE IF NOT EXISTS rag_claims" in schema
    assert "CREATE TABLE IF NOT EXISTS rag_claim_links" in schema
    for column in [
        "id UUID PRIMARY KEY DEFAULT uuid_generate_v4()",
        "tenant_id TEXT NOT NULL",
        "claim_text TEXT",
        "status TEXT DEFAULT 'pending'",
        "confidence FLOAT",
        "subject TEXT",
        "predicate TEXT",
        "object_value TEXT",
        "canonical_subject TEXT",
        "canonical_predicate TEXT",
        "canonical_object TEXT",
        "lifecycle_status TEXT DEFAULT 'active'",
        "created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP NOT NULL",
        "updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP NOT NULL",
    ]:
        assert column in schema
    for column in [
        "claim_id UUID REFERENCES rag_claims(id) ON DELETE CASCADE",
        "evidence_id UUID REFERENCES rag_evidence_links(id) ON DELETE CASCADE",
        "candidate_fact_id UUID",
    ]:
        assert column in schema


def test_schema_defines_claim_level_provenance_indexes() -> None:
    schema = SCHEMA_PATH.read_text(encoding="utf-8")

    assert "rag_claims_status_idx" in schema
    assert "ON rag_claims (tenant_id, status)" in schema
    assert "rag_claims_lifecycle_idx" in schema
    assert "ON rag_claims (tenant_id, lifecycle_status)" in schema
    assert "rag_claim_links_claim_idx" in schema
    assert "ON rag_claim_links (claim_id)" in schema
    assert "rag_claim_links_evidence_idx" in schema
    assert "ON rag_claim_links (evidence_id)" in schema


def test_claim_chain_schema_exists() -> None:
    schema = SCHEMA_PATH.read_text(encoding="utf-8")

    assert "CREATE TABLE IF NOT EXISTS rag_claim_chains" in schema
    for column in [
        "id UUID PRIMARY KEY DEFAULT uuid_generate_v4()",
        "tenant_id TEXT NOT NULL",
        "claim_id UUID REFERENCES rag_claims(id) ON DELETE CASCADE",
        "related_claim_id UUID",
        "link_type TEXT",
        "confidence FLOAT",
        "created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP NOT NULL",
    ]:
        assert column in schema
    for value in [
        "rag_claim_chains_claim_idx",
        "ON rag_claim_chains (claim_id)",
        "rag_claim_chains_related_idx",
        "ON rag_claim_chains (related_claim_id)",
    ]:
        assert value in schema


def test_db_migrate_check_requires_explicit_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["thr", "db-migrate"])

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 2


def test_db_migrate_check_passes_for_clean_schema(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["thr", "db-migrate", "--check", "--json"])

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    payload = cast(dict[str, object], json.loads(capsys.readouterr().out))
    summary = cast(dict[str, object], payload["summary"])
    metadata = cast(dict[str, object], payload["metadata"])
    finding_count = cast(int, summary["finding_count"])
    assert exc_info.value.code == 0
    assert payload["command"] == "db-migrate"
    assert payload["status"] == "pass"
    assert summary["passed"] is True
    assert finding_count == 0
    assert metadata["read_only"] is True
    assert metadata["check_scope"] == "migration_baseline"


def test_db_migrate_check_reports_missing_table_drift(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    schema_text = SCHEMA_PATH.read_text(encoding="utf-8")
    drifted_schema = schema_text.replace(
        "CREATE TABLE IF NOT EXISTS rag_claim_chains (",
        "-- drift injected for test coverage",
        1,
    )
    schema_path = tmp_path / "schema.sql"
    _ = schema_path.write_text(drifted_schema, encoding="utf-8")
    monkeypatch.setattr(cli, "MIGRATION_BASELINE_SCHEMA_PATH", schema_path)
    monkeypatch.setattr(sys, "argv", ["thr", "db-migrate", "--check", "--json"])

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    payload = cast(dict[str, object], json.loads(capsys.readouterr().out))
    summary = cast(dict[str, object], payload["summary"])
    findings = cast(list[dict[str, object]], payload["findings"])
    finding_count = cast(int, summary["finding_count"])
    assert exc_info.value.code == 1
    assert payload["status"] == "fail"
    assert summary["passed"] is False
    assert finding_count >= 1
    assert any(
        finding["code"] == "DB_MIGRATE_SCHEMA_DRIFT"
        and finding["resource_id"] == "rag_claim_chains"
        for finding in findings
    )


def test_schema_timestamp_defaults_are_current_timestamptz_final_state() -> None:
    schema = SCHEMA_PATH.read_text(encoding="utf-8")

    assert "TIMEZONE('utc', NOW())" not in schema
    assert "NEW.updated_at = CURRENT_TIMESTAMP;" in schema
    assert "V016__timestamp_defaults_use_timestamptz.sql" in schema
    assert schema.count("TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP NOT NULL") == 19
    assert "rag_document_receipts" in schema
    assert "created_at TIMESTAMP NOT NULL DEFAULT now()" in schema


def test_fresh_schema_records_exact_migration_history() -> None:
    from triple_hybrid_rag.migrations import (
        baseline_history_sql,
        database_resources,
        discover_migrations,
    )

    schema = database_resources().joinpath("schema.sql").read_text()
    assert schema.endswith(baseline_history_sql(discover_migrations()))

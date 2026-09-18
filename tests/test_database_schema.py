import re
from pathlib import Path

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "database" / "schema.sql"

BASELINE_TABLES = {
    "rag_documents",
    "rag_parent_chunks",
    "rag_child_chunks",
    "rag_entities",
    "rag_relations",
    "rag_entity_mentions",
    "rag_llm_provider_profiles",
    "rag_evidence_links",
    "rag_candidate_facts",
    "rag_claims",
    "rag_claim_chains",
    "rag_claim_links",
    "rag_answer_citations",
    "rag_audit_events",
    "rag_query_traces",
    "rag_users",
    "rag_tenants",
    "rag_user_tenant_memberships",
    "rag_session_state",
}

TENANT_SCOPED_TABLES = {
    "rag_documents",
    "rag_parent_chunks",
    "rag_child_chunks",
    "rag_entities",
    "rag_relations",
    "rag_entity_mentions",
    "rag_llm_provider_profiles",
    "rag_evidence_links",
    "rag_candidate_facts",
    "rag_claims",
    "rag_claim_chains",
    "rag_claim_links",
    "rag_answer_citations",
    "rag_audit_events",
    "rag_query_traces",
    "rag_user_tenant_memberships",
    "rag_session_state",
}

DURABLE_STATE_TABLES = {
    "rag_eval_runs",
    "rag_eval_gates",
    "rag_workflow_jobs",
    "rag_provider_readiness_snapshots",
    "rag_runtime_config_overrides",
    "rag_document_receipts",
    "rag_page_artifacts",
    "rag_chunk_artifacts",
    "rag_embedding_artifacts",
    "rag_chunk_occurrences",
    "rag_temporal_memory",
    "rag_ontology_suggestions",
    "rag_dashboard_feedback",
}


def _schema() -> str:
    return SCHEMA_PATH.read_text(encoding="utf-8")


def test_beta_schema_contains_current_baseline_tables() -> None:
    schema = _schema()

    for table_name in sorted(BASELINE_TABLES):
        assert f"CREATE TABLE IF NOT EXISTS {table_name}" in schema


def test_beta_schema_preserves_tenant_scoping_columns() -> None:
    schema = _schema()

    for table_name in sorted(TENANT_SCOPED_TABLES):
        assert "tenant_id TEXT" in _table_definition(schema, table_name), table_name


def test_schema_baseline_is_additive_and_non_destructive() -> None:
    schema = _schema()

    assert "CREATE TABLE IF NOT EXISTS" in schema
    assert "CREATE INDEX IF NOT EXISTS" in schema
    assert "DROP TABLE" not in schema.upper()
    assert "DROP COLUMN" not in schema.upper()
    assert not re.search(r"^\s*TRUNCATE\b", schema, flags=re.IGNORECASE | re.MULTILINE)


def test_beta_schema_exposes_consumed_baseline_columns() -> None:
    schema = _schema()

    required_columns = {
        "rag_documents": [
            "id UUID PRIMARY KEY DEFAULT uuid_generate_v4()",
            "tenant_id TEXT NOT NULL",
            "hash_sha256 TEXT NOT NULL",
            "collection TEXT DEFAULT 'general'",
            "ingestion_status TEXT DEFAULT 'pending'",
            "metadata JSONB DEFAULT '{}'::JSONB",
        ],
        "rag_child_chunks": [
            "parent_id UUID NOT NULL REFERENCES rag_parent_chunks(id) ON DELETE CASCADE",
            "document_id UUID NOT NULL REFERENCES rag_documents(id) ON DELETE CASCADE",
            "content_hash TEXT NOT NULL",
            "embedding_1024 VECTOR(1024)",
            "image_embedding_1024 VECTOR(1024)",
        ],
        "rag_candidate_facts": [
            "fact_id UUID NOT NULL",
            "PRIMARY KEY (tenant_id, fact_id)",
            "status TEXT DEFAULT 'candidate_pending'",
            "reviewed_by TEXT",
            "deleted_at TIMESTAMPTZ",
        ],
        "rag_query_traces": [
            "trace_id TEXT NOT NULL",
            "query_text TEXT NOT NULL",
            "results_json JSONB DEFAULT '{}'::JSONB",
            "provider_metadata JSONB DEFAULT '{}'::JSONB",
        ],
        "rag_session_state": [
            "session_id TEXT NOT NULL",
            "subject_id TEXT NOT NULL",
            "state JSONB DEFAULT '{}'::JSONB",
            "PRIMARY KEY (session_id, tenant_id)",
        ],
    }

    for table_name, columns in required_columns.items():
        table_definition = _table_definition(schema, table_name)
        for column in columns:
            assert column in table_definition, table_name


def test_current_baseline_includes_durable_runtime_contracts() -> None:
    schema = _schema()

    for table_name in sorted(DURABLE_STATE_TABLES):
        assert f"CREATE TABLE IF NOT EXISTS {table_name}" in schema


def _table_definition(schema: str, table_name: str) -> str:
    start_token = f"CREATE TABLE IF NOT EXISTS {table_name} ("
    start = schema.find(start_token)
    assert start >= 0, table_name
    end = schema.find("\n);", start)
    assert end >= 0, table_name
    return schema[start : end + len("\n);")]

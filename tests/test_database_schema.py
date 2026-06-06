import re
from pathlib import Path

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "database" / "schema.sql"

ADVANCED_TABLE_GROUPS = {
    "eval gates": ["rag_eval_runs", "rag_eval_gates"],
    "audit events": ["rag_audit_events"],
    "checkpoint state": ["rag_checkpoint_state"],
    "memory records": ["rag_memory_records"],
    "vault metadata": ["rag_vault_metadata"],
    "candidate facts": ["rag_candidate_facts"],
    "claim links": ["rag_claims", "rag_claim_links", "rag_claim_chains"],
    "workflow jobs": ["rag_workflow_jobs"],
    "feeds": ["rag_feed_sources", "rag_feed_items"],
    "sessions": ["rag_session_state"],
    "rate limits": ["rag_rate_limit_buckets"],
}

TENANT_OWNED_ADVANCED_TABLES = sorted(
    {
        table_name
        for table_names in ADVANCED_TABLE_GROUPS.values()
        for table_name in table_names
    }
    | {"rag_provider_readiness_snapshots", "runtime_config_overrides", "config_audit_log"}
)


def _schema() -> str:
    return SCHEMA_PATH.read_text(encoding="utf-8")


def test_schema_contains_all_advanced_feature_table_groups() -> None:
    schema = _schema()

    for group_name, table_names in ADVANCED_TABLE_GROUPS.items():
        for table_name in table_names:
            assert f"CREATE TABLE IF NOT EXISTS {table_name}" in schema, group_name


def test_advanced_feature_tables_are_tenant_scoped_and_rls_protected() -> None:
    schema = _schema()

    for table_name in TENANT_OWNED_ADVANCED_TABLES:
        assert _table_definition(schema, table_name).count("tenant_id TEXT NOT NULL") == 1
        assert f"ALTER TABLE {table_name} ENABLE ROW LEVEL SECURITY;" in schema
        assert f"ALTER TABLE {table_name} FORCE ROW LEVEL SECURITY;" in schema
        assert f"CREATE POLICY {table_name}_tenant_isolation ON {table_name}" in schema
        assert "USING (rag_tenant_matches_current(tenant_id))" in schema
        assert "WITH CHECK (rag_tenant_matches_current(tenant_id))" in schema


def test_schema_reconciliation_is_additive_and_documents_migration_strategy() -> None:
    schema = _schema()

    assert "ADVANCED FEATURE SCHEMA RECONCILIATION" in schema
    assert "Migration strategy:" in schema
    assert "CREATE TABLE IF NOT EXISTS" in schema
    assert "ADD COLUMN IF NOT EXISTS" in schema
    assert "CREATE INDEX IF NOT EXISTS" in schema
    assert "DROP TABLE" not in schema.upper()
    assert "DROP COLUMN" not in schema.upper()
    assert not re.search(r"^\s*TRUNCATE\b", schema, flags=re.IGNORECASE | re.MULTILINE)


def test_advanced_feature_schema_exposes_consumed_columns() -> None:
    schema = _schema()

    required_columns = {
        "rag_eval_gates": ["required_for TEXT[]", "latest_run_id TEXT", "metrics JSONB"],
        "rag_eval_runs": ["suite TEXT NOT NULL", "started_at TIMESTAMPTZ", "completed_at TIMESTAMPTZ"],
        "rag_candidate_facts": ["reviewed_by TEXT", "deleted_at TIMESTAMPTZ"],
        "rag_claim_links": ["link_type TEXT NOT NULL DEFAULT 'supports'", "weight REAL"],
        "rag_workflow_jobs": ["active_step TEXT", "completed_steps JSONB", "attempts JSONB"],
        "rag_feed_items": ["document_id UUID REFERENCES rag_documents(id) ON DELETE SET NULL"],
        "rag_rate_limit_buckets": ["window_seconds INT NOT NULL", "used_count INT NOT NULL"],
        "runtime_config_overrides": [
            "id TEXT PRIMARY KEY",
            "config_key TEXT NOT NULL",
            "config_value JSONB NOT NULL",
            "set_by TEXT NOT NULL",
            "set_at TIMESTAMPTZ",
            "expires_at TIMESTAMPTZ",
            "previous_value JSONB",
        ],
        "config_audit_log": [
            "old_value JSONB",
            "new_value JSONB",
            "actor TEXT NOT NULL",
            "set_at TIMESTAMPTZ",
        ],
    }
    for table_name, columns in required_columns.items():
        table_definition = _table_definition(schema, table_name)
        for column in columns:
            assert column in table_definition, table_name


def _table_definition(schema: str, table_name: str) -> str:
    start_token = f"CREATE TABLE IF NOT EXISTS {table_name} ("
    start = schema.find(start_token)
    assert start >= 0, table_name
    end = schema.find("\n);", start)
    assert end >= 0, table_name
    return schema[start : end + len("\n);")]

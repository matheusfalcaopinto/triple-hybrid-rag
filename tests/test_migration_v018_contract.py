from __future__ import annotations

import hashlib
from pathlib import Path

from triple_hybrid_rag.migrations import discover_migrations

ROOT = Path(__file__).resolve().parents[1]
V018 = ROOT / "database" / "migrations" / "V018__entity_mention_occurrences.sql"
SCHEMA = ROOT / "database" / "schema.sql"


def test_v018_backfills_only_unambiguous_mentions_and_keeps_legacy_nulls() -> None:
    sql = V018.read_text(encoding="utf-8")

    assert "WHERE m.occurrence_id IS NULL" in sql
    assert "GROUP BY m.id HAVING count(*)=1" in sql
    assert "UPDATE rag_entity_mentions m SET occurrence_id=p.occurrence_id" in sql


def test_v018_enforces_tenant_scoped_occurrence_identity_for_new_mentions() -> None:
    sql = " ".join(V018.read_text(encoding="utf-8").split())

    assert "FOREIGN KEY(tenant_id,occurrence_id,document_id,parent_chunk_id,child_chunk_id)" in sql
    assert "REFERENCES rag_chunk_occurrences(tenant_id,id,document_id,parent_id,chunk_id)" in sql
    assert "CHECK(occurrence_id IS NULL OR" in sql
    assert "document_id IS NOT NULL" in sql
    assert "parent_chunk_id IS NOT NULL" in sql
    assert "child_chunk_id IS NOT NULL" in sql
    assert "ALTER TABLE rag_entity_mentions ENABLE ROW LEVEL SECURITY" in sql
    assert "ALTER TABLE rag_entity_mentions FORCE ROW LEVEL SECURITY" in sql


def test_schema_records_current_v018_checksum_in_fresh_baseline_history() -> None:
    v018 = next(migration for migration in discover_migrations() if migration.version == 18)
    schema = SCHEMA.read_text(encoding="utf-8")
    assert v018.name == "V018__entity_mention_occurrences.sql"
    assert v018.checksum == hashlib.sha256(V018.read_bytes()).hexdigest()
    assert f"(18, '{v018.name}', '{v018.checksum}')" in schema

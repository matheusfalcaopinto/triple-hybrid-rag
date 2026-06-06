from __future__ import annotations

import importlib.util
import sys
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "database" / "schema.sql"
VALID_2020 = datetime(2020, 1, 1, 0, 0, 0)
LEARNED_2024 = datetime(2024, 6, 1, 12, 0, 0)
LEARNED_2026 = datetime(2026, 5, 15, 12, 0, 0)


def _load_graph_schema_module() -> ModuleType:
    module_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "triple_hybrid_rag"
        / "graph"
        / "schema.py"
    )
    spec = importlib.util.spec_from_file_location(
        "triple_hybrid_rag.graph.schema", module_path
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


graph_schema = _load_graph_schema_module()
BitemporalFact = cast(Any, graph_schema).BitemporalFact
BitemporalQuery = cast(Any, graph_schema).BitemporalQuery
InMemoryBitemporalFactIndex = cast(Any, graph_schema).InMemoryBitemporalFactIndex
bitemporal_fact_from_extraction = cast(Any, graph_schema).bitemporal_fact_from_extraction
bitemporal_fact_from_promotion = cast(Any, graph_schema).bitemporal_fact_from_promotion
stable_bitemporal_fact_id = cast(Any, graph_schema).stable_bitemporal_fact_id


def test_valid_time_and_learned_time_are_distinct_for_knowledge_queries() -> None:
    historical_late_discovery = _fact(
        "fact-late",
        object_value="Project Atlas",
        t_valid=VALID_2020,
        t_learned=LEARNED_2026,
    )
    known_early = _fact(
        "fact-early",
        object_value="Project Borealis",
        t_valid=VALID_2020,
        t_learned=LEARNED_2024,
    )
    index = InMemoryBitemporalFactIndex([historical_late_discovery, known_early])

    known_in_2024 = index.query_known(
        BitemporalQuery(
            tenant_id="tenant-a",
            topic="Acme",
            learned_as_of=datetime(2024, 12, 31, 23, 59, 59),
        )
    )

    assert [fact.fact_id for fact in known_in_2024] == ["fact-early"]
    assert historical_late_discovery.valid_at(datetime(2024, 1, 1)) is True
    assert historical_late_discovery.learned_by(datetime(2024, 1, 1)) is False


def test_temporal_query_can_ask_about_historical_validity_with_later_knowledge() -> None:
    fact = _fact(
        "fact-historical",
        object_value="Project Atlas",
        t_valid=VALID_2020,
        t_learned=LEARNED_2026,
    )
    index = InMemoryBitemporalFactIndex([fact])

    result = index.query_known(
        BitemporalQuery(
            tenant_id="tenant-a",
            topic="atlas",
            valid_at=datetime(2021, 1, 1),
            learned_as_of=datetime(2026, 6, 1),
        )
    )

    assert result == (fact,)


def test_temporal_query_filters_tenant_topic_status_and_valid_until() -> None:
    active = _fact("active", object_value="Project Atlas")
    expired = _fact(
        "expired",
        object_value="Project Atlas",
        valid_until=datetime(2022, 1, 1),
    )
    deleted = _fact("deleted", object_value="Project Atlas", status="deleted")
    other_tenant = _fact("other-tenant", tenant_id="tenant-b", object_value="Project Atlas")
    other_topic = _fact("other-topic", object_value="Project Borealis")
    index = InMemoryBitemporalFactIndex([active, expired, deleted, other_tenant, other_topic])

    result = index.query_known(
        BitemporalQuery(
            tenant_id="tenant-a",
            topic="Atlas",
            valid_at=datetime(2024, 1, 1),
            learned_as_of=LEARNED_2026,
        )
    )

    assert result == (active,)


def test_extracted_fact_like_records_populate_both_timestamps_and_metadata() -> None:
    fact = bitemporal_fact_from_extraction(
        tenant_id="tenant-a",
        subject="Acme Corp",
        predicate="RELATED_TO",
        object_value="Project Atlas",
        confidence=0.82,
        valid_at=VALID_2020,
        learned_at=LEARNED_2026,
        metadata={"extractor_id": "entity-relation-extractor"},
    )

    assert fact.t_valid == VALID_2020
    assert fact.t_learned == LEARNED_2026
    assert fact.metadata["fact_source"] == "entity_relation_extraction"
    assert fact.metadata["t_valid"] == VALID_2020.isoformat()
    assert fact.metadata["t_learned"] == LEARNED_2026.isoformat()
    assert fact.fact_id == stable_bitemporal_fact_id(
        tenant_id="tenant-a",
        subject="Acme Corp",
        predicate="RELATED_TO",
        object_value="Project Atlas",
        t_valid=VALID_2020,
    )


def test_promoted_graph_fact_records_populate_valid_and_learned_times() -> None:
    fact = bitemporal_fact_from_promotion(
        tenant_id="tenant-a",
        relation_id="relation-1",
        subject="acme corp",
        predicate="RELATED_TO",
        object_value="project atlas",
        confidence=0.91,
        valid_from=VALID_2020,
        learned_at=LEARNED_2026,
        metadata={"promotion_policy": "evidence_corroborated_v1"},
    )

    assert fact.fact_id == "relation-1"
    assert fact.t_valid == VALID_2020
    assert fact.t_learned == LEARNED_2026
    assert fact.metadata["fact_source"] == "graph_fact_promotion"
    assert fact.metadata["promotion_policy"] == "evidence_corroborated_v1"
    assert fact.bitemporal_metadata["bitemporal_contract"] == "bitemporal-fact/v1"


def test_fact_validation_rejects_invalid_bitemporal_payloads() -> None:
    with pytest.raises(ValueError, match="confidence"):
        _fact("bad-confidence", confidence=1.1)
    with pytest.raises(ValueError, match="valid_until"):
        _fact("bad-valid-until", valid_until=datetime(2019, 1, 1))


def test_schema_adds_additive_bitemporal_columns_and_indexes_to_fact_tables() -> None:
    schema = SCHEMA_PATH.read_text(encoding="utf-8")

    for table_name in ("rag_relations", "rag_candidate_facts", "rag_claims", "rag_claim_chains"):
        assert f"ALTER TABLE {table_name}" in schema
        assert "ADD COLUMN IF NOT EXISTS t_valid TIMESTAMPTZ" in schema
        assert "ADD COLUMN IF NOT EXISTS t_learned TIMESTAMPTZ" in schema

    assert "CREATE INDEX IF NOT EXISTS rag_relations_bitemporal_idx" in schema
    assert "CREATE INDEX IF NOT EXISTS rag_candidate_facts_bitemporal_idx" in schema
    assert "CREATE INDEX IF NOT EXISTS rag_claims_bitemporal_idx" in schema
    assert "CREATE INDEX IF NOT EXISTS rag_claim_chains_bitemporal_idx" in schema
    assert schema.index("ALTER TABLE rag_relations") < schema.index(
        "CREATE INDEX IF NOT EXISTS rag_relations_bitemporal_idx"
    )


def _fact(
    fact_id: str,
    *,
    tenant_id: str = "tenant-a",
    subject: str = "Acme Corp",
    predicate: str = "RELATED_TO",
    object_value: str = "Project Atlas",
    confidence: float = 0.9,
    t_valid: datetime = VALID_2020,
    t_learned: datetime = LEARNED_2024,
    valid_until: datetime | None = None,
    status: str = "canonical",
) -> Any:
    return BitemporalFact(
        tenant_id=tenant_id,
        fact_id=fact_id,
        subject=subject,
        predicate=predicate,
        object_value=object_value,
        confidence=confidence,
        t_valid=t_valid,
        t_learned=t_learned,
        valid_until=valid_until,
        status=status,
    )

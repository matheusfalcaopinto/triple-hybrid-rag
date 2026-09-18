from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any
from uuid import uuid4

import pytest

from triple_hybrid_rag.contracts import ArtifactKind
from triple_hybrid_rag.graph.backends import (
    GraphBackendError,
    GraphEdge,
    Neo4jGraphStore,
    SQLGraphStoreAdapter,
)
from triple_hybrid_rag.types import TripleProvenance


class _Neo4jClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def execute_query(
        self, query: str, parameters_: dict[str, Any], database_: str
    ) -> tuple[list[dict[str, Any]], None, None]:
        del database_
        self.calls.append((query, dict(parameters_)))
        return [], None, None


class _Connection:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        self.calls.append((sql, args))
        tenant_id, owner_id = args[:2]
        return [
            row
            for row in self.rows
            if row["tenant_id"] == tenant_id and str(row["id"]) == str(owner_id)
        ]


class _Pool:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.connection = _Connection(rows)

    @asynccontextmanager
    async def acquire(self):
        yield self.connection


def _source_provenance() -> TripleProvenance:
    return TripleProvenance(
        source="source://doc-a",
        confidence=0.87,
        extraction_method="unit",
        document_id="doc-a",
        chunk_id="chunk-a",
        occurrence_id="occ-a",
        extractor_id="extractor-a",
        model_id="model-a",
        provider="provider-a",
        evidence_ids=["evidence-a"],
    )


@pytest.mark.asyncio
async def test_neo4j_relation_write_rejects_missing_source_provenance_before_io() -> None:
    client = _Neo4jClient()
    graph = Neo4jGraphStore(client=client)

    with pytest.raises(
        GraphBackendError, match="relation graph writes require provenance metadata"
    ):
        await graph.upsert_relations(
            [
                GraphEdge(
                    edge_id="rel-missing-source",
                    tenant_id="tenant-a",
                    source_id="entity-a",
                    target_id="entity-b",
                    relation_type="SUPPORTS",
                    metadata={},
                )
            ]
        )

    assert client.calls == []


@pytest.mark.asyncio
async def test_neo4j_relation_write_accepts_explicit_source_provenance() -> None:
    client = _Neo4jClient()
    graph = Neo4jGraphStore(client=client)

    edges = await graph.upsert_relations(
        [
            GraphEdge(
                edge_id="rel-source-backed",
                tenant_id="tenant-a",
                source_id="entity-a",
                target_id="entity-b",
                relation_type="SUPPORTS",
                provenance=_source_provenance(),
            )
        ]
    )

    assert edges[0].edge_id == "rel-source-backed"
    assert client.calls
    sent = client.calls[0][1]["edges"][0]
    assert sent["metadata"]["source"] == "source://doc-a"
    assert sent["metadata"]["occurrence_id"] == "occ-a"


@pytest.mark.asyncio
async def test_neo4j_relation_write_rejects_source_only_or_unstructured_evidence() -> None:
    graph = Neo4jGraphStore(client=_Neo4jClient())

    metadata_cases: tuple[dict[str, Any], ...] = (
        {"source": "freeform-source"},
        {"evidence": True},
        {"evidence": {"id": "not-a-supported-list"}},
    )
    for metadata in metadata_cases:
        with pytest.raises(GraphBackendError, match="source handle"):
            await graph.upsert_relations(
                [
                    GraphEdge(
                        edge_id="rel-unsupported-source",
                        tenant_id="tenant-a",
                        source_id="entity-a",
                        target_id="entity-b",
                        relation_type="SUPPORTS",
                        metadata=metadata,
                    )
                ]
            )


@pytest.mark.asyncio
async def test_neo4j_relation_write_rejects_malformed_source_metadata() -> None:
    client = _Neo4jClient()
    graph = Neo4jGraphStore(client=client)

    with pytest.raises(GraphBackendError, match="malformed relation evidence source"):
        await graph.upsert_relations(
            [
                GraphEdge(
                    edge_id="rel-malformed-source",
                    tenant_id="tenant-a",
                    source_id="entity-a",
                    target_id="entity-b",
                    relation_type="SUPPORTS",
                    metadata={"source": {}},
                )
            ]
        )

    assert client.calls == []


@pytest.mark.asyncio
async def test_neo4j_relation_write_rejects_conflicting_explicit_source_ids() -> None:
    client = _Neo4jClient()
    graph = Neo4jGraphStore(client=client)

    with pytest.raises(GraphBackendError, match="conflicting relation provenance document_id"):
        await graph.upsert_relations(
            [
                GraphEdge(
                    edge_id="rel-conflict",
                    tenant_id="tenant-a",
                    source_id="entity-a",
                    target_id="entity-b",
                    relation_type="SUPPORTS",
                    provenance=_source_provenance(),
                    metadata={"document_id": "doc-b"},
                )
            ]
        )

    assert client.calls == []


@pytest.mark.asyncio
async def test_neo4j_relation_write_rejects_malformed_evidence_ids() -> None:
    client = _Neo4jClient()
    graph = Neo4jGraphStore(client=client)

    with pytest.raises(GraphBackendError, match="malformed relation provenance evidence_ids"):
        await graph.upsert_relations(
            [
                GraphEdge(
                    edge_id="rel-malformed-evidence",
                    tenant_id="tenant-a",
                    source_id="entity-a",
                    target_id="entity-b",
                    relation_type="SUPPORTS",
                    metadata={"evidence_ids": [{}]},
                )
            ]
        )

    assert client.calls == []


@pytest.mark.asyncio
async def test_neo4j_relation_write_accepts_document_source_handle() -> None:
    client = _Neo4jClient()
    graph = Neo4jGraphStore(client=client)

    await graph.upsert_relations(
        [
            GraphEdge(
                edge_id="rel-document-backed",
                tenant_id="tenant-a",
                source_id="entity-a",
                target_id="entity-b",
                relation_type="SUPPORTS",
                document_id="doc-a",
                source_parent_id="chunk-a",
            )
        ]
    )

    sent = client.calls[0][1]["edges"][0]
    assert sent["document_id"] == "doc-a"
    assert sent["source_parent_id"] == "chunk-a"
    assert sent["metadata"]["document_id"] == "doc-a"
    assert sent["metadata"]["source_parent_id"] == "chunk-a"
    assert "chunk_id" not in sent["metadata"]


@pytest.mark.asyncio
async def test_neo4j_relation_write_preserves_zero_confidence() -> None:
    client = _Neo4jClient()
    graph = Neo4jGraphStore(client=client)

    edges = await graph.upsert_relations(
        [
            GraphEdge(
                edge_id="rel-zero-confidence",
                tenant_id="tenant-a",
                source_id="entity-a",
                target_id="entity-b",
                relation_type="SUPPORTS",
                confidence=0.0,
                document_id="doc-a",
            )
        ]
    )

    assert client.calls[0][1]["edges"][0]["confidence"] == 0.0
    assert edges[0].confidence == 0.0


@pytest.mark.asyncio
async def test_sql_evidence_for_owner_preserves_zero_confidence() -> None:
    relation_id = uuid4()
    pool = _Pool(
        [
            {
                "id": relation_id,
                "tenant_id": "tenant-a",
                "document_id": "doc-a",
                "confidence": 0.0,
                "metadata": {"chunk_id": "chunk-a"},
                "created_at": datetime(2026, 9, 11, 12, 0, 0),
            }
        ]
    )
    store = SQLGraphStoreAdapter(pool)

    evidence = await store.evidence_for_owner(
        tenant_id="tenant-a",
        owner_type=ArtifactKind.RELATION,
        owner_id=str(relation_id),
    )

    assert evidence[0].weight == 0.0


@pytest.mark.asyncio
async def test_sql_evidence_for_owner_preserves_occurrence_id_from_relation_metadata() -> None:
    relation_id = uuid4()
    pool = _Pool(
        [
            {
                "id": relation_id,
                "tenant_id": "tenant-a",
                "document_id": "doc-a",
                "source_parent_id": "chunk-a",
                "confidence": 0.91,
                "metadata": {
                    "source": "source://doc-a",
                    "document_id": "doc-a",
                    "chunk_id": "chunk-a",
                    "occurrence_id": "occ-a",
                },
                "created_at": datetime(2026, 9, 11, 12, 0, 0),
            }
        ]
    )
    store = SQLGraphStoreAdapter(pool)

    evidence = await store.evidence_for_owner(
        tenant_id="tenant-a",
        owner_type=ArtifactKind.RELATION,
        owner_id=str(relation_id),
    )

    assert evidence[0].document_id == "doc-a"
    assert evidence[0].chunk_id == "chunk-a"
    assert evidence[0].occurrence_id == "occ-a"
    assert evidence[0].metadata["occurrence_id"] == "occ-a"


@pytest.mark.asyncio
async def test_sql_evidence_for_owner_does_not_synthesize_missing_chunk_handle() -> None:
    relation_id = uuid4()
    pool = _Pool(
        [
            {
                "id": relation_id,
                "tenant_id": "tenant-a",
                "document_id": "doc-a",
                "source_parent_id": "parent-a",
                "confidence": 0.91,
                "metadata": {"document_id": "doc-a"},
                "created_at": datetime(2026, 9, 11, 12, 0, 0),
            }
        ]
    )
    store = SQLGraphStoreAdapter(pool)

    evidence = await store.evidence_for_owner(
        tenant_id="tenant-a",
        owner_type=ArtifactKind.RELATION,
        owner_id=str(relation_id),
    )

    assert evidence == []


@pytest.mark.asyncio
async def test_sql_evidence_for_owner_decodes_asyncpg_json_metadata() -> None:
    relation_id = uuid4()
    pool = _Pool(
        [
            {
                "id": relation_id,
                "tenant_id": "tenant-a",
                "document_id": "doc-a",
                "source_parent_id": "parent-a",
                "confidence": 0.91,
                "metadata": '{"chunk_id":"chunk-json","occurrence_id":"occ-json"}',
                "created_at": datetime(2026, 9, 11, 12, 0, 0),
            }
        ]
    )
    store = SQLGraphStoreAdapter(pool)

    evidence = await store.evidence_for_owner(
        tenant_id="tenant-a",
        owner_type=ArtifactKind.RELATION,
        owner_id=str(relation_id),
    )

    assert evidence[0].document_id == "doc-a"
    assert evidence[0].chunk_id == "chunk-json"
    assert evidence[0].occurrence_id == "occ-json"
    assert evidence[0].metadata["chunk_id"] == "chunk-json"


@pytest.mark.asyncio
async def test_sql_evidence_for_owner_rejects_conflicting_document_ids() -> None:
    relation_id = uuid4()
    pool = _Pool(
        [
            {
                "id": relation_id,
                "tenant_id": "tenant-a",
                "document_id": "doc-a",
                "confidence": 0.91,
                "metadata": {"document_id": "doc-b", "chunk_id": "chunk-a"},
                "created_at": datetime(2026, 9, 11, 12, 0, 0),
            }
        ]
    )
    store = SQLGraphStoreAdapter(pool)

    with pytest.raises(GraphBackendError, match="conflicting relation evidence document_id"):
        await store.evidence_for_owner(
            tenant_id="tenant-a",
            owner_type=ArtifactKind.RELATION,
            owner_id=str(relation_id),
        )


@pytest.mark.asyncio
async def test_sql_evidence_for_owner_rejects_conflicting_occurrence_ids() -> None:
    relation_id = uuid4()
    pool = _Pool(
        [
            {
                "id": relation_id,
                "tenant_id": "tenant-a",
                "document_id": "doc-a",
                "occurrence_id": "occ-row",
                "confidence": 0.91,
                "metadata": {"chunk_id": "chunk-a", "occurrence_id": "occ-meta"},
                "created_at": datetime(2026, 9, 11, 12, 0, 0),
            }
        ]
    )
    store = SQLGraphStoreAdapter(pool)

    with pytest.raises(GraphBackendError, match="conflicting relation evidence occurrence_id"):
        await store.evidence_for_owner(
            tenant_id="tenant-a",
            owner_type=ArtifactKind.RELATION,
            owner_id=str(relation_id),
        )


@pytest.mark.asyncio
async def test_neo4j_relation_write_rejects_graph_edge_document_conflict_without_provenance() -> (
    None
):
    client = _Neo4jClient()
    graph = Neo4jGraphStore(client=client)

    with pytest.raises(GraphBackendError, match="conflicting relation evidence document_id"):
        await graph.upsert_relations(
            [
                GraphEdge(
                    edge_id="rel-doc-conflict",
                    tenant_id="tenant-a",
                    source_id="entity-a",
                    target_id="entity-b",
                    relation_type="SUPPORTS",
                    document_id="doc-a",
                    metadata={"document_id": "doc-b"},
                )
            ]
        )

    assert client.calls == []


@pytest.mark.asyncio
async def test_neo4j_relation_write_rejects_mapping_malformed_document_id_before_stringify() -> (
    None
):
    client = _Neo4jClient()
    graph = Neo4jGraphStore(client=client)

    with pytest.raises(GraphBackendError, match="malformed relation evidence document_id"):
        await graph.upsert_relations(
            [
                {
                    "edge_id": "rel-malformed-doc",
                    "tenant_id": "tenant-a",
                    "source_id": "entity-a",
                    "target_id": "entity-b",
                    "relation_type": "SUPPORTS",
                    "document_id": {},
                }
            ]
        )

    assert client.calls == []


@pytest.mark.asyncio
async def test_neo4j_relation_write_rejects_malformed_evidence_ids_after_valid_document() -> None:
    client = _Neo4jClient()
    graph = Neo4jGraphStore(client=client)

    with pytest.raises(GraphBackendError, match="malformed relation provenance evidence_ids"):
        await graph.upsert_relations(
            [
                GraphEdge(
                    edge_id="rel-valid-doc-malformed-array",
                    tenant_id="tenant-a",
                    source_id="entity-a",
                    target_id="entity-b",
                    relation_type="SUPPORTS",
                    document_id="doc-a",
                    metadata={"evidence_ids": [{}]},
                )
            ]
        )

    assert client.calls == []


@pytest.mark.asyncio
async def test_neo4j_relation_write_rejects_bool_out_of_range_and_nonfinite_confidence() -> None:
    graph = Neo4jGraphStore(client=_Neo4jClient())

    bad_confidences: tuple[Any, ...] = (True, -0.01, 1.01, "nan")
    for confidence in bad_confidences:
        with pytest.raises(GraphBackendError, match="relation confidence"):
            await graph.upsert_relations(
                [
                    GraphEdge(
                        edge_id="rel-bad-confidence",
                        tenant_id="tenant-a",
                        source_id="entity-a",
                        target_id="entity-b",
                        relation_type="SUPPORTS",
                        confidence=confidence,
                        document_id="doc-a",
                    )
                ]
            )

    with pytest.raises(GraphBackendError, match="relation confidence"):
        await graph.upsert_relations(
            [
                {
                    "edge_id": "rel-bad-mapping-confidence",
                    "tenant_id": "tenant-a",
                    "source_id": "entity-a",
                    "target_id": "entity-b",
                    "relation_type": "SUPPORTS",
                    "confidence": True,
                    "document_id": "doc-a",
                }
            ]
        )


@pytest.mark.asyncio
async def test_sql_evidence_for_owner_rejects_malformed_row_document_id() -> None:
    relation_id = uuid4()
    pool = _Pool(
        [
            {
                "id": relation_id,
                "tenant_id": "tenant-a",
                "document_id": {},
                "confidence": 0.91,
                "metadata": {"chunk_id": "chunk-a"},
                "created_at": datetime(2026, 9, 11, 12, 0, 0),
            }
        ]
    )
    store = SQLGraphStoreAdapter(pool)

    with pytest.raises(GraphBackendError, match="malformed relation evidence document_id"):
        await store.evidence_for_owner(
            tenant_id="tenant-a",
            owner_type=ArtifactKind.RELATION,
            owner_id=str(relation_id),
        )


@pytest.mark.asyncio
async def test_sql_evidence_for_owner_rejects_out_of_range_confidence() -> None:
    relation_id = uuid4()
    pool = _Pool(
        [
            {
                "id": relation_id,
                "tenant_id": "tenant-a",
                "document_id": "doc-a",
                "confidence": 1.01,
                "metadata": {"chunk_id": "chunk-a"},
                "created_at": datetime(2026, 9, 11, 12, 0, 0),
            }
        ]
    )
    store = SQLGraphStoreAdapter(pool)

    with pytest.raises(GraphBackendError, match="evidence confidence must be between 0 and 1"):
        await store.evidence_for_owner(
            tenant_id="tenant-a",
            owner_type=ArtifactKind.RELATION,
            owner_id=str(relation_id),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["evidence_links", "evidence"])
@pytest.mark.parametrize("bad_field", ["document_id", "chunk_id", "occurrence_id", "evidence_id"])
async def test_relation_write_validates_every_embedded_evidence_identifier(
    field: str, bad_field: str
) -> None:
    client = _Neo4jClient()
    graph = Neo4jGraphStore(client=client)
    link: dict[str, Any] = {"evidence_id": "evidence-a", "document_id": "doc-a"}
    link[bad_field] = {"invalid": "identifier"}
    with pytest.raises(GraphBackendError, match="malformed"):
        await graph.upsert_relations(
            [
                GraphEdge(
                    edge_id="rel-malformed-embedded",
                    tenant_id="tenant-a",
                    source_id="entity-a",
                    target_id="entity-b",
                    relation_type="SUPPORTS",
                    document_id="doc-a",
                    metadata={field: [link]},
                )
            ]
        )
    assert client.calls == []

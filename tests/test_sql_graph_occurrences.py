"""Shared graph content must retain the selected occurrence's provenance."""

from contextlib import asynccontextmanager
from uuid import uuid4

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.graph.backends import SQLGraphStoreAdapter
from triple_hybrid_rag.graph.sql_fallback import SQLGraphFallback, _rows_to_search_results


def test_graph_result_keeps_occurrence_provenance_and_zero_offsets():
    shared_child = uuid4()
    rows = [
        {
            "child_id": shared_child,
            "parent_id": uuid4(),
            "document_id": uuid4(),
            "occurrence_id": uuid4(),
            "text": "The same entity in two documents.",
            "page": 2,
            "char_start": 0,
            "char_end": 32,
            "source_uri": f"file:///synthetic/{index}.md",
            "metadata": {"source_id": f"source-{index}"},
        }
        for index in range(2)
    ]
    results = _rows_to_search_results(rows, ["entity"])
    for result, row in zip(results, rows, strict=True):
        assert result.chunk_id == shared_child
        assert result.occurrence_id == row["occurrence_id"]
        assert result.document_id == row["document_id"]
        assert result.parent_id == row["parent_id"]
        assert result.metadata["source_uri"] == row["source_uri"]
        assert result.metadata["char_start"] == 0
        assert result.metadata["source_id"] == row["metadata"]["source_id"]


class RecordingPool:
    def __init__(self):
        self.entity_id = uuid4()
        self.calls = []

    @asynccontextmanager
    async def acquire(self):
        yield self

    async def fetch(self, query, *args):
        self.calls.append((query, args))
        if "FROM rag_entities" in query:
            return [{"id": self.entity_id, "name": "entity"}]
        return []


@pytest.mark.parametrize("method", ("search_by_keywords", "find_related_chunks", "adapter"))
async def test_graph_reader_filters_occurrences_by_mention_and_collection(method):
    pool = RecordingPool()
    if method == "adapter":
        await SQLGraphStoreAdapter(pool).search_graph(
            "entity", tenant_id="tenant-a", top_k=10, filters={"collection": "collection-b"}
        )
    else:
        fallback = SQLGraphFallback(pool, config=RAGConfig(_env_file=None))
        await getattr(fallback, method)(
            ["entity"], tenant_id="tenant-a", limit=10, collection="collection-b"
        )
    [query] = [call for call in pool.calls if "rag_entity_mentions" in call[0]]
    sql, args = query
    assert "rag_retrieval_occurrences" in sql
    assert "em.tenant_id = c.tenant_id" in sql
    assert "em.occurrence_id IS NOT NULL" in sql
    assert "c.occurrence_id = em.occurrence_id" in sql
    assert "em.occurrence_id IS NULL" in sql
    assert "em.document_id IS NOT NULL" in sql
    assert "em.document_id = c.document_id" in sql
    assert "em.parent_chunk_id = c.parent_id" in sql
    assert "rag_child_chunks legacy" not in sql
    assert "legacy.document_id" not in sql
    assert "rag_document_collections" in sql
    assert args[-1] == "collection-b"


@pytest.mark.asyncio
async def test_traverse_relations_uses_published_relations_with_bounded_depth():
    pool = RecordingPool()
    fallback = SQLGraphFallback(pool, config=RAGConfig(_env_file=None))
    entity_id = uuid4()

    await fallback.traverse_relations(
        [entity_id], tenant_id="tenant-a", limit=7, max_depth=2, timeout_seconds=0.5
    )

    sql, args = pool.calls[0]
    assert "FROM rag_relations" in sql
    assert "rag_candidate_facts" not in sql
    assert "WITH RECURSIVE relation_walk" in sql
    assert "relation_walk.depth < $4" in sql
    assert args == ("tenant-a", [entity_id], 7, 2)

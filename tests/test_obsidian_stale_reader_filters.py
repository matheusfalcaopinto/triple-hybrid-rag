from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

import pytest

from triple_hybrid_rag.export.wiki import AsyncPGWikiExportSnapshotRepository
from triple_hybrid_rag.graph.backends import SQLGraphStoreAdapter

_STALE_FILTER = "metadata #>> '{obsidian,stale}'"


class _RelationFilterConn:
    def __init__(self) -> None:
        self.active_relation_id = uuid4()
        self.stale_relation_id = uuid4()
        self.source_id = uuid4()
        self.middle_id = uuid4()
        self.target_id = uuid4()
        self.queries: list[str] = []

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        self.queries.append(sql)
        if "WITH RECURSIVE walk" in sql:
            rows = [
                self._edge_row(
                    self.active_relation_id,
                    self.source_id,
                    self.middle_id,
                    stale=False,
                )
            ]
            if _STALE_FILTER not in sql:
                rows.append(
                    self._edge_row(
                        self.stale_relation_id,
                        self.middle_id,
                        self.target_id,
                        stale=True,
                    )
                )
            return rows
        if "array_remove(array_agg" in sql:
            rows = [self._wiki_row(self.active_relation_id, stale=False)]
            if _STALE_FILTER not in sql:
                rows.append(self._wiki_row(self.stale_relation_id, stale=True))
            return rows
        raise AssertionError(f"Unexpected SQL: {sql}")

    def _edge_row(
        self, relation_id: object, subject_id: object, object_id: object, *, stale: bool
    ) -> dict[str, Any]:
        return {
            "id": relation_id,
            "tenant_id": "tenant-a",
            "document_id": None,
            "source_parent_id": None,
            "relation_type": "obsidian_wikilink",
            "subject_entity_id": subject_id,
            "object_entity_id": object_id,
            "confidence": 1.0,
            "metadata": {"obsidian": {"stale": stale}},
            "depth": 1,
        }

    def _wiki_row(self, relation_id: object, *, stale: bool) -> dict[str, Any]:
        return {
            "relation_id": str(relation_id),
            "tenant_id": "tenant-a",
            "relation_type": "obsidian_wikilink",
            "subject_entity_id": str(self.source_id),
            "object_entity_id": str(self.middle_id),
            "confidence": 1.0,
            "document_id": str(uuid4()),
            "source_parent_id": None,
            "metadata": {"obsidian": {"stale": stale}},
            "relation_evidence_ids": [],
            "relation_occurrence_ids": [],
            "resolved_candidate_fact_ids": [],
            "candidate_evidence_ids": [],
            "candidate_occurrence_ids": [],
        }


class _RelationFilterPool:
    def __init__(self, conn: _RelationFilterConn) -> None:
        self.conn = conn

    @asynccontextmanager
    async def acquire(self):
        yield self.conn


@pytest.mark.asyncio
async def test_sql_graph_neighborhood_omits_obsidian_stale_relations() -> None:
    conn = _RelationFilterConn()
    adapter = SQLGraphStoreAdapter(_RelationFilterPool(conn))

    edges = await adapter.neighborhood(
        str(conn.source_id), tenant_id="tenant-a", radius=2, limit=10
    )

    assert [edge.edge_id for edge in edges] == [str(conn.active_relation_id)]
    assert all(edge.metadata.get("obsidian", {}).get("stale") is not True for edge in edges)


@pytest.mark.asyncio
async def test_wiki_relation_snapshot_omits_obsidian_stale_relations() -> None:
    conn = _RelationFilterConn()
    repo = AsyncPGWikiExportSnapshotRepository(pool=_RelationFilterPool(conn))

    snapshots = await repo._load_relations(conn, "tenant-a", (str(uuid4()),))

    assert [snapshot.relation_id for snapshot in snapshots] == [str(conn.active_relation_id)]

from __future__ import annotations

from typing import Any
from uuid import uuid4

import pytest

from triple_hybrid_rag.export.wiki import AsyncPGWikiExportSnapshotRepository


class _FakeConnection:
    def __init__(self) -> None:
        self.queries: list[str] = []
        self.tenant_id = "tenant-a"
        self.document_id = str(uuid4())
        self.child_id = str(uuid4())
        self.legacy_child_id = str(uuid4())
        self.parent_id = str(uuid4())
        self.occurrence_id = str(uuid4())

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        self.queries.append(sql)
        assert "rag_retrieval_occurrences" not in sql
        assert "rag_chunk_occurrences" in sql
        assert "rag_child_chunks" in sql
        assert args == (self.tenant_id, [self.document_id])
        return [
            {
                "chunk_id": self.child_id,
                "tenant_id": self.tenant_id,
                "document_id": self.document_id,
                "text": "historical occurrence chunk from stale document",
                "index_in_document": 4,
                "index_in_parent": 0,
                "page": 7,
                "start_char_offset": 12,
                "end_char_offset": 60,
                "occurrence_id": self.occurrence_id,
            },
            {
                "chunk_id": self.legacy_child_id,
                "tenant_id": self.tenant_id,
                "document_id": self.document_id,
                "text": "legacy chunk from stale document",
                "index_in_document": 5,
                "index_in_parent": 5,
                "page": 8,
                "start_char_offset": 0,
                "end_char_offset": 32,
                "occurrence_id": None,
            },
        ]


@pytest.mark.asyncio
async def test_wiki_export_loads_stale_history_chunks_without_live_retrieval_view() -> None:
    conn = _FakeConnection()
    repo = AsyncPGWikiExportSnapshotRepository()

    chunks = await repo._load_chunks(conn, conn.tenant_id, (conn.document_id,))

    assert [chunk.chunk_id for chunk in chunks] == [conn.child_id, conn.legacy_child_id]
    assert chunks[0].document_id == conn.document_id
    assert chunks[0].occurrence_id == conn.occurrence_id
    assert chunks[0].page == 7
    assert chunks[1].occurrence_id is None
    assert len(conn.queries) == 1

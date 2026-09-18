from __future__ import annotations

import os
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

import triple_hybrid_rag
from triple_hybrid_rag.retrieval import service
from triple_hybrid_rag.types import SearchChannel


def _assert_expected_package_root() -> None:
    expected = os.environ.get("THR_EXPECT_PACKAGE_ROOT")
    if not expected:
        return
    imported = Path(triple_hybrid_rag.__file__).resolve()
    root = Path(expected).resolve()
    assert imported.is_relative_to(root), f"imported {imported}, expected under {root}"


_assert_expected_package_root()


class _EnrichedConn:
    def __init__(self, row: Mapping[str, Any]) -> None:
        self.row = dict(row)
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[None]:
        yield

    async def fetch(self, sql: str, *args: Any) -> Sequence[Mapping[str, Any]]:
        self.calls.append((sql, args))
        tenant_id, chunk_id, document_id, occurrence_id, collection, parent_id = args
        if tenant_id != self.row["tenant_id"]:
            return []
        if chunk_id != self.row["child_id"]:
            return []
        if document_id != self.row["document_id"]:
            return []
        if occurrence_id is not None and occurrence_id != self.row["occurrence_id"]:
            return []
        if collection is not None and collection != self.row["collection"]:
            return []
        if parent_id is not None and parent_id != self.row["parent_id"]:
            return []
        return [self.row]


def _row() -> dict[str, Any]:
    return {
        "tenant_id": "tenant-a",
        "child_id": uuid4(),
        "parent_id": uuid4(),
        "document_id": uuid4(),
        "text": "persisted occurrence text",
        "page": 3,
        "modality": "text",
        "occurrence_id": uuid4(),
        "source_uri": "file:///tenant-a/doc.md",
        "content_hash": "hash-a",
        "file_name": "doc.md",
        "title": "Doc A",
        "page_start": 3,
        "page_end": 4,
        "char_start": 10,
        "char_end": 42,
        "source_uris": ["file:///tenant-a/doc.md"],
        "collection": "collection-a",
    }


def test_legacy_callback_without_occurrence_or_parent_keeps_deterministic_parent_id() -> None:
    payload = {"id": "legacy-doc-1", "text": "legacy result"}

    first = service._coerce_result(payload, SearchChannel.GRAPH)
    second = service._coerce_result(payload, SearchChannel.GRAPH)

    assert first.chunk_id == second.chunk_id
    assert first.document_id == second.document_id
    assert first.parent_id == first.chunk_id
    assert second.parent_id == first.parent_id
    assert first._parent_id_explicit is True


@pytest.mark.asyncio
async def test_callback_with_occurrence_and_parent_none_still_hydrates_by_occurrence() -> None:
    row = _row()
    result = service._coerce_result(
        {
            "chunk_id": str(row["child_id"]),
            "document_id": str(row["document_id"]),
            "occurrence_id": str(row["occurrence_id"]),
            "parent_id": None,
            "text": "callback parent none",
        },
        SearchChannel.GRAPH,
    )
    results = [result]
    conn = _EnrichedConn(row)

    await service._hydrate_results_from_occurrence_view(
        conn, results, tenant_id="tenant-a", collection="collection-a"
    )

    assert results == [result]
    assert conn.calls[0][1][5] is None
    assert result.parent_id == row["parent_id"]
    assert result.metadata["source_uri"] == "file:///tenant-a/doc.md"

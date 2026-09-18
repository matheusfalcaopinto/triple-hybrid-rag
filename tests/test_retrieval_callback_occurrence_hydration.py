from __future__ import annotations

import copy
import dataclasses
import os
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest

import triple_hybrid_rag
from triple_hybrid_rag.retrieval import service
from triple_hybrid_rag.types import SearchChannel, SearchResult


def _assert_expected_package_root() -> None:
    expected = os.environ.get("THR_EXPECT_PACKAGE_ROOT")
    if not expected:
        return
    imported = Path(triple_hybrid_rag.__file__).resolve()
    root = Path(expected).resolve()
    assert imported.is_relative_to(root), f"imported {imported}, expected under {root}"


_assert_expected_package_root()


class UndefinedColumnError(Exception):
    sqlstate = "42703"


class UndefinedTableError(Exception):
    sqlstate = "42P01"


class _ReaderConn:
    def __init__(
        self,
        row: Mapping[str, Any] | None = None,
        *,
        missing_physical: bool = False,
        physical_error: Exception | None = None,
    ) -> None:
        self.row = dict(row) if row is not None else None
        self.missing_physical = missing_physical
        self.physical_error = physical_error
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.transaction_count = 0

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[None]:
        self.transaction_count += 1
        yield

    async def fetch(self, sql: str, *args: Any) -> Sequence[Mapping[str, Any]]:
        self.calls.append((sql, args))
        if "rag_retrieval_occurrences" in sql:
            raise UndefinedColumnError("column source_uri does not exist")
        if "rag_chunk_occurrences" in sql and self.physical_error is not None:
            raise self.physical_error
        if "rag_chunk_occurrences" in sql and self.missing_physical:
            raise UndefinedTableError("relation rag_chunk_occurrences does not exist")
        return _match_row(self.row, args)


class _EnrichedConn:
    def __init__(self, row: Mapping[str, Any]) -> None:
        self.row = dict(row)
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[None]:
        yield

    async def fetch(self, sql: str, *args: Any) -> Sequence[Mapping[str, Any]]:
        self.calls.append((sql, args))
        return _match_row(self.row, args)


def _match_row(row: Mapping[str, Any] | None, args: tuple[Any, ...]) -> list[Mapping[str, Any]]:
    if row is None:
        return []
    tenant_id, chunk_id, document_id, occurrence_id, collection, parent_id = args
    if tenant_id != row["tenant_id"]:
        return []
    if chunk_id != row["child_id"]:
        return []
    if document_id != row["document_id"]:
        return []
    if occurrence_id is not None and occurrence_id != row["occurrence_id"]:
        return []
    if parent_id is not None and parent_id != row["parent_id"]:
        return []
    if collection is not None and collection != row["collection"]:
        return []
    if row.get("stale"):
        return []
    return [row]


def _row() -> dict[str, Any]:
    document_id = uuid4()
    child_id = uuid4()
    parent_id = uuid4()
    occurrence_id = uuid4()
    return {
        "tenant_id": "tenant-a",
        "child_id": child_id,
        "parent_id": parent_id,
        "document_id": document_id,
        "text": "persisted occurrence text",
        "page": 3,
        "modality": "text",
        "occurrence_id": occurrence_id,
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
        "stale": False,
    }


def test_search_result_tracks_omitted_parent_privately_without_serializing_flag() -> None:
    omitted = SearchResult(occurrence_id=uuid4(), chunk_id=uuid4(), document_id=uuid4())
    explicit_parent = uuid4()
    explicit = SearchResult(
        occurrence_id=uuid4(), chunk_id=uuid4(), document_id=uuid4(), parent_id=explicit_parent
    )
    equal_to_sentinel = UUID("00000000-0000-4000-8000-000000000518")
    explicit_equal_to_sentinel = SearchResult(
        occurrence_id=uuid4(),
        chunk_id=uuid4(),
        document_id=uuid4(),
        parent_id=equal_to_sentinel,
    )

    assert isinstance(omitted.parent_id, UUID)
    assert omitted.parent_id.int != 0
    assert omitted._parent_id_explicit is False
    assert explicit._parent_id_explicit is True
    assert explicit.parent_id == explicit_parent
    assert explicit_equal_to_sentinel._parent_id_explicit is True
    assert explicit_equal_to_sentinel.parent_id == equal_to_sentinel

    serialized = dataclasses.asdict(omitted)
    assert "_parent_id_explicit" not in serialized
    assert isinstance(serialized["parent_id"], UUID)

    cloned = copy.deepcopy(omitted)
    assert cloned.parent_id == omitted.parent_id
    assert cloned._parent_id_explicit is False

    replaced = dataclasses.replace(omitted, text="changed")
    assert isinstance(replaced.parent_id, UUID)
    assert "_parent_id_explicit" not in dataclasses.asdict(replaced)


@pytest.mark.asyncio
async def test_missing_enriched_reader_uses_physical_occurrence_lookup_without_dropping_result() -> (
    None
):
    row = _row()
    result = SearchResult(
        chunk_id=row["child_id"],
        parent_id=row["parent_id"],
        document_id=row["document_id"],
        occurrence_id=row["occurrence_id"],
        text="callback text",
    )
    results = [result]

    conn = _ReaderConn(row)
    await service._hydrate_results_from_occurrence_view(
        conn, results, tenant_id="tenant-a", collection="collection-a"
    )

    assert conn.transaction_count == 2
    assert results == [result]
    assert result.metadata["source_uri"] == "file:///tenant-a/doc.md"
    assert result.metadata["char_start"] == 10
    assert result.parent_id == row["parent_id"]


@pytest.mark.asyncio
async def test_mapping_callback_omitted_parent_hydrates_parent_from_exact_occurrence() -> None:
    row = _row()
    result = service._coerce_result(
        {
            "chunk_id": str(row["child_id"]),
            "document_id": str(row["document_id"]),
            "occurrence_id": str(row["occurrence_id"]),
            "text": "callback omitted parent",
            "metadata": {"_retrieval_parent_id_explicit": True},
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


@pytest.mark.asyncio
async def test_omitted_parent_changed_after_construction_is_treated_as_explicit() -> None:
    row = _row()
    result = SearchResult(
        chunk_id=row["child_id"],
        document_id=row["document_id"],
        occurrence_id=row["occurrence_id"],
        text="direct omitted parent later changed",
    )
    result.parent_id = uuid4()
    results = [result]

    conn = _EnrichedConn(row)
    await service._hydrate_results_from_occurrence_view(
        conn, results, tenant_id="tenant-a", collection="collection-a"
    )

    assert results == []
    assert conn.calls[0][1][5] == result.parent_id


@pytest.mark.asyncio
async def test_direct_search_result_omitted_parent_hydrates_parent_from_exact_occurrence() -> None:
    row = _row()
    result = SearchResult(
        chunk_id=row["child_id"],
        document_id=row["document_id"],
        occurrence_id=row["occurrence_id"],
        text="direct omitted parent",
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


@pytest.mark.asyncio
async def test_mapping_callback_explicit_contradictory_parent_is_rejected_despite_metadata() -> (
    None
):
    row = _row()
    result = service._coerce_result(
        {
            "chunk_id": str(row["child_id"]),
            "parent_id": str(uuid4()),
            "document_id": str(row["document_id"]),
            "occurrence_id": str(row["occurrence_id"]),
            "text": "callback contradicted parent",
            "metadata": {"_retrieval_parent_id_explicit": False},
        },
        SearchChannel.GRAPH,
    )
    results = [result]

    await service._hydrate_results_from_occurrence_view(
        _EnrichedConn(row), results, tenant_id="tenant-a", collection="collection-a"
    )

    assert results == []


@pytest.mark.asyncio
async def test_no_occurrence_reader_available_raises_for_explicit_occurrence_but_keeps_legacy() -> (
    None
):
    explicit = SearchResult(occurrence_id=uuid4(), text="explicit occurrence")
    with pytest.raises(RuntimeError, match="Cannot validate explicit occurrence_id"):
        await service._hydrate_results_from_occurrence_view(
            _ReaderConn(missing_physical=True), [explicit], tenant_id="tenant-a", collection=None
        )

    legacy = [SearchResult(text="legacy result")]
    await service._hydrate_results_from_occurrence_view(
        _ReaderConn(missing_physical=True), legacy, tenant_id="tenant-a", collection=None
    )
    assert len(legacy) == 1


@pytest.mark.asyncio
async def test_physical_fallback_propagates_non_missing_database_errors() -> None:
    row = _row()
    result = SearchResult(
        chunk_id=row["child_id"],
        parent_id=row["parent_id"],
        document_id=row["document_id"],
        occurrence_id=row["occurrence_id"],
        text="callback text",
    )

    with pytest.raises(PermissionError, match="permission denied"):
        await service._hydrate_results_from_occurrence_view(
            _ReaderConn(row, physical_error=PermissionError("permission denied")),
            [result],
            tenant_id="tenant-a",
            collection="collection-a",
        )

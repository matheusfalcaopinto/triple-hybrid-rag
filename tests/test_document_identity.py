# ruff: noqa: E402
# pyright: reportMissingTypeStubs=false, reportExplicitAny=false, reportAny=false, reportUnusedParameter=false, reportPrivateUsage=false, reportUnusedCallResult=false, reportAttributeAccessIssue=false, reportUnannotatedClassAttribute=false, reportUnknownLambdaType=false
"""Tests for canonical document and chunk identity contracts."""

from __future__ import annotations

import hashlib
import json
import sys
import types
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, cast

import pytest

openai_stub = types.ModuleType("openai")


class _OpenAIAPIStatusError(Exception):
    def __init__(self, message: str, *args: object, **kwargs: object) -> None:
        super().__init__(message, *args)
        self.response = kwargs.get("response")
        self.body = kwargs.get("body")


openai_stub.APIStatusError = _OpenAIAPIStatusError
openai_stub.AsyncOpenAI = object
sys.modules.setdefault("openai", openai_stub)


class _FakeAttempt:
    def __init__(self) -> None:
        self.retry_state = types.SimpleNamespace(attempt_number=1)

    def __enter__(self) -> _FakeAttempt:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        return None


class _FakeAsyncRetrying:
    def __init__(self, *_args: object, **_kwargs: object) -> None:
        self._used = False

    def __aiter__(self) -> _FakeAsyncRetrying:
        return self

    async def __anext__(self) -> _FakeAttempt:
        if self._used:
            raise StopAsyncIteration
        self._used = True
        return _FakeAttempt()


tenacity_stub = types.ModuleType("tenacity")
tenacity_stub.AsyncRetrying = _FakeAsyncRetrying
tenacity_stub.retry_if_exception_type = lambda *_args, **_kwargs: None
tenacity_stub.stop_after_attempt = lambda *_args, **_kwargs: None
tenacity_stub.wait_exponential = lambda *_args, **_kwargs: None
tenacity_stub.retry = lambda *_args, **_kwargs: (lambda func: func)
sys.modules.setdefault("tenacity", tenacity_stub)

from triple_hybrid_rag.ingestion.ingest import Ingestor, IngestStats
from triple_hybrid_rag.types import (
    ChildChunk,
    Modality,
    ParentChunk,
    SourceKind,
    identity_conflict,
    resolve_chunk_id,
    resolve_identity,
)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_url_tracking_parameters_resolve_to_same_document_identity() -> None:
    content_hash = _sha256("same article body")

    first = resolve_identity(
        "HTTPS://Example.COM:443/a/../news/story/?utm_source=newsletter&b=2&a=1#section",
        sha256_content_hash=content_hash,
        tenant_id="tenant-a",
        source_kind=SourceKind.URL,
    )
    second = resolve_identity(
        "https://example.com/news/story?a=1&b=2&utm_medium=social&fbclid=abc",
        sha256_content_hash=content_hash,
        tenant_id="tenant-a",
        source_kind="url",
    )

    assert first.document_id == second.document_id
    assert first.source_id == second.source_id
    assert first.source_id.canonical == "https://example.com/news/story?a=1&b=2"
    assert first.metadata["identity_contract"] == "identity/v1"


def test_identity_conflict_detects_same_content_at_different_sources() -> None:
    content_hash = _sha256("mirrored article")
    original = resolve_identity(
        "https://example.com/articles/42?utm_campaign=launch",
        sha256_content_hash=content_hash,
        tenant_id="tenant-a",
        source_kind=SourceKind.URL,
    )
    mirror = resolve_identity(
        "https://mirror.example.net/articles/42",
        sha256_content_hash=content_hash,
        tenant_id="tenant-a",
        source_kind=SourceKind.URL,
    )

    conflict = identity_conflict(original, mirror)

    assert conflict is not None
    assert conflict.document_id == original.document_id
    assert conflict.existing_source_id == original.source_id
    assert conflict.incoming_source_id == mirror.source_id


def test_identity_conflict_ignores_same_source_or_different_content() -> None:
    first = resolve_identity(
        "https://example.com/a?utm_source=x",
        sha256_content_hash=_sha256("one"),
        source_kind=SourceKind.URL,
    )
    same_source = resolve_identity(
        "https://example.com/a?utm_medium=y",
        sha256_content_hash=_sha256("one"),
        source_kind=SourceKind.URL,
    )
    different_content = resolve_identity(
        "https://mirror.example.com/a",
        sha256_content_hash=_sha256("two"),
        source_kind=SourceKind.URL,
    )

    assert identity_conflict(first, same_source) is None
    assert identity_conflict(first, different_content) is None


def test_file_identity_resolves_symlinks_safely(tmp_path: Path) -> None:
    source_file = tmp_path / "docs" / "note.txt"
    source_file.parent.mkdir()
    source_file.write_text("hello", encoding="utf-8")
    symlink = tmp_path / "link.txt"
    symlink.symlink_to(source_file)

    first = resolve_identity(
        source_file,
        sha256_content_hash=_sha256("hello"),
        tenant_id="tenant-a",
        source_kind=SourceKind.FILE,
    )
    second = resolve_identity(
        symlink,
        sha256_content_hash=_sha256("hello"),
        tenant_id="tenant-a",
        source_kind=SourceKind.FILE,
    )

    assert first.source_id == second.source_id
    assert first.source_id.canonical.endswith("/docs/note.txt")


def test_feed_identity_uses_guid_and_url_title_fallback() -> None:
    content_hash = _sha256("feed entry")

    guid_first = resolve_identity(
        "engineering-feed",
        sha256_content_hash=content_hash,
        source_kind=SourceKind.FEED,
        feed_guid=" item-123 ",
        feed_url="https://example.com/item?utm_source=rss",
        feed_title="Launch Notes",
    )
    guid_second = resolve_identity(
        "engineering-feed",
        sha256_content_hash=content_hash,
        source_kind=SourceKind.FEED,
        feed_guid="item-123",
        feed_url="https://example.com/changed",
        feed_title="Changed",
    )
    fallback = resolve_identity(
        "engineering-feed",
        sha256_content_hash=content_hash,
        source_kind=SourceKind.FEED,
        feed_url="https://example.com/item?utm_source=rss",
        feed_title="Launch Notes",
    )

    assert guid_first.source_id == guid_second.source_id
    assert guid_first.source_id != fallback.source_id
    assert fallback.source_id.canonical.startswith(
        "feed:engineering-feed:url:https://example.com/item"
    )


def test_stable_chunk_id_generation_uses_document_position_and_content() -> None:
    document_id = resolve_identity(
        "https://example.com/chunks",
        sha256_content_hash=_sha256("full document"),
        source_kind=SourceKind.URL,
    ).document_id.value

    first = resolve_chunk_id(document_id=document_id, index_in_document=0, text="chunk text")
    second = resolve_chunk_id(document_id=document_id, index_in_document=0, text="chunk text")
    different_position = resolve_chunk_id(
        document_id=document_id,
        index_in_document=1,
        text="chunk text",
    )

    assert first == second
    assert first.value != different_position.value
    assert first.sha256_content_hash == _sha256("chunk text")


def test_stable_chunk_id_can_use_precomputed_content_hash() -> None:
    document_id = resolve_identity(
        "https://example.com/chunks",
        sha256_content_hash=_sha256("full document"),
        source_kind=SourceKind.URL,
    ).document_id.value
    red_hash = hashlib.sha256(b"same-header" * 20 + b"red").hexdigest()
    blue_hash = hashlib.sha256(b"same-header" * 20 + b"blue").hexdigest()

    red = resolve_chunk_id(
        document_id=document_id,
        index_in_document=0,
        text="[Image]",
        parent_index=0,
        index_in_parent=1,
        content_hash=red_hash,
    )
    red_again = resolve_chunk_id(
        document_id=document_id,
        index_in_document=0,
        text="[Image]",
        parent_index=0,
        index_in_parent=1,
        content_hash=red_hash,
    )
    blue = resolve_chunk_id(
        document_id=document_id,
        index_in_document=0,
        text="[Image]",
        parent_index=0,
        index_in_parent=1,
        content_hash=blue_hash,
    )
    legacy = resolve_chunk_id(
        document_id=document_id,
        index_in_document=0,
        text="[Image]",
        parent_index=0,
        index_in_parent=1,
    )

    assert red == red_again
    assert red.sha256_content_hash == red_hash
    assert red.value != blue.value
    assert red.value != legacy.value


class FakeChunker:
    def split_document(
        self,
        text: str,
        document_id: Any,
        tenant_id: str = "",
        pages: list[Any] | None = None,
    ) -> tuple[list[ParentChunk], list[ChildChunk]]:
        parent = ParentChunk(document_id=document_id, tenant_id=tenant_id, text=text)
        child = ChildChunk(
            parent_id=parent.id,
            document_id=document_id,
            tenant_id=tenant_id,
            index_in_parent=0,
            text=text,
            token_count=1,
            page=1,
            modality=Modality.TEXT,
        )
        return [parent], [child]


class FakeEmbedder:
    storage_dimensions = 1024

    async def embed_texts(
        self, texts: list[str], raise_on_error: bool = False
    ) -> list[list[float]]:
        return [[0.1] * self.storage_dimensions for _ in texts]


class FakeTransaction:
    async def __aenter__(self) -> FakeTransaction:
        return self

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        return None


class FakeIdentityConn:
    def __init__(self) -> None:
        self.fetchrow_calls: list[tuple[str, tuple[Any, ...]]] = []
        self.execute_calls: list[tuple[str, tuple[Any, ...]]] = []

    def transaction(self) -> FakeTransaction:
        return FakeTransaction()

    async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any]:
        self.fetchrow_calls.append((sql, args))
        return {"id": args[0]}

    async def execute(self, sql: str, *args: Any, **_kwargs: Any) -> str:
        self.execute_calls.append((sql, args))
        return "UPDATE 1"


class _UndefinedTableError(Exception):
    sqlstate = "42P01"


class MissingRequiredSourceTableConn(FakeIdentityConn):
    async def execute(self, sql: str, *args: Any, **kwargs: Any) -> str:
        if "INSERT INTO rag_document_sources" in sql:
            raise _UndefinedTableError("relation rag_document_sources does not exist")
        return await super().execute(sql, *args, **kwargs)


class FakeIdentityPool:
    def __init__(self, conn: FakeIdentityConn) -> None:
        self.conn = conn

    @asynccontextmanager
    async def acquire(self):
        yield self.conn


@pytest.mark.asyncio
async def test_ingest_text_emits_stable_identity_metadata() -> None:
    ingestor = Ingestor(chunker=cast(Any, FakeChunker()), embedder=cast(Any, FakeEmbedder()))
    captured: dict[str, Any] = {}

    async def fake_store_chunks(
        *,
        parent_chunks: list[ParentChunk],
        child_chunks: list[ChildChunk],
        document_id: Any,
        file_name: str,
        file_hash: str,
        file_path: str | None,
        title: str,
        collection: str,
        knowledge_base_id: str | None,
        stats: IngestStats,
        progress_callback: Any = None,
    ) -> tuple[list[str], list[str]]:
        captured["parent"] = parent_chunks[0]
        captured["child"] = child_chunks[0]
        captured["document_id"] = document_id
        stats.chunks_stored = len(child_chunks)
        return [str(parent_chunks[0].id)], [str(child_chunks[0].id)]

    ingestor._store_chunks = cast(Any, fake_store_chunks)

    result = await ingestor.ingest_text(
        "hello world", title="Greeting", source_document="inline-note"
    )

    expected_identity = resolve_identity(
        "inline-note",
        sha256_content_hash=_sha256("hello world"),
        tenant_id="default",
        source_kind=SourceKind.TEXT,
    )
    child = cast(ChildChunk, captured["child"])

    assert result.success is True
    assert captured["document_id"] == expected_identity.document_id.value
    assert result.metadata["document_id"] == str(expected_identity.document_id)
    assert result.metadata["source_id"] == str(expected_identity.source_id)
    assert (
        child.id
        == resolve_chunk_id(
            document_id=expected_identity.document_id.value,
            index_in_document=0,
            text="hello world",
            parent_index=0,
            index_in_parent=0,
        ).value
    )
    assert child.metadata["canonical_source"] == "inline-note"


@pytest.mark.asyncio
async def test_ingest_text_persists_identity_columns_to_document_row() -> None:
    conn = FakeIdentityConn()
    ingestor = Ingestor(
        chunker=cast(Any, FakeChunker()),
        embedder=cast(Any, FakeEmbedder()),
        pool=FakeIdentityPool(conn),
    )

    result = await ingestor.ingest_text(
        "hello world", title="Greeting", source_document="inline-note"
    )

    expected_identity = resolve_identity(
        "inline-note",
        sha256_content_hash=_sha256("hello world"),
        tenant_id="default",
        source_kind=SourceKind.TEXT,
    )
    document_sql, document_args = conn.fetchrow_calls[0]

    assert result.success is True
    assert "INSERT INTO rag_documents" in document_sql
    assert "source_id, source_kind, canonical_source, identity_contract" in document_sql
    assert "ON CONFLICT (tenant_id, hash_sha256)" in document_sql
    assert "source_id = COALESCE(rag_documents.source_id, EXCLUDED.source_id)" in document_sql
    assert document_args[0] == expected_identity.document_id.value
    assert document_args[3] == str(expected_identity.source_id)
    assert document_args[4] == "text"
    assert document_args[5] == "inline-note"
    assert document_args[6] == "identity/v1"
    assert document_args[7] == "inline-note"
    assert document_args[10] == "Greeting"


@pytest.mark.asyncio
async def test_ingest_text_fails_when_required_provenance_tables_are_missing() -> None:
    conn = MissingRequiredSourceTableConn()
    ingestor = Ingestor(
        chunker=cast(Any, FakeChunker()),
        embedder=cast(Any, FakeEmbedder()),
        pool=FakeIdentityPool(conn),
    )

    result = await ingestor.ingest_text(
        "hello world", title="Greeting", source_document="inline-note"
    )

    assert result.success is False
    assert result.error is not None
    assert "required ingestion provenance schema is missing" in result.error


@pytest.mark.asyncio
async def test_occurrence_upsert_preserves_primary_source_and_merges_aliases() -> None:
    conn = FakeIdentityConn()
    ingestor = Ingestor(
        chunker=cast(Any, FakeChunker()),
        embedder=cast(Any, FakeEmbedder()),
        pool=FakeIdentityPool(conn),
    )

    result = await ingestor.ingest_text(
        "hello world", title="Greeting", source_document="inline-note"
    )

    occurrence_sql = next(
        sql for sql, _args in conn.execute_calls if "INSERT INTO rag_chunk_occurrences" in sql
    )
    occurrence_args = next(
        args for sql, args in conn.execute_calls if "INSERT INTO rag_chunk_occurrences" in sql
    )
    assert result.success is True
    assert "EXCLUDED.metadata - 'source_id' - 'source_ids'" in occurrence_sql
    assert "rag_chunk_occurrences.metadata->'source_id'" in occurrence_sql
    assert "jsonb_array_elements_text" in occurrence_sql
    assert json.loads(occurrence_args[12][0])["source_ids"] == [result.metadata["source_id"]]


@pytest.mark.asyncio
async def test_chunk_dedup_preserves_repeated_occurrences() -> None:
    ingestor = Ingestor(chunker=cast(Any, FakeChunker()), embedder=cast(Any, FakeEmbedder()))
    first = ChildChunk(text="repeat me")
    second = ChildChunk(text="repeat me")

    chunks, duplicate_count = await ingestor._deduplicate_chunks([first, second])

    assert chunks == [first, second]
    assert duplicate_count == 1
    assert second.metadata["duplicate_content_of"] == str(first.id)

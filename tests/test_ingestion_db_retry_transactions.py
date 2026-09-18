"""Regression tests for DB retry boundaries inside tenant transactions."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any, cast
from uuid import uuid4

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.ingestion import ingest as ingest_module
from triple_hybrid_rag.ingestion.ingest import Ingestor, IngestStats
from triple_hybrid_rag.tenant import TenantScopedPool
from triple_hybrid_rag.types import ChildChunk, Modality, ParentChunk

pytestmark = pytest.mark.usefixtures("local_tiktoken_encoding")


class TransactionAbortFakeTransaction:
    def __init__(self, conn: TransactionAbortFakeConn) -> None:
        self.conn = conn

    async def __aenter__(self) -> None:
        self.conn.in_transaction = True
        self.conn.aborted = False
        self.conn.events.append((self.conn.index, "begin"))

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> bool:
        self.conn.events.append((self.conn.index, "rollback" if exc_type else "commit-attempt"))
        self.conn.in_transaction = False
        if (
            exc_type is None
            and self.conn.pool.mode == "commit-serialization-once"
            and self.conn.index == 1
        ):
            from asyncpg.exceptions import SerializationError

            raise SerializationError("commit serialization attempt 1")
        return False


class TransactionAbortFakeConn:
    def __init__(self, pool: TransactionAbortFakeRawPool, index: int) -> None:
        self.pool = pool
        self.index = index
        self.events = pool.events
        self.in_transaction = False
        self.aborted = False

    def transaction(self) -> TransactionAbortFakeTransaction:
        return TransactionAbortFakeTransaction(self)

    def _raise_if_aborted(self) -> None:
        if self.aborted:
            from asyncpg.exceptions import InFailedSQLTransactionError

            raise InFailedSQLTransactionError("current transaction is aborted")

    async def execute(self, query: str, *_args: Any) -> str:
        self._raise_if_aborted()
        self.events.append((self.index, "execute", _query_site(query)))
        if "INSERT INTO rag_chunk_occurrences" in query:
            if self.pool.mode == "late-data-error-after-child":
                from asyncpg.exceptions import DataError

                self.aborted = True
                raise DataError("occurrence schema mismatch")
            if self.pool.mode == "late-serialization-after-child" and self.index == 1:
                from asyncpg.exceptions import SerializationError

                self.aborted = True
                raise SerializationError("occurrence serialization attempt 1")
        return "OK"

    async def fetchval(self, query: str, *_args: Any) -> bool:
        self._raise_if_aborted()
        self.events.append((self.index, "fetchval", _query_site(query)))
        return False

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any]:
        self._raise_if_aborted()
        self.events.append((self.index, "fetchrow", _query_site(query)))
        if "INSERT INTO rag_documents" in query:
            if self.pool.mode == "permanent-data-error":
                from asyncpg.exceptions import DataError

                self.aborted = True
                raise DataError("vector schema mismatch")
            if self.pool.mode == "transient-serialization" and self.index == 1:
                from asyncpg.exceptions import SerializationError

                self.aborted = True
                raise SerializationError("could not serialize access")
            if self.pool.mode == "always-deadlock":
                from asyncpg.exceptions import DeadlockDetectedError

                self.aborted = True
                raise DeadlockDetectedError(f"deadlock attempt {self.index}")
            if self.pool.mode == "cancelled":
                self.aborted = True
                raise asyncio.CancelledError("cancelled by caller")
            return {"id": args[0]}
        return {"id": uuid4()}

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        self._raise_if_aborted()
        self.events.append((self.index, "fetch", _query_site(query)))
        if "INSERT INTO rag_parent_chunks" in query:
            return [{"id": args[0][0]}]
        if "INSERT INTO rag_child_chunks" in query:
            return [{"id": args[0][0], "content_hash": args[11][0]}]
        return []


class RetryTransactionEmbedder:
    provider = "fixture"
    model = "retry-transaction-fixture"
    model_id = "retry-transaction-fixture"
    model_revision = ""
    storage_dimensions = 1024
    dimensions = 1024


class TransactionAbortFakeAcquire:
    def __init__(self, pool: TransactionAbortFakeRawPool) -> None:
        self.pool = pool
        self.conn: TransactionAbortFakeConn | None = None

    async def __aenter__(self) -> TransactionAbortFakeConn:
        self.pool.acquire_count += 1
        self.conn = TransactionAbortFakeConn(self.pool, self.pool.acquire_count)
        self.pool.connections.append(self.conn)
        return self.conn

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> bool:
        self.pool.events.append((self.pool.acquire_count, "release"))
        return False


class TransactionAbortFakeRawPool:
    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.acquire_count = 0
        self.connections: list[TransactionAbortFakeConn] = []
        self.events: list[tuple[Any, ...]] = []

    def acquire(self, **_kwargs: Any) -> TransactionAbortFakeAcquire:
        return TransactionAbortFakeAcquire(self)


def _query_site(query: str) -> str:
    if "set_config" in query:
        return "tenant-context"
    if "pg_roles" in query:
        return "role-check"
    if "INSERT INTO rag_documents" in query:
        return "document"
    if "INSERT INTO rag_document_sources" in query:
        return "source"
    if "INSERT INTO rag_document_collections" in query:
        return "collection"
    if "INSERT INTO rag_parent_chunks" in query:
        return "parent"
    if "INSERT INTO rag_child_chunks" in query:
        return "child"
    if "INSERT INTO rag_chunk_occurrences" in query:
        return "occurrence"
    if "UPDATE rag_documents" in query:
        return "completion"
    return "other"


def _retry_test_config() -> RAGConfig:
    return cast(
        RAGConfig,
        cast(Any, RAGConfig)(
            _env_file=None,
            rag_config_toml_path="",
            rag_ingest_db_retry_attempts=2,
            rag_ingest_retry_backoff_min=0.01,
            rag_ingest_retry_backoff_max=0.01,
            rag_semantic_enabled=False,
        ),
    )


def _retry_test_chunks() -> tuple[ParentChunk, ChildChunk]:
    parent = ParentChunk(text="parent", page_start=1)
    child = ChildChunk(
        text="child",
        page=1,
        modality=Modality.TEXT,
        start_char_offset=0,
        end_char_offset=5,
        parent_id=parent.id,
        embedding=[0.1] * 1024,
    )
    return parent, child


def _ingestor_with_pool(
    raw_pool: TransactionAbortFakeRawPool,
    monkeypatch: pytest.MonkeyPatch,
) -> Ingestor:
    ingestor = Ingestor(
        config=_retry_test_config(),
        tenant_id="retry-r36-tenant",
        embedder=cast(Any, RetryTransactionEmbedder()),
    )

    async def _fake_get_pool() -> TenantScopedPool:
        return TenantScopedPool(raw_pool, "retry-r36-tenant")

    monkeypatch.setattr(ingestor, "_get_db_pool", _fake_get_pool)
    return ingestor


async def _store_once(
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[TransactionAbortFakeRawPool, IngestStats]:
    raw_pool = TransactionAbortFakeRawPool(mode)
    ingestor = _ingestor_with_pool(raw_pool, monkeypatch)
    stats = IngestStats()
    parent, child = _retry_test_chunks()
    await ingestor._store_chunks(
        parent_chunks=[parent],
        child_chunks=[child],
        title="title",
        category="general",
        knowledge_base_id=None,
        stats=stats,
    )
    return raw_pool, stats


@pytest.mark.parametrize(
    "factory",
    [
        lambda: ConnectionRefusedError("refused"),
        lambda: ConnectionResetError("reset"),
        lambda: TimeoutError("timeout"),
        lambda: _asyncpg_error("PostgresConnectionError", "closed"),
        lambda: _asyncpg_error("CannotConnectNowError", "starting"),
        lambda: _asyncpg_error("SerializationError", "40001"),
        lambda: _asyncpg_error("DeadlockDetectedError", "40P01"),
        lambda: _asyncpg_error("TooManyConnectionsError", "too many"),
    ],
)
def test_transient_db_error_classifier_accepts_bounded_retryable_errors(
    factory: Callable[[], BaseException],
) -> None:
    assert _classify_transient(factory()) is True


@pytest.mark.parametrize(
    "factory",
    [
        lambda: PermissionError("denied"),
        lambda: FileNotFoundError("missing socket path"),
        lambda: RuntimeError("generic"),
        lambda: _asyncpg_error("DataError", "bad vector"),
        lambda: _asyncpg_error("UniqueViolationError", "duplicate"),
        lambda: _asyncpg_error("InFailedSQLTransactionError", "aborted"),
    ],
)
def test_transient_db_error_classifier_rejects_permanent_or_ambiguous_errors(
    factory: Callable[[], BaseException],
) -> None:
    assert _classify_transient(factory()) is False


def _classify_transient(exc: BaseException) -> bool:
    classifier = getattr(ingest_module, "_is_transient_db_error", None)
    if not callable(classifier):
        return False
    return bool(classifier(exc))


def _asyncpg_error(name: str, message: str) -> BaseException:
    from asyncpg import exceptions

    return cast(BaseException, getattr(exceptions, name)(message))


@pytest.mark.asyncio
async def test_store_chunks_permanent_asyncpg_error_preserves_original_transaction_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from asyncpg.exceptions import DataError

    raw_pool = TransactionAbortFakeRawPool("permanent-data-error")
    ingestor = _ingestor_with_pool(raw_pool, monkeypatch)
    stats = IngestStats()
    parent, child = _retry_test_chunks()

    with pytest.raises(DataError, match="vector schema mismatch"):
        await ingestor._store_chunks(
            parent_chunks=[parent],
            child_chunks=[child],
            title="title",
            category="general",
            knowledge_base_id=None,
            stats=stats,
        )

    assert raw_pool.acquire_count == 1
    assert stats.db_retries == 0
    assert stats.chunks_stored == 0
    assert (1, "rollback") in raw_pool.events


@pytest.mark.asyncio
async def test_store_chunks_late_permanent_write_failure_does_not_count_rolled_back_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from asyncpg.exceptions import DataError

    raw_pool = TransactionAbortFakeRawPool("late-data-error-after-child")
    ingestor = _ingestor_with_pool(raw_pool, monkeypatch)
    stats = IngestStats()
    parent, child = _retry_test_chunks()

    with pytest.raises(DataError, match="occurrence schema mismatch"):
        await ingestor._store_chunks(
            parent_chunks=[parent],
            child_chunks=[child],
            title="title",
            category="general",
            knowledge_base_id=None,
            stats=stats,
        )

    assert raw_pool.acquire_count == 1
    assert stats.db_retries == 0
    assert stats.chunks_stored == 0
    assert (1, "fetch", "child") in raw_pool.events
    assert (1, "rollback") in raw_pool.events


@pytest.mark.asyncio
async def test_store_chunks_transient_asyncpg_error_retries_whole_tenant_transaction_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_pool, stats = await _store_once("transient-serialization", monkeypatch)

    assert raw_pool.acquire_count == 2
    assert stats.db_retries == 1
    assert stats.chunks_stored == 1
    assert (1, "rollback") in raw_pool.events
    assert (2, "commit-attempt") in raw_pool.events


@pytest.mark.asyncio
async def test_store_chunks_late_transient_write_failure_counts_only_committed_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_pool, stats = await _store_once("late-serialization-after-child", monkeypatch)

    assert raw_pool.acquire_count == 2
    assert stats.db_retries == 1
    assert stats.chunks_stored == 1
    assert raw_pool.events.count((1, "fetch", "child")) == 1
    assert raw_pool.events.count((2, "fetch", "child")) == 1
    assert (1, "rollback") in raw_pool.events
    assert (2, "commit-attempt") in raw_pool.events


@pytest.mark.asyncio
async def test_store_chunks_commit_failure_counts_only_committed_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_pool, stats = await _store_once("commit-serialization-once", monkeypatch)

    assert raw_pool.acquire_count == 2
    assert stats.db_retries == 1
    assert stats.chunks_stored == 1
    assert (1, "commit-attempt") in raw_pool.events
    assert (2, "commit-attempt") in raw_pool.events


@pytest.mark.asyncio
async def test_store_chunks_transient_exhaustion_keeps_last_original_cause_and_attempt_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from asyncpg.exceptions import DeadlockDetectedError

    raw_pool = TransactionAbortFakeRawPool("always-deadlock")
    ingestor = _ingestor_with_pool(raw_pool, monkeypatch)
    stats = IngestStats()
    parent, child = _retry_test_chunks()

    with pytest.raises(DeadlockDetectedError, match="deadlock attempt 2"):
        await ingestor._store_chunks(
            parent_chunks=[parent],
            child_chunks=[child],
            title="title",
            category="general",
            knowledge_base_id=None,
            stats=stats,
        )

    assert raw_pool.acquire_count == 2
    assert stats.db_retries == 1
    assert stats.chunks_stored == 0
    assert raw_pool.events.count((1, "rollback")) == 1
    assert raw_pool.events.count((2, "rollback")) == 1


@pytest.mark.asyncio
async def test_store_chunks_cancelled_error_propagates_without_retry_or_counter_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_pool = TransactionAbortFakeRawPool("cancelled")
    ingestor = _ingestor_with_pool(raw_pool, monkeypatch)
    stats = IngestStats()
    parent, child = _retry_test_chunks()

    with pytest.raises(asyncio.CancelledError, match="cancelled by caller"):
        await ingestor._store_chunks(
            parent_chunks=[parent],
            child_chunks=[child],
            title="title",
            category="general",
            knowledge_base_id=None,
            stats=stats,
        )

    assert raw_pool.acquire_count == 1
    assert stats.db_retries == 0
    assert stats.chunks_stored == 0

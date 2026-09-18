"""
Batch Processing Module

Efficient batch query handling for high-throughput scenarios.

Features:
- Concurrent query processing
- Batched embeddings
- Priority queuing
- Result aggregation
"""

import asyncio
import copy
import hashlib
import logging
import time
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from enum import Enum
from queue import PriorityQueue
from typing import Any

logger = logging.getLogger(__name__)


class Priority(Enum):
    """Query priority levels."""

    HIGH = 1
    NORMAL = 2
    LOW = 3


@dataclass
class BatchQuery:
    """A query in the batch."""

    query_id: str
    query: str
    priority: Priority = Priority.NORMAL
    metadata: dict[str, Any] = field(default_factory=dict)
    submitted_at: float = 0.0

    def __lt__(self, other: "BatchQuery") -> bool:
        return (self.priority.value, self.submitted_at) < (other.priority.value, other.submitted_at)


@dataclass
class BatchResult:
    """Result for a batched query."""

    query_id: str
    query: str
    results: list[Any]
    processing_time_ms: float
    success: bool = True
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class BatchStats:
    """Statistics for batch processing."""

    total_processed: int = 0
    successful: int = 0
    failed: int = 0
    avg_processing_time_ms: float = 0.0
    total_time_ms: float = 0.0
    throughput_qps: float = 0.0


@dataclass(frozen=True)
class BatchRetrievalConfig:
    """Configuration for canonical retrieval request coalescing."""

    enabled: bool = True
    coalesce_window_ms: int = 0

    @classmethod
    def from_rag_config(cls, config: Any) -> "BatchRetrievalConfig":
        return cls(coalesce_window_ms=int(getattr(config, "rag_batch_coalesce_window_ms", 0)))


@dataclass(frozen=True)
class BatchRetrievalGroup:
    """Queries that can share one representative retrieval."""

    representative: str
    queries: tuple[str, ...]


@dataclass(frozen=True)
class BatchRetrievalPlan:
    """Deterministic plan for a retrieval batch."""

    enabled: bool
    submitted_at_ms: float
    groups: tuple[BatchRetrievalGroup, ...]

    @property
    def coalesced_count(self) -> int:
        return sum(max(0, len(group.queries) - 1) for group in self.groups)


class EmbeddingReuseCache:
    """Small in-memory cache keyed by representative query text."""

    def __init__(self) -> None:
        self._embeddings: dict[str, list[float]] = {}

    def __len__(self) -> int:
        return len(self._embeddings)

    def get(self, query: str) -> list[float] | None:
        embedding = self._embeddings.get(query)
        return list(embedding) if embedding is not None else None

    def set(self, query: str, embedding: list[float]) -> None:
        self._embeddings[query] = list(embedding)


class BatchRetrievalPlanner:
    """Conservative, offline planner for canonical retrieval coalescing."""

    def __init__(
        self,
        config: BatchRetrievalConfig | None = None,
        *,
        embedding_cache: EmbeddingReuseCache | None = None,
        clock_ms: Callable[[], float] | None = None,
    ) -> None:
        self.config = config or BatchRetrievalConfig()
        self.embedding_cache = embedding_cache or EmbeddingReuseCache()
        self._clock_ms = clock_ms or (lambda: time.time() * 1000)

    def plan(self, queries: list[str]) -> BatchRetrievalPlan:
        submitted_at_ms = self._clock_ms()
        normalized = [query.strip() for query in queries]
        if not self.config.enabled or self.config.coalesce_window_ms <= 0:
            return BatchRetrievalPlan(
                enabled=False,
                submitted_at_ms=submitted_at_ms,
                groups=tuple(BatchRetrievalGroup(query, (query,)) for query in normalized),
            )

        groups: list[BatchRetrievalGroup] = []
        for query in normalized:
            for index, group in enumerate(groups):
                if self._can_coalesce(group.representative, query):
                    groups[index] = BatchRetrievalGroup(
                        representative=group.representative,
                        queries=(*group.queries, query),
                    )
                    break
            else:
                groups.append(BatchRetrievalGroup(representative=query, queries=(query,)))

        return BatchRetrievalPlan(
            enabled=True,
            submitted_at_ms=submitted_at_ms,
            groups=tuple(groups),
        )

    async def embed_representatives(
        self,
        plan: BatchRetrievalPlan,
        embed: Callable[[str], Awaitable[list[float]]],
    ) -> dict[str, list[float]]:
        embeddings: dict[str, list[float]] = {}
        if not plan.enabled:
            return embeddings
        for group in plan.groups:
            cached = self.embedding_cache.get(group.representative)
            if cached is None:
                cached = await embed(group.representative)
                self.embedding_cache.set(group.representative, cached)
            embeddings[group.representative] = list(cached)
        return embeddings

    def deduplicate_results(self, results: list[Any]) -> list[Any]:
        parent_counts: dict[Any, int] = {}
        document_counts: dict[Any, int] = {}
        doc_counts: dict[Any, int] = {}
        for result in results:
            parent_id = getattr(result, "parent_id", None)
            document_id = getattr(result, "document_id", None)
            doc_id = getattr(result, "doc_id", None)
            if parent_id:
                parent_counts[parent_id] = parent_counts.get(parent_id, 0) + 1
            if document_id:
                document_counts[document_id] = document_counts.get(document_id, 0) + 1
            if doc_id:
                doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1

        seen: set[tuple[str, str]] = set()
        deduped: list[Any] = []
        for result in results:
            key = self._dedupe_key(
                result,
                parent_counts=parent_counts,
                document_counts=document_counts,
                doc_counts=doc_counts,
            )
            if key in seen:
                continue
            seen.add(key)
            deduped.append(result)
        return deduped

    def clone_results_for_query(self, results: list[Any], query: str) -> list[Any]:
        cloned = copy.deepcopy(self.deduplicate_results(results))
        for result in cloned:
            metadata = getattr(result, "metadata", None)
            if isinstance(metadata, dict):
                metadata.setdefault("batch_retrieval", {})["served_query"] = query
        return cloned

    @staticmethod
    def _can_coalesce(representative: str, query: str) -> bool:
        rep_words = representative.lower().split()
        query_words = query.lower().split()
        if len(rep_words) < 2 or len(query_words) < len(rep_words):
            return False
        return query_words[: len(rep_words)] == rep_words

    @staticmethod
    def _dedupe_key(
        result: Any,
        *,
        parent_counts: dict[Any, int],
        document_counts: dict[Any, int],
        doc_counts: dict[Any, int],
    ) -> tuple[str, str]:
        parent_id = getattr(result, "parent_id", None)
        if parent_id and parent_counts.get(parent_id, 0) > 1:
            return ("parent_id", str(parent_id))
        document_id = getattr(result, "document_id", None)
        if document_id and document_counts.get(document_id, 0) > 1:
            return ("document_id", str(document_id))
        doc_id = getattr(result, "doc_id", None)
        if doc_id and doc_counts.get(doc_id, 0) > 1:
            return ("doc_id", str(doc_id))
        text = str(getattr(result, "text", "")).strip().lower()
        return ("text", hashlib.sha256(text.encode("utf-8")).hexdigest())


@dataclass
class BatchConfig:
    """Configuration for batch processing."""

    enabled: bool = True

    # Concurrency settings
    max_workers: int = 4
    max_concurrent_queries: int = 10

    # Batching settings
    batch_size: int = 10
    batch_timeout_ms: int = 100  # Wait time to collect batch

    # Queue settings
    max_queue_size: int = 1000
    enable_priority: bool = True

    # Timeout settings
    query_timeout_seconds: float = 30.0


class BatchProcessor:
    """
    Process multiple queries efficiently.

    Uses thread pool for concurrent processing with batched embeddings.
    """

    def __init__(
        self,
        retriever_fn: Callable[[str], list[Any]],
        config: BatchConfig | None = None,
        embed_batch_fn: Callable[[list[str]], list[list[float]]] | None = None,
    ):
        self.config = config or BatchConfig()
        self.retriever_fn = retriever_fn
        self.embed_batch_fn = embed_batch_fn

        self._executor = ThreadPoolExecutor(max_workers=self.config.max_workers)
        self._queue: PriorityQueue = PriorityQueue(maxsize=self.config.max_queue_size)
        self._processing = False
        self._stats = BatchStats()

    def process_batch(
        self,
        queries: list[str],
        priority: Priority = Priority.NORMAL,
    ) -> list[BatchResult]:
        """
        Process a batch of queries.

        Args:
            queries: List of query strings
            priority: Priority level for all queries

        Returns:
            List of BatchResult for each query
        """
        if not self.config.enabled:
            return self._process_sequential(queries)

        start_time = time.time()

        # Create batch queries
        batch_queries = [
            BatchQuery(
                query_id=f"q_{i}_{int(time.time() * 1000)}",
                query=q,
                priority=priority,
                submitted_at=time.time(),
            )
            for i, q in enumerate(queries)
        ]

        # Process with thread pool
        results = self._process_concurrent(batch_queries)

        # Update stats
        total_time = (time.time() - start_time) * 1000
        self._update_stats(results, total_time)

        return results

    def process_single(
        self,
        query: str,
        priority: Priority = Priority.NORMAL,
    ) -> BatchResult:
        """Process a single query."""
        results = self.process_batch([query], priority)
        return results[0]

    async def process_batch_async(
        self,
        queries: list[str],
        priority: Priority = Priority.NORMAL,
    ) -> list[BatchResult]:
        """
        Async version of batch processing.

        Args:
            queries: List of query strings
            priority: Priority level

        Returns:
            List of BatchResult
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            self._executor,
            self.process_batch,
            queries,
            priority,
        )

    def queue_query(
        self,
        query: str,
        priority: Priority = Priority.NORMAL,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """
        Queue a query for processing.

        Args:
            query: Query string
            priority: Priority level
            metadata: Additional metadata

        Returns:
            Query ID for tracking
        """
        batch_query = BatchQuery(
            query_id=f"q_{int(time.time() * 1000000)}",
            query=query,
            priority=priority,
            metadata=metadata or {},
            submitted_at=time.time(),
        )

        self._queue.put(batch_query)
        return batch_query.query_id

    def process_queue(self, max_queries: int | None = None) -> list[BatchResult]:
        """
        Process queries from the queue.

        Args:
            max_queries: Maximum queries to process

        Returns:
            List of results
        """
        queries: list[BatchQuery] = []
        max_q = max_queries or self.config.batch_size

        while not self._queue.empty() and len(queries) < max_q:
            try:
                queries.append(self._queue.get_nowait())
            except Exception:
                break

        if not queries:
            return []

        return self._process_concurrent(queries)

    def get_stats(self) -> BatchStats:
        """Get processing statistics."""
        return BatchStats(
            total_processed=self._stats.total_processed,
            successful=self._stats.successful,
            failed=self._stats.failed,
            avg_processing_time_ms=self._stats.avg_processing_time_ms,
            total_time_ms=self._stats.total_time_ms,
            throughput_qps=self._stats.throughput_qps,
        )

    def shutdown(self) -> None:
        """Shutdown the processor."""
        self._executor.shutdown(wait=True)

    def _process_sequential(self, queries: list[str]) -> list[BatchResult]:
        """Process queries sequentially."""
        results = []
        for i, query in enumerate(queries):
            start = time.time()
            try:
                result = self.retriever_fn(query)
                results.append(
                    BatchResult(
                        query_id=f"seq_{i}",
                        query=query,
                        results=result,
                        processing_time_ms=(time.time() - start) * 1000,
                    )
                )
            except Exception as e:
                results.append(
                    BatchResult(
                        query_id=f"seq_{i}",
                        query=query,
                        results=[],
                        processing_time_ms=(time.time() - start) * 1000,
                        success=False,
                        error=str(e),
                    )
                )
        return results

    def _process_concurrent(
        self,
        batch_queries: list[BatchQuery],
    ) -> list[BatchResult]:
        """Process queries concurrently."""
        results: dict[str, BatchResult] = {}

        # Submit all queries
        futures = {}
        for bq in batch_queries:
            future = self._executor.submit(self._process_single_query, bq)
            futures[future] = bq.query_id

        # Collect results
        for future in as_completed(futures, timeout=self.config.query_timeout_seconds):
            query_id = futures[future]
            try:
                completed_result = future.result()
                results[query_id] = completed_result
            except Exception as e:
                # Find original query
                original = next((bq for bq in batch_queries if bq.query_id == query_id), None)
                results[query_id] = BatchResult(
                    query_id=query_id,
                    query=original.query if original else "",
                    results=[],
                    processing_time_ms=0,
                    success=False,
                    error=str(e),
                )

        # Return in original order
        ordered_results: list[BatchResult] = []
        for bq in batch_queries:
            ordered_result = results.get(bq.query_id)
            if ordered_result is not None:
                ordered_results.append(ordered_result)
        return ordered_results

    def _process_single_query(self, batch_query: BatchQuery) -> BatchResult:
        """Process a single query from the batch."""
        start = time.time()
        try:
            results = self.retriever_fn(batch_query.query)
            return BatchResult(
                query_id=batch_query.query_id,
                query=batch_query.query,
                results=results,
                processing_time_ms=(time.time() - start) * 1000,
                metadata=batch_query.metadata,
            )
        except Exception as e:
            logger.error(f"Query failed: {batch_query.query_id}: {e}")
            return BatchResult(
                query_id=batch_query.query_id,
                query=batch_query.query,
                results=[],
                processing_time_ms=(time.time() - start) * 1000,
                success=False,
                error=str(e),
                metadata=batch_query.metadata,
            )

    def _update_stats(
        self,
        results: list[BatchResult],
        total_time_ms: float,
    ) -> None:
        """Update processing statistics."""
        successful = sum(1 for r in results if r.success)
        failed = len(results) - successful

        processing_times = [r.processing_time_ms for r in results if r.success]
        avg_time = sum(processing_times) / len(processing_times) if processing_times else 0

        self._stats.total_processed += len(results)
        self._stats.successful += successful
        self._stats.failed += failed
        self._stats.total_time_ms += total_time_ms

        # Running average
        if self._stats.total_processed > 0:
            self._stats.avg_processing_time_ms = (
                self._stats.avg_processing_time_ms * (self._stats.total_processed - len(results))
                + avg_time * len(results)
            ) / self._stats.total_processed
            self._stats.throughput_qps = self._stats.total_processed / (
                self._stats.total_time_ms / 1000
            )


class StreamingBatchProcessor:
    """
    Streaming processor for progressive result delivery.

    Yields results as they become available.
    """

    def __init__(
        self,
        retriever_fn: Callable[[str], list[Any]],
        config: BatchConfig | None = None,
    ):
        self.config = config or BatchConfig()
        self.retriever_fn = retriever_fn
        self._executor = ThreadPoolExecutor(max_workers=self.config.max_workers)

    def stream_batch(
        self,
        queries: list[str],
    ):
        """
        Stream results as they complete.

        Yields:
            BatchResult as each query completes
        """
        batch_queries = [
            BatchQuery(
                query_id=f"stream_{i}",
                query=q,
                submitted_at=time.time(),
            )
            for i, q in enumerate(queries)
        ]

        futures = {self._executor.submit(self._process_query, bq): bq for bq in batch_queries}

        for future in as_completed(futures, timeout=self.config.query_timeout_seconds):
            try:
                result = future.result()
                yield result
            except Exception as e:
                bq = futures[future]
                yield BatchResult(
                    query_id=bq.query_id,
                    query=bq.query,
                    results=[],
                    processing_time_ms=0,
                    success=False,
                    error=str(e),
                )

    async def stream_batch_async(
        self,
        queries: list[str],
    ):
        """
        Async streaming of batch results.

        Yields:
            BatchResult as each query completes
        """
        loop = asyncio.get_event_loop()

        batch_queries = [
            BatchQuery(
                query_id=f"async_{i}",
                query=q,
                submitted_at=time.time(),
            )
            for i, q in enumerate(queries)
        ]

        # Create async tasks
        tasks = [
            loop.run_in_executor(self._executor, self._process_query, bq) for bq in batch_queries
        ]

        for coro in asyncio.as_completed(tasks):
            try:
                result = await coro
                yield result
            except Exception as e:
                yield BatchResult(
                    query_id="error",
                    query="",
                    results=[],
                    processing_time_ms=0,
                    success=False,
                    error=str(e),
                )

    def _process_query(self, batch_query: BatchQuery) -> BatchResult:
        """Process a single query."""
        start = time.time()
        try:
            results = self.retriever_fn(batch_query.query)
            return BatchResult(
                query_id=batch_query.query_id,
                query=batch_query.query,
                results=results,
                processing_time_ms=(time.time() - start) * 1000,
            )
        except Exception as e:
            return BatchResult(
                query_id=batch_query.query_id,
                query=batch_query.query,
                results=[],
                processing_time_ms=(time.time() - start) * 1000,
                success=False,
                error=str(e),
            )

    def shutdown(self) -> None:
        """Shutdown the processor."""
        self._executor.shutdown(wait=True)


def create_batch_processor(
    retriever_fn: Callable[[str], list[Any]],
    config: BatchConfig | None = None,
    streaming: bool = False,
):
    """Factory function to create a batch processor."""
    if streaming:
        return StreamingBatchProcessor(retriever_fn, config)
    return BatchProcessor(retriever_fn, config)

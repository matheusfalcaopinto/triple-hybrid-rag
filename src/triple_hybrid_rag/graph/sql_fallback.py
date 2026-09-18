"""
SQL fallback for graph search when PuppyGraph is unavailable.

Provides direct PostgreSQL-based entity and relation queries against
the ``rag_entities``, ``rag_relations``, and ``rag_entity_mentions`` tables
so that graph-aware retrieval works without a dedicated graph store.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime
from typing import Any, Protocol
from uuid import NAMESPACE_URL, UUID, uuid5

import asyncpg

from triple_hybrid_rag.config import RAGConfig, get_settings
from triple_hybrid_rag.tenant import TenantScopedPool
from triple_hybrid_rag.types import Modality, SearchChannel, SearchResult

logger = logging.getLogger(__name__)


class SQLGraphFallbackError(RuntimeError):
    """Raised when SQL graph fallback cannot complete a tenant-scoped query."""


class SQLGraphFallbackTimeoutError(SQLGraphFallbackError):
    """Raised when SQL graph fallback exceeds its configured timeout."""


_GRAPH_CHUNKS_SELECT = """
    WITH matched_mentions AS (
        SELECT * FROM rag_entity_mentions
        WHERE entity_id = ANY($1::uuid[]) AND tenant_id = $2
    )
    SELECT c.child_id, c.parent_id, c.document_id, c.text, c.page, c.modality,
           c.occurrence_id, c.metadata, c.source_uri, c.source_uris,
           c.content_hash, c.file_name, c.title, c.page_start, c.page_end,
           c.char_start, c.char_end, COUNT(DISTINCT em.entity_id) AS match_count
    FROM matched_mentions em
    JOIN rag_retrieval_occurrences c
      ON c.child_id = em.child_chunk_id AND em.tenant_id = c.tenant_id
     AND (
          (em.occurrence_id IS NOT NULL AND c.occurrence_id = em.occurrence_id)
          OR (
              em.occurrence_id IS NULL
              AND em.document_id IS NOT NULL
              AND em.document_id = c.document_id
              AND (em.parent_chunk_id IS NULL OR em.parent_chunk_id = c.parent_id)
          )
     )
    JOIN rag_documents d
      ON d.tenant_id = c.tenant_id AND d.id = c.document_id
    WHERE c.tenant_id = $2
      AND COALESCE(d.metadata #>> '{obsidian,stale}', 'false') != 'true'
      AND ($4::text IS NULL OR EXISTS (
          SELECT 1 FROM rag_document_collections dc
          WHERE dc.tenant_id = c.tenant_id AND dc.document_id = c.document_id
            AND dc.collection = $4
      ))
    GROUP BY c.child_id, c.parent_id, c.document_id, c.text, c.page, c.modality,
             c.occurrence_id, c.metadata, c.source_uri, c.source_uris,
             c.content_hash, c.file_name, c.title, c.page_start, c.page_end,
             c.char_start, c.char_end
    ORDER BY match_count DESC, c.document_id, c.child_id, c.occurrence_id NULLS FIRST
    LIMIT $3
"""


class GraphProjectionProvider(Protocol):
    """Protocol for event projection into the graph.

    Implementations provide a ``project_event(event, tenant_id)`` coroutine
    that persists a graph-relevant event into the underlying graph projection
    layer (e.g., an asynchronous materialised view or event-sourced edge).
    """

    async def project_event(self, event: Any, tenant_id: str) -> None: ...

    def search_projections(
        self,
        keywords: list[str],
        *,
        tenant_id: str,
        topic_id: str,
        visible_only: bool = True,
        limit: int = 50,
    ) -> tuple[Any, ...]: ...


def _rows_to_search_results(
    rows: list[Any],
    entities_or_keywords: list[Any],
    *,
    temporal_decay_policy: Any | None = None,
    temporal_decay_reference_timestamp: Any | None = None,
) -> list[SearchResult]:
    """Convert raw SQL graph rows into search results with optional decay."""

    results: list[SearchResult] = []
    for row in rows:
        modality_val = row.get("modality", "text")
        try:
            modality = Modality(modality_val)
        except ValueError:
            modality = Modality.TEXT

        result = SearchResult(
            chunk_id=row["child_id"],
            occurrence_id=row.get("occurrence_id"),
            parent_id=row["parent_id"],
            document_id=row["document_id"],
            text=row["text"],
            page=row.get("page"),
            modality=modality,
            source_channel=SearchChannel.GRAPH,
        )
        metadata = row.get("metadata") or {}
        if isinstance(metadata, str):
            metadata = json.loads(metadata)
        if isinstance(metadata, dict):
            result.metadata.update(metadata)
        for key in (
            "source_uri",
            "source_uris",
            "content_hash",
            "file_name",
            "title",
            "page_start",
            "page_end",
            "char_start",
            "char_end",
        ):
            if row.get(key) is not None:
                result.metadata[key] = row[key]
        if result.occurrence_id is not None:
            result.metadata["occurrence_id"] = str(result.occurrence_id)
        if row.get("title"):
            result.title = str(row["title"])

        match_count = float(row.get("match_count", 1))
        result.graph_score = match_count / max(len(entities_or_keywords), 1)
        _apply_temporal_decay_metadata(
            result,
            temporal_decay_policy=temporal_decay_policy,
            reference_timestamp=temporal_decay_reference_timestamp,
        )
        results.append(result)

    return results


def _apply_temporal_decay_metadata(
    result: SearchResult,
    *,
    temporal_decay_policy: Any | None,
    reference_timestamp: Any | None,
) -> None:
    if (
        temporal_decay_policy is None
        or not getattr(temporal_decay_policy, "enabled", False)
        or not isinstance(reference_timestamp, datetime)
    ):
        return
    information_type = result.metadata.get("information_type")
    fact_timestamp = result.metadata.get("t_valid")
    if not isinstance(information_type, str) or not isinstance(fact_timestamp, datetime):
        return

    original_score = float(result.graph_score or 0.0)
    try:
        decayed_score = temporal_decay_policy.decayed_confidence(
            confidence=original_score,
            information_type=information_type,
            fact_timestamp=fact_timestamp,
            reference_timestamp=reference_timestamp,
        )
    except ValueError:
        logger.debug("Temporal decay application skipped for result", exc_info=True)
        return

    result.graph_score = decayed_score
    result.metadata["temporal_decay"] = {
        "enabled": True,
        "information_type": information_type,
        "fact_timestamp": fact_timestamp.isoformat(),
        "reference_timestamp": reference_timestamp.isoformat(),
        "original_graph_score": original_score,
        "decayed_graph_score": decayed_score,
    }


def _projection_to_search_result(
    projection: Any,
    *,
    temporal_decay_policy: Any | None = None,
    temporal_decay_reference_timestamp: Any | None = None,
) -> SearchResult:
    metadata = dict(getattr(projection, "metadata", {}) or {})
    graph_query_metadata = getattr(projection, "graph_query_metadata", {})
    if isinstance(graph_query_metadata, dict):
        metadata.update(graph_query_metadata)
    else:
        metadata.update(dict(graph_query_metadata))
    metadata.setdefault("source", "graph_fact_projection")
    metadata.setdefault("provider", "event-sourced-graph")

    key_parts = (str(projection.tenant_id), str(projection.topic_id), str(projection.fact_id))
    stable_id = uuid5(NAMESPACE_URL, ":".join(("graph_fact_projection", *key_parts)))
    result = SearchResult(
        chunk_id=stable_id,
        parent_id=stable_id,
        document_id=stable_id,
        text=" ".join(
            (
                str(getattr(projection, "subject", "")),
                str(getattr(projection, "predicate", "")),
                str(getattr(projection, "object_value", "")),
            )
        ).strip(),
        modality=Modality.TEXT,
        source_channel=SearchChannel.GRAPH,
    )
    result.graph_score = float(getattr(projection, "confidence", 1.0))
    result.metadata.update(metadata)
    _apply_temporal_decay_metadata(
        result,
        temporal_decay_policy=temporal_decay_policy,
        reference_timestamp=temporal_decay_reference_timestamp,
    )
    return result


class SQLGraphFallback:
    """SQL-based graph traversal using ``rag_entities`` and ``rag_relations``.

    This fallback activates when the dedicated graph store (PuppyGraph or
    Neo4j) is unavailable, providing best-effort entity and relation lookups
    directly against the PostgreSQL tables populated during ingestion.

    The class does **not** own the connection pool — callers are responsible
    for pool lifecycle.  Call ``close()`` to release any adapter-local state.
    """

    def __init__(
        self,
        pool: asyncpg.Pool,
        *,
        event_projection_provider: GraphProjectionProvider | None = None,
        temporal_decay_policy: Any | None = None,
        config: RAGConfig | None = None,
    ) -> None:
        """
        Args:
            pool: Shared asyncpg connection pool.
            event_projection_provider: Optional provider for projecting events
                into the graph layer.
            temporal_decay_policy: Optional temporal decay policy for
                time-weighted confidence scoring.
            config: RAG configuration. Defaults to ``get_settings()``.
        """
        self.pool = pool
        self._event_projection_provider = event_projection_provider
        self._temporal_decay_policy = temporal_decay_policy
        self._config = config or get_settings()
        self._timeout: float = self._config.rag_sql_fallback_timeout_seconds
        self._closed = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def close(self) -> None:
        """Release adapter-local state.

        The shared connection pool is **not** closed — it is owned by the
        caller.  This method exists so that ``SQLGraphFallback`` can be used
        with context managers and resource-cleanup orchestrators that expect
        an ``async def close()`` seam.
        """
        if not self._closed:
            self._event_projection_provider = None
            self._temporal_decay_policy = None
            self._closed = True
            logger.debug("SQLGraphFallback closed")

    # ------------------------------------------------------------------
    # Public query methods
    # ------------------------------------------------------------------

    async def search_by_keywords(
        self,
        keywords: list[str],
        tenant_id: str,
        limit: int = 50,
        *,
        collection: str | None = None,
        timeout_seconds: float | None = None,
    ) -> list[SearchResult]:
        """Search for chunks that mention entities matching *keywords*.

        Args:
            keywords: List of search terms (matched via ``ILIKE`` against
                entity ``name`` and ``canonical_name``).
            tenant_id: Tenant scope.
            limit: Maximum results to return.

        Returns:
            List of ``SearchResult`` objects with ``graph_score`` set to the
            proportion of matching keywords per result.
        """
        tenant_pool = TenantScopedPool(self.pool).for_tenant(tenant_id)
        if self._closed:
            raise SQLGraphFallbackError("search_by_keywords called on closed SQLGraphFallback")
        if not keywords:
            return []

        patterns = [f"%{kw}%" for kw in keywords]
        try:
            async with self._timeout_scope(timeout_seconds):
                async with tenant_pool.acquire() as conn:
                    entities = await conn.fetch(
                        """
                        SELECT id, name
                        FROM rag_entities
                        WHERE tenant_id = $1
                          AND (
                            name ILIKE ANY($2::text[])
                            OR canonical_name ILIKE ANY($2::text[])
                          )
                        LIMIT $3
                        """,
                        tenant_id,
                        patterns,
                        limit,
                    )

                    if not entities:
                        return []

                    entity_ids = [row["id"] for row in entities]

                    rows = await conn.fetch(
                        _GRAPH_CHUNKS_SELECT,
                        entity_ids,
                        tenant_id,
                        limit,
                        collection,
                    )
        except PermissionError:
            raise
        except TimeoutError as exc:
            raise SQLGraphFallbackTimeoutError(
                f"search_by_keywords timed out after {self._timeout}s"
            ) from exc
        except Exception as exc:
            raise SQLGraphFallbackError(
                f"search_by_keywords failed for tenant={tenant_id}"
            ) from exc

        return self._build_results(rows, keywords)

    async def traverse_relations(
        self,
        entity_ids: list[UUID],
        tenant_id: str,
        limit: int = 50,
        *,
        max_depth: int = 1,
        timeout_seconds: float | None = None,
    ) -> list[UUID]:
        """Return related entity IDs reachable from *entity_ids* via relations.

        Args:
            entity_ids: Source entity UUIDs.
            tenant_id: Tenant scope.
            limit: Maximum related entities to return.

        Returns:
            Distinct ``object_entity_id`` values from published ``rag_relations``.
        """
        tenant_pool = TenantScopedPool(self.pool).for_tenant(tenant_id)
        if self._closed:
            raise SQLGraphFallbackError("traverse_relations called on closed SQLGraphFallback")
        if not entity_ids:
            return []

        try:
            async with self._timeout_scope(timeout_seconds):
                async with tenant_pool.acquire() as conn:
                    bounded_depth = max(1, int(max_depth))
                    rows = await conn.fetch(
                        """
                        WITH RECURSIVE relation_walk(related_id, depth, path) AS (
                            SELECT r.object_entity_id AS related_id,
                                   1 AS depth,
                                   ARRAY[r.subject_entity_id, r.object_entity_id] AS path
                            FROM rag_relations r
                            WHERE r.tenant_id = $1
                              AND r.subject_entity_id = ANY($2::uuid[])
                              AND COALESCE(r.metadata #>> '{obsidian,stale}', 'false') != 'true'
                            UNION ALL
                            SELECT r.object_entity_id AS related_id,
                                   relation_walk.depth + 1 AS depth,
                                   relation_walk.path || r.object_entity_id AS path
                            FROM relation_walk
                            JOIN rag_relations r
                              ON r.tenant_id = $1
                             AND r.subject_entity_id = relation_walk.related_id
                            WHERE relation_walk.depth < $4
                              AND COALESCE(r.metadata #>> '{obsidian,stale}', 'false') != 'true'
                              AND NOT r.object_entity_id = ANY(relation_walk.path)
                        )
                        SELECT DISTINCT related_id
                        FROM relation_walk
                        LIMIT $3
                        """,
                        tenant_id,
                        entity_ids,
                        limit,
                        bounded_depth,
                    )
        except PermissionError:
            raise
        except TimeoutError as exc:
            raise SQLGraphFallbackTimeoutError(
                f"traverse_relations timed out after {self._timeout}s"
            ) from exc
        except Exception as exc:
            raise SQLGraphFallbackError(
                f"traverse_relations failed for tenant={tenant_id}"
            ) from exc

        return [row["related_id"] for row in rows]

    async def find_related_chunks(
        self,
        keywords: list[str],
        tenant_id: str,
        limit: int = 50,
        topic_id: str | None = None,
        temporal_decay_reference_timestamp: Any | None = None,
        *,
        collection: str | None = None,
        timeout_seconds: float | None = None,
    ) -> list[SearchResult]:
        """Find chunks related to keyword-matched entities and their neighbours.

        This is the primary entry point for SQL graph retrieval.  It first
        resolves entities matching *keywords*, expands to related entities via
        ``traverse_relations``, then returns chunks associated with the
        combined entity set.

        Args:
            keywords: Search terms to match against entity names.
            tenant_id: Tenant scope.
            limit: Maximum results to return.
            topic_id: Optional topic filter (reserved for future use).
            temporal_decay_reference_timestamp: If provided, applies temporal
                decay to graph scores when a ``temporal_decay_policy`` was
                supplied at construction time.

        Returns:
            List of scored ``SearchResult`` objects.
        """
        tenant_pool = TenantScopedPool(self.pool).for_tenant(tenant_id)
        if self._closed:
            raise SQLGraphFallbackError("find_related_chunks called on closed SQLGraphFallback")
        if not keywords:
            return []

        if topic_id and collection is None and self._event_projection_provider is not None:
            projected_results = self._search_event_projection(
                keywords,
                tenant_id=tenant_id,
                topic_id=topic_id,
                limit=limit,
                temporal_decay_reference_timestamp=temporal_decay_reference_timestamp,
            )
            if projected_results is not None:
                return projected_results

        patterns = [f"%{kw}%" for kw in keywords]

        try:
            async with self._timeout_scope(timeout_seconds):
                async with tenant_pool.acquire() as conn:
                    entities = await conn.fetch(
                        """
                        SELECT id
                        FROM rag_entities
                        WHERE tenant_id = $1
                          AND (
                            name ILIKE ANY($2::text[])
                            OR canonical_name ILIKE ANY($2::text[])
                          )
                        LIMIT $3
                        """,
                        tenant_id,
                        patterns,
                        limit,
                    )

                    if not entities:
                        return []

                    entity_ids = [row["id"] for row in entities]

        except PermissionError:
            raise
        except TimeoutError as exc:
            raise SQLGraphFallbackTimeoutError(
                f"find_related_chunks entity lookup timed out after {self._timeout}s"
            ) from exc
        except Exception as exc:
            raise SQLGraphFallbackError(
                f"find_related_chunks entity lookup failed for tenant={tenant_id}"
            ) from exc

        related_ids = await self.traverse_relations(
            entity_ids, tenant_id, limit=limit, timeout_seconds=timeout_seconds
        )
        all_ids: list[UUID] = list({*entity_ids, *related_ids})
        if not all_ids:
            return await self.search_by_keywords(
                keywords,
                tenant_id,
                limit=limit,
                collection=collection,
                timeout_seconds=timeout_seconds,
            )

        return await self._chunks_for_entity_ids(
            all_ids,
            tenant_id,
            limit,
            collection=collection,
            temporal_decay_reference_timestamp=temporal_decay_reference_timestamp,
            timeout_seconds=timeout_seconds,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _chunks_for_entity_ids(
        self,
        entity_ids: list[UUID],
        tenant_id: str,
        limit: int,
        *,
        temporal_decay_reference_timestamp: Any | None = None,
        collection: str | None = None,
        timeout_seconds: float | None = None,
    ) -> list[SearchResult]:
        """Fetch chunks that mention any of *entity_ids*."""
        tenant_pool = TenantScopedPool(self.pool).for_tenant(tenant_id)
        try:
            async with self._timeout_scope(timeout_seconds):
                async with tenant_pool.acquire() as conn:
                    rows = await conn.fetch(
                        _GRAPH_CHUNKS_SELECT,
                        entity_ids,
                        tenant_id,
                        limit,
                        collection,
                    )
        except PermissionError:
            raise
        except TimeoutError as exc:
            raise SQLGraphFallbackTimeoutError(
                f"_chunks_for_entity_ids timed out after {self._timeout}s"
            ) from exc
        except Exception as exc:
            raise SQLGraphFallbackError(
                f"_chunks_for_entity_ids failed for tenant={tenant_id}"
            ) from exc

        return self._build_results(
            rows,
            entity_ids,
            temporal_decay_reference_timestamp=temporal_decay_reference_timestamp,
        )

    def _build_results(
        self,
        rows: list[asyncpg.Record],
        entities_or_keywords: list[Any],
        *,
        temporal_decay_reference_timestamp: Any | None = None,
    ) -> list[SearchResult]:
        """Convert raw DB rows into ``SearchResult`` objects.

        Args:
            rows: Records from a ``rag_child_chunks`` join query.
            entities_or_keywords: Used to compute the normalised graph score
                (match count / max(len(...), 1)).

        Returns:
            List of scored ``SearchResult`` objects.
        """
        return _rows_to_search_results(
            rows,
            entities_or_keywords,
            temporal_decay_policy=self._temporal_decay_policy,
            temporal_decay_reference_timestamp=temporal_decay_reference_timestamp,
        )

    def _search_event_projection(
        self,
        keywords: list[str],
        *,
        tenant_id: str,
        topic_id: str,
        limit: int,
        temporal_decay_reference_timestamp: Any | None = None,
    ) -> list[SearchResult] | None:
        provider = self._event_projection_provider
        search_projections = getattr(provider, "search_projections", None)
        if search_projections is None:
            return None
        try:
            projections = search_projections(
                keywords,
                tenant_id=tenant_id,
                topic_id=topic_id,
                visible_only=True,
                limit=limit,
            )
        except TypeError:
            logger.debug("Event projection provider does not support graph search")
            return None

        return [
            _projection_to_search_result(
                projection,
                temporal_decay_policy=self._temporal_decay_policy,
                temporal_decay_reference_timestamp=temporal_decay_reference_timestamp,
            )
            for projection in projections
        ]

    def _timeout_scope(self, timeout_seconds: float | None = None) -> asyncio.Timeout:
        """Return an ``asyncio.timeout`` context manager for the configured timeout.

        Returns ``asyncio.timeout(None)`` (no timeout) when the configured
        value is ``<= 0``, so that callers can disable the timeout explicitly.
        """
        timeout = self._timeout if timeout_seconds is None else timeout_seconds
        if timeout <= 0:
            return asyncio.timeout(None)  # type: ignore[arg-type]
        return asyncio.timeout(timeout)

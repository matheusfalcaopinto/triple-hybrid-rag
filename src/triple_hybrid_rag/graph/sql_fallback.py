"""
SQL fallback for graph search when PuppyGraph is unavailable.

Provides direct PostgreSQL-based entity and relation queries against
the ``rag_entities``, ``rag_relations``, and ``rag_entity_mentions`` tables
so that graph-aware retrieval works without a dedicated graph store.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Protocol
from uuid import UUID

import asyncpg

from triple_hybrid_rag.config import RAGConfig, get_settings
from triple_hybrid_rag.types import Modality, SearchChannel, SearchResult

logger = logging.getLogger(__name__)


class GraphProjectionProvider(Protocol):
    """Protocol for event projection into the graph.

    Implementations provide a ``project_event(event, tenant_id)`` coroutine
    that persists a graph-relevant event into the underlying graph projection
    layer (e.g., an asynchronous materialised view or event-sourced edge).
    """

    async def project_event(self, event: Any, tenant_id: str) -> None: ...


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
        if self._closed:
            logger.warning("search_by_keywords called on closed SQLGraphFallback")
            return []
        if not keywords:
            return []

        patterns = [f"%{kw}%" for kw in keywords]
        try:
            async with self._timeout_scope():
                async with self.pool.acquire() as conn:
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
                        """
                        SELECT
                            c.id as child_id,
                            c.parent_id,
                            c.document_id,
                            c.text,
                            c.page,
                            c.modality,
                            COUNT(em.entity_id) as match_count
                        FROM rag_entity_mentions em
                        JOIN rag_child_chunks c ON c.id = em.child_chunk_id
                        WHERE em.entity_id = ANY($1::uuid[])
                          AND c.tenant_id = $2
                        GROUP BY c.id
                        ORDER BY match_count DESC
                        LIMIT $3
                        """,
                        entity_ids,
                        tenant_id,
                        limit,
                    )
        except TimeoutError:
            logger.error("search_by_keywords timed out after %ss", self._timeout)
            return []
        except Exception:
            logger.exception("search_by_keywords failed for tenant=%s", tenant_id)
            return []

        return self._build_results(rows, keywords)

    async def traverse_relations(
        self,
        entity_ids: list[UUID],
        tenant_id: str,
        limit: int = 50,
    ) -> list[UUID]:
        """Return related entity IDs reachable from *entity_ids* via relations.

        Args:
            entity_ids: Source entity UUIDs.
            tenant_id: Tenant scope.
            limit: Maximum related entities to return.

        Returns:
            Distinct ``object_entity_id`` values from ``rag_relations``.
        """
        if self._closed:
            logger.warning("traverse_relations called on closed SQLGraphFallback")
            return []
        if not entity_ids:
            return []

        try:
            async with self._timeout_scope():
                async with self.pool.acquire() as conn:
                    rows = await conn.fetch(
                        """
                        SELECT DISTINCT object_entity_id as related_id
                        FROM rag_relations
                        WHERE tenant_id = $1 AND subject_entity_id = ANY($2::uuid[])
                        LIMIT $3
                        """,
                        tenant_id,
                        entity_ids,
                        limit,
                    )
        except TimeoutError:
            logger.error("traverse_relations timed out after %ss", self._timeout)
            return []
        except Exception:
            logger.exception("traverse_relations failed for tenant=%s", tenant_id)
            return []

        return [row["related_id"] for row in rows]

    async def find_related_chunks(
        self,
        keywords: list[str],
        tenant_id: str,
        limit: int = 50,
        topic_id: str | None = None,
        temporal_decay_reference_timestamp: Any | None = None,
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
        if self._closed:
            logger.warning("find_related_chunks called on closed SQLGraphFallback")
            return []
        if not keywords:
            return []

        patterns = [f"%{kw}%" for kw in keywords]

        try:
            async with self._timeout_scope():
                async with self.pool.acquire() as conn:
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

        except TimeoutError:
            logger.error("find_related_chunks entity lookup timed out after %ss", self._timeout)
            return []
        except Exception:
            logger.exception("find_related_chunks entity lookup failed for tenant=%s", tenant_id)
            return []

        related_ids = await self.traverse_relations(entity_ids, tenant_id, limit=limit)
        all_ids: list[UUID] = list({*entity_ids, *related_ids})
        if not all_ids:
            return await self.search_by_keywords(keywords, tenant_id, limit=limit)

        results = await self._chunks_for_entity_ids(all_ids, tenant_id, limit)

        # Apply temporal decay scores if configured
        if (
            temporal_decay_reference_timestamp is not None
            and self._temporal_decay_policy is not None
        ):
            policy = self._temporal_decay_policy
            if getattr(policy, "enabled", False):
                for r in results:
                    factor = getattr(policy, "decay_factor", None)
                    if factor is not None:
                        try:
                            decay = factor(
                                information_type="structural",
                                fact_timestamp=temporal_decay_reference_timestamp,
                                reference_timestamp=temporal_decay_reference_timestamp,
                            )
                            r.graph_score *= decay
                        except Exception:
                            logger.debug("Temporal decay application skipped for result")

        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _chunks_for_entity_ids(
        self,
        entity_ids: list[UUID],
        tenant_id: str,
        limit: int,
    ) -> list[SearchResult]:
        """Fetch chunks that mention any of *entity_ids*."""
        try:
            async with self._timeout_scope():
                async with self.pool.acquire() as conn:
                    rows = await conn.fetch(
                        """
                        SELECT
                            c.id as child_id,
                            c.parent_id,
                            c.document_id,
                            c.text,
                            c.page,
                            c.modality,
                            COUNT(em.entity_id) as match_count
                        FROM rag_entity_mentions em
                        JOIN rag_child_chunks c ON c.id = em.child_chunk_id
                        WHERE em.entity_id = ANY($1::uuid[])
                          AND c.tenant_id = $2
                        GROUP BY c.id
                        ORDER BY match_count DESC
                        LIMIT $3
                        """,
                        entity_ids,
                        tenant_id,
                        limit,
                    )
        except TimeoutError:
            logger.error("_chunks_for_entity_ids timed out after %ss", self._timeout)
            return []
        except Exception:
            logger.exception("_chunks_for_entity_ids failed for tenant=%s", tenant_id)
            return []

        return self._build_results(rows, entity_ids)

    def _build_results(
        self,
        rows: list[asyncpg.Record],
        entities_or_keywords: list[Any],
    ) -> list[SearchResult]:
        """Convert raw DB rows into ``SearchResult`` objects.

        Args:
            rows: Records from a ``rag_child_chunks`` join query.
            entities_or_keywords: Used to compute the normalised graph score
                (match count / max(len(...), 1)).

        Returns:
            List of scored ``SearchResult`` objects.
        """
        results: list[SearchResult] = []
        for row in rows:
            modality_val = row.get("modality", "text")
            try:
                modality = Modality(modality_val)
            except ValueError:
                modality = Modality.TEXT

            result = SearchResult(
                chunk_id=row["child_id"],
                parent_id=row["parent_id"],
                document_id=row["document_id"],
                text=row["text"],
                page=row.get("page"),
                modality=modality,
                source_channel=SearchChannel.GRAPH,
            )
            match_count = float(row.get("match_count", 1))
            result.graph_score = match_count / max(len(entities_or_keywords), 1)
            results.append(result)

        return results

    def _timeout_scope(self) -> asyncio.Timeout:
        """Return an ``asyncio.timeout`` context manager for the configured timeout.

        Returns ``asyncio.timeout(None)`` (no timeout) when the configured
        value is ``<= 0``, so that callers can disable the timeout explicitly.
        """
        if self._timeout <= 0:
            return asyncio.timeout(None)  # type: ignore[arg-type]
        return asyncio.timeout(self._timeout)

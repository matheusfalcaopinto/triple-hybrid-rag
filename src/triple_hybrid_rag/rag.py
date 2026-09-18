"""
High-level RAG orchestrator for ingestion and retrieval.

This class wires together:
- Hierarchical chunking
- Multimodal embeddings
- Lexical + semantic + graph retrieval
- Optional entity/relation extraction (NER/RE)
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import asyncpg

from triple_hybrid_rag.config import RAGConfig, get_settings
from triple_hybrid_rag.core import (
    EntityRelationExtractor,
    GraphEntityStore,
    HierarchicalChunker,
    QueryPlanner,
    RRFFusion,
    get_embedder,
)
from triple_hybrid_rag.core.reranker import get_reranker
from triple_hybrid_rag.graph.puppygraph import CanonicalGraphWriter, PuppyGraphClient
from triple_hybrid_rag.graph.queued_writer import create_canonical_graph_writer
from triple_hybrid_rag.ingestion import service as ingestion_service
from triple_hybrid_rag.retrieval import service as retrieval_service
from triple_hybrid_rag.tenant import TenantScopedPool
from triple_hybrid_rag.types import (
    ChildChunk,
    IngestionResult,
    IngestionStatus,
    Modality,
    ParentChunk,
    QueryPlan,
    RetrievalResult,
    SearchChannel,
    SearchResult,
)

logger = logging.getLogger(__name__)


class RAG:
    """
    Orchestrates ingestion and retrieval across all three channels.

    Notes:
        - File ingestion currently supports plain text files only.
        - Entity extraction is optional and controlled by config.
    """

    def __init__(self, config: RAGConfig | None = None, pool: Any | None = None) -> None:
        self.config = config or get_settings()
        self.chunker = HierarchicalChunker(self.config)
        self.embedder = get_embedder(self.config)
        self.query_planner = QueryPlanner(self.config)
        self.fusion = RRFFusion(self.config)
        self.reranker = get_reranker(self.config)
        canonical_writer = (
            create_canonical_graph_writer(pool, self.config) if pool is not None else None
        )
        self.graph_client: PuppyGraphClient | None = _build_legacy_puppygraph_client(
            self.config, canonical_writer=canonical_writer
        )
        self.entity_extractor = EntityRelationExtractor(self.config)
        self.entity_store = GraphEntityStore(self.config, pool=pool)
        self._pool: asyncpg.Pool | None = pool
        self._owns_pool = pool is None

    async def _get_pool(self) -> asyncpg.Pool:
        if self._pool is None:
            self._pool = await asyncpg.create_pool(
                self.config.database_url,
                min_size=1,
                max_size=self.config.database_pool_size,
            )
            self._owns_pool = True
            self.entity_store._pool = self._pool
            self.entity_store._owns_pool = False
            if self.graph_client is not None:
                self.graph_client.set_canonical_writer(
                    create_canonical_graph_writer(self._pool, self.config)
                )
        return self._pool

    async def close(self) -> None:
        if self._pool is not None and self._owns_pool:
            await self._pool.close()
        self._pool = None
        self._owns_pool = True
        await self.embedder.close()
        await self.query_planner.close()
        await self.reranker.close()
        if self.graph_client is not None:
            await self.graph_client.close()
        await self.entity_store.close()

    async def ingest(
        self,
        file_path: str,
        tenant_id: str = "default",
        collection: str = "general",
        title: str | None = None,
    ) -> IngestionResult:
        """
        Ingest a file into Postgres and optionally run entity extraction.

        Returns an IngestionResult describing stored rows.
        """
        path = Path(file_path).expanduser().resolve()
        service = ingestion_service.CanonicalIngestionService(
            tenant_id=tenant_id,
            collection=collection,
            config=self.config,
            pool=self._pool,
        )
        try:
            result = await service.ingest_file(
                ingestion_service.IngestionServiceRequest(
                    file_path=path,
                    tenant_id=tenant_id,
                    collection=collection,
                    title=title,
                )
            )
            return _legacy_ingestion_result(result)
        finally:
            await service.close()

    async def retrieve(
        self,
        query: str,
        tenant_id: str = "default",
        collection: str | None = None,
        top_k: int | None = None,
    ) -> RetrievalResult:
        """
        Run triple-hybrid retrieval (lexical + semantic + graph) and fuse results.
        """
        pool = await self._get_pool()

        async def lexical_search(search_query: str, top_k: int = 10) -> list[SearchResult]:
            return await _lexical_search(pool, tenant_id, search_query, top_k, collection)

        async def semantic_search(search_query: str, top_k: int = 10) -> list[SearchResult]:
            embedding = await retrieval_service._embed_query(self.embedder, search_query)
            return await _semantic_search(pool, tenant_id, embedding, top_k, collection)

        service = retrieval_service.CanonicalRetrievalService(
            config=self.config,
            pool=pool,
            embedder=self.embedder,
            query_planner=self.query_planner,
            fusion=self.fusion,
            reranker=self.reranker,
            semantic_search_fn=semantic_search,
            lexical_search_fn=lexical_search,
        )
        try:
            return await service.retrieve(
                retrieval_service.RetrievalServiceRequest(
                    query=query,
                    tenant_id=tenant_id,
                    collection=collection,
                    top_k=top_k,
                )
            )
        finally:
            close = getattr(service, "close", None)
            if close is not None:
                await close()

    async def _graph_search(self, plan: QueryPlan, tenant_id: str) -> list[SearchResult]:
        if not self.config.rag_graph_enabled:
            return []
        pool = await self._get_pool()
        service = retrieval_service.CanonicalRetrievalService(
            config=self.config,
            pool=pool,
            query_planner=self.query_planner,
        )
        try:
            return await service._graph_candidates(
                plan,
                plan.original_query or " ".join(plan.keywords),
                tenant_id,
            )
        finally:
            await service.close()


def _build_legacy_puppygraph_client(
    config: RAGConfig, *, canonical_writer: CanonicalGraphWriter | None
) -> PuppyGraphClient | None:
    graph_store_provider = str(getattr(config, "rag_graph_store_provider", "") or "").lower()
    graph_backend = str(getattr(config, "rag_graph_backend", "") or "").lower()
    if graph_store_provider == "puppygraph" or graph_backend == "puppygraph":
        return PuppyGraphClient(config, canonical_writer=canonical_writer)
    return None


def _legacy_ingestion_result(
    result: ingestion_service.IngestionServiceResult,
) -> IngestionResult:
    document_id = uuid4()
    metadata_document_id = result.metadata.get("document_id")
    receipt_document_id = result.receipt.document_id if result.receipt is not None else None
    raw_document_id = metadata_document_id or receipt_document_id
    if raw_document_id:
        try:
            document_id = UUID(str(raw_document_id))
        except ValueError:
            pass
    return IngestionResult(
        document_id=document_id,
        success=result.success,
        parent_chunks_created=result.stats.parent_chunks,
        child_chunks_created=result.stats.child_chunks,
        error=result.error,
        metadata={
            **dict(result.metadata),
            "job_id": result.job_id,
            "source_document": result.source_document,
            "completed_stages": list(result.completed_stages),
            "chunk_ids": list(result.chunk_ids),
            "parent_ids": list(result.parent_ids),
        },
    )


def _load_text_file(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(path)

    if path.suffix.lower() not in {".txt", ".md"}:
        raise ValueError("Only .txt and .md files are supported for ingestion")

    return path.read_text(encoding="utf-8")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _vector_literal(values: list[float]) -> str:
    return "[" + ",".join(f"{v:.6f}" for v in values) + "]"


async def _upsert_document(
    conn: asyncpg.Connection,
    document_id: UUID,
    tenant_id: str,
    file_name: str,
    file_path: str,
    file_hash: str,
    collection: str,
    title: str,
) -> UUID:
    """
    Insert or update a document, returning the actual document ID.

    On conflict, the existing document's ID is returned (not the new one).
    """
    # First try to get existing document with same hash
    existing_id = await conn.fetchval(
        "SELECT id FROM rag_documents WHERE tenant_id = $1 AND hash_sha256 = $2",
        tenant_id,
        file_hash,
    )

    if existing_id:
        actual_id = existing_id if isinstance(existing_id, UUID) else UUID(str(existing_id))
        # Update existing document
        await conn.execute(
            """
            UPDATE rag_documents
            SET file_name = $2,
                file_path = $3,
                collection = $4,
                title = $5,
                ingestion_status = $6,
                updated_at = $7
            WHERE id = $1
            """,
            actual_id,
            file_name,
            file_path,
            collection,
            title,
            IngestionStatus.PROCESSING.value,
            datetime.utcnow(),
        )
        return actual_id
    else:
        # Insert new document
        await conn.execute(
            """
            INSERT INTO rag_documents (
                id, tenant_id, hash_sha256, file_name, file_path, collection, title, ingestion_status, created_at, updated_at
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $9)
            """,
            document_id,
            tenant_id,
            file_hash,
            file_name,
            file_path,
            collection,
            title,
            IngestionStatus.PROCESSING.value,
            datetime.utcnow(),
        )
        return document_id


async def _update_document_status(
    pool: asyncpg.Pool,
    document_id: UUID,
    status: IngestionStatus,
) -> None:
    async with pool.acquire() as conn:
        await conn.execute(
            """
            UPDATE rag_documents
            SET ingestion_status = $2,
                updated_at = $3
            WHERE id = $1
            """,
            document_id,
            status.value,
            datetime.utcnow(),
        )


async def _insert_parent_chunks(conn: asyncpg.Connection, parents: list[ParentChunk]) -> None:
    await conn.executemany(
        """
        INSERT INTO rag_parent_chunks (
            id, document_id, tenant_id, index_in_document, text, token_count,
            page_start, page_end, section_heading, ocr_confidence, metadata
        )
        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
        """,
        [
            (
                p.id,
                p.document_id,
                p.tenant_id,
                p.index_in_document,
                p.text,
                p.token_count,
                p.page_start,
                p.page_end,
                p.section_heading,
                p.ocr_confidence,
                json.dumps(p.metadata) if isinstance(p.metadata, dict) else p.metadata,
            )
            for p in parents
        ],
    )


async def _insert_child_chunks(conn: asyncpg.Connection, children: list[ChildChunk]) -> None:
    await conn.executemany(
        """
        INSERT INTO rag_child_chunks (
            id, parent_id, document_id, tenant_id, index_in_parent, text, token_count,
            start_char_offset, end_char_offset, page, modality, content_hash,
            embedding_1024, image_embedding_1024, image_data, metadata
        )
        VALUES (
            $1, $2, $3, $4, $5, $6, $7,
            $8, $9, $10, $11, $12,
            $13::vector, $14::vector, $15, $16
        )
        """,
        [
            (
                c.id,
                c.parent_id,
                c.document_id,
                c.tenant_id,
                c.index_in_parent,
                c.text,
                c.token_count,
                c.start_char_offset,
                c.end_char_offset,
                c.page,
                c.modality.value,
                c.content_hash,
                _vector_literal(c.embedding or [0.0] * 1024),
                _vector_literal(c.image_embedding or [0.0] * 1024) if c.image_embedding else None,
                c.image_data,
                json.dumps(c.metadata) if isinstance(c.metadata, dict) else c.metadata,
            )
            for c in children
        ],
    )


async def _lexical_search(
    pool: asyncpg.Pool,
    tenant_id: str,
    query: str,
    limit: int,
    collection: str | None,
) -> list[SearchResult]:
    return await retrieval_service._lexical_search(
        TenantScopedPool(pool, tenant_id), tenant_id, query, limit, collection
    )


async def _semantic_search(
    pool: asyncpg.Pool,
    tenant_id: str,
    embedding: list[float],
    limit: int,
    collection: str | None,
) -> list[SearchResult]:
    return await retrieval_service._semantic_search(
        TenantScopedPool(pool, tenant_id), tenant_id, embedding, limit, collection
    )


def _row_to_result(
    row: asyncpg.Record,
    channel: SearchChannel,
    score_field: str,
) -> SearchResult:
    modality_val = row.get("modality", "text")
    modality = (
        Modality(modality_val) if modality_val in [m.value for m in Modality] else Modality.TEXT
    )
    result = SearchResult(
        chunk_id=row["child_id"],
        parent_id=row["parent_id"],
        document_id=row["document_id"],
        text=row["text"],
        page=row.get("page"),
        modality=modality,
        source_channel=channel,
    )
    if channel == SearchChannel.LEXICAL:
        result.lexical_score = row.get(score_field, 0.0)
    elif channel == SearchChannel.SEMANTIC:
        result.semantic_score = row.get(score_field, 0.0)
    return result


async def _expand_to_parents(
    pool: asyncpg.Pool,
    results: list[SearchResult],
) -> list[SearchResult]:
    if not results:
        return []

    parent_ids = list({r.parent_id for r in results if r.parent_id})
    if not parent_ids:
        return results

    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT id, text, page_start, page_end, section_heading
            FROM rag_parent_chunks
            WHERE id = ANY($1::uuid[])
            """,
            parent_ids,
        )

    parent_lookup = {row["id"]: row for row in rows}
    merged: dict = {}

    for result in results:
        parent_id = result.parent_id
        if not parent_id:
            continue
        parent_row = parent_lookup.get(parent_id)
        if not parent_row:
            continue

        existing = merged.get(parent_id)
        if not existing:
            parent_result = SearchResult(
                chunk_id=parent_id,
                parent_id=parent_id,
                document_id=result.document_id,
                text=parent_row["text"],
                page=parent_row.get("page_start"),
                modality=result.modality,
                source_channel=result.source_channel,
            )
            parent_result.metadata["child_ids"] = [str(result.chunk_id)]
            parent_result.metadata["child_texts"] = [result.text]
            parent_result.metadata["section_heading"] = parent_row.get("section_heading")
            parent_result.rrf_score = result.rrf_score
            parent_result.lexical_score = result.lexical_score
            parent_result.semantic_score = result.semantic_score
            parent_result.graph_score = result.graph_score
            merged[parent_id] = parent_result
        else:
            existing.metadata.setdefault("child_ids", []).append(str(result.chunk_id))
            existing.metadata.setdefault("child_texts", []).append(result.text)
            existing.rrf_score = max(existing.rrf_score, result.rrf_score)
            existing.lexical_score = max(existing.lexical_score, result.lexical_score)
            existing.semantic_score = max(existing.semantic_score, result.semantic_score)
            existing.graph_score = max(existing.graph_score, result.graph_score)

    expanded = list(merged.values())
    expanded.sort(key=lambda r: r.rrf_score, reverse=True)
    return expanded


async def _rerank_parents(
    reranker: Any,
    query: str,
    results: list[SearchResult],
) -> list[SearchResult]:
    if not results:
        return []

    documents = [r.text for r in results]
    scores = await reranker.rerank(query, documents)
    for result, score in zip(results, scores, strict=False):
        result.rerank_score = score
        result.final_score = score

    results.sort(key=lambda r: r.rerank_score or 0.0, reverse=True)
    return results


def _apply_post_rerank_safety(
    results: list[SearchResult],
    safety_threshold: float,
    denoise_alpha: float,
    denoise_enabled: bool,
    top_k: int,
) -> tuple[list[SearchResult], bool, str | None, float]:
    if not results:
        return [], True, "No candidates", 0.0

    max_score = max((r.rerank_score or r.final_score or 0.0) for r in results)
    if safety_threshold and max_score < safety_threshold:
        return [], True, "Below safety threshold", max_score

    filtered = results
    if denoise_enabled and max_score > 0:
        min_score = denoise_alpha * max_score
        filtered = [r for r in results if (r.rerank_score or r.final_score or 0.0) >= min_score]

    return filtered[:top_k], False, None, max_score

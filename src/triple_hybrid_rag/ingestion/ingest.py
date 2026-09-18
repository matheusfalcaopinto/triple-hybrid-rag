"""
Knowledge Base Ingestor

Main entry point for the RAG ingestion pipeline:
- Orchestrates loading, OCR, chunking, embedding, and storage
- Handles deduplication via content hashing
- Provides progress tracking and error handling
- Supports tenacity retry for transient failures
"""

import asyncio
import hashlib
import inspect
import json
import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast
from uuid import UUID, uuid4

try:
    from tenacity import (
        AsyncRetrying,
        retry_if_exception,
        stop_after_attempt,
        wait_exponential,
    )
except ImportError:  # pragma: no cover - exercised by tests that install a minimal tenacity stub

    class _SingleAttempt:
        retry_state = type("_RetryState", (), {"attempt_number": 1})()

        def __enter__(self) -> "_SingleAttempt":
            return self

        def __exit__(self, exc_type: object, exc: object, tb: object) -> Literal[False]:
            return False

    class AsyncRetrying:  # type: ignore[no-redef]
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            self._attempted = False

        def __aiter__(self) -> Any:
            return self

        async def __anext__(self) -> _SingleAttempt:
            if self._attempted:
                raise StopAsyncIteration
            self._attempted = True
            return _SingleAttempt()

    def retry_if_exception(*_args: Any, **_kwargs: Any) -> None:  # type: ignore[no-redef]
        return None

    def stop_after_attempt(*_args: Any, **_kwargs: Any) -> None:  # type: ignore[no-redef]
        return None

    def wait_exponential(*_args: Any, **_kwargs: Any) -> None:  # type: ignore[no-redef]
        return None


from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.contracts import ArtifactKind, EmbeddingArtifact
from triple_hybrid_rag.core.chunker import HierarchicalChunker
from triple_hybrid_rag.core.embedder import MultimodalEmbedder, get_embedder
from triple_hybrid_rag.core.embedding_validation import validate_embedding_batch
from triple_hybrid_rag.ingestion.loaders import DocumentLoader, LoadedDocument
from triple_hybrid_rag.ingestion.ocr import (
    OCRBackendSwitcher,
    OCRIngestionMode,
    OCRProcessor,
    configured_ocr_backend_is_explicit,
    resolve_ocr_mode,
)
from triple_hybrid_rag.tenant import TenantScopedPool
from triple_hybrid_rag.types import (
    CHUNKER_CONTRACT_VERSION,
    IDENTITY_CONTRACT_VERSION,
    ChildChunk,
    DocumentIdentity,
    Modality,
    ParentChunk,
    SourceKind,
    resolve_chunk_id,
    resolve_chunk_occurrence_id,
    resolve_identity,
)

IngestProgressCallback = Callable[[str, int, int], Awaitable[None] | None]
StoreProgressCallback = Callable[[int, int], Awaitable[None] | None]


async def _notify_ingest_progress(
    callback: IngestProgressCallback | None, stage: str, current: int, total: int
) -> None:
    if callback is None:
        return
    result = callback(stage, current, total)
    if inspect.isawaitable(result):
        await result


async def _notify_store_progress(
    callback: StoreProgressCallback | None, current: int, total: int
) -> None:
    if callback is None:
        return
    result = callback(current, total)
    if inspect.isawaitable(result):
        await result


logger = logging.getLogger(__name__)


def _utcnow() -> datetime:
    """Get current UTC time with timezone awareness."""
    return datetime.now(UTC)


def _coerce_uuid(value: UUID | str | Any) -> UUID:
    if isinstance(value, UUID):
        return value
    return UUID(str(value))


def _resolve_ingestion_identity(
    *,
    source: str | Path,
    file_hash: str,
    tenant_id: str,
    source_kind: SourceKind,
    document_id: UUID | str | None = None,
    feed_guid: str | None = None,
    feed_url: str | None = None,
    feed_title: str | None = None,
) -> DocumentIdentity:
    identity = resolve_identity(
        source,
        sha256_content_hash=file_hash,
        tenant_id=tenant_id,
        source_kind=source_kind,
        feed_guid=feed_guid,
        feed_url=feed_url,
        feed_title=feed_title,
    )
    if document_id is None:
        return identity
    coerced_document_id = _coerce_uuid(document_id)
    return DocumentIdentity(
        document_id=type(identity.document_id)(
            coerced_document_id,
            identity.document_id.canonical,
            identity.document_id.sha256_content_hash,
        ),
        source_id=identity.source_id,
        tenant_id=identity.tenant_id,
        source_kind=identity.source_kind,
        sha256_content_hash=identity.sha256_content_hash,
        metadata=dict(identity.metadata),
    )


def _identity_result_metadata(
    identity: DocumentIdentity,
    *,
    document_id: UUID | None = None,
) -> dict[str, Any]:
    return {
        "document_id": str(document_id or identity.document_id),
        "source_id": str(identity.source_id),
        "source_kind": identity.source_kind.value,
        "canonical_source": identity.metadata["canonical_source"],
        "identity_contract": IDENTITY_CONTRACT_VERSION,
        "sha256_content_hash": identity.sha256_content_hash,
    }


def _apply_stable_chunk_identity(
    parent_chunks: Sequence[ParentChunk],
    child_chunks: Sequence[ChildChunk],
    identity: DocumentIdentity,
) -> None:
    original_parent_index_by_id = {parent.id: index for index, parent in enumerate(parent_chunks)}
    for parent_index, parent in enumerate(parent_chunks):
        parent.document_id = identity.document_id.value
        parent.tenant_id = identity.tenant_id
        parent.index_in_document = parent_index
        parent.id = resolve_chunk_id(
            document_id=identity.document_id.value,
            index_in_document=parent_index,
            text=parent.text,
            parent_index=parent_index,
        ).value
        parent.metadata.update(_identity_result_metadata(identity))

    for child_index, child in enumerate(child_chunks):
        parent_index = original_parent_index_by_id.get(child.parent_id, child_index)
        if len(parent_chunks) == 1:
            parent_index = 0
        elif parent_chunks:
            parent_index = min(parent_index, len(parent_chunks) - 1)
        source_parent: ParentChunk | None = parent_chunks[parent_index] if parent_chunks else None
        child.document_id = identity.document_id.value
        child.tenant_id = identity.tenant_id
        if source_parent is not None:
            child.parent_id = source_parent.id
        stable_content_hash = child.content_hash if child.modality == Modality.IMAGE else None
        child.id = resolve_chunk_id(
            document_id=identity.document_id.value,
            index_in_document=child_index,
            text=child.text,
            parent_index=parent_index,
            index_in_parent=child.index_in_parent,
            content_hash=stable_content_hash,
        ).value
        child.content_hash = (
            child.content_hash or hashlib.sha256(child.text.encode("utf-8")).hexdigest()
        )
        child.metadata.update(_identity_result_metadata(identity))


def _assign_document_id(
    parent_chunks: Sequence[ParentChunk],
    child_chunks: Sequence[ChildChunk],
    document_id: UUID,
) -> None:
    for parent in parent_chunks:
        parent.document_id = document_id
        parent.metadata["document_id"] = str(document_id)
    for child in child_chunks:
        child.document_id = document_id
        child.metadata["document_id"] = str(document_id)


def _chunk_spans_metadata(
    child_chunks: Sequence[ChildChunk],
    *,
    source_uri: str | None = None,
) -> list[dict[str, Any]]:
    spans: list[dict[str, Any]] = []
    for index, chunk in enumerate(child_chunks):
        metadata = dict(getattr(chunk, "metadata", {}) or {})
        span_source_uri = (
            source_uri or metadata.get("source_uri") or metadata.get("source_document")
        )
        spans.append(
            {
                "chunk_id": str(chunk.id),
                "occurrence_id": str(chunk.occurrence_id) if chunk.occurrence_id else None,
                "document_id": str(chunk.document_id),
                "index_in_document": index,
                "index_in_parent": chunk.index_in_parent,
                "page": chunk.page,
                "start_char_offset": chunk.start_char_offset,
                "end_char_offset": chunk.end_char_offset,
                "source_uri": str(span_source_uri) if span_source_uri else None,
            }
        )
    return spans


def _record_get(row: Any, key: str) -> Any | None:
    if row is None:
        return None
    if isinstance(row, dict):
        return row.get(key)
    try:
        return row[key]
    except (KeyError, IndexError, TypeError):
        return None


def _embedding_artifact_id(fingerprint: dict[str, Any]) -> str:
    payload = {
        "tenant_id": fingerprint["tenant_id"],
        "content_hash": fingerprint["content_hash"],
        "provider": fingerprint["provider"],
        "model_id": fingerprint["model_id"],
        "model_revision": fingerprint["model_revision"],
        "dimensions": fingerprint["dimensions"],
        "modality": fingerprint["modality"],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _embedding_artifact_payload(artifact: EmbeddingArtifact) -> dict[str, Any]:
    return {
        "embedding_id": artifact.embedding_id,
        "owner_type": artifact.owner_type.value,
        "owner_id": artifact.owner_id,
        "tenant_id": artifact.tenant_id,
        "document_id": artifact.document_id,
        "chunk_id": artifact.chunk_id,
        "model_id": artifact.model_id,
        "dimensions": artifact.dimensions,
        "normalized": artifact.normalized,
        "provider": artifact.provider,
        "version": artifact.version,
        "vector": artifact.vector,
        "metadata": dict(artifact.metadata),
        "created_at": artifact.created_at.isoformat(),
    }


def _pgvector_literal(vector: Sequence[float] | None) -> str | None:
    if vector is None:
        return None
    return "[" + ",".join(str(float(value)) for value in vector) + "]"


def _strict_artifact_embedding_index_enabled(config: RAGConfig) -> bool:
    return str(getattr(config, "rag_embedding_index_mode", "legacy")).strip().lower() == "artifacts"


def _hot_vector_literal(config: RAGConfig, vector: Sequence[float] | None) -> str | None:
    if vector is None:
        return None
    if _strict_artifact_embedding_index_enabled(config):
        return None
    if len(vector) != 1024:
        raise IngestionEmbeddingError(
            "Legacy vector index requires 1024 dimensions; apply V017 and select artifacts mode for this model"
        )
    return _pgvector_literal(vector)


def _is_missing_optional_relation(exc: Exception) -> bool:
    sqlstate = getattr(exc, "sqlstate", "")
    if sqlstate in {"42703", "42P01"}:
        return True
    name = type(exc).__name__
    return name in {"UndefinedColumnError", "UndefinedTableError"}


async def _execute_optional_schema(conn: Any, sql: str, *args: Any) -> None:
    execute = getattr(conn, "execute", None)
    if execute is None:
        return
    try:
        await execute(sql, *args)
    except Exception as exc:
        if _is_missing_optional_relation(exc):
            logger.debug("Skipping optional provenance write: %s", exc)
            return
        raise


async def _execute_required_schema(conn: Any, sql: str, *args: Any) -> None:
    execute = getattr(conn, "execute", None)
    if execute is None:
        raise RuntimeError("required ingestion schema cannot be written by this connection")
    try:
        await execute(sql, *args)
    except Exception as exc:
        if _is_missing_optional_relation(exc):
            raise RuntimeError(
                "required ingestion provenance schema is missing; "
                "apply database migrations before ingesting documents"
            ) from exc
        raise


def _is_transient_db_error(exc: BaseException) -> bool:
    """Return true for database errors safe to retry with a fresh transaction."""

    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True

    try:
        from asyncpg import exceptions as pg_exc
    except ImportError:  # pragma: no cover - asyncpg is a runtime dependency for DB writes.
        return False

    transient_classes = (
        pg_exc.PostgresConnectionError,
        pg_exc.CannotConnectNowError,
        pg_exc.SerializationError,
        pg_exc.DeadlockDetectedError,
        pg_exc.TooManyConnectionsError,
    )
    return isinstance(exc, transient_classes)


@dataclass
class IngestStats:
    """Statistics from ingestion process."""

    documents_processed: int = 0
    pages_processed: int = 0
    chunks_created: int = 0
    parent_chunks: int = 0
    child_chunks: int = 0
    chunks_embedded: int = 0
    chunks_stored: int = 0
    chunks_deduplicated: int = 0
    ocr_pages_processed: int = 0
    ocr_retries: int = 0
    embed_retries: int = 0
    db_retries: int = 0
    errors: list[str] = field(default_factory=list)
    start_time: datetime | None = None
    end_time: datetime | None = None

    @property
    def duration_seconds(self) -> float:
        if self.start_time and self.end_time:
            return (self.end_time - self.start_time).total_seconds()
        return 0.0


@dataclass
class IngestResult:
    """Result of ingesting a document or batch."""

    success: bool
    source_document: str
    stats: IngestStats
    chunk_ids: list[str] = field(default_factory=list)
    parent_ids: list[str] = field(default_factory=list)
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class IngestionEmbeddingError(RuntimeError):
    """Raised when a configured embedding provider cannot produce required vectors."""


class Ingestor:
    """
    Main ingestion pipeline for the RAG system.

    Orchestrates:
    1. Document loading
    2. OCR processing (if needed)
    3. Hierarchical chunking (parent/child)
    4. Embedding generation
    5. Deduplication
    6. Database storage
    """

    def __init__(
        self,
        org_id: str = "default",
        category: str = "general",
        loader: DocumentLoader | None = None,
        chunker: HierarchicalChunker | None = None,
        embedder: MultimodalEmbedder | None = None,
        ocr_processor: OCRProcessor | None = None,
        dedup_enabled: bool = True,
        config: RAGConfig | None = None,
        tenant_id: str | None = None,
        pool: Any | None = None,
        *,
        ocr_clients: dict[str, Any] | None = None,
    ):
        """
        Initialize the ingestor.

        Args:
            org_id: Organization ID for data isolation
            category: Default category for ingested content
            loader: Document loader instance
            chunker: Chunker instance
            embedder: Embedder instance
            ocr_processor: OCR processor instance
            ocr_clients: Explicit clients for named OCR backends
            dedup_enabled: Whether to enable deduplication
            config: RAG configuration
            tenant_id: Tenant ID alias for org_id; conflicting explicit IDs raise ValueError
            pool: Existing asyncpg-style pool owned by the caller
        """
        resolved_tenant_id = self._resolve_tenant_id(org_id=org_id, tenant_id=tenant_id)
        self.org_id = resolved_tenant_id
        self.tenant_id = resolved_tenant_id
        self.category = category
        self.dedup_enabled = dedup_enabled
        self.config = config or RAGConfig()

        # Initialize components with defaults
        self.loader = loader or DocumentLoader(config=self.config)
        self.chunker = chunker or HierarchicalChunker(config=self.config)
        self._embedder: Any | None = embedder
        self._owns_embedder = embedder is None
        self._embedder_closed = False
        self.ocr_processor = ocr_processor or OCRProcessor(settings=self.config)
        self.ocr_clients = dict(ocr_clients or {})
        self._ocr_processor_injected = ocr_processor is not None

        self._db_pool = TenantScopedPool(pool, self.tenant_id) if pool is not None else None
        self._owns_pool = pool is None

    @property
    def embedder(self) -> Any:
        """Return the configured embedder, creating owned default providers lazily."""
        if self._embedder is None:
            self._embedder = get_embedder(self.config)
            self._embedder_closed = False
        return self._embedder

    @embedder.setter
    def embedder(self, value: Any) -> None:
        """Preserve legacy direct assignment as caller-owned provider injection."""
        self._embedder = value
        self._owns_embedder = False
        self._embedder_closed = False

    @staticmethod
    def _resolve_tenant_id(*, org_id: str, tenant_id: str | None) -> str:
        if tenant_id is None:
            return org_id
        if org_id != "default" and org_id != tenant_id:
            raise ValueError("org_id and tenant_id must match when both are provided")
        return tenant_id

    async def ingest_file(
        self,
        file_path: str | Path,
        title: str | None = None,
        category: str | None = None,
        knowledge_base_id: str | None = None,
        progress_callback: IngestProgressCallback | None = None,
        document_id: UUID | str | None = None,
        source_metadata: dict[str, Any] | None = None,
        processed_document: LoadedDocument | None = None,
    ) -> IngestResult:
        """
        Ingest a single file into the knowledge base.

        Args:
            file_path: Path to the file
            title: Optional title for the document
            category: Category override
            knowledge_base_id: Parent knowledge_base entry ID
            progress_callback: Callback(stage, current, total) for progress
            source_metadata: Additional trusted caller metadata merged into persisted
                document, source, and chunk metadata after canonical identity fields.
            processed_document: Optional already-loaded and OCR-processed document from
                the canonical workflow, used to keep table extraction and storage aligned.

        Returns:
            IngestResult with stats and chunk IDs
        """
        stats = IngestStats(start_time=_utcnow())
        path = Path(file_path)
        source_document = path.name
        category = category or self.category
        title = title or path.stem
        try:
            if path.stat().st_size > self.config.rag_ingest_max_file_bytes:
                raise ValueError("File exceeds the configured ingestion byte limit")
            file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            identity = _resolve_ingestion_identity(
                source=path,
                file_hash=file_hash,
                tenant_id=self.tenant_id,
                source_kind=SourceKind.FILE,
                document_id=document_id,
            )
        except (OSError, ValueError) as exc:
            stats.errors.append(str(exc))
            stats.end_time = _utcnow()
            return IngestResult(
                success=False,
                source_document=source_document,
                stats=stats,
                error=str(exc),
                metadata={"tenant_id": self.tenant_id, "file_path": str(path)},
            )

        source_metadata = dict(source_metadata or {})

        try:
            # Stage 1: Load document
            await _notify_ingest_progress(progress_callback, "loading", 0, 1)

            document = processed_document or self.loader.load(path)
            await _notify_ingest_progress(progress_callback, "loading", 1, 1)

            if document.error:
                stats.errors.append(f"Loading failed: {document.error}")
                stats.end_time = _utcnow()
                return IngestResult(
                    success=False,
                    source_document=source_document,
                    stats=stats,
                    error=document.error,
                    metadata=_identity_result_metadata(identity),
                )

            stats.documents_processed = 1
            stats.pages_processed = len(document.pages)
            source_metadata["loader"] = dict(document.metadata)
            if any(
                document.metadata.get(key)
                for key in ("pages_truncated", "sheets_truncated", "frames_truncated")
            ):
                raise ValueError(
                    "Document exceeds the configured page/sheet/frame limit; ingestion was not completed"
                )

            # Stage 2: OCR processing for scanned pages
            await _notify_ingest_progress(progress_callback, "ocr", 0, len(document.pages))

            if processed_document is None:
                await self._process_ocr(document, stats, progress_callback)
            else:
                for ocr_page in document.metadata.get("ocr_pages", []):
                    if ocr_page.get("text_length", 0) > 0:
                        stats.ocr_pages_processed += 1
                        stats.ocr_retries += int(ocr_page.get("retry_count", 0))
            await _notify_ingest_progress(
                progress_callback, "ocr", len(document.pages), len(document.pages)
            )
            if document.metadata.get("ocr_pages"):
                source_metadata["ocr_pages"] = document.metadata["ocr_pages"]

            # Stage 3: Chunking
            await _notify_ingest_progress(progress_callback, "chunking", 0, 1)

            parent_chunks, child_chunks = self._chunk_loaded_document(document, identity)
            _apply_stable_chunk_identity(parent_chunks, child_chunks, identity)

            stats.parent_chunks = len(parent_chunks)
            stats.child_chunks = len(child_chunks)
            stats.chunks_created = len(parent_chunks) + len(child_chunks)
            await _notify_ingest_progress(progress_callback, "chunking", 1, 1)

            # Stage 4: Deduplication (on child chunks only)
            if self.dedup_enabled:
                child_chunks, dedup_count = await self._deduplicate_chunks(child_chunks)
                stats.chunks_deduplicated = dedup_count

            # Stage 5: Embedding (child chunks only - they're the retrieval units)
            await _notify_ingest_progress(progress_callback, "embedding", 0, len(child_chunks))

            embeddings = await self._embed_child_chunks_with_reuse(
                child_chunks,
                stats,
                progress_callback=lambda current, total: progress_callback(
                    "embedding", current, total
                )
                if progress_callback is not None
                else None,
            )

            stats.chunks_embedded = len(embeddings)

            # Stage 6: Store in database
            await _notify_ingest_progress(progress_callback, "storing", 0, len(child_chunks))

            parent_ids, chunk_ids = await self._store_chunks_compat(
                parent_chunks,
                child_chunks,
                {
                    "document_id": identity.document_id.value,
                    "file_name": path.name,
                    "file_hash": file_hash,
                    "file_path": str(path),
                    "title": title,
                    "collection": category,
                    "knowledge_base_id": knowledge_base_id,
                    "stats": stats,
                    "identity": identity,
                    "source_metadata": source_metadata,
                    "progress_callback": lambda current, total: progress_callback(
                        "storing", current, total
                    )
                    if progress_callback is not None
                    else None,
                },
            )

            stats.end_time = _utcnow()
            persisted_document_id = (
                parent_chunks[0].document_id if parent_chunks else identity.document_id.value
            )

            return IngestResult(
                success=True,
                source_document=source_document,
                stats=stats,
                chunk_ids=chunk_ids,
                parent_ids=parent_ids,
                metadata={
                    **_identity_result_metadata(identity, document_id=persisted_document_id),
                    **source_metadata,
                    "chunk_spans": _chunk_spans_metadata(
                        child_chunks,
                        source_uri=source_metadata.get("source_uri") or str(path),
                    ),
                },
            )

        except Exception as e:
            logger.exception(f"Ingestion failed for {file_path}: {e}")
            error_message = str(e)
            if error_message not in stats.errors:
                stats.errors.append(error_message)
            stats.end_time = _utcnow()

            return IngestResult(
                success=False,
                source_document=source_document,
                stats=stats,
                error=error_message,
                metadata=_identity_result_metadata(identity),
            )

    def _chunk_loaded_document(
        self, document: LoadedDocument, identity: DocumentIdentity
    ) -> tuple[list[ParentChunk], list[ChildChunk]]:
        """Keep retrieval units inside the loader's page, section, or sheet boundary."""
        parents: list[ParentChunk] = []
        children: list[ChildChunk] = []
        for page in document.pages:
            page_parents: list[ParentChunk] = []
            page_children: list[ChildChunk] = []
            if page.text.strip():
                page_parents, page_children = self.chunker.split_document(
                    text=page.text,
                    document_id=identity.document_id.value,
                    tenant_id=self.tenant_id,
                )
            location = dict(getattr(page, "metadata", {}) or {})
            location.setdefault("source_location", f"page {page.page_number}")
            location["page_number"] = page.page_number
            location["offset_reference"] = "parent"
            for parent in page_parents:
                parent.page_start = parent.page_end = page.page_number
                parent.ocr_confidence = getattr(page, "ocr_confidence", None)
                parent.section_heading = location.get("section_heading") or parent.section_heading
                parent.metadata.update(location)
            for child in page_children:
                child.page = page.page_number
                child.metadata.update(location)

            if self.config.rag_multimodal_embedding_enabled and page.image_data:
                if not page_parents:
                    page_parents.append(
                        ParentChunk(
                            document_id=identity.document_id.value,
                            tenant_id=self.tenant_id,
                            text="[Image]",
                            token_count=self.chunker.count_tokens("[Image]"),
                            page_start=page.page_number,
                            page_end=page.page_number,
                            metadata=dict(location),
                        )
                    )
                image_parent = page_parents[0]
                image_child = self.chunker.create_image_chunk(
                    page.image_data,
                    image_parent,
                    index_in_parent=len(image_parent.children),
                )
                image_child.metadata.update(location)
                image_parent.children.append(image_child)
                page_children.append(image_child)
            parents.extend(page_parents)
            children.extend(page_children)

        if not children:
            raise ValueError(
                "No indexable content: text extraction/OCR produced no text and "
                "visual indexing is disabled or no image is available"
            )
        return parents, children

    async def ingest_text(
        self,
        text: str,
        title: str,
        category: str | None = None,
        source_document: str = "inline",
        knowledge_base_id: str | None = None,
        document_id: UUID | str | None = None,
        source_kind: SourceKind = SourceKind.TEXT,
        source_metadata: dict[str, Any] | None = None,
        feed_guid: str | None = None,
        feed_url: str | None = None,
        feed_title: str | None = None,
        progress_callback: IngestProgressCallback | None = None,
    ) -> IngestResult:
        """
        Ingest raw text into the knowledge base.

        Args:
            text: Text content to ingest
            title: Title for the content
            category: Category override
            source_document: Source identifier
            knowledge_base_id: Parent knowledge_base entry ID

        Returns:
            IngestResult with stats and chunk IDs
        """
        stats = IngestStats(start_time=_utcnow())
        category = category or self.category
        file_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        identity = _resolve_ingestion_identity(
            source=source_document,
            file_hash=file_hash,
            tenant_id=self.tenant_id,
            source_kind=source_kind,
            document_id=document_id,
            feed_guid=feed_guid,
            feed_url=feed_url,
            feed_title=feed_title,
        )

        try:
            await _notify_ingest_progress(progress_callback, "chunking", 0, 1)
            # Chunk the text hierarchically
            parent_chunks, child_chunks = self.chunker.split_document(
                text=text,
                document_id=identity.document_id.value,
                tenant_id=self.org_id,
            )
            _apply_stable_chunk_identity(parent_chunks, child_chunks, identity)

            stats.parent_chunks = len(parent_chunks)
            stats.child_chunks = len(child_chunks)
            stats.chunks_created = len(parent_chunks) + len(child_chunks)
            await _notify_ingest_progress(progress_callback, "chunking", 1, 1)

            # Deduplication
            if self.dedup_enabled:
                child_chunks, dedup_count = await self._deduplicate_chunks(child_chunks)
                stats.chunks_deduplicated = dedup_count

            # Embed child chunks
            await _notify_ingest_progress(progress_callback, "embedding", 0, len(child_chunks))
            embeddings = await self._embed_child_chunks_with_reuse(
                child_chunks,
                stats,
                progress_callback=lambda current, total: progress_callback(
                    "embedding", current, total
                )
                if progress_callback is not None
                else None,
            )

            stats.chunks_embedded = len(embeddings)

            # Store
            parent_ids, chunk_ids = await self._store_chunks_compat(
                parent_chunks,
                child_chunks,
                {
                    "document_id": identity.document_id.value,
                    "file_name": source_document,
                    "file_hash": file_hash,
                    "file_path": source_document,
                    "title": title,
                    "collection": category,
                    "knowledge_base_id": knowledge_base_id,
                    "stats": stats,
                    "identity": identity,
                    "source_metadata": source_metadata or {},
                    "progress_callback": lambda current, total: progress_callback(
                        "storing", current, total
                    )
                    if progress_callback is not None
                    else None,
                },
            )

            stats.end_time = _utcnow()
            persisted_document_id = (
                parent_chunks[0].document_id if parent_chunks else identity.document_id.value
            )

            return IngestResult(
                success=True,
                source_document=source_document,
                stats=stats,
                chunk_ids=chunk_ids,
                parent_ids=parent_ids,
                metadata={
                    **_identity_result_metadata(identity, document_id=persisted_document_id),
                    **(source_metadata or {}),
                    "chunk_spans": _chunk_spans_metadata(
                        child_chunks,
                        source_uri=(source_metadata or {}).get("source_uri") or source_document,
                    ),
                },
            )

        except Exception as e:
            logger.exception(f"Ingestion failed for text: {e}")
            error_message = str(e)
            if error_message not in stats.errors:
                stats.errors.append(error_message)
            stats.end_time = _utcnow()

            return IngestResult(
                success=False,
                source_document=source_document,
                stats=stats,
                error=error_message,
                metadata=_identity_result_metadata(identity),
            )

    async def ingest_batch(
        self,
        file_paths: list[str | Path],
        category: str | None = None,
        max_concurrent: int = 4,
        progress_callback: IngestProgressCallback | None = None,
    ) -> list[IngestResult]:
        """
        Ingest multiple files concurrently.

        Args:
            file_paths: List of file paths to ingest
            category: Category override for all files
            max_concurrent: Maximum concurrent ingestions
            progress_callback: Callback(filename, current, total)

        Returns:
            List of IngestResult for each file
        """
        semaphore = asyncio.Semaphore(max_concurrent)
        results = []

        async def ingest_with_limit(file_path: str | Path, idx: int) -> IngestResult:
            async with semaphore:
                await _notify_ingest_progress(
                    progress_callback, str(file_path), idx, len(file_paths)
                )
                return await self.ingest_file(
                    file_path,
                    category=category,
                    progress_callback=progress_callback,
                )

        tasks = [ingest_with_limit(fp, i) for i, fp in enumerate(file_paths)]
        results = await asyncio.gather(*tasks)

        return list(results)

    async def _process_ocr(
        self,
        document: LoadedDocument,
        stats: IngestStats,
        progress_callback: IngestProgressCallback | None = None,
        ocr_mode_override: str | None = None,
    ) -> None:
        """
        Process OCR for pages that need it.

        Uses the rag_ocr_mode configuration to determine OCR behavior:
        - QWEN: Use Qwen3-VL for OCR
        - DEEPSEEK: Use DeepSeek OCR
        - OFF: Skip OCR processing entirely
        - AUTO: Analyze document to decide if OCR is needed

        Args:
            document: The loaded document with pages
            stats: Statistics tracker
            progress_callback: Optional progress callback
            ocr_mode_override: Override the configured OCR mode
        """
        # Resolve the effective OCR mode
        mode_str = ocr_mode_override or self.config.rag_ocr_mode
        resolved_mode, analysis = resolve_ocr_mode(
            mode=mode_str,
            document=document,
            file_path=document.file_path,
            config=self.config,
        )

        # Log the decision
        if analysis:
            logger.info(f"OCR mode decision: {analysis}")
        else:
            logger.info(f"OCR mode: {resolved_mode.value}")

        # Skip OCR if mode is OFF
        if resolved_mode == OCRIngestionMode.OFF:
            logger.debug("OCR is disabled, skipping OCR processing")
            return

        # Use explicitly injected processors first, then explicit backend switcher config,
        # then legacy OCR mode processor for command/API compatibility.
        use_backend_switcher = (
            not self._ocr_processor_injected and configured_ocr_backend_is_explicit(self.config)
        )
        ocr_switcher = (
            OCRBackendSwitcher(config=self.config, clients=self.ocr_clients, fallback_order=[])
            if use_backend_switcher
            else None
        )
        ocr_processor = self.ocr_processor
        if ocr_switcher is None and not self._ocr_processor_injected:
            ocr_processor = OCRProcessor.create_for_mode(
                ingestion_mode=resolved_mode,
                settings=self.config,
            )

        ocr_pages: list[dict[str, Any]] = []
        for i, page in enumerate(document.pages):
            if page.is_scanned and page.image_data:
                if ocr_switcher is not None:
                    result = await ocr_switcher.extract(
                        page.image_data,
                        metadata={
                            **dict(document.metadata or {}),
                            "document_type": getattr(
                                document.file_type, "value", str(document.file_type)
                            ),
                            "extension": Path(document.file_path).suffix.lower(),
                            "is_scanned": page.is_scanned,
                            "page_number": page.page_number,
                        },
                        context=str(document.file_path),
                    )
                else:
                    result = await ocr_processor.process_image(page.image_data)

                visual_quality_warning = (
                    result.error == "ocr_quality_validation_failed"
                    and self.config.rag_multimodal_embedding_enabled
                    and bool(page.image_data)
                )
                if result.error and not visual_quality_warning:
                    error_message = f"ocr_page_failed: page={page.page_number}"
                    stats.errors.append(error_message)
                    raise RuntimeError(error_message)
                result_metadata = result.metadata or {}
                if visual_quality_warning:
                    warning = (
                        f"Page {page.page_number}: OCR text did not meet the quality threshold; "
                        "the original visual content remains available for image retrieval."
                    )
                    document.metadata.setdefault("warnings", []).append(warning)
                    page.metadata.update(
                        ocr_status="quality_rejected_visual_preserved",
                        ocr_warning=warning,
                        ocr_quality_score=result_metadata.get("quality_score"),
                        ocr_quality_reasons=result_metadata.get("quality_reasons", []),
                    )
                ocr_pages.append(
                    {
                        "page_number": page.page_number,
                        "mode_used": result.mode_used,
                        "text_length": len(result.text),
                        "confidence": result.confidence,
                        "retry_count": result.retry_count + result.network_retry_count,
                        "tiles_processed": result.tiles_processed,
                        "status": "quality_rejected_visual_preserved"
                        if visual_quality_warning
                        else "recognized"
                        if result.text.strip()
                        else "no_text",
                        **{
                            key: result_metadata[key]
                            for key in ("backend", "model", "response_model")
                            if key in result_metadata
                        },
                    }
                )
                if result.text:
                    # Append OCR text to page
                    page.text = f"{page.text}\n{result.text}".strip()
                    stats.ocr_pages_processed += 1
                    stats.ocr_retries += result.retry_count + result.network_retry_count

                await _notify_ingest_progress(progress_callback, "ocr", i + 1, len(document.pages))
        if ocr_pages:
            document.metadata["ocr_pages"] = ocr_pages

    async def _deduplicate_chunks(
        self,
        chunks: list[ChildChunk],
    ) -> tuple[list[ChildChunk], int]:
        """
        Mark repeated content without dropping chunk occurrences.

        Returns:
            Tuple of (all chunks, count of duplicate content occurrences)
        """
        first_chunk_by_hash: dict[str, str] = {}
        duplicates = 0

        for chunk in chunks:
            text_hash = chunk.content_hash or hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()
            chunk.content_hash = text_hash
            first_chunk_id = first_chunk_by_hash.setdefault(text_hash, str(chunk.id))
            if first_chunk_id != str(chunk.id):
                duplicates += 1
                chunk.metadata["duplicate_content_of"] = first_chunk_id
                chunk.metadata["duplicate_content_hash"] = text_hash

        return chunks, duplicates

    async def _embed_child_chunks_with_reuse(
        self,
        child_chunks: list[ChildChunk],
        stats: IngestStats,
        progress_callback: StoreProgressCallback | None = None,
    ) -> list[list[float]]:
        """Embed text and pixels separately, reusing only exact persisted fingerprints."""

        if not child_chunks:
            await _notify_store_progress(progress_callback, 0, 0)
            return []

        embeddings_by_index: dict[int, list[float]] = {}
        missing_indices: list[int] = []
        pool: Any | None = None
        try:
            pool = await self._get_db_pool()
        except Exception as exc:
            logger.debug("Embedding reuse lookup disabled: %s", exc)

        if pool is not None:
            try:
                async with pool.acquire() as conn:
                    for index, chunk in enumerate(child_chunks):
                        fingerprint = self._embedding_reuse_fingerprint(chunk)
                        if fingerprint is None:
                            missing_indices.append(index)
                            continue
                        reused = await self._lookup_reusable_embedding(conn, fingerprint)
                        if reused is None:
                            missing_indices.append(index)
                            continue
                        self._validate_ingest_embeddings([reused], 1)
                        if chunk.modality == Modality.IMAGE:
                            chunk.image_embedding = reused
                        else:
                            chunk.embedding = reused
                        embeddings_by_index[index] = reused
                        await _notify_store_progress(
                            progress_callback, len(embeddings_by_index), len(child_chunks)
                        )
            except Exception as exc:
                logger.debug("Embedding reuse lookup disabled: %s", exc)
                embeddings_by_index.clear()
                missing_indices = list(range(len(child_chunks)))
        else:
            missing_indices = list(range(len(child_chunks)))

        text_indices = [
            index for index in missing_indices if child_chunks[index].modality != Modality.IMAGE
        ]
        image_indices = [
            index for index in missing_indices if child_chunks[index].modality == Modality.IMAGE
        ]
        if text_indices:
            new_embeddings = await self._embed_texts_with_retry(
                [child_chunks[index].text for index in text_indices], stats
            )
            for index, embedding in zip(text_indices, new_embeddings, strict=True):
                child_chunks[index].embedding = embedding
                embeddings_by_index[index] = embedding
                await _notify_store_progress(
                    progress_callback, len(embeddings_by_index), len(child_chunks)
                )
        if image_indices:
            images = [child_chunks[index].image_data for index in image_indices]
            if any(not image for image in images):
                raise IngestionEmbeddingError("Visual embedding requires image bytes")
            new_embeddings = await self._embed_images_with_retry(cast(list[bytes], images), stats)
            for index, embedding in zip(image_indices, new_embeddings, strict=True):
                child_chunks[index].image_embedding = embedding
                embeddings_by_index[index] = embedding
                await _notify_store_progress(
                    progress_callback, len(embeddings_by_index), len(child_chunks)
                )

        ordered_embeddings: list[list[float]] = []
        for index in range(len(child_chunks)):
            candidate_embedding = embeddings_by_index.get(index)
            if candidate_embedding is not None:
                ordered_embeddings.append(candidate_embedding)
        return ordered_embeddings

    async def _lookup_reusable_embedding(
        self, conn: Any, fingerprint: dict[str, Any]
    ) -> list[float] | None:
        fetchrow = getattr(conn, "fetchrow", None)
        if fetchrow is None:
            return None
        try:
            row = await fetchrow(
                """
                SELECT payload
                FROM rag_embedding_artifacts
                WHERE tenant_id = $1
                  AND content_hash = $2
                  AND provider = $3
                  AND model_id = $4
                  AND model_revision = $5
                  AND dimensions = $6
                  AND modality = $7
                ORDER BY created_at DESC, embedding_id ASC
                LIMIT 1
                """,
                self.tenant_id,
                fingerprint["content_hash"],
                fingerprint["provider"],
                fingerprint["model_id"],
                fingerprint["model_revision"],
                fingerprint["dimensions"],
                fingerprint["modality"],
            )
        except Exception as exc:
            if _is_missing_optional_relation(exc):
                return None
            raise
        if not row:
            return None
        payload = _record_get(row, "payload")
        if isinstance(payload, str):
            payload = json.loads(payload)
        if not isinstance(payload, dict):
            return None
        vector = payload.get("vector")
        if not isinstance(vector, list) or len(vector) != fingerprint["dimensions"]:
            return None
        return [float(value) for value in vector]

    def _embedding_reuse_fingerprint(self, chunk: ChildChunk) -> dict[str, Any] | None:
        provider = str(
            getattr(self.embedder, "provider", None) or self.config.rag_embed_provider
        ).strip()
        model_id = str(
            getattr(self.embedder, "model", None)
            or getattr(self.embedder, "model_id", None)
            or self.config.rag_embed_model
        ).strip()
        model_revision = str(
            getattr(self.embedder, "model_revision", None)
            or getattr(self.embedder, "revision", None)
            or getattr(self.embedder, "version", None)
            or getattr(self.config, "rag_embed_model_revision", "")
        ).strip()
        dimensions = int(
            getattr(self.embedder, "storage_dimensions", None)
            or getattr(self.embedder, "dimensions", None)
            or getattr(self.embedder, "dim_store", None)
            or self.config.rag_embed_dim_store
        )
        modality = chunk.modality.value if hasattr(chunk, "modality") else "text"
        content_hash = str(chunk.content_hash or "").strip()
        if not all((provider, model_id, model_revision, modality, content_hash)) or dimensions <= 0:
            return None
        return {
            "tenant_id": self.tenant_id,
            "content_hash": content_hash,
            "provider": provider,
            "model_id": model_id,
            "model_revision": model_revision,
            "dimensions": dimensions,
            "modality": modality,
        }

    async def _persist_embedding_artifacts(
        self, conn: Any, child_chunks: Sequence[ChildChunk]
    ) -> None:
        strict = _strict_artifact_embedding_index_enabled(self.config)
        records_by_id: dict[str, tuple[Any, ...]] = {}
        for chunk in child_chunks:
            vector = chunk.image_embedding if chunk.modality == Modality.IMAGE else chunk.embedding
            if vector is None:
                if strict:
                    raise IngestionEmbeddingError(
                        "Artifact index requires an embedding for every chunk"
                    )
                continue
            fingerprint = self._embedding_reuse_fingerprint(chunk)
            if fingerprint is None or len(vector) != fingerprint["dimensions"]:
                if strict:
                    raise IngestionEmbeddingError(
                        "Artifact index requires a pinned model revision and matching dimensions; configure the embedding identity before ingestion"
                    )
                continue
            self._validate_ingest_embeddings([vector], 1)
            embedding_id = _embedding_artifact_id(fingerprint)
            payload = EmbeddingArtifact(
                embedding_id=embedding_id,
                owner_type=ArtifactKind.CHUNK,
                owner_id=str(chunk.id),
                tenant_id=self.tenant_id,
                document_id=str(chunk.document_id),
                chunk_id=str(chunk.id),
                model_id=fingerprint["model_id"],
                dimensions=fingerprint["dimensions"],
                normalized=True,
                provider=fingerprint["provider"],
                version=fingerprint["model_revision"],
                vector=list(vector),
                metadata={
                    "content_hash": fingerprint["content_hash"],
                    "modality": fingerprint["modality"],
                    "occurrence_id": str(chunk.occurrence_id) if chunk.occurrence_id else None,
                    "artifact_contract": "embedding-artifact/v1",
                },
                created_at=_utcnow(),
            )
            records_by_id.setdefault(
                embedding_id,
                (
                    self.tenant_id,
                    embedding_id,
                    str(chunk.id),
                    fingerprint["content_hash"],
                    fingerprint["provider"],
                    fingerprint["model_id"],
                    fingerprint["model_revision"],
                    fingerprint["dimensions"],
                    fingerprint["modality"],
                    json.dumps(_embedding_artifact_payload(payload)),
                    payload.created_at,
                    _pgvector_literal(vector),
                ),
            )
        records = list(records_by_id.values())
        if not records:
            return
        vector_column = ", embedding_vector" if strict else ""
        vector_parameter = ", $12::vector[]" if strict else ""
        vector_update = ", embedding_vector = EXCLUDED.embedding_vector" if strict else ""
        query = f"""
            INSERT INTO rag_embedding_artifacts (
                tenant_id, embedding_id, chunk_id, content_hash, provider, model_id,
                model_revision, dimensions, modality, payload, created_at{vector_column}
            )
            SELECT * FROM UNNEST(
                $1::text[], $2::text[], $3::text[], $4::text[], $5::text[], $6::text[],
                $7::text[], $8::int[], $9::text[], $10::jsonb[], $11::timestamptz[]{vector_parameter}
            )
            ON CONFLICT (tenant_id, embedding_id) DO UPDATE SET
                chunk_id = EXCLUDED.chunk_id,
                payload = EXCLUDED.payload{vector_update}
            """
        parameters = [
            [record[index] for record in records] for index in range(12 if strict else 11)
        ]
        if strict:
            try:
                await conn.execute(query, *parameters)
            except Exception as exc:
                if _is_missing_optional_relation(exc):
                    raise IngestionEmbeddingError(
                        "Artifact vector schema unavailable; apply V017 before ingestion"
                    ) from None
                raise
        else:
            await _execute_optional_schema(conn, query, *parameters)

    async def _embed_texts_with_retry(
        self,
        texts: list[str],
        stats: IngestStats,
    ) -> list[list[float]]:
        """Embed texts with retry on transient errors."""
        if not texts:
            return []

        retry_attempts = self.config.rag_ingest_embed_retry_attempts
        backoff_min = self.config.rag_ingest_retry_backoff_min

        last_error: Exception | None = None
        for attempt_number in range(1, retry_attempts + 1):
            try:
                if attempt_number > 1:
                    stats.embed_retries += 1
                    logger.warning(
                        "Embedding retry %s/%s",
                        attempt_number - 1,
                        retry_attempts - 1,
                    )
                embeddings = cast(
                    list[list[float]], await self.embedder.embed_texts(texts, raise_on_error=True)
                )
                self._validate_ingest_embeddings(embeddings, len(texts))
                return embeddings
            except Exception as exc:
                last_error = exc
                if attempt_number < retry_attempts:
                    await asyncio.sleep(backoff_min)

        if last_error is not None:
            error_message = (
                f"Embedding failed after retries ({type(last_error).__name__}); "
                "configured embedding provider did not return usable vectors"
            )
            stats.errors.append(error_message)
            logger.warning("Embedding failed after retries; aborting ingestion")
            raise IngestionEmbeddingError(error_message) from None
        return []

    async def _embed_images_with_retry(
        self, images: list[bytes], stats: IngestStats
    ) -> list[list[float]]:
        """Fail the ingestion if the configured visual provider cannot embed every image."""
        embed_images = getattr(self.embedder, "embed_images", None)
        if not callable(embed_images):
            raise IngestionEmbeddingError("Configured embedding provider does not support images")
        image_kwargs: dict[str, Any] = {"raise_on_error": True}
        try:
            inspect.signature(embed_images).bind(images, **image_kwargs)
        except TypeError:
            image_kwargs = {}
        for attempt in range(self.config.rag_ingest_embed_retry_attempts):
            if attempt:
                stats.embed_retries += 1
                await asyncio.sleep(self.config.rag_ingest_retry_backoff_min)
            try:
                embeddings = await embed_images(images, **image_kwargs)
                self._validate_ingest_embeddings(embeddings, len(images))
                return cast(list[list[float]], embeddings)
            except Exception as exc:
                logger.warning("Visual embedding attempt failed (%s)", type(exc).__name__)
        raise IngestionEmbeddingError(
            "Visual embedding failed after retries; configured provider did not return usable vectors"
        ) from None

    def _validate_ingest_embeddings(
        self, embeddings: Sequence[Sequence[float]], expected_count: int
    ) -> None:
        validate_embedding_batch(embeddings, expected_count)
        expected_dimensions = (
            getattr(self.embedder, "storage_dimensions", None)
            or getattr(self.embedder, "dimensions", None)
            or getattr(self.embedder, "dim_store", None)
        )
        if expected_dimensions is None:
            return
        dimensions = int(expected_dimensions)
        if any(len(vector) != dimensions for vector in embeddings):
            raise ValueError(f"Embedding vectors must have {dimensions} dimensions")

    async def _store_chunks_compat(
        self,
        parent_chunks: list[ParentChunk],
        child_chunks: list[ChildChunk],
        kwargs: dict[str, Any],
    ) -> tuple[list[str], list[str]]:
        signature = inspect.signature(self._store_chunks)
        accepts_kwargs = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in signature.parameters.values()
        )
        if not accepts_kwargs:
            kwargs = {key: value for key, value in kwargs.items() if key in signature.parameters}
        return await self._store_chunks(
            parent_chunks=parent_chunks,
            child_chunks=child_chunks,
            **kwargs,
        )

    async def _store_chunks(
        self,
        parent_chunks: list[ParentChunk],
        child_chunks: list[ChildChunk],
        *,
        document_id: Any | None = None,
        file_name: str | None = None,
        file_hash: str | None = None,
        file_path: str | None = None,
        title: str,
        collection: str | None = None,
        knowledge_base_id: str | None,
        stats: IngestStats,
        progress_callback: StoreProgressCallback | None = None,
        category: str | None = None,
        identity: DocumentIdentity | None = None,
        source_metadata: dict[str, Any] | None = None,
    ) -> tuple[list[str], list[str]]:
        """
        Store chunks in the database with retry for transient failures.

        OPTIMIZATION: Uses batch inserts to minimize network round-trips.
        With 289k chunks and batch_size=1000, this reduces calls from 289k to 290.

        Returns tuple of (parent_ids, child_ids).
        """
        retry_attempts = self.config.rag_ingest_db_retry_attempts
        backoff_min = self.config.rag_ingest_retry_backoff_min
        backoff_max = self.config.rag_ingest_retry_backoff_max
        batch_size = self.config.rag_db_batch_size
        document_id = _coerce_uuid(document_id) if document_id is not None else uuid4()
        file_name = file_name or title
        file_hash = (
            file_hash
            or hashlib.sha256(
                "\n".join(chunk.text for chunk in child_chunks).encode("utf-8")
            ).hexdigest()
        )
        collection = collection or category or self.category
        if identity is None:
            identity = _resolve_ingestion_identity(
                source=file_path or file_name,
                file_hash=file_hash,
                tenant_id=self.tenant_id,
                source_kind=SourceKind.FILE if file_path else SourceKind.TEXT,
                document_id=document_id,
            )
        source_metadata = dict(source_metadata or {})

        async for attempt in AsyncRetrying(
            retry=retry_if_exception(_is_transient_db_error),
            stop=stop_after_attempt(retry_attempts),
            wait=wait_exponential(multiplier=1, min=backoff_min, max=backoff_max),
            reraise=True,
        ):
            with attempt:
                if attempt.retry_state.attempt_number > 1:
                    stats.db_retries += 1
                    logger.warning(
                        "DB store retry %s/%s",
                        attempt.retry_state.attempt_number - 1,
                        retry_attempts - 1,
                    )

                parent_ids = []
                chunk_ids = []
                attempt_chunks_stored = 0

                # Get database connection
                pool = await self._get_db_pool()

                async with pool.acquire() as conn:
                    document_sql = """
                        INSERT INTO rag_documents (
                            id, tenant_id, hash_sha256,
                            source_id, source_kind, canonical_source, identity_contract,
                            file_name, file_path, collection, title, ingestion_status, metadata
                        )
                        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, 'processing', $12::jsonb)
                        ON CONFLICT (tenant_id, hash_sha256) DO UPDATE
                        SET file_name = COALESCE(rag_documents.file_name, EXCLUDED.file_name),
                            file_path = COALESCE(rag_documents.file_path, EXCLUDED.file_path),
                            source_id = COALESCE(rag_documents.source_id, EXCLUDED.source_id),
                            source_kind = COALESCE(rag_documents.source_kind, EXCLUDED.source_kind),
                            canonical_source = COALESCE(rag_documents.canonical_source, EXCLUDED.canonical_source),
                            identity_contract = COALESCE(rag_documents.identity_contract, EXCLUDED.identity_contract),
                            collection = COALESCE(rag_documents.collection, EXCLUDED.collection),
                            title = COALESCE(rag_documents.title, EXCLUDED.title),
                            ingestion_status = EXCLUDED.ingestion_status,
                            metadata = COALESCE(rag_documents.metadata, '{}'::jsonb)
                                || jsonb_build_object(
                                    'last_seen_source_id', EXCLUDED.source_id,
                                    'last_seen_collection', EXCLUDED.collection
                                ),
                            updated_at = CURRENT_TIMESTAMP
                        RETURNING id
                        """
                    document_args = (
                        document_id,
                        self.tenant_id,
                        file_hash,
                        str(identity.source_id),
                        identity.source_kind.value,
                        identity.metadata["canonical_source"],
                        IDENTITY_CONTRACT_VERSION,
                        file_name,
                        file_path,
                        collection,
                        title,
                        json.dumps(
                            {
                                **_identity_result_metadata(identity),
                                **source_metadata,
                                "knowledge_base_id": knowledge_base_id,
                                "source_document": file_name,
                            }
                        ),
                    )
                    document_row = await conn.fetchrow(document_sql, *document_args)
                    returned_document_id = _record_get(document_row, "id")
                    if returned_document_id is not None:
                        document_id = _coerce_uuid(returned_document_id)
                    _assign_document_id(parent_chunks, child_chunks, document_id)
                    await _execute_required_schema(
                        conn,
                        """
                        INSERT INTO rag_document_sources (
                            tenant_id, document_id, source_id, source_kind, canonical_source,
                            file_name, file_path, metadata
                        )
                        VALUES ($1, $2, $3, $4, $5, $6, $7, $8::jsonb)
                        ON CONFLICT (tenant_id, document_id, source_id) DO UPDATE
                        SET file_name = COALESCE(rag_document_sources.file_name, EXCLUDED.file_name),
                            file_path = COALESCE(rag_document_sources.file_path, EXCLUDED.file_path),
                            metadata = COALESCE(rag_document_sources.metadata, '{}'::jsonb)
                                || EXCLUDED.metadata
                        """,
                        self.tenant_id,
                        document_id,
                        str(identity.source_id),
                        identity.source_kind.value,
                        identity.metadata["canonical_source"],
                        file_name,
                        file_path,
                        json.dumps(
                            {
                                **_identity_result_metadata(identity, document_id=document_id),
                                **source_metadata,
                                "knowledge_base_id": knowledge_base_id,
                                "source_document": file_name,
                            }
                        ),
                    )
                    await _execute_required_schema(
                        conn,
                        """
                        INSERT INTO rag_document_collections (
                            tenant_id, document_id, collection
                        )
                        VALUES ($1, $2, $3)
                        ON CONFLICT (tenant_id, document_id, collection) DO NOTHING
                        """,
                        self.tenant_id,
                        document_id,
                        collection,
                    )
                    # ═══════════════════════════════════════════════════════════
                    # STORE PARENT CHUNKS (batched)
                    # ═══════════════════════════════════════════════════════════
                    parent_id_map = {}  # Map internal UUID to DB ID

                    # Prepare parent chunk data
                    parent_records: list[
                        tuple[
                            UUID,
                            UUID,
                            str,
                            int,
                            str,
                            int,
                            int | None,
                            int | None,
                            str | None,
                            float | None,
                            str,
                            str,
                        ]
                    ] = [
                        (
                            parent.id,
                            document_id,
                            self.tenant_id,
                            parent.index_in_document,
                            parent.text,
                            parent.token_count,
                            parent.page_start,
                            parent.page_end,
                            parent.section_heading,
                            parent.ocr_confidence,
                            json.dumps(
                                {
                                    **dict(getattr(parent, "metadata", {}) or {}),
                                    **source_metadata,
                                    "title": title,
                                    "knowledge_base_id": knowledge_base_id,
                                    "source_document": file_name,
                                }
                            ),
                            str(parent.id),  # Internal ID for mapping
                        )
                        for parent in parent_chunks
                    ]

                    # Batch insert parents
                    for batch_start in range(0, len(parent_records), batch_size):
                        batch = parent_records[batch_start : batch_start + batch_size]

                        # Use executemany with RETURNING via CTE
                        parent_sql = """
                            INSERT INTO rag_parent_chunks (
                                id, document_id, tenant_id, index_in_document, text,
                                token_count, page_start, page_end, section_heading,
                                ocr_confidence, metadata
                            )
                            SELECT * FROM UNNEST(
                                $1::uuid[], $2::uuid[], $3::text[], $4::int[], $5::text[],
                                $6::int[], $7::int[], $8::int[], $9::text[],
                                $10::real[], $11::jsonb[]
                            )
                            ON CONFLICT (id) DO UPDATE
                            SET text = EXCLUDED.text,
                                metadata = EXCLUDED.metadata
                            RETURNING id
                            """
                        parent_args = (
                            [r[0] for r in batch],
                            [r[1] for r in batch],
                            [r[2] for r in batch],
                            [r[3] for r in batch],
                            [r[4] for r in batch],
                            [r[5] for r in batch],
                            [r[6] for r in batch],
                            [r[7] for r in batch],
                            [r[8] for r in batch],
                            [r[9] for r in batch],
                            [r[10] for r in batch],
                        )
                        if hasattr(conn, "fetch"):
                            rows = await conn.fetch(parent_sql, *parent_args)
                        else:
                            await conn.execute(parent_sql, *parent_args)
                            rows = [{"id": r[0]} for r in batch]

                        # Map internal UUIDs to DB IDs
                        for i, row in enumerate(rows):
                            db_id = str(row["id"])
                            parent_ids.append(db_id)
                            internal_id = batch[i][11]
                            parent_id_map[internal_id] = _coerce_uuid(db_id)

                    # ═══════════════════════════════════════════════════════════
                    # STORE CHILD CHUNKS (batched)
                    # ═══════════════════════════════════════════════════════════

                    # Prepare child chunk data
                    child_records: list[
                        tuple[
                            UUID,
                            UUID | None,
                            UUID,
                            str,
                            int,
                            str,
                            int,
                            int | None,
                            int | None,
                            int | None,
                            str,
                            str,
                            str | None,
                            str | None,
                            bytes | None,
                            str,
                        ]
                    ] = []
                    for chunk in child_chunks:
                        parent_db_id = (
                            parent_id_map.get(str(chunk.parent_id)) if chunk.parent_id else None
                        )
                        child_records.append(
                            (
                                chunk.id,
                                parent_db_id,
                                document_id,
                                self.tenant_id,
                                chunk.index_in_parent,
                                chunk.text,
                                chunk.token_count,
                                chunk.start_char_offset,
                                chunk.end_char_offset,
                                chunk.page,
                                chunk.modality.value if hasattr(chunk, "modality") else "text",
                                chunk.content_hash,
                                _hot_vector_literal(self.config, chunk.embedding),
                                _hot_vector_literal(self.config, chunk.image_embedding),
                                chunk.image_data,
                                json.dumps(
                                    {
                                        **dict(getattr(chunk, "metadata", {}) or {}),
                                        **source_metadata,
                                        "title": title,
                                        "knowledge_base_id": knowledge_base_id,
                                        "source_document": file_name,
                                        "collection": collection,
                                    }
                                ),
                            )
                        )

                    unique_child_records_by_hash: dict[str, tuple[Any, ...]] = {}
                    for record in child_records:
                        unique_child_records_by_hash.setdefault(record[11], record)
                    unique_child_records = list(unique_child_records_by_hash.values())
                    child_id_by_content_hash: dict[str, str] = {}

                    # Batch insert children
                    total_batches = (len(unique_child_records) + batch_size - 1) // batch_size
                    for batch_idx, batch_start in enumerate(
                        range(0, len(unique_child_records), batch_size)
                    ):
                        child_batch = unique_child_records[batch_start : batch_start + batch_size]

                        child_sql = """
                            INSERT INTO rag_child_chunks (
                                id, parent_id, document_id, tenant_id, index_in_parent,
                                text, token_count, start_char_offset, end_char_offset,
                                page, modality, content_hash, embedding_1024,
                                image_embedding_1024, image_data, metadata
                            )
                            SELECT * FROM UNNEST(
                                $1::uuid[], $2::uuid[], $3::uuid[], $4::text[],
                                $5::int[], $6::text[], $7::int[], $8::int[], $9::int[],
                                $10::int[], $11::text[], $12::text[], $13::vector[],
                                $14::vector[], $15::bytea[], $16::jsonb[]
                            )
                            ON CONFLICT (tenant_id, content_hash) DO UPDATE
                            SET embedding_1024 = COALESCE(
                                    rag_child_chunks.embedding_1024,
                                    EXCLUDED.embedding_1024
                                ),
                                image_embedding_1024 = COALESCE(
                                    rag_child_chunks.image_embedding_1024,
                                    EXCLUDED.image_embedding_1024
                                ),
                                image_data = COALESCE(rag_child_chunks.image_data, EXCLUDED.image_data)
                            RETURNING id, content_hash
                            """
                        child_args = (
                            [r[0] for r in child_batch],
                            [r[1] for r in child_batch],
                            [r[2] for r in child_batch],
                            [r[3] for r in child_batch],
                            [r[4] for r in child_batch],
                            [r[5] for r in child_batch],
                            [r[6] for r in child_batch],
                            [r[7] for r in child_batch],
                            [r[8] for r in child_batch],
                            [r[9] for r in child_batch],
                            [r[10] for r in child_batch],
                            [r[11] for r in child_batch],
                            [r[12] for r in child_batch],
                            [r[13] for r in child_batch],
                            [r[14] for r in child_batch],
                            [r[15] for r in child_batch],
                        )
                        if hasattr(conn, "fetch"):
                            rows = await conn.fetch(child_sql, *child_args)
                        else:
                            await conn.execute(child_sql, *child_args)
                            rows = [{"id": r[0]} for r in child_batch]

                        for index, row in enumerate(rows):
                            returned_child_id = str(row["id"])
                            content_hash = str(
                                _record_get(row, "content_hash") or child_batch[index][11]
                            )
                            child_id_by_content_hash[content_hash] = returned_child_id

                        attempt_chunks_stored += len(rows)

                        await _notify_store_progress(
                            progress_callback, batch_idx + 1, total_batches
                        )

                    occurrence_records: list[tuple[Any, ...]] = []
                    for index_in_document, record in enumerate(child_records):
                        content_hash = record[11]
                        occurrence_child_id = child_id_by_content_hash.get(content_hash)
                        if occurrence_child_id is None:
                            continue
                        chunk_uuid = _coerce_uuid(occurrence_child_id)
                        occurrence = resolve_chunk_occurrence_id(
                            document_id=document_id,
                            chunk_id=chunk_uuid,
                            index_in_document=index_in_document,
                            text=record[5],
                            parent_id=_coerce_uuid(record[1]) if record[1] else None,
                            index_in_parent=record[4],
                            chunker_version=CHUNKER_CONTRACT_VERSION,
                        )
                        child_chunks[index_in_document].id = chunk_uuid
                        child_chunks[index_in_document].occurrence_id = occurrence.value
                        child_chunks[index_in_document].metadata["occurrence_id"] = str(
                            occurrence.value
                        )
                        child_chunks[index_in_document].metadata["occurrence_key"] = (
                            occurrence.canonical
                        )
                        chunk_ids.append(occurrence_child_id)
                        occurrence_records.append(
                            (
                                occurrence.value,
                                self.tenant_id,
                                occurrence.canonical,
                                document_id,
                                record[1],
                                chunk_uuid,
                                index_in_document,
                                record[4],
                                CHUNKER_CONTRACT_VERSION,
                                record[7],
                                record[8],
                                record[9],
                                json.dumps(
                                    {
                                        **(json.loads(record[15]) if record[15] else {}),
                                        "content_hash": content_hash,
                                        "source_id": str(identity.source_id),
                                        "source_ids": [str(identity.source_id)],
                                    }
                                ),
                            )
                        )
                    if occurrence_records:
                        await _execute_required_schema(
                            conn,
                            """
                            INSERT INTO rag_chunk_occurrences (
                                id, tenant_id, occurrence_key, document_id, parent_id, chunk_id,
                                index_in_document, index_in_parent, chunker_version,
                                start_char_offset, end_char_offset, page, metadata
                            )
                            SELECT * FROM UNNEST(
                                $1::uuid[], $2::text[], $3::text[], $4::uuid[], $5::uuid[],
                                $6::uuid[], $7::int[], $8::int[], $9::text[], $10::int[],
                                $11::int[], $12::int[], $13::jsonb[]
                            )
                            ON CONFLICT (tenant_id, occurrence_key) DO UPDATE
                            SET metadata =
                                COALESCE(rag_chunk_occurrences.metadata, '{}'::jsonb)
                                || (EXCLUDED.metadata - 'source_id' - 'source_ids')
                                || jsonb_build_object(
                                    'source_id',
                                    COALESCE(
                                        rag_chunk_occurrences.metadata->'source_id',
                                        EXCLUDED.metadata->'source_id'
                                    ),
                                    'source_ids',
                                    (
                                        SELECT COALESCE(jsonb_agg(to_jsonb(source_id) ORDER BY source_id), '[]'::jsonb)
                                        FROM (
                                            SELECT DISTINCT source_id
                                            FROM jsonb_array_elements_text(
                                                COALESCE(
                                                    rag_chunk_occurrences.metadata->'source_ids',
                                                    '[]'::jsonb
                                                )
                                                || CASE
                                                    WHEN rag_chunk_occurrences.metadata ? 'source_id'
                                                    THEN jsonb_build_array(
                                                        rag_chunk_occurrences.metadata->>'source_id'
                                                    )
                                                    ELSE '[]'::jsonb
                                                END
                                                || COALESCE(EXCLUDED.metadata->'source_ids', '[]'::jsonb)
                                                || CASE
                                                    WHEN EXCLUDED.metadata ? 'source_id'
                                                    THEN jsonb_build_array(EXCLUDED.metadata->>'source_id')
                                                    ELSE '[]'::jsonb
                                                END
                                            ) AS occurrence_source_aliases(source_id)
                                        ) AS distinct_occurrence_source_aliases
                                    )
                                )
                            """,
                            [r[0] for r in occurrence_records],
                            [r[1] for r in occurrence_records],
                            [r[2] for r in occurrence_records],
                            [r[3] for r in occurrence_records],
                            [r[4] for r in occurrence_records],
                            [r[5] for r in occurrence_records],
                            [r[6] for r in occurrence_records],
                            [r[7] for r in occurrence_records],
                            [r[8] for r in occurrence_records],
                            [r[9] for r in occurrence_records],
                            [r[10] for r in occurrence_records],
                            [r[11] for r in occurrence_records],
                            [r[12] for r in occurrence_records],
                        )
                    await self._persist_embedding_artifacts(conn, child_chunks)
                    await conn.execute(
                        """
                        UPDATE rag_documents
                        SET ingestion_status = 'completed',
                            updated_at = CURRENT_TIMESTAMP
                        WHERE tenant_id = $1 AND id = $2
                        """,
                        self.tenant_id,
                        document_id,
                    )
                    logger.info(
                        f"Stored {len(parent_ids)} parents and {len(chunk_ids)} chunks "
                        f"in {total_batches} batches"
                    )

                stats.chunks_stored += attempt_chunks_stored
                return parent_ids, chunk_ids

        return [], []

    async def _get_db_pool(self):
        """Get or create database connection pool."""
        if self._db_pool is None:
            try:
                import asyncpg

                raw_pool = await asyncpg.create_pool(
                    self.config.database_url,
                    min_size=2,
                    max_size=self.config.database_pool_size,
                )
                self._db_pool = TenantScopedPool(raw_pool, self.tenant_id)
                self._owns_pool = True
            except ImportError:
                raise RuntimeError("asyncpg is required for database operations") from None
        return self._db_pool

    async def count_tenant_documents(self) -> int:
        """Return the number of stored documents for this tenant."""
        pool = await self._get_db_pool()
        async with pool.acquire() as conn:
            value = await conn.fetchval(
                "SELECT COUNT(*) FROM rag_documents WHERE tenant_id = $1",
                self.tenant_id,
            )
        return int(value or 0)

    async def check_already_ingested(self, file_paths: Sequence[str | Path]) -> set[str]:
        """Return input paths whose file hash is already present for this tenant."""
        paths = [Path(path) for path in file_paths]
        hashes_by_path = {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths
            if path.exists()
        }
        if not hashes_by_path:
            return set()
        pool = await self._get_db_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT hash_sha256
                FROM rag_documents
                WHERE tenant_id = $1 AND hash_sha256 = ANY($2::text[])
                """,
                self.tenant_id,
                list(hashes_by_path.values()),
            )
        existing_hashes = {str(row["hash_sha256"]) for row in rows}
        return {path for path, digest in hashes_by_path.items() if digest in existing_hashes}

    async def close(self) -> None:
        """Close resources owned by this ingestor."""
        if self._db_pool and self._owns_pool:
            close = getattr(self._db_pool, "close", None)
            raw_pool = getattr(self._db_pool, "raw_pool", None)
            if close is not None:
                await close()
            elif raw_pool is not None:
                await raw_pool.close()
        self._db_pool = None
        self._owns_pool = True

        if self._owns_embedder and self._embedder is not None and not self._embedder_closed:
            close_embedder = getattr(self._embedder, "close", None)
            if close_embedder is not None:
                result = close_embedder()
                if inspect.isawaitable(result):
                    await result
            self._embedder_closed = True
            self._embedder = None

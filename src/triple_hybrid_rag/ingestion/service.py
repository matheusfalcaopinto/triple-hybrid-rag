"""
Canonical async ingestion service.

The service is the convergence seam for ingestion callers.  It owns durable-ish
job state, document receipts, stage resumability, and evidence hooks while the
default strategy delegates rich parsing/OCR/chunk/embed/store behavior to the
existing retry-safe ``Ingestor`` implementation.
"""

from __future__ import annotations

import asyncio
import hashlib
import mimetypes
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol, cast
from uuid import UUID, uuid4

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.contracts import ArtifactKind, DocumentReceipt, EvidenceLink, SpanOffsets
from triple_hybrid_rag.core.entity_extractor import (
    EntityRelationExtractor,
    GraphEntityStore,
    GraphExtractionResult,
)
from triple_hybrid_rag.ingestion.ingest import Ingestor, IngestResult, IngestStats
from triple_hybrid_rag.object_storage import LocalFileObjectStorage
from triple_hybrid_rag.provenance import AsyncDBProvenanceRepository, ProvenanceRepository
from triple_hybrid_rag.types import ChildChunk, Modality
from triple_hybrid_rag.workflows import AsyncDBWorkflowJobStore, WorkflowJobState, WorkflowJobStore

RECEIPT_STAGE = "receipt"
PARSING_STAGE = "parsing"
OCR_STAGE = "ocr"
CHUNKING_STAGE = "chunking"
EMBEDDING_STAGE = "embedding"
STORAGE_STAGE = "storage"
EVIDENCE_STAGE = "evidence"
ENTITY_EXTRACTION_STAGE = "entity_extraction"

CANONICAL_INGESTION_STAGES: tuple[str, ...] = (
    RECEIPT_STAGE,
    PARSING_STAGE,
    OCR_STAGE,
    CHUNKING_STAGE,
    EMBEDDING_STAGE,
    STORAGE_STAGE,
    EVIDENCE_STAGE,
    ENTITY_EXTRACTION_STAGE,
)


def _non_empty_error(value: object, *, fallback: str) -> str:
    """Return a non-empty error string for persisted job state."""

    message = str(value).strip() if value is not None else ""
    return message or fallback


StageProgressCallback = Callable[["IngestionJobState"], None]
StageHandler = Callable[["IngestionWorkflowContext"], Awaitable[None]]


@dataclass(frozen=True)
class IngestionServiceRequest:
    """Input contract for a canonical ingestion run."""

    file_path: str | Path
    tenant_id: str = "default"
    collection: str = "general"
    title: str | None = None
    job_id: str | None = None
    subject_id: str | None = None
    knowledge_base_id: str | None = None
    access_policy_id: str = "default"
    create_new_version: bool = False
    resume: bool = True


@dataclass
class IngestionJobState:
    """Resumable workflow state for a single ingestion job."""

    job_id: str
    tenant_id: str
    source_uri: str
    collection: str
    status: str = "pending"
    active_stage: str | None = None
    completed_stages: list[str] = field(default_factory=list)
    document_id: str | None = None
    receipt: DocumentReceipt | None = None
    result: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    entity_extraction_status: str | None = None
    entity_extraction_result: dict[str, Any] | None = None
    entity_extraction_error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    attempts: dict[str, int] = field(default_factory=dict)

    def mark_completed(self, stage: str) -> None:
        """Record a completed stage once, preserving original order."""

        if stage not in self.completed_stages:
            self.completed_stages.append(stage)


@dataclass
class IngestionWorkflowContext:
    """Mutable context shared by canonical ingestion stages."""

    request: IngestionServiceRequest
    state: IngestionJobState
    receipt: DocumentReceipt | None = None
    legacy_result: IngestResult | None = None
    stage_outputs: dict[str, Any] = field(default_factory=dict)

    @property
    def should_skip_processing(self) -> bool:
        """Return true when receipt dedupe makes downstream work unnecessary."""

        receipt_output = self.stage_outputs.get(RECEIPT_STAGE, {})
        return isinstance(receipt_output, dict) and receipt_output.get("dedupe_action") == "reused"


@dataclass
class IngestionServiceResult:
    """Result returned to CLI/API/RAG adapters."""

    success: bool
    source_document: str
    stats: IngestStats
    job_id: str
    receipt: DocumentReceipt | None = None
    chunk_ids: list[str] = field(default_factory=list)
    parent_ids: list[str] = field(default_factory=list)
    completed_stages: list[str] = field(default_factory=list)
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class IngestionJobStore(Protocol):
    """Minimal async job-state persistence seam."""

    async def get(self, job_id: str) -> IngestionJobState | None:
        """Return stored state for a job."""

    async def save(self, state: IngestionJobState) -> None:
        """Persist the latest job state."""


class InMemoryIngestionJobStore:
    """Deterministic in-memory job store for tests and local adapters."""

    def __init__(self) -> None:
        self._states: dict[str, IngestionJobState] = {}

    async def get(self, job_id: str) -> IngestionJobState | None:
        return self._states.get(job_id)

    async def save(self, state: IngestionJobState) -> None:
        self._states[state.job_id] = state


class WorkflowBackedIngestionJobStore:
    """Ingestion job-state adapter backed by the generic durable workflow store."""

    workflow_name = "canonical_ingestion"

    def __init__(self, workflow_store: WorkflowJobStore) -> None:
        self.workflow_store = workflow_store

    async def get(self, job_id: str) -> IngestionJobState | None:
        workflow_state = await self.workflow_store.get(job_id)
        if workflow_state is None:
            return None
        return _ingestion_state_from_workflow_state(workflow_state)

    async def save(self, state: IngestionJobState) -> None:
        await self.workflow_store.save(
            _workflow_state_from_ingestion_state(state, self.workflow_name)
        )


class IngestionWorkflowStrategy(Protocol):
    """Stage hooks used by the canonical service."""

    async def parse(self, context: IngestionWorkflowContext) -> None:
        """Parse native document content."""

    async def process_ocr(self, context: IngestionWorkflowContext) -> None:
        """Apply OCR/image strategy if needed."""

    async def chunk(self, context: IngestionWorkflowContext) -> None:
        """Create retrieval chunks."""

    async def embed(self, context: IngestionWorkflowContext) -> None:
        """Create embeddings for retrieval units."""

    async def store(self, context: IngestionWorkflowContext) -> None:
        """Persist document and retrieval units."""

    async def close(self) -> None:
        """Release strategy resources."""


class LegacyIngestorStrategy:
    """Compatibility strategy backed by the existing rich ``Ingestor``."""

    workflow_stages: tuple[str, ...] = (
        RECEIPT_STAGE,
        STORAGE_STAGE,
        EVIDENCE_STAGE,
        ENTITY_EXTRACTION_STAGE,
    )

    def __init__(
        self,
        *,
        tenant_id: str,
        collection: str,
        config: RAGConfig | None = None,
        pool: Any | None = None,
    ) -> None:
        self.ingestor = Ingestor(
            tenant_id=tenant_id,
            category=collection,
            config=config,
            pool=pool,
        )

    async def parse(self, context: IngestionWorkflowContext) -> None:
        context.stage_outputs[PARSING_STAGE] = {"skipped": True, "reason": "legacy_atomic"}

    async def process_ocr(self, context: IngestionWorkflowContext) -> None:
        context.stage_outputs[OCR_STAGE] = {"skipped": True, "reason": "legacy_atomic"}

    async def chunk(self, context: IngestionWorkflowContext) -> None:
        context.stage_outputs[CHUNKING_STAGE] = {"skipped": True, "reason": "legacy_atomic"}

    async def embed(self, context: IngestionWorkflowContext) -> None:
        context.stage_outputs[EMBEDDING_STAGE] = {"skipped": True, "reason": "legacy_atomic"}

    async def store(self, context: IngestionWorkflowContext) -> None:
        request = context.request
        result = await self.ingestor.ingest_file(
            file_path=request.file_path,
            title=request.title,
            category=request.collection,
            knowledge_base_id=request.knowledge_base_id,
            document_id=UUID(context.receipt.document_id) if context.receipt else None,
        )
        context.legacy_result = result
        context.stage_outputs[STORAGE_STAGE] = result
        if not result.success:
            raise RuntimeError(
                _non_empty_error(result.error, fallback="legacy ingestion failed without details")
            )

    async def close(self) -> None:
        await self.ingestor.close()

    async def count_tenant_documents(self) -> int:
        return int(await self.ingestor.count_tenant_documents())

    async def check_already_ingested(self, file_paths: Sequence[str | Path]) -> set[str]:
        return cast(set[str], await self.ingestor.check_already_ingested(file_paths))


class CanonicalIngestionService:
    """Async ingestion service used by CLI, API/dashboard, and ``RAG.ingest``."""

    def __init__(
        self,
        *,
        tenant_id: str = "default",
        collection: str = "general",
        config: RAGConfig | None = None,
        pool: Any | None = None,
        strategy: IngestionWorkflowStrategy | None = None,
        job_store: IngestionJobStore | None = None,
        provenance: ProvenanceRepository | None = None,
        object_storage: Any | None = None,
        stage_handlers: Mapping[str, StageHandler] | None = None,
    ) -> None:
        self.config = config or RAGConfig()
        self.tenant_id = tenant_id
        self.collection = collection
        self.strategy = strategy or LegacyIngestorStrategy(
            tenant_id=tenant_id,
            collection=collection,
            config=self.config,
            pool=pool,
        )
        self.job_store = job_store or _default_ingestion_job_store(pool)
        self.provenance = provenance or _default_provenance_repository(pool)
        self.object_storage = object_storage
        self.pool = pool
        self.stage_handlers = dict(stage_handlers or {})
        self.workflow_stages = _workflow_stages_for_strategy(self.strategy)

    async def ingest_file(
        self,
        request: IngestionServiceRequest,
        progress_callback: StageProgressCallback | None = None,
    ) -> IngestionServiceResult:
        """Run or resume canonical ingestion for one file."""

        request = self._normalize_request(request)
        state = await self._load_or_create_state(request)
        context = IngestionWorkflowContext(request=request, state=state, receipt=state.receipt)

        for stage in self.workflow_stages:
            if request.resume and stage in state.completed_stages:
                continue
            try:
                await self._mark_stage_running(state, stage, progress_callback)
                await self._run_stage(stage, context)
                await self._mark_stage_completed(state, stage, context, progress_callback)
            except Exception as exc:
                return await self._mark_failed(state, context, exc, progress_callback)

        state.status = "completed"
        state.active_stage = None
        state.error = None
        state.result = self._result_payload(context)
        await self.job_store.save(state)
        if progress_callback:
            progress_callback(state)
        return self._build_result(context, success=True)

    async def ingest_batch(
        self,
        file_paths: Sequence[str | Path],
        *,
        category: str | None = None,
        max_concurrent: int = 4,
        file_callback: Callable[[str, bool, str | None], None] | None = None,
    ) -> list[IngestionServiceResult]:
        """Ingest many files with bounded concurrency."""

        semaphore = asyncio.Semaphore(max_concurrent)

        async def _run(path: str | Path) -> IngestionServiceResult:
            async with semaphore:
                request = IngestionServiceRequest(
                    file_path=path,
                    tenant_id=self.tenant_id,
                    collection=category or self.collection,
                )
                result = await self.ingest_file(request)
                if file_callback:
                    file_callback(str(path), result.success, result.error)
                return result

        return list(await asyncio.gather(*[_run(path) for path in file_paths]))

    async def count_tenant_documents(self) -> int:
        """Return the tenant document count when the strategy supports it."""

        counter = getattr(self.strategy, "count_tenant_documents", None)
        if counter is None:
            return 0
        return int(await counter())

    async def check_already_ingested(self, file_paths: Sequence[str | Path]) -> set[str]:
        """Return paths already present in storage when the strategy supports it."""

        checker = getattr(self.strategy, "check_already_ingested", None)
        if checker is None:
            return set()
        return set(await checker(file_paths))

    async def repair_entity_extraction(
        self,
        *,
        tenant_id: str,
        document_id: str | UUID,
        chunk_ids: Sequence[str | UUID] | None = None,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        """Re-run entity extraction for stored chunks without duplicating graph artifacts."""

        try:
            chunks = await self._rehydrate_entity_extraction_chunks(
                tenant_id=tenant_id,
                document_id=document_id,
                chunk_ids=chunk_ids,
            )
            outcome = await self._extract_and_store_entities(
                chunks=chunks,
                tenant_id=tenant_id,
                document_id=document_id,
            )
        except Exception as exc:
            outcome = _entity_extraction_outcome(
                status="failed",
                extraction=GraphExtractionResult(status="failed", error=str(exc)),
                store_result=None,
                error=str(exc),
            )
        if job_id is not None:
            state = await self.job_store.get(job_id)
            if state is not None:
                state.entity_extraction_status = str(outcome["status"])
                state.entity_extraction_result = dict(outcome["result"])
                state.entity_extraction_error = outcome.get("error")
                await self.job_store.save(state)
        return outcome

    async def close(self) -> None:
        await self.strategy.close()

    def _normalize_request(self, request: IngestionServiceRequest) -> IngestionServiceRequest:
        path = Path(request.file_path).expanduser().resolve()
        return IngestionServiceRequest(
            file_path=path,
            tenant_id=request.tenant_id or self.tenant_id,
            collection=request.collection or self.collection,
            title=request.title,
            job_id=request.job_id,
            subject_id=request.subject_id,
            knowledge_base_id=request.knowledge_base_id,
            access_policy_id=request.access_policy_id,
            create_new_version=request.create_new_version,
            resume=request.resume,
        )

    async def _load_or_create_state(self, request: IngestionServiceRequest) -> IngestionJobState:
        job_id = request.job_id or str(uuid4())
        existing = await self.job_store.get(job_id)
        if existing is not None and request.resume:
            existing.status = "processing"
            existing.error = None
            existing.metadata.setdefault("workflow_stages", list(self.workflow_stages))
            await self.job_store.save(existing)
            return existing
        state = IngestionJobState(
            job_id=job_id,
            tenant_id=request.tenant_id,
            source_uri=str(request.file_path),
            collection=request.collection,
            status="processing",
            metadata={"workflow_stages": list(self.workflow_stages)},
        )
        await self.job_store.save(state)
        return state

    async def _mark_stage_running(
        self,
        state: IngestionJobState,
        stage: str,
        progress_callback: StageProgressCallback | None,
    ) -> None:
        state.status = "processing"
        state.active_stage = stage
        state.error = None
        state.metadata["workflow_stages"] = list(self.workflow_stages)
        state.attempts[stage] = state.attempts.get(stage, 0) + 1
        await self.job_store.save(state)
        if progress_callback:
            progress_callback(state)

    async def _mark_stage_completed(
        self,
        state: IngestionJobState,
        stage: str,
        context: IngestionWorkflowContext,
        progress_callback: StageProgressCallback | None,
    ) -> None:
        state.mark_completed(stage)
        state.receipt = context.receipt
        state.document_id = context.receipt.document_id if context.receipt else state.document_id
        state.active_stage = None
        await self.job_store.save(state)
        if progress_callback:
            progress_callback(state)

    async def _mark_failed(
        self,
        state: IngestionJobState,
        context: IngestionWorkflowContext,
        exc: Exception,
        progress_callback: StageProgressCallback | None,
    ) -> IngestionServiceResult:
        state.status = "failed"
        state.error = _non_empty_error(exc, fallback=type(exc).__name__)
        await self.job_store.save(state)
        if progress_callback:
            progress_callback(state)
        return self._build_result(context, success=False, error=state.error)

    async def _run_stage(self, stage: str, context: IngestionWorkflowContext) -> None:
        handler = self.stage_handlers.get(stage)
        if handler is not None:
            await handler(context)
            return
        if stage == RECEIPT_STAGE:
            await self._write_receipt(context)
        elif stage == PARSING_STAGE:
            if context.should_skip_processing:
                return
            await self.strategy.parse(context)
        elif stage == OCR_STAGE:
            if context.should_skip_processing:
                return
            await self.strategy.process_ocr(context)
        elif stage == CHUNKING_STAGE:
            if context.should_skip_processing:
                return
            await self.strategy.chunk(context)
        elif stage == EMBEDDING_STAGE:
            if context.should_skip_processing:
                return
            await self.strategy.embed(context)
        elif stage == STORAGE_STAGE:
            if context.should_skip_processing:
                return
            await self.strategy.store(context)
        elif stage == EVIDENCE_STAGE:
            await self._write_evidence(context)
        elif stage == ENTITY_EXTRACTION_STAGE:
            await self._run_entity_extraction(context)
        else:
            raise ValueError(f"Unknown ingestion stage: {stage}")

    async def _write_receipt(self, context: IngestionWorkflowContext) -> None:
        request = context.request
        content = await asyncio.to_thread(Path(request.file_path).read_bytes)
        checksum = hashlib.sha256(content).hexdigest()
        mime_type = mimetypes.guess_type(str(request.file_path))[0] or "application/octet-stream"

        existing = await self.provenance.latest_document_receipt_for_checksum(
            request.tenant_id, checksum
        )
        if existing is not None and not request.create_new_version:
            context.receipt = existing
            context.state.receipt = existing
            context.state.document_id = existing.document_id
            context.stage_outputs[RECEIPT_STAGE] = {
                "dedupe_action": "reused",
                "document_id": existing.document_id,
                "version": existing.version,
            }
            return

        object_ref = await self._put_source_object(content, request=request)
        version = _next_receipt_version(
            await self.provenance.get_document_receipts_by_checksum(request.tenant_id, checksum)
        )
        receipt = DocumentReceipt(
            document_id=context.state.document_id or str(uuid4()),
            tenant_id=request.tenant_id,
            source_uri=str(request.file_path),
            checksum=checksum,
            mime_type=mime_type,
            language="unknown",
            version=version,
            status="received",
            access_policy_id=request.access_policy_id,
            object_ref=object_ref,
            metadata={
                "collection": request.collection,
                "title": request.title or Path(request.file_path).stem,
                "subject_id": request.subject_id,
                "object_ref": object_ref,
                "parser_status": "pending",
                "dedupe_action": "new_version" if existing is not None else "created",
            },
        )
        context.receipt = receipt
        context.state.receipt = receipt
        context.state.document_id = receipt.document_id
        await self.provenance.put_document_receipt(receipt)
        context.stage_outputs[RECEIPT_STAGE] = {
            "dedupe_action": receipt.metadata["dedupe_action"],
            "document_id": receipt.document_id,
            "version": receipt.version,
            "object_ref": object_ref,
        }

    async def _put_source_object(self, content: bytes, *, request: IngestionServiceRequest) -> str:
        storage = self.object_storage or LocalFileObjectStorage(
            Path(request.file_path).parent / ".thr_objects"
        )
        return str(
            await storage.put_object(
                content, tenant_id=request.tenant_id, name=Path(request.file_path).name
            )
        )

    async def _write_evidence(self, context: IngestionWorkflowContext) -> None:
        if context.receipt is None or context.legacy_result is None:
            return
        span_by_chunk = _span_metadata_by_chunk(context.legacy_result)
        for index, chunk_id in enumerate(context.legacy_result.chunk_ids, start=1):
            span_metadata = span_by_chunk.get(chunk_id, {})
            span_offsets = SpanOffsets(
                page_start=span_metadata.get("page_start"),
                page_end=span_metadata.get("page_end"),
                char_start=span_metadata.get("char_start"),
                char_end=span_metadata.get("char_end"),
            )
            evidence = EvidenceLink(
                evidence_id=f"{context.receipt.document_id}:chunk:{index}",
                tenant_id=context.receipt.tenant_id,
                owner_type=ArtifactKind.CHUNK,
                owner_id=chunk_id,
                document_id=context.receipt.document_id,
                chunk_id=chunk_id,
                span_offsets=span_offsets,
                weight=1.0,
                extractor_id="canonical-ingestion-service",
                model_id="legacy-ingestor",
                provider="triple-hybrid-rag",
                provider_version="1",
                citation_label=f"c{index}",
                metadata={
                    "source_uri": span_metadata.get("source_uri") or context.receipt.source_uri,
                    "span_available": any(
                        span_metadata.get(key) is not None
                        for key in ("page_start", "page_end", "char_start", "char_end")
                    ),
                },
            )
            await self.provenance.put_evidence_link(evidence)

    async def _run_entity_extraction(self, context: IngestionWorkflowContext) -> None:
        state = context.state
        if not self.config.rag_entity_extraction_enabled:
            outcome = _entity_extraction_outcome(
                status="skipped",
                extraction=GraphExtractionResult(status="skipped"),
                store_result=None,
                error=None,
            )
        elif state.document_id is None:
            outcome = _entity_extraction_outcome(
                status="failed",
                extraction=GraphExtractionResult(status="failed", error="missing document_id"),
                store_result=None,
                error="missing document_id",
            )
        else:
            try:
                chunk_ids = (
                    context.legacy_result.chunk_ids if context.legacy_result is not None else None
                )
                chunks = await self._rehydrate_entity_extraction_chunks(
                    tenant_id=state.tenant_id,
                    document_id=state.document_id,
                    chunk_ids=chunk_ids,
                )
                outcome = await self._extract_and_store_entities(
                    chunks=chunks,
                    tenant_id=state.tenant_id,
                    document_id=state.document_id,
                )
            except Exception as exc:
                outcome = _entity_extraction_outcome(
                    status="failed",
                    extraction=GraphExtractionResult(status="failed", error=str(exc)),
                    store_result=None,
                    error=str(exc),
                )

        state.entity_extraction_status = str(outcome["status"])
        state.entity_extraction_result = dict(outcome["result"])
        state.entity_extraction_error = outcome.get("error")
        context.stage_outputs[ENTITY_EXTRACTION_STAGE] = outcome

    async def _extract_and_store_entities(
        self,
        *,
        chunks: list[ChildChunk],
        tenant_id: str,
        document_id: str | UUID,
    ) -> dict[str, Any]:
        extractor = EntityRelationExtractor(config=self.config)
        extraction_chunks = _entity_extraction_chunks(chunks, self.config)
        extraction = await extractor.extract(extraction_chunks)
        store_result: dict[str, int] | None = None
        error = extraction.error if extraction.status == "failed" else None

        if extraction.status != "failed" and not extraction.is_empty:
            entity_store = GraphEntityStore(
                config=self.config, pool=await self._entity_extraction_pool()
            )
            try:
                store_result = await entity_store.store(
                    result=extraction,
                    chunks=extraction_chunks,
                    tenant_id=tenant_id,
                    document_id=document_id
                    if isinstance(document_id, UUID)
                    else UUID(str(document_id)),
                )
            finally:
                await entity_store.close()

        return _entity_extraction_outcome(
            status=extraction.status,
            extraction=extraction,
            store_result=store_result,
            error=error,
        )

    async def _entity_extraction_pool(self) -> Any:
        if self.pool is not None:
            return self.pool
        ingestor = getattr(self.strategy, "ingestor", None)
        pool_getter = getattr(ingestor, "_get_db_pool", None)
        if pool_getter is not None:
            return await pool_getter()
        raise RuntimeError("entity extraction requires a database pool")

    async def _rehydrate_entity_extraction_chunks(
        self,
        *,
        tenant_id: str,
        document_id: str | UUID,
        chunk_ids: Sequence[str | UUID] | None = None,
    ) -> list[ChildChunk]:
        pool = await self._entity_extraction_pool()
        requested_ids = [str(chunk_id) for chunk_id in chunk_ids or []]
        async with pool.acquire() as conn:
            if requested_ids:
                rows = await conn.fetch(
                    """
                    SELECT id, parent_id, document_id, tenant_id, index_in_parent, text,
                           token_count, start_char_offset, end_char_offset, page, modality,
                           content_hash, image_data, metadata, created_at
                    FROM rag_child_chunks
                    WHERE tenant_id = $1 AND document_id = $2::uuid AND id = ANY($3::uuid[])
                    ORDER BY index_in_parent, id
                    """,
                    tenant_id,
                    str(document_id),
                    requested_ids,
                )
            else:
                rows = await conn.fetch(
                    """
                    SELECT id, parent_id, document_id, tenant_id, index_in_parent, text,
                           token_count, start_char_offset, end_char_offset, page, modality,
                           content_hash, image_data, metadata, created_at
                    FROM rag_child_chunks
                    WHERE tenant_id = $1 AND document_id = $2::uuid
                    ORDER BY index_in_parent, id
                    """,
                    tenant_id,
                    str(document_id),
                )
        return [_child_chunk_from_row(row) for row in rows]

    def _result_payload(self, context: IngestionWorkflowContext) -> dict[str, Any]:
        legacy = context.legacy_result
        if legacy is None:
            return {}
        stats = asdict(legacy.stats)
        for key in ("start_time", "end_time"):
            value = stats.get(key)
            if isinstance(value, datetime):
                stats[key] = value.isoformat()
        return {
            "document_id": context.state.document_id,
            "chunk_ids": list(legacy.chunk_ids),
            "parent_ids": list(legacy.parent_ids),
            "stats": stats,
            "entity_extraction_status": context.state.entity_extraction_status,
            "entity_extraction_result": context.state.entity_extraction_result,
            "entity_extraction_error": context.state.entity_extraction_error,
        }

    def _build_result(
        self,
        context: IngestionWorkflowContext,
        *,
        success: bool,
        error: str | None = None,
    ) -> IngestionServiceResult:
        legacy = context.legacy_result
        stats = legacy.stats if legacy is not None else IngestStats()
        source_document = Path(context.request.file_path).name
        chunk_ids = list(legacy.chunk_ids) if legacy is not None else []
        parent_ids = list(legacy.parent_ids) if legacy is not None else []
        result_error = error or (legacy.error if legacy is not None else None)
        document_id = context.state.document_id
        if legacy is not None and isinstance(legacy.metadata.get("document_id"), str):
            document_id = str(legacy.metadata["document_id"])
        return IngestionServiceResult(
            success=success,
            source_document=source_document,
            stats=stats,
            job_id=context.state.job_id,
            receipt=context.receipt,
            chunk_ids=chunk_ids,
            parent_ids=parent_ids,
            completed_stages=list(context.state.completed_stages),
            error=result_error,
            metadata={
                "attempts": dict(context.state.attempts),
                "document_id": document_id,
                "workflow_stages": list(self.workflow_stages),
                "entity_extraction_status": context.state.entity_extraction_status,
                "entity_extraction_result": context.state.entity_extraction_result,
                "entity_extraction_error": context.state.entity_extraction_error,
            },
        )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _default_ingestion_job_store(pool: Any | None) -> IngestionJobStore:
    if pool is not None:
        return WorkflowBackedIngestionJobStore(AsyncDBWorkflowJobStore(pool))
    return InMemoryIngestionJobStore()


def _default_provenance_repository(pool: Any | None) -> ProvenanceRepository:
    if pool is not None:
        return AsyncDBProvenanceRepository(pool)
    return ProvenanceRepository()


def _workflow_stages_for_strategy(strategy: IngestionWorkflowStrategy) -> tuple[str, ...]:
    stages = getattr(strategy, "workflow_stages", None)
    if stages:
        return tuple(str(stage) for stage in stages)
    return CANONICAL_INGESTION_STAGES


def _span_metadata_by_chunk(result: IngestResult) -> dict[str, dict[str, Any]]:
    spans = result.metadata.get("chunk_spans", [])
    if not isinstance(spans, list):
        return {}
    span_by_chunk = {}
    for span in spans:
        if isinstance(span, Mapping) and span.get("chunk_id") is not None:
            span_by_chunk[str(span["chunk_id"])] = dict(span)
    return span_by_chunk


def _entity_extraction_chunks(chunks: list[ChildChunk], config: RAGConfig) -> list[ChildChunk]:
    eligible = []
    for chunk in chunks:
        text = str(getattr(chunk, "text", "")).strip()
        if not text or text.startswith("[Image from page "):
            continue
        eligible.append(chunk)

    max_chunks = int(getattr(config, "rag_entity_extraction_max_chunks", 0) or 0)
    if max_chunks > 0:
        return eligible[:max_chunks]
    return eligible


def _entity_extraction_outcome(
    *,
    status: str,
    extraction: GraphExtractionResult,
    store_result: dict[str, int] | None,
    error: str | None,
) -> dict[str, Any]:
    counts = store_result or {"entities": 0, "mentions": 0, "relations": 0, "candidate_facts": 0}
    result = {
        "entities": counts.get("entities", 0),
        "mentions": counts.get("mentions", 0),
        "relations": counts.get("relations", 0),
        "candidate_facts": counts.get("candidate_facts", 0),
        "status": status,
        "fallback": extraction.fallback_used,
        "provider": extraction.provider,
        "extractor_id": extraction.extractor_id,
        "model_id": extraction.model_id,
        "warnings": list(extraction.warnings),
    }
    if error is not None:
        result["error"] = error
    return {"status": status, "result": result, "error": error}


def _child_chunk_from_row(row: Any) -> ChildChunk:
    metadata = row["metadata"] or {}
    if isinstance(metadata, str):
        import json

        metadata = json.loads(metadata)
    modality = str(row["modality"] or "text")
    try:
        chunk_modality = Modality(modality)
    except ValueError:
        chunk_modality = Modality.TEXT
    return ChildChunk(
        id=UUID(str(row["id"])),
        parent_id=UUID(str(row["parent_id"])),
        document_id=UUID(str(row["document_id"])),
        tenant_id=str(row["tenant_id"]),
        index_in_parent=int(row["index_in_parent"] or 0),
        text=str(row["text"] or ""),
        token_count=int(row["token_count"] or 0),
        start_char_offset=row["start_char_offset"],
        end_char_offset=row["end_char_offset"],
        page=row["page"],
        modality=chunk_modality,
        content_hash=str(row["content_hash"] or ""),
        image_data=row["image_data"],
        metadata=dict(metadata),
        created_at=row["created_at"]
        if isinstance(row["created_at"], datetime)
        else datetime.utcnow(),
    )


def _workflow_state_from_ingestion_state(
    state: IngestionJobState,
    workflow_name: str,
) -> WorkflowJobState:
    metadata = dict(state.metadata)
    metadata.update(
        {
            "collection": state.collection,
            "document_id": state.document_id,
            "result": state.result,
            "receipt": _receipt_to_payload(state.receipt) if state.receipt else None,
            "entity_extraction_status": state.entity_extraction_status,
            "entity_extraction_result": state.entity_extraction_result,
            "entity_extraction_error": state.entity_extraction_error,
        }
    )
    return WorkflowJobState(
        job_id=state.job_id,
        tenant_id=state.tenant_id,
        workflow_name=workflow_name,
        payload={"source_uri": state.source_uri, "collection": state.collection},
        metadata=metadata,
        status=state.status,
        active_step=state.active_stage,
        completed_steps=list(state.completed_stages),
        attempts=dict(state.attempts),
        error=state.error,
    )


def _ingestion_state_from_workflow_state(workflow_state: WorkflowJobState) -> IngestionJobState:
    metadata = dict(workflow_state.metadata)
    receipt_payload = metadata.pop("receipt", None)
    result_payload = metadata.pop("result", {})
    collection = str(
        metadata.pop("collection", workflow_state.payload.get("collection", "general"))
    )
    document_id = metadata.pop("document_id", None)
    entity_extraction_status = metadata.pop("entity_extraction_status", None)
    entity_extraction_result = metadata.pop("entity_extraction_result", None)
    entity_extraction_error = metadata.pop("entity_extraction_error", None)
    return IngestionJobState(
        job_id=workflow_state.job_id,
        tenant_id=workflow_state.tenant_id,
        source_uri=str(workflow_state.payload.get("source_uri", "")),
        collection=collection,
        status=workflow_state.status,
        active_stage=workflow_state.active_step,
        completed_stages=list(workflow_state.completed_steps),
        document_id=str(document_id) if document_id else None,
        receipt=_receipt_from_payload(receipt_payload)
        if isinstance(receipt_payload, Mapping)
        else None,
        result=dict(result_payload) if isinstance(result_payload, Mapping) else {},
        error=workflow_state.error,
        entity_extraction_status=str(entity_extraction_status)
        if entity_extraction_status is not None
        else None,
        entity_extraction_result=dict(entity_extraction_result)
        if isinstance(entity_extraction_result, Mapping)
        else None,
        entity_extraction_error=str(entity_extraction_error)
        if entity_extraction_error is not None
        else None,
        metadata=metadata,
        attempts=dict(workflow_state.attempts),
    )


def _receipt_to_payload(receipt: DocumentReceipt) -> dict[str, Any]:
    payload = asdict(receipt)
    created_at = payload.get("created_at")
    if isinstance(created_at, datetime):
        payload["created_at"] = created_at.isoformat()
    return payload


def _receipt_from_payload(payload: Mapping[str, Any]) -> DocumentReceipt:
    created_at = payload.get("created_at")
    return DocumentReceipt(
        document_id=str(payload["document_id"]),
        tenant_id=str(payload["tenant_id"]),
        source_uri=str(payload["source_uri"]),
        checksum=str(payload["checksum"]),
        mime_type=str(payload["mime_type"]),
        language=str(payload["language"]),
        version=str(payload["version"]),
        status=str(payload["status"]),
        access_policy_id=str(payload["access_policy_id"]),
        object_ref=payload.get("object_ref"),
        created_at=datetime.fromisoformat(created_at)
        if isinstance(created_at, str)
        else datetime.utcnow(),
        metadata=dict(payload.get("metadata", {})),
    )


def _next_receipt_version(receipts: Sequence[DocumentReceipt]) -> str:
    numeric_versions = []
    for receipt in receipts:
        try:
            numeric_versions.append(int(receipt.version))
        except ValueError:
            continue
    return str(max(numeric_versions, default=0) + 1)

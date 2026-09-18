"""
Canonical async ingestion service.

The service is the convergence seam for ingestion callers. It owns durable
job state, document receipts, stage resumability, and evidence hooks while the
default strategy delegates rich parsing/OCR/chunk/embed/store behavior to the
existing retry-safe ``Ingestor`` implementation.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import inspect
import mimetypes
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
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
from triple_hybrid_rag.ingestion.ingest import (
    Ingestor,
    IngestResult,
    IngestStats,
    _is_missing_optional_relation,
)
from triple_hybrid_rag.ingestion.loaders import (
    DEFAULT_INGEST_MAX_IMAGE_BYTES,
    FileType,
    LoadedDocument,
    PageContent,
)
from triple_hybrid_rag.ingestion.table_aware import TableAwareChunk, TableAwareIngestor
from triple_hybrid_rag.object_storage import LocalFileObjectStorage
from triple_hybrid_rag.provenance import AsyncDBProvenanceRepository, ProvenanceRepository
from triple_hybrid_rag.tenant import TenantScopedPool
from triple_hybrid_rag.types import ChildChunk, Modality, SourceKind, resolve_identity
from triple_hybrid_rag.workflows import AsyncDBWorkflowJobStore, WorkflowJobState, WorkflowJobStore

RECEIPT_STAGE = "receipt"
PARSING_STAGE = "parsing"
OCR_STAGE = "ocr"
CHUNKING_STAGE = "chunking"
EMBEDDING_STAGE = "embedding"
TABLE_EXTRACTION_STAGE = "table_extraction"
STORAGE_STAGE = "storage"
EVIDENCE_STAGE = "evidence"
ENTITY_EXTRACTION_STAGE = "entity_extraction"

CANONICAL_INGESTION_STAGES: tuple[str, ...] = (
    RECEIPT_STAGE,
    PARSING_STAGE,
    OCR_STAGE,
    CHUNKING_STAGE,
    TABLE_EXTRACTION_STAGE,
    EMBEDDING_STAGE,
    STORAGE_STAGE,
    EVIDENCE_STAGE,
    ENTITY_EXTRACTION_STAGE,
)


def _non_empty_error(value: object, *, fallback: str) -> str:
    """Return a non-empty error string for persisted job state."""

    message = str(value).strip() if value is not None else ""
    return message or fallback


StageProgressCallback = Callable[["IngestionJobState"], Awaitable[None] | None]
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
    text_content: str | None = None
    source_uri: str | None = None
    source_kind: SourceKind = SourceKind.FILE
    source_metadata: dict[str, Any] = field(default_factory=dict)
    feed_guid: str | None = None
    feed_url: str | None = None
    feed_title: str | None = None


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
    content_status: str | None = None
    extraction_status: str | None = None
    graph_status: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    attempts: dict[str, int] = field(default_factory=dict)

    def mark_completed(self, stage: str) -> None:
        """Record a completed stage once, preserving original order."""

        if stage not in self.completed_stages:
            self.completed_stages.append(stage)

    def terminal_result_available(self) -> bool:
        """Return true when this state has a terminal ingestion result."""

        return self.status in {"completed", "failed"} and bool(self.result)


@dataclass
class IngestionWorkflowContext:
    """Mutable context shared by canonical ingestion stages."""

    request: IngestionServiceRequest
    state: IngestionJobState
    receipt: DocumentReceipt | None = None
    legacy_result: IngestResult | None = None
    stage_outputs: dict[str, Any] = field(default_factory=dict)
    progress_callback: StageProgressCallback | None = None
    progress_persister: StageProgressCallback | None = None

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
        TABLE_EXTRACTION_STAGE,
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
        embedder: Any | None = None,
    ) -> None:
        self.ingestor = Ingestor(
            tenant_id=tenant_id,
            category=collection,
            config=config,
            pool=pool,
            embedder=embedder,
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
        document_id = UUID(context.receipt.document_id) if context.receipt else None
        if request.text_content is not None:
            result = await self.ingestor.ingest_text(
                request.text_content,
                title=request.title or _source_display_name(request),
                category=request.collection,
                source_document=_source_uri(request),
                knowledge_base_id=request.knowledge_base_id,
                document_id=document_id,
                source_kind=request.source_kind,
                source_metadata=dict(request.source_metadata),
                feed_guid=request.feed_guid,
                feed_url=request.feed_url,
                feed_title=request.feed_title,
                progress_callback=lambda stage, current, total: _record_legacy_ingest_progress(
                    context, stage, current, total
                ),
            )
        else:
            result = await self.ingestor.ingest_file(
                file_path=request.file_path,
                title=request.title,
                category=request.collection,
                knowledge_base_id=request.knowledge_base_id,
                document_id=document_id,
                source_metadata=dict(request.source_metadata),
                processed_document=_processed_document_from_context(context),
                progress_callback=lambda stage, current, total: _record_legacy_ingest_progress(
                    context, stage, current, total
                ),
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
        self._uses_default_strategy = strategy is None
        self._explicit_job_store = job_store is not None
        self._explicit_provenance = provenance is not None
        self._runtime_lock = asyncio.Lock()
        if pool is not None and self._uses_default_strategy:
            pool = TenantScopedPool(pool, tenant_id)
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
        if self._uses_default_strategy and request.tenant_id != self.tenant_id:
            raise ValueError("Ingestion request tenant does not match the service tenant")
        if not Path(request.file_path).is_file():
            return IngestionServiceResult(
                success=False,
                source_document=str(request.file_path),
                stats=IngestStats(),
                job_id=request.job_id or str(uuid4()),
                error="Ingestion source file does not exist or is not a regular file",
            )
        return await self._ingest_request(request, progress_callback)

    async def ingest_text(
        self,
        text: str,
        *,
        tenant_id: str | None = None,
        collection: str | None = None,
        title: str | None = None,
        source_uri: str = "inline",
        source_kind: SourceKind = SourceKind.TEXT,
        source_metadata: Mapping[str, Any] | None = None,
        job_id: str | None = None,
        subject_id: str | None = None,
        knowledge_base_id: str | None = None,
        access_policy_id: str = "default",
        create_new_version: bool = False,
        resume: bool = True,
        feed_guid: str | None = None,
        feed_url: str | None = None,
        feed_title: str | None = None,
        progress_callback: StageProgressCallback | None = None,
    ) -> IngestionServiceResult:
        """Run canonical ingestion for logical text content without fabricating file provenance."""

        if not text.strip():
            return IngestionServiceResult(
                success=False,
                source_document=source_uri,
                stats=IngestStats(),
                job_id=job_id or str(uuid4()),
                error="Ingestion text content must not be empty",
            )
        request = IngestionServiceRequest(
            file_path=source_uri,
            tenant_id=tenant_id or self.tenant_id,
            collection=collection or self.collection,
            title=title,
            job_id=job_id,
            subject_id=subject_id,
            knowledge_base_id=knowledge_base_id,
            access_policy_id=access_policy_id,
            create_new_version=create_new_version,
            resume=resume,
            text_content=text,
            source_uri=source_uri,
            source_kind=source_kind,
            source_metadata=dict(source_metadata or {}),
            feed_guid=feed_guid,
            feed_url=feed_url,
            feed_title=feed_title,
        )
        return await self._ingest_request(request, progress_callback)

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
                state.extraction_status = state.entity_extraction_status
                state.graph_status = _graph_status_for_entity_outcome(state)
                await self.job_store.save(state)
        return outcome

    async def _ingest_request(
        self,
        request: IngestionServiceRequest,
        progress_callback: StageProgressCallback | None = None,
    ) -> IngestionServiceResult:
        if self._uses_default_strategy and request.tenant_id != self.tenant_id:
            raise ValueError("Ingestion request tenant does not match the service tenant")
        await self._ensure_durable_runtime()
        state = await self._load_or_create_state(request)
        context = IngestionWorkflowContext(
            request=request,
            state=state,
            receipt=state.receipt,
            legacy_result=_restore_ingestion_result(state.result, _source_uri(request)),
            progress_callback=progress_callback,
            progress_persister=self.job_store.save,
        )
        table_metadata = state.metadata.get(TABLE_EXTRACTION_STAGE)
        if table_metadata is not None:
            context.stage_outputs[TABLE_EXTRACTION_STAGE] = table_metadata
            request = replace(
                request,
                source_metadata={
                    **dict(request.source_metadata),
                    "table_extraction": table_metadata,
                },
            )
            context.request = request
        processed_snapshot = state.metadata.get("processed_document_snapshot")
        if isinstance(processed_snapshot, Mapping):
            context.stage_outputs["processed_document"] = _loaded_document_from_snapshot(
                processed_snapshot, self.config
            )

        for stage in self.workflow_stages:
            if request.resume and stage in state.completed_stages:
                continue
            try:
                await self._mark_stage_running(state, stage, progress_callback)
                await self._run_stage(stage, context)
                await self._mark_stage_completed(state, stage, context, progress_callback)
            except Exception as exc:
                return await self._mark_failed(state, context, exc, progress_callback)

        if context.receipt is not None:
            context.receipt = replace(
                context.receipt,
                status="completed",
                metadata={
                    **context.receipt.metadata,
                    "ingestion_result": self._result_payload(context),
                },
            )
            state.receipt = context.receipt
            await self.provenance.put_document_receipt(context.receipt)
        state.status = "completed"
        state.active_stage = None
        state.error = None
        state.result = self._result_payload(context)
        state.content_status = state.content_status or "ready"
        if state.entity_extraction_status in {"skipped", "empty", "completed", "fallback"}:
            state.extraction_status = state.entity_extraction_status
        elif state.entity_extraction_status == "failed":
            state.extraction_status = "failed"
        state.graph_status = _graph_status_for_entity_outcome(state)
        await self.job_store.save(state)
        await self._notify_progress(progress_callback, state)
        return self._build_result(context, success=True)

    async def close(self) -> None:
        await self.strategy.close()

    async def _ensure_durable_runtime(self) -> None:
        """Share the default ingestor's pool with receipts and resumable jobs.

        CLI/library callers may omit an injected pool. Their default strategy
        still writes PostgreSQL, so their job/receipt stores must use that same
        tenant-bound database instead of retaining state only in this process.
        Explicit test strategies and injected stores keep their chosen boundary.
        """
        if not self._uses_default_strategy or self.pool is not None:
            return
        async with self._runtime_lock:
            if self.pool is not None:
                return
            strategy = cast(LegacyIngestorStrategy, self.strategy)
            self.pool = await strategy.ingestor._get_db_pool()
            if not self._explicit_job_store:
                self.job_store = _default_ingestion_job_store(self.pool)
            if not self._explicit_provenance:
                self.provenance = _default_provenance_repository(self.pool)

    def _normalize_request(self, request: IngestionServiceRequest) -> IngestionServiceRequest:
        text_content = request.text_content
        source_uri = request.source_uri or str(request.file_path)
        path: str | Path
        if text_content is None:
            path = Path(request.file_path).expanduser().resolve()
            source_uri = request.source_uri or str(path)
        else:
            path = source_uri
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
            text_content=text_content,
            source_uri=source_uri,
            source_kind=request.source_kind,
            source_metadata=dict(request.source_metadata),
            feed_guid=request.feed_guid,
            feed_url=request.feed_url,
            feed_title=request.feed_title,
        )

    async def _load_or_create_state(self, request: IngestionServiceRequest) -> IngestionJobState:
        job_id = request.job_id or str(uuid4())
        existing = await self.job_store.get(job_id)
        if existing is not None and (
            existing.tenant_id != request.tenant_id
            or existing.collection != request.collection
            or existing.source_uri != _source_uri(request)
        ):
            raise ValueError("Ingestion job cannot be reused for a different tenant or source")
        if existing is not None and request.resume:
            existing.status = "processing"
            existing.error = None
            existing.metadata.setdefault("workflow_stages", list(self.workflow_stages))
            await self.job_store.save(existing)
            return existing
        state = IngestionJobState(
            job_id=job_id,
            tenant_id=request.tenant_id,
            source_uri=_source_uri(request),
            collection=request.collection,
            status="processing",
            metadata={
                "workflow_stages": list(self.workflow_stages),
                "source_kind": request.source_kind.value,
                "source_metadata": dict(request.source_metadata),
            },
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
        if stage == ENTITY_EXTRACTION_STAGE:
            state.extraction_status = "processing"
        _update_stage_status_metadata(state, stage, "running")
        await self.job_store.save(state)
        await self._notify_progress(progress_callback, state)

    async def _mark_stage_completed(
        self,
        state: IngestionJobState,
        stage: str,
        context: IngestionWorkflowContext,
        progress_callback: StageProgressCallback | None,
    ) -> None:
        state.mark_completed(stage)
        stage_output = context.stage_outputs.get(stage)
        if stage == STORAGE_STAGE and stage_output is None:
            stage_output = context.legacy_result
        _update_stage_status_metadata(
            state,
            stage,
            "completed",
            output=stage_output,
        )
        if stage in {
            RECEIPT_STAGE,
            PARSING_STAGE,
            OCR_STAGE,
            CHUNKING_STAGE,
            EMBEDDING_STAGE,
            TABLE_EXTRACTION_STAGE,
            STORAGE_STAGE,
            EVIDENCE_STAGE,
        }:
            state.content_status = "ready" if stage == EVIDENCE_STAGE else "processing"
        if context.legacy_result is not None:
            state.result = self._result_payload(context)
        state.receipt = context.receipt
        state.document_id = context.receipt.document_id if context.receipt else state.document_id
        state.active_stage = None
        await self.job_store.save(state)
        await self._notify_progress(progress_callback, state)

    async def _mark_failed(
        self,
        state: IngestionJobState,
        context: IngestionWorkflowContext,
        exc: Exception,
        progress_callback: StageProgressCallback | None,
    ) -> IngestionServiceResult:
        state.status = "failed"
        state.error = _non_empty_error(exc, fallback=type(exc).__name__)
        failed_stage = state.active_stage
        if failed_stage:
            _update_stage_status_metadata(
                state,
                failed_stage,
                "failed",
                error=state.error,
            )
            if failed_stage == ENTITY_EXTRACTION_STAGE:
                state.content_status = state.content_status or "ready"
                state.extraction_status = "failed"
                state.graph_status = "failed"
        failed_receipt = None
        if context.receipt is not None:
            failed_receipt = replace(
                context.receipt,
                status="failed",
                metadata={
                    **context.receipt.metadata,
                    "parser_status": "failed",
                    "ingestion_error": state.error,
                },
            )
            context.receipt = failed_receipt
            state.receipt = failed_receipt
            state.document_id = failed_receipt.document_id
        await self.job_store.save(state)
        if failed_receipt is not None:
            await self.provenance.put_document_receipt(failed_receipt)
        await self._notify_progress(progress_callback, state)
        return self._build_result(context, success=False, error=state.error)

    async def _notify_progress(
        self,
        progress_callback: StageProgressCallback | None,
        state: IngestionJobState,
    ) -> None:
        if progress_callback is None:
            return
        result = progress_callback(state)
        if inspect.isawaitable(result):
            await result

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
        elif stage == TABLE_EXTRACTION_STAGE:
            if context.should_skip_processing:
                return
            await self._extract_table_metadata(context)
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
        content = await _request_content_bytes(request)
        source_uri = _source_uri(request)
        checksum = hashlib.sha256(content).hexdigest()
        mime_type = _request_mime_type(request)

        existing = await self.provenance.latest_document_receipt_for_checksum(
            request.tenant_id, checksum
        )
        if (
            existing is not None
            and existing.status == "completed"
            and existing.source_uri == source_uri
            and existing.metadata.get("collection") == request.collection
            and not request.create_new_version
        ):
            context.receipt = existing
            context.legacy_result = _restore_ingestion_result(
                existing.metadata.get("ingestion_result", {}), _source_uri(request)
            )
            context.state.receipt = existing
            context.state.document_id = existing.document_id
            context.stage_outputs[RECEIPT_STAGE] = {
                "dedupe_action": "reused",
                "document_id": existing.document_id,
                "version": existing.version,
            }
            return

        object_ref = await self._put_source_object(content, request=request, checksum=checksum)
        version = (
            existing.version
            if existing is not None and not request.create_new_version
            else _next_receipt_version(
                await self.provenance.get_document_receipts_by_checksum(request.tenant_id, checksum)
            )
        )
        identity = resolve_identity(
            source_uri,
            sha256_content_hash=checksum,
            tenant_id=request.tenant_id,
            source_kind=request.source_kind,
            feed_guid=request.feed_guid,
            feed_url=request.feed_url,
            feed_title=request.feed_title,
        )
        receipt = DocumentReceipt(
            document_id=(
                context.state.document_id
                or (existing.document_id if existing is not None else str(identity.document_id))
            ),
            tenant_id=request.tenant_id,
            source_uri=source_uri,
            checksum=checksum,
            mime_type=mime_type,
            language="unknown",
            version=version,
            status="received",
            access_policy_id=request.access_policy_id,
            object_ref=object_ref,
            metadata={
                **dict(request.source_metadata),
                "source_id": str(identity.source_id),
                "source_kind": identity.source_kind.value,
                "collection": request.collection,
                "title": request.title or _source_display_name(request),
                "subject_id": request.subject_id,
                "object_ref": object_ref,
                "parser_status": "pending",
                "dedupe_action": (
                    "new_version"
                    if request.create_new_version and existing is not None
                    else "associated"
                    if existing is not None
                    else "created"
                ),
            },
        )
        await self.provenance.put_document_receipt(receipt)
        stored_receipt = await self.provenance.latest_document_receipt_for_checksum(
            request.tenant_id, checksum
        )
        if stored_receipt is not None:
            receipt = replace(receipt, document_id=stored_receipt.document_id)
        context.receipt = receipt
        context.state.receipt = receipt
        context.state.document_id = receipt.document_id
        context.stage_outputs[RECEIPT_STAGE] = {
            "dedupe_action": receipt.metadata["dedupe_action"],
            "document_id": receipt.document_id,
            "version": receipt.version,
            "object_ref": object_ref,
        }

    async def _put_source_object(
        self, content: bytes, *, request: IngestionServiceRequest, checksum: str
    ) -> str:
        source_path = Path(request.file_path)
        storage_root = (
            Path(self.config.rag_object_storage_root)
            if request.text_content is not None
            else source_path.parent / ".thr_objects"
        )
        storage = self.object_storage or LocalFileObjectStorage(
            storage_root, tenant_id=request.tenant_id
        )
        return str(
            await storage.put_object(
                content, tenant_id=request.tenant_id, name=_source_display_name(request)
            )
        )

    async def _extract_table_metadata(self, context: IngestionWorkflowContext) -> None:
        if not self.config.rag_semantic_chunking_preserve_tables:
            context.stage_outputs[TABLE_EXTRACTION_STAGE] = {
                "status": "skipped",
                "reason": "rag_semantic_chunking_preserve_tables=false",
            }
            return
        try:
            chunks = await self._table_aware_chunks_for_request(context)
        except Exception as exc:
            context.stage_outputs[TABLE_EXTRACTION_STAGE] = {
                "status": "failed",
                "error": _non_empty_error(exc, fallback=type(exc).__name__),
            }
            raise

        table_chunks = [chunk for chunk in chunks if chunk.content_type == "table"]
        payload = _table_extraction_payload(table_chunks)
        context.stage_outputs[TABLE_EXTRACTION_STAGE] = payload
        context.state.metadata[TABLE_EXTRACTION_STAGE] = payload
        context.request = replace(
            context.request,
            source_metadata={
                **dict(context.request.source_metadata),
                "table_extraction": payload,
            },
        )

    async def _table_aware_chunks_for_request(
        self, context: IngestionWorkflowContext
    ) -> list[TableAwareChunk]:
        extractor = TableAwareIngestor()
        request = context.request
        document_id = context.state.document_id or (
            context.receipt.document_id if context.receipt else None
        )
        if document_id is None:
            raise RuntimeError("table extraction requires document_id")
        if request.text_content is not None:
            return extractor.build_chunks(
                request.text_content,
                document_id=str(document_id),
                source_format=_table_source_format(request),
                page_number=1,
            )
        document = await self._processed_document_for_file_table_extraction(context)
        return extractor.build_from_document(document, document_id=str(document_id))

    async def _processed_document_for_file_table_extraction(
        self, context: IngestionWorkflowContext
    ) -> LoadedDocument:
        cached = _processed_document_from_context(context)
        if cached is not None:
            return cached
        loader = getattr(getattr(self.strategy, "ingestor", None), "loader", None)
        if loader is None or not hasattr(loader, "load"):
            return LoadedDocument(
                file_path=str(context.request.file_path),
                file_type=FileType.UNKNOWN,
                file_hash="",
                pages=[],
            )
        document = await asyncio.to_thread(loader.load, context.request.file_path)
        document_error = document.error if hasattr(document, "error") else None
        if document_error:
            raise ValueError(str(document_error))
        ocr_processor = getattr(getattr(self.strategy, "ingestor", None), "_process_ocr", None)
        if callable(ocr_processor):
            await ocr_processor(document, IngestStats(), None)
        loaded = _coerce_loaded_document(document, context.request.file_path)
        context.stage_outputs["processed_document"] = loaded
        context.state.metadata["processed_document_snapshot"] = _loaded_document_snapshot(
            loaded, self.config
        )
        return loaded

    async def _write_evidence(self, context: IngestionWorkflowContext) -> None:
        if context.receipt is None or context.legacy_result is None:
            return
        spans_by_chunk = _span_metadata_by_chunk(context.legacy_result)
        chunk_positions: dict[str, int] = {}
        for index, chunk_id in enumerate(context.legacy_result.chunk_ids, start=1):
            position = chunk_positions.get(chunk_id, 0)
            spans = spans_by_chunk.get(chunk_id, [])
            span_metadata = spans[position] if position < len(spans) else {}
            chunk_positions[chunk_id] = position + 1
            span_offsets = SpanOffsets(
                page_start=span_metadata.get("page_start", span_metadata.get("page")),
                page_end=span_metadata.get("page_end", span_metadata.get("page")),
                char_start=span_metadata.get("char_start", span_metadata.get("start_char_offset")),
                char_end=span_metadata.get("char_end", span_metadata.get("end_char_offset")),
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
                occurrence_id=span_metadata.get("occurrence_id"),
                metadata={
                    "source_uri": span_metadata.get("source_uri") or context.receipt.source_uri,
                    "span_available": any(
                        span_metadata.get(key) is not None
                        for key in (
                            "page_start",
                            "page_end",
                            "char_start",
                            "char_end",
                            "page",
                            "start_char_offset",
                            "end_char_offset",
                        )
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
                    graph_write_request_id=_entity_graph_write_operation_id(
                        context, document_id=state.document_id
                    ),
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
        state.extraction_status = state.entity_extraction_status
        state.graph_status = _graph_status_for_entity_outcome(state)
        context.stage_outputs[ENTITY_EXTRACTION_STAGE] = outcome
        if state.entity_extraction_status == "failed":
            raise RuntimeError(
                _non_empty_error(
                    state.entity_extraction_error,
                    fallback="entity extraction failed",
                )
            )

    async def _extract_and_store_entities(
        self,
        *,
        chunks: list[ChildChunk],
        tenant_id: str,
        document_id: str | UUID,
        graph_write_request_id: str | None = None,
    ) -> dict[str, Any]:
        pool = await self._entity_extraction_pool()
        effective_config, provider, profile_info = await self._resolve_entity_extraction_profile(
            tenant_id=tenant_id, pool=pool
        )
        extractor = self._entity_relation_extractor(
            config=effective_config,
            tenant_id=tenant_id,
            pool=pool,
            provider=provider,
            profile_info=profile_info,
        )
        extraction_chunks = _entity_extraction_chunks(chunks, effective_config)
        try:
            extraction = await extractor.extract(extraction_chunks)
            store_result: dict[str, int] | None = None
            error = extraction.error if extraction.status == "failed" else None

            if extraction.status != "failed" and not extraction.is_empty:
                entity_store = GraphEntityStore(config=effective_config, pool=pool)
                try:
                    store_result = await entity_store.store(
                        result=extraction,
                        chunks=extraction_chunks,
                        tenant_id=tenant_id,
                        document_id=document_id
                        if isinstance(document_id, UUID)
                        else UUID(str(document_id)),
                        graph_write_request_id=graph_write_request_id,
                    )
                finally:
                    await entity_store.close()

            return _entity_extraction_outcome(
                status=extraction.status,
                extraction=extraction,
                store_result=store_result,
                error=error,
                profile_info=profile_info,
            )
        finally:
            close = getattr(provider, "close", None) if provider is not None else None
            if close is not None:
                result = close()
                if inspect.isawaitable(result):
                    await result

    async def _resolve_entity_extraction_profile(
        self, *, tenant_id: str, pool: Any
    ) -> tuple[RAGConfig, Any | None, dict[str, Any]]:
        profile_id = getattr(self.config, "rag_entity_extraction_profile_id", None)
        if profile_id is None:
            return self.config, None, {}
        from triple_hybrid_rag.extraction_profiles import resolve_extraction_profile

        return await resolve_extraction_profile(self.config, pool, tenant_id, require_ready=True)

    def _entity_relation_extractor(
        self,
        *,
        config: RAGConfig,
        tenant_id: str,
        pool: Any,
        provider: Any | None,
        profile_info: Mapping[str, Any] | None = None,
    ) -> EntityRelationExtractor:
        kwargs: dict[str, Any] = {"config": config}
        signature = inspect.signature(EntityRelationExtractor)
        if provider is not None:
            if "llm_provider" not in signature.parameters:
                raise RuntimeError("bound entity extraction profile requires llm_provider support")
            kwargs["llm_provider"] = provider
        if "model_revision" in signature.parameters:
            model_revision = (profile_info or {}).get("model_revision")
            if model_revision:
                kwargs["model_revision"] = str(model_revision)
        if "ontology_suggestion_repository" in signature.parameters:
            repository = _ontology_suggestion_repository(pool, tenant_id)
            if repository is not None:
                kwargs["ontology_suggestion_repository"] = repository
        return EntityRelationExtractor(**kwargs)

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
            try:
                rows = await _fetch_entity_extraction_occurrence_rows(
                    conn,
                    tenant_id=tenant_id,
                    document_id=document_id,
                    requested_ids=requested_ids,
                )
            except Exception as exc:
                if not _is_missing_optional_relation(exc):
                    raise
                rows = await _fetch_entity_extraction_legacy_rows(
                    conn,
                    tenant_id=tenant_id,
                    document_id=document_id,
                    requested_ids=requested_ids,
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
            **(
                dict(legacy.metadata)
                if isinstance(getattr(legacy, "metadata", {}), Mapping)
                else {}
            ),
            "document_id": (
                dict(legacy.metadata).get("document_id")
                if isinstance(getattr(legacy, "metadata", {}), Mapping)
                and dict(legacy.metadata).get("document_id") is not None
                else context.state.document_id
            ),
            "chunk_ids": list(legacy.chunk_ids),
            "parent_ids": list(legacy.parent_ids),
            "stats": stats,
            "entity_extraction_status": context.state.entity_extraction_status,
            "entity_extraction_result": context.state.entity_extraction_result,
            "entity_extraction_error": context.state.entity_extraction_error,
            "content_status": context.state.content_status,
            "extraction_status": context.state.extraction_status,
            "graph_status": context.state.graph_status,
            "table_extraction": context.stage_outputs.get(
                TABLE_EXTRACTION_STAGE, context.state.metadata.get(TABLE_EXTRACTION_STAGE)
            ),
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
        source_document = _source_uri(context.request)
        chunk_ids = list(legacy.chunk_ids) if legacy is not None else []
        parent_ids = list(legacy.parent_ids) if legacy is not None else []
        result_error = error or (legacy.error if legacy is not None else None)
        document_id = context.state.document_id
        legacy_metadata = getattr(legacy, "metadata", {}) if legacy is not None else {}
        if isinstance(legacy_metadata, Mapping) and isinstance(
            legacy_metadata.get("document_id"), str
        ):
            document_id = str(legacy_metadata["document_id"])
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
                **(dict(legacy_metadata) if isinstance(legacy_metadata, Mapping) else {}),
                "attempts": dict(context.state.attempts),
                "document_id": document_id,
                "workflow_stages": list(self.workflow_stages),
                "entity_extraction_status": context.state.entity_extraction_status,
                "entity_extraction_result": context.state.entity_extraction_result,
                "entity_extraction_error": context.state.entity_extraction_error,
                "content_status": context.state.content_status,
                "extraction_status": context.state.extraction_status,
                "graph_status": context.state.graph_status,
                "table_extraction": context.stage_outputs.get(
                    TABLE_EXTRACTION_STAGE, context.state.metadata.get(TABLE_EXTRACTION_STAGE)
                ),
            },
        )


def _stage_counter_payload(stage: str, output: Any | None) -> dict[str, int]:
    counters: dict[str, int] = {}
    if isinstance(output, IngestResult):
        stats = output.stats
        counters = {
            "documents_processed": int(stats.documents_processed),
            "pages_processed": int(stats.pages_processed),
            "ocr_pages_processed": int(stats.ocr_pages_processed),
            "parent_chunks": int(stats.parent_chunks),
            "child_chunks": int(stats.child_chunks),
            "chunks_embedded": int(stats.chunks_embedded),
            "chunks_stored": int(stats.chunks_stored),
            "chunks_deduplicated": int(stats.chunks_deduplicated),
        }
    elif isinstance(output, Mapping):
        for key in (
            "entities",
            "mentions",
            "relations",
            "relations_extracted",
            "candidate_facts",
            "candidate_facts_inserted",
            "rows",
            "tables",
            "pages",
            "chunks",
        ):
            value = output.get(key)
            if isinstance(value, int):
                counters[key] = value
        result = output.get("result")
        if isinstance(result, Mapping):
            for key in (
                "entities",
                "mentions",
                "relations",
                "relations_extracted",
                "candidate_facts",
                "candidate_facts_inserted",
            ):
                value = result.get(key)
                if isinstance(value, int):
                    counters[key] = value
    if not counters and stage == RECEIPT_STAGE:
        counters["documents_processed"] = 1
    return counters


def _update_stage_status_metadata(
    state: IngestionJobState,
    stage: str,
    status: str,
    *,
    output: Any | None = None,
    error: str | None = None,
    counters: Mapping[str, int] | None = None,
) -> None:
    stages = state.metadata.setdefault("stage_status", {})
    if not isinstance(stages, dict):
        stages = {}
        state.metadata["stage_status"] = stages
    payload = dict(stages.get(stage) or {})
    payload.update(
        {
            "stage": stage,
            "status": status,
            "attempt": int(state.attempts.get(stage, 0) or 0),
            "updated_at": datetime.utcnow().isoformat(),
        }
    )
    stage_counters = _stage_counter_payload(stage, output)
    if counters:
        stage_counters.update(dict(counters))
    if stage_counters:
        payload["counters"] = stage_counters
    if error:
        payload["error"] = error
    elif status != "failed":
        payload.pop("error", None)
    stages[stage] = payload


def _legacy_progress_stage(stage: str) -> str:
    return {
        "loading": PARSING_STAGE,
        "parsing": PARSING_STAGE,
        "ocr": OCR_STAGE,
        "chunking": CHUNKING_STAGE,
        "embedding": EMBEDDING_STAGE,
        "storing": STORAGE_STAGE,
        "storage": STORAGE_STAGE,
    }.get(stage, stage)


def _legacy_progress_counters(stage: str, current: int, total: int) -> dict[str, int]:
    counters = {"current": int(current), "total": int(total)}
    if stage == "ocr":
        counters.update({"pages_processed": int(current), "pages_total": int(total)})
    elif stage == "embedding":
        counters.update({"chunks_embedded": int(current), "chunks_total": int(total)})
    elif stage in {"storing", "storage"}:
        counters.update({"batches_stored": int(current), "batches_total": int(total)})
    elif stage == "chunking":
        counters.update(
            {"chunking_steps_completed": int(current), "chunking_steps_total": int(total)}
        )
    elif stage in {"loading", "parsing"}:
        counters.update({"documents_processed": int(current), "documents_total": int(total)})
    return counters


async def _record_legacy_ingest_progress(
    context: IngestionWorkflowContext, stage: str, current: int, total: int
) -> None:
    canonical_stage = _legacy_progress_stage(str(stage))
    total_int = max(int(total), 0)
    current_int = max(int(current), 0)
    status = "completed" if total_int == 0 or current_int >= total_int else "running"
    state = context.state
    state.status = "processing"
    state.active_stage = canonical_stage
    if canonical_stage not in state.attempts:
        state.attempts[canonical_stage] = 1
    _update_stage_status_metadata(
        state,
        canonical_stage,
        status,
        counters=_legacy_progress_counters(str(stage), current_int, total_int),
    )
    if canonical_stage in {
        PARSING_STAGE,
        OCR_STAGE,
        CHUNKING_STAGE,
        TABLE_EXTRACTION_STAGE,
        EMBEDDING_STAGE,
        STORAGE_STAGE,
        EVIDENCE_STAGE,
    }:
        state.content_status = "ready" if canonical_stage == EVIDENCE_STAGE else "processing"
    if context.progress_persister is not None:
        result = context.progress_persister(state)
        if inspect.isawaitable(result):
            await result
    if context.progress_callback is not None:
        result = context.progress_callback(state)
        if inspect.isawaitable(result):
            await result


def _graph_status_for_entity_outcome(state: IngestionJobState) -> str | None:
    status = state.entity_extraction_status
    if status is None:
        return state.graph_status
    if status == "failed":
        return "failed"
    if status == "skipped":
        return "disabled"
    result = state.entity_extraction_result or {}
    pending = int(result.get("candidate_facts_pending", 0) or 0)
    published = int(result.get("published_relations", 0) or 0)
    reviewed = int(result.get("candidate_facts_reviewed", 0) or 0)
    total = int(result.get("candidate_facts_total", result.get("candidate_facts", 0)) or 0)
    if pending > 0:
        return "awaiting_review"
    if published > 0:
        return "published"
    if reviewed > 0 or total > 0:
        return "reviewed"
    if status in {"empty", "completed", "fallback"}:
        return "empty"
    return status


async def _request_content_bytes(request: IngestionServiceRequest) -> bytes:
    if request.text_content is not None:
        return request.text_content.encode("utf-8")
    return await asyncio.to_thread(Path(request.file_path).read_bytes)


def _source_uri(request: IngestionServiceRequest) -> str:
    return request.source_uri or str(request.file_path)


def _source_display_name(request: IngestionServiceRequest) -> str:
    source = _source_uri(request).rstrip("/") or "inline"
    name = Path(source).name
    return name or "inline"


def _request_mime_type(request: IngestionServiceRequest) -> str:
    if request.text_content is not None:
        return "text/plain"
    return mimetypes.guess_type(str(request.file_path))[0] or "application/octet-stream"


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


def _processed_document_from_context(
    context: IngestionWorkflowContext,
) -> LoadedDocument | None:
    document = context.stage_outputs.get("processed_document")
    return document if isinstance(document, LoadedDocument) else None


def _coerce_loaded_document(document: Any, file_path: str | Path) -> LoadedDocument:
    if isinstance(document, LoadedDocument):
        return document
    file_type_value = getattr(getattr(document, "file_type", None), "value", None) or str(
        getattr(document, "file_type", "unknown")
    )
    try:
        file_type = FileType(file_type_value)
    except ValueError:
        file_type = FileType.UNKNOWN
    pages = []
    for index, page in enumerate(getattr(document, "pages", []) or [], start=1):
        page_metadata = getattr(page, "metadata", {}) or {}
        pages.append(
            PageContent(
                page_number=int(getattr(page, "page_number", index) or index),
                text=str(getattr(page, "text", "") or ""),
                has_images=bool(getattr(page, "has_images", False)),
                image_data=getattr(page, "image_data", None),
                tables=list(getattr(page, "tables", []) or []),
                is_scanned=bool(getattr(page, "is_scanned", False)),
                metadata=dict(page_metadata) if isinstance(page_metadata, Mapping) else {},
            )
        )
    return LoadedDocument(
        file_path=str(getattr(document, "file_path", file_path)),
        file_type=file_type,
        file_hash=str(getattr(document, "file_hash", "") or ""),
        pages=pages,
        metadata=dict(getattr(document, "metadata", {}) or {}),
        error=getattr(document, "error", None),
    )


def _snapshot_image_payload(page: PageContent, config: RAGConfig | None = None) -> dict[str, Any]:
    if page.image_data is None:
        return {}
    image_bytes = bytes(page.image_data)
    max_bytes = int(getattr(config, "rag_ingest_max_image_bytes", 0) or 0)
    if max_bytes <= 0:
        max_bytes = DEFAULT_INGEST_MAX_IMAGE_BYTES
    if len(image_bytes) > max_bytes:
        raise ValueError(
            "Loaded document snapshot image exceeds rag_ingest_max_image_bytes: "
            f"{len(image_bytes)} bytes exceeds {max_bytes} bytes"
        )
    return {
        "image_data_base64": base64.b64encode(image_bytes).decode("ascii"),
        "image_data_sha256": hashlib.sha256(image_bytes).hexdigest(),
        "image_data_bytes": len(image_bytes),
    }


def _restore_snapshot_image(
    page: Mapping[str, Any], config: RAGConfig | None = None
) -> bytes | None:
    encoded = page.get("image_data_base64")
    if encoded is None:
        if page.get("has_images") or page.get("is_scanned"):
            raise ValueError(
                "Loaded document snapshot is visual but lacks image_data_base64; "
                "reload the original source before resuming OCR or visual ingestion"
            )
        return None
    if not isinstance(encoded, str) or not encoded:
        raise ValueError("Loaded document snapshot image_data_base64 is malformed")
    max_bytes = int(getattr(config, "rag_ingest_max_image_bytes", DEFAULT_INGEST_MAX_IMAGE_BYTES))
    if len(encoded) > 4 * ((max_bytes + 2) // 3):
        raise ValueError("Loaded document snapshot image exceeds rag_ingest_max_image_bytes")
    try:
        image_bytes = base64.b64decode(encoded.encode("ascii"), validate=True)
    except (UnicodeEncodeError, binascii.Error) as exc:
        raise ValueError("Loaded document snapshot image_data_base64 is malformed") from exc
    if len(image_bytes) > max_bytes:
        raise ValueError("Loaded document snapshot image exceeds rag_ingest_max_image_bytes")
    expected_size = page.get("image_data_bytes")
    if expected_size is None or len(image_bytes) != int(expected_size):
        raise ValueError("Loaded document snapshot image_data_bytes does not match payload")
    expected_hash = page.get("image_data_sha256")
    if expected_hash is None or hashlib.sha256(image_bytes).hexdigest() != str(expected_hash):
        raise ValueError("Loaded document snapshot image_data_sha256 does not match payload")
    return image_bytes


def _loaded_document_snapshot(
    document: LoadedDocument, config: RAGConfig | None = None
) -> dict[str, Any]:
    return {
        "file_path": document.file_path,
        "file_type": document.file_type.value,
        "file_hash": document.file_hash,
        "metadata": dict(document.metadata),
        "snapshot_version": 2,
        "pages": [
            {
                "page_number": page.page_number,
                "text": page.text,
                "has_images": page.has_images,
                "tables": list(page.tables),
                "is_scanned": page.is_scanned,
                "metadata": dict(page.metadata),
                **_snapshot_image_payload(page, config),
            }
            for page in document.pages
        ],
    }


def _loaded_document_from_snapshot(
    snapshot: Mapping[str, Any], config: RAGConfig | None = None
) -> LoadedDocument:
    file_type_value = str(snapshot.get("file_type") or "unknown")
    try:
        file_type = FileType(file_type_value)
    except ValueError:
        file_type = FileType.UNKNOWN
    pages = []
    for index, page in enumerate(
        (page for page in snapshot.get("pages", []) if isinstance(page, Mapping)),
        start=1,
    ):
        pages.append(
            PageContent(
                page_number=int(page.get("page_number") or index),
                text=str(page.get("text") or ""),
                has_images=bool(page.get("has_images", False)),
                image_data=_restore_snapshot_image(page, config),
                tables=list(page.get("tables") or []),
                is_scanned=bool(page.get("is_scanned", False)),
                metadata=dict(page.get("metadata") or {}),
            )
        )
    return LoadedDocument(
        file_path=str(snapshot.get("file_path") or ""),
        file_type=file_type,
        file_hash=str(snapshot.get("file_hash") or ""),
        pages=pages,
        metadata=dict(snapshot.get("metadata") or {}),
    )


def _workflow_stages_for_strategy(strategy: IngestionWorkflowStrategy) -> tuple[str, ...]:
    stages = getattr(strategy, "workflow_stages", None)
    if stages:
        return tuple(str(stage) for stage in stages)
    return CANONICAL_INGESTION_STAGES


def _table_source_format(request: IngestionServiceRequest) -> str:
    if request.text_content is not None:
        return "markdown" if "|" in request.text_content else "text"
    suffix = Path(request.file_path).suffix.lower().lstrip(".")
    return suffix or "document"


def _table_extraction_payload(chunks: Sequence[TableAwareChunk]) -> dict[str, Any]:
    tables: list[dict[str, Any]] = []
    for chunk in chunks:
        table_payload = dict(chunk.metadata.get("table_json") or {})
        tables.append(
            {
                "chunk_id": chunk.chunk_id,
                "content_type": chunk.content_type,
                "text": chunk.text,
                "metadata": dict(chunk.metadata),
                "table": table_payload,
                "structured_json": chunk.metadata.get("structured_json"),
                "table_id": chunk.metadata.get("table_id"),
                "page_number": chunk.metadata.get("page_number"),
                "source_format": chunk.metadata.get("source_format"),
            }
        )
    return {
        "status": "completed",
        "table_count": len(tables),
        "tables": tables,
    }


def _span_metadata_by_chunk(result: IngestResult) -> dict[str, list[dict[str, Any]]]:
    metadata = getattr(result, "metadata", {})
    if not isinstance(metadata, Mapping):
        return {}
    spans = metadata.get("chunk_spans", [])
    if not isinstance(spans, list):
        return {}
    span_by_chunk: dict[str, list[dict[str, Any]]] = {}
    for span in spans:
        if isinstance(span, Mapping) and span.get("chunk_id") is not None:
            span_by_chunk.setdefault(str(span["chunk_id"]), []).append(dict(span))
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
    profile_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if status == "succeeded":
        status = "completed"
    counts = store_result or {"entities": 0, "mentions": 0, "relations": 0, "candidate_facts": 0}
    candidate_facts_total = counts.get("candidate_facts_total", counts.get("candidate_facts", 0))
    candidate_facts_pending = counts.get(
        "candidate_facts_pending",
        candidate_facts_total,
    )
    candidate_facts_promoted = counts.get("candidate_facts_promoted", 0)
    candidate_facts_rejected = counts.get("candidate_facts_rejected", 0)
    candidate_facts_reviewed = counts.get("candidate_facts_reviewed", 0)
    result = {
        "entities": counts.get("entities", 0),
        "mentions": counts.get("mentions", 0),
        "relations": counts.get("relations", 0),
        "relations_extracted": len(extraction.relations),
        "published_relations": counts.get("published_relations", 0),
        "candidate_facts": counts.get("candidate_facts", 0),
        "candidate_facts_inserted": counts.get(
            "candidate_facts_inserted",
            counts.get("candidate_facts", 0),
        ),
        "candidate_facts_total": candidate_facts_total,
        "candidate_facts_pending": candidate_facts_pending,
        "candidate_facts_promoted": candidate_facts_promoted,
        "candidate_facts_rejected": candidate_facts_rejected,
        "candidate_facts_reviewed": candidate_facts_reviewed,
        "status": status,
        "fallback": extraction.fallback_used,
        "provider": extraction.provider,
        "extractor_id": extraction.extractor_id,
        "model_id": extraction.model_id,
        "model_revision": extraction.model_revision,
        "extractor_version": extraction.extractor_version,
        "warnings": list(extraction.warnings),
    }
    if profile_info:
        result["profile"] = dict(profile_info)
    if error is not None:
        result["error"] = error
    return {"status": status, "result": result, "error": error}


def _row_get(row: Any, key: str, default: Any = None) -> Any:
    try:
        return row[key]
    except (KeyError, TypeError, IndexError):
        getter = getattr(row, "get", None)
        if callable(getter):
            return getter(key, default)
        return default


def _ontology_suggestion_repository(pool: Any, tenant_id: str) -> Any | None:
    try:
        from triple_hybrid_rag.graph.ontology_suggestions import (
            AsyncDBOntologySuggestionRepository,
        )
    except Exception:
        return None
    scoped_pool = (
        pool.for_tenant(tenant_id)
        if isinstance(pool, TenantScopedPool)
        else TenantScopedPool(pool, tenant_id)
    )
    return AsyncDBOntologySuggestionRepository(scoped_pool)


async def _fetch_entity_extraction_occurrence_rows(
    conn: Any, *, tenant_id: str, document_id: str | UUID, requested_ids: Sequence[str]
) -> Sequence[Any]:
    if requested_ids:
        rows = await conn.fetch(
            """
            SELECT o.child_id AS id, o.occurrence_id, o.parent_id, o.document_id,
                   o.tenant_id, o.index_in_parent, o.text, c.token_count,
                   o.start_char_offset, o.end_char_offset, o.page, o.modality,
                   c.content_hash, c.image_data, o.metadata, c.created_at
            FROM rag_retrieval_occurrences o
            JOIN rag_child_chunks c ON c.tenant_id = o.tenant_id AND c.id = o.child_id
            WHERE o.tenant_id = $1 AND o.document_id = $2::uuid
              AND (o.child_id = ANY($3::uuid[]) OR o.occurrence_id = ANY($3::uuid[]))
            ORDER BY o.index_in_document,
                     o.occurrence_id NULLS LAST, o.child_id
            """,
            tenant_id,
            str(document_id),
            list(requested_ids),
        )
        return cast(Sequence[Any], rows)
    rows = await conn.fetch(
        """
        SELECT o.child_id AS id, o.occurrence_id, o.parent_id, o.document_id,
               o.tenant_id, o.index_in_parent, o.text, c.token_count,
               o.start_char_offset, o.end_char_offset, o.page, o.modality,
               c.content_hash, c.image_data, o.metadata, c.created_at
        FROM rag_retrieval_occurrences o
        JOIN rag_child_chunks c ON c.tenant_id = o.tenant_id AND c.id = o.child_id
        WHERE o.tenant_id = $1 AND o.document_id = $2::uuid
        ORDER BY o.index_in_document,
                 o.occurrence_id NULLS LAST, o.child_id
        """,
        tenant_id,
        str(document_id),
    )
    return cast(Sequence[Any], rows)


async def _fetch_entity_extraction_legacy_rows(
    conn: Any, *, tenant_id: str, document_id: str | UUID, requested_ids: Sequence[str]
) -> Sequence[Any]:
    if requested_ids:
        rows = await conn.fetch(
            """
            SELECT id, NULL::uuid AS occurrence_id, parent_id, document_id, tenant_id,
                   index_in_parent, text, token_count, start_char_offset, end_char_offset,
                   page, modality, content_hash, image_data, metadata, created_at
            FROM rag_child_chunks
            WHERE tenant_id = $1 AND document_id = $2::uuid AND id = ANY($3::uuid[])
            ORDER BY index_in_parent, id
            """,
            tenant_id,
            str(document_id),
            list(requested_ids),
        )
        return cast(Sequence[Any], rows)
    rows = await conn.fetch(
        """
        SELECT id, NULL::uuid AS occurrence_id, parent_id, document_id, tenant_id,
               index_in_parent, text, token_count, start_char_offset, end_char_offset,
               page, modality, content_hash, image_data, metadata, created_at
        FROM rag_child_chunks
        WHERE tenant_id = $1 AND document_id = $2::uuid
        ORDER BY index_in_parent, id
        """,
        tenant_id,
        str(document_id),
    )
    return cast(Sequence[Any], rows)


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
    occurrence_id = _row_get(row, "occurrence_id")
    chunk_metadata = dict(metadata)
    if occurrence_id is not None:
        chunk_metadata.setdefault("occurrence_id", str(occurrence_id))
    return ChildChunk(
        id=UUID(str(row["id"])),
        occurrence_id=UUID(str(occurrence_id)) if occurrence_id is not None else None,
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
        metadata=chunk_metadata,
        created_at=row["created_at"]
        if isinstance(row["created_at"], datetime)
        else datetime.utcnow(),
    )


def _entity_graph_write_operation_id(
    context: IngestionWorkflowContext, *, document_id: str | UUID
) -> str:
    """Return the durable graph-write id for this ingestion run's entity stage."""

    return (
        f"ingestion:{context.state.job_id}:document:{document_id}:"
        f"{ENTITY_EXTRACTION_STAGE}:entity-store:v1"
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
            "content_status": state.content_status,
            "extraction_status": state.extraction_status,
            "graph_status": state.graph_status,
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
    content_status = metadata.pop("content_status", None)
    extraction_status = metadata.pop("extraction_status", None)
    graph_status = metadata.pop("graph_status", None)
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
        content_status=str(content_status) if content_status is not None else None,
        extraction_status=str(extraction_status) if extraction_status is not None else None,
        graph_status=str(graph_status) if graph_status is not None else None,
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


def _restore_ingestion_result(payload: Any, source_uri: str) -> IngestResult | None:
    """Rehydrate only explicitly persisted results when completed stages are skipped."""
    if not isinstance(payload, Mapping) or "chunk_ids" not in payload:
        return None
    stats_payload = payload.get("stats", {})
    valid_fields = {item.name for item in fields(IngestStats)}
    stats = (
        {key: value for key, value in stats_payload.items() if key in valid_fields}
        if isinstance(stats_payload, Mapping)
        else {}
    )
    for key in ("start_time", "end_time"):
        if isinstance(stats.get(key), str):
            stats[key] = datetime.fromisoformat(stats[key])
    return IngestResult(
        success=True,
        source_document=source_uri,
        stats=IngestStats(**stats),
        chunk_ids=list(payload.get("chunk_ids", [])),
        parent_ids=list(payload.get("parent_ids", [])),
        metadata={
            key: value
            for key, value in payload.items()
            if key not in {"chunk_ids", "parent_ids", "stats"}
        },
    )


def _next_receipt_version(receipts: Sequence[DocumentReceipt]) -> str:
    numeric_versions = []
    for receipt in receipts:
        try:
            numeric_versions.append(int(receipt.version))
        except ValueError:
            continue
    return str(max(numeric_versions, default=0) + 1)

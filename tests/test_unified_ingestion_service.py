"""Contract tests for the canonical ingestion service convergence seam."""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import Any, cast
from uuid import UUID, uuid4

import pytest


class _FakeEncoding:
    def encode(self, text: str) -> list[str]:
        return text.split()

    def decode(self, tokens: list[str]) -> str:
        return " ".join(tokens)


def _install_optional_dependency_stubs() -> None:
    if "tiktoken" not in sys.modules:
        fake_tiktoken = ModuleType("tiktoken")
        fake_tiktoken_any = cast(Any, fake_tiktoken)
        fake_tiktoken_any.encoding_for_model = lambda _model: _FakeEncoding()
        fake_tiktoken_any.get_encoding = lambda _encoding: _FakeEncoding()
        sys.modules["tiktoken"] = fake_tiktoken
    if "python_multipart" not in sys.modules:
        fake_python_multipart = ModuleType("python_multipart")
        cast(Any, fake_python_multipart).__version__ = "0.0.13"
        sys.modules["python_multipart"] = fake_python_multipart


_install_optional_dependency_stubs()

from triple_hybrid_rag.config import RAGConfig  # noqa: E402
from triple_hybrid_rag.core.embedder import MultimodalEmbedder  # noqa: E402
from triple_hybrid_rag.core.entity_extractor import (  # noqa: E402
    EntityExtraction,
    EntityRelationExtractor,
    GraphExtractionResult,
    RelationExtraction,
    _parse_extraction_response,
)
from triple_hybrid_rag.ingestion import service as ingestion_service  # noqa: E402
from triple_hybrid_rag.ingestion.ingest import Ingestor, IngestResult, IngestStats  # noqa: E402
from triple_hybrid_rag.ingestion.pipeline import PipelinedIngestor  # noqa: E402
from triple_hybrid_rag.types import ChildChunk, ParentChunk  # noqa: E402


class FakeWorkflowConn:
    """Fake async DB connection for canonical workflow job rows."""

    def __init__(self) -> None:
        self.rows: dict[str, dict[str, Any]] = {}

    async def fetchrow(self, _query: str, job_id: str) -> dict[str, Any] | None:
        row = self.rows.get(job_id)
        return dict(row) if row is not None else None

    async def execute(self, _query: str, *args: Any) -> None:
        self.rows[str(args[0])] = {
            "job_id": args[0],
            "tenant_id": args[1],
            "workflow_name": args[2],
            "status": args[3],
            "active_step": args[4],
            "completed_steps": args[5],
            "payload": args[6],
            "metadata": args[7],
            "attempts": args[8],
            "error": args[9],
            "max_attempts": args[10],
        }


class FakeWorkflowPool:
    """Fake asyncpg-style pool for DB-backed ingestion job state."""

    def __init__(self) -> None:
        self.conn = FakeWorkflowConn()

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[FakeWorkflowConn]:
        yield self.conn


class FakeExtractionConn:
    """Fake async DB connection with stored child chunk rows."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    async def fetch(
        self, _query: str, tenant_id: str, document_id: str, *args: Any
    ) -> list[dict[str, Any]]:
        requested = set(args[0]) if args else None
        return [
            row
            for row in self.rows
            if row["tenant_id"] == tenant_id
            and str(row["document_id"]) == document_id
            and (requested is None or str(row["id"]) in requested)
        ]


class FakeExtractionPool:
    """Fake asyncpg-style pool for entity extraction chunk rehydration."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.conn = FakeExtractionConn(rows)

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[FakeExtractionConn]:
        yield self.conn


class RecordingEntityStore:
    """GraphEntityStore test double that records idempotent writes."""

    seen_entities: set[tuple[str, str]] = set()
    seen_facts: set[tuple[str, str, str, str]] = set()
    calls: list[list[ChildChunk]] = []

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    async def store(
        self,
        result: GraphExtractionResult,
        chunks: list[ChildChunk],
        tenant_id: str,
        document_id: UUID,
    ) -> dict[str, int]:
        self.calls.append(chunks)
        entities = 0
        for entity in result.entities:
            key = (tenant_id, entity.canonical_name)
            if key not in self.seen_entities:
                self.seen_entities.add(key)
                entities += 1
        facts = 0
        for relation in result.relations:
            key = (tenant_id, relation.subject, relation.relation_type, relation.object)
            if key not in self.seen_facts:
                self.seen_facts.add(key)
                facts += 1
        return {
            "entities": entities,
            "mentions": len(result.entities),
            "relations": 0,
            "candidate_facts": facts,
        }

    async def close(self) -> None:
        return None


def _stored_child_row(
    *, tenant_id: str = "tenant-a", text: str = "Acme Corp supports Project Atlas."
) -> dict[str, Any]:
    document_id = UUID("33333333-3333-4333-8333-333333333333")
    return {
        "id": UUID("11111111-1111-4111-8111-111111111111"),
        "parent_id": UUID("22222222-2222-4222-8222-222222222222"),
        "document_id": document_id,
        "tenant_id": tenant_id,
        "index_in_parent": 0,
        "text": text,
        "token_count": len(text.split()),
        "start_char_offset": 0,
        "end_char_offset": len(text),
        "page": 1,
        "modality": "text",
        "content_hash": "chunk-hash",
        "image_data": None,
        "metadata": {"source": "stored"},
        "created_at": datetime.utcnow(),
    }


class FakeEmbedder:
    async def embed_texts(
        self,
        texts: list[str],
        raise_on_error: bool = False,
    ) -> list[list[float]]:
        _ = raise_on_error
        return [[0.0, 0.0, 0.0] for _ in texts]

    async def close(self) -> None:
        pass


class FakeOntologySuggestionRepository:
    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []

    async def create_suggestion(self, **kwargs: Any) -> None:
        self.created.append(kwargs)


def _semantic_ingestion_config(*, enabled: bool) -> RAGConfig:
    return RAGConfig(
        rag_semantic_chunking_enabled=enabled,
        rag_semantic_chunking_embedding_boundary_enabled=False,
        rag_semantic_chunking_min_tokens=1,
        rag_semantic_chunking_max_tokens=200,
        rag_parent_chunk_tokens=120,
        rag_parent_chunk_max_tokens=120,
        rag_child_chunk_tokens=20,
        rag_chunk_overlap_tokens=0,
    )


async def _capture_ingestor_chunks(
    ingestor: Ingestor,
    captured: dict[str, list[ParentChunk] | list[ChildChunk]],
    *,
    text: str,
) -> IngestResult:
    async def fake_store_chunks(
        *,
        parent_chunks: list[ParentChunk],
        child_chunks: list[ChildChunk],
        document_id: object,
        file_name: str,
        file_hash: str,
        file_path: str | None,
        title: str,
        collection: str,
        knowledge_base_id: str | None,
        stats: IngestStats,
        progress_callback: object | None = None,
    ) -> tuple[list[str], list[str]]:
        _ = (
            document_id,
            file_name,
            file_hash,
            file_path,
            title,
            collection,
            knowledge_base_id,
            progress_callback,
        )
        captured["parents"] = parent_chunks
        captured["children"] = child_chunks
        stats.chunks_stored = len(child_chunks)
        return (
            [f"parent-{index}" for index, _parent in enumerate(parent_chunks)],
            [f"child-{index}" for index, _child in enumerate(child_chunks)],
        )

    ingestor._store_chunks = fake_store_chunks  # pyright: ignore[reportAttributeAccessIssue, reportPrivateUsage]
    return await ingestor.ingest_text(
        text=text, title="Semantic Metadata", source_document="inline"
    )


def _load_dashboard_main() -> ModuleType:
    _install_optional_dependency_stubs()
    module_path = Path(__file__).resolve().parents[1] / "dashboard" / "backend" / "main.py"
    spec = importlib.util.spec_from_file_location("dashboard_backend_task7_under_test", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.asyncio
async def test_cli_and_dashboard_route_to_canonical_service(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Patch the canonical service once and observe CLI plus dashboard calls."""

    source = tmp_path / "doc.md"
    source.write_text("canonical ingestion", encoding="utf-8")
    calls: list[tuple[str, ingestion_service.IngestionServiceRequest]] = []

    class FakeCanonicalIngestionService:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def ingest_file(
            self,
            request: ingestion_service.IngestionServiceRequest,
            progress_callback: ingestion_service.StageProgressCallback | None = None,
        ) -> ingestion_service.IngestionServiceResult:
            calls.append(("ingest_file", request))
            if progress_callback:
                progress_callback(
                    ingestion_service.IngestionJobState(
                        job_id=request.job_id or "generated-job",
                        tenant_id=request.tenant_id,
                        source_uri=str(request.file_path),
                        collection=request.collection,
                        status="completed",
                        completed_stages=list(ingestion_service.CANONICAL_INGESTION_STAGES),
                        document_id="receipt-doc",
                    )
                )
            stats = IngestStats(
                documents_processed=1,
                pages_processed=1,
                parent_chunks=1,
                child_chunks=1,
                chunks_stored=1,
            )
            return ingestion_service.IngestionServiceResult(
                success=True,
                source_document=Path(request.file_path).name,
                stats=stats,
                job_id=request.job_id or "generated-job",
                chunk_ids=["chunk-1"],
                parent_ids=["parent-1"],
                completed_stages=list(ingestion_service.CANONICAL_INGESTION_STAGES),
                metadata={"document_id": "receipt-doc"},
            )

        async def count_tenant_documents(self) -> int:
            return 0

        async def check_already_ingested(self, _file_paths: list[str]) -> set[str]:
            return set()

        async def close(self) -> None:
            pass

    monkeypatch.setattr(
        ingestion_service,
        "CanonicalIngestionService",
        FakeCanonicalIngestionService,
    )

    from triple_hybrid_rag import cli

    monkeypatch.setattr(cli, "_interrupted", False)
    args = cli._build_parser().parse_args(
        ["ingest", str(source), "--tenant", "tenant-a", "--collection", "docs"]
    )
    await cli._run_ingest(args)

    dashboard = _load_dashboard_main()
    dashboard.ingestion_jobs["dashboard-job"] = dashboard.IngestionJob(
        job_id="dashboard-job",
        status="pending",
        file_name=source.name,
        file_type="txt",
        progress=0.0,
        stages=[],
        created_at=datetime.utcnow().isoformat(),
        updated_at=datetime.utcnow().isoformat(),
    )
    await dashboard.run_ingestion("dashboard-job", source, "tenant-a")

    assert [call[0] for call in calls] == ["ingest_file", "ingest_file"]
    assert calls[0][1].tenant_id == "tenant-a"
    assert calls[0][1].collection == "docs"
    assert calls[1][1].tenant_id == "tenant-a"
    assert calls[1][1].job_id == "dashboard-job"
    assert dashboard.ingestion_jobs["dashboard-job"].status == "completed"


class FakeResumableStrategy:
    def __init__(self) -> None:
        self.calls = {
            ingestion_service.PARSING_STAGE: 0,
            ingestion_service.OCR_STAGE: 0,
            ingestion_service.CHUNKING_STAGE: 0,
            ingestion_service.EMBEDDING_STAGE: 0,
            ingestion_service.STORAGE_STAGE: 0,
        }
        self.fail_embedding = True

    async def parse(self, context: ingestion_service.IngestionWorkflowContext) -> None:
        _ = context
        self.calls[ingestion_service.PARSING_STAGE] += 1

    async def process_ocr(self, context: ingestion_service.IngestionWorkflowContext) -> None:
        _ = context
        self.calls[ingestion_service.OCR_STAGE] += 1

    async def chunk(self, context: ingestion_service.IngestionWorkflowContext) -> None:
        _ = context
        self.calls[ingestion_service.CHUNKING_STAGE] += 1

    async def embed(self, context: ingestion_service.IngestionWorkflowContext) -> None:
        _ = context
        self.calls[ingestion_service.EMBEDDING_STAGE] += 1
        if self.fail_embedding:
            raise RuntimeError("forced embedding failure")

    async def store(self, context: ingestion_service.IngestionWorkflowContext) -> None:
        self.calls[ingestion_service.STORAGE_STAGE] += 1
        stats = IngestStats(
            documents_processed=1,
            pages_processed=1,
            parent_chunks=1,
            child_chunks=1,
            chunks_embedded=1,
            chunks_stored=1,
        )
        context.legacy_result = IngestResult(
            success=True,
            source_document=Path(context.request.file_path).name,
            stats=stats,
            chunk_ids=["chunk-1"],
            parent_ids=["parent-1"],
        )

    async def close(self) -> None:
        pass


@pytest.mark.asyncio
async def test_partial_failure_can_resume_from_receipt(tmp_path: Path) -> None:
    """Completed stages are skipped on retry after a partial failure."""

    source = tmp_path / "resume.md"
    source.write_text("resume safely", encoding="utf-8")
    store = ingestion_service.InMemoryIngestionJobStore()
    strategy = FakeResumableStrategy()
    service = ingestion_service.CanonicalIngestionService(
        tenant_id="tenant-a",
        collection="docs",
        strategy=strategy,
        job_store=store,
    )
    request = ingestion_service.IngestionServiceRequest(
        file_path=source,
        tenant_id="tenant-a",
        collection="docs",
        job_id="resume-job",
    )

    failed = await service.ingest_file(request)

    assert not failed.success
    assert failed.error == "forced embedding failure"
    failed_state = await store.get("resume-job")
    assert failed_state is not None
    assert failed_state.completed_stages == [
        ingestion_service.RECEIPT_STAGE,
        ingestion_service.PARSING_STAGE,
        ingestion_service.OCR_STAGE,
        ingestion_service.CHUNKING_STAGE,
    ]
    assert failed_state.active_stage == ingestion_service.EMBEDDING_STAGE
    assert strategy.calls[ingestion_service.PARSING_STAGE] == 1
    assert strategy.calls[ingestion_service.CHUNKING_STAGE] == 1
    assert strategy.calls[ingestion_service.STORAGE_STAGE] == 0

    strategy.fail_embedding = False
    resumed = await service.ingest_file(request)

    assert resumed.success
    assert resumed.chunk_ids == ["chunk-1"]
    assert resumed.completed_stages == list(ingestion_service.CANONICAL_INGESTION_STAGES)
    assert strategy.calls[ingestion_service.PARSING_STAGE] == 1
    assert strategy.calls[ingestion_service.OCR_STAGE] == 1
    assert strategy.calls[ingestion_service.CHUNKING_STAGE] == 1
    assert strategy.calls[ingestion_service.EMBEDDING_STAGE] == 2
    assert strategy.calls[ingestion_service.STORAGE_STAGE] == 1


@pytest.mark.asyncio
async def test_workflow_crash_resume(tmp_path: Path) -> None:
    """Canonical ingestion resumes from DB-backed workflow state after a crash."""

    source = tmp_path / "durable-resume.md"
    source.write_text("resume through durable workflow state", encoding="utf-8")
    pool = FakeWorkflowPool()
    request = ingestion_service.IngestionServiceRequest(
        file_path=source,
        tenant_id="tenant-a",
        collection="docs",
        job_id="durable-ingestion-job",
    )

    first_strategy = FakeResumableStrategy()
    first_service = ingestion_service.CanonicalIngestionService(
        tenant_id="tenant-a",
        collection="docs",
        pool=pool,
        strategy=first_strategy,
        provenance=ingestion_service.ProvenanceRepository(),
    )

    failed = await first_service.ingest_file(request)

    assert not failed.success
    assert failed.error == "forced embedding failure"
    assert first_strategy.calls[ingestion_service.PARSING_STAGE] == 1
    assert first_strategy.calls[ingestion_service.CHUNKING_STAGE] == 1
    assert first_strategy.calls[ingestion_service.STORAGE_STAGE] == 0

    second_strategy = FakeResumableStrategy()
    second_strategy.fail_embedding = False
    second_service = ingestion_service.CanonicalIngestionService(
        tenant_id="tenant-a",
        collection="docs",
        pool=pool,
        strategy=second_strategy,
        provenance=ingestion_service.ProvenanceRepository(),
    )

    resumed = await second_service.ingest_file(request)

    assert resumed.success
    assert resumed.receipt is not None
    assert resumed.chunk_ids == ["chunk-1"]
    assert resumed.completed_stages == list(ingestion_service.CANONICAL_INGESTION_STAGES)
    assert second_strategy.calls[ingestion_service.PARSING_STAGE] == 0
    assert second_strategy.calls[ingestion_service.OCR_STAGE] == 0
    assert second_strategy.calls[ingestion_service.CHUNKING_STAGE] == 0
    assert second_strategy.calls[ingestion_service.EMBEDDING_STAGE] == 1
    assert second_strategy.calls[ingestion_service.STORAGE_STAGE] == 1
    assert resumed.metadata["attempts"] == {
        ingestion_service.RECEIPT_STAGE: 1,
        ingestion_service.PARSING_STAGE: 1,
        ingestion_service.OCR_STAGE: 1,
        ingestion_service.CHUNKING_STAGE: 1,
        ingestion_service.EMBEDDING_STAGE: 2,
        ingestion_service.STORAGE_STAGE: 1,
        ingestion_service.EVIDENCE_STAGE: 1,
        ingestion_service.ENTITY_EXTRACTION_STAGE: 1,
    }


def test_default_legacy_strategy_reports_only_atomic_real_stages() -> None:
    strategy = object.__new__(ingestion_service.LegacyIngestorStrategy)

    assert strategy.workflow_stages == (
        ingestion_service.RECEIPT_STAGE,
        ingestion_service.STORAGE_STAGE,
        ingestion_service.EVIDENCE_STAGE,
        ingestion_service.ENTITY_EXTRACTION_STAGE,
    )
    assert ingestion_service.PARSING_STAGE not in strategy.workflow_stages
    assert ingestion_service.OCR_STAGE not in strategy.workflow_stages
    assert ingestion_service.CHUNKING_STAGE not in strategy.workflow_stages
    assert ingestion_service.EMBEDDING_STAGE not in strategy.workflow_stages


@pytest.mark.asyncio
async def test_legacy_strategy_failure_uses_non_empty_error(tmp_path: Path) -> None:
    source = tmp_path / "failed.txt"
    source.write_text("failed legacy result", encoding="utf-8")

    class FailingLegacyIngestor:
        async def ingest_file(self, **_kwargs: Any) -> IngestResult:
            return IngestResult(
                success=False,
                source_document=source.name,
                stats=IngestStats(),
                error="",
            )

    strategy = cast(Any, object.__new__(ingestion_service.LegacyIngestorStrategy))
    strategy.ingestor = FailingLegacyIngestor()
    request = ingestion_service.IngestionServiceRequest(
        file_path=source,
        tenant_id="tenant-a",
        collection="docs",
    )
    context = ingestion_service.IngestionWorkflowContext(
        request=request,
        state=ingestion_service.IngestionJobState(
            job_id="failed-legacy-job",
            tenant_id="tenant-a",
            source_uri=str(source),
            collection="docs",
        ),
    )

    with pytest.raises(RuntimeError, match="legacy ingestion failed without details"):
        await strategy.store(context)

    assert context.legacy_result is not None
    assert context.legacy_result.error == ""


@pytest.mark.asyncio
async def test_ingestor_stores_text_without_live_embedding_provider(tmp_path: Path) -> None:
    class TimeoutEmbedder:
        async def embed_texts(
            self, _texts: list[str], raise_on_error: bool = False
        ) -> list[list[float]]:
            assert raise_on_error is True
            raise TimeoutError()

        async def close(self) -> None:
            pass

    source_text = "Provider-free ingestion still stores lexical chunks for local dashboard uploads."
    ingestor = Ingestor(
        tenant_id="tenant-a",
        category="docs",
        embedder=TimeoutEmbedder(),
        dedup_enabled=False,
        config=RAGConfig(
            rag_ingest_embed_retry_attempts=1,
        ),
    )

    async def fake_store_chunks(
        *,
        parent_chunks: list[ParentChunk],
        child_chunks: list[ChildChunk],
        document_id: object,
        file_name: str,
        file_hash: str,
        file_path: str | None,
        title: str,
        collection: str,
        knowledge_base_id: str | None,
        stats: IngestStats,
        progress_callback: object | None = None,
    ) -> tuple[list[str], list[str]]:
        _ = (
            document_id,
            file_name,
            file_hash,
            file_path,
            title,
            collection,
            knowledge_base_id,
            progress_callback,
        )
        assert parent_chunks
        assert child_chunks
        assert all(chunk.embedding is None for chunk in child_chunks)
        stats.chunks_stored = len(child_chunks)
        return ["parent-1"], ["child-1"]

    ingestor._store_chunks = fake_store_chunks  # pyright: ignore[reportAttributeAccessIssue, reportPrivateUsage]

    result = await ingestor.ingest_text(
        text=source_text,
        title="Provider Free",
        source_document=str(tmp_path / "provider-free.txt"),
    )

    assert result.success
    assert result.chunk_ids == ["child-1"]
    assert result.stats.chunks_embedded == 0
    assert result.stats.errors == [
        "Embedding failed after retries (TimeoutError); storing chunks without embeddings"
    ]


@pytest.mark.asyncio
async def test_entity_extraction_rehydrates_stored_chunks_and_repairs_idempotently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeExtractor:
        def __init__(self, config: RAGConfig) -> None:
            self.config = config

        async def extract(self, chunks: list[ChildChunk]) -> GraphExtractionResult:
            assert chunks[0].metadata["source"] == "stored"
            return GraphExtractionResult(
                entities=[
                    EntityExtraction(
                        chunk_id=str(chunks[0].id),
                        name="Acme Corp",
                        canonical_name="acme corp",
                        entity_type="ORGANIZATION",
                        mention_text="Acme Corp",
                        confidence=0.9,
                    )
                ],
                relations=[
                    RelationExtraction(
                        chunk_id=str(chunks[0].id),
                        subject="acme corp",
                        object="project atlas",
                        relation_type="RELATED_TO",
                        confidence=0.8,
                        evidence="Acme Corp supports Project Atlas.",
                    )
                ],
            )

    RecordingEntityStore.seen_entities = set()
    RecordingEntityStore.seen_facts = set()
    RecordingEntityStore.calls = []
    monkeypatch.setattr(ingestion_service, "EntityRelationExtractor", FakeExtractor)
    monkeypatch.setattr(ingestion_service, "GraphEntityStore", RecordingEntityStore)
    service = ingestion_service.CanonicalIngestionService(
        tenant_id="tenant-a",
        collection="docs",
        pool=FakeExtractionPool([_stored_child_row()]),
    )

    first = await service.repair_entity_extraction(
        tenant_id="tenant-a",
        document_id="33333333-3333-4333-8333-333333333333",
    )
    second = await service.repair_entity_extraction(
        tenant_id="tenant-a",
        document_id="33333333-3333-4333-8333-333333333333",
    )

    assert first["status"] == "completed"
    assert first["result"]["entities"] == 1
    assert first["result"]["candidate_facts"] == 1
    assert first["result"]["relations"] == 0
    assert second["status"] == "completed"
    assert second["result"]["entities"] == 0
    assert second["result"]["candidate_facts"] == 0
    assert len(RecordingEntityStore.calls) == 2


@pytest.mark.asyncio
async def test_entity_extraction_no_entity_success_records_zero_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class EmptyExtractor:
        def __init__(self, config: RAGConfig) -> None:
            self.config = config

        async def extract(self, chunks: list[ChildChunk]) -> GraphExtractionResult:
            assert chunks
            return GraphExtractionResult(status="completed")

    monkeypatch.setattr(ingestion_service, "EntityRelationExtractor", EmptyExtractor)
    service = ingestion_service.CanonicalIngestionService(
        tenant_id="tenant-a",
        collection="docs",
        pool=FakeExtractionPool([_stored_child_row(text="ordinary lowercase text")]),
    )

    outcome = await service.repair_entity_extraction(
        tenant_id="tenant-a",
        document_id="33333333-3333-4333-8333-333333333333",
    )

    assert outcome["status"] == "completed"
    assert outcome["error"] is None
    assert outcome["result"]["entities"] == 0
    assert outcome["result"]["mentions"] == 0
    assert outcome["result"]["candidate_facts"] == 0


@pytest.mark.asyncio
async def test_entity_extraction_failure_records_status_and_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailingExtractor:
        def __init__(self, config: RAGConfig) -> None:
            self.config = config

        async def extract(self, chunks: list[ChildChunk]) -> GraphExtractionResult:
            assert chunks
            return GraphExtractionResult(status="failed", error="forced extraction failure")

    monkeypatch.setattr(ingestion_service, "EntityRelationExtractor", FailingExtractor)
    service = ingestion_service.CanonicalIngestionService(
        tenant_id="tenant-a",
        collection="docs",
        pool=FakeExtractionPool([_stored_child_row()]),
    )

    outcome = await service.repair_entity_extraction(
        tenant_id="tenant-a",
        document_id="33333333-3333-4333-8333-333333333333",
    )

    assert outcome["status"] == "failed"
    assert outcome["error"] == "forced extraction failure"
    assert outcome["result"]["error"] == "forced extraction failure"


@pytest.mark.asyncio
async def test_ingestor_semantic_metadata_is_opt_in_and_keeps_parent_child_chunks() -> None:
    text = "Alpha sentence one. Beta sentence two. Gamma sentence three. Delta sentence four."
    default_captured: dict[str, list[ParentChunk] | list[ChildChunk]] = {}
    semantic_captured: dict[str, list[ParentChunk] | list[ChildChunk]] = {}

    default_result = await _capture_ingestor_chunks(
        Ingestor(
            config=_semantic_ingestion_config(enabled=False),
            embedder=FakeEmbedder(),
            dedup_enabled=False,
        ),
        default_captured,
        text=text,
    )
    semantic_result = await _capture_ingestor_chunks(
        Ingestor(
            config=_semantic_ingestion_config(enabled=True),
            embedder=FakeEmbedder(),
            dedup_enabled=False,
        ),
        semantic_captured,
        text=text,
    )

    assert default_result.success
    assert semantic_result.success
    assert all(isinstance(parent, ParentChunk) for parent in default_captured["parents"])
    assert all(isinstance(child, ChildChunk) for child in semantic_captured["children"])
    assert all("chunking_strategy" not in parent.metadata for parent in default_captured["parents"])
    assert all("chunking_strategy" not in child.metadata for child in default_captured["children"])
    assert all(
        parent.metadata["chunking_strategy_version"] == "boundary_planner_v1"
        for parent in semantic_captured["parents"]
    )
    assert all(
        child.metadata["chunking_strategy"] == "boundary_planner"
        for child in semantic_captured["children"]
    )


@pytest.mark.asyncio
async def test_semantic_ingestion_and_ontology_review_coexist_without_provider_calls() -> None:
    config = _semantic_ingestion_config(enabled=True)
    config.rag_ontology_unknown_label_policy = "suggestion"
    repository = FakeOntologySuggestionRepository()
    text = (
        "Titanium is a material for Project Atlas. "
        "Acme Corp supplies Titanium. "
        "Mountain Pass is a critical mineral asset."
    )
    captured: dict[str, list[ParentChunk] | list[ChildChunk]] = {}

    ingest_result = await _capture_ingestor_chunks(
        Ingestor(config=config, embedder=FakeEmbedder(), dedup_enabled=False),
        captured,
        text=text,
    )
    children = cast(list[ChildChunk], captured["children"])
    first_child = children[0]
    extractor = EntityRelationExtractor(
        config=config,
        client=cast(Any, object()),
        ontology_suggestion_repository=repository,
    )
    provider_calls = 0

    async def deterministic_extract_batch(chunks: list[ChildChunk]) -> GraphExtractionResult:
        nonlocal provider_calls
        assert chunks == children
        payload = {
            "entities": [
                {
                    "chunk_id": str(first_child.id),
                    "name": "Titanium",
                    "canonical_name": "titanium",
                    "entity_type": " material ",
                    "mention_text": "Titanium",
                    "confidence": 0.93,
                },
                {
                    "chunk_id": str(first_child.id),
                    "name": "Acme Corp",
                    "canonical_name": "acme corp",
                    "entity_type": "ORGANIZATION",
                    "mention_text": "Acme Corp",
                    "confidence": 0.91,
                },
                {
                    "chunk_id": str(first_child.id),
                    "name": "Mountain Pass",
                    "canonical_name": "mountain pass",
                    "entity_type": "CRITICAL_MINERAL_ASSET",
                    "mention_text": "Mountain Pass",
                    "confidence": 0.97,
                },
            ],
            "relations": [
                {
                    "chunk_id": str(first_child.id),
                    "subject": "Acme Corp",
                    "object": "Titanium",
                    "relation_type": " supplies ",
                    "confidence": 0.88,
                    "evidence": "Acme Corp supplies Titanium.",
                }
            ],
        }
        return _parse_extraction_response(json.dumps(payload), config)

    extractor._extract_batch = deterministic_extract_batch  # type: ignore[method-assign]
    extraction = await extractor.extract(children)

    assert ingest_result.success
    assert all(isinstance(parent, ParentChunk) for parent in captured["parents"])
    assert all(isinstance(child, ChildChunk) for child in children)
    assert first_child.metadata["chunking_strategy"] == "boundary_planner"
    assert first_child.metadata["chunking_strategy_version"] == "boundary_planner_v1"
    assert first_child.metadata["semantic_boundary_reason"] == "sentence_boundary"
    assert first_child.metadata["semantic_boundary_fallback_split_used"] is False
    assert first_child.metadata["semantic_embedding_boundary_enabled"] is False
    assert provider_calls == 0
    assert extraction.entities[0].entity_type == "MATERIAL"
    assert extraction.entities[0].metadata["raw_label"] == " material "
    assert extraction.entities[0].metadata["canonical_label"] == "MATERIAL"
    assert extraction.entities[0].metadata["ontology_label_status"] == "approved"
    assert extraction.entities[2].entity_type == "CONCEPT"
    assert extraction.entities[2].metadata["raw_label"] == "CRITICAL_MINERAL_ASSET"
    assert extraction.entities[2].metadata["canonical_label"] == "CONCEPT"
    assert extraction.entities[2].metadata["suggested_label"] == "CRITICAL_MINERAL_ASSET"
    assert extraction.entities[2].metadata["ontology_label_status"] == "suggestion_pending"
    assert extraction.relations[0].relation_type == "SUPPLIES"
    assert extraction.relations[0].confidence == pytest.approx(0.88)
    assert extraction.relations[0].metadata["raw_label"] == " supplies "
    assert extraction.relations[0].metadata["canonical_label"] == "SUPPLIES"
    assert repository.created == [
        {
            "tenant_id": "default",
            "label": "CRITICAL_MINERAL_ASSET",
            "label_kind": "entity",
            "confidence": 0.97,
            "source": "llm",
            "source_chunk_id": str(first_child.id),
            "ontology_version": "v1",
            "metadata": {
                "raw_label": "CRITICAL_MINERAL_ASSET",
                "canonical_label": "CONCEPT",
                "normalization_reason": "already_canonical",
            },
        }
    ]


@pytest.mark.asyncio
async def test_pipelined_ingestor_preserves_semantic_chunk_metadata_when_enabled() -> None:
    pipeline = PipelinedIngestor(
        config=_semantic_ingestion_config(enabled=True),
        embedder=cast(MultimodalEmbedder, cast(object, FakeEmbedder())),
    )

    parents, children, stats = await pipeline.process_text_pipelined(
        "Intro sentence. Details sentence. Follow up sentence.",
        tenant_id="tenant-a",
    )

    assert parents
    assert children
    assert stats.chunks_produced == len(children)
    assert all(parent.metadata["chunking_strategy"] == "boundary_planner" for parent in parents)
    assert all(
        child.metadata["chunking_strategy_version"] == "boundary_planner_v1" for child in children
    )


def test_rag_initializes_hierarchical_chunker_with_semantic_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from triple_hybrid_rag import rag as rag_module

    class FakeComponent:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        async def close(self) -> None:
            pass

    def fake_get_embedder(_config: RAGConfig) -> FakeComponent:
        return FakeComponent()

    monkeypatch.setattr(rag_module, "get_embedder", fake_get_embedder)
    monkeypatch.setattr(rag_module, "QueryPlanner", FakeComponent)
    monkeypatch.setattr(rag_module, "RRFFusion", FakeComponent)
    monkeypatch.setattr(rag_module, "Reranker", FakeComponent)
    monkeypatch.setattr(rag_module, "EntityRelationExtractor", FakeComponent)
    monkeypatch.setattr(rag_module, "GraphEntityStore", FakeComponent)

    rag = rag_module.RAG(config=_semantic_ingestion_config(enabled=True))
    parents, children = rag.chunker.split_document(
        text="RAG path sentence. Another path sentence.",
        document_id=uuid4(),
    )

    assert parents
    assert children
    assert parents[0].metadata["chunking_strategy_version"] == "boundary_planner_v1"


def test_dashboard_run_ingestion_has_no_unreachable_legacy_branch() -> None:
    source = Path(__file__).resolve().parents[1] / "dashboard" / "backend" / "main.py"
    text = source.read_text(encoding="utf-8")
    run_ingestion_body = text.split("async def run_ingestion", 1)[1].split(
        '@app.post("/api/ingest/upload")', 1
    )[0]

    assert "# Initialize stages" not in run_ingestion_body
    assert "DocumentLoader(pdf_dpi=300" not in run_ingestion_body
    assert "return\n\n    #" not in run_ingestion_body

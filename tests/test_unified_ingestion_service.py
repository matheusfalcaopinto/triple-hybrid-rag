"""Contract tests for the canonical ingestion service convergence seam."""

from __future__ import annotations

import asyncio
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

pytestmark = pytest.mark.usefixtures("local_tiktoken_encoding")


class _FakeEncoding:
    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def encode(self, text: str) -> list[str]:
        return text.split()

    def decode(self, tokens: list[str]) -> str:
        return " ".join(tokens)


def _install_optional_dependency_stubs() -> None:
    if "tiktoken" not in sys.modules:
        fake_tiktoken = ModuleType("tiktoken")
        fake_tiktoken_any = cast(Any, fake_tiktoken)
        fake_tiktoken_any.Encoding = _FakeEncoding
        fake_tiktoken_any.encoding_for_model = lambda _model: _FakeEncoding()
        fake_tiktoken_any.get_encoding = lambda _encoding: _FakeEncoding()
        sys.modules["tiktoken"] = fake_tiktoken
    elif not hasattr(sys.modules["tiktoken"], "Encoding"):
        cast(Any, sys.modules["tiktoken"]).Encoding = _FakeEncoding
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

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        normalized = " ".join(query.lower().split())
        if normalized.startswith("insert into rag_workflow_jobs") and "returning" in normalized:
            await self.execute(query, *args)
            return dict(self.rows[str(args[0])])
        if "where tenant_id = $1" in normalized and "job_id = $2" in normalized:
            tenant_id, job_id = map(str, args[:2])
            row = self.rows.get(job_id)
            if row is None or row["tenant_id"] != tenant_id:
                return None
            return dict(row)
        job_id = str(args[0])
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
            "idempotency_key": args[11] if len(args) > 11 else None,
            "lease_owner": args[12] if len(args) > 12 else None,
            "lease_expires_at": args[13] if len(args) > 13 else None,
            "last_heartbeat_at": args[14] if len(args) > 14 else None,
            "checkpoint_version": int(args[15]) if len(args) > 15 else 0,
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
            and (
                requested is None
                or str(row["id"]) in requested
                or str(row.get("occurrence_id")) in requested
            )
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
    graph_write_request_ids: list[str | None] = []

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    async def store(
        self,
        result: GraphExtractionResult,
        chunks: list[ChildChunk],
        tenant_id: str,
        document_id: UUID,
        graph_write_request_id: str | None = None,
    ) -> dict[str, int]:
        self.calls.append(chunks)
        self.graph_write_request_ids.append(graph_write_request_id)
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
            "published_relations": 0,
            "candidate_facts": facts,
            "candidate_facts_total": len(result.relations),
            "candidate_facts_pending": len(result.relations),
            "candidate_facts_promoted": 0,
            "candidate_facts_rejected": 0,
            "candidate_facts_reviewed": 0,
        }

    async def close(self) -> None:
        return None


def _stored_child_row(
    *, tenant_id: str = "tenant-a", text: str = "Acme Corp supports Project Atlas."
) -> dict[str, Any]:
    document_id = UUID("33333333-3333-4333-8333-333333333333")
    return {
        "id": UUID("11111111-1111-4111-8111-111111111111"),
        "occurrence_id": UUID("44444444-4444-4444-8444-444444444444"),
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
        return [[1.0, 0.5, 0.25] for _ in texts]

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
        rag_parent_chunk_tokens=512,
        rag_parent_chunk_max_tokens=512,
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
                progress_result = progress_callback(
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
                if asyncio.iscoroutine(progress_result):
                    await progress_result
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
    monkeypatch.setattr(
        dashboard,
        "get_settings",
        lambda: RAGConfig(_env_file=None, rag_entity_extraction_enabled=False),
    )
    dashboard.ingestion_jobs["dashboard-job"] = dashboard.IngestionJob(
        job_id="dashboard-job",
        tenant_id="tenant-a",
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
    assert calls[1][1].job_id == "dashboard-job:canonical"
    assert dashboard.ingestion_jobs["dashboard-job"].status == "completed"


@pytest.mark.parametrize("failure_stage", ["construction", "ingestion"])
async def test_dashboard_canonical_exception_is_durable_and_terminal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure_stage: str
) -> None:
    dashboard = _load_dashboard_main()
    source = tmp_path / "failure.txt"
    source.write_text("synthetic input", encoding="utf-8")
    persisted = []
    legacy_calls = []

    class FailingService:
        def __init__(self, **_kwargs: Any) -> None:
            if failure_stage == "construction":
                raise RuntimeError("canonical construction failure")

        async def ingest_file(self, *_args: Any, **_kwargs: Any) -> None:
            raise RuntimeError("canonical ingestion failure")

        async def close(self) -> None:
            pass

    async def persist(tenant_id: str, job: Any, *, expected_lease_owner: str | None = None) -> None:
        assert expected_lease_owner is None
        persisted.append((tenant_id, job.status, job.error))

    def legacy_loader(**_kwargs: Any) -> None:
        legacy_calls.append(True)
        raise RuntimeError("legacy path must not execute")

    monkeypatch.setattr(ingestion_service, "CanonicalIngestionService", FailingService)
    monkeypatch.setattr(
        dashboard,
        "get_settings",
        lambda: RAGConfig(_env_file=None, rag_entity_extraction_enabled=False),
    )
    monkeypatch.setattr(dashboard, "_persist_dashboard_ingestion_job_update", persist)
    monkeypatch.setattr(dashboard, "DocumentLoader", legacy_loader)
    job = dashboard.IngestionJob(
        job_id="failed-canonical",
        tenant_id="tenant-a",
        status="pending",
        file_name=source.name,
        file_type="txt",
        progress=0.0,
        stages=[],
        created_at=datetime.utcnow().isoformat(),
        updated_at=datetime.utcnow().isoformat(),
    )
    dashboard.ingestion_jobs[job.job_id] = job

    await dashboard.run_ingestion(job.job_id, source, "tenant-a")

    assert not legacy_calls
    expected = [("tenant-a", "pending", None)]
    if failure_stage == "ingestion":
        expected.append(("tenant-a", "running", None))
    expected.append(("tenant-a", "failed", f"canonical {failure_stage} failure"))
    assert persisted == expected
    assert job.status == "failed"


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
        config=RAGConfig(_env_file=None, rag_entity_extraction_enabled=False),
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
        ingestion_service.TABLE_EXTRACTION_STAGE,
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
        config=RAGConfig(_env_file=None, rag_entity_extraction_enabled=False),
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
        config=RAGConfig(_env_file=None, rag_entity_extraction_enabled=False),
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
        ingestion_service.TABLE_EXTRACTION_STAGE: 1,
        ingestion_service.EMBEDDING_STAGE: 2,
        ingestion_service.STORAGE_STAGE: 1,
        ingestion_service.EVIDENCE_STAGE: 1,
        ingestion_service.ENTITY_EXTRACTION_STAGE: 1,
    }


@pytest.mark.asyncio
async def test_progress_callback_is_awaited_and_includes_stage_substatus(tmp_path: Path) -> None:
    source = tmp_path / "progress.md"
    source.write_text("progress is durable", encoding="utf-8")
    store = ingestion_service.InMemoryIngestionJobStore()
    strategy = FakeResumableStrategy()
    strategy.fail_embedding = False
    service = ingestion_service.CanonicalIngestionService(
        tenant_id="tenant-a",
        collection="docs",
        config=RAGConfig(_env_file=None, rag_entity_extraction_enabled=False),
        strategy=strategy,
        job_store=store,
    )
    observed: list[tuple[str, str | None, bool]] = []

    async def progress(state: ingestion_service.IngestionJobState) -> None:
        await asyncio.sleep(0)
        observed.append(
            (
                state.status,
                state.active_stage,
                ingestion_service.STORAGE_STAGE in state.metadata.get("stage_status", {}),
            )
        )

    result = await service.ingest_file(
        ingestion_service.IngestionServiceRequest(
            file_path=source,
            tenant_id="tenant-a",
            collection="docs",
            job_id="progress-job",
        ),
        progress_callback=progress,
    )

    state = await store.get("progress-job")
    assert result.success
    assert observed
    assert observed[-1] == ("completed", None, True)
    assert state is not None
    assert state.content_status == "ready"
    assert state.graph_status == "disabled"
    storage_status = state.metadata["stage_status"][ingestion_service.STORAGE_STAGE]
    assert storage_status["status"] == "completed"
    assert storage_status["counters"]["chunks_stored"] == 1


@pytest.mark.asyncio
async def test_legacy_ingestor_awaits_progress_callback_for_real_stages() -> None:
    ingestor = Ingestor(
        tenant_id="tenant-a",
        config=RAGConfig(_env_file=None, rag_entity_extraction_enabled=False),
        embedder=FakeEmbedder(),
        dedup_enabled=False,
    )
    events: list[tuple[str, int, int]] = []

    async def fake_store_chunks(
        *,
        parent_chunks: list[ParentChunk],
        child_chunks: list[ChildChunk],
        document_id: object,
        file_name: str,
        file_hash: str,
        file_path: str | None,
        title: str,
        collection: str | None,
        knowledge_base_id: str | None,
        stats: IngestStats,
        progress_callback: object | None = None,
    ) -> tuple[list[str], list[str]]:
        _ = (
            parent_chunks,
            document_id,
            file_name,
            file_hash,
            file_path,
            title,
            collection,
            knowledge_base_id,
        )
        if progress_callback is not None:
            result = progress_callback(1, 1)
            if asyncio.iscoroutine(result):
                await result
        stats.chunks_stored = len(child_chunks)
        return (["parent-1"], [str(chunk.id) for chunk in child_chunks])

    async def progress(stage: str, current: int, total: int) -> None:
        await asyncio.sleep(0)
        events.append((stage, current, total))

    ingestor._store_chunks = fake_store_chunks  # pyright: ignore[reportAttributeAccessIssue, reportPrivateUsage]
    result = await ingestor.ingest_text(
        "Acme Corp supports Project Atlas.",
        title="Progress",
        source_document="inline-progress",
        progress_callback=progress,
    )

    assert result.success
    assert ("chunking", 0, 1) in events
    assert ("chunking", 1, 1) in events
    assert events[-1][0] == "storing"
    assert any(stage == "embedding" and current > 0 for stage, current, _total in events)


@pytest.mark.asyncio
async def test_legacy_strategy_persists_real_ingestor_progress(tmp_path: Path) -> None:
    class FakeLegacyIngestor:
        async def ingest_file(self, **kwargs: Any) -> IngestResult:
            callback = kwargs["progress_callback"]
            await callback("embedding", 1, 2)
            stats = IngestStats(chunks_embedded=1, chunks_stored=1)
            return IngestResult(
                success=True,
                source_document="file.md",
                stats=stats,
                chunk_ids=["chunk-1"],
                parent_ids=["parent-1"],
            )

        async def close(self) -> None:
            return None

    source = tmp_path / "file.md"
    source.write_text("hello", encoding="utf-8")
    state = ingestion_service.IngestionJobState(
        job_id="legacy-progress",
        tenant_id="tenant-a",
        source_uri=str(source),
        collection="docs",
        status="processing",
    )
    saved: list[dict[str, Any]] = []
    observed: list[tuple[str | None, dict[str, Any]]] = []

    async def persist(current: ingestion_service.IngestionJobState) -> None:
        saved.append(dict(current.metadata.get("stage_status", {})))

    async def progress(current: ingestion_service.IngestionJobState) -> None:
        observed.append((current.active_stage, dict(current.metadata.get("stage_status", {}))))

    context = ingestion_service.IngestionWorkflowContext(
        request=ingestion_service.IngestionServiceRequest(
            file_path=source,
            tenant_id="tenant-a",
            collection="docs",
        ),
        state=state,
        progress_callback=progress,
        progress_persister=persist,
    )
    strategy = ingestion_service.LegacyIngestorStrategy.__new__(
        ingestion_service.LegacyIngestorStrategy
    )
    strategy.ingestor = FakeLegacyIngestor()

    await strategy.store(context)

    assert saved
    assert observed
    embedding_status = state.metadata["stage_status"][ingestion_service.EMBEDDING_STAGE]
    assert embedding_status["status"] == "running"
    assert embedding_status["counters"]["chunks_embedded"] == 1
    assert embedding_status["counters"]["chunks_total"] == 2


@pytest.mark.asyncio
async def test_entity_stage_failure_leaves_content_ready_for_targeted_retry(tmp_path: Path) -> None:
    source = tmp_path / "entity-failure.md"
    source.write_text("content survives graph failure", encoding="utf-8")
    store = ingestion_service.InMemoryIngestionJobStore()
    strategy = FakeResumableStrategy()
    strategy.fail_embedding = False

    async def fail_entity_stage(_context: ingestion_service.IngestionWorkflowContext) -> None:
        raise RuntimeError("entity provider unavailable")

    service = ingestion_service.CanonicalIngestionService(
        tenant_id="tenant-a",
        collection="docs",
        strategy=strategy,
        job_store=store,
        stage_handlers={ingestion_service.ENTITY_EXTRACTION_STAGE: fail_entity_stage},
    )

    result = await service.ingest_file(
        ingestion_service.IngestionServiceRequest(
            file_path=source,
            tenant_id="tenant-a",
            collection="docs",
            job_id="entity-failure-job",
        )
    )

    state = await store.get("entity-failure-job")
    assert not result.success
    assert result.error == "entity provider unavailable"
    assert state is not None
    assert state.status == "failed"
    assert state.content_status == "ready"
    assert state.extraction_status == "failed"
    assert state.graph_status == "failed"
    assert ingestion_service.EVIDENCE_STAGE in state.completed_stages
    assert ingestion_service.ENTITY_EXTRACTION_STAGE not in state.completed_stages


@pytest.mark.asyncio
async def test_entity_stage_running_sets_extraction_status_processing() -> None:
    store = ingestion_service.InMemoryIngestionJobStore()
    state = ingestion_service.IngestionJobState(
        job_id="entity-running-job",
        tenant_id="tenant-a",
        source_uri="file://entity-running.md",
        collection="docs",
        content_status="ready",
        extraction_status="pending",
        graph_status="pending",
        metadata={"workflow_stages": [ingestion_service.ENTITY_EXTRACTION_STAGE]},
    )
    service = ingestion_service.CanonicalIngestionService(
        tenant_id="tenant-a",
        collection="docs",
        strategy=FakeResumableStrategy(),
        job_store=store,
    )

    await service._mark_stage_running(  # noqa: SLF001 - regression for runtime projection state
        state, ingestion_service.ENTITY_EXTRACTION_STAGE, None
    )

    saved = await store.get("entity-running-job")
    assert saved is not None
    assert saved.active_stage == ingestion_service.ENTITY_EXTRACTION_STAGE
    assert saved.extraction_status == "processing"
    assert saved.graph_status == "pending"


def test_default_legacy_strategy_reports_only_atomic_real_stages() -> None:
    strategy = object.__new__(ingestion_service.LegacyIngestorStrategy)

    assert strategy.workflow_stages == (
        ingestion_service.RECEIPT_STAGE,
        ingestion_service.TABLE_EXTRACTION_STAGE,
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
async def test_ingestor_reports_provider_timeout_without_storing_chunks(tmp_path: Path) -> None:
    class TimeoutEmbedder:
        async def embed_texts(
            self, _texts: list[str], raise_on_error: bool = False
        ) -> list[list[float]]:
            assert raise_on_error is True
            raise TimeoutError()

        async def close(self) -> None:
            pass

    source_text = "An embedding timeout must fail ingestion before chunks are stored."
    ingestor = Ingestor(
        tenant_id="tenant-a",
        category="docs",
        embedder=TimeoutEmbedder(),
        dedup_enabled=False,
        config=RAGConfig(
            _env_file=None,
            rag_config_toml_path="",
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
        title="Provider Timeout",
        source_document=str(tmp_path / "provider-timeout.txt"),
    )

    assert not result.success
    assert result.chunk_ids == []
    assert result.stats.chunks_embedded == 0
    assert result.stats.chunks_stored == 0
    assert result.error == (
        "Embedding failed after retries (TimeoutError); "
        "configured embedding provider did not return usable vectors"
    )
    assert result.stats.errors == [result.error]


class _AlwaysFailingEmbedder:
    storage_dimensions = 1024

    async def embed_texts(
        self, _texts: list[str], raise_on_error: bool = False
    ) -> list[list[float]]:
        assert raise_on_error is True
        raise RuntimeError("synthetic embedding backend unavailable")

    async def close(self) -> None:
        pass


@pytest.mark.asyncio
async def test_ingestor_does_not_store_chunks_after_total_embedding_failure() -> None:
    ingestor = Ingestor(
        tenant_id="tenant-a",
        category="docs",
        embedder=cast(Any, _AlwaysFailingEmbedder()),
        dedup_enabled=False,
        config=RAGConfig(
            _env_file=None, rag_config_toml_path="", rag_ingest_embed_retry_attempts=1
        ),
    )
    store_called = False

    async def fail_if_store_called(**_kwargs: Any) -> tuple[list[str], list[str]]:
        nonlocal store_called
        store_called = True
        return ["parent"], ["child"]

    ingestor._store_chunks = fail_if_store_called  # pyright: ignore[reportAttributeAccessIssue, reportPrivateUsage]

    result = await ingestor.ingest_text(
        text="Provider failure must not publish a completed lexical-only ingest unless explicitly configured.",
        title="Embedding failure",
        source_document="synthetic://embedding-failure",
    )

    assert not result.success
    assert result.chunk_ids == []
    assert result.parent_ids == []
    assert result.stats.chunks_stored == 0
    assert any("Embedding failed after retries" in error for error in result.stats.errors)
    assert result.error == result.stats.errors[-1]
    assert store_called is False


@pytest.mark.asyncio
@pytest.mark.parametrize("source_kind", ["text", "file"])
async def test_canonical_ingestion_marks_real_provider_failure_before_storage(
    source_kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = RAGConfig(
        _env_file=None,
        rag_config_toml_path="",
        rag_ingest_embed_retry_attempts=1,
        rag_ocr_mode="off",
        rag_preserve_tables=False,
    )
    strategy = ingestion_service.LegacyIngestorStrategy(
        tenant_id="tenant-a",
        collection="docs",
        config=config,
        embedder=_AlwaysFailingEmbedder(),
    )
    store_calls: list[dict[str, Any]] = []

    async def no_database() -> None:
        return None

    async def record_storage(**kwargs: Any) -> tuple[list[str], list[str]]:
        store_calls.append(kwargs)
        return ["unexpected-parent"], ["unexpected-child"]

    monkeypatch.setattr(strategy.ingestor, "_get_db_pool", no_database)
    monkeypatch.setattr(strategy.ingestor, "_store_chunks", record_storage)
    service = ingestion_service.CanonicalIngestionService(
        tenant_id="tenant-a", collection="docs", config=config, strategy=strategy
    )
    text = "A configured provider failure must propagate through the canonical ingestion job."
    try:
        if source_kind == "text":
            result = await service.ingest_text(text, source_uri="synthetic://embedding-failure")
        else:
            source = tmp_path / "embedding-failure.txt"
            source.write_text(text)
            result = await service.ingest_file(
                ingestion_service.IngestionServiceRequest(
                    file_path=source, tenant_id="tenant-a", collection="docs"
                )
            )
        state = await service.job_store.get(result.job_id)
        assert not result.success
        assert state is not None and state.status == "failed"
        assert state.active_stage == ingestion_service.EMBEDDING_STAGE
        assert ingestion_service.STORAGE_STAGE not in state.completed_stages
        assert state.error == result.error
        assert result.error is not None and "Embedding failed after retries" in result.error
        assert result.receipt is not None and result.receipt.status == "failed"
        assert result.receipt.metadata["parser_status"] == "failed"
        assert result.receipt.metadata["ingestion_error"] == result.error
        stored_receipt = await service.provenance.get_document_receipt(
            "tenant-a", result.receipt.document_id
        )
        assert stored_receipt is not None and stored_receipt.status == "failed"
        assert result.chunk_ids == [] and result.parent_ids == []
        assert store_calls == []
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_entity_extraction_rehydrates_stored_chunks_and_repairs_idempotently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeExtractor:
        def __init__(self, config: RAGConfig) -> None:
            self.config = config

        async def extract(self, chunks: list[ChildChunk]) -> GraphExtractionResult:
            assert chunks[0].metadata["source"] == "stored"
            assert str(chunks[0].occurrence_id) == "44444444-4444-4444-8444-444444444444"
            assert chunks[0].metadata["occurrence_id"] == "44444444-4444-4444-8444-444444444444"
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
    RecordingEntityStore.graph_write_request_ids = []
    monkeypatch.setattr(ingestion_service, "EntityRelationExtractor", FakeExtractor)
    monkeypatch.setattr(ingestion_service, "GraphEntityStore", RecordingEntityStore)
    store = ingestion_service.InMemoryIngestionJobStore()
    state = ingestion_service.IngestionJobState(
        job_id="repair-idempotent-job",
        tenant_id="tenant-a",
        source_uri="thr:document:33333333-3333-4333-8333-333333333333",
        collection="docs",
    )
    await store.save(state)
    service = ingestion_service.CanonicalIngestionService(
        tenant_id="tenant-a",
        collection="docs",
        pool=FakeExtractionPool([_stored_child_row()]),
        job_store=store,
    )

    first = await service.repair_entity_extraction(
        tenant_id="tenant-a",
        document_id="33333333-3333-4333-8333-333333333333",
    )
    second = await service.repair_entity_extraction(
        tenant_id="tenant-a",
        document_id="33333333-3333-4333-8333-333333333333",
        job_id="repair-idempotent-job",
    )

    assert first["status"] == "completed"
    assert first["result"]["entities"] == 1
    assert first["result"]["candidate_facts"] == 1
    assert first["result"]["candidate_facts_inserted"] == 1
    assert first["result"]["candidate_facts_total"] == 1
    assert first["result"]["relations"] == 0
    assert first["result"]["relations_extracted"] == 1
    assert second["status"] == "completed"
    assert second["result"]["entities"] == 0
    assert second["result"]["candidate_facts"] == 0
    assert second["result"]["candidate_facts_inserted"] == 0
    assert second["result"]["candidate_facts_total"] == 1
    assert second["result"]["relations"] == 0
    assert second["result"]["relations_extracted"] == 1
    saved = await store.get("repair-idempotent-job")
    assert saved is not None
    assert saved.graph_status == "awaiting_review"
    assert len(RecordingEntityStore.calls) == 2
    assert RecordingEntityStore.graph_write_request_ids == [None, None]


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
async def test_entity_extraction_repair_persists_empty_graph_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class EmptyExtractor:
        def __init__(self, config: RAGConfig) -> None:
            self.config = config

        async def extract(self, chunks: list[ChildChunk]) -> GraphExtractionResult:
            assert chunks
            return GraphExtractionResult(status="completed")

    monkeypatch.setattr(ingestion_service, "EntityRelationExtractor", EmptyExtractor)
    store = ingestion_service.InMemoryIngestionJobStore()
    state = ingestion_service.IngestionJobState(
        job_id="repair-empty-job",
        tenant_id="tenant-a",
        source_uri="thr:document:33333333-3333-4333-8333-333333333333",
        collection="docs",
    )
    await store.save(state)
    service = ingestion_service.CanonicalIngestionService(
        tenant_id="tenant-a",
        collection="docs",
        pool=FakeExtractionPool([_stored_child_row(text="ordinary lowercase text")]),
        job_store=store,
    )

    await service.repair_entity_extraction(
        tenant_id="tenant-a",
        document_id="33333333-3333-4333-8333-333333333333",
        job_id="repair-empty-job",
    )

    saved = await store.get("repair-empty-job")
    assert saved is not None
    assert saved.entity_extraction_status == "completed"
    assert saved.extraction_status == "completed"
    assert saved.graph_status == "empty"
    assert saved.entity_extraction_result is not None
    assert saved.entity_extraction_result["candidate_facts"] == 0


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        ({"candidate_facts_total": 0, "candidate_facts_pending": 0}, "empty"),
        ({"candidate_facts_total": 1, "candidate_facts_pending": 1}, "awaiting_review"),
        (
            {
                "candidate_facts_total": 1,
                "candidate_facts_pending": 0,
                "candidate_facts_reviewed": 1,
            },
            "reviewed",
        ),
        (
            {
                "candidate_facts_total": 1,
                "candidate_facts_pending": 0,
                "candidate_facts_reviewed": 1,
                "published_relations": 1,
            },
            "published",
        ),
    ],
)
def test_entity_extraction_graph_status_uses_persisted_candidate_status_counts(
    result: dict[str, int], expected: str
) -> None:
    state = ingestion_service.IngestionJobState(
        job_id="repair-promoted-job",
        tenant_id="tenant-a",
        source_uri="thr:document:33333333-3333-4333-8333-333333333333",
        collection="docs",
        entity_extraction_status="completed",
        entity_extraction_result=result,
    )

    assert ingestion_service._graph_status_for_entity_outcome(state) == expected


@pytest.mark.asyncio
async def test_entity_extraction_profile_revision_is_forwarded_and_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: dict[str, Any] = {}

    class RevisionExtractor:
        def __init__(
            self,
            config: RAGConfig,
            llm_provider: Any | None = None,
            model_revision: str | None = None,
        ) -> None:
            observed["config"] = config
            observed["llm_provider"] = llm_provider
            observed["model_revision"] = model_revision

        async def extract(self, chunks: list[ChildChunk]) -> GraphExtractionResult:
            assert chunks
            return GraphExtractionResult(
                status="completed",
                extractor_version="extractor-test-v2",
                model_id="qwen3-8b",
                model_revision=str(observed["model_revision"] or ""),
                provider="profile-provider",
            )

    provider = object()

    async def resolve_profile(
        config: RAGConfig, pool: Any, tenant_id: str, *, require_ready: bool
    ) -> tuple[RAGConfig, Any, dict[str, Any]]:
        assert require_ready is True
        assert tenant_id == "tenant-a"
        return config, provider, {"model": "qwen3-8b", "model_revision": "rev-profile-1"}

    import triple_hybrid_rag.extraction_profiles as extraction_profiles

    monkeypatch.setattr(ingestion_service, "EntityRelationExtractor", RevisionExtractor)
    monkeypatch.setattr(extraction_profiles, "resolve_extraction_profile", resolve_profile)
    service = ingestion_service.CanonicalIngestionService(
        tenant_id="tenant-a",
        collection="docs",
        config=RAGConfig(
            _env_file=None,
            rag_entity_extraction_profile_id=UUID("55555555-5555-4555-8555-555555555555"),
        ),
        pool=FakeExtractionPool([_stored_child_row(text="ordinary lowercase text")]),
    )

    outcome = await service.repair_entity_extraction(
        tenant_id="tenant-a",
        document_id="33333333-3333-4333-8333-333333333333",
    )

    assert observed["llm_provider"] is provider
    assert observed["model_revision"] == "rev-profile-1"
    assert outcome["result"]["model_revision"] == "rev-profile-1"
    assert outcome["result"]["extractor_version"] == "extractor-test-v2"
    assert outcome["result"]["profile"]["model_revision"] == "rev-profile-1"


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
    config.rag_child_chunk_tokens = 64
    config.rag_ontology_unknown_label_policy = "suggestion"
    repository = FakeOntologySuggestionRepository()
    text = (
        "Titanium is a material for Project Atlas. "
        "Acme Corp supplies Titanium. "
        "Mountain Pass is a critical mineral asset."
    )
    captured: dict[str, list[ParentChunk] | list[ChildChunk]] = {}

    ingest_result = await _capture_ingestor_chunks(
        Ingestor(
            tenant_id="tenant-a",
            config=config,
            embedder=FakeEmbedder(),
            dedup_enabled=False,
        ),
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
            "tenant_id": "tenant-a",
            "label": "CRITICAL_MINERAL_ASSET",
            "label_kind": "entity",
            "confidence": 0.97,
            "source": "llm",
            "source_chunk_id": str(first_child.id),
            "ontology_version": "v1",
            "metadata": {
                "raw_label": "CRITICAL_MINERAL_ASSET",
                "canonical_label": "CONCEPT",
                "normalization_reason": "unknown_entity_label_normalized_to_concept",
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
    monkeypatch.setattr(rag_module, "get_reranker", fake_get_embedder)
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

"""Canonical ingestion wiring for table-aware extraction."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from uuid import UUID, uuid4

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.contracts import DocumentReceipt
from triple_hybrid_rag.ingestion import service as ingestion_service
from triple_hybrid_rag.ingestion.ingest import Ingestor, IngestResult, IngestStats
from triple_hybrid_rag.ingestion.loaders import FileType, LoadedDocument, PageContent
from triple_hybrid_rag.object_storage import LocalFileObjectStorage
from triple_hybrid_rag.provenance import ProvenanceRepository
from triple_hybrid_rag.tenant import TenantScopedPool
from triple_hybrid_rag.types import QueryPlan, SourceKind

_DEFAULT_DSN = (
    "postgresql://thr_completion_login:thr_synthetic_runtime_only@127.0.0.1:55439/thr_completion"
)


def _rag_config(**kwargs: Any) -> RAGConfig:
    config_factory = cast(Any, RAGConfig)
    values = {"rag_config_toml_path": "", "rag_entity_extraction_enabled": False, **kwargs}
    return cast(RAGConfig, config_factory(_env_file=None, **values))


class _RecordingTextIngestor:
    def __init__(self) -> None:
        self.source_metadata: dict[str, Any] | None = None

    async def ingest_text(self, *args: Any, **kwargs: Any) -> IngestResult:
        self.source_metadata = dict(kwargs["source_metadata"])
        return IngestResult(
            success=True,
            source_document=str(kwargs["source_document"]),
            stats=IngestStats(),
            chunk_ids=["11111111-1111-1111-1111-111111111111"],
            parent_ids=["22222222-2222-2222-2222-222222222222"],
            metadata={"document_id": "33333333-3333-3333-3333-333333333333"},
        )

    async def close(self) -> None:
        return None


class _RecordingFileIngestor:
    def __init__(self, document: Any) -> None:
        self.source_metadata: dict[str, Any] | None = None
        self.processed_document: Any | None = None
        self.loader = SimpleNamespace(load=lambda _path: document)

    async def ingest_file(self, **kwargs: Any) -> IngestResult:
        self.source_metadata = dict(kwargs.get("source_metadata") or {})
        self.processed_document = kwargs.get("processed_document")
        return IngestResult(
            success=True,
            source_document="report.pdf",
            stats=IngestStats(),
            chunk_ids=["11111111-1111-1111-1111-111111111111"],
            parent_ids=["22222222-2222-2222-2222-222222222222"],
            metadata={"document_id": "33333333-3333-3333-3333-333333333333"},
        )

    async def close(self) -> None:
        return None


class _CountingLoader:
    def __init__(self, document: LoadedDocument) -> None:
        self.document = document
        self.calls = 0

    def load(self, _path: str | Path) -> LoadedDocument:
        self.calls += 1
        return self.document


class _CountingFileIngestor:
    def __init__(self, document: LoadedDocument, *, fail_store: bool = False) -> None:
        self.loader = _CountingLoader(document)
        self.fail_store = fail_store
        self.ocr_calls = 0
        self.source_metadata: dict[str, Any] | None = None
        self.processed_document: LoadedDocument | None = None

    async def _process_ocr(
        self,
        document: LoadedDocument,
        stats: IngestStats,
        progress_callback: Any = None,
    ) -> None:
        del stats, progress_callback
        self.ocr_calls += 1
        for page in document.pages:
            page.text = f"{page.text}\n| OCR Product | Revenue |\n| --- | --- |\n| Atlas | 1200 |"

    async def ingest_file(self, **kwargs: Any) -> IngestResult:
        self.source_metadata = dict(kwargs.get("source_metadata") or {})
        self.processed_document = kwargs.get("processed_document")
        if self.fail_store:
            return IngestResult(
                success=False,
                source_document="report.pdf",
                stats=IngestStats(),
                error="forced storage failure",
                metadata={"document_id": "33333333-3333-3333-3333-333333333333"},
            )
        return IngestResult(
            success=True,
            source_document="report.pdf",
            stats=IngestStats(),
            chunk_ids=["11111111-1111-1111-1111-111111111111"],
            parent_ids=["22222222-2222-2222-2222-222222222222"],
            metadata={"document_id": "33333333-3333-3333-3333-333333333333"},
        )

    async def close(self) -> None:
        return None


class _StaticPlanner:
    async def close(self) -> None:
        return None

    async def plan(self, query: str) -> QueryPlan:
        return QueryPlan(
            original_query=query,
            keywords=query.split(),
            semantic_query_text=query,
            lexical_top_k=3,
            semantic_top_k=0,
            graph_top_k=0,
            weights={"lexical": 1.0, "semantic": 0.0, "graph": 0.0},
        )


class _FakeEmbeddingProvider:
    async def embed_texts(
        self, texts: list[str], *, raise_on_error: bool = False
    ) -> list[list[float]]:
        del raise_on_error
        return [[0.01] * 1024 for _text in texts]


@pytest.mark.asyncio
async def test_canonical_ingest_text_extracts_markdown_table_metadata(tmp_path: Path) -> None:
    table = "| Metric | Value |\n| --- | --- |\n| Recall | 0.91 |"
    strategy = cast(Any, object.__new__(ingestion_service.LegacyIngestorStrategy))
    strategy.workflow_stages = ingestion_service.LegacyIngestorStrategy.workflow_stages
    strategy.ingestor = _RecordingTextIngestor()
    service = ingestion_service.CanonicalIngestionService(
        tenant_id="tenant-a",
        strategy=strategy,
        provenance=ProvenanceRepository(),
        object_storage=LocalFileObjectStorage(tmp_path / "objects"),
        config=_rag_config(rag_semantic_chunking_preserve_tables=True),
    )

    result = await service.ingest_text(
        f"Benchmark summary.\n\n{table}\n\nDone.",
        tenant_id="tenant-a",
        collection="docs",
        title="Table Doc",
        source_uri="inline://table-doc",
        source_kind=SourceKind.TEXT,
    )

    assert result.success, result.error
    table_extraction = result.metadata["table_extraction"]
    assert table_extraction["status"] == "completed"
    assert table_extraction["table_count"] == 1
    assert table_extraction["tables"][0]["table"]["headers"] == ["Metric", "Value"]
    assert table_extraction["tables"][0]["table"]["rows"] == [["Recall", "0.91"]]
    assert strategy.ingestor.source_metadata["table_extraction"] == table_extraction
    assert result.receipt is not None
    assert result.receipt.metadata["ingestion_result"]["table_extraction"] == table_extraction
    assert ingestion_service.TABLE_EXTRACTION_STAGE in result.completed_stages


@pytest.mark.asyncio
async def test_canonical_ingest_table_extraction_respects_flag_off(tmp_path: Path) -> None:
    strategy = cast(Any, object.__new__(ingestion_service.LegacyIngestorStrategy))
    strategy.workflow_stages = ingestion_service.LegacyIngestorStrategy.workflow_stages
    strategy.ingestor = _RecordingTextIngestor()
    service = ingestion_service.CanonicalIngestionService(
        tenant_id="tenant-a",
        strategy=strategy,
        provenance=ProvenanceRepository(),
        object_storage=LocalFileObjectStorage(tmp_path / "objects"),
        config=_rag_config(rag_semantic_chunking_preserve_tables=False),
    )

    result = await service.ingest_text(
        "| A | B |\n| --- | --- |\n| one | two |",
        tenant_id="tenant-a",
        source_uri="inline://flag-off",
    )

    assert result.success, result.error
    assert result.metadata["table_extraction"] == {
        "status": "skipped",
        "reason": "rag_semantic_chunking_preserve_tables=false",
    }
    assert (
        strategy.ingestor.source_metadata is None
        or "table_extraction" not in strategy.ingestor.source_metadata
    )


@pytest.mark.asyncio
async def test_canonical_resume_runs_table_extraction_for_old_receipt_only_state(
    tmp_path: Path,
) -> None:
    table = "| Service | SLA |\n| --- | --- |\n| Retrieval | 99.9 |"
    source_uri = "inline://old-receipt-table"
    store = ingestion_service.InMemoryIngestionJobStore()
    provenance = ProvenanceRepository()
    receipt = DocumentReceipt(
        document_id="33333333-3333-3333-3333-333333333333",
        tenant_id="tenant-a",
        source_uri=source_uri,
        checksum="old-checksum",
        mime_type="text/plain",
        language="unknown",
        version="1",
        status="received",
        access_policy_id="default",
        metadata={"collection": "docs"},
    )
    await store.save(
        ingestion_service.IngestionJobState(
            job_id="old-retry",
            tenant_id="tenant-a",
            source_uri=source_uri,
            collection="docs",
            status="failed",
            completed_stages=[ingestion_service.RECEIPT_STAGE],
            document_id=receipt.document_id,
            receipt=receipt,
        )
    )
    strategy = cast(Any, object.__new__(ingestion_service.LegacyIngestorStrategy))
    strategy.workflow_stages = ingestion_service.LegacyIngestorStrategy.workflow_stages
    strategy.ingestor = _RecordingTextIngestor()
    service = ingestion_service.CanonicalIngestionService(
        tenant_id="tenant-a",
        strategy=strategy,
        job_store=store,
        provenance=provenance,
        object_storage=LocalFileObjectStorage(tmp_path / "objects"),
        config=_rag_config(rag_semantic_chunking_preserve_tables=True),
    )

    result = await service.ingest_text(
        f"Recovered doc.\n\n{table}",
        tenant_id="tenant-a",
        collection="docs",
        title="Recovered Table",
        source_uri=source_uri,
        job_id="old-retry",
        source_kind=SourceKind.TEXT,
    )

    assert result.success, result.error
    assert result.metadata["table_extraction"]["table_count"] == 1
    assert strategy.ingestor.source_metadata is not None
    assert strategy.ingestor.source_metadata["table_extraction"]["tables"][0]["table"]["rows"] == [
        ["Retrieval", "99.9"]
    ]
    assert ingestion_service.TABLE_EXTRACTION_STAGE in result.completed_stages


@pytest.mark.asyncio
async def test_canonical_file_table_extraction_reuses_processed_document_without_second_ocr(
    tmp_path: Path,
) -> None:
    path = tmp_path / "ocr-table.pdf"
    path.write_bytes(b"%PDF synthetic fixture")
    document = LoadedDocument(
        file_path=str(path),
        file_type=FileType.PDF,
        file_hash="fixture-hash",
        pages=[PageContent(page_number=1, text="Scanned page", is_scanned=True)],
    )
    strategy = cast(Any, object.__new__(ingestion_service.LegacyIngestorStrategy))
    strategy.workflow_stages = ingestion_service.LegacyIngestorStrategy.workflow_stages
    strategy.ingestor = _CountingFileIngestor(document)
    service = ingestion_service.CanonicalIngestionService(
        tenant_id="tenant-a",
        strategy=strategy,
        provenance=ProvenanceRepository(),
        config=_rag_config(rag_semantic_chunking_preserve_tables=True),
    )

    result = await service.ingest_file(
        ingestion_service.IngestionServiceRequest(file_path=path, tenant_id="tenant-a")
    )

    assert result.success, result.error
    assert strategy.ingestor.loader.calls == 1
    assert strategy.ingestor.ocr_calls == 1
    assert strategy.ingestor.processed_document is document
    assert "OCR Product" in strategy.ingestor.processed_document.pages[0].text
    table_payload = cast(dict[str, Any], strategy.ingestor.source_metadata)["table_extraction"]
    assert table_payload["tables"][0]["table"]["rows"] == [["Atlas", "1200"]]
    assert table_payload["tables"][0]["metadata"]["start_char"] is not None
    assert table_payload["tables"][0]["metadata"]["end_char"] is not None


@pytest.mark.asyncio
async def test_canonical_resume_after_table_stage_uses_persisted_processed_snapshot(
    tmp_path: Path,
) -> None:
    path = tmp_path / "resume-table.pdf"
    path.write_bytes(b"%PDF synthetic fixture")
    first_document = LoadedDocument(
        file_path=str(path),
        file_type=FileType.PDF,
        file_hash="fixture-hash",
        pages=[
            PageContent(
                page_number=1,
                text="Scanned page",
                is_scanned=True,
                has_images=True,
                image_data=b"synthetic scan pixels",
            )
        ],
    )
    store = ingestion_service.InMemoryIngestionJobStore()
    first_strategy = cast(Any, object.__new__(ingestion_service.LegacyIngestorStrategy))
    first_strategy.workflow_stages = ingestion_service.LegacyIngestorStrategy.workflow_stages
    first_strategy.ingestor = _CountingFileIngestor(first_document, fail_store=True)
    first_service = ingestion_service.CanonicalIngestionService(
        tenant_id="tenant-a",
        strategy=first_strategy,
        job_store=store,
        provenance=ProvenanceRepository(),
        config=_rag_config(rag_semantic_chunking_preserve_tables=True),
    )
    request = ingestion_service.IngestionServiceRequest(
        file_path=path, tenant_id="tenant-a", job_id="resume-after-table"
    )

    failed = await first_service.ingest_file(request)

    assert not failed.success
    assert first_strategy.ingestor.loader.calls == 1
    assert first_strategy.ingestor.ocr_calls == 1
    failed_state = await store.get("resume-after-table")
    assert failed_state is not None
    assert ingestion_service.TABLE_EXTRACTION_STAGE in failed_state.completed_stages
    assert isinstance(failed_state.metadata.get("processed_document_snapshot"), dict)

    second_document = LoadedDocument(
        file_path=str(path),
        file_type=FileType.PDF,
        file_hash="fixture-hash",
        pages=[PageContent(page_number=1, text="unprocessed fallback", is_scanned=True)],
    )
    second_strategy = cast(Any, object.__new__(ingestion_service.LegacyIngestorStrategy))
    second_strategy.workflow_stages = ingestion_service.LegacyIngestorStrategy.workflow_stages
    second_strategy.ingestor = _CountingFileIngestor(second_document)
    second_service = ingestion_service.CanonicalIngestionService(
        tenant_id="tenant-a",
        strategy=second_strategy,
        job_store=store,
        provenance=ProvenanceRepository(),
        config=_rag_config(rag_semantic_chunking_preserve_tables=True),
    )

    resumed = await second_service.ingest_file(request)

    assert resumed.success, resumed.error
    assert second_strategy.ingestor.loader.calls == 0
    assert second_strategy.ingestor.ocr_calls == 0
    assert second_strategy.ingestor.processed_document is not second_document
    assert second_strategy.ingestor.processed_document is not None
    assert "OCR Product" in second_strategy.ingestor.processed_document.pages[0].text
    assert (
        cast(dict[str, Any], second_strategy.ingestor.source_metadata)["table_extraction"][
            "table_count"
        ]
        == 1
    )


@pytest.mark.usefixtures("local_tiktoken_encoding")
def test_ingest_file_uses_processed_document_for_chunks_and_table_metadata(
    tmp_path: Path,
) -> None:
    path = tmp_path / "processed.md"
    path.write_text("raw", encoding="utf-8")
    processed = LoadedDocument(
        file_path=str(path),
        file_type=FileType.TXT,
        file_hash="fixture-hash",
        pages=[
            PageContent(
                page_number=1,
                text="Processed table\n\n| Product | Revenue |\n| --- | --- |\n| Atlas | 1200 |",
            )
        ],
    )
    captured: dict[str, list[Any]] = {}
    ingestor = Ingestor(
        tenant_id="tenant-a",
        category="docs",
        loader=cast(Any, SimpleNamespace(load=lambda _path: (_ for _ in ()).throw(AssertionError))),
        embedder=cast(Any, _FakeEmbeddingProvider()),
        config=_rag_config(rag_semantic_chunking_preserve_tables=True),
    )

    async def fake_store_chunks(
        parent_chunks: list[Any],
        child_chunks: list[Any],
        **kwargs: Any,
    ) -> tuple[list[str], list[str]]:
        captured["parents"] = parent_chunks
        captured["children"] = child_chunks
        captured["source_metadata"] = [kwargs["source_metadata"]]
        return ["parent-1"], [str(child_chunks[0].id)]

    cast(Any, ingestor)._store_chunks = fake_store_chunks

    import asyncio

    result = asyncio.run(
        ingestor.ingest_file(
            path,
            title="Processed",
            category="docs",
            source_metadata={"table_extraction": {"table_count": 1}},
            processed_document=processed,
        )
    )

    assert result.success, result.error
    assert "Atlas" in captured["children"][0].text
    assert captured["source_metadata"][0]["table_extraction"] == {"table_count": 1}
    assert result.metadata["table_extraction"] == {"table_count": 1}


@pytest.mark.asyncio
async def test_canonical_ingest_file_preserves_pdf_loader_table_metadata(tmp_path: Path) -> None:
    path = tmp_path / "report.pdf"
    path.write_bytes(b"%PDF synthetic fixture")
    document = SimpleNamespace(
        error=None,
        file_type=SimpleNamespace(value="pdf"),
        pages=[
            SimpleNamespace(
                page_number=2,
                text="Extracted PDF page text.",
                tables=["| Item | Qty |\n| --- | --- |\n| Bolt | 7 |"],
            )
        ],
    )
    strategy = cast(Any, object.__new__(ingestion_service.LegacyIngestorStrategy))
    strategy.workflow_stages = ingestion_service.LegacyIngestorStrategy.workflow_stages
    strategy.ingestor = _RecordingFileIngestor(document)
    service = ingestion_service.CanonicalIngestionService(
        tenant_id="tenant-a",
        strategy=strategy,
        provenance=ProvenanceRepository(),
        config=_rag_config(rag_semantic_chunking_preserve_tables=True),
    )

    result = await service.ingest_file(
        ingestion_service.IngestionServiceRequest(file_path=path, tenant_id="tenant-a")
    )

    assert result.success, result.error
    table_extraction = result.metadata["table_extraction"]
    assert table_extraction["table_count"] == 1
    assert table_extraction["tables"][0]["page_number"] == 2
    assert table_extraction["tables"][0]["source_format"] == "pdf"
    assert table_extraction["tables"][0]["table"]["rows"] == [["Bolt", "7"]]


@pytest.mark.asyncio
async def test_canonical_ingest_file_reports_invalid_table_loader_error(tmp_path: Path) -> None:
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"broken")
    document = SimpleNamespace(
        error="bad pdf table stream", file_type=SimpleNamespace(value="pdf"), pages=[]
    )
    strategy = cast(Any, object.__new__(ingestion_service.LegacyIngestorStrategy))
    strategy.workflow_stages = ingestion_service.LegacyIngestorStrategy.workflow_stages
    strategy.ingestor = _RecordingFileIngestor(document)
    service = ingestion_service.CanonicalIngestionService(
        tenant_id="tenant-a",
        strategy=strategy,
        provenance=ProvenanceRepository(),
        config=_rag_config(rag_semantic_chunking_preserve_tables=True),
    )

    result = await service.ingest_file(
        ingestion_service.IngestionServiceRequest(file_path=path, tenant_id="tenant-a")
    )

    assert not result.success
    assert result.error == "bad pdf table stream"
    assert ingestion_service.TABLE_EXTRACTION_STAGE not in result.completed_stages


@pytest.mark.asyncio
async def test_live_pg_table_metadata_reaches_retrievable_chunk_metadata() -> None:
    if os.environ.get("THR_RUN_LIVE_TABLE_INGESTION") != "1":
        pytest.skip(
            "set THR_RUN_LIVE_TABLE_INGESTION=1 to run synthetic PostgreSQL table ingestion"
        )
    import asyncpg

    from triple_hybrid_rag.ingestion.service import CanonicalIngestionService
    from triple_hybrid_rag.retrieval.service import (
        CanonicalRetrievalService,
        RetrievalServiceRequest,
    )

    tenant_id = f"table-live-{uuid4().hex[:10]}"
    dsn = os.environ.get("THR_TABLE_INGESTION_DATABASE_URL", _DEFAULT_DSN)
    if ":55439/" not in dsn:
        pytest.skip("table ingestion live test only runs against the synthetic 55439 database")
    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)
    scoped_pool = TenantScopedPool(pool, tenant_id)
    config = _rag_config(
        database_url=dsn,
        rag_semantic_chunking_preserve_tables=True,
        rag_entity_extraction_enabled=False,
        rag_lexical_enabled=True,
        rag_semantic_enabled=False,
        rag_graph_enabled=False,
        rag_rerank_enabled=False,
        rag_denoise_enabled=False,
        rag_safety_threshold=0.0,
        rag_final_top_k=3,
        rag_lexical_top_k=3,
    )
    strategy = ingestion_service.LegacyIngestorStrategy(
        tenant_id=tenant_id,
        collection="docs",
        config=config,
        pool=scoped_pool,
        embedder=cast(Any, _FakeEmbeddingProvider()),
    )
    ingestion = CanonicalIngestionService(
        tenant_id=tenant_id,
        collection="docs",
        config=config,
        pool=scoped_pool,
        strategy=strategy,
    )
    try:
        result = await ingestion.ingest_text(
            "Benchmark table.\n\n| Product | Revenue |\n| --- | --- |\n| Atlas | 1200 |\n\nDone.",
            tenant_id=tenant_id,
            collection="docs",
            title="Revenue Table",
            source_uri=f"inline://{tenant_id}/revenue",
        )
        assert result.success, result.error
        retrieval = CanonicalRetrievalService(
            config=config, pool=scoped_pool, query_planner=cast(Any, _StaticPlanner())
        )
        retrieved = await retrieval.retrieve(
            RetrievalServiceRequest(
                query="Atlas revenue",
                tenant_id=tenant_id,
                collection="docs",
                top_k=3,
            )
        )
        assert retrieved.results
        assert any("Atlas" in item.text for item in retrieved.results)
        async with scoped_pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT metadata
                FROM rag_child_chunks
                WHERE tenant_id = $1 AND id = $2::uuid
                """,
                tenant_id,
                UUID(result.chunk_ids[0]),
            )
        assert row is not None
        raw_metadata = row["metadata"]
        if isinstance(raw_metadata, str):
            raw_metadata = json.loads(raw_metadata)
        metadata = cast(dict[str, Any], raw_metadata)
        first_payload = cast(dict[str, Any], metadata.get("table_extraction"))
        assert first_payload["table_count"] == 1
        assert first_payload["tables"][0]["table"]["rows"] == [["Atlas", "1200"]]
    finally:
        async with scoped_pool.acquire() as conn:
            for table in (
                "rag_evidence_links",
                "rag_document_receipts",
                "rag_chunk_occurrences",
                "rag_child_chunks",
                "rag_parent_chunks",
                "rag_document_collections",
                "rag_document_sources",
                "rag_corpus_revisions",
                "rag_workflow_jobs",
                "rag_documents",
            ):
                await conn.execute(f"DELETE FROM {table} WHERE tenant_id = $1", tenant_id)
        await pool.close()

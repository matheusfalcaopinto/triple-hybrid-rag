"""Regressions for canonical identity, failed-job replay and occurrence evidence."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.ingestion import service as module
from triple_hybrid_rag.ingestion.ingest import IngestResult, IngestStats
from triple_hybrid_rag.provenance import ProvenanceRepository
from triple_hybrid_rag.types import SourceKind, resolve_identity


class RecordingStrategy:
    workflow_stages = ("receipt", "storage", "evidence")

    def __init__(self) -> None:
        self.sources: list[str] = []
        self.fail = False

    async def store(self, context: module.IngestionWorkflowContext) -> None:
        if self.fail:
            raise RuntimeError("storage unavailable")
        self.sources.append(str(context.request.file_path))
        context.legacy_result = IngestResult(
            success=True,
            source_document=str(context.request.file_path),
            stats=IngestStats(),
            chunk_ids=["repeated", "repeated"],
            metadata={
                "chunk_spans": [
                    {
                        "chunk_id": "repeated",
                        "occurrence_id": "occ-first",
                        "char_start": 0,
                        "char_end": 4,
                    },
                    {
                        "chunk_id": "repeated",
                        "occurrence_id": "occ-second",
                        "char_start": 20,
                        "char_end": 24,
                    },
                ]
            },
        )


@pytest.mark.asyncio
async def test_identical_sources_and_collections_keep_stable_identity(tmp_path: Path) -> None:
    paths = [tmp_path / "one.md", tmp_path / "two.md"]
    for path in paths:
        path.write_text("same content")
    strategy = RecordingStrategy()
    service = module.CanonicalIngestionService(tenant_id="tenant-a", strategy=strategy)  # type: ignore[arg-type]
    first = await service.ingest_file(
        module.IngestionServiceRequest(file_path=paths[0], tenant_id="tenant-a", collection="one")
    )
    assert first.receipt is not None
    expected = resolve_identity(
        paths[0],
        sha256_content_hash=first.receipt.checksum,
        tenant_id="tenant-a",
        source_kind=SourceKind.FILE,
    )
    assert first.receipt.document_id == str(expected.document_id)
    second = await service.ingest_file(
        module.IngestionServiceRequest(file_path=paths[1], tenant_id="tenant-a", collection="two")
    )
    assert second.success and second.receipt is not None
    assert second.receipt.document_id == first.receipt.document_id
    assert second.receipt.source_uri == str(paths[1])
    assert len(strategy.sources) == 2
    await service.ingest_file(
        module.IngestionServiceRequest(file_path=paths[1], tenant_id="tenant-a", collection="three")
    )
    assert len(strategy.sources) == 3
    await service.ingest_file(
        module.IngestionServiceRequest(file_path=paths[1], tenant_id="tenant-a", collection="three")
    )
    assert (
        len(strategy.sources) == 3
    )  # Only an already-completed identical association is reusable.


@pytest.mark.asyncio
async def test_failed_receipt_never_deduplicates_unfinished_content(tmp_path: Path) -> None:
    path = tmp_path / "failure.md"
    path.write_text("retry content")
    strategy = RecordingStrategy()
    strategy.fail = True
    service = module.CanonicalIngestionService(tenant_id="tenant-a", strategy=strategy)  # type: ignore[arg-type]
    request = module.IngestionServiceRequest(file_path=path, tenant_id="tenant-a")
    first = await service.ingest_file(request)
    assert not first.success
    strategy.fail = False
    second = await service.ingest_file(request)
    assert second.success
    assert len(strategy.sources) == 1
    assert second.receipt is not None and second.receipt.status == "completed"


@pytest.mark.asyncio
async def test_repeated_chunk_evidence_keeps_each_occurrence(tmp_path: Path) -> None:
    path = tmp_path / "repeated.md"
    path.write_text("same same")
    provenance = ProvenanceRepository()
    capture = AsyncMock(wraps=provenance.put_evidence_link)
    provenance.put_evidence_link = capture  # type: ignore[method-assign]
    service = module.CanonicalIngestionService(
        tenant_id="tenant-a", strategy=RecordingStrategy(), provenance=provenance
    )  # type: ignore[arg-type]
    result = await service.ingest_file(
        module.IngestionServiceRequest(file_path=path, tenant_id="tenant-a")
    )
    assert result.success
    evidence = [call.args[0] for call in capture.await_args_list]
    assert [(row.occurrence_id, row.span_offsets.char_start) for row in evidence] == [
        ("occ-first", 0),
        ("occ-second", 20),
    ]


@pytest.mark.asyncio
async def test_resume_cannot_replace_another_source_or_tenant(tmp_path: Path) -> None:
    path = tmp_path / "one.md"
    path.write_text("first")
    other = tmp_path / "two.md"
    other.write_text("second")
    service = module.CanonicalIngestionService(strategy=RecordingStrategy())  # type: ignore[arg-type]
    await service.ingest_file(
        module.IngestionServiceRequest(file_path=path, tenant_id="tenant-a", job_id="job")
    )
    for source, tenant in ((other, "tenant-a"), (path, "tenant-b")):
        with pytest.raises(ValueError, match="different tenant or source"):
            await service.ingest_file(
                module.IngestionServiceRequest(file_path=source, tenant_id=tenant, job_id="job")
            )


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_tiktoken_encoding")
async def test_missing_file_and_tenant_mismatch_do_not_connect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    getter = AsyncMock(side_effect=AssertionError("must not open database"))
    monkeypatch.setattr(module.Ingestor, "_get_db_pool", getter)
    service = module.CanonicalIngestionService(
        tenant_id="tenant-a", config=RAGConfig(_env_file=None)
    )
    result = await service.ingest_file(
        module.IngestionServiceRequest(file_path=tmp_path / "absent", tenant_id="tenant-a")
    )
    assert not result.success
    with pytest.raises(ValueError, match="does not match"):
        await service.ingest_file(
            module.IngestionServiceRequest(file_path=tmp_path / "absent", tenant_id="tenant-b")
        )
    getter.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_tiktoken_encoding")
async def test_default_strategy_lazily_shares_pool_with_durable_stores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = object()
    jobs, receipts = object(), object()
    getter = AsyncMock(return_value=pool)
    monkeypatch.setattr(module.Ingestor, "_get_db_pool", getter)
    monkeypatch.setattr(
        module,
        "_default_ingestion_job_store",
        lambda current: jobs if current is pool else module.InMemoryIngestionJobStore(),
    )
    monkeypatch.setattr(
        module,
        "_default_provenance_repository",
        lambda current: receipts if current is pool else ProvenanceRepository(),
    )
    service = module.CanonicalIngestionService(
        tenant_id="tenant-a", config=RAGConfig(_env_file=None)
    )
    await service._ensure_durable_runtime()
    await service._ensure_durable_runtime()
    assert service.pool is pool and service.job_store is jobs and service.provenance is receipts
    getter.assert_awaited_once()


@pytest.mark.asyncio
async def test_ingest_text_uses_canonical_receipt_and_evidence_without_file(tmp_path: Path) -> None:
    from triple_hybrid_rag.object_storage import LocalFileObjectStorage

    object_storage = LocalFileObjectStorage(tmp_path / "objects")

    class TextIngestor:
        async def ingest_text(self, *args: Any, **kwargs: Any) -> IngestResult:
            assert args[0] == "feed body text"
            assert kwargs["source_document"] == "https://feeds.example.test/post-1"
            assert kwargs["source_kind"] == SourceKind.FEED
            assert kwargs["source_metadata"]["feed_source"] == "rss"
            assert kwargs["feed_guid"] == "entry-1"
            return IngestResult(
                success=True,
                source_document=kwargs["source_document"],
                stats=IngestStats(),
                chunk_ids=["11111111-1111-1111-1111-111111111111"],
                parent_ids=["22222222-2222-2222-2222-222222222222"],
                metadata={
                    "document_id": "33333333-3333-3333-3333-333333333333",
                    "chunk_spans": [
                        {
                            "chunk_id": "11111111-1111-1111-1111-111111111111",
                            "occurrence_id": "44444444-4444-4444-4444-444444444444",
                            "char_start": 0,
                            "char_end": 14,
                            "source_uri": "https://feeds.example.test/post-1",
                        }
                    ],
                },
            )

        async def close(self) -> None:
            pass

    strategy = cast(Any, object.__new__(module.LegacyIngestorStrategy))
    strategy.workflow_stages = module.LegacyIngestorStrategy.workflow_stages
    strategy.ingestor = TextIngestor()
    provenance = ProvenanceRepository()
    receipt_capture = AsyncMock(wraps=provenance.put_document_receipt)
    evidence_capture = AsyncMock(wraps=provenance.put_evidence_link)
    provenance.put_document_receipt = receipt_capture  # type: ignore[method-assign]
    provenance.put_evidence_link = evidence_capture  # type: ignore[method-assign]
    service = module.CanonicalIngestionService(
        tenant_id="tenant-a",
        strategy=strategy,
        provenance=provenance,
        object_storage=object_storage,
        config=RAGConfig(
            _env_file=None, rag_config_toml_path="", rag_entity_extraction_enabled=False
        ),
    )  # type: ignore[arg-type]

    result = await service.ingest_text(
        "feed body text",
        tenant_id="tenant-a",
        collection="feeds",
        title="Feed Entry",
        source_uri="https://feeds.example.test/post-1",
        source_kind=SourceKind.FEED,
        source_metadata={"feed_source": "rss"},
        feed_guid="entry-1",
        feed_url="https://feeds.example.test/post-1",
        feed_title="Feed Entry",
    )

    assert result.success
    assert result.source_document == "https://feeds.example.test/post-1"
    assert result.receipt is not None
    assert result.receipt.source_uri == "https://feeds.example.test/post-1"
    assert result.receipt.mime_type == "text/plain"
    assert result.receipt.object_ref is not None
    assert await object_storage.get_object(result.receipt.object_ref) == b"feed body text"
    assert result.receipt.metadata["source_kind"] == "feed"
    assert result.receipt.metadata["feed_source"] == "rss"
    assert result.completed_stages == list(module.LegacyIngestorStrategy.workflow_stages)
    assert receipt_capture.await_count == 2  # received, then completed
    evidence = evidence_capture.await_args.args[0]
    assert evidence.occurrence_id == "44444444-4444-4444-4444-444444444444"
    assert evidence.metadata["source_uri"] == "https://feeds.example.test/post-1"

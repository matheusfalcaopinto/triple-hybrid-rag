from __future__ import annotations

from pathlib import Path

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.contracts import ArtifactKind, DocumentReceipt
from triple_hybrid_rag.ingestion import service as ingestion_service
from triple_hybrid_rag.ingestion.ingest import IngestResult, IngestStats
from triple_hybrid_rag.object_storage import LocalFileObjectStorage
from triple_hybrid_rag.provenance import ProvenanceRepository


class RecordingStrategy:
    def __init__(self, provenance: ProvenanceRepository) -> None:
        self.provenance = provenance
        self.calls: list[str] = []
        self.receipt_seen_before_parse: DocumentReceipt | None = None

    async def parse(self, context: ingestion_service.IngestionWorkflowContext) -> None:
        self.calls.append(ingestion_service.PARSING_STAGE)
        assert context.receipt is not None
        self.receipt_seen_before_parse = await self.provenance.get_document_receipt(
            context.receipt.tenant_id,
            context.receipt.document_id,
        )

    async def process_ocr(self, context: ingestion_service.IngestionWorkflowContext) -> None:
        self.calls.append(ingestion_service.OCR_STAGE)

    async def chunk(self, context: ingestion_service.IngestionWorkflowContext) -> None:
        self.calls.append(ingestion_service.CHUNKING_STAGE)

    async def embed(self, context: ingestion_service.IngestionWorkflowContext) -> None:
        self.calls.append(ingestion_service.EMBEDDING_STAGE)

    async def store(self, context: ingestion_service.IngestionWorkflowContext) -> None:
        self.calls.append(ingestion_service.STORAGE_STAGE)
        context.legacy_result = IngestResult(
            success=True,
            source_document=Path(context.request.file_path).name,
            stats=IngestStats(documents_processed=1, chunks_stored=1),
            chunk_ids=[f"chunk-{context.receipt.version}" if context.receipt else "chunk"],
            parent_ids=[f"parent-{context.receipt.version}" if context.receipt else "parent"],
            metadata={
                "chunk_spans": [
                    {
                        "chunk_id": f"chunk-{context.receipt.version}"
                        if context.receipt
                        else "chunk",
                        "page_start": 2,
                        "page_end": 2,
                        "char_start": 5,
                        "char_end": 19,
                        "source_uri": str(context.request.file_path),
                    }
                ]
            },
        )

    async def close(self) -> None:
        pass


@pytest.mark.asyncio
async def test_receipt_created_before_parse_step(tmp_path: Path) -> None:
    source = tmp_path / "receipt.md"
    source.write_text("receipt before parse", encoding="utf-8")
    provenance = ProvenanceRepository()
    storage = LocalFileObjectStorage(tmp_path / "objects")
    strategy = RecordingStrategy(provenance)
    service = ingestion_service.CanonicalIngestionService(
        tenant_id="tenant-a",
        collection="docs",
        strategy=strategy,
        provenance=provenance,
        object_storage=storage,
        config=RAGConfig(
            _env_file=None, rag_config_toml_path="", rag_entity_extraction_enabled=False
        ),
    )

    result = await service.ingest_file(
        ingestion_service.IngestionServiceRequest(
            file_path=source,
            tenant_id="tenant-a",
            collection="docs",
            access_policy_id="policy-a",
        )
    )

    assert result.success
    assert strategy.receipt_seen_before_parse is not None
    receipt = strategy.receipt_seen_before_parse
    assert receipt.status == "received"
    assert receipt.tenant_id == "tenant-a"
    assert receipt.checksum
    assert receipt.version == "1"
    assert receipt.mime_type == "text/markdown"
    assert receipt.source_uri == str(source.resolve())
    assert receipt.access_policy_id == "policy-a"
    assert receipt.object_ref is not None
    assert receipt.metadata["parser_status"] == "pending"
    assert await storage.get_object(receipt.object_ref) == b"receipt before parse"


@pytest.mark.asyncio
async def test_duplicate_checksum_reuses_or_versions_document(tmp_path: Path) -> None:
    first_source = tmp_path / "first.md"
    duplicate_source = tmp_path / "duplicate.md"
    first_source.write_text("same content", encoding="utf-8")
    duplicate_source.write_text("same content", encoding="utf-8")
    provenance = ProvenanceRepository()
    storage = LocalFileObjectStorage(tmp_path / "objects")
    strategy = RecordingStrategy(provenance)
    service = ingestion_service.CanonicalIngestionService(
        tenant_id="tenant-a",
        collection="docs",
        strategy=strategy,
        provenance=provenance,
        object_storage=storage,
        config=RAGConfig(
            _env_file=None, rag_config_toml_path="", rag_entity_extraction_enabled=False
        ),
    )

    first = await service.ingest_file(
        ingestion_service.IngestionServiceRequest(
            file_path=first_source, tenant_id="tenant-a", collection="docs"
        )
    )
    duplicate = await service.ingest_file(
        ingestion_service.IngestionServiceRequest(
            file_path=duplicate_source, tenant_id="tenant-a", collection="docs"
        )
    )
    new_version = await service.ingest_file(
        ingestion_service.IngestionServiceRequest(
            file_path=duplicate_source,
            tenant_id="tenant-a",
            collection="docs",
            create_new_version=True,
        )
    )

    assert first.success
    assert duplicate.success
    assert new_version.success
    assert first.receipt is not None
    assert duplicate.receipt is not None
    assert new_version.receipt is not None
    assert duplicate.receipt.document_id == first.receipt.document_id
    assert duplicate.receipt.version == "1"
    assert duplicate.chunk_ids == ["chunk-1"]
    assert duplicate.receipt.source_uri == str(duplicate_source)
    assert new_version.receipt.document_id == first.receipt.document_id
    assert new_version.receipt.version == "2"
    assert await storage.get_object(first.receipt.object_ref or "") == b"same content"
    assert await storage.get_object(new_version.receipt.object_ref or "") == b"same content"
    assert strategy.calls.count(ingestion_service.PARSING_STAGE) == 3


@pytest.mark.asyncio
async def test_receipt_dedupe_is_tenant_scoped(tmp_path: Path) -> None:
    source = tmp_path / "tenant.md"
    source.write_text("tenant scoped", encoding="utf-8")
    provenance = ProvenanceRepository()
    storage = LocalFileObjectStorage(tmp_path / "objects")
    strategy = RecordingStrategy(provenance)
    service = ingestion_service.CanonicalIngestionService(
        strategy=strategy,
        provenance=provenance,
        object_storage=storage,
        config=RAGConfig(
            _env_file=None, rag_config_toml_path="", rag_entity_extraction_enabled=False
        ),
    )

    tenant_a = await service.ingest_file(
        ingestion_service.IngestionServiceRequest(
            file_path=source, tenant_id="tenant-a", collection="docs"
        )
    )
    tenant_b = await service.ingest_file(
        ingestion_service.IngestionServiceRequest(
            file_path=source, tenant_id="tenant-b", collection="docs"
        )
    )

    assert tenant_a.success, tenant_a.error
    assert tenant_b.success, tenant_b.error
    assert tenant_a.receipt is not None
    assert tenant_b.receipt is not None
    assert tenant_a.receipt.checksum == tenant_b.receipt.checksum
    assert tenant_a.receipt.document_id != tenant_b.receipt.document_id
    assert tenant_a.receipt.tenant_id == "tenant-a"
    assert tenant_b.receipt.tenant_id == "tenant-b"


@pytest.mark.asyncio
async def test_evidence_links_use_real_chunk_ids_and_available_spans(tmp_path: Path) -> None:
    source = tmp_path / "spans.md"
    source.write_text("span evidence", encoding="utf-8")
    provenance = ProvenanceRepository()
    strategy = RecordingStrategy(provenance)
    service = ingestion_service.CanonicalIngestionService(
        tenant_id="tenant-a",
        collection="docs",
        strategy=strategy,
        provenance=provenance,
        object_storage=LocalFileObjectStorage(tmp_path / "objects"),
        config=RAGConfig(
            _env_file=None, rag_config_toml_path="", rag_entity_extraction_enabled=False
        ),
    )

    result = await service.ingest_file(
        ingestion_service.IngestionServiceRequest(
            file_path=source,
            tenant_id="tenant-a",
            collection="docs",
        )
    )

    assert result.success
    assert result.receipt is not None
    evidence = await provenance.evidence_for_owner(
        tenant_id="tenant-a",
        owner_type=ArtifactKind.CHUNK,
        owner_id="chunk-1",
    )
    assert len(evidence) == 1
    assert evidence[0].document_id == result.receipt.document_id
    assert evidence[0].chunk_id == "chunk-1"
    assert evidence[0].span_offsets.page_start == 2
    assert evidence[0].span_offsets.char_start == 5
    assert evidence[0].span_offsets.char_end == 19
    assert evidence[0].metadata["span_available"] is True

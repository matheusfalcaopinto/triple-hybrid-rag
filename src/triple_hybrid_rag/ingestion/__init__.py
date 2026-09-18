"""
Triple-Hybrid-RAG Ingestion Module

Provides document ingestion pipeline for the RAG system:
- File type detection and loading
- OCR processing with Qwen3-VL (Gundam Tiling for large images)
- Hierarchical chunking with parent/child relationships
- Multi-modal embedding generation
- Deduplication and database storage
"""

from triple_hybrid_rag.ingestion.ingest import (
    Ingestor,
    IngestResult,
    IngestStats,
)
from triple_hybrid_rag.ingestion.loaders import (
    DocumentLoader,
    FileType,
    LoadedDocument,
    PageContent,
    detect_file_type,
)
from triple_hybrid_rag.ingestion.obsidian import (
    ObsidianParseRequest,
    ObsidianSnapshotFile,
    ObsidianVaultSnapshotManifest,
    parse_obsidian_note,
)
from triple_hybrid_rag.ingestion.obsidian_sync import (
    ObsidianSyncNote,
    ObsidianSyncRequest,
    ObsidianSyncResult,
    ObsidianSyncService,
)
from triple_hybrid_rag.ingestion.ocr import (
    GundamTilingConfig,
    OCRMode,
    OCRProcessor,
    OCRResult,
)

__all__ = [
    # Loader
    "DocumentLoader",
    "LoadedDocument",
    "PageContent",
    "detect_file_type",
    "FileType",
    # OCR
    "OCRProcessor",
    "OCRResult",
    "OCRMode",
    "GundamTilingConfig",
    # Ingestor
    "Ingestor",
    "IngestResult",
    "IngestStats",
    # Obsidian
    "ObsidianParseRequest",
    "ObsidianSnapshotFile",
    "ObsidianVaultSnapshotManifest",
    "ObsidianSyncNote",
    "ObsidianSyncRequest",
    "ObsidianSyncResult",
    "ObsidianSyncService",
    "parse_obsidian_note",
]

"""Processed document durable snapshot restart contract tests."""

from __future__ import annotations

import base64
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from triple_hybrid_rag.ingestion.loaders import FileType, LoadedDocument, PageContent


def _load_service_module() -> ModuleType:
    module_path = Path(__file__).parents[1] / "src/triple_hybrid_rag/ingestion/service.py"
    spec = importlib.util.spec_from_file_location(
        "test_ingestion_snapshot_service_module", module_path
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


service = _load_service_module()
_loaded_document_snapshot = service._loaded_document_snapshot
_loaded_document_from_snapshot = service._loaded_document_from_snapshot
_coerce_loaded_document = service._coerce_loaded_document


def test_processed_document_snapshot_preserves_image_bytes_and_page_metadata() -> None:
    image_data = b"\x89PNG\r\n\x1a\nreal pixels"
    document = LoadedDocument(
        file_path="/tmp/synthetic.png",
        file_type=FileType.IMAGE,
        file_hash="doc-hash",
        pages=[
            PageContent(
                page_number=1,
                text="OCR text",
                has_images=True,
                image_data=image_data,
                tables=["| a |"],
                is_scanned=True,
                metadata={
                    "source_location": "image page 1",
                    "page_number": 1,
                    "ocr_backend": "lighton",
                },
            )
        ],
        metadata={"source_kind": "image"},
    )

    snapshot = _loaded_document_snapshot(document)
    page = snapshot["pages"][0]

    assert snapshot["snapshot_version"] == 2
    assert page["metadata"]["source_location"] == "image page 1"
    assert page["image_data_base64"] == base64.b64encode(image_data).decode("ascii")
    assert page["image_data_bytes"] == len(image_data)

    restored = _loaded_document_from_snapshot(snapshot)

    assert restored.pages[0].image_data == image_data
    assert restored.pages[0].metadata == document.pages[0].metadata
    assert restored.pages[0].tables == ["| a |"]
    assert restored.metadata == {"source_kind": "image"}


def test_processed_document_snapshot_preserves_spreadsheet_source_location_metadata() -> None:
    document = LoadedDocument(
        file_path="/tmp/sheet.xlsx",
        file_type=FileType.XLSX,
        file_hash="doc-hash",
        pages=[
            PageContent(
                page_number=2,
                text="## Sheet: Revenue",
                tables=["| item | total |"],
                metadata={
                    "source_location": "sheet Revenue",
                    "sheet_name": "Revenue",
                    "sheet_index": 2,
                },
            )
        ],
    )

    restored = _loaded_document_from_snapshot(_loaded_document_snapshot(document))

    assert restored.pages[0].metadata["source_location"] == "sheet Revenue"
    assert restored.pages[0].metadata["sheet_name"] == "Revenue"
    assert restored.pages[0].metadata["sheet_index"] == 2


def test_legacy_visual_snapshot_without_image_bytes_fails_closed() -> None:
    snapshot = {
        "file_path": "/tmp/scan.pdf",
        "file_type": "pdf",
        "file_hash": "doc-hash",
        "pages": [
            {
                "page_number": 1,
                "text": "",
                "has_images": True,
                "is_scanned": True,
                "metadata": {"source_location": "page 1"},
            }
        ],
    }

    with pytest.raises(ValueError, match="visual.*lacks image_data_base64"):
        _loaded_document_from_snapshot(snapshot)


def test_corrupt_snapshot_image_hash_fails_closed() -> None:
    snapshot = {
        "file_path": "/tmp/scan.pdf",
        "file_type": "pdf",
        "file_hash": "doc-hash",
        "pages": [
            {
                "page_number": 1,
                "text": "OCR text",
                "has_images": True,
                "is_scanned": True,
                "image_data_base64": base64.b64encode(b"pixels").decode("ascii"),
                "image_data_bytes": 6,
                "image_data_sha256": "0" * 64,
            }
        ],
    }

    with pytest.raises(ValueError, match="image_data_sha256"):
        _loaded_document_from_snapshot(snapshot)


def test_coerce_loaded_document_preserves_page_metadata_from_loader_like_object() -> None:
    class LoaderPage:
        page_number = 3
        text = "page text"
        has_images = False
        image_data = None
        tables = []
        is_scanned = False
        metadata = {"source_location": "page 3", "parser": "native"}

    class LoaderDocument:
        file_path = "/tmp/doc.pdf"
        file_type = FileType.PDF
        file_hash = "hash"
        pages = [LoaderPage()]
        metadata = {"loader": "fake"}
        error = None

    loaded = _coerce_loaded_document(LoaderDocument(), "/fallback.pdf")

    assert loaded.pages[0].metadata == {"source_location": "page 3", "parser": "native"}
    assert loaded.metadata == {"loader": "fake"}

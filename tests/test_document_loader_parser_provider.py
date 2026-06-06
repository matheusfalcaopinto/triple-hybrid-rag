from __future__ import annotations

from collections.abc import Callable
from io import BytesIO
from typing import Protocol, cast

import pytest

from triple_hybrid_rag.contracts import DocumentReceipt, PageArtifact
from triple_hybrid_rag.providers import (
    FACTORY_PARSER,
    build_default_provider_registry,
    create_provider,
)


class _ParserProvider(Protocol):
    async def parse_document(
        self,
        content: bytes,
        *,
        tenant_id: str,
        source_uri: str,
    ) -> tuple[DocumentReceipt, list[PageArtifact]]: ...


def _parser_provider() -> _ParserProvider:
    return cast(
        _ParserProvider,
        create_provider(
            FACTORY_PARSER,
            provider_name="document_loader",
            registry=build_default_provider_registry(),
        ),
    )


async def _parse(content: bytes, source_uri: str) -> tuple[DocumentReceipt, list[PageArtifact]]:
    provider = _parser_provider()
    return await provider.parse_document(content, tenant_id="tenant-a", source_uri=source_uri)


def _docx_bytes(text: str) -> bytes:
    pytest.importorskip("docx")
    from docx import Document

    document = Document()
    _ = document.add_paragraph(text)
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _pdf_bytes() -> bytes:
    pytest.importorskip("pypdf")
    from pypdf import PdfWriter

    writer = PdfWriter()
    _ = writer.add_blank_page(width=72, height=72)
    buffer = BytesIO()
    _ = writer.write(buffer)
    return buffer.getvalue()


def _image_bytes() -> bytes:
    pytest.importorskip("PIL")
    from PIL import Image

    buffer = BytesIO()
    image = Image.new("RGB", (12, 12), color="white")
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.mark.parametrize(
    ("source_uri", "content_factory", "expected_text"),
    [
        ("memory://sample.txt", lambda: b"plain text content", "plain text content"),
        ("memory://sample.md", lambda: b"# Markdown\n\nBody", "# Markdown"),
        ("memory://sample.csv", lambda: b"name,value\nalpha,1\n", "| name | value |"),
        (
            "memory://sample.docx",
            lambda: _docx_bytes("Word document content"),
            "Word document content",
        ),
        ("memory://sample.pdf", _pdf_bytes, ""),
    ],
)
async def test_document_loader_parser_provider_uses_real_loader_paths(
    source_uri: str,
    content_factory: Callable[[], bytes],
    expected_text: str,
) -> None:
    receipt, pages = await _parse(content_factory(), source_uri)

    assert receipt.status == "parsed"
    assert receipt.metadata["parser_status"] == "parsed"
    assert receipt.metadata["file_type"] in {"txt", "csv", "docx", "pdf"}
    assert pages
    if expected_text:
        assert expected_text in pages[0].metadata["text"]
        assert pages[0].metadata["searchable"] is True


async def test_document_loader_parser_provider_marks_image_artifact_non_searchable() -> None:
    receipt, pages = await _parse(_image_bytes(), "memory://scan.png")

    assert receipt.status == "parsed"
    assert receipt.metadata["file_type"] == "image"
    assert len(pages) == 1
    assert pages[0].text_ref is None
    assert pages[0].image_ref is not None
    assert pages[0].metadata["text"] == ""
    assert pages[0].metadata["artifact_state"] == "image_only"
    assert pages[0].metadata["searchable"] is False


async def test_document_loader_parser_provider_returns_structured_parse_error() -> None:
    receipt, pages = await _parse(b"not a real pdf", "memory://broken.pdf")

    assert receipt.status == "parse_error"
    assert receipt.metadata["parser_status"] == "parse_error"
    assert receipt.metadata["error"]
    assert pages == []

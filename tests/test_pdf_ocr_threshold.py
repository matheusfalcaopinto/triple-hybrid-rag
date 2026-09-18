"""Tests for per-page PDF OCR fallback threshold decisions."""

from __future__ import annotations

import importlib.util
import io
import sys
from pathlib import Path
from types import ModuleType
from typing import Protocol, cast

import pytest
from PIL import Image

from triple_hybrid_rag.config import RAGConfig


def _load_loaders_module() -> ModuleType:
    module_path = (
        Path(__file__).parents[1] / "src" / "triple_hybrid_rag" / "ingestion" / "loaders.py"
    )
    spec = importlib.util.spec_from_file_location("test_pdf_threshold_loaders_module", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_loaders_module = _load_loaders_module()
DocumentLoader = vars(_loaders_module)["DocumentLoader"]


class LoadedPageProtocol(Protocol):
    text: str
    has_images: bool
    image_data: bytes | None
    is_scanned: bool


class LoadedDocumentProtocol(Protocol):
    error: str | None
    pages: list[LoadedPageProtocol]


class FakePixmap:
    def __init__(self, payload: bytes) -> None:
        self.payload: bytes = payload

    def tobytes(self, image_format: str) -> bytes:
        assert image_format == "png"
        return self.payload


class FakePDFPage:
    def __init__(self, text: str, page_number: int) -> None:
        self.text: str = text
        self.page_number: int = page_number
        self.render_calls: int = 0
        self.rendered_bytes: bytes | None = None

    def get_text(self) -> str:
        return self.text

    def get_pixmap(self, *, dpi: int) -> FakePixmap:
        assert dpi == 144
        self.render_calls += 1
        output = io.BytesIO()
        Image.new("RGB", (16, 16)).save(output, format="PNG")
        self.rendered_bytes = output.getvalue()
        return FakePixmap(self.rendered_bytes)

    def find_tables(self) -> list[object]:
        return []


class FakePDFDocument:
    def __init__(self, pages: list[FakePDFPage]) -> None:
        self.pages: list[FakePDFPage] = pages
        self.closed: bool = False

    def __len__(self) -> int:
        return len(self.pages)

    def __getitem__(self, index: int) -> FakePDFPage:
        return self.pages[index]

    def close(self) -> None:
        self.closed = True


class FakeFitz(ModuleType):
    def __init__(self, document: FakePDFDocument) -> None:
        super().__init__("fitz")
        self.document: FakePDFDocument = document
        self.opened_paths: list[str] = []

    def open(self, path: str) -> FakePDFDocument:
        self.opened_paths.append(path)
        return self.document


@pytest.fixture
def pdf_path(tmp_path: Path) -> Path:
    path = tmp_path / "sample.pdf"
    _ = path.write_bytes(b"%PDF-1.7 fake test fixture")
    return path


def _load_with_fake_fitz(
    monkeypatch: pytest.MonkeyPatch,
    pdf_path: Path,
    page_texts: list[str],
    *,
    config: RAGConfig | None = None,
) -> tuple[FakePDFDocument, LoadedDocumentProtocol]:
    pages = [FakePDFPage(text, index + 1) for index, text in enumerate(page_texts)]
    fake_document = FakePDFDocument(pages)
    monkeypatch.setitem(sys.modules, "fitz", FakeFitz(fake_document))

    loader = DocumentLoader(pdf_dpi=144, config=config or RAGConfig(_env_file=None))
    return fake_document, cast(LoadedDocumentProtocol, loader.load(pdf_path))


def test_text_heavy_pdf_page_skips_ocr_rendering(
    monkeypatch: pytest.MonkeyPatch, pdf_path: Path
) -> None:
    text = "This page contains enough alphabetic prose to trust native PDF extraction. " * 3

    fake_document, loaded = _load_with_fake_fitz(monkeypatch, pdf_path, [text])

    assert loaded.error is None
    assert len(loaded.pages) == 1
    assert loaded.pages[0].text == text
    assert loaded.pages[0].image_data is None
    assert loaded.pages[0].has_images is False
    assert loaded.pages[0].is_scanned is False
    assert fake_document.pages[0].render_calls == 0
    assert fake_document.closed is True


def test_empty_pdf_page_triggers_ocr_rendering(
    monkeypatch: pytest.MonkeyPatch, pdf_path: Path
) -> None:
    fake_document, loaded = _load_with_fake_fitz(monkeypatch, pdf_path, [""])

    assert loaded.error is None
    assert loaded.pages[0].image_data == fake_document.pages[0].rendered_bytes
    assert loaded.pages[0].has_images is True
    assert loaded.pages[0].is_scanned is True
    assert fake_document.pages[0].render_calls == 1


def test_high_non_alpha_pdf_page_triggers_ocr_rendering(
    monkeypatch: pytest.MonkeyPatch, pdf_path: Path
) -> None:
    garbled_text = "1234567890 !@#$%^&*() []{} -- ++ == ?? aa"

    fake_document, loaded = _load_with_fake_fitz(monkeypatch, pdf_path, [garbled_text])

    assert loaded.error is None
    assert loaded.pages[0].image_data == fake_document.pages[0].rendered_bytes
    assert loaded.pages[0].is_scanned is True
    assert fake_document.pages[0].render_calls == 1


def test_pdf_ocr_thresholds_are_configurable(
    monkeypatch: pytest.MonkeyPatch, pdf_path: Path
) -> None:
    config = RAGConfig(
        _env_file=None,
        rag_ocr_per_page_threshold_char=5,
        rag_ocr_non_alpha_ratio=0.95,
    )

    fake_document, loaded = _load_with_fake_fitz(
        monkeypatch,
        pdf_path,
        ["abcdefghij", "12345abcde"],
        config=config,
    )

    assert loaded.error is None
    assert [page.image_data for page in loaded.pages] == [None, None]
    assert [page.is_scanned for page in loaded.pages] == [False, False]
    assert [page.render_calls for page in fake_document.pages] == [0, 0]


def test_default_pdf_ocr_threshold_config_values() -> None:
    config = RAGConfig(_env_file=None)

    assert config.rag_ocr_per_page_threshold_char == 20
    assert config.rag_ocr_non_alpha_ratio == pytest.approx(0.8)

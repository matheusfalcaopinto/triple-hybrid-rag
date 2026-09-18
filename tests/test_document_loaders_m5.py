"""M5 loader candidate regressions for minimal dashboard formats."""

from __future__ import annotations

import builtins
import hashlib
import importlib.util
import io
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest

from triple_hybrid_rag.config import RAGConfig

CANDIDATE_ROOT = Path(__file__).resolve().parents[1]
LOADER_PATH = CANDIDATE_ROOT / "src" / "triple_hybrid_rag" / "ingestion" / "loaders.py"


def _load_candidate_loaders() -> ModuleType:
    spec = importlib.util.spec_from_file_location("m5_candidate_loaders", LOADER_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


loaders = _load_candidate_loaders()
DocumentLoader = loaders.DocumentLoader
FileType = loaders.FileType


def _config(**overrides: Any) -> Any:
    values: dict[str, Any] = {
        "rag_ocr_per_page_threshold_char": 50,
        "rag_ocr_non_alpha_ratio": 0.8,
        "rag_ingest_max_file_bytes": 25 * 1024 * 1024,
        "rag_ingest_max_pages": 100,
        "rag_ingest_max_image_pixels": 20_000_000,
        "rag_ingest_image_max_edge": 1536,
        "rag_ingest_max_image_bytes": 6 * 1024 * 1024,
        "rag_ingest_excel_max_sheets": 3,
        "rag_ingest_code_max_sections": 200,
        "rag_multimodal_embedding_enabled": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class FakePixmap:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    def tobytes(self, image_format: str) -> bytes:
        assert image_format == "png"
        image_mod = pytest.importorskip("PIL.Image")
        image = image_mod.new("RGB", (4, 3), "white")
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue()


class FakeRect:
    def __init__(self, width: float, height: float) -> None:
        self.width = width
        self.height = height


class FakePDFPage:
    def __init__(
        self,
        text: str,
        page_number: int,
        *,
        images: bool = False,
        drawings: bool = False,
        rect: FakeRect | None = None,
        fail_if_rendered: bool = False,
    ) -> None:
        self.text = text
        self.page_number = page_number
        self.images = images
        self.drawings = drawings
        self.rect = rect
        self.fail_if_rendered = fail_if_rendered
        self.render_calls = 0
        self.last_dpi: int | None = None

    def get_text(self) -> str:
        return self.text

    def get_images(self, *, full: bool = False) -> list[tuple[int]]:
        assert full is True
        return [(self.page_number,)] if self.images else []

    def get_drawings(self) -> list[dict[str, int]]:
        return [{"page": self.page_number}] if self.drawings else []

    def get_pixmap(self, *, dpi: int) -> FakePixmap:
        self.render_calls += 1
        self.last_dpi = dpi
        if self.fail_if_rendered:
            raise AssertionError("renderer should not be called")
        return FakePixmap(f"rendered-page-{self.page_number}-dpi-{dpi}".encode())

    def find_tables(self) -> list[Any]:
        return []


class FakePDFDocument:
    def __init__(self, pages: list[FakePDFPage]) -> None:
        self.pages = pages
        self.closed = False

    def __len__(self) -> int:
        return len(self.pages)

    def __getitem__(self, index: int) -> FakePDFPage:
        return self.pages[index]

    def close(self) -> None:
        self.closed = True


class FakeFitz(ModuleType):
    def __init__(self, document: FakePDFDocument) -> None:
        super().__init__("fitz")
        self.document = document

    def open(self, path: str) -> FakePDFDocument:
        return self.document


def test_legacy_doc_and_xls_require_conversion(tmp_path: Path) -> None:
    for suffix, target in [(".doc", ".docx"), (".xls", ".xlsx")]:
        source = tmp_path / f"legacy{suffix}"
        source.write_bytes(b"legacy-binary")

        loaded = DocumentLoader(config=_config()).load(source)

        assert loaded.file_type == FileType.UNKNOWN
        assert loaded.pages == []
        assert loaded.error is not None
        assert f"Convert legacy {suffix} files to {target}" in loaded.error


def test_mixed_pdf_page_renders_visual_without_replacing_native_text(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = tmp_path / "mixed.pdf"
    source.write_bytes(b"%PDF-1.7 fake")
    text = "This page has reliable extractable prose plus an embedded figure. " * 4
    page = FakePDFPage(text, 1, images=True)
    document = FakePDFDocument([page])
    monkeypatch.setitem(sys.modules, "fitz", FakeFitz(document))

    loaded = DocumentLoader(pdf_dpi=144, config=RAGConfig(_env_file=None)).load(source)

    assert loaded.error is None
    assert loaded.pages[0].text == text
    assert loaded.pages[0].is_scanned is False
    assert loaded.pages[0].has_images is True
    assert loaded.pages[0].image_data is not None
    assert loaded.pages[0].image_data.startswith(b"\x89PNG")
    assert loaded.pages[0].metadata["contains_pdf_images"] is True
    assert loaded.pages[0].metadata["rendered_for_visual_index"] is True
    assert loaded.pages[0].metadata["source_location"] == "page 1"
    assert page.render_calls == 1
    assert document.closed is True


def test_pdf_vector_drawing_renders_visual_page(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = tmp_path / "drawing.pdf"
    source.write_bytes(b"%PDF-1.7 fake")
    text = "This page has enough native text, plus a vector diagram. " * 4
    page = FakePDFPage(text, 1, drawings=True)
    document = FakePDFDocument([page])
    monkeypatch.setitem(sys.modules, "fitz", FakeFitz(document))

    loaded = DocumentLoader(pdf_dpi=120, config=RAGConfig(_env_file=None)).load(source)

    assert loaded.error is None
    assert loaded.pages[0].text == text
    assert loaded.pages[0].metadata["contains_pdf_drawings"] is True
    assert loaded.pages[0].metadata["contains_pdf_images"] is False
    assert loaded.pages[0].image_data is not None
    assert loaded.pages[0].image_data.startswith(b"\x89PNG")
    assert page.render_calls == 1


def test_pdf_fallback_fails_explicitly_when_scanned_page_requires_rendering(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = tmp_path / "scanned.pdf"
    source.write_bytes(b"%PDF fake")

    original_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "fitz":
            raise ImportError("fitz unavailable")
        return original_import(name, *args, **kwargs)

    class FakePypdfPage:
        def extract_text(self) -> str:
            return ""

    class FakePdfReader:
        pages = [FakePypdfPage()]

        def __init__(self, path: str) -> None:
            self.path = path

    fake_pypdf = ModuleType("pypdf")
    fake_pypdf.PdfReader = FakePdfReader
    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setitem(sys.modules, "pypdf", fake_pypdf)

    loaded = DocumentLoader(config=_config(rag_ocr_per_page_threshold_char=10)).load(source)

    assert loaded.pages == []
    assert loaded.error is not None
    assert "PyMuPDF is required to render scanned or visual PDF pages" in loaded.error


def test_empty_csv_and_txt_are_not_fake_success(tmp_path: Path) -> None:
    for suffix in (".csv", ".txt"):
        source = tmp_path / f"empty{suffix}"
        source.write_text("", encoding="utf-8")

        loaded = DocumentLoader(config=_config()).load(source)

        assert loaded.pages == []
        assert loaded.error == "No readable content found in document."


def test_file_size_limit_rejects_before_hashing_large_upload(tmp_path: Path) -> None:
    source = tmp_path / "large.txt"
    source.write_bytes(b"x" * 12)

    loaded = DocumentLoader(config=_config(rag_ingest_max_file_bytes=8)).load(source)

    assert loaded.pages == []
    assert loaded.file_hash == ""
    assert loaded.error == "File is too large for ingestion: 12 bytes exceeds 8 bytes."
    assert loaded.metadata == {"file_size": 12, "max_file_bytes": 8}


def test_txt_metadata_preserves_file_location(tmp_path: Path) -> None:
    source = tmp_path / "note.md"
    source.write_text("# Heading\nbody", encoding="utf-8")

    loaded = DocumentLoader(config=_config()).load(source)

    assert loaded.error is None
    assert loaded.pages[0].page_number == 1
    assert loaded.pages[0].metadata == {"source_location": "file", "char_count": 14}


def test_docx_preserves_table_order_across_sections_and_extract_tables_flag(
    tmp_path: Path,
) -> None:
    docx = pytest.importorskip("docx")
    source = tmp_path / "sections.docx"
    document = docx.Document()
    document.add_heading("Alpha", level=1)
    document.add_paragraph("Alpha body")
    alpha_table = document.add_table(rows=2, cols=2)
    alpha_table.rows[0].cells[0].text = "Key"
    alpha_table.rows[0].cells[1].text = "Value"
    alpha_table.rows[1].cells[0].text = "alpha"
    alpha_table.rows[1].cells[1].text = "1"
    document.add_heading("Beta", level=2)
    document.add_paragraph("Beta body")
    beta_table = document.add_table(rows=2, cols=2)
    beta_table.rows[0].cells[0].text = "Key"
    beta_table.rows[0].cells[1].text = "Value"
    beta_table.rows[1].cells[0].text = "beta"
    beta_table.rows[1].cells[1].text = "2"
    document.save(source)

    loaded = DocumentLoader(config=_config()).load(source)

    assert loaded.error is None
    assert [page.metadata["section_heading"] for page in loaded.pages] == ["Alpha", "Beta"]
    assert "alpha" in loaded.pages[0].text
    assert "beta" not in loaded.pages[0].text
    assert "beta" in loaded.pages[1].text
    assert loaded.metadata["table_count"] == 2

    without_tables = DocumentLoader(extract_tables=False, config=_config()).load(source)
    assert without_tables.error is None
    assert all(not page.tables for page in without_tables.pages)
    assert "alpha" not in without_tables.pages[0].text
    assert without_tables.metadata["table_count"] == 0


def test_xlsx_preserves_sheet_locations_and_declares_truncation(tmp_path: Path) -> None:
    openpyxl = pytest.importorskip("openpyxl")
    source = tmp_path / "book.xlsx"
    workbook = openpyxl.Workbook()
    first = workbook.active
    first.title = "First"
    first.append(["Name", "Value"])
    first.append(["A", 1])
    second = workbook.create_sheet("Second")
    second.append(["Name", "Value"])
    second.append(["B", 2])
    workbook.save(source)

    loaded = DocumentLoader(max_pages=1, config=_config()).load(source)

    assert loaded.error is None
    assert [page.metadata["sheet_name"] for page in loaded.pages] == ["First"]
    assert loaded.pages[0].metadata["source_location"] == "sheet First"
    assert loaded.pages[0].page_number == 1
    assert "## Sheet: First" in loaded.pages[0].text
    assert loaded.metadata == {
        "sheet_count": 2,
        "loaded_sheet_count": 1,
        "max_pages": 1,
        "sheets_truncated": True,
    }


def test_image_decode_rejects_invalid_file_and_preserves_dimensions(tmp_path: Path) -> None:
    image_mod = pytest.importorskip("PIL.Image")
    valid = tmp_path / "image.png"
    image = image_mod.new("RGB", (7, 5), "white")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    valid.write_bytes(buffer.getvalue())

    loaded = DocumentLoader(config=_config()).load(valid)

    assert loaded.error is None
    assert loaded.pages[0].image_data == valid.read_bytes()
    assert loaded.pages[0].metadata["width"] == 7
    assert loaded.pages[0].metadata["height"] == 5
    assert loaded.pages[0].metadata["image_format"] == "PNG"
    assert loaded.pages[0].metadata["normalized"] is False

    invalid = tmp_path / "bad.png"
    invalid.write_bytes(b"not an image")
    bad = DocumentLoader(config=_config()).load(invalid)

    assert bad.pages == []
    assert bad.error == "Unsupported or unreadable image file."


def test_image_limits_reject_bytes_pixels_and_normalize_large_edge(tmp_path: Path) -> None:
    image_mod = pytest.importorskip("PIL.Image")
    source = tmp_path / "wide.png"
    image = image_mod.new("RGB", (12, 4), "white")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    source.write_bytes(buffer.getvalue())

    too_many_bytes = DocumentLoader(
        config=_config(rag_ingest_max_file_bytes=10_000, rag_ingest_max_image_bytes=1)
    ).load(source)
    assert too_many_bytes.pages == []
    assert too_many_bytes.error is not None
    assert "Image payload is too large for ingestion" in too_many_bytes.error

    too_many_pixels = DocumentLoader(config=_config(rag_ingest_max_image_pixels=10)).load(source)
    assert too_many_pixels.pages == []
    assert (
        too_many_pixels.error
        == "Image resolution is too large for ingestion: 48 pixels exceeds 10 pixels."
    )

    normalized = DocumentLoader(config=_config(rag_ingest_image_max_edge=6)).load(source)
    assert normalized.error is None
    assert normalized.pages[0].metadata["normalized"] is True
    assert normalized.pages[0].metadata["width"] == 6
    assert normalized.pages[0].metadata["height"] == 2
    assert normalized.pages[0].metadata["encoded_format"] == "PNG"
    assert cast(bytes, normalized.pages[0].image_data).startswith(b"\x89PNG")


def test_tiff_frames_preserve_page_bounds_and_size(tmp_path: Path) -> None:
    image_mod = pytest.importorskip("PIL.Image")
    source = tmp_path / "stack.tiff"
    frames = [image_mod.new("RGB", (3, 4), "white"), image_mod.new("RGB", (5, 6), "black")]
    frames[0].save(source, save_all=True, append_images=frames[1:], format="TIFF")

    loaded = DocumentLoader(max_pages=1, config=_config()).load(source)

    assert loaded.error is None
    assert len(loaded.pages) == 1
    assert loaded.pages[0].page_number == 1
    assert loaded.pages[0].metadata["frame_count"] == 2
    assert loaded.pages[0].metadata["width"] == 3
    assert loaded.pages[0].metadata["height"] == 4
    assert loaded.pages[0].metadata["encoded_format"] == "PNG"
    assert loaded.pages[0].image_data is not None
    assert loaded.metadata["frame_count"] == 2
    assert loaded.metadata["frames_truncated"] is True


def test_pdf_visual_render_limit_checked_before_pixmap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pdf_path = tmp_path / "huge.pdf"
    pdf_path.write_bytes(b"%PDF fake")
    page = FakePDFPage(
        "caption",
        1,
        images=True,
        rect=FakeRect(width=720, height=720),
        fail_if_rendered=True,
    )
    document = FakePDFDocument([page])
    monkeypatch.setitem(sys.modules, "fitz", FakeFitz(document))

    loaded = DocumentLoader(config=_config(rag_ingest_max_image_pixels=10)).load(pdf_path)

    assert loaded.pages == []
    assert loaded.error is not None
    assert "Image resolution is too large" in loaded.error
    assert page.render_calls == 0
    assert document.closed is True


def test_pdf_visual_render_dpi_is_reduced_to_max_edge(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pdf_path = tmp_path / "wide.pdf"
    pdf_path.write_bytes(b"%PDF fake")
    page = FakePDFPage(
        "caption",
        1,
        images=True,
        rect=FakeRect(width=720, height=360),
    )
    document = FakePDFDocument([page])
    monkeypatch.setitem(sys.modules, "fitz", FakeFitz(document))

    loaded = DocumentLoader(
        config=_config(rag_ingest_image_max_edge=100, rag_ingest_max_image_pixels=20_000)
    ).load(pdf_path)

    assert loaded.error is None
    assert page.last_dpi == 10
    metadata = loaded.pages[0].metadata
    assert metadata["render_dpi"] == 10
    assert metadata["requested_render_dpi"] == 300
    assert metadata["render_width_estimate"] == 100
    assert metadata["render_height_estimate"] == 50
    assert metadata["render_pixel_estimate"] == 5000


def test_image_pixel_limit_checked_before_frame_copy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pil_package = pytest.importorskip("PIL")
    image_path = tmp_path / "too-large.png"
    image_path.write_bytes(b"fake-image")

    class FakeUnidentifiedImageError(Exception):
        pass

    class FakeFrame:
        size = (100, 100)
        copy_called = False

        def copy(self) -> Any:
            self.copy_called = True
            raise AssertionError("copy should not be called")

    class FakeImage:
        format = "PNG"
        n_frames = 1

        def __init__(self) -> None:
            self.frame = FakeFrame()
            self.closed = False

        def close(self) -> None:
            self.closed = True

    fake_image = FakeImage()

    class FakeImageModule:
        @staticmethod
        def open(_buffer: Any) -> FakeImage:
            return fake_image

    class FakeImageSequenceModule:
        @staticmethod
        def Iterator(_image: FakeImage) -> Any:  # noqa: N802 - mirrors PIL API
            return iter([fake_image.frame])

    monkeypatch.setattr(pil_package, "Image", FakeImageModule)
    monkeypatch.setattr(pil_package, "ImageSequence", FakeImageSequenceModule)
    monkeypatch.setattr(pil_package, "UnidentifiedImageError", FakeUnidentifiedImageError)

    loaded = DocumentLoader(config=_config(rag_ingest_max_image_pixels=10)).load(image_path)

    assert loaded.pages == []
    assert loaded.error is not None
    assert "Image resolution is too large" in loaded.error
    assert fake_image.frame.copy_called is False
    assert fake_image.closed is True


def test_pypdf_fallback_rejects_visual_resources_when_fitz_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pdf_path = tmp_path / "visual.pdf"
    pdf_path.write_bytes(b"%PDF fake")

    original_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "fitz":
            raise ImportError("fitz unavailable")
        return original_import(name, *args, **kwargs)

    class VisualPypdfPage:
        images = [object()]

        def extract_text(self) -> str:
            return "text with visual page and enough native prose for fallback. " * 3

    class FakePdfReader:
        pages = [VisualPypdfPage()]

        def __init__(self, path: str) -> None:
            self.path = path

    fake_pypdf = ModuleType("pypdf")
    fake_pypdf.PdfReader = FakePdfReader
    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setitem(sys.modules, "pypdf", fake_pypdf)

    loaded = DocumentLoader(config=_config()).load(pdf_path)

    assert loaded.pages == []
    assert loaded.error is not None
    assert "PyMuPDF is required to render visual PDF pages" in loaded.error


def test_pypdf_fallback_rejects_multimodal_text_only_when_fitz_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pdf_path = tmp_path / "text-only.pdf"
    pdf_path.write_bytes(b"%PDF fake")

    original_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "fitz":
            raise ImportError("fitz unavailable")
        return original_import(name, *args, **kwargs)

    class TextOnlyPypdfPage:
        images: list[object] = []

        def extract_text(self) -> str:
            return "plain text without visual resources and enough native prose. " * 3

    class FakePdfReader:
        pages = [TextOnlyPypdfPage()]

        def __init__(self, path: str) -> None:
            self.path = path

    fake_pypdf = ModuleType("pypdf")
    fake_pypdf.PdfReader = FakePdfReader
    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setitem(sys.modules, "pypdf", fake_pypdf)

    loaded = DocumentLoader(config=_config(rag_multimodal_embedding_enabled=True)).load(pdf_path)

    assert loaded.pages == []
    assert loaded.error is not None
    assert "pypdf fallback is text-only" in loaded.error


@pytest.mark.parametrize(
    "suffix, image_format", [("tiff", "TIFF"), ("tif", "TIFF"), ("bmp", "BMP")]
)
def test_original_image_can_exceed_normalized_artifact_byte_limit(tmp_path, suffix, image_format):
    image_mod = pytest.importorskip("PIL.Image")
    source = tmp_path / f"synthetic.{suffix}"
    image_mod.new("RGB", (200, 100), "red").save(source, format=image_format)
    original = source.read_bytes()
    assert len(original) > 1024
    loaded = DocumentLoader(config=_config(rag_ingest_max_image_bytes=1024)).load(source)
    assert loaded.error is None
    assert len(loaded.pages) == 1
    assert loaded.pages[0].image_data.startswith(b"\x89PNG")
    assert len(loaded.pages[0].image_data) <= 1024
    assert source.read_bytes() == original


def test_webp_is_normalized_to_png_for_local_model_input(tmp_path):
    image_mod = pytest.importorskip("PIL.Image")
    source = tmp_path / "synthetic.webp"
    image_mod.new("RGB", (64, 64), "blue").save(source, format="WEBP")
    original = source.read_bytes()
    loaded = DocumentLoader(config=_config()).load(source)
    assert loaded.error is None
    assert loaded.pages[0].image_data.startswith(b"\x89PNG")
    assert loaded.pages[0].metadata["image_format"] == "WEBP"
    assert loaded.pages[0].metadata["encoded_format"] == "PNG"
    assert source.read_bytes() == original


def test_poorly_compressible_image_uses_bounded_inference_artifact(tmp_path):
    image_mod = pytest.importorskip("PIL.Image")
    source = tmp_path / "noisy.png"
    width = height = 768
    payload = _deterministic_bytes(width * height * 3, seed=b"loader-noise")
    image = image_mod.frombytes("RGB", (width, height), payload)
    image.save(source, format="PNG")
    original = source.read_bytes()
    assert len(original) > 512 * 1024

    loaded = DocumentLoader(config=_config(rag_ingest_max_image_bytes=512 * 1024)).load(source)

    assert loaded.error is None
    assert loaded.pages[0].image_data is not None
    assert len(loaded.pages[0].image_data) <= 512 * 1024
    assert loaded.pages[0].metadata["original_sha256"] == hashlib.sha256(original).hexdigest()
    assert (
        loaded.pages[0].metadata["artifact_sha256"]
        == hashlib.sha256(loaded.pages[0].image_data).hexdigest()
    )
    assert loaded.pages[0].metadata["transform_version"] == "image-artifact-v1"
    assert loaded.pages[0].metadata["normalized"] is True
    assert source.read_bytes() == original


def test_alpha_images_keep_png_transparency_when_bounded(tmp_path):
    image_mod = pytest.importorskip("PIL.Image")
    source = tmp_path / "transparent.png"
    width = height = 320
    payload = bytes((index * 41 + 7) % 256 for index in range(width * height * 4))
    image = image_mod.frombytes("RGBA", (width, height), payload)
    image.save(source, format="PNG")

    loaded = DocumentLoader(config=_config(rag_ingest_max_image_bytes=128 * 1024)).load(source)

    assert loaded.error is None
    assert loaded.pages[0].metadata["encoded_format"] == "PNG"
    assert loaded.pages[0].metadata["byte_count"] <= 128 * 1024
    assert cast(bytes, loaded.pages[0].image_data).startswith(b"\x89PNG")


def _deterministic_bytes(size: int, *, seed: bytes) -> bytes:
    output = bytearray()
    counter = 0
    while len(output) < size:
        output.extend(hashlib.sha256(seed + counter.to_bytes(4, "big")).digest())
        counter += 1
    return bytes(output[:size])

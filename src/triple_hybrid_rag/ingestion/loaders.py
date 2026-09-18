"""
Document Loader Module

Handles file type detection and loading for the minimal local dashboard formats:
- PDF (native text plus page rendering for OCR/visual indexing)
- DOCX (heading-delimited sections)
- TXT/Markdown (raw text)
- CSV/XLSX (tables as Markdown)
- Images (PNG, JPG/JPEG, WebP, TIFF/TIF, BMP for OCR/visual indexing)
"""

from __future__ import annotations

import csv
import hashlib
import io
import logging
import math
import mimetypes
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from triple_hybrid_rag.config import RAGConfig, get_settings
from triple_hybrid_rag.image_artifacts import normalize_image_bytes, normalize_pil_image

logger = logging.getLogger(__name__)

DEFAULT_INGEST_MAX_FILE_BYTES = 25 * 1024 * 1024
DEFAULT_INGEST_MAX_PAGES = 100
DEFAULT_INGEST_MAX_IMAGE_PIXELS = 20_000_000
DEFAULT_INGEST_IMAGE_MAX_EDGE = 1536
DEFAULT_INGEST_MAX_IMAGE_BYTES = 6 * 1024 * 1024


class FileType(Enum):
    """Supported file types for ingestion."""

    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"
    CSV = "csv"
    XLSX = "xlsx"
    IMAGE = "image"
    UNKNOWN = "unknown"


@dataclass
class PageContent:
    """Content from a single page or section of a document."""

    page_number: int
    text: str
    has_images: bool = False
    image_data: bytes | None = None  # Raw image bytes for OCR if needed
    tables: list[str] = field(default_factory=list)  # Markdown tables
    is_scanned: bool = False  # True if page appears to be scanned/image-only
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class LoadedDocument:
    """Result of loading a document."""

    file_path: str
    file_type: FileType
    file_hash: str  # SHA-256 of file content
    pages: list[PageContent]
    metadata: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


LEGACY_CONVERSION_EXTENSIONS = {
    ".doc": "Convert legacy .doc files to .docx before upload.",
    ".xls": "Convert legacy .xls files to .xlsx before upload.",
}


def detect_file_type(file_path: str | Path) -> FileType:
    """
    Detect file type from extension and MIME type.

    Args:
        file_path: Path to the file

    Returns:
        Detected FileType
    """
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext in LEGACY_CONVERSION_EXTENSIONS:
        return FileType.UNKNOWN

    ext_map = {
        ".pdf": FileType.PDF,
        ".docx": FileType.DOCX,
        ".txt": FileType.TXT,
        ".md": FileType.TXT,
        ".csv": FileType.CSV,
        ".xlsx": FileType.XLSX,
        ".png": FileType.IMAGE,
        ".jpg": FileType.IMAGE,
        ".jpeg": FileType.IMAGE,
        ".webp": FileType.IMAGE,
        ".tiff": FileType.IMAGE,
        ".tif": FileType.IMAGE,
        ".bmp": FileType.IMAGE,
    }

    if ext in ext_map:
        return ext_map[ext]

    mime_type, _ = mimetypes.guess_type(str(path))
    if mime_type:
        if "pdf" in mime_type:
            return FileType.PDF
        if "officedocument.wordprocessingml" in mime_type:
            return FileType.DOCX
        if "text" in mime_type:
            return FileType.TXT
        if "csv" in mime_type:
            return FileType.CSV
        if "officedocument.spreadsheetml" in mime_type:
            return FileType.XLSX
        if "image" in mime_type:
            return FileType.IMAGE

    return FileType.UNKNOWN


def _compute_file_hash(file_path: Path) -> str:
    """Compute SHA-256 hash of file content."""
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256_hash.update(chunk)
    return sha256_hash.hexdigest()


def _non_alpha_ratio(text: str) -> float:
    """Return the share of visible characters that are not alphabetic."""
    visible_chars = [char for char in text if not char.isspace()]
    if not visible_chars:
        return 1.0
    non_alpha = sum(1 for char in visible_chars if not char.isalpha())
    return non_alpha / len(visible_chars)


def _pdf_page_has_images(page: Any) -> bool:
    get_images = getattr(page, "get_images", None)
    if get_images is None:
        return False
    try:
        return bool(get_images(full=True))
    except TypeError:
        return bool(get_images())
    except Exception as exc:
        logger.debug("PDF image detection failed: %s", exc)
        return False


def _pdf_page_has_drawings(page: Any) -> bool:
    get_drawings = getattr(page, "get_drawings", None)
    if get_drawings is None:
        return False
    try:
        return bool(get_drawings())
    except Exception as exc:
        logger.debug("PDF drawing detection failed: %s", exc)
        return False


def _object_mapping(value: Any) -> Any:
    getter = getattr(value, "get_object", None)
    if callable(getter):
        try:
            return getter()
        except Exception:
            return value
    return value


def _pypdf_page_has_visual_resources(page: Any) -> bool:
    images = getattr(page, "images", None)
    if images:
        return True

    get_images = getattr(page, "get_images", None)
    if callable(get_images):
        try:
            if get_images():
                return True
        except Exception:
            pass

    drawings = getattr(page, "drawings", None)
    if drawings:
        return True
    get_drawings = getattr(page, "get_drawings", None)
    if callable(get_drawings):
        try:
            if get_drawings():
                return True
        except Exception:
            pass

    resources = None
    page_get = getattr(page, "get", None)
    if callable(page_get):
        try:
            resources = page_get("/Resources")
        except Exception:
            resources = None
    resources = _object_mapping(resources)
    if not isinstance(resources, dict):
        return False
    xobjects = _object_mapping(resources.get("/XObject"))
    if not isinstance(xobjects, dict):
        return False
    for raw_object in xobjects.values():
        obj = _object_mapping(raw_object)
        if not isinstance(obj, dict):
            continue
        subtype = str(obj.get("/Subtype") or "")
        if subtype in {"/Image", "/Form"}:
            return True
    return False


def _positive_float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


class DocumentLoader:
    """
    Load documents from supported dashboard formats.

    Supports PDF, DOCX, TXT/Markdown, CSV/XLSX, and decoded images.
    """

    def __init__(
        self,
        pdf_dpi: int = 300,
        extract_tables: bool = True,
        max_pages: int | None = None,
        config: RAGConfig | None = None,
    ):
        """
        Initialize the document loader.

        Args:
            pdf_dpi: DPI for PDF image rendering (default 300)
            extract_tables: Whether to extract tables as Markdown
            max_pages: Maximum pages to process (None for config/default bound)
            config: Optional RAG settings for OCR fallback thresholds and loader limits
        """
        self.config = config or get_settings()
        self.pdf_dpi = pdf_dpi
        self.extract_tables = extract_tables
        self.max_file_bytes = int(
            getattr(self.config, "rag_ingest_max_file_bytes", DEFAULT_INGEST_MAX_FILE_BYTES)
        )
        self.max_pages = max_pages or int(
            getattr(self.config, "rag_ingest_max_pages", DEFAULT_INGEST_MAX_PAGES)
        )
        self.max_image_pixels = int(
            getattr(self.config, "rag_ingest_max_image_pixels", DEFAULT_INGEST_MAX_IMAGE_PIXELS)
        )
        self.image_max_edge = int(
            getattr(self.config, "rag_ingest_image_max_edge", DEFAULT_INGEST_IMAGE_MAX_EDGE)
        )
        self.max_image_bytes = int(
            getattr(self.config, "rag_ingest_max_image_bytes", DEFAULT_INGEST_MAX_IMAGE_BYTES)
        )

    def load(self, file_path: str | Path) -> LoadedDocument:
        """
        Load a document from file.

        Args:
            file_path: Path to the document

        Returns:
            LoadedDocument with extracted content
        """
        path = Path(file_path)

        if not path.exists():
            return LoadedDocument(
                file_path=str(path),
                file_type=FileType.UNKNOWN,
                file_hash="",
                pages=[],
                error=f"File not found: {path}",
            )

        file_type = detect_file_type(path)
        file_size = path.stat().st_size
        if file_size > self.max_file_bytes:
            return LoadedDocument(
                file_path=str(path),
                file_type=file_type,
                file_hash="",
                pages=[],
                metadata={"file_size": file_size, "max_file_bytes": self.max_file_bytes},
                error=f"File is too large for ingestion: {file_size} bytes exceeds {self.max_file_bytes} bytes.",
            )
        file_hash = _compute_file_hash(path)

        try:
            if file_type == FileType.PDF:
                return self._finalize_loaded(self._load_pdf(path, file_hash))
            if file_type == FileType.DOCX:
                return self._finalize_loaded(self._load_docx(path, file_hash))
            if file_type == FileType.TXT:
                return self._finalize_loaded(self._load_txt(path, file_hash))
            if file_type == FileType.CSV:
                return self._finalize_loaded(self._load_csv(path, file_hash))
            if file_type == FileType.XLSX:
                return self._finalize_loaded(self._load_xlsx(path, file_hash))
            if file_type == FileType.IMAGE:
                return self._finalize_loaded(self._load_image(path, file_hash))
            return LoadedDocument(
                file_path=str(path),
                file_type=file_type,
                file_hash=file_hash,
                pages=[],
                error=LEGACY_CONVERSION_EXTENSIONS.get(
                    path.suffix.lower(), f"Unsupported file type: {path.suffix}"
                ),
            )
        except Exception as e:
            logger.error("Error loading document %s: %s", path, e)
            return LoadedDocument(
                file_path=str(path),
                file_type=file_type,
                file_hash=file_hash,
                pages=[],
                error=self._format_load_error(path, e),
            )

    @staticmethod
    def _finalize_loaded(document: LoadedDocument) -> LoadedDocument:
        if document.error is None and not document.pages:
            document.error = "No readable content found in document."
        return document

    @staticmethod
    def _format_load_error(path: Path, exc: Exception) -> str:
        if isinstance(exc, ImportError):
            return f"Missing dependency while reading {path.suffix or 'file'}: {exc.name or exc}"
        return str(exc)

    def _ensure_image_pixel_limit(self, width: int, height: int) -> None:
        pixels = width * height
        if pixels > self.max_image_pixels:
            raise ValueError(
                f"Image resolution is too large for ingestion: {pixels} pixels exceeds "
                f"{self.max_image_pixels} pixels."
            )

    def _pdf_render_plan(self, page: Any) -> tuple[int, dict[str, Any]]:
        rect = getattr(page, "rect", None)
        width_points = _positive_float(getattr(rect, "width", None))
        height_points = _positive_float(getattr(rect, "height", None))
        if width_points is None or height_points is None:
            return self.pdf_dpi, {"render_dpi": self.pdf_dpi}

        requested_width = max(1, math.ceil(width_points * self.pdf_dpi / 72))
        requested_height = max(1, math.ceil(height_points * self.pdf_dpi / 72))
        max_requested_edge = max(requested_width, requested_height)
        effective_dpi = self.pdf_dpi
        if max_requested_edge > self.image_max_edge:
            effective_dpi = max(
                1, math.floor(self.image_max_edge * 72 / max(width_points, height_points))
            )

        render_width = max(1, math.ceil(width_points * effective_dpi / 72))
        render_height = max(1, math.ceil(height_points * effective_dpi / 72))
        if max(render_width, render_height) > self.image_max_edge:
            raise ValueError(
                "PDF page render size is too large for ingestion: "
                f"{render_width}x{render_height} pixels exceeds max edge {self.image_max_edge}."
            )
        self._ensure_image_pixel_limit(render_width, render_height)
        return effective_dpi, {
            "render_dpi": effective_dpi,
            "requested_render_dpi": self.pdf_dpi,
            "render_width_estimate": render_width,
            "render_height_estimate": render_height,
            "render_pixel_estimate": render_width * render_height,
        }

    def _load_pdf(self, path: Path, file_hash: str) -> LoadedDocument:
        """Load PDF document with text extraction and image rendering."""
        try:
            import fitz  # PyMuPDF
        except ImportError:
            logger.warning("PyMuPDF not installed, falling back to basic PDF loading")
            return self._load_pdf_basic(path, file_hash)

        pages = []
        doc = fitz.open(str(path))
        total_pages = len(doc)
        pages_truncated = total_pages > self.max_pages

        try:
            num_pages = min(total_pages, self.max_pages)

            for page_num in range(num_pages):
                page = doc[page_num]
                text = page.get_text()

                stripped_text = text.strip()
                non_alpha_ratio = _non_alpha_ratio(stripped_text)
                is_scanned = (
                    len(stripped_text) < self.config.rag_ocr_per_page_threshold_char
                    or non_alpha_ratio >= self.config.rag_ocr_non_alpha_ratio
                )

                tables = []
                if self.extract_tables:
                    try:
                        table_finder = page.find_tables()
                        for table in table_finder:
                            md_table = self._table_to_markdown(table.extract())
                            if md_table:
                                tables.append(md_table)
                    except Exception as e:
                        logger.debug("Table extraction failed for page %s: %s", page_num, e)

                contains_pdf_images = _pdf_page_has_images(page)
                contains_pdf_drawings = _pdf_page_has_drawings(page)

                image_data = None
                image_metadata: dict[str, Any] = {}
                rendered_for_visual_index = (
                    is_scanned or contains_pdf_images or contains_pdf_drawings
                )
                if rendered_for_visual_index:
                    render_dpi, render_metadata = self._pdf_render_plan(page)
                    pixmap = page.get_pixmap(dpi=render_dpi)
                    image_data, image_metadata = self._normalize_image_bytes(
                        pixmap.tobytes("png"), source_format="PNG"
                    )
                    image_metadata = {**render_metadata, **image_metadata}

                pages.append(
                    PageContent(
                        page_number=page_num + 1,
                        text=text,
                        has_images=contains_pdf_images
                        or contains_pdf_drawings
                        or image_data is not None,
                        image_data=image_data,
                        tables=tables,
                        is_scanned=is_scanned,
                        metadata={
                            "source_location": f"page {page_num + 1}",
                            "page_number": page_num + 1,
                            "text_char_count": len(text),
                            "contains_pdf_images": contains_pdf_images,
                            "contains_pdf_drawings": contains_pdf_drawings,
                            "rendered_for_visual_index": rendered_for_visual_index,
                            **image_metadata,
                        },
                    )
                )
        finally:
            doc.close()

        return LoadedDocument(
            file_path=str(path),
            file_type=FileType.PDF,
            file_hash=file_hash,
            pages=pages,
            metadata={
                "page_count": len(pages),
                "source_page_count": total_pages,
                "max_pages": self.max_pages,
                "pages_truncated": pages_truncated,
            },
        )

    def _load_pdf_basic(self, path: Path, file_hash: str) -> LoadedDocument:
        """Basic text-only PDF loading without PyMuPDF."""
        try:
            from pypdf import PdfReader
        except ImportError:
            return LoadedDocument(
                file_path=str(path),
                file_type=FileType.PDF,
                file_hash=file_hash,
                pages=[],
                error="Missing dependency for PDF ingestion: install pymupdf or pypdf",
            )

        reader = PdfReader(str(path))
        total_pages = len(reader.pages)
        pages_truncated = total_pages > self.max_pages
        pages = []

        if bool(getattr(self.config, "rag_multimodal_embedding_enabled", False)):
            return LoadedDocument(
                file_path=str(path),
                file_type=FileType.PDF,
                file_hash=file_hash,
                pages=[],
                error=(
                    "PyMuPDF is required to validate and render PDF visual content when "
                    "multimodal ingestion is enabled; pypdf fallback is text-only."
                ),
            )

        for i in range(min(total_pages, self.max_pages)):
            page = reader.pages[i]
            text = page.extract_text() or ""
            if _pypdf_page_has_visual_resources(page):
                return LoadedDocument(
                    file_path=str(path),
                    file_type=FileType.PDF,
                    file_hash=file_hash,
                    pages=[],
                    error=(
                        "PyMuPDF is required to render visual PDF pages for OCR/visual "
                        "ingestion; pypdf fallback is text-only."
                    ),
                )
            is_scanned = len(text.strip()) < self.config.rag_ocr_per_page_threshold_char
            if is_scanned:
                return LoadedDocument(
                    file_path=str(path),
                    file_type=FileType.PDF,
                    file_hash=file_hash,
                    pages=[],
                    error=(
                        "PyMuPDF is required to render scanned or visual PDF pages for OCR/visual "
                        "ingestion; pypdf fallback is text-only."
                    ),
                )
            pages.append(
                PageContent(
                    page_number=i + 1,
                    text=text,
                    is_scanned=False,
                    metadata={"source_location": f"page {i + 1}", "page_number": i + 1},
                )
            )

        return LoadedDocument(
            file_path=str(path),
            file_type=FileType.PDF,
            file_hash=file_hash,
            pages=pages,
            metadata={
                "page_count": len(pages),
                "source_page_count": total_pages,
                "max_pages": self.max_pages,
                "pages_truncated": pages_truncated,
                "visual_rendering": "unavailable_pypdf_text_only",
            },
        )

    def _load_docx(self, path: Path, file_hash: str) -> LoadedDocument:
        """Load DOCX document, preserving body paragraph/table order."""
        try:
            from docx import Document as DocxDocument
            from docx.table import Table
            from docx.text.paragraph import Paragraph
        except ImportError:
            return LoadedDocument(
                file_path=str(path),
                file_type=FileType.DOCX,
                file_hash=file_hash,
                pages=[],
                error="Missing dependency for DOCX ingestion: python-docx",
            )

        doc = DocxDocument(str(path))
        pages: list[PageContent] = []
        section_parts: list[str] = []
        section_tables: list[str] = []
        section_heading: str | None = None
        section_index = 0
        paragraph_count = 0
        table_count = 0

        def flush_section() -> None:
            nonlocal section_parts, section_tables, section_heading, section_index
            if not section_parts and not section_tables:
                return
            section_index += 1
            pages.append(
                PageContent(
                    page_number=section_index,
                    text="\n\n".join(section_parts),
                    tables=list(section_tables),
                    metadata={
                        "source_location": f"section {section_index}",
                        "section_index": section_index,
                        "section_heading": section_heading,
                    },
                )
            )
            section_parts = []
            section_tables = []
            section_heading = None

        for child in doc.element.body.iterchildren():
            tag = child.tag.rsplit("}", 1)[-1]
            if tag == "p":
                para = Paragraph(child, doc)
                text = para.text.strip()
                if not text:
                    continue
                paragraph_count += 1
                style_name = para.style.name if para.style else ""
                if style_name.startswith("Heading"):
                    flush_section()
                    level = style_name.replace("Heading ", "")
                    try:
                        level_num = int(level)
                        heading_text = f"{'#' * level_num} {text}"
                    except ValueError:
                        heading_text = f"# {text}"
                    section_heading = text
                    section_parts.append(heading_text)
                else:
                    section_parts.append(text)
            elif tag == "tbl" and self.extract_tables:
                table = Table(child, doc)
                table_data = []
                for row in table.rows:
                    row_data = [cell.text.strip() for cell in row.cells]
                    table_data.append(row_data)
                if table_data:
                    table_count += 1
                    md_table = self._table_to_markdown(table_data)
                    section_tables.append(md_table)
                    section_parts.append(md_table)

        flush_section()

        return LoadedDocument(
            file_path=str(path),
            file_type=FileType.DOCX,
            file_hash=file_hash,
            pages=pages,
            metadata={
                "paragraph_count": paragraph_count,
                "table_count": table_count,
                "section_count": len(pages),
            },
        )

    def _load_txt(self, path: Path, file_hash: str) -> LoadedDocument:
        """Load plain text file."""
        text = path.read_text(encoding="utf-8", errors="replace")
        pages = []
        if text.strip():
            pages.append(
                PageContent(
                    page_number=1,
                    text=text,
                    metadata={"source_location": "file", "char_count": len(text)},
                )
            )

        return LoadedDocument(
            file_path=str(path),
            file_type=FileType.TXT,
            file_hash=file_hash,
            pages=pages,
            metadata={"char_count": len(text)},
        )

    def _load_csv(self, path: Path, file_hash: str) -> LoadedDocument:
        """Load CSV file as Markdown table."""
        rows = []
        with open(path, newline="", encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f)
            for row in reader:
                rows.append(row)

        md_table = self._rows_to_markdown(rows) if rows else ""

        pages = []
        if md_table:
            pages.append(
                PageContent(
                    page_number=1,
                    text=md_table,
                    tables=[md_table],
                    metadata={
                        "source_location": "rows 1+",
                        "table_index": 1,
                        "row_count": len(rows),
                    },
                )
            )

        return LoadedDocument(
            file_path=str(path),
            file_type=FileType.CSV,
            file_hash=file_hash,
            pages=pages,
            metadata={"row_count": len(rows)},
        )

    def _load_xlsx(self, path: Path, file_hash: str) -> LoadedDocument:
        """Load Excel file as Markdown tables (one per sheet)."""
        try:
            import openpyxl
        except ImportError:
            return LoadedDocument(
                file_path=str(path),
                file_type=FileType.XLSX,
                file_hash=file_hash,
                pages=[],
                error="Missing dependency for XLSX ingestion: openpyxl",
            )

        wb = openpyxl.load_workbook(str(path), data_only=True)
        pages = []
        source_sheet_count = len(wb.sheetnames)
        sheets_truncated = source_sheet_count > self.max_pages

        for sheet_idx, sheet_name in enumerate(wb.sheetnames[: self.max_pages]):
            sheet = wb[sheet_name]
            rows = []

            for row in sheet.iter_rows(values_only=True):
                cells = [str(cell) if cell is not None else "" for cell in row]
                if any(cells):
                    rows.append(cells)

            if rows:
                md_table = self._rows_to_markdown(rows)
                text = f"## Sheet: {sheet_name}\n\n{md_table}"

                pages.append(
                    PageContent(
                        page_number=sheet_idx + 1,
                        text=text,
                        tables=[md_table],
                        metadata={
                            "source_location": f"sheet {sheet_name}",
                            "sheet_name": sheet_name,
                            "sheet_index": sheet_idx + 1,
                            "row_count": len(rows),
                        },
                    )
                )

        return LoadedDocument(
            file_path=str(path),
            file_type=FileType.XLSX,
            file_hash=file_hash,
            pages=pages,
            metadata={
                "sheet_count": source_sheet_count,
                "loaded_sheet_count": len(pages),
                "max_pages": self.max_pages,
                "sheets_truncated": sheets_truncated,
            },
        )

    def _load_image(self, path: Path, file_hash: str) -> LoadedDocument:
        """Load and validate image files for OCR/visual embedding."""
        image_data = path.read_bytes()
        if not image_data:
            return LoadedDocument(
                file_path=str(path),
                file_type=FileType.IMAGE,
                file_hash=file_hash,
                pages=[],
                error="Image file is empty.",
            )
        try:
            from PIL import Image, ImageSequence, UnidentifiedImageError
        except ImportError:
            return LoadedDocument(
                file_path=str(path),
                file_type=FileType.IMAGE,
                file_hash=file_hash,
                pages=[],
                error="Missing dependency for image ingestion: Pillow",
            )

        try:
            image = Image.open(io.BytesIO(image_data))
            try:
                image_format = (image.format or path.suffix.lstrip(".") or "image").upper()
                pages: list[PageContent] = []
                frame_count = getattr(image, "n_frames", 1) or 1
                frames_truncated = frame_count > self.max_pages
                for index, frame in enumerate(ImageSequence.Iterator(image)):
                    if index >= self.max_pages:
                        break
                    width, height = frame.size
                    self._ensure_image_pixel_limit(int(width), int(height))
                    frame_copy = frame.copy()
                    page_bytes, image_metadata = self._normalize_pil_image(
                        frame_copy,
                        source_format=image_format,
                        prefer_original=image_data if frame_count == 1 else None,
                    )
                    pages.append(
                        PageContent(
                            page_number=index + 1,
                            text="",
                            has_images=True,
                            image_data=page_bytes,
                            is_scanned=True,
                            metadata={
                                "source_location": f"image page {index + 1}",
                                "frame_index": index,
                                "frame_count": frame_count,
                                **image_metadata,
                            },
                        )
                    )
            finally:
                image.close()
        except UnidentifiedImageError:
            return LoadedDocument(
                file_path=str(path),
                file_type=FileType.IMAGE,
                file_hash=file_hash,
                pages=[],
                error="Unsupported or unreadable image file.",
            )

        return LoadedDocument(
            file_path=str(path),
            file_type=FileType.IMAGE,
            file_hash=file_hash,
            pages=pages,
            metadata={
                "image_size": len(image_data),
                "image_format": image_format,
                "frame_count": frame_count,
                "max_pages": self.max_pages,
                "frames_truncated": frames_truncated,
            },
        )

    def _normalize_image_bytes(
        self, image_data: bytes, *, source_format: str
    ) -> tuple[bytes, dict[str, Any]]:
        artifact = normalize_image_bytes(
            image_data,
            source_format=source_format,
            max_pixels=self.max_image_pixels,
            max_edge=self.image_max_edge,
            max_bytes=self.max_image_bytes,
        )
        return artifact.data, {
            **artifact.metadata(),
            "max_image_pixels": self.max_image_pixels,
            "image_max_edge": self.image_max_edge,
            "max_image_bytes": self.max_image_bytes,
        }

    def _normalize_pil_image(
        self,
        image: Any,
        *,
        source_format: str,
        prefer_original: bytes | None = None,
    ) -> tuple[bytes, dict[str, Any]]:
        artifact = normalize_pil_image(
            image,
            source_format=source_format,
            max_pixels=self.max_image_pixels,
            max_edge=self.image_max_edge,
            max_bytes=self.max_image_bytes,
            prefer_original=prefer_original,
        )
        return artifact.data, {
            **artifact.metadata(),
            "max_image_pixels": self.max_image_pixels,
            "image_max_edge": self.image_max_edge,
            "max_image_bytes": self.max_image_bytes,
        }

    def _table_to_markdown(self, table_data: list[list[Any]]) -> str:
        """Convert extracted table data to Markdown format."""
        if not table_data:
            return ""

        rows = []
        for row in table_data:
            cells = [str(cell).strip() if cell else "" for cell in row]
            rows.append(cells)

        return self._rows_to_markdown(rows)

    def _rows_to_markdown(self, rows: list[list[str]]) -> str:
        """Convert list of rows to Markdown table."""
        if not rows:
            return ""

        num_cols = max(len(row) for row in rows)
        normalized = []
        for row in rows:
            row_copy = list(row)
            while len(row_copy) < num_cols:
                row_copy.append("")
            normalized.append(row_copy)

        lines = []
        if normalized:
            header = "| " + " | ".join(normalized[0]) + " |"
            separator = "| " + " | ".join(["---"] * num_cols) + " |"
            lines.append(header)
            lines.append(separator)

        for row in normalized[1:]:
            line = "| " + " | ".join(row) + " |"
            lines.append(line)

        return "\n".join(lines)

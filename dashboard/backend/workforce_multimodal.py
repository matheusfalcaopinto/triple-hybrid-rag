"""Tenant-scoped multimodal workforce tool handlers.

The handlers in this module do not accept filesystem paths or URLs from the
agent. They resolve an already-ingested document inside the configured tenant
and collection, load bytes from the repository object inventory, and then call
an explicitly supplied visual or OCR provider.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import mimetypes
import subprocess
import tempfile
import uuid
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Protocol, cast

from triple_hybrid_rag.contracts import PageArtifact
from triple_hybrid_rag.object_storage import LocalFileObjectStorage

MAX_QUESTION_CHARS = 500
MAX_COLLECTION_CHARS = 128
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_PDF_BYTES = 25 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
MAX_RENDER_PIXELS = 20_000_000
DEFAULT_RENDER_DPI = 144

IMAGE_DESCRIBE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "document_id": {"type": "string", "minLength": 1, "maxLength": 80},
        "question": {"type": "string", "maxLength": MAX_QUESTION_CHARS},
        "page": {"type": ["integer", "null"], "minimum": 1, "maximum": 10000},
        "collection": {"type": "string", "minLength": 1, "maxLength": MAX_COLLECTION_CHARS},
    },
    "required": ["document_id"],
}

PDF_VISUAL_EXTRACT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "document_id": {"type": "string", "minLength": 1, "maxLength": 80},
        "question": {"type": "string", "maxLength": MAX_QUESTION_CHARS},
        "page": {"type": "integer", "minimum": 1, "maximum": 10000},
        "collection": {"type": "string", "minLength": 1, "maxLength": MAX_COLLECTION_CHARS},
    },
    "required": ["document_id", "page"],
}

REACT_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {"input": {"type": "string", "minLength": 2, "maxLength": 4096}},
    "required": ["input"],
}


class ObjectStorageLike(Protocol):
    async def get_object(self, ref: str) -> bytes:
        """Return source bytes for a repository-owned object ref."""


class OCRProviderLike(Protocol):
    async def ocr_image(
        self, image: bytes, *, tenant_id: str, document_id: str = "document"
    ) -> PageArtifact:
        """Extract page-level text from image bytes."""


class VisualProviderLike(Protocol):
    async def describe_image(
        self,
        image: bytes,
        *,
        question: str,
        tenant_id: str,
        document_id: str,
        page: int | None = None,
        mime_type: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> VisualDescription | Mapping[str, Any]:
        """Describe image content using an explicitly configured vision-capable provider."""


@dataclass(frozen=True)
class VisualDescription:
    text: str
    provider: str
    model: str | None = None
    confidence: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DocumentAsset:
    document_id: str
    tenant_id: str
    collection: str
    file_name: str
    mime_type: str | None = None
    object_ref: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ImageAsset:
    content: bytes
    source: str
    page: int | None = None
    mime_type: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


class WorkforceMultimodalError(RuntimeError):
    """Raised when a multimodal tool cannot complete safely."""


class WorkforceMultimodalTools:
    """Bounded handlers for multimodal workforce tools."""

    def __init__(
        self,
        *,
        pool: Any,
        tenant_id: str,
        collection: str = "general",
        visual_provider: VisualProviderLike | None = None,
        ocr_provider: OCRProviderLike | None = None,
        object_storage: ObjectStorageLike | None = None,
        object_storage_root: str | None = None,
        enabled: bool = True,
    ) -> None:
        self.pool = pool
        self.tenant_id = _non_empty("tenant_id", tenant_id)
        self.collection = _bounded_collection(collection)
        self.visual_provider = visual_provider
        self.ocr_provider = ocr_provider
        self.object_storage = object_storage
        self.object_storage_root = object_storage_root
        self.enabled = enabled

    async def image_describe(
        self,
        document_id: str,
        question: str = "",
        page: int | None = None,
        collection: str | None = None,
    ) -> dict[str, Any]:
        """Describe an ingested image or image-bearing chunk."""

        self._require_enabled()
        self._require_authorized_collection(collection)
        request = _normalize_request(
            document_id=document_id,
            question=question,
            page=page,
            collection=collection or self.collection,
            page_required=False,
        )
        document = await self._resolve_document(
            document_id=cast(str, request["document_id"]),
            collection=cast(str, request["collection"]),
        )
        image = await self._load_image_asset(document, page=cast(int | None, request["page"]))
        description = await self._describe_image(
            image, document=document, question=cast(str, request["question"])
        )
        return _visual_tool_response(
            tool_name="image_describe",
            document=document,
            image=image,
            description=description,
            question=cast(str, request["question"]),
        )

    async def pdf_visual_extract(
        self,
        document_id: str,
        question: str = "",
        page: int = 1,
        collection: str | None = None,
    ) -> dict[str, Any]:
        """Render and OCR one page from an ingested PDF."""

        self._require_enabled()
        self._require_authorized_collection(collection)
        request = _normalize_request(
            document_id=document_id,
            question=question,
            page=page,
            collection=collection or self.collection,
            page_required=True,
        )
        document = await self._resolve_document(
            document_id=cast(str, request["document_id"]),
            collection=cast(str, request["collection"]),
        )
        pdf_bytes = await self._load_document_object(document)
        _require_bytes_limit(pdf_bytes, MAX_PDF_BYTES, "PDF")
        if not _looks_like_pdf(document, pdf_bytes):
            raise WorkforceMultimodalError("document is not an ingested PDF")
        image_bytes = await asyncio.to_thread(
            _render_pdf_page, pdf_bytes, cast(int, request["page"])
        )
        image = ImageAsset(
            content=image_bytes,
            source="pdf_render",
            page=cast(int, request["page"]),
            mime_type="image/png",
            metadata={"render_dpi": DEFAULT_RENDER_DPI},
        )
        artifact = await self._ocr_image(image.content, document_id=document.document_id)
        text = _validated_ocr_text(artifact)
        return _tool_response(
            tool_name="pdf_visual_extract",
            document=document,
            image=image,
            artifact=artifact,
            text=text,
            question=cast(str, request["question"]),
        )

    async def image_describe_react(self, input: str) -> dict[str, Any]:
        """ReAct-compatible JSON-string wrapper for image description."""

        payload = _parse_react_json(input)
        return await self.image_describe(**payload)

    async def pdf_visual_extract_react(self, input: str) -> dict[str, Any]:
        """ReAct-compatible JSON-string wrapper for PDF visual extraction."""

        payload = _parse_react_json(input)
        return await self.pdf_visual_extract(**payload)

    async def _resolve_document(self, *, document_id: str, collection: str) -> DocumentAsset:
        document_uuid = _document_uuid(document_id)
        async with _pool_connection(self.pool) as conn:
            row = await conn.fetchrow(
                """
                SELECT d.id, d.tenant_id, d.file_name, d.mime_type, d.collection, d.metadata,
                       r.object_ref, r.mime_type AS receipt_mime_type, r.metadata AS receipt_metadata
                FROM rag_documents d
                LEFT JOIN rag_document_receipts r
                  ON r.tenant_id = d.tenant_id AND r.document_id = d.id
                WHERE d.id = $1
                  AND d.tenant_id = $2
                  AND (
                    d.collection = $3
                    OR EXISTS (
                      SELECT 1 FROM rag_document_collections dc
                      WHERE dc.tenant_id = d.tenant_id
                        AND dc.document_id = d.id
                        AND dc.collection = $3
                    )
                  )
                """,
                document_uuid,
                self.tenant_id,
                collection,
            )
        if row is None:
            raise WorkforceMultimodalError("document not found for tenant and collection")

        metadata = _mapping(_row_get(row, "metadata"))
        receipt_metadata = _mapping(_row_get(row, "receipt_metadata"))
        object_ref = (
            _string_or_none(_row_get(row, "object_ref"))
            or _string_or_none(receipt_metadata.get("object_ref"))
            or _string_or_none(metadata.get("object_ref"))
        )
        return DocumentAsset(
            document_id=str(_row_get(row, "id")),
            tenant_id=str(_row_get(row, "tenant_id")),
            collection=collection,
            file_name=str(_row_get(row, "file_name") or document_id),
            mime_type=_string_or_none(_row_get(row, "receipt_mime_type"))
            or _string_or_none(_row_get(row, "mime_type"))
            or mimetypes.guess_type(str(_row_get(row, "file_name") or ""))[0],
            object_ref=object_ref,
            metadata={**metadata, "receipt": receipt_metadata},
        )

    async def _load_image_asset(self, document: DocumentAsset, *, page: int | None) -> ImageAsset:
        async with _pool_connection(self.pool) as conn:
            row = await conn.fetchrow(
                """
                SELECT id, page, modality, image_data, metadata
                FROM rag_child_chunks
                WHERE tenant_id = $1
                  AND document_id = $2
                  AND image_data IS NOT NULL
                  AND ($3::integer IS NULL OR page = $3)
                ORDER BY page NULLS LAST, index_in_parent
                LIMIT 1
                """,
                self.tenant_id,
                _document_uuid(document.document_id),
                page,
            )
        if row is not None and _row_get(row, "image_data") is not None:
            content = bytes(_row_get(row, "image_data"))
            _require_bytes_limit(content, MAX_IMAGE_BYTES, "image")
            _assert_image_bytes(content)
            return ImageAsset(
                content=content,
                source="rag_child_chunks.image_data",
                page=_int_or_none(_row_get(row, "page")),
                mime_type="image/png",
                metadata={
                    "chunk_id": str(_row_get(row, "id")),
                    "modality": _row_get(row, "modality"),
                    "chunk_metadata": _mapping(_row_get(row, "metadata")),
                },
            )

        content = await self._load_document_object(document)
        if not _looks_like_image(document, content):
            raise WorkforceMultimodalError("document has no authorized image bytes")
        _require_bytes_limit(content, MAX_IMAGE_BYTES, "image")
        _assert_image_bytes(content)
        return ImageAsset(
            content=content,
            source="rag_document_receipts.object_ref",
            page=page,
            mime_type=document.mime_type,
            metadata={"object_ref": document.object_ref},
        )

    async def _load_document_object(self, document: DocumentAsset) -> bytes:
        if not document.object_ref:
            raise WorkforceMultimodalError("document source object is unavailable")
        storage = self.object_storage or _local_storage_for_ref(
            document.object_ref, root=self.object_storage_root, tenant_id=self.tenant_id
        )
        try:
            return bytes(await storage.get_object(document.object_ref))
        except Exception as exc:
            raise WorkforceMultimodalError(
                f"document source object could not be read: {exc}"
            ) from exc

    async def _describe_image(
        self, image: ImageAsset, *, document: DocumentAsset, question: str
    ) -> VisualDescription:
        provider = self.visual_provider
        if provider is None:
            raise WorkforceMultimodalError(
                "dependency_unavailable: visual description provider is not configured"
            )
        try:
            description = await provider.describe_image(
                image.content,
                question=question,
                tenant_id=self.tenant_id,
                document_id=document.document_id,
                page=image.page,
                mime_type=image.mime_type or document.mime_type,
                metadata={"document": dict(document.metadata), "image": dict(image.metadata)},
            )
        except Exception as exc:
            raise WorkforceMultimodalError(f"visual_provider_failed: {exc}") from exc
        return _validated_visual_description(description)

    async def _ocr_image(self, image: bytes, *, document_id: str) -> PageArtifact:
        provider = self.ocr_provider
        if provider is None:
            raise WorkforceMultimodalError("dependency_unavailable: OCR provider is not configured")
        try:
            artifact = await provider.ocr_image(
                image, tenant_id=self.tenant_id, document_id=document_id
            )
        except Exception as exc:
            raise WorkforceMultimodalError(f"ocr_provider_failed: {exc}") from exc
        if not isinstance(artifact, PageArtifact):
            raise WorkforceMultimodalError("ocr_provider_malformed: expected PageArtifact")
        if artifact.tenant_id != self.tenant_id or artifact.document_id != document_id:
            raise WorkforceMultimodalError("ocr_provider_malformed: artifact scope mismatch")
        return artifact

    def _require_enabled(self) -> None:
        if not self.enabled:
            raise WorkforceMultimodalError(
                "capability_disabled: multimodal workforce tools disabled"
            )

    def _require_authorized_collection(self, collection: str | None) -> None:
        if collection is not None and _bounded_collection(collection) != self.collection:
            raise WorkforceMultimodalError("collection does not match authorized tool scope")


class TesseractOCRProvider:
    """Explicit local OCR provider using Pillow and pytesseract."""

    provider_name = "tesseract"

    async def ocr_image(
        self, image: bytes, *, tenant_id: str, document_id: str = "document"
    ) -> PageArtifact:
        text = await asyncio.to_thread(_tesseract_text, image)
        digest = hashlib.sha256(image).hexdigest()
        image_hash = uuid.uuid5(
            uuid.NAMESPACE_URL, f"thr:tesseract:{tenant_id}:{document_id}:{digest}"
        ).hex[:16]
        return PageArtifact(
            artifact_id=f"tesseract-{image_hash}",
            tenant_id=tenant_id,
            document_id=document_id,
            page_number=1,
            parser="workforce_multimodal",
            ocr_engine=self.provider_name,
            layout_json={"blocks": [{"id": "ocr-text", "text": text}]},
            ocr_confidence=None,
            text_ref=f"ocr://tesseract/{image_hash}",
            metadata={"provider": self.provider_name},
        )


def structured_tool_schemas() -> dict[str, dict[str, Any]]:
    """Return schemas for ToolRegistry.invoke Mapping-based registration."""

    return {
        "image_describe": dict(IMAGE_DESCRIBE_SCHEMA),
        "pdf_visual_extract": dict(PDF_VISUAL_EXTRACT_SCHEMA),
    }


def react_tool_schemas() -> dict[str, dict[str, Any]]:
    """Return JSON-string schemas for AgenticRAG/ReAct registration."""

    return {
        "image_describe": dict(REACT_JSON_SCHEMA),
        "pdf_visual_extract": dict(REACT_JSON_SCHEMA),
    }


def _normalize_request(
    *,
    document_id: str,
    question: str,
    page: int | None,
    collection: str,
    page_required: bool,
) -> dict[str, str | int | None]:
    normalized_document_id = str(document_id).strip()
    _document_uuid(normalized_document_id)
    normalized_question = str(question or "").strip()
    if len(normalized_question) > MAX_QUESTION_CHARS:
        raise WorkforceMultimodalError("question exceeds maximum length")
    normalized_page = 1 if page_required and page is None else page
    if normalized_page is not None and (
        not isinstance(normalized_page, int) or normalized_page < 1
    ):
        raise WorkforceMultimodalError("page must be a positive integer")
    return {
        "document_id": normalized_document_id,
        "question": normalized_question,
        "page": normalized_page,
        "collection": _bounded_collection(collection),
    }


def _bounded_collection(value: str) -> str:
    normalized = _non_empty("collection", value).strip()
    if len(normalized) > MAX_COLLECTION_CHARS:
        raise WorkforceMultimodalError("collection exceeds maximum length")
    return normalized


def _non_empty(name: str, value: str) -> str:
    normalized = str(value or "").strip()
    if not normalized:
        raise WorkforceMultimodalError(f"{name} must be non-empty")
    return normalized


def _document_uuid(value: str) -> uuid.UUID:
    try:
        return uuid.UUID(str(value))
    except ValueError as exc:
        raise WorkforceMultimodalError("document_id must be a UUID") from exc


def _parse_react_json(input_text: str) -> dict[str, Any]:
    try:
        payload = json.loads(input_text)
    except json.JSONDecodeError as exc:
        raise WorkforceMultimodalError("ReAct input must be a JSON object string") from exc
    if not isinstance(payload, dict):
        raise WorkforceMultimodalError("ReAct input must be a JSON object string")
    return payload


def _visual_tool_response(
    *,
    tool_name: str,
    document: DocumentAsset,
    image: ImageAsset,
    description: VisualDescription,
    question: str,
) -> dict[str, Any]:
    return {
        "tool": tool_name,
        "tenant_id": document.tenant_id,
        "collection": document.collection,
        "document_id": document.document_id,
        "file_name": document.file_name,
        "page": image.page,
        "source": image.source,
        "question": question,
        "description": description.text,
        "text": description.text,
        "visual_provider": description.provider,
        "visual_model": description.model,
        "confidence": description.confidence,
        "metadata": {
            "mime_type": image.mime_type or document.mime_type,
            "image": dict(image.metadata),
            "description": dict(description.metadata),
        },
    }


def _validated_visual_description(
    value: VisualDescription | Mapping[str, Any],
) -> VisualDescription:
    if isinstance(value, VisualDescription):
        description = value
    elif isinstance(value, Mapping):
        text = _string_or_none(value.get("text") or value.get("description"))
        provider = _string_or_none(value.get("provider") or value.get("visual_provider"))
        if text is None or provider is None:
            raise WorkforceMultimodalError("visual_provider_malformed: expected text and provider")
        confidence_value = value.get("confidence")
        confidence = (
            float(confidence_value)
            if isinstance(confidence_value, int | float) and not isinstance(confidence_value, bool)
            else None
        )
        description = VisualDescription(
            text=text,
            provider=provider,
            model=_string_or_none(value.get("model") or value.get("visual_model")),
            confidence=confidence,
            metadata=_mapping(value.get("metadata")),
        )
    else:
        raise WorkforceMultimodalError("visual_provider_malformed: expected visual description")
    if not description.text.strip():
        raise WorkforceMultimodalError("visual_provider_malformed: missing description text")
    if not description.provider.strip():
        raise WorkforceMultimodalError("visual_provider_malformed: missing provider")
    if description.provider.strip().lower() in {"ocr", "tesseract", "local_vrag_ocr"}:
        raise WorkforceMultimodalError(
            "visual_provider_malformed: OCR output is not a visual description"
        )
    if description.confidence is not None and not 0.0 <= description.confidence <= 1.0:
        raise WorkforceMultimodalError("visual_provider_malformed: confidence outside [0, 1]")
    return VisualDescription(
        text=description.text.strip(),
        provider=description.provider.strip(),
        model=description.model.strip() if description.model else None,
        confidence=description.confidence,
        metadata=dict(description.metadata),
    )


def _tool_response(
    *,
    tool_name: str,
    document: DocumentAsset,
    image: ImageAsset,
    artifact: PageArtifact,
    text: str,
    question: str,
) -> dict[str, Any]:
    return {
        "tool": tool_name,
        "tenant_id": document.tenant_id,
        "collection": document.collection,
        "document_id": document.document_id,
        "file_name": document.file_name,
        "page": image.page or artifact.page_number,
        "source": image.source,
        "question": question,
        "text": text,
        "ocr_engine": artifact.ocr_engine,
        "ocr_confidence": artifact.ocr_confidence,
        "artifact_id": artifact.artifact_id,
        "metadata": {
            "mime_type": image.mime_type or document.mime_type,
            "image": dict(image.metadata),
            "artifact": dict(artifact.metadata),
        },
    }


def _validated_ocr_text(artifact: PageArtifact) -> str:
    text = _text_from_layout(artifact.layout_json)
    if not text:
        raise WorkforceMultimodalError("ocr_provider_malformed: missing OCR text")
    return text


def _text_from_layout(layout_json: Mapping[str, Any]) -> str:
    blocks = layout_json.get("blocks")
    if not isinstance(blocks, list):
        return ""
    parts = []
    for block in blocks:
        if isinstance(block, Mapping):
            text = block.get("text")
            if isinstance(text, str) and text.strip():
                parts.append(text.strip())
    return "\n".join(parts).strip()


def _require_bytes_limit(content: bytes, limit: int, label: str) -> None:
    if len(content) > limit:
        raise WorkforceMultimodalError(f"{label} byte size exceeds safe limit")


def _looks_like_image(document: DocumentAsset, content: bytes) -> bool:
    mime_type = (document.mime_type or "").lower()
    return mime_type.startswith("image/") or content.startswith(
        (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"GIF87a", b"GIF89a")
    )


def _looks_like_pdf(document: DocumentAsset, content: bytes) -> bool:
    mime_type = (document.mime_type or "").lower()
    return mime_type == "application/pdf" or content.startswith(b"%PDF")


def _assert_image_bytes(content: bytes) -> None:
    try:
        from PIL import Image

        with Image.open(io.BytesIO(content)) as image:
            width, height = image.size
            if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
                raise WorkforceMultimodalError("image pixel count exceeds safe limit")
            image.verify()
    except ModuleNotFoundError as exc:
        raise WorkforceMultimodalError("dependency_unavailable: Pillow is required") from exc
    except WorkforceMultimodalError:
        raise
    except Exception as exc:
        raise WorkforceMultimodalError(f"invalid image bytes: {exc}") from exc


def _render_pdf_page(pdf_bytes: bytes, page: int) -> bytes:
    try:
        import fitz
    except ModuleNotFoundError as exc:
        raise WorkforceMultimodalError("dependency_unavailable: PyMuPDF is required") from exc
    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as document:
            if page > len(document):
                raise WorkforceMultimodalError("page is outside the PDF page range")
            pdf_page = document[page - 1]
            scale = DEFAULT_RENDER_DPI / 72
            estimated_pixels = int(pdf_page.rect.width * scale) * int(pdf_page.rect.height * scale)
            if estimated_pixels <= 0 or estimated_pixels > MAX_RENDER_PIXELS:
                raise WorkforceMultimodalError("PDF render pixel count exceeds safe limit")
            pixmap = pdf_page.get_pixmap(dpi=DEFAULT_RENDER_DPI)
            return cast(bytes, pixmap.tobytes("png"))
    except WorkforceMultimodalError:
        raise
    except Exception as exc:
        raise WorkforceMultimodalError(f"pdf_render_failed: {exc}") from exc


def _tesseract_text(image: bytes) -> str:
    try:
        from PIL import Image
    except ModuleNotFoundError as exc:
        raise WorkforceMultimodalError("dependency_unavailable: Pillow is required") from exc
    try:
        with Image.open(io.BytesIO(image)) as opened:
            text = _tesseract_text_from_pillow(opened)
    except WorkforceMultimodalError:
        raise
    except Exception as exc:
        raise WorkforceMultimodalError(f"tesseract_failed: {exc}") from exc
    if not text:
        raise WorkforceMultimodalError("ocr_provider_malformed: missing OCR text")
    return text


def _tesseract_text_from_pillow(image: Any) -> str:
    try:
        import pytesseract
    except ModuleNotFoundError:
        return _tesseract_text_from_cli(image)
    return str(pytesseract.image_to_string(image)).strip()


def _tesseract_text_from_cli(image: Any) -> str:
    with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
        image.save(tmp.name, format="PNG")
        try:
            completed = subprocess.run(
                ["tesseract", tmp.name, "stdout", "--psm", "6"],
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
        except FileNotFoundError as exc:
            raise WorkforceMultimodalError(
                "dependency_unavailable: tesseract binary is required"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise WorkforceMultimodalError("tesseract_failed: timed out") from exc
    if completed.returncode != 0:
        stderr = completed.stderr.strip() or f"exit status {completed.returncode}"
        raise WorkforceMultimodalError(f"tesseract_failed: {stderr}")
    return completed.stdout.strip()


def _local_storage_for_ref(ref: str, *, root: str | None, tenant_id: str) -> LocalFileObjectStorage:
    if not ref.startswith("object://local/"):
        raise WorkforceMultimodalError("document object storage provider is not configured")
    if not root:
        raise WorkforceMultimodalError("document object storage root is not configured")
    return LocalFileObjectStorage(root, tenant_id=tenant_id)


@asynccontextmanager
async def _pool_connection(pool: Any) -> AsyncIterator[Any]:
    acquire = pool.acquire()
    if hasattr(acquire, "__aenter__"):
        async with acquire as conn:
            yield conn
        return
    conn = await acquire
    try:
        yield conn
    finally:
        release = getattr(pool, "release", None)
        if release is not None:
            maybe_release = release(conn)
            if hasattr(maybe_release, "__await__"):
                await maybe_release


def _row_get(row: Any, key: str) -> Any:
    if isinstance(row, Mapping):
        return row.get(key)
    try:
        return row[key]
    except (KeyError, TypeError, IndexError):
        return getattr(row, key, None)


def _mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    return {}


def _string_or_none(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)


__all__ = [
    "IMAGE_DESCRIBE_SCHEMA",
    "PDF_VISUAL_EXTRACT_SCHEMA",
    "REACT_JSON_SCHEMA",
    "TesseractOCRProvider",
    "VisualDescription",
    "WorkforceMultimodalError",
    "WorkforceMultimodalTools",
    "react_tool_schemas",
    "structured_tool_schemas",
]

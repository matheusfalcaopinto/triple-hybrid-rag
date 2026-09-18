from __future__ import annotations

import io
import json
import sys
import uuid
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from dashboard.backend import workforce_multimodal as multimodal
from dashboard.backend.workforce_multimodal import (
    IMAGE_DESCRIBE_SCHEMA,
    PDF_VISUAL_EXTRACT_SCHEMA,
    REACT_JSON_SCHEMA,
    VisualDescription,
    WorkforceMultimodalError,
    WorkforceMultimodalTools,
)
from triple_hybrid_rag.agents.tool_registry import ToolCategory, ToolRegistry
from triple_hybrid_rag.contracts import PageArtifact
from triple_hybrid_rag.object_storage import LocalFileObjectStorage
from triple_hybrid_rag.tool_validator import ToolArgumentValidationError


def _png_bytes() -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (1, 1), color=(255, 255, 255)).save(buffer, format="PNG")
    return buffer.getvalue()


PNG_BYTES = _png_bytes()
PDF_BYTES = b"%PDF-1.7\n% workforce multimodal fixture\n"


class FakeAcquire:
    def __init__(self, conn: FakeConnection) -> None:
        self.conn = conn

    async def __aenter__(self) -> FakeConnection:
        return self.conn

    async def __aexit__(self, *_args: object) -> None:
        return None


class FakePool:
    def __init__(self, conn: FakeConnection) -> None:
        self.conn = conn
        self.acquire_count = 0

    def acquire(self) -> FakeAcquire:
        self.acquire_count += 1
        return FakeAcquire(self.conn)


class FakeConnection:
    def __init__(
        self,
        *,
        documents: list[dict[str, Any]] | None = None,
        chunks: list[dict[str, Any]] | None = None,
    ) -> None:
        self.documents = documents or []
        self.chunks = chunks or []
        self.queries: list[tuple[str, tuple[Any, ...]]] = []

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        self.queries.append((query, args))
        if "FROM rag_documents" in query:
            document_id, tenant_id, collection = args
            for row in self.documents:
                collections = set(row.get("collections") or [])
                if (
                    str(row["id"]) == str(document_id)
                    and row["tenant_id"] == tenant_id
                    and (row.get("collection") == collection or collection in collections)
                ):
                    return dict(row)
            return None
        if "FROM rag_child_chunks" in query:
            tenant_id, document_id, page = args
            candidates = [
                row
                for row in self.chunks
                if row.get("tenant_id") == tenant_id
                and str(row.get("document_id")) == str(document_id)
                and row.get("image_data") is not None
                and (page is None or row.get("page") == page)
            ]
            candidates.sort(key=lambda row: (row.get("page") is None, row.get("page") or 0))
            return dict(candidates[0]) if candidates else None
        raise AssertionError(f"unexpected query: {query}")


class FakeStorage:
    def __init__(self, objects: Mapping[str, bytes]) -> None:
        self.objects = dict(objects)
        self.calls: list[str] = []

    async def get_object(self, ref: str) -> bytes:
        self.calls.append(ref)
        if ref not in self.objects:
            raise FileNotFoundError(ref)
        return self.objects[ref]


class FakeVisualProvider:
    def __init__(self, *, text: str = "A white one-pixel test image") -> None:
        self.text = text
        self.calls: list[tuple[bytes, str, str, str, int | None, str | None]] = []
        self.override: Any | None = None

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
        del metadata
        self.calls.append((image, question, tenant_id, document_id, page, mime_type))
        if self.override is not None:
            return cast(VisualDescription | Mapping[str, Any], self.override)
        return VisualDescription(
            text=self.text,
            provider="fake-vision",
            model="fake-vision-model",
            confidence=0.82,
            metadata={"fixture": True},
        )


class FakeOCRProvider:
    def __init__(self, *, text: str = "Detected visual text") -> None:
        self.text = text
        self.calls: list[tuple[bytes, str, str]] = []
        self.override: Any | None = None

    async def ocr_image(
        self, image: bytes, *, tenant_id: str, document_id: str = "document"
    ) -> PageArtifact:
        self.calls.append((image, tenant_id, document_id))
        if self.override is not None:
            return cast(PageArtifact, self.override)
        return PageArtifact(
            artifact_id="artifact-1",
            tenant_id=tenant_id,
            document_id=document_id,
            page_number=1,
            parser="fake",
            ocr_engine="fake-ocr",
            layout_json={"blocks": [{"id": "b1", "text": self.text}]},
            ocr_confidence=0.91,
            metadata={"fixture": True},
        )


def _document(
    document_id: uuid.UUID,
    *,
    tenant_id: str = "tenant-a",
    collection: str = "docs",
    mime_type: str = "image/png",
    object_ref: str | None = None,
) -> dict[str, Any]:
    return {
        "id": document_id,
        "tenant_id": tenant_id,
        "file_name": "fixture.png" if mime_type.startswith("image/") else "fixture.pdf",
        "mime_type": mime_type,
        "collection": collection,
        "metadata": {},
        "object_ref": object_ref,
        "receipt_mime_type": mime_type,
        "receipt_metadata": {},
    }


def _chunk(document_id: uuid.UUID, *, tenant_id: str = "tenant-a", page: int = 1) -> dict[str, Any]:
    return {
        "id": uuid.uuid4(),
        "tenant_id": tenant_id,
        "document_id": document_id,
        "page": page,
        "modality": "image",
        "image_data": PNG_BYTES,
        "metadata": {"source": "unit"},
    }


@pytest.mark.asyncio
async def test_image_describe_uses_authorized_ingested_chunk_bytes() -> None:
    document_id = uuid.uuid4()
    conn = FakeConnection(documents=[_document(document_id)], chunks=[_chunk(document_id)])
    pool = FakePool(conn)
    visual = FakeVisualProvider(text="The image shows invoice total 42")
    tools = WorkforceMultimodalTools(
        pool=pool,
        tenant_id="tenant-a",
        collection="docs",
        visual_provider=visual,
        object_storage=FakeStorage({}),
    )

    result = await tools.image_describe(str(document_id), question="What is visible?")

    assert result["tool"] == "image_describe"
    assert result["tenant_id"] == "tenant-a"
    assert result["collection"] == "docs"
    assert result["document_id"] == str(document_id)
    assert result["source"] == "rag_child_chunks.image_data"
    assert result["description"] == "The image shows invoice total 42"
    assert result["text"] == "The image shows invoice total 42"
    assert result["visual_provider"] == "fake-vision"
    assert result["question"] == "What is visible?"
    assert visual.calls == [
        (PNG_BYTES, "What is visible?", "tenant-a", str(document_id), 1, "image/png")
    ]


@pytest.mark.asyncio
async def test_image_describe_rejects_cross_tenant_document_before_provider_call() -> None:
    document_id = uuid.uuid4()
    conn = FakeConnection(documents=[_document(document_id, tenant_id="tenant-a")])
    visual = FakeVisualProvider()
    tools = WorkforceMultimodalTools(
        pool=FakePool(conn), tenant_id="tenant-b", collection="docs", visual_provider=visual
    )

    with pytest.raises(WorkforceMultimodalError, match="document not found"):
        await tools.image_describe(str(document_id))

    assert visual.calls == []


@pytest.mark.asyncio
async def test_image_describe_rejects_unreadable_local_object_ref(tmp_path: Any) -> None:
    document_id = uuid.uuid4()
    conn = FakeConnection(
        documents=[_document(document_id, object_ref="object://local/../../secret.png")]
    )
    tools = WorkforceMultimodalTools(
        pool=FakePool(conn),
        tenant_id="tenant-a",
        collection="docs",
        visual_provider=FakeVisualProvider(),
        object_storage_root=str(tmp_path),
    )

    with pytest.raises(WorkforceMultimodalError, match="document source object could not be read"):
        await tools.image_describe(str(document_id))


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_name", ["image_describe", "pdf_visual_extract"])
@pytest.mark.parametrize("object_tenant", ["tenant-a", "tenant-b"])
async def test_multimodal_local_source_ref_enforces_authorized_tenant(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tool_name: str,
    object_tenant: str,
) -> None:
    is_pdf = tool_name == "pdf_visual_extract"
    content = PDF_BYTES if is_pdf else PNG_BYTES
    ref = await LocalFileObjectStorage(tmp_path).put_object(
        content, tenant_id=object_tenant, name="fixture.pdf" if is_pdf else "fixture.png"
    )
    document_id = uuid.uuid4()
    conn = FakeConnection(
        documents=[
            _document(
                document_id,
                tenant_id="tenant-a",
                mime_type="application/pdf" if is_pdf else "image/png",
                object_ref=ref,
            )
        ]
    )
    visual = FakeVisualProvider()
    ocr = FakeOCRProvider()
    rendered: list[bytes] = []

    def render_pdf(pdf_bytes: bytes, page: int) -> bytes:
        del page
        rendered.append(pdf_bytes)
        return PNG_BYTES

    monkeypatch.setattr(multimodal, "_render_pdf_page", render_pdf)
    tools = WorkforceMultimodalTools(
        pool=FakePool(conn),
        tenant_id="tenant-a",
        collection="docs",
        visual_provider=visual,
        ocr_provider=ocr,
        object_storage_root=str(tmp_path),
    )
    invoke = getattr(tools, tool_name)
    if object_tenant != "tenant-a":
        with pytest.raises(WorkforceMultimodalError, match="object storage tenant mismatch"):
            await invoke(str(document_id))
        assert visual.calls == []
        assert ocr.calls == []
        assert rendered == []
        return

    result = await invoke(str(document_id))
    assert result["tenant_id"] == "tenant-a"
    assert result["document_id"] == str(document_id)
    if is_pdf:
        assert rendered == [PDF_BYTES]
        assert ocr.calls == [(PNG_BYTES, "tenant-a", str(document_id))]
    else:
        assert visual.calls[0][0] == PNG_BYTES
        assert visual.calls[0][2] == "tenant-a"


@pytest.mark.asyncio
async def test_disabled_flag_prevents_reads_and_provider_calls() -> None:
    conn = FakeConnection()
    pool = FakePool(conn)
    visual = FakeVisualProvider()
    tools = WorkforceMultimodalTools(
        pool=pool, tenant_id="tenant-a", collection="docs", visual_provider=visual, enabled=False
    )

    with pytest.raises(WorkforceMultimodalError, match="capability_disabled"):
        await tools.image_describe(str(uuid.uuid4()))

    assert pool.acquire_count == 0
    assert visual.calls == []


@pytest.mark.asyncio
async def test_missing_provider_returns_clear_dependency_error_without_fake_output() -> None:
    document_id = uuid.uuid4()
    object_ref = "object://test/image.png"
    conn = FakeConnection(documents=[_document(document_id, object_ref=object_ref)])
    storage = FakeStorage({object_ref: PNG_BYTES})
    tools = WorkforceMultimodalTools(
        pool=FakePool(conn), tenant_id="tenant-a", collection="docs", object_storage=storage
    )

    with pytest.raises(WorkforceMultimodalError, match="dependency_unavailable"):
        await tools.image_describe(str(document_id))

    assert storage.calls == [object_ref]


@pytest.mark.asyncio
async def test_malformed_provider_output_is_rejected() -> None:
    document_id = uuid.uuid4()
    conn = FakeConnection(documents=[_document(document_id)], chunks=[_chunk(document_id)])
    visual = FakeVisualProvider()
    visual.override = object()
    tools = WorkforceMultimodalTools(
        pool=FakePool(conn), tenant_id="tenant-a", collection="docs", visual_provider=visual
    )

    with pytest.raises(WorkforceMultimodalError, match="visual_provider_malformed"):
        await tools.image_describe(str(document_id))


@pytest.mark.asyncio
async def test_pdf_visual_extract_loads_authorized_object_and_ocr_rendered_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = uuid.uuid4()
    object_ref = "object://test/doc.pdf"
    conn = FakeConnection(
        documents=[
            _document(
                document_id,
                mime_type="application/pdf",
                object_ref=object_ref,
            )
        ]
    )
    storage = FakeStorage({object_ref: PDF_BYTES})
    ocr = FakeOCRProvider(text="Rendered PDF text")
    monkeypatch.setattr(multimodal, "_render_pdf_page", lambda pdf_bytes, page: PNG_BYTES)
    tools = WorkforceMultimodalTools(
        pool=FakePool(conn),
        tenant_id="tenant-a",
        collection="docs",
        ocr_provider=ocr,
        object_storage=storage,
    )

    result = await tools.pdf_visual_extract(str(document_id), question="Extract", page=2)

    assert result["tool"] == "pdf_visual_extract"
    assert result["source"] == "pdf_render"
    assert result["page"] == 2
    assert result["text"] == "Rendered PDF text"
    assert result["metadata"]["image"]["render_dpi"] == multimodal.DEFAULT_RENDER_DPI
    assert storage.calls == [object_ref]
    assert ocr.calls == [(PNG_BYTES, "tenant-a", str(document_id))]


@pytest.mark.asyncio
async def test_react_json_wrapper_accepts_bounded_json_object_string() -> None:
    document_id = uuid.uuid4()
    conn = FakeConnection(documents=[_document(document_id)], chunks=[_chunk(document_id)])
    tools = WorkforceMultimodalTools(
        pool=FakePool(conn),
        tenant_id="tenant-a",
        collection="docs",
        visual_provider=FakeVisualProvider(),
    )

    result = await tools.image_describe_react(
        json.dumps({"document_id": str(document_id), "question": "summarize"})
    )

    assert result["document_id"] == str(document_id)
    assert result["question"] == "summarize"


@pytest.mark.asyncio
async def test_tool_registry_validates_structured_schema_before_handler_effects() -> None:
    document_id = uuid.uuid4()
    conn = FakeConnection(documents=[_document(document_id)], chunks=[_chunk(document_id)])
    visual = FakeVisualProvider()
    tools = WorkforceMultimodalTools(
        pool=FakePool(conn), tenant_id="tenant-a", collection="docs", visual_provider=visual
    )
    registry = ToolRegistry()
    registry.register(
        name="image_describe",
        description="Describe visual content from an authorized ingested document",
        category=ToolCategory.SEARCH,
        parameters_schema=IMAGE_DESCRIBE_SCHEMA,
        handler=tools.image_describe,
    )

    valid = await registry.invoke("image_describe", {"document_id": str(document_id), "page": 1})

    assert valid["document_id"] == str(document_id)
    assert len(visual.calls) == 1
    with pytest.raises(ToolArgumentValidationError, match="Unexpected field"):
        await registry.invoke(
            "image_describe", {"document_id": str(document_id), "path": "/tmp/source.png"}
        )
    assert len(visual.calls) == 1


@pytest.mark.asyncio
async def test_tool_registry_agentic_adapter_decodes_json_for_structured_schema() -> None:
    document_id = uuid.uuid4()
    conn = FakeConnection(documents=[_document(document_id)], chunks=[_chunk(document_id)])
    tools = WorkforceMultimodalTools(
        pool=FakePool(conn),
        tenant_id="tenant-a",
        collection="docs",
        visual_provider=FakeVisualProvider(),
    )
    registry = ToolRegistry()
    registry.register(
        name="image_describe",
        description="Describe visual content from an authorized ingested document",
        category=ToolCategory.SEARCH,
        parameters_schema=IMAGE_DESCRIBE_SCHEMA,
        handler=tools.image_describe,
    )
    tool = registry.to_agentic_tools("visual-agent")[0]

    result = await tool.execute(json.dumps({"document_id": str(document_id), "page": 1}))

    assert result.success is True
    assert result.result["document_id"] == str(document_id)
    assert "JSON object" in tool.description


@pytest.mark.asyncio
async def test_legacy_react_schema_still_supports_string_input_wrappers() -> None:
    document_id = uuid.uuid4()
    conn = FakeConnection(documents=[_document(document_id)], chunks=[_chunk(document_id)])
    tools = WorkforceMultimodalTools(
        pool=FakePool(conn),
        tenant_id="tenant-a",
        collection="docs",
        visual_provider=FakeVisualProvider(),
    )
    registry = ToolRegistry()
    registry.register(
        name="image_describe",
        description="Describe visual content from a JSON action input",
        category=ToolCategory.SEARCH,
        parameters_schema=REACT_JSON_SCHEMA,
        handler=tools.image_describe_react,
    )

    result = await registry.invoke("image_describe", json.dumps({"document_id": str(document_id)}))

    assert result["document_id"] == str(document_id)


@pytest.mark.asyncio
async def test_image_describe_rejects_collection_mismatch_before_reads() -> None:
    document_id = uuid.uuid4()
    conn = FakeConnection(documents=[_document(document_id, collection="private")])
    pool = FakePool(conn)
    visual = FakeVisualProvider()
    tools = WorkforceMultimodalTools(
        pool=pool, tenant_id="tenant-a", collection="docs", visual_provider=visual
    )

    with pytest.raises(WorkforceMultimodalError, match="collection does not match"):
        await tools.image_describe(str(document_id), collection="private")

    assert pool.acquire_count == 0
    assert visual.calls == []


@pytest.mark.asyncio
async def test_image_describe_rejects_ocr_provider_posing_as_visual_description() -> None:
    document_id = uuid.uuid4()
    conn = FakeConnection(documents=[_document(document_id)], chunks=[_chunk(document_id)])
    visual = FakeVisualProvider()
    visual.override = {"text": "OCR words only", "provider": "tesseract"}
    tools = WorkforceMultimodalTools(
        pool=FakePool(conn), tenant_id="tenant-a", collection="docs", visual_provider=visual
    )

    with pytest.raises(WorkforceMultimodalError, match="OCR output is not a visual description"):
        await tools.image_describe(str(document_id))


@pytest.mark.asyncio
async def test_image_describe_enforces_image_byte_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    document_id = uuid.uuid4()
    conn = FakeConnection(documents=[_document(document_id)], chunks=[_chunk(document_id)])
    visual = FakeVisualProvider()
    monkeypatch.setattr(multimodal, "MAX_IMAGE_BYTES", 1)
    tools = WorkforceMultimodalTools(
        pool=FakePool(conn), tenant_id="tenant-a", collection="docs", visual_provider=visual
    )

    with pytest.raises(WorkforceMultimodalError, match="image byte size exceeds"):
        await tools.image_describe(str(document_id))

    assert visual.calls == []


@pytest.mark.asyncio
async def test_image_describe_enforces_image_pixel_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    document_id = uuid.uuid4()
    conn = FakeConnection(documents=[_document(document_id)], chunks=[_chunk(document_id)])
    visual = FakeVisualProvider()
    monkeypatch.setattr(multimodal, "MAX_IMAGE_PIXELS", 0)
    tools = WorkforceMultimodalTools(
        pool=FakePool(conn), tenant_id="tenant-a", collection="docs", visual_provider=visual
    )

    with pytest.raises(WorkforceMultimodalError, match="image pixel count exceeds"):
        await tools.image_describe(str(document_id))

    assert visual.calls == []


@pytest.mark.asyncio
async def test_pdf_visual_extract_enforces_pdf_byte_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    document_id = uuid.uuid4()
    object_ref = "object://test/doc.pdf"
    conn = FakeConnection(
        documents=[_document(document_id, mime_type="application/pdf", object_ref=object_ref)]
    )
    monkeypatch.setattr(multimodal, "MAX_PDF_BYTES", 1)
    tools = WorkforceMultimodalTools(
        pool=FakePool(conn),
        tenant_id="tenant-a",
        collection="docs",
        ocr_provider=FakeOCRProvider(),
        object_storage=FakeStorage({object_ref: PDF_BYTES}),
    )

    with pytest.raises(WorkforceMultimodalError, match="PDF byte size exceeds"):
        await tools.pdf_visual_extract(str(document_id), page=1)


def test_render_pdf_page_enforces_render_pixel_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeDocument:
        def __enter__(self) -> FakeDocument:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def __len__(self) -> int:
            return 1

        def __getitem__(self, _index: int) -> Any:
            def fail_get_pixmap(**_kwargs: Any) -> object:
                raise AssertionError("render should not start after pixel limit failure")

            return SimpleNamespace(
                rect=SimpleNamespace(width=10_000, height=10_000),
                get_pixmap=fail_get_pixmap,
            )

    fake_fitz = SimpleNamespace(open=lambda **_kwargs: FakeDocument())
    monkeypatch.setitem(sys.modules, "fitz", fake_fitz)
    monkeypatch.setattr(multimodal, "MAX_RENDER_PIXELS", 1)

    with pytest.raises(WorkforceMultimodalError, match="PDF render pixel count exceeds"):
        multimodal._render_pdf_page(PDF_BYTES, 1)


def test_multimodal_schemas_are_fail_closed() -> None:
    assert IMAGE_DESCRIBE_SCHEMA["additionalProperties"] is False
    assert PDF_VISUAL_EXTRACT_SCHEMA["additionalProperties"] is False
    assert REACT_JSON_SCHEMA["additionalProperties"] is False
    assert "document_id" in IMAGE_DESCRIBE_SCHEMA["required"]
    assert PDF_VISUAL_EXTRACT_SCHEMA["required"] == ["document_id", "page"]


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_workforce_multimodal_pg_tesseract_live() -> None:
    import hashlib
    import os
    from pathlib import Path

    import asyncpg

    if os.getenv("THR_RUN_WORKFORCE_MULTIMODAL_LIVE") != "1":
        pytest.skip("set THR_RUN_WORKFORCE_MULTIMODAL_LIVE=1 for synthetic 55439 smoke")
    dsn = os.getenv(
        "THR_WORKFORCE_MULTIMODAL_DATABASE_URL",
        "postgresql://thr_completion_login:thr_synthetic_runtime_only@127.0.0.1:55439/thr_completion",
    )
    if ":55439/" not in dsn:
        pytest.skip("workforce multimodal live test only runs against the synthetic 55439 database")

    def pdf_bytes(text: str) -> bytes:
        import fitz

        doc = fitz.open()
        page = doc.new_page(width=612, height=220)
        page.insert_text((72, 120), text, fontsize=36)
        data = doc.tobytes()
        doc.close()
        return bytes(data)

    async def insert_document(
        conn: Any,
        *,
        document_id: uuid.UUID,
        tenant_id: str,
        collection: str,
        file_name: str,
        mime_type: str,
        object_ref: str | None = None,
        image_data: bytes | None = None,
    ) -> None:
        digest = hashlib.sha256(f"{tenant_id}:{document_id}".encode()).hexdigest()
        await conn.execute(
            """
            INSERT INTO rag_documents (
                id, tenant_id, hash_sha256, file_name, mime_type, collection, ingestion_status, metadata
            ) VALUES ($1, $2, $3, $4, $5, $6, 'completed', '{}'::jsonb)
            """,
            document_id,
            tenant_id,
            digest,
            file_name,
            mime_type,
            collection,
        )
        await conn.execute(
            """
            INSERT INTO rag_document_receipts (
                tenant_id, document_id, source_uri, checksum, mime_type, language, version, status,
                access_policy_id, object_ref, metadata
            ) VALUES ($1, $2, $3, $4, $5, 'en', 'smoke', 'ready', 'tenant-scope', $6, '{}'::jsonb)
            """,
            tenant_id,
            document_id,
            f"smoke://{document_id}",
            digest,
            mime_type,
            object_ref,
        )
        if image_data is None:
            return
        parent_id = uuid.uuid4()
        chunk_id = uuid.uuid4()
        await conn.execute(
            """
            INSERT INTO rag_parent_chunks (
                id, document_id, tenant_id, index_in_document, text, token_count, page_start, page_end
            ) VALUES ($1, $2, $3, 0, 'synthetic image parent', 3, 1, 1)
            """,
            parent_id,
            document_id,
            tenant_id,
        )
        await conn.execute(
            """
            INSERT INTO rag_child_chunks (
                id, parent_id, document_id, tenant_id, index_in_parent, text, token_count,
                page, modality, content_hash, image_data, metadata
            ) VALUES ($1, $2, $3, $4, 0, 'synthetic image child', 3, 1, 'image', $5, $6, '{}'::jsonb)
            """,
            chunk_id,
            parent_id,
            document_id,
            tenant_id,
            hashlib.sha256(image_data).hexdigest(),
            image_data,
        )

    class SingleConnectionPool:
        def __init__(self, conn: Any) -> None:
            self.conn = conn

        def acquire(self) -> SingleConnectionPool:
            return self

        async def __aenter__(self) -> Any:
            return self.conn

        async def __aexit__(self, *_args: object) -> None:
            return None

    class MemoryStorage:
        def __init__(self, objects: Mapping[str, bytes]) -> None:
            self.objects = dict(objects)

        async def get_object(self, ref: str) -> bytes:
            return self.objects[ref]

    tenant_id = f"thr-smoke-{uuid.uuid4().hex[:12]}"
    collection = "wf_multimodal_smoke"
    image_id = uuid.uuid4()
    pdf_id = uuid.uuid4()
    pdf_ref = f"object://smoke/{pdf_id}.pdf"
    pdf = pdf_bytes("PDF OCR 55439")
    conn = await asyncpg.connect(dsn)
    transaction = conn.transaction()
    await transaction.start()
    try:
        await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
        await insert_document(
            conn,
            document_id=image_id,
            tenant_id=tenant_id,
            collection=collection,
            file_name="smoke.png",
            mime_type="image/png",
            image_data=PNG_BYTES,
        )
        await insert_document(
            conn,
            document_id=pdf_id,
            tenant_id=tenant_id,
            collection=collection,
            file_name="smoke.pdf",
            mime_type="application/pdf",
            object_ref=pdf_ref,
        )
        visual = FakeVisualProvider(text="synthetic visual answer")
        tools = WorkforceMultimodalTools(
            pool=SingleConnectionPool(conn),
            tenant_id=tenant_id,
            collection=collection,
            visual_provider=visual,
            ocr_provider=multimodal.TesseractOCRProvider(),
            object_storage=MemoryStorage({pdf_ref: pdf}),
        )
        image_result = await tools.image_describe(str(image_id), question="describe marker")
        pdf_result = await tools.pdf_visual_extract(str(pdf_id), question="extract text", page=1)

        assert image_result["source"] == "rag_child_chunks.image_data"
        assert image_result["visual_provider"] == "fake-vision"
        assert pdf_result["source"] == "pdf_render"
        assert pdf_result["ocr_engine"] == "tesseract"
        assert "PDF" in pdf_result["text"].upper()
        assert "55439" in pdf_result["text"]
        assert not list(Path(".").glob("thr-smoke-*"))
    finally:
        await transaction.rollback()
        await conn.close()

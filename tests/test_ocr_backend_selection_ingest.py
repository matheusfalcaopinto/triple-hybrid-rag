from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.ingestion.ingest import Ingestor, IngestStats
from triple_hybrid_rag.ingestion.loaders import FileType, LoadedDocument, PageContent
from triple_hybrid_rag.ingestion.ocr import OCRIngestionMode, OCRProcessor, OCRResult

pytestmark = pytest.mark.usefixtures("local_tiktoken_encoding")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("raw_text", "expected"),
    [
        ("![image](image_1.png)", ""),
        ("Delivery reference 472\n![image](image_1.png)", "Delivery reference 472"),
        ("![red triangle](diagram.png)", "![red triangle](diagram.png)"),
    ],
)
async def test_lighton_generated_image_placeholder_is_not_ocr_text(
    monkeypatch, raw_text, expected
) -> None:
    import httpx

    from triple_hybrid_rag.core.local_vrag_ocr import LocalVisualRAGOCR

    model = "lightonai/LightOnOCR-2-1B"
    real_client = httpx.AsyncClient
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"text": raw_text, "model": model})
    )
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kwargs: real_client(transport=transport, **kwargs)
    )
    config = RAGConfig(
        _env_file=None,
        rag_config_toml_path="",
        rag_ocr_model=model,
        rag_ocr_api_base="http://127.0.0.1:8000/v1",
        rag_gundam_tiling_enabled=False,
    )
    result = await LocalVisualRAGOCR(config, expected_models=frozenset({model})).process_image(
        b"synthetic-pixels"
    )

    assert result.error is None
    assert result.text == expected
    assert result.metadata["response_model"] == model


def _config(
    *, mode: str = "qwen", backend: str = "lighton", explicit_backend: bool = True
) -> RAGConfig:
    config = RAGConfig(_env_file=None, rag_config_toml_path="")
    config.rag_ocr_mode = mode
    config.rag_ocr_backend = backend
    if explicit_backend:
        config.__pydantic_fields_set__.add("rag_ocr_backend")
    else:
        config.__pydantic_fields_set__.discard("rag_ocr_backend")
    return config


def _document(path: object = "scan.pdf") -> LoadedDocument:
    return LoadedDocument(
        file_path=path,
        file_type=FileType.PDF,
        file_hash="hash",
        pages=[PageContent(page_number=1, text="", is_scanned=True, image_data=b"img")],
    )


@pytest.fixture
def mock_embedder() -> MagicMock:
    embedder = MagicMock()
    embedder.embed_texts = AsyncMock(return_value=[[0.1] * 1024])
    return embedder


@pytest.fixture
def mock_ocr_processor() -> MagicMock:
    processor = MagicMock(spec=OCRProcessor)
    processor.process_image = AsyncMock(
        return_value=OCRResult(
            text="OCR extracted text",
            confidence=0.9,
            has_tables=False,
            tables=[],
            mode_used="qwen3-vl",
        )
    )
    return processor


@pytest.mark.asyncio
async def test_explicit_backend_selector_is_used_by_ingestion(mock_embedder, monkeypatch) -> None:
    config = _config(backend="lighton")
    calls = []

    class FakeBackend:
        async def extract(self, image_data, *, metadata=None, context=None):
            calls.append((image_data, metadata, context))
            return OCRResult(
                text="LightOn selected",
                confidence=0.95,
                has_tables=False,
                tables=[],
                mode_used="lighton",
            )

    monkeypatch.setattr(
        "triple_hybrid_rag.ingestion.ingest.OCRProcessor.create_for_mode",
        lambda *_args, **_kwargs: pytest.fail(
            "explicit backend must not use legacy mode processor"
        ),
    )
    monkeypatch.setattr(
        "triple_hybrid_rag.ingestion.ocr.create_ocr_backend",
        lambda backend_name, **_kwargs: FakeBackend()
        if backend_name == "lighton"
        else pytest.fail(f"unexpected backend {backend_name}"),
    )
    document = _document()

    await Ingestor(config=config, loader=MagicMock(), embedder=mock_embedder)._process_ocr(
        document, IngestStats()
    )

    assert document.pages[0].text == "LightOn selected"
    assert calls == [
        (
            b"img",
            {
                "document_type": "pdf",
                "extension": ".pdf",
                "is_scanned": True,
                "page_number": 1,
            },
            "scan.pdf",
        )
    ]


@pytest.mark.asyncio
async def test_explicit_local_vrag_backend_uses_injected_client_without_http(
    mock_embedder, monkeypatch
) -> None:
    from triple_hybrid_rag.core.local_vrag_ocr import LocalVisualRAGOCR

    config = _config(backend="local_vrag")
    calls = []

    class FakeClient:
        async def extract(self, image_data, *, metadata=None, context=None):
            calls.append((image_data, metadata, context))
            return {
                "text": "client local selected",
                "confidence": 0.94,
                "has_tables": False,
                "tables": [],
                "metadata": {"source": "client"},
            }

    monkeypatch.setattr(
        LocalVisualRAGOCR,
        "process_image",
        lambda *_args, **_kwargs: pytest.fail("injected local_vrag client must avoid HTTP"),
    )
    monkeypatch.setattr(
        "triple_hybrid_rag.ingestion.ingest.OCRProcessor.create_for_mode",
        lambda *_args, **_kwargs: pytest.fail(
            "explicit local_vrag backend must not use legacy mode processor"
        ),
    )
    document = _document()
    ingestor = Ingestor(
        config=config,
        loader=MagicMock(),
        embedder=mock_embedder,
        ocr_clients={"local_vrag": FakeClient()},
    )

    await ingestor._process_ocr(document, IngestStats())

    assert len(calls) == 1
    assert calls[0][0] == b"img"
    assert calls[0][1]["extension"] == ".pdf"
    assert calls[0][2] == "scan.pdf"
    assert document.pages[0].text == "client local selected"


@pytest.mark.asyncio
async def test_explicit_local_vrag_even_all_fields_set_uses_backend_switcher(
    mock_embedder, monkeypatch
) -> None:
    config = _config(backend="local_vrag")
    config.__pydantic_fields_set__.update(RAGConfig.model_fields)
    calls = []

    class FakeBackend:
        async def extract(self, image_data, *, metadata=None, context=None):
            calls.append((image_data, metadata, context))
            return OCRResult(
                text="explicit local selected",
                confidence=0.95,
                has_tables=False,
                tables=[],
                mode_used="local_vrag",
            )

    monkeypatch.setattr(
        "triple_hybrid_rag.ingestion.ingest.OCRProcessor.create_for_mode",
        lambda *_args, **_kwargs: pytest.fail(
            "explicit all-fields backend must not use legacy mode processor"
        ),
    )
    monkeypatch.setattr(
        "triple_hybrid_rag.ingestion.ocr.create_ocr_backend",
        lambda backend_name, **_kwargs: FakeBackend()
        if backend_name == "local_vrag"
        else pytest.fail(f"unexpected backend {backend_name}"),
    )
    document = _document()

    await Ingestor(config=config, loader=MagicMock(), embedder=mock_embedder)._process_ocr(
        document, IngestStats()
    )

    assert calls
    assert document.pages[0].text == "explicit local selected"


def test_ingestor_constructor_preserves_positional_dedup_config_tenant_pool(
    mock_embedder, mock_ocr_processor
) -> None:
    config = _config(explicit_backend=False)
    sentinel_pool = object()
    ingestor = Ingestor(
        "org-a",
        "category-a",
        MagicMock(),
        MagicMock(),
        mock_embedder,
        mock_ocr_processor,
        False,
        config,
        "org-a",
        sentinel_pool,
    )

    assert ingestor.org_id == "org-a"
    assert ingestor.category == "category-a"
    assert ingestor.dedup_enabled is False
    assert ingestor.config is config
    assert ingestor._db_pool is not None
    assert ingestor.ocr_clients == {}


@pytest.mark.asyncio
async def test_explicit_backend_unavailable_raises_sanitized_error(
    mock_embedder, monkeypatch
) -> None:
    private_error = "lighton secret token sk-private-fixture not configured"
    config = _config(backend="lighton")

    async def fail_selected_backend(self, image_data, *, metadata=None, context=None):
        assert self.backend_name == "lighton"
        return OCRResult(
            text="",
            confidence=0.0,
            has_tables=False,
            tables=[],
            mode_used="lighton",
            error=private_error,
        )

    monkeypatch.setattr(
        "triple_hybrid_rag.ingestion.ingest.OCRProcessor.create_for_mode",
        lambda *_args, **_kwargs: pytest.fail(
            "explicit unavailable backend must not use legacy mode processor"
        ),
    )
    monkeypatch.setattr(
        "triple_hybrid_rag.ingestion.ocr._ClientBackedOCR.extract",
        fail_selected_backend,
    )
    stats = IngestStats()

    with pytest.raises(RuntimeError, match="^ocr_page_failed: page=1$") as exc_info:
        await Ingestor(config=config, loader=MagicMock(), embedder=mock_embedder)._process_ocr(
            _document(), stats
        )

    assert private_error not in str(exc_info.value)
    assert stats.errors == ["ocr_page_failed: page=1"]


@pytest.mark.asyncio
async def test_explicit_backend_error_fails_ingest_without_storage(
    mock_embedder, monkeypatch, tmp_path
) -> None:
    config = _config(backend="lighton")
    source = tmp_path / "scan.pdf"
    source.write_bytes(b"fake pdf")

    async def fail_selected_backend(self, image_data, *, metadata=None, context=None):
        assert self.backend_name == "lighton"
        return OCRResult(
            text="",
            confidence=0.0,
            has_tables=False,
            tables=[],
            mode_used="lighton",
            error="private backend payload",
        )

    monkeypatch.setattr(
        "triple_hybrid_rag.ingestion.ingest.OCRProcessor.create_for_mode",
        lambda *_args, **_kwargs: pytest.fail(
            "explicit backend error must not use legacy mode processor"
        ),
    )
    monkeypatch.setattr(
        "triple_hybrid_rag.ingestion.ocr._ClientBackedOCR.extract",
        fail_selected_backend,
    )
    mock_loader = MagicMock()
    mock_loader.load.return_value = _document(source)
    ingestor = Ingestor(config=config, loader=mock_loader, embedder=mock_embedder)

    with patch.object(ingestor, "_store_chunks", new_callable=AsyncMock) as mock_store:
        result = await ingestor.ingest_file(source)

    assert result.success is False
    assert result.error == "ocr_page_failed: page=1"
    assert result.stats.errors == ["ocr_page_failed: page=1"]
    mock_store.assert_not_called()


@pytest.mark.asyncio
async def test_blank_valid_ocr_output_does_not_record_error(mock_embedder, monkeypatch) -> None:
    config = _config(backend="lighton")

    class FakeBackend:
        async def extract(self, image_data, *, metadata=None, context=None):
            return OCRResult(
                text="",
                confidence=0.91,
                has_tables=False,
                tables=[],
                mode_used="lighton",
                error=None,
            )

    monkeypatch.setattr(
        "triple_hybrid_rag.ingestion.ingest.OCRProcessor.create_for_mode",
        lambda *_args, **_kwargs: pytest.fail(
            "explicit blank backend must not use legacy mode processor"
        ),
    )
    monkeypatch.setattr(
        "triple_hybrid_rag.ingestion.ocr.create_ocr_backend",
        lambda *_args, **_kwargs: FakeBackend(),
    )
    stats = IngestStats()
    document = _document("blank.pdf")

    await Ingestor(config=config, loader=MagicMock(), embedder=mock_embedder)._process_ocr(
        document, stats
    )

    assert document.pages[0].text == ""
    assert stats.ocr_pages_processed == 0
    assert stats.errors == []


@pytest.mark.asyncio
async def test_legacy_qwen_per_call_override_uses_create_for_mode(
    mock_embedder, monkeypatch
) -> None:
    config = _config(mode="deepseek", explicit_backend=False)
    seen_modes = []

    class FakeProcessor:
        async def process_image(self, image_data):
            return OCRResult(
                text="legacy qwen selected",
                confidence=0.9,
                has_tables=False,
                tables=[],
                mode_used="qwen3-vl",
            )

    def fake_create_for_mode(*, ingestion_mode, settings):
        seen_modes.append((ingestion_mode, settings))
        return FakeProcessor()

    monkeypatch.setattr(
        "triple_hybrid_rag.ingestion.ingest.OCRProcessor.create_for_mode",
        fake_create_for_mode,
    )
    document = _document()

    await Ingestor(config=config, loader=MagicMock(), embedder=mock_embedder)._process_ocr(
        document, IngestStats(), ocr_mode_override="qwen"
    )

    assert seen_modes == [(OCRIngestionMode.QWEN, config)]
    assert document.pages[0].text == "legacy qwen selected"


@pytest.mark.asyncio
async def test_legacy_deepseek_per_call_override_uses_create_for_mode(
    mock_embedder, monkeypatch
) -> None:
    config = _config(mode="qwen", explicit_backend=False)
    seen_modes = []

    class FakeProcessor:
        async def process_image(self, image_data):
            return OCRResult(
                text="legacy deepseek selected",
                confidence=0.9,
                has_tables=False,
                tables=[],
                mode_used="deepseek-ocr",
            )

    def fake_create_for_mode(*, ingestion_mode, settings):
        seen_modes.append((ingestion_mode, settings))
        return FakeProcessor()

    monkeypatch.setattr(
        "triple_hybrid_rag.ingestion.ingest.OCRProcessor.create_for_mode",
        fake_create_for_mode,
    )
    document = _document()

    await Ingestor(config=config, loader=MagicMock(), embedder=mock_embedder)._process_ocr(
        document, IngestStats(), ocr_mode_override="deepseek"
    )

    assert seen_modes == [(OCRIngestionMode.DEEPSEEK, config)]
    assert document.pages[0].text == "legacy deepseek selected"


@pytest.mark.asyncio
async def test_off_override_skips_explicit_backend_and_injected_processor(
    mock_embedder, mock_ocr_processor, monkeypatch
) -> None:
    config = _config(backend="lighton")
    monkeypatch.setattr(
        "triple_hybrid_rag.ingestion.ingest.OCRProcessor.create_for_mode",
        lambda *_args, **_kwargs: pytest.fail("off mode must not create OCR processor"),
    )
    monkeypatch.setattr(
        "triple_hybrid_rag.ingestion.ocr.create_ocr_backend",
        lambda *_args, **_kwargs: pytest.fail("off mode must not create backend"),
    )
    document = _document()
    ingestor = Ingestor(
        config=config,
        loader=MagicMock(),
        embedder=mock_embedder,
        ocr_processor=mock_ocr_processor,
    )

    await ingestor._process_ocr(document, IngestStats(), ocr_mode_override="off")

    assert document.pages[0].text == ""
    mock_ocr_processor.process_image.assert_not_called()


@pytest.mark.asyncio
async def test_injected_processor_overrides_explicit_backend(
    mock_embedder, mock_ocr_processor, monkeypatch
) -> None:
    config = _config(backend="lighton")
    monkeypatch.setattr(
        "triple_hybrid_rag.ingestion.ingest.OCRProcessor.create_for_mode",
        lambda *_args, **_kwargs: pytest.fail("injected processor must not be replaced"),
    )
    monkeypatch.setattr(
        "triple_hybrid_rag.ingestion.ocr.create_ocr_backend",
        lambda *_args, **_kwargs: pytest.fail("backend switcher should not be used"),
    )
    document = _document()
    ingestor = Ingestor(
        config=config,
        loader=MagicMock(),
        embedder=mock_embedder,
        ocr_processor=mock_ocr_processor,
    )

    await ingestor._process_ocr(document, IngestStats())

    mock_ocr_processor.process_image.assert_awaited_once_with(b"img")
    assert document.pages[0].text == "OCR extracted text"


@pytest.mark.parametrize(
    ("backend_name", "model_name"),
    [
        ("lighton", "ocr_lighton"),
        ("lighton", "lighton-ocr"),
        ("lighton", "lightonai/LightOnOCR-2-1B"),
        ("nemotron", "ocr_nemotron"),
        ("nemotron", "nemotron-ocr"),
        ("nemotron", "nvidia/nemotron-ocr-v2"),
        ("glm", "ocr_glm"),
        ("glm", "glm-ocr"),
        ("glm", "zai-org/GLM-OCR"),
    ],
)
@pytest.mark.asyncio
async def test_named_ocr_backend_without_injected_client_uses_explicit_local_transport(
    backend_name: str,
    model_name: str,
    mock_embedder,
    monkeypatch,
) -> None:
    from triple_hybrid_rag.core.local_vrag_ocr import LocalVisualRAGOCR
    from triple_hybrid_rag.core.local_vrag_ocr import OCRResult as LocalOCRResult

    config = RAGConfig(
        _env_file=None,
        rag_config_toml_path="",
        rag_ocr_backend=backend_name,
        rag_ocr_api_base="http://ocr.local:8000/v1",
        rag_ocr_model=model_name,
        rag_gundam_tiling_enabled=False,
    )
    seen: list[tuple[str, str, bytes]] = []

    async def fake_process(self: LocalVisualRAGOCR, image_data: bytes) -> LocalOCRResult:
        seen.append((self.api_base, self.model, image_data))
        return LocalOCRResult(
            text=f"{backend_name} transport text",
            confidence=0.96,
            has_tables=False,
            tables=[],
            mode_used="local_vrag",
            metadata={"api": "local_vrag", "model": self.model},
        )

    monkeypatch.setattr(LocalVisualRAGOCR, "process_image", fake_process)
    monkeypatch.setattr(
        "triple_hybrid_rag.ingestion.ingest.OCRProcessor.create_for_mode",
        lambda *_args, **_kwargs: pytest.fail(
            "explicit named backend must not use legacy mode processor"
        ),
    )
    document = _document()

    await Ingestor(config=config, loader=MagicMock(), embedder=mock_embedder)._process_ocr(
        document, IngestStats()
    )

    assert seen == [("http://ocr.local:8000", model_name, b"img")]
    assert document.pages[0].text == f"{backend_name} transport text"


@pytest.mark.asyncio
async def test_named_ocr_backend_without_explicit_transport_keeps_missing_client_error(
    monkeypatch,
) -> None:
    from triple_hybrid_rag.core.local_vrag_ocr import LocalVisualRAGOCR
    from triple_hybrid_rag.ingestion.ocr import create_ocr_backend

    config = RAGConfig(
        _env_file=None,
        rag_config_toml_path="",
        rag_ocr_backend="lighton",
    )
    monkeypatch.setattr(
        LocalVisualRAGOCR,
        "process_image",
        lambda *_args, **_kwargs: pytest.fail("implicit defaults must not call OCR transport"),
    )

    result = await create_ocr_backend("lighton", config=config).extract(
        b"img", metadata={"document_type": "image"}, context="scan.png"
    )

    assert result.error == "lighton_client_not_configured"
    assert result.mode_used == "lighton"
    assert result.metadata == {"backend": "lighton"}


@pytest.mark.asyncio
async def test_named_ocr_backend_rejects_explicit_model_for_different_backend(
    monkeypatch,
) -> None:
    from triple_hybrid_rag.core.local_vrag_ocr import LocalVisualRAGOCR
    from triple_hybrid_rag.ingestion.ocr import create_ocr_backend

    config = RAGConfig(
        _env_file=None,
        rag_config_toml_path="",
        rag_ocr_backend="lighton",
        rag_ocr_api_base="http://ocr.local:8000/v1",
        rag_ocr_model="qwen3-vl",
    )
    monkeypatch.setattr(
        LocalVisualRAGOCR,
        "process_image",
        lambda *_args, **_kwargs: pytest.fail("mismatched model must not call OCR transport"),
    )

    result = await create_ocr_backend("lighton", config=config).extract(b"img")

    assert result.error == "lighton_model_mismatch"
    assert result.mode_used == "lighton"
    assert result.metadata["backend"] == "lighton"
    assert result.metadata["requested_model"] == "qwen3-vl"


@pytest.mark.asyncio
async def test_named_ocr_backend_injected_client_takes_precedence_over_configured_transport(
    monkeypatch,
) -> None:
    from triple_hybrid_rag.core.local_vrag_ocr import LocalVisualRAGOCR
    from triple_hybrid_rag.ingestion.ocr import create_ocr_backend

    class FakeClient:
        async def extract(self, image_data, *, metadata=None, context=None):
            return {
                "text": "client wins",
                "confidence": 0.88,
                "has_tables": False,
                "tables": [],
                "metadata": {"source": "injected"},
            }

    config = RAGConfig(
        _env_file=None,
        rag_config_toml_path="",
        rag_ocr_backend="lighton",
        rag_ocr_api_base="http://ocr.local:8000/v1",
        rag_ocr_model="lightonai/LightOnOCR-2-1B",
    )
    monkeypatch.setattr(
        LocalVisualRAGOCR,
        "process_image",
        lambda *_args, **_kwargs: pytest.fail("injected client must avoid OCR transport"),
    )

    result = await create_ocr_backend("lighton", config=config, client=FakeClient()).extract(
        b"img", metadata={"page_number": 1}, context="scan.png"
    )

    assert result.error is None
    assert result.text == "client wins"
    assert result.metadata == {"backend": "lighton", "source": "injected"}


@pytest.mark.asyncio
async def test_ocr_mode_off_disables_explicit_named_backend_transport(
    mock_embedder,
    monkeypatch,
) -> None:
    from triple_hybrid_rag.core.local_vrag_ocr import LocalVisualRAGOCR

    config = RAGConfig(
        _env_file=None,
        rag_config_toml_path="",
        rag_ocr_mode="off",
        rag_ocr_backend="lighton",
        rag_ocr_api_base="http://ocr.local:8000/v1",
        rag_ocr_model="lightonai/LightOnOCR-2-1B",
    )
    monkeypatch.setattr(
        LocalVisualRAGOCR,
        "process_image",
        lambda *_args, **_kwargs: pytest.fail("OCR mode off must avoid named backend transport"),
    )
    document = _document()
    stats = IngestStats()

    await Ingestor(config=config, loader=MagicMock(), embedder=mock_embedder)._process_ocr(
        document, stats
    )

    assert document.pages[0].text == ""
    assert stats.errors == []


@pytest.mark.asyncio
@pytest.mark.parametrize("prepared", [False, True])
async def test_ingest_file_carries_ocr_model_provenance_to_storage(
    tmp_path, mock_embedder, monkeypatch, prepared
) -> None:
    path = tmp_path / "synthetic-scan.pdf"
    path.write_bytes(b"synthetic fixture")
    document = _document(path)
    loader = MagicMock()
    loader.load.return_value = document
    processor = MagicMock(spec=OCRProcessor)
    processor.process_image = AsyncMock(
        return_value=OCRResult(
            text="OCR provenance text for canonical storage",
            confidence=0.94,
            has_tables=False,
            tables=[],
            mode_used="lighton",
            metadata={
                "backend": "lighton",
                "model": "ocr_lighton",
                "response_model": "lightonai/LightOnOCR-2-1B",
                "input_metadata": {"unrelated": "not copied into OCR provenance"},
            },
        )
    )
    ingestor = Ingestor(
        config=_config(), loader=loader, embedder=mock_embedder, ocr_processor=processor
    )
    captured = {}

    async def store(parent_chunks, child_chunks, metadata):
        captured.update(metadata)
        return [p.id for p in parent_chunks], [c.id for c in child_chunks]

    monkeypatch.setattr(ingestor, "_store_chunks_compat", store)
    monkeypatch.setattr(
        ingestor, "_embed_child_chunks_with_reuse", AsyncMock(return_value=[[0.1] * 1024])
    )
    if prepared:
        await ingestor._process_ocr(document, IngestStats())
    result = await ingestor.ingest_file(
        path,
        source_metadata={"source_marker": "kept"},
        processed_document=document if prepared else None,
    )
    assert result.success, result.error
    assert result.stats.ocr_pages_processed == 1
    processor.process_image.assert_awaited_once()
    pages = captured["source_metadata"]["ocr_pages"]
    assert len(pages) == 1
    assert pages[0]["page_number"] == 1
    assert pages[0]["backend"] == "lighton"
    assert pages[0]["model"] == "ocr_lighton"
    assert pages[0]["response_model"] == "lightonai/LightOnOCR-2-1B"
    assert pages[0]["confidence"] == 0.94
    assert "input_metadata" not in pages[0]
    assert result.metadata["ocr_pages"] == pages
    assert captured["source_metadata"]["source_marker"] == "kept"


@pytest.mark.asyncio
async def test_tiled_named_ocr_carries_verified_model_provenance_to_storage(
    tmp_path, mock_embedder, monkeypatch
) -> None:
    import io

    import httpx

    image_module = pytest.importorskip("PIL.Image")
    image = io.BytesIO()
    image_module.new("RGB", (200, 100), color="white").save(image, format="PNG")
    path = tmp_path / "tiled-scan.png"
    path.write_bytes(image.getvalue())
    document = _document(path)
    document.pages[0].image_data = image.getvalue()
    loader = MagicMock()
    loader.load.return_value = document
    requests = []

    def transport(request):
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "text": "Verified scanned text from one image tile with enough words.",
                "model": "lightonai/LightOnOCR-2-1B",
            },
        )

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(transport), **kwargs),
    )
    config = RAGConfig(
        _env_file=None,
        rag_config_toml_path="",
        rag_ocr_mode="auto",
        rag_ocr_backend="lighton",
        rag_ocr_model="ocr_lighton",
        rag_ocr_api_base="http://ocr.local:8000",
        rag_gundam_tiling_enabled=True,
        rag_gundam_min_image_size=100,
        rag_gundam_tile_size=100,
        rag_gundam_overlap=0,
    )
    ingestor = Ingestor(config=config, loader=loader, embedder=mock_embedder)
    captured = {}

    async def store(parent_chunks, child_chunks, metadata):
        captured.update(metadata)
        return [p.id for p in parent_chunks], [c.id for c in child_chunks]

    monkeypatch.setattr(ingestor, "_store_chunks_compat", store)
    monkeypatch.setattr(
        ingestor, "_embed_child_chunks_with_reuse", AsyncMock(return_value=[[0.1] * 1024])
    )
    result = await ingestor.ingest_file(path)

    assert result.success, result.error
    assert len(requests) == 2
    assert result.stats.ocr_pages_processed == 1
    pages = captured["source_metadata"]["ocr_pages"]
    assert len(pages) == 1
    assert pages[0]["tiles_processed"] == 2
    assert pages[0]["backend"] == "lighton"
    assert pages[0]["model"] == "ocr_lighton"
    assert pages[0]["response_model"] == "lightonai/LightOnOCR-2-1B"
    assert result.metadata["ocr_pages"] == pages


@pytest.mark.asyncio
async def test_named_ocr_quality_failure_does_not_store_rejected_text(
    tmp_path, mock_embedder, monkeypatch
) -> None:
    class LowQualityClient:
        async def extract(self, *args, **kwargs):
            return {"text": "private rejected OCR text", "confidence": 0.1}

    path = tmp_path / "low-quality.pdf"
    path.write_bytes(b"fixture")
    document = _document(path)
    loader = MagicMock()
    loader.load.return_value = document
    config = _config()
    config.rag_multimodal_embedding_enabled = False
    ingestor = Ingestor(
        config=config,
        loader=loader,
        embedder=mock_embedder,
        ocr_clients={"lighton": LowQualityClient()},
    )
    store = AsyncMock()
    monkeypatch.setattr(ingestor, "_store_chunks_compat", store)
    result = await ingestor.ingest_file(path)

    assert not result.success
    assert result.error == "ocr_page_failed: page=1"
    assert result.stats.errors == ["ocr_page_failed: page=1"]
    assert result.stats.ocr_pages_processed == 0
    assert document.pages[0].text == ""
    store.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["auto", "qwen", "deepseek", "local_vrag"])
@pytest.mark.parametrize("injected", [False, True])
async def test_ocr_disabled_flag_prevents_ingestion_inference_even_with_explicit_mode(
    mock_embedder, monkeypatch, mode, injected
) -> None:
    config = _config(mode=mode)
    config.rag_ocr_enabled = False
    config.rag_deepseek_ocr_enabled = True
    processor = MagicMock(spec=OCRProcessor)
    processor.process_image = AsyncMock(side_effect=AssertionError("disabled OCR was invoked"))
    monkeypatch.setattr(
        "triple_hybrid_rag.ingestion.ocr.create_ocr_backend",
        lambda *args, **kwargs: pytest.fail("disabled OCR must not construct a backend"),
    )
    document = _document()
    stats = IngestStats()
    ingestor = Ingestor(
        config=config,
        loader=MagicMock(),
        embedder=mock_embedder,
        ocr_processor=processor if injected else None,
    )

    await ingestor._process_ocr(document, stats, ocr_mode_override=mode)

    processor.process_image.assert_not_called()
    assert document.pages[0].text == ""
    assert stats.ocr_pages_processed == 0
    assert stats.errors == []
    assert "ocr_pages" not in document.metadata


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_error", [None, "transport_failed"])
async def test_visual_ingestion_preserves_pixels_after_quality_rejection_only(
    mock_embedder, provider_error
):
    class Client:
        async def extract(self, *args, **kwargs):
            return {"text": "rejected text", "confidence": 0.1, "error": provider_error}

    config = _config()
    config.rag_multimodal_embedding_enabled = True
    document = _document()
    ingestor = Ingestor(config=config, embedder=mock_embedder, ocr_clients={"lighton": Client()})
    stats = IngestStats()
    if provider_error:
        with pytest.raises(RuntimeError, match="ocr_page_failed"):
            await ingestor._process_ocr(document, stats)
        return
    await ingestor._process_ocr(document, stats)
    assert document.pages[0].text == ""
    assert document.pages[0].image_data == b"img"
    assert document.pages[0].metadata["ocr_status"] == "quality_rejected_visual_preserved"
    assert document.metadata["warnings"]
    assert document.metadata["ocr_pages"][0]["status"] == "quality_rejected_visual_preserved"
    assert stats.errors == []

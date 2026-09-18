from __future__ import annotations

import httpx
import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.core.local_vrag_ocr import LocalVisualRAGOCR
from triple_hybrid_rag.core.local_vrag_ocr import OCRResult as CoreOCRResult
from triple_hybrid_rag.providers import (
    FACTORY_OCR,
    LocalVraGOCRProvider,
    build_default_provider_registry,
)


@pytest.fixture
def ocr_capabilities():
    return build_default_provider_registry().capabilities_for(FACTORY_OCR, "local_vrag")


@pytest.mark.asyncio
async def test_named_ocr_provider_rejects_response_from_wrong_model(
    monkeypatch: pytest.MonkeyPatch,
    ocr_capabilities,
) -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, json={"text": "foreign page text", "model": "ocr_nemotron"}, request=request
        )
    )
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kwargs: real_client(transport=transport, **kwargs)
    )
    provider = LocalVraGOCRProvider(
        RAGConfig(
            _env_file=None,
            rag_config_toml_path="",
            rag_ocr_backend="lighton",
            rag_ocr_api_base="http://127.0.0.1:9443",
            rag_ocr_model="lightonai/LightOnOCR-2-1B",
        ),
        ocr_capabilities,
    )

    with pytest.raises(RuntimeError, match="^local_vrag_ocr_failed$"):
        await provider.ocr_image(b"synthetic image", tenant_id="tenant-a", document_id="doc-a")


@pytest.mark.asyncio
async def test_named_ocr_provider_preserves_backend_and_response_model_metadata(
    monkeypatch: pytest.MonkeyPatch,
    ocr_capabilities,
) -> None:
    observed_expected_models: list[frozenset[str] | None] = []

    async def process_with_named_model(self: LocalVisualRAGOCR, _image: bytes) -> CoreOCRResult:
        observed_expected_models.append(self.expected_models)
        return CoreOCRResult(
            text="recognized page text",
            confidence=0.88,
            has_tables=False,
            tables=[],
            mode_used="local_vrag",
            metadata={
                "backend": "lighton",
                "model": "lightonai/LightOnOCR-2-1B",
                "response_model": "lightonai/LightOnOCR-2-1B",
            },
        )

    monkeypatch.setattr(LocalVisualRAGOCR, "process_image", process_with_named_model)
    provider = LocalVraGOCRProvider(
        RAGConfig(
            _env_file=None,
            rag_config_toml_path="",
            rag_ocr_backend="lighton",
            rag_ocr_api_base="http://127.0.0.1:9443",
            rag_ocr_model="lightonai/LightOnOCR-2-1B",
        ),
        ocr_capabilities,
    )

    page = await provider.ocr_image(b"synthetic image", tenant_id="tenant-a", document_id="doc-a")

    assert observed_expected_models == [
        frozenset({"lightonai/LightOnOCR-2-1B", "ocr_lighton", "lighton-ocr"})
    ]
    assert page.layout_json == {"blocks": [{"id": "ocr-text", "text": "recognized page text"}]}
    assert page.metadata["backend"] == "lighton"
    assert page.metadata["response_model"] == "lightonai/LightOnOCR-2-1B"
    assert page.metadata["model"] == "lightonai/LightOnOCR-2-1B"


@pytest.mark.asyncio
async def test_named_ocr_provider_without_client_or_explicit_local_model_does_not_fallback(
    monkeypatch: pytest.MonkeyPatch,
    ocr_capabilities,
) -> None:
    called_core = False

    async def unexpected_core_call(self: LocalVisualRAGOCR, _image: bytes) -> CoreOCRResult:
        nonlocal called_core
        called_core = True
        return CoreOCRResult(
            text="fallback text",
            confidence=0.9,
            has_tables=False,
            tables=[],
            mode_used="local_vrag",
        )

    monkeypatch.setattr(LocalVisualRAGOCR, "process_image", unexpected_core_call)
    provider = LocalVraGOCRProvider(
        RAGConfig(_env_file=None, rag_config_toml_path="", rag_ocr_backend="lighton"),
        ocr_capabilities,
    )

    with pytest.raises(RuntimeError, match="^local_vrag_ocr_failed$"):
        await provider.ocr_image(b"synthetic image", tenant_id="tenant-a", document_id="doc-a")
    assert called_core is False

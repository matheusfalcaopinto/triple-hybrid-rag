from __future__ import annotations

from typing import Any

import httpx
import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.core.local_vrag_ocr import LocalVisualRAGOCR
from triple_hybrid_rag.core.local_vrag_ocr import OCRResult as LocalOCRResult


def _config() -> RAGConfig:
    return RAGConfig(
        _env_file=None,
        rag_config_toml_path="",
        rag_ocr_api_base="http://127.0.0.1:8000",
        local_vrag_api_base="http://127.0.0.1:8000",
        rag_ocr_model="ocr_lighton",
        rag_gundam_tiling_enabled=False,
    )


def _patch_ocr_transport(monkeypatch: pytest.MonkeyPatch, payload: Any) -> list[httpx.Request]:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=payload, request=request)

    transport = httpx.MockTransport(handler)
    real_client = httpx.AsyncClient

    def client_factory(**kwargs: Any) -> httpx.AsyncClient:
        return real_client(transport=transport, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", client_factory)
    return requests


@pytest.mark.asyncio
async def test_local_vrag_ocr_rejects_explicit_error_payload_without_leaking_detail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    private_detail = "Patient Alice uploaded note secret"
    requests = _patch_ocr_transport(monkeypatch, {"error": private_detail, "text": ""})
    ocr = LocalVisualRAGOCR(_config())

    result = await ocr.process_image(b"image", max_tokens=64)

    assert requests[0].url == "http://127.0.0.1:8000/v1/ocr"
    assert result.text == ""
    assert result.error is not None
    assert "ocr_lighton" in result.error
    assert "reported an error" in result.error
    assert private_detail not in result.error
    assert "Patient Alice" not in result.error


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [{"tables": []}, {"text": None}, {"text": 5}, {"text": []}])
async def test_local_vrag_ocr_rejects_payload_missing_text_string(
    monkeypatch: pytest.MonkeyPatch,
    payload: Any,
) -> None:
    _patch_ocr_transport(monkeypatch, payload)
    ocr = LocalVisualRAGOCR(_config())

    result = await ocr.process_image(b"image")

    assert result.text == ""
    assert result.error is not None
    assert "must include a text string" in result.error
    assert "ocr_lighton" in result.error


@pytest.mark.asyncio
async def test_local_vrag_ocr_accepts_empty_text_string_as_valid_blank_ocr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_ocr_transport(monkeypatch, {"text": ""})
    ocr = LocalVisualRAGOCR(_config())

    result = await ocr.process_image(b"image")

    assert result.text == ""
    assert result.error is None
    assert result.has_tables is False
    assert result.tables == []
    assert result.metadata == {"api": "local_vrag", "max_tokens": 2048, "model": "ocr_lighton"}


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [None, [], {"status": "failed", "text": "partial"}])
async def test_local_vrag_ocr_rejects_invalid_or_failed_response(
    monkeypatch: pytest.MonkeyPatch, payload: Any
) -> None:
    _patch_ocr_transport(monkeypatch, payload)
    result = await LocalVisualRAGOCR(_config()).process_image(b"image")
    assert result.error
    assert result.text == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("response_model", [None, "zai-org/GLM-OCR", "lightonai/LightOnOCR-2-1B"])
async def test_named_ocr_transport_checks_the_served_model(
    monkeypatch: pytest.MonkeyPatch, response_model: str | None
) -> None:
    _patch_ocr_transport(monkeypatch, {"text": "scanned page", "model": response_model})
    result = await LocalVisualRAGOCR(
        _config(), expected_models=frozenset({"ocr_lighton", "lightonai/LightOnOCR-2-1B"})
    ).process_image(b"image")
    if response_model == "lightonai/LightOnOCR-2-1B":
        assert result.error is None
        assert result.text == "scanned page"
        assert result.metadata["response_model"] == response_model
    else:
        assert result.error == "Local Visual RAG OCR response model is missing or mismatched"
        assert result.text == ""


def test_local_vrag_tiling_does_not_hide_failed_tile() -> None:
    results = [
        LocalOCRResult(
            text="partial", confidence=0.9, has_tables=False, tables=[], mode_used="local_vrag"
        ),
        LocalOCRResult(
            text="",
            confidence=0.0,
            has_tables=False,
            tables=[],
            mode_used="local_vrag",
            error="tile failed",
        ),
    ]
    result = LocalVisualRAGOCR(_config())._merge_tile_results(
        results, [(0, 0, 10, 10), (10, 0, 20, 10)], 20, 10
    )
    assert result.error == "OCR tile failed"
    assert result.text == ""
    assert result.metadata == {"failed_tiles": [1]}
    assert result.tiles_processed == 2


def _successful_tiles() -> list[LocalOCRResult]:
    return [
        LocalOCRResult(
            text=text,
            confidence=0.9 if text else 0.0,
            has_tables=False,
            tables=[],
            mode_used="local_vrag",
            metadata={
                "api": "local_vrag",
                "model": "ocr_lighton",
                "response_model": "lightonai/LightOnOCR-2-1B",
            },
        )
        for text in ("scanned page text", "")
    ]


def test_tiling_preserves_shared_transport_provenance_including_blank_tiles() -> None:
    result = LocalVisualRAGOCR(_config())._merge_tile_results(
        _successful_tiles(), [(0, 0, 10, 10), (10, 0, 20, 10)], 20, 10
    )
    assert result.error is None
    assert result.text == "scanned page text"
    assert result.metadata == {
        "api": "local_vrag",
        "model": "ocr_lighton",
        "response_model": "lightonai/LightOnOCR-2-1B",
        "gundam_tiles": 2,
        "image_size": "20x10",
        "merge_strategy": "fuzzy",
    }


@pytest.mark.parametrize("key", ["api", "model", "response_model"])
@pytest.mark.parametrize("value", [None, "different-private-value"])
def test_tiling_rejects_inconsistent_or_missing_transport_provenance(key, value) -> None:
    results = _successful_tiles()
    assert results[1].metadata is not None
    if value is None:
        results[1].metadata.pop(key)
    else:
        results[1].metadata[key] = value
    result = LocalVisualRAGOCR(_config())._merge_tile_results(
        results, [(0, 0, 10, 10), (10, 0, 20, 10)], 20, 10
    )
    assert result.error == "OCR tile provenance mismatch"
    assert result.text == ""
    assert result.tables == []
    assert result.tiles_processed == 2
    assert result.metadata == {"mismatched_provenance": [key]}
    assert "different-private-value" not in str(result)

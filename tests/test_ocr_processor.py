from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.ingestion.ocr import OCRProcessor


def test_ocr_processor_uses_config_defaults() -> None:
    config = RAGConfig(
        rag_ocr_api_base="http://example.com/v1",
        rag_ocr_model="test-ocr",
        rag_ocr_timeout=12.0,
        rag_gundam_tiling_enabled=True,
        rag_gundam_tile_size=512,
        rag_gundam_overlap=64,
        rag_gundam_min_image_size=1200,
        rag_gundam_max_tiles=8,
        rag_gundam_merge_strategy="concat",
        rag_gundam_fuzzy_threshold=0.9,
        rag_deepseek_ocr_enabled=False,
    )

    processor = OCRProcessor(settings=config)

    assert processor.endpoint == "http://example.com/v1"
    assert processor.model == "test-ocr"
    assert processor.timeout == 12.0
    assert processor.gundam_config.enabled is True
    assert processor.gundam_config.tile_size == 512
    assert processor.gundam_config.overlap == 64
    assert processor.gundam_config.min_image_size == 1200
    assert processor.gundam_config.max_tiles == 8
    assert processor.gundam_config.merge_strategy == "concat"
    assert processor.gundam_config.fuzzy_threshold == 0.9


def test_ocr_processor_deepseek_overrides() -> None:
    config = RAGConfig(
        rag_deepseek_ocr_enabled=True,
        rag_deepseek_ocr_api_base="http://deepseek.local/v1",
        rag_deepseek_ocr_model="deepseek-ocr-test",
    )

    processor = OCRProcessor(settings=config)

    assert processor.endpoint == "http://deepseek.local/v1"
    assert processor.model == "deepseek-ocr-test"


async def test_local_ocr_missing_dependency_has_no_indexable_placeholder(monkeypatch) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "pytesseract", None)
    processor = OCRProcessor(settings=RAGConfig(_env_file=None))
    result = await processor._fallback_ocr(b"not an image")
    assert result.error == "No OCR backend available"
    assert result.text == ""
    assert result.confidence == 0


async def test_local_ocr_runs_off_event_loop_and_selects_available_languages(monkeypatch) -> None:
    import io
    import sys
    import threading
    from types import SimpleNamespace

    from PIL import Image

    main_thread = threading.get_ident()
    seen = {}

    def image_to_string(image, *, lang, timeout):
        seen.update(thread=threading.get_ident(), lang=lang, timeout=timeout)
        return "Aurora is the synthetic validation project."

    monkeypatch.setitem(
        sys.modules,
        "pytesseract",
        SimpleNamespace(
            get_languages=lambda **kwargs: ["eng", "osd"], image_to_string=image_to_string
        ),
    )
    data = io.BytesIO()
    Image.new("RGB", (32, 32), "white").save(data, format="PNG")
    processor = OCRProcessor(settings=RAGConfig(_env_file=None), timeout=2)
    result = await processor._fallback_ocr(data.getvalue())
    assert result.error is None
    assert seen == {"thread": seen["thread"], "lang": "eng", "timeout": 2}
    assert seen["thread"] != main_thread
    assert result.metadata["missing_preferred_languages"] == ["por"]
    assert result.metadata["confidence_method"] == "text_quality_heuristic"


async def test_local_ocr_real_tesseract_extracts_synthetic_document() -> None:
    import io
    import os
    import shutil

    import pytest
    from PIL import Image, ImageDraw, ImageFont

    if os.getenv("THR_LOCAL_OCR_LIVE") != "1":
        pytest.skip("Set THR_LOCAL_OCR_LIVE=1 for actual local Tesseract inference")
    pytest.importorskip("pytesseract")
    if not shutil.which("tesseract"):
        pytest.skip("Tesseract binary is unavailable")
    image = Image.new("RGB", (1000, 180), "white")
    font = ImageFont.truetype("DejaVuSans.ttf", 44)
    ImageDraw.Draw(image).text((40, 50), "PROJECT AURORA 2048", fill="black", font=font)
    data = io.BytesIO()
    image.save(data, format="PNG")
    processor = OCRProcessor(settings=RAGConfig(_env_file=None), timeout=10)
    result = await processor._fallback_ocr(data.getvalue())
    assert result.error is None, result.error
    assert "AURORA" in result.text and "2048" in result.text
    assert result.mode_used == "tesseract_fallback"
    invalid = await processor._fallback_ocr(b"invalid image")
    assert invalid.error and invalid.text == ""

"""Tests for multi-backend OCR switching and quality validation."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest

from triple_hybrid_rag.config import RAGConfig


class _AttemptContext:
    retry_state = SimpleNamespace(attempt_number=1)

    def __enter__(self) -> "_AttemptContext":
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> bool:
        return False


class _TenacityStubRetrying:
    def __init__(self, **kwargs: object) -> None:
        self._yielded = False

    def __aiter__(self) -> "_TenacityStubRetrying":
        self._yielded = False
        return self

    async def __anext__(self) -> _AttemptContext:
        if self._yielded:
            raise StopAsyncIteration
        self._yielded = True
        return _AttemptContext()


_tenacity_stub = ModuleType("tenacity")
_tenacity_stub.__dict__.update(
    {
        "AsyncRetrying": _TenacityStubRetrying,
        "retry_if_exception_type": lambda *args, **kwargs: None,
        "stop_after_attempt": lambda *args, **kwargs: None,
        "wait_exponential": lambda *args, **kwargs: None,
    }
)
sys.modules.setdefault("tenacity", _tenacity_stub)


def _load_ocr_module() -> ModuleType:
    module_path = Path(__file__).parents[1] / "src" / "triple_hybrid_rag" / "ingestion" / "ocr.py"
    spec = importlib.util.spec_from_file_location("test_task63_ocr_module", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_ocr_module = _load_ocr_module()
GLMOCR = vars(_ocr_module)["GLMOCR"]
LightOnOCR = vars(_ocr_module)["LightOnOCR"]
LocalVRAGOCR = vars(_ocr_module)["LocalVRAGOCR"]
NemotronOCR = vars(_ocr_module)["NemotronOCR"]
OCRBackendSwitcher = vars(_ocr_module)["OCRBackendSwitcher"]
OCRQualityValidator = vars(_ocr_module)["OCRQualityValidator"]
OCRResult = vars(_ocr_module)["OCRResult"]
create_ocr_backend = vars(_ocr_module)["create_ocr_backend"]
select_ocr_backend = vars(_ocr_module)["select_ocr_backend"]


class FakeOCRClient:
    def __init__(self, text: str, confidence: float = 0.94) -> None:
        self.text: str = text
        self.confidence: float = confidence
        self.calls: list[dict[str, Any]] = []

    async def extract(
        self,
        image_data: bytes,
        *,
        metadata: dict[str, Any],
        context: str | None,
    ) -> dict[str, Any]:
        self.calls.append({"image_data": image_data, "metadata": metadata, "context": context})
        return {"text": self.text, "confidence": self.confidence}


@pytest.mark.parametrize(
    ("backend_name", "backend_class"),
    [
        ("local_vrag", LocalVRAGOCR),
        ("lighton", LightOnOCR),
        ("nemotron", NemotronOCR),
        ("glm", GLMOCR),
    ],
)
async def test_all_backends_produce_text_with_injected_fakes(
    backend_name: str,
    backend_class: type[Any],
) -> None:
    client = FakeOCRClient(f"{backend_name} extracted invoice text", confidence=0.91)
    backend = backend_class(config=RAGConfig(_env_file=None), client=client)

    result = await backend.extract(
        b"fake-image", metadata={"document_type": "image"}, context="invoice"
    )

    assert result.text == f"{backend_name} extracted invoice text"
    assert result.confidence == 0.91
    assert result.mode_used == backend_name
    result_metadata = cast(dict[str, Any], result.metadata)
    assert result_metadata["backend"] == backend_name
    assert client.calls[0]["context"] == "invoice"


def test_quality_validator_rejects_low_confidence_output() -> None:
    validator = OCRQualityValidator(threshold=0.75)
    result = OCRResult(
        text="Readable words are present but confidence is low",
        confidence=0.2,
        has_tables=False,
        tables=[],
        mode_used="lighton",
    )

    report = validator.validate(result)

    assert report.accepted is False
    assert report.score < 0.75
    assert "low_confidence:0.20" in report.reasons


def test_quality_validator_rejects_bad_markdown_table_alignment() -> None:
    validator = OCRQualityValidator(threshold=0.6)
    result = OCRResult(
        text="| A | B |\n| --- | --- |\n| one | two | three |",
        confidence=0.95,
        has_tables=True,
        tables=["| A | B |\n| --- | --- |\n| one | two | three |"],
        mode_used="nemotron",
    )

    report = validator.validate(result)

    assert report.accepted is False
    assert report.table_alignment_ok is False
    assert "table_alignment_failed" in report.reasons


async def test_disabled_or_fallback_uses_next_backend_after_quality_failure() -> None:
    config = RAGConfig(_env_file=None, rag_ocr_backend="lighton", rag_ocr_quality_threshold=0.7)
    low_quality = FakeOCRClient("bad", confidence=0.1)
    fallback = FakeOCRClient("fallback backend produced clear text", confidence=0.95)
    switcher = OCRBackendSwitcher(
        config=config,
        clients={"lighton": low_quality, "local_vrag": fallback},
        fallback_order=["local_vrag"],
    )

    result = await switcher.extract(b"fake-image", metadata={"document_type": "image"})

    assert result.text == "fallback backend produced clear text"
    assert result.mode_used == "local_vrag"
    result_metadata = cast(dict[str, Any], result.metadata)
    assert result_metadata["fallback_attempts"] == ["lighton", "local_vrag"]
    assert len(low_quality.calls) == 1
    assert len(fallback.calls) == 1


async def test_missing_dep_behavior_is_graceful_without_client() -> None:
    backend = create_ocr_backend("glm", config=RAGConfig(_env_file=None))

    result = await backend.extract(b"fake-image", metadata={"document_type": "image"})

    assert result.text == ""
    assert result.confidence == 0.0
    assert result.error == "glm_client_not_configured"
    result_metadata = cast(dict[str, Any], result.metadata)
    assert result_metadata["backend"] == "glm"


def test_auto_select_picks_expected_backend_per_document_type() -> None:
    assert select_ocr_backend("auto", metadata={"document_type": "spreadsheet"}) == "nemotron"
    assert (
        select_ocr_backend("auto", metadata={"extension": ".pdf", "is_scanned": True}) == "lighton"
    )
    assert select_ocr_backend("auto", metadata={"document_type": "image", "width": 2400}) == "glm"
    assert (
        select_ocr_backend("auto", metadata={"document_type": "image", "width": 640})
        == "local_vrag"
    )


def test_config_accepts_ocr_backend_and_quality_threshold() -> None:
    config = RAGConfig(_env_file=None, rag_ocr_backend="AUTO", rag_ocr_quality_threshold=0.72)

    assert config.rag_ocr_backend == "auto"
    assert config.rag_ocr_quality_threshold == 0.72


async def test_quality_retry_reuses_backend_before_fallback() -> None:
    class RetryingFakeClient:
        def __init__(self) -> None:
            self.calls: int = 0

        async def extract(
            self,
            image_data: bytes,
            *,
            metadata: dict[str, Any],
            context: str | None,
        ) -> dict[str, Any]:
            self.calls += 1
            if self.calls == 1:
                return {"text": "weak", "confidence": 0.1}
            return {"text": "retry produced acceptable OCR text", "confidence": 0.96}

    client = RetryingFakeClient()
    switcher = OCRBackendSwitcher(
        config=RAGConfig(_env_file=None, rag_ocr_backend="nemotron", rag_ocr_quality_threshold=0.7),
        clients={"nemotron": client},
        fallback_order=[],
        retry_limit=1,
    )

    result = await switcher.extract(b"fake-image", metadata={"has_tables": True})

    assert result.text == "retry produced acceptable OCR text"
    assert result.mode_used == "nemotron"
    result_metadata = cast(dict[str, Any], result.metadata)
    assert result_metadata["quality_attempt"] == 1
    assert result.retry_count == 1
    assert client.calls == 2


@pytest.mark.parametrize("retry_limit", [0, 1])
async def test_switcher_returns_error_when_all_quality_attempts_rejected(retry_limit) -> None:
    client = FakeOCRClient("private rejected OCR text", confidence=0.1)
    switcher = OCRBackendSwitcher(
        config=RAGConfig(_env_file=None, rag_ocr_backend="lighton", rag_ocr_quality_threshold=0.7),
        clients={"lighton": client},
        fallback_order=[],
        retry_limit=retry_limit,
    )
    result = await switcher.extract(b"image")
    assert result.error == "ocr_quality_validation_failed"
    assert result.text == ""
    assert result.tables == []
    assert not result.has_tables
    assert result.retry_count == retry_limit
    assert len(client.calls) == retry_limit + 1
    assert result.metadata["rejected_text_length"] == len(client.text)
    assert result.metadata["quality_score"] < 0.7
    assert result.metadata["quality_reasons"] == ["low_confidence:0.10"]
    assert client.text not in str(result)


async def test_switcher_accepts_valid_blank_page_without_quality_retry() -> None:
    client = FakeOCRClient("", confidence=0.0)
    switcher = OCRBackendSwitcher(
        config=RAGConfig(_env_file=None, rag_ocr_backend="lighton"),
        clients={"lighton": client},
        retry_limit=1,
    )
    result = await switcher.extract(b"image")
    assert result.error is None
    assert result.text == ""
    assert result.retry_count == 0
    assert len(client.calls) == 1

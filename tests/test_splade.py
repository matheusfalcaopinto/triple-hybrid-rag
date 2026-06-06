from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from triple_hybrid_rag.capabilities import (
    CAPABILITY_REGISTRY,
    CapabilityLifecycle,
    GateStatus,
)
from triple_hybrid_rag.config import RAGConfig

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, relative_path: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / relative_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def splade_module() -> ModuleType:
    return _load_module("focused_splade", "src/triple_hybrid_rag/retrieval/splade.py")


def _token_weights(text: str) -> dict[str, float]:
    weights: dict[str, float] = {}
    for token in text.lower().split():
        weights[token] = weights.get(token, 0.0) + 1.0
    return weights


def test_enabled_injected_model_path_is_primary(splade_module: ModuleType) -> None:
    calls: list[str] = []

    def model_fn(text: str) -> dict[str, float]:
        calls.append(text)
        return _token_weights(text)

    config = splade_module.SpladeConfig(enabled=True, encode_cache_enabled=False)
    retriever = splade_module.create_splade_retriever(config=config, model_fn=model_fn)

    retriever.index_documents(
        [
            ("doc-alpha", "alpha alpha billing"),
            ("doc-beta", "beta support"),
        ]
    )
    results = retriever.search("alpha billing", top_k=1)

    assert retriever.readiness["model_available"] is True
    assert retriever.readiness["using_fallback"] is False
    assert retriever.readiness["backend"] == "injected"
    assert results[0].doc_id == "doc-alpha"
    assert calls == ["alpha alpha billing", "beta support", "alpha billing"]


def test_disabled_retriever_uses_fallback_encoding_but_returns_no_results(
    splade_module: ModuleType,
) -> None:
    config = splade_module.SpladeConfig(enabled=False)
    encoder = splade_module.SpladeEncoder(config=config)
    encoded = encoder.encode("database configuration")
    retriever = splade_module.SpladeRetriever(config=config, encoder=encoder)

    retriever.index_documents([("doc", "database configuration guide")])

    assert encoder.readiness["using_fallback"] is True
    assert encoded.sparse_vector.dimension > 0
    assert retriever.search("database", top_k=5) == []


def test_missing_optional_model_backend_falls_back_without_model_readiness(
    splade_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class MissingBackend:
        def __init__(self, _config: Any) -> None:
            raise splade_module.SpladeBackendUnavailableError("no local model")

    monkeypatch.setattr(splade_module, "_LocalSpladeModelBackend", MissingBackend)

    encoder = splade_module.SpladeEncoder(splade_module.SpladeConfig(enabled=True))
    encoded = encoder.encode("refund policy")

    assert encoder.readiness["model_available"] is False
    assert encoder.readiness["using_fallback"] is True
    assert encoded.sparse_vector.dimension > 0


def test_encoding_cache_is_explicit_and_configurable(splade_module: ModuleType) -> None:
    calls = 0

    def model_fn(text: str) -> dict[str, float]:
        nonlocal calls
        calls += 1
        return _token_weights(text)

    cached = splade_module.SpladeEncoder(
        config=splade_module.SpladeConfig(enabled=True, encode_cache_enabled=True),
        model_fn=model_fn,
    )
    cached.encode("alpha cache")
    cached.encode("alpha cache")
    assert calls == 1

    uncached = splade_module.SpladeEncoder(
        config=splade_module.SpladeConfig(enabled=True, encode_cache_enabled=False),
        model_fn=model_fn,
    )
    uncached.encode("beta cache")
    uncached.encode("beta cache")
    assert calls == 3


def test_rag_config_maps_to_splade_config(splade_module: ModuleType) -> None:
    rag_config = RAGConfig(
        rag_splade_enabled=True,
        rag_splade_model="local/splade-test",
        rag_splade_model_cache_dir="/tmp/splade-cache",
        rag_splade_local_files_only=True,
        rag_splade_allow_fallback=False,
        rag_splade_cache_enabled=False,
        rag_splade_cache_max_entries=7,
    )

    config = splade_module.SpladeConfig.from_rag_config(rag_config)

    assert config.enabled is True
    assert config.model_name == "local/splade-test"
    assert config.model_cache_dir == "/tmp/splade-cache"
    assert config.model_local_files_only is True
    assert config.allow_fallback is False
    assert config.encode_cache_enabled is False
    assert config.encode_cache_max_entries == 7


def test_splade_capability_is_production_ready_with_evidence_metadata() -> None:
    capability = CAPABILITY_REGISTRY["splade"]
    metadata = capability.metadata or {}

    assert capability.lifecycle_state is CapabilityLifecycle.PRODUCTION_READY
    assert capability.rollback_state is CapabilityLifecycle.IMPLEMENTED_DISABLED
    assert metadata["lifecycle"] == "production_ready"
    assert metadata["eval_gate_evidence_status"] == GateStatus.PASSING.value
    assert metadata["eval_gate_evidence_source"] == "tests/test_splade.py"
    assert metadata["evidence_file"] == ".sisyphus/evidence/task-7.4-splade.txt"
    assert "fallback" in metadata["fallback_path"]


@dataclass
class _PipelineResult:
    doc_id: str
    text: str
    score: float


class _FakeSpladeRetriever:
    def search(self, query: str, top_k: int | None = None) -> list[_PipelineResult]:
        return [_PipelineResult(doc_id="splade-doc", text=query, score=0.9)][:top_k]


def test_pipeline_fuses_splade_channel_when_retriever_is_injected() -> None:
    pipeline_module = _load_module(
        "focused_enhanced_rag",
        "src/triple_hybrid_rag/pipeline/enhanced_rag.py",
    )
    config = pipeline_module.PipelineConfig(
        enable_hyde=False,
        enable_query_expansion=False,
        enable_splade=True,
        enable_reranking=False,
        enable_diversity=False,
        enable_compression=False,
        enable_caching=False,
        enable_routing=False,
        final_top_k=3,
    )
    pipeline = pipeline_module.EnhancedRAGPipeline(
        config=config,
        splade_retriever=_FakeSpladeRetriever(),
    )

    result = pipeline.retrieve("alpha retrieval", top_k=3)

    assert result.errors == []
    assert result.context.splade_results[0].doc_id == "splade-doc"
    assert result.results[0].doc_id == "splade-doc"
    assert result.total_candidates == 1

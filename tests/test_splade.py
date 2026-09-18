from __future__ import annotations

import importlib
import importlib.util
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any
from uuid import UUID, uuid4

import pytest

from triple_hybrid_rag.capabilities import (
    CAPABILITY_REGISTRY,
    CapabilityLifecycle,
    GateStatus,
)
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.evaluation.gate_binding import EvalGateBinding
from triple_hybrid_rag.retrieval.service import CanonicalRetrievalService
from triple_hybrid_rag.types import QueryPlan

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


def test_strict_encoder_reports_missing_backend_when_fallback_is_disabled(
    splade_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class MissingBackend:
        def __init__(self, _config: Any) -> None:
            raise splade_module.SpladeBackendUnavailableError("no local model")

    monkeypatch.setattr(splade_module, "_LocalSpladeModelBackend", MissingBackend)

    with pytest.raises(splade_module.SpladeBackendUnavailableError, match="no local model"):
        splade_module.SpladeEncoder(splade_module.SpladeConfig(enabled=True, allow_fallback=False))


def test_strict_encoder_reports_model_encode_failure_without_fallback(
    splade_module: ModuleType,
) -> None:
    def failing_model(_text: str) -> dict[str, float]:
        raise RuntimeError("model exploded")

    encoder = splade_module.SpladeEncoder(
        splade_module.SpladeConfig(enabled=True, allow_fallback=False),
        model_fn=failing_model,
    )

    with pytest.raises(splade_module.SpladeBackendUnavailableError, match="model encode failed"):
        encoder.encode("refund policy")


def test_reindex_replaces_sparse_postings_without_duplicate_results(
    splade_module: ModuleType,
) -> None:
    config = splade_module.SpladeConfig(enabled=True, encode_cache_enabled=False)
    retriever = splade_module.create_splade_retriever(config=config, model_fn=_token_weights)

    retriever.index_documents([("doc-a", "alpha alpha billing")])
    retriever.index_documents([("doc-b", "alpha refund")])

    assert [result.doc_id for result in retriever.search("alpha", top_k=10)] == ["doc-b"]
    assert "doc-a" not in retriever._doc_texts


def test_local_backend_uses_transformers_mlm_logits_without_downloading(
    splade_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    class FakeTensor:
        def __init__(self, data: Any) -> None:
            self.data = data

        def __mul__(self, other: FakeTensor) -> FakeTensor:
            return FakeTensor(_mul_nested(self.data, other.data))

        def __getitem__(self, index: int) -> FakeTensor:
            return FakeTensor(self.data[index])

        def detach(self) -> FakeTensor:
            return self

        def cpu(self) -> FakeTensor:
            return self

        def tolist(self) -> Any:
            return self.data

        def unsqueeze(self, dim: int) -> FakeTensor:
            assert dim == -1
            return FakeTensor([[[value] for value in row] for row in self.data])

    class FakeTorch:
        @staticmethod
        def relu(tensor: FakeTensor) -> FakeTensor:
            return FakeTensor(_map_nested(tensor.data, lambda value: max(0.0, float(value))))

        @staticmethod
        def log1p(tensor: FakeTensor) -> FakeTensor:
            import math

            return FakeTensor(_map_nested(tensor.data, math.log1p))

        @staticmethod
        def max(tensor: FakeTensor, *, dim: int) -> Any:
            assert dim == 1
            pooled = []
            for batch in tensor.data:
                vocab = len(batch[0])
                pooled.append(
                    [max(position[token] for position in batch) for token in range(vocab)]
                )
            return type("MaxResult", (), {"values": FakeTensor(pooled)})()

        @staticmethod
        def inference_mode() -> Any:
            class Context:
                def __enter__(self) -> None:
                    return None

                def __exit__(self, *_args: Any) -> None:
                    return None

            return Context()

    class FakeTokenizer:
        all_special_ids = [0]

        @classmethod
        def from_pretrained(cls, model_name: str, **kwargs: Any) -> FakeTokenizer:
            calls.append((model_name, dict(kwargs)))
            return cls()

        def __call__(self, _text: str, **_kwargs: Any) -> dict[str, FakeTensor]:
            return {"attention_mask": FakeTensor([[1, 1]])}

        def convert_ids_to_tokens(self, token_id: int) -> str:
            return {0: "[PAD]", 1: "refund", 2: "##policy"}.get(token_id, "")

    class FakeModel:
        @classmethod
        def from_pretrained(cls, model_name: str, **kwargs: Any) -> FakeModel:
            calls.append((model_name, dict(kwargs)))
            return cls()

        def eval(self) -> None:
            self.evaluated = True

        def __call__(self, **_encoded: Any) -> Any:
            return type(
                "Output",
                (),
                {"logits": FakeTensor([[[0.0, 1.0, 0.25], [0.0, 0.5, 2.0]]])},
            )()

    fake_transformers = type(
        "FakeTransformers",
        (),
        {"AutoTokenizer": FakeTokenizer, "AutoModelForMaskedLM": FakeModel},
    )()

    def fake_import(name: str) -> Any:
        if name == "torch":
            return FakeTorch
        if name == "transformers":
            return fake_transformers
        raise ImportError(name)

    monkeypatch.setattr(splade_module.importlib, "import_module", fake_import)

    backend = splade_module._LocalSpladeModelBackend(
        splade_module.SpladeConfig(
            enabled=True,
            model_name="local/splade",
            model_cache_dir="/tmp/splade-cache",
            model_local_files_only=True,
        )
    )

    weights = backend.encode("refund policy")

    assert set(weights) == {"refund", "policy"}
    assert weights["policy"] > weights["refund"]
    assert calls == [
        ("local/splade", {"local_files_only": True, "cache_dir": "/tmp/splade-cache"}),
        ("local/splade", {"local_files_only": True, "cache_dir": "/tmp/splade-cache"}),
    ]


def test_local_backend_loads_real_transformers_mlm_from_local_files_only(tmp_path: Path) -> None:
    transformers = pytest.importorskip("transformers")
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)

    vocab_tokens = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "refund",
        "policy",
        "shipping",
        "alpha",
    ]
    vocab_path = tmp_path / "vocab.txt"
    vocab_path.write_text("\n".join(vocab_tokens), encoding="utf-8")
    tokenizer = transformers.BertTokenizerFast(vocab_file=str(vocab_path), do_lower_case=True)
    model_config = transformers.BertConfig(
        vocab_size=len(vocab_tokens),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=32,
        type_vocab_size=2,
    )
    model = transformers.BertForMaskedLM(model_config)
    model.eval()
    model_dir = tmp_path / "tiny-splade-mlm"
    tokenizer.save_pretrained(model_dir)
    model.save_pretrained(model_dir)

    splade_module = importlib.import_module("triple_hybrid_rag.retrieval.splade")
    backend = splade_module._LocalSpladeModelBackend(
        splade_module.SpladeConfig(
            enabled=True,
            model_name=str(model_dir),
            model_local_files_only=True,
            allow_fallback=False,
            min_weight=0.0,
            top_k_tokens=16,
            max_length=16,
        )
    )

    first = backend.encode("refund policy shipping")
    second = backend.encode("refund policy shipping")

    assert first
    assert first == second
    assert all(isinstance(token, str) and token for token in first)
    assert all(isinstance(weight, float) and weight >= 0.0 for weight in first.values())
    assert backend.model.training is False

    missing_dir = tmp_path / "missing-model"
    with pytest.raises(splade_module.SpladeBackendUnavailableError, match="unavailable"):
        splade_module._LocalSpladeModelBackend(
            splade_module.SpladeConfig(
                enabled=True,
                model_name=str(missing_dir),
                model_local_files_only=True,
                allow_fallback=False,
            )
        )


def _map_nested(value: Any, fn: Any) -> Any:
    if isinstance(value, list):
        return [_map_nested(item, fn) for item in value]
    return fn(value)


def _mul_nested(lhs: Any, rhs: Any) -> Any:
    if isinstance(lhs, list):
        if isinstance(rhs, list) and len(rhs) == len(lhs):
            return [_mul_nested(left, right) for left, right in zip(lhs, rhs, strict=False)]
        return [_mul_nested(left, rhs) for left in lhs]
    if isinstance(rhs, list):
        if len(rhs) == 1:
            return _mul_nested(lhs, rhs[0])
        return [_mul_nested(lhs, right) for right in rhs]
    return float(lhs) * float(rhs)


class _FakeAcquire:
    def __init__(self, connection: _FakeConnection) -> None:
        self.connection = connection

    async def __aenter__(self) -> _FakeConnection:
        return self.connection

    async def __aexit__(self, *_args: Any) -> None:
        return None


class _FakePool:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.connection = _FakeConnection(rows)

    def acquire(self) -> _FakeAcquire:
        return _FakeAcquire(self.connection)


class _FakeConnection:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows
        self.calls: list[tuple[str, str, str | None]] = []

    async def fetch(self, sql: str, tenant_id: str, collection: str | None) -> list[dict[str, Any]]:
        self.calls.append((sql, tenant_id, collection))
        return [
            row
            for row in self.rows
            if row["tenant_id"] == tenant_id
            and (collection is None or row.get("collection") == collection)
        ]


def _occurrence_row(
    *,
    tenant_id: str,
    collection: str,
    child_id: UUID,
    occurrence_id: UUID,
    text: str,
) -> dict[str, Any]:
    return {
        "tenant_id": tenant_id,
        "collection": collection,
        "child_id": child_id,
        "occurrence_id": occurrence_id,
        "parent_id": uuid4(),
        "document_id": uuid4(),
        "text": text,
        "page": 1,
        "modality": "text",
        "rank": 0.0,
    }


def _gate_binding(tenant_id: str, capability_id: str) -> EvalGateBinding:
    _ = capability_id
    return EvalGateBinding(
        tenant_id=tenant_id,
        config_fingerprint="config:test",
        model_fingerprint="model:test",
        corpus_fingerprint="corpus:test",
        schema_revision="schema:test",
        code_revision="code:test",
    )


def _passing_gate(tenant_id: str, capability_id: str) -> dict[str, dict[str, object]]:
    return {
        f"eval.{capability_id}.retrieval_quality": {
            "status": GateStatus.PASSING.value,
            "metrics": {
                "ndcg@5": 1.0,
                "mrr": 1.0,
                "recall@10": 1.0,
                "p95_latency_ms": 1.0,
                "provider_calls": 0,
                "pass": True,
            },
            "metadata": {
                "tenant_id": tenant_id,
                "capability_id": capability_id,
                "config_fingerprint": "config:test",
                "model_fingerprint": "model:test",
                "corpus_fingerprint": "corpus:test",
                "schema_revision": "schema:test",
                "code_revision": "code:test",
                "required_metrics": ["ndcg", "mrr", "recall"],
                "threshold_version": "retrieval_quality.v1",
                "metric_thresholds": {"min_ndcg": 1.0, "min_mrr": 1.0, "min_recall": 1.0},
                "pass_explicit": True,
                "validation_tier": "candidate_runtime_real_provider",
                "real_provider_validation": True,
                "promotion_eligible": True,
                "controlled_degradation_detected": True,
                "feature_exercised": True,
            },
        }
    }


@pytest.mark.asyncio
async def test_canonical_splade_loads_occurrence_corpus_and_preserves_duplicate_occurrences(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service_module = importlib.import_module("triple_hybrid_rag.retrieval.service")
    splade_module = importlib.import_module("triple_hybrid_rag.retrieval.splade")
    child_id = uuid4()
    occurrence_a = uuid4()
    occurrence_b = uuid4()
    rows = [
        _occurrence_row(
            tenant_id="tenant-a",
            collection="policies",
            child_id=child_id,
            occurrence_id=occurrence_a,
            text="alpha refund",
        ),
        _occurrence_row(
            tenant_id="tenant-a",
            collection="policies",
            child_id=child_id,
            occurrence_id=occurrence_b,
            text="alpha refund",
        ),
        _occurrence_row(
            tenant_id="tenant-b",
            collection="policies",
            child_id=uuid4(),
            occurrence_id=uuid4(),
            text="alpha refund",
        ),
    ]
    pool = _FakePool(rows)

    def fake_create_splade_retriever(*, config: Any) -> Any:
        return splade_module.create_splade_retriever(config=config, model_fn=_token_weights)

    monkeypatch.setattr(
        service_module, "create_splade_retriever", fake_create_splade_retriever, raising=False
    )

    service = CanonicalRetrievalService(
        config=RAGConfig(
            rag_lexical_enabled=False,
            rag_semantic_enabled=False,
            rag_graph_enabled=False,
            rag_splade_enabled=True,
            rag_splade_allow_fallback=True,
        ),
        pool=pool,
        eval_gate_status=_passing_gate("tenant-a", "splade"),
    )

    results = await service._lexical_candidates(
        QueryPlan(original_query="alpha", keywords=["alpha"], lexical_top_k=10),
        "alpha",
        [],
        "tenant-a",
        "policies",
        eval_gate_binding=_gate_binding("tenant-a", "splade"),
    )
    tenant_b_results = await service._lexical_candidates(
        QueryPlan(original_query="alpha", keywords=["alpha"], lexical_top_k=10),
        "alpha",
        [],
        "tenant-b",
        "policies",
        eval_gate_binding=_gate_binding("tenant-b", "splade"),
    )
    other_collection_results = await service._lexical_candidates(
        QueryPlan(original_query="alpha", keywords=["alpha"], lexical_top_k=10),
        "alpha",
        [],
        "tenant-a",
        "other",
        eval_gate_binding=_gate_binding("tenant-a", "splade"),
    )

    assert {result.occurrence_id for result in results} == {occurrence_a, occurrence_b}
    assert all(result.chunk_id == child_id for result in results)
    assert all(result.metadata["candidate_channel"] == "sparse" for result in results)
    assert all("splade_using_fallback" in result.metadata for result in results)
    assert tenant_b_results == []
    assert other_collection_results == []
    assert all("rag_retrieval_occurrences" in call[0] for call in pool.connection.calls)


@pytest.mark.asyncio
async def test_canonical_sparse_flags_off_do_not_load_corpus_or_construct_provider() -> None:
    pool = _FakePool([])
    service = CanonicalRetrievalService(
        config=RAGConfig(
            rag_lexical_enabled=False,
            rag_semantic_enabled=False,
            rag_graph_enabled=False,
            rag_bm25_enabled=False,
            rag_splade_enabled=False,
        ),
        pool=pool,
    )

    results = await service._lexical_candidates(
        QueryPlan(original_query="alpha", keywords=["alpha"], lexical_top_k=10),
        "alpha",
        [],
        "tenant-a",
        "policies",
    )

    assert results == []
    assert pool.connection.calls == []


@pytest.mark.asyncio
async def test_canonical_splade_strict_backend_failure_propagates() -> None:
    service = CanonicalRetrievalService(
        config=RAGConfig(
            rag_lexical_enabled=False,
            rag_semantic_enabled=False,
            rag_graph_enabled=False,
            rag_splade_enabled=True,
            rag_splade_allow_fallback=False,
        ),
        pool=_FakePool(
            [
                _occurrence_row(
                    tenant_id="tenant-a",
                    collection="policies",
                    child_id=uuid4(),
                    occurrence_id=uuid4(),
                    text="alpha refund",
                )
            ]
        ),
        eval_gate_status=_passing_gate("tenant-a", "splade"),
    )
    splade_module = importlib.import_module("triple_hybrid_rag.retrieval.splade")

    with pytest.raises(splade_module.SpladeBackendUnavailableError):
        await service._lexical_candidates(
            QueryPlan(original_query="alpha", keywords=["alpha"], lexical_top_k=10),
            "alpha",
            [],
            "tenant-a",
            "policies",
            eval_gate_binding=_gate_binding("tenant-a", "splade"),
        )


class _FakeBM25Okapi:
    def __init__(self, corpus: list[list[str]]) -> None:
        self.corpus = corpus

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        return [float(sum(tokens.count(token) for token in query_tokens)) for tokens in self.corpus]


@pytest.mark.asyncio
async def test_canonical_bm25_backend_loads_occurrences_when_selected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stores_module = importlib.import_module("triple_hybrid_rag.retrieval.stores")
    monkeypatch.setattr(stores_module, "_load_bm25_factory", lambda: _FakeBM25Okapi)
    child_id = uuid4()
    occurrence_a = uuid4()
    occurrence_b = uuid4()
    pool = _FakePool(
        [
            _occurrence_row(
                tenant_id="tenant-a",
                collection="policies",
                child_id=child_id,
                occurrence_id=occurrence_a,
                text="refund refund shipping",
            ),
            _occurrence_row(
                tenant_id="tenant-a",
                collection="policies",
                child_id=child_id,
                occurrence_id=occurrence_b,
                text="refund shipping",
            ),
        ]
    )
    service = CanonicalRetrievalService(
        config=RAGConfig(
            rag_lexical_enabled=False,
            rag_semantic_enabled=False,
            rag_graph_enabled=False,
            rag_bm25_enabled=True,
            rag_lexical_store_provider="bm25",
        ),
        pool=pool,
        eval_gate_status=_passing_gate("tenant-a", "bm25"),
    )

    results = await service._lexical_candidates(
        QueryPlan(original_query="refund", keywords=["refund"], lexical_top_k=10),
        "refund",
        [],
        "tenant-a",
        "policies",
        eval_gate_binding=_gate_binding("tenant-a", "bm25"),
    )

    assert [result.occurrence_id for result in results] == [occurrence_a, occurrence_b]
    assert all(result.chunk_id == child_id for result in results)
    assert all(result.metadata["candidate_channel"] == "bm25" for result in results)
    assert results[0].lexical_score > results[1].lexical_score

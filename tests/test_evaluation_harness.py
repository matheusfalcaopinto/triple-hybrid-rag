"""Tests for the deterministic Task-22 evaluation harness and release gates."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from uuid import NAMESPACE_URL, UUID, uuid5

import pytest

import triple_hybrid_rag.evaluation.gate_binding as gate_binding
from triple_hybrid_rag.capabilities import (
    CAPABILITY_REGISTRY,
    GateStatus,
    eval_gate_status_from_records,
    resolve_capability,
)
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.evaluation.gate_binding import (
    EvalGateBinding,
    build_eval_gate_binding,
    code_revision,
    schema_revision,
)
from triple_hybrid_rag.evaluation.harness import (
    EvalGateRecord,
    RegressionTestRunner,
    assert_controlled_degradation_detected,
    assert_no_regression,
    latest_gate_status,
    persist_eval_gate_record,
    publish_eval_gate,
    published_eval_gates,
    run_eval_suite,
    run_feature_eval,
    run_fixture_smoke_eval,
)
from triple_hybrid_rag.evaluation.runtime_runner import (
    RuntimeEvalCase,
    RuntimeFeatureEvalContext,
    RuntimeMetricThresholds,
    RuntimeServiceFactoryContext,
    runtime_cases_revision,
)
from triple_hybrid_rag.retrieval.caching import CacheConfig, CacheStrategy, QueryCache
from triple_hybrid_rag.retrieval.service import CanonicalRetrievalService
from triple_hybrid_rag.types import Modality, QueryPlan, SearchChannel, SearchResult

RETRIEVAL_CORPUS_DIR = Path(__file__).resolve().parent / "fixtures" / "retrieval_corpus"


def _gate_binding(capability_id: str = "default") -> EvalGateBinding:
    _ = capability_id
    return EvalGateBinding(
        tenant_id="default",
        config_fingerprint="config:test",
        model_fingerprint="model:test",
        corpus_fingerprint="corpus:test",
        schema_revision="schema:test",
        code_revision="code:test",
    )


def _promotion_gate_record(
    capability_id: str,
    gate_id: str,
    *,
    binding: EvalGateBinding | None = None,
) -> dict[str, dict[str, object]]:
    binding = binding or _gate_binding(capability_id)
    return {
        gate_id: {
            "status": GateStatus.PASSING.value,
            "metrics": {
                "ndcg@5": 1.0,
                "mrr": 1.0,
                "recall@10": 1.0,
                "p95_latency_ms": 1.0,
                "provider_calls": 1,
                "pass": True,
            },
            "metadata": {
                "tenant_id": binding.tenant_id,
                "capability_id": capability_id,
                "config_fingerprint": binding.config_fingerprint,
                "model_fingerprint": binding.model_fingerprint,
                "corpus_fingerprint": binding.corpus_fingerprint,
                "schema_revision": binding.schema_revision,
                "code_revision": binding.code_revision,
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


def _load_fixture_module(module_name: str, filename: str) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, RETRIEVAL_CORPUS_DIR / filename)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


class _RuntimePlanner:
    async def plan(self, query: str) -> QueryPlan:
        return QueryPlan(
            original_query=query,
            keywords=query.split(),
            semantic_query_text=query,
            lexical_top_k=0,
            semantic_top_k=10,
            graph_top_k=0,
            requires_graph=False,
            weights={"lexical": 0.0, "semantic": 1.0, "graph": 0.0},
        )

    def plan_advanced(self, _query: str) -> Any:
        class _EnabledRoute:
            enabled = True
            candidate_cap = 10
            rerank_cap = 10
            max_depth = 0
            max_paths = 0

        class _DisabledRoute:
            enabled = False
            candidate_cap = 0
            rerank_cap = 0
            max_depth = 0
            max_paths = 0

        class _Plan:
            routes = {
                "dense": _EnabledRoute(),
                "sparse": _DisabledRoute(),
                "graph": _DisabledRoute(),
            }
            max_cost = 0.0
            max_latency_ms = 500

            def to_dict(self) -> dict[str, Any]:
                return {"routes": {"dense": {"enabled": True}}}

        return _Plan()


class _RuntimeHydeGenerator:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def generate(self, query: str, *, intent: str) -> str:
        self.calls.append(f"{intent}:{query}")
        return f"hyde:{query}"


def _runtime_result(doc_id: str, text: str, *, score: float = 1.0) -> SearchResult:
    result = SearchResult(
        chunk_id=uuid5(NAMESPACE_URL, f"test-runtime-chunk:{doc_id}"),
        parent_id=uuid5(NAMESPACE_URL, f"test-runtime-parent:{doc_id}"),
        document_id=uuid5(NAMESPACE_URL, f"test-runtime-document:{doc_id}"),
        text=text,
        modality=Modality.TEXT,
        source_channel=SearchChannel.SEMANTIC,
        metadata={"fixture_doc_id": doc_id},
    )
    result.semantic_score = score
    result.rrf_score = score
    result.final_score = score
    return result


def _hyde_runtime_context(generator: _RuntimeHydeGenerator) -> RuntimeFeatureEvalContext:
    cases = (
        RuntimeEvalCase(
            query="alpha policy",
            relevance_judgments={"doc-alpha": 1.0, "doc-shared": 0.5},
        ),
    )
    config = RAGConfig(
        rag_hyde_enabled=True,
        rag_lexical_enabled=False,
        rag_semantic_enabled=True,
        rag_graph_enabled=False,
        rag_rerank_enabled=False,
        rag_denoise_enabled=False,
        rag_safety_threshold=0.0,
        rag_runtime_max_total_candidates=10,
        rag_runtime_max_candidates_per_route=10,
        rag_runtime_max_rerank_candidates=10,
        rag_final_top_k=10,
    )

    service_binding = build_eval_gate_binding(
        config=config,
        tenant_id="eval-tenant",
        corpus_id="canonical_retrieval_corpus",
        corpus_revision=1,
    )
    context_binding = build_eval_gate_binding(
        config=config,
        tenant_id="eval-tenant",
        corpus_id="explicit-runtime-cases",
        corpus_revision=runtime_cases_revision(cases),
    )

    last_generator_call_count = 0

    def provider_call_counter(
        _branch: RuntimeServiceFactoryContext, _request: Any, _response: Any
    ) -> int:
        nonlocal last_generator_call_count
        previous = last_generator_call_count
        current = len(generator.calls)
        last_generator_call_count = current
        return current - previous

    def service_factory(context: RuntimeServiceFactoryContext) -> CanonicalRetrievalService:
        async def semantic_search(query: str, top_k: int = 10) -> list[SearchResult]:
            if context.degraded:
                return [_runtime_result("doc-wrong", "unrelated policy", score=1.0)]
            if query.startswith("hyde:"):
                return [
                    _runtime_result("doc-alpha", "alpha policy evidence", score=1.0),
                    _runtime_result("doc-shared", "shared alpha detail", score=0.9),
                ][:top_k]
            return [_runtime_result("doc-wrong", "original query was not enhanced", score=1.0)]

        return CanonicalRetrievalService(
            config=context.config,
            query_planner=cast(Any, _RuntimePlanner()),
            hyde_generator=generator,
            semantic_search_fn=semantic_search,
            eval_gate_status=_promotion_gate_record(
                "hyde",
                "eval.hyde.retrieval_quality",
                binding=service_binding,
            ),
            corpus_revision_reader=lambda _pool, _tenant_id: 1,
        )

    return RuntimeFeatureEvalContext(
        capability_id="hyde",
        config=config,
        tenant_id="eval-tenant",
        collection="runtime-cases",
        cases=cases,
        service_factory=service_factory,
        thresholds=RuntimeMetricThresholds(min_ndcg=0.99, min_mrr=1.0, min_recall=1.0),
        provider_call_counter=provider_call_counter,
        eval_gate_binding=context_binding,
    )


class _MinimalRuntimeService:
    def __init__(self, context: RuntimeServiceFactoryContext) -> None:
        self.context = context

    async def retrieve(self, request: Any) -> Any:
        del request

        class _Response:
            results = (
                [_runtime_result("doc-wrong", "unrelated policy evidence")]
                if self.context.degraded
                else [_runtime_result("doc-alpha", "alpha policy evidence")]
            )
            total_duration_ms = 1.0
            metadata = {
                "trace": {
                    "stages": ("hyde",),
                    "enhancement_status": {"hyde": {"enabled": True}},
                },
                "runtime_metrics": {"provider_calls": 0},
            }

        return _Response()

    async def close(self) -> None:
        return None


class _ProviderCallRuntimeService:
    def __init__(
        self,
        context: RuntimeServiceFactoryContext,
        *,
        provider_call_counts: Mapping[bool, tuple[Mapping[str, Any], ...]],
    ) -> None:
        self.context = context
        self.provider_call_counts = provider_call_counts
        self.index = 0

    async def retrieve(self, request: Any) -> Any:
        del request
        observations = self.provider_call_counts[self.context.degraded]
        metadata = observations[self.index]
        self.index += 1

        class _Response:
            results = (
                [_runtime_result("doc-wrong", "unrelated policy evidence")]
                if self.context.degraded
                else [_runtime_result("doc-alpha", "alpha policy evidence")]
            )
            total_duration_ms = 1.0

        response = _Response()
        response.metadata = {
            "trace": {
                "stages": ("hyde",),
                "enhancement_status": {"hyde": {"enabled": True}},
            },
            **dict(metadata),
        }
        return response

    async def close(self) -> None:
        return None


class _AsyncAcquire:
    def __init__(self, connection: Any) -> None:
        self.connection = connection

    async def __aenter__(self) -> Any:
        return self.connection

    async def __aexit__(self, *_exc: object) -> None:
        return None


class _CanonicalCachePool:
    def __init__(self, *, document_id: UUID, text: str) -> None:
        self.document_id = document_id
        self.child_id = uuid5(NAMESPACE_URL, f"{document_id}:child")
        self.parent_id = uuid5(NAMESPACE_URL, f"{document_id}:parent")
        self.text = text

    def acquire(self, **_kwargs: Any) -> _AsyncAcquire:
        return _AsyncAcquire(self)

    async def execute(self, *_args: Any) -> None:
        return None

    async def fetch(self, sql: str, *_args: Any) -> list[dict[str, Any]]:
        if "rag_semantic_search" in sql:
            return [
                {
                    "child_id": self.child_id,
                    "parent_id": self.parent_id,
                    "document_id": self.document_id,
                    "text": self.text,
                    "similarity": 0.95,
                    "modality": "text",
                }
            ]
        if "rag_parent_chunks" in sql:
            return [
                {
                    "id": self.parent_id,
                    "text": self.text,
                    "page_start": 1,
                    "page_end": 1,
                    "section_heading": "cached fixture",
                }
            ]
        return []


class _CanonicalCacheEmbedder:
    def __init__(self, calls: dict[bool, int], *, degraded: bool) -> None:
        self.calls = calls
        self.degraded = degraded

    async def embed_query(self, _query: str) -> list[float]:
        self.calls[self.degraded] += 1
        return [0.1] * 1024


def _provider_call_runtime_context(
    provider_call_counts: Mapping[bool, tuple[Mapping[str, Any], ...]],
    *,
    real_provider_validation: bool = False,
) -> RuntimeFeatureEvalContext:
    cases = (
        RuntimeEvalCase(query="alpha policy", relevance_judgments={"doc-alpha": 1.0}),
        RuntimeEvalCase(query="beta policy", relevance_judgments={"doc-alpha": 1.0}),
    )

    def service_factory(context: RuntimeServiceFactoryContext) -> _ProviderCallRuntimeService:
        return _ProviderCallRuntimeService(context, provider_call_counts=provider_call_counts)

    return RuntimeFeatureEvalContext(
        capability_id="multi_stage_rerank",
        config=RAGConfig(  # type: ignore[call-arg]
            _env_file=None,
            rag_hyde_enabled=False,
            rag_lexical_enabled=True,
            rag_semantic_enabled=False,
            rag_graph_enabled=False,
            rag_rerank_enabled=False,
            rag_denoise_enabled=False,
            rag_safety_threshold=0.0,
        ),
        tenant_id="eval-tenant",
        collection="runtime-cases",
        cases=cases,
        service_factory=service_factory,
        thresholds=RuntimeMetricThresholds(min_ndcg=1.0, min_mrr=1.0, min_recall=1.0),
        feature_trace_validator=lambda _capability_id, _results: True,
        real_provider_validation=real_provider_validation,
    )


def _minimal_runtime_context(
    calls: list[RuntimeServiceFactoryContext], *, config: RAGConfig | None = None
) -> RuntimeFeatureEvalContext:
    effective_config = config or RAGConfig(  # type: ignore[call-arg]
        _env_file=None,
        rag_hyde_enabled=False,
        rag_lexical_enabled=True,
        rag_semantic_enabled=False,
        rag_graph_enabled=False,
        rag_rerank_enabled=False,
        rag_denoise_enabled=False,
        rag_safety_threshold=0.0,
    )

    def service_factory(context: RuntimeServiceFactoryContext) -> _MinimalRuntimeService:
        calls.append(context)
        return _MinimalRuntimeService(context)

    return RuntimeFeatureEvalContext(
        capability_id="hyde",
        config=effective_config,
        tenant_id="eval-tenant",
        collection="runtime-cases",
        cases=(RuntimeEvalCase(query="alpha policy", relevance_judgments={"doc-alpha": 1.0}),),
        service_factory=service_factory,
        thresholds=RuntimeMetricThresholds(min_ndcg=1.0, min_mrr=1.0, min_recall=1.0),
        feature_trace_validator=lambda _capability_id, _results: True,
    )


def _bound_minimal_runtime_context(
    calls: list[RuntimeServiceFactoryContext],
    *,
    config: RAGConfig | None = None,
    corpus_id: str = "explicit-runtime-cases",
    corpus_revision: str | int | None = None,
    corpus_dir: Path | None = None,
) -> RuntimeFeatureEvalContext:
    context = _minimal_runtime_context(calls, config=config)
    context = replace(
        context,
        corpus_id=corpus_id,
        corpus_revision=corpus_revision,
        corpus_dir=corpus_dir,
    )
    cases = context.normalized_cases()
    binding = build_eval_gate_binding(
        config=context.config,
        tenant_id=context.tenant_id,
        corpus_id=context.corpus_id,
        corpus_revision=context.corpus_revision_for_binding(cases),
        corpus_dir=context.corpus_dir,
    )
    return replace(context, eval_gate_binding=binding)


def test_run_feature_eval_accepts_binding_for_declared_real_corpus_context() -> None:
    calls: list[RuntimeServiceFactoryContext] = []
    context = _bound_minimal_runtime_context(
        calls,
        corpus_id="canonical_retrieval_corpus",
        corpus_revision=1,
    )

    metrics = run_feature_eval("hyde", {}, runtime_context=context)

    assert metrics["pass"] is True
    assert metrics["corpus_version"] == "canonical_retrieval_corpus"
    assert metrics["corpus_revision"] == "1"
    assert len(calls) == 2


def test_run_feature_eval_rejects_synthetic_promotion_before_runtime_calls_or_publish() -> None:
    calls: list[RuntimeServiceFactoryContext] = []
    context = replace(
        _bound_minimal_runtime_context(calls),
        promotion_eligible=True,
        real_provider_validation=False,
    )
    before = len(published_eval_gates())

    with pytest.raises(
        ValueError, match="Promotion-eligible runtime eval requires real provider validation"
    ):
        run_feature_eval("hyde", {}, runtime_context=context)

    assert calls == []
    assert len(published_eval_gates()) == before


def test_run_feature_eval_rejects_named_corpus_without_revision_or_dir_before_runtime_calls() -> (
    None
):
    calls: list[RuntimeServiceFactoryContext] = []
    context = replace(
        _minimal_runtime_context(calls),
        corpus_id="canonical_retrieval_corpus",
    )

    with pytest.raises(ValueError, match="corpus_revision or corpus_dir"):
        run_feature_eval("hyde", {}, runtime_context=context)

    assert calls == []


def test_run_feature_eval_rejects_empty_named_corpus_revision_before_runtime_calls() -> None:
    calls: list[RuntimeServiceFactoryContext] = []
    context = replace(
        _minimal_runtime_context(calls),
        corpus_id="canonical_retrieval_corpus",
        corpus_revision="",
    )

    with pytest.raises(ValueError, match="corpus_revision must be a non-empty string"):
        run_feature_eval("hyde", {}, runtime_context=context)

    assert calls == []


def test_run_feature_eval_rejects_changed_named_corpus_dir_before_runtime_calls(
    tmp_path: Path,
) -> None:
    calls: list[RuntimeServiceFactoryContext] = []
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "doc.txt").write_text("original corpus", encoding="utf-8")
    context = _bound_minimal_runtime_context(
        calls,
        corpus_id="canonical_retrieval_corpus",
        corpus_dir=corpus_dir,
    )
    (corpus_dir / "doc.txt").write_text("changed corpus", encoding="utf-8")

    with pytest.raises(ValueError, match="corpus_fingerprint"):
        run_feature_eval("hyde", {}, runtime_context=context)

    assert calls == []


def test_run_feature_eval_rejects_runtime_case_corpus_mutation_before_runtime_calls() -> None:
    calls: list[RuntimeServiceFactoryContext] = []
    context = _bound_minimal_runtime_context(calls)
    mutated = replace(
        context,
        cases=(RuntimeEvalCase(query="changed policy", relevance_judgments={"doc-alpha": 1.0}),),
    )

    with pytest.raises(ValueError, match="corpus_fingerprint"):
        run_feature_eval("hyde", {}, runtime_context=mutated)

    assert calls == []


def test_run_feature_eval_rejects_declared_corpus_revision_mutation_before_runtime_calls() -> None:
    calls: list[RuntimeServiceFactoryContext] = []
    context = _bound_minimal_runtime_context(
        calls,
        corpus_id="canonical_retrieval_corpus",
        corpus_revision=1,
    )

    with pytest.raises(ValueError, match="corpus_fingerprint"):
        run_feature_eval("hyde", {}, runtime_context=replace(context, corpus_revision=2))

    assert calls == []


def test_run_feature_eval_rejects_stale_schema_or_code_binding_before_runtime_calls() -> None:
    calls: list[RuntimeServiceFactoryContext] = []
    context = _bound_minimal_runtime_context(calls)

    with pytest.raises(ValueError, match="schema_revision"):
        run_feature_eval(
            "hyde",
            {},
            runtime_context=replace(
                context,
                eval_gate_binding=replace(
                    context.eval_gate_binding, schema_revision="schema:stale"
                ),
            ),
        )
    with pytest.raises(ValueError, match="code_revision"):
        run_feature_eval(
            "hyde",
            {},
            runtime_context=replace(
                context,
                eval_gate_binding=replace(context.eval_gate_binding, code_revision="code:stale"),
            ),
        )

    assert calls == []


def test_smoke_eval_emits_required_metrics_and_sections() -> None:
    result = run_eval_suite("smoke", no_network=True)
    payload = result.to_dict()

    assert payload["pass"] is True
    assert payload["metrics"]["recall_at_k"] == 1.0
    assert payload["metrics"]["ndcg_at_10"] == 1.0
    assert payload["metrics"]["mrr"] == 1.0
    assert payload["metrics"]["citation_precision"] == 1.0
    assert payload["metrics"]["abstention_rate"] == 0.0
    assert payload["metrics"]["p95_latency_ms"] <= 50.0

    assert {
        "parsing",
        "retrieval",
        "graph",
        "information_extraction",
        "citation_precision",
        "generation_faithfulness",
        "latency",
        "cost",
        "security_regressions",
    }.issubset(payload["sections"])


def test_eval_suite_script_writes_json_metrics(tmp_path: Path) -> None:
    output_path = tmp_path / "eval-smoke.json"

    completed = subprocess.run(
        [
            sys.executable,
            "scripts/run_eval_suite.py",
            "--suite",
            "smoke",
            "--no-network",
            "--output",
            str(output_path),
        ],
        check=False,
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["pass"] is True
    assert payload["metrics"]["citation_precision"] == 1.0


def test_retrieval_corpus_shape_and_ground_truth_are_auditable() -> None:
    ingest_corpus = _load_fixture_module("retrieval_ingest_corpus_test", "ingest_corpus.py")

    documents = ingest_corpus.load_documents()
    queries = ingest_corpus.load_queries()
    ingest_corpus.validate_corpus(documents, queries)

    assert len(documents) == 50
    assert len(queries) == 25
    assert {doc["topic"] for doc in documents} == {
        "science",
        "history",
        "technology",
        "law",
        "medicine",
    }
    assert all(doc["metadata"]["anchor_position"] == "sentence_2" for doc in documents)
    assert all(len(query["relevance_judgments"]) == 2 for query in queries)


def test_retrieval_corpus_baseline_metrics_match_recorded_scores() -> None:
    eval_corpus = _load_fixture_module("retrieval_eval_corpus_test", "eval_corpus.py")
    baseline = json.loads((RETRIEVAL_CORPUS_DIR / "baseline_scores.json").read_text())

    result = eval_corpus.evaluate_corpus()

    assert result["document_count"] == 50
    assert result["query_count"] == 25
    assert result["metrics"] == baseline["metrics"]
    assert result["metrics"]["ndcg@5"] > 0.5
    assert result["metrics"]["mrr"] > 0.6
    assert result["metrics"]["recall@10"] > 0.7


def test_fixture_smoke_eval_is_separate_from_candidate_runtime() -> None:
    metrics = run_fixture_smoke_eval(RETRIEVAL_CORPUS_DIR)

    assert metrics["retriever"] == "local_token_overlap_v1"
    assert metrics["evaluation_mode"] == "fixture_smoke"
    assert metrics["validation_tier"] == "fixture_smoke"
    assert metrics["real_provider_validation"] is False
    assert metrics["promotion_eligible"] is False
    assert metrics["pass"] is True


def test_regression_runner_returns_canonical_runtime_metrics() -> None:
    runner = RegressionTestRunner(corpus_dir=RETRIEVAL_CORPUS_DIR)

    metrics = runner.run()

    assert metrics["document_count"] == 50
    assert metrics["query_count"] == 25
    assert metrics["retriever"] == "canonical_retrieval_service"
    assert metrics["evaluation_mode"] == "canonical_runtime"
    assert metrics["controlled_degradation_detected"] is True
    assert metrics["validation_tier"] == "candidate_runtime_synthetic"
    assert metrics["real_provider_validation"] is False
    assert metrics["promotion_eligible"] is False
    assert metrics["ndcg@5"] == 1.0
    assert metrics["mrr"] == 1.0
    assert metrics["recall@10"] == 1.0
    assert metrics["pass"] is True


def test_default_corpus_dir_falls_back_to_packaged_resource_without_checkout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import triple_hybrid_rag.evaluation.harness as harness

    package = tmp_path / "installed" / "triple_hybrid_rag"
    corpus = package / "resources" / "retrieval_corpus"
    shutil.copytree(
        RETRIEVAL_CORPUS_DIR, corpus, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    monkeypatch.setattr(harness, "__file__", str(package / "evaluation" / "harness.py"))

    assert harness._default_corpus_dir() == corpus
    fixture = harness.run_fixture_smoke_eval()
    assert fixture["pass"] is True
    assert fixture["evaluation_mode"] == "fixture_smoke"
    assert fixture["promotion_eligible"] is False
    candidate = harness.RegressionTestRunner().run()
    assert candidate["pass"] is True
    assert candidate["controlled_degradation_detected"] is True
    assert candidate["promotion_eligible"] is False


def test_regression_runner_rejects_missing_corpus(tmp_path: Path) -> None:
    runner = RegressionTestRunner(corpus_dir=tmp_path)

    with pytest.raises(FileNotFoundError, match="Retrieval corpus is missing"):
        _ = runner.run()


def test_run_feature_eval_requires_explicit_runtime_context() -> None:
    before = len(published_eval_gates())

    with pytest.raises(ValueError, match="explicit runtime_context"):
        run_feature_eval("hyde", {"rag_hyde_enabled": "true"})

    assert len(published_eval_gates()) == before


def test_run_feature_eval_hyde_exercises_runtime_and_publishes_gate() -> None:
    generator = _RuntimeHydeGenerator()

    metrics = run_feature_eval(
        "hyde",
        {"rag_hyde_enabled": True},
        runtime_context=_hyde_runtime_context(generator),
    )

    assert metrics["ndcg@5"] == 1.0
    assert metrics["mrr"] == 1.0
    assert metrics["recall@10"] == 1.0
    assert metrics["feature_exercised"] is True
    assert metrics["controlled_degradation_detected"] is True
    degraded_metrics = metrics["degraded_metrics"]
    assert isinstance(degraded_metrics, Mapping)
    assert degraded_metrics == {
        "ndcg@5": 0.0,
        "mrr": 0.0,
        "recall@10": 0.0,
        "p95_latency_ms": degraded_metrics["p95_latency_ms"],
        "provider_calls_counted": True,
        "provider_calls": 1,
    }
    assert metrics["provider_calls_counted"] is True
    assert metrics["provider_calls"] == 1
    assert metrics["promotion_eligible"] is False
    assert generator.calls == ["general:alpha policy", "general:alpha policy"]
    assert latest_gate_status(published_eval_gates())["eval.hyde.retrieval_quality"] == "passing"


def test_run_feature_eval_applies_validated_overrides_to_effective_context() -> None:
    calls: list[RuntimeServiceFactoryContext] = []
    original_config = RAGConfig(  # type: ignore[call-arg]
        _env_file=None,
        rag_hyde_enabled=False,
        rag_lexical_enabled=True,
        rag_semantic_enabled=False,
        rag_graph_enabled=False,
        rag_rerank_enabled=False,
        rag_denoise_enabled=False,
        rag_safety_threshold=0.0,
    )

    metrics = run_feature_eval(
        "hyde",
        {"rag_hyde_enabled": True, "rag_lexical_enabled": False},
        runtime_context=_minimal_runtime_context(calls, config=original_config),
    )

    assert metrics["pass"] is True
    degraded_metrics = metrics["degraded_metrics"]
    assert isinstance(degraded_metrics, Mapping)
    assert degraded_metrics["ndcg@5"] == 0.0
    assert len(calls) == 2
    assert calls[0].config.rag_hyde_enabled is True
    assert calls[0].config.rag_lexical_enabled is False
    assert calls[1].config.rag_hyde_enabled is True
    assert original_config.rag_hyde_enabled is False
    assert original_config.rag_lexical_enabled is True


def test_run_feature_eval_reports_max_provider_calls_per_request_not_dataset_sum() -> None:
    metrics = run_feature_eval(
        "multi_stage_rerank",
        {},
        runtime_context=_provider_call_runtime_context(
            {
                False: (
                    {"runtime_metrics": {"provider_calls": 1}},
                    {"runtime_metrics": {"provider_calls": 2}},
                ),
                True: (
                    {"runtime_metrics": {"provider_calls": 0}},
                    {"runtime_metrics": {"provider_calls": 1}},
                ),
            }
        ),
    )

    assert metrics["provider_calls_counted"] is True
    assert metrics["provider_calls"] == 2
    degraded_metrics = metrics["degraded_metrics"]
    assert isinstance(degraded_metrics, Mapping)
    assert degraded_metrics["provider_calls_counted"] is True
    assert degraded_metrics["provider_calls"] == 1


def test_run_feature_eval_accepts_provider_call_counter_zero_for_cached_request() -> None:
    observed = iter([1, 0, 0, 0])

    def provider_call_counter(
        _context: RuntimeServiceFactoryContext, _request: Any, _response: Any
    ) -> int:
        return next(observed)

    context = replace(
        _provider_call_runtime_context(
            {
                False: (
                    {"runtime_metrics": {"provider_calls": 999}},
                    {"budget": {"usage": {"llm_calls": 9, "api_calls": 9}}},
                ),
                True: (
                    {"runtime_metrics": {"provider_calls": 999}},
                    {"runtime_metrics": {"provider_calls": 999}},
                ),
            },
            real_provider_validation=True,
        ),
        provider_call_counter=provider_call_counter,
    )

    metrics = run_feature_eval("multi_stage_rerank", {}, runtime_context=context)

    assert metrics["provider_calls_counted"] is True
    assert metrics["provider_calls"] == 1


def test_run_feature_eval_rejects_budget_usage_as_provider_call_proof_for_real_runtime() -> None:
    with pytest.raises(ValueError, match="provider-call metrics for every request"):
        run_feature_eval(
            "multi_stage_rerank",
            {},
            runtime_context=_provider_call_runtime_context(
                {
                    False: (
                        {"budget": {"usage": {"llm_calls": 1, "api_calls": 0}}},
                        {"budget": {"usage": {"llm_calls": 1, "api_calls": 1}}},
                    ),
                    True: (
                        {"runtime_metrics": {"provider_calls": 0}},
                        {"runtime_metrics": {"provider_calls": 0}},
                    ),
                },
                real_provider_validation=True,
            ),
        )


def test_run_feature_eval_counts_actual_canonical_cache_embedder_delta() -> None:
    good_document_id = uuid5(NAMESPACE_URL, "runtime-cache:good")
    bad_document_id = uuid5(NAMESPACE_URL, "runtime-cache:bad")
    embedder_calls = {False: 0, True: 0}
    consumed_calls = {False: 0, True: 0}

    config = RAGConfig(  # type: ignore[call-arg]
        _env_file=None,
        rag_config_toml_path="",
        rag_embedding_index_mode="legacy",
        rag_hyde_enabled=False,
        rag_lexical_enabled=False,
        rag_semantic_enabled=True,
        rag_graph_enabled=False,
        rag_rerank_enabled=False,
        rag_query_planner_enabled=False,
        rag_context_compression_enabled=False,
        rag_diversity_enabled=False,
        rag_denoise_enabled=False,
        rag_safety_threshold=0.0,
        rag_final_top_k=10,
    )

    def service_factory(context: RuntimeServiceFactoryContext) -> CanonicalRetrievalService:
        document_id = bad_document_id if context.degraded else good_document_id
        return CanonicalRetrievalService(
            config=context.config,
            pool=_CanonicalCachePool(document_id=document_id, text="cached semantic evidence"),
            embedder=_CanonicalCacheEmbedder(embedder_calls, degraded=context.degraded),
            cache=QueryCache(CacheConfig(strategy=CacheStrategy.EXACT)),
            corpus_revision_reader=lambda _pool, _tenant_id: 1,
        )

    def provider_call_counter(
        branch: RuntimeServiceFactoryContext, _request: Any, _response: Any
    ) -> int:
        current = embedder_calls[branch.degraded]
        previous = consumed_calls[branch.degraded]
        consumed_calls[branch.degraded] = current
        return current - previous

    context = RuntimeFeatureEvalContext(
        capability_id="multi_stage_rerank",
        config=config,
        tenant_id="eval-tenant",
        collection="runtime-cases",
        cases=(
            RuntimeEvalCase(
                query="repeat semantic cache",
                relevance_judgments={str(good_document_id): 1.0},
            ),
            RuntimeEvalCase(
                query="repeat semantic cache",
                relevance_judgments={str(good_document_id): 1.0},
            ),
        ),
        service_factory=service_factory,
        degraded_service_factory=service_factory,
        thresholds=RuntimeMetricThresholds(min_ndcg=1.0, min_mrr=1.0, min_recall=1.0),
        feature_trace_validator=lambda _capability_id, results: len(results) == 2
        and results[0].metadata.get("cache_hit") is not True
        and results[1].metadata.get("cache_hit") is True,
        provider_call_counter=provider_call_counter,
        real_provider_validation=True,
    )

    metrics = run_feature_eval("multi_stage_rerank", {}, runtime_context=context)

    assert metrics["provider_calls_counted"] is True
    assert metrics["provider_calls"] == 1
    assert metrics["pass"] is True
    assert embedder_calls == {False: 1, True: 1}
    degraded_metrics = metrics["degraded_metrics"]
    assert isinstance(degraded_metrics, Mapping)
    assert degraded_metrics["provider_calls"] == 1


def test_run_feature_eval_rejects_cached_runtime_metric_without_fresh_counter() -> None:
    with pytest.raises(ValueError, match="provider-call metrics for every request"):
        run_feature_eval(
            "multi_stage_rerank",
            {},
            runtime_context=_provider_call_runtime_context(
                {
                    False: (
                        {"runtime_metrics": {"provider_calls": 1}},
                        {
                            "cache_hit": True,
                            "runtime_metrics": {"provider_calls": 1},
                        },
                    ),
                    True: (
                        {"runtime_metrics": {"provider_calls": 0}},
                        {"runtime_metrics": {"provider_calls": 0}},
                    ),
                },
                real_provider_validation=True,
            ),
        )


@pytest.mark.parametrize("invalid_calls", [1.5, 10**1000])
def test_run_feature_eval_rejects_invalid_provider_call_metric(invalid_calls: object) -> None:
    with pytest.raises(ValueError, match="non-negative integer"):
        run_feature_eval(
            "multi_stage_rerank",
            {},
            runtime_context=_provider_call_runtime_context(
                {
                    False: (
                        {"runtime_metrics": {"provider_calls": 1}},
                        {"runtime_metrics": {"provider_calls": invalid_calls}},
                    ),
                    True: (
                        {"runtime_metrics": {"provider_calls": 0}},
                        {"runtime_metrics": {"provider_calls": 0}},
                    ),
                }
            ),
        )


def test_run_feature_eval_rejects_unknown_or_invalid_overrides_before_runtime_calls() -> None:
    calls: list[RuntimeServiceFactoryContext] = []

    with pytest.raises(ValueError, match="Invalid runtime config overrides: unknown_key"):
        run_feature_eval(
            "hyde",
            {"unknown_key": True},
            runtime_context=_minimal_runtime_context(calls),
        )

    with pytest.raises(ValueError, match="Invalid runtime config overrides: rag_final_top_k"):
        run_feature_eval(
            "hyde",
            {"rag_final_top_k": "not-an-int"},
            runtime_context=_minimal_runtime_context(calls),
        )

    assert calls == []


def test_run_feature_eval_rejects_stale_config_or_model_binding_before_runtime_calls() -> None:
    calls: list[RuntimeServiceFactoryContext] = []
    config = RAGConfig(  # type: ignore[call-arg]
        _env_file=None,
        rag_hyde_enabled=False,
        rag_embed_model="model-before",
        rag_lexical_enabled=True,
        rag_semantic_enabled=False,
        rag_graph_enabled=False,
        rag_rerank_enabled=False,
        rag_denoise_enabled=False,
        rag_safety_threshold=0.0,
    )
    stale_binding = build_eval_gate_binding(
        config=config,
        tenant_id="eval-tenant",
        corpus_id="explicit-runtime-cases",
    )
    runtime_context = replace(
        _minimal_runtime_context(calls, config=config), eval_gate_binding=stale_binding
    )

    with pytest.raises(ValueError, match="stale.*config_fingerprint"):
        run_feature_eval(
            "hyde",
            {"rag_embed_model": "model-after"},
            runtime_context=runtime_context,
        )

    assert calls == []


def test_publish_eval_gate_rejects_mismatched_cutoff_aliases() -> None:
    with pytest.raises(ValueError, match="mismatched aliases present: ndcg@10"):
        publish_eval_gate(
            "hyde",
            {"ndcg@10": 1.0, "mrr": 1.0, "recall@10": 1.0, "pass": True},
        )

    with pytest.raises(ValueError, match="mismatched aliases present: recall_at_k"):
        publish_eval_gate(
            "hyde",
            {"ndcg@5": 1.0, "mrr": 1.0, "recall_at_k": 1.0, "pass": True},
        )


def test_publish_eval_gate_accepts_documented_generic_metric_aliases_only() -> None:
    record = publish_eval_gate(
        "hyde",
        {
            "ndcg": 1.0,
            "mrr": 1.0,
            "recall": 1.0,
            "p95_latency_ms": 1.0,
            "provider_calls": 1,
            "pass": True,
        },
    )

    assert record.metrics["ndcg@5"] == 1.0
    assert record.metrics["recall@10"] == 1.0


def test_assert_no_regression_detects_ndcg_drop_beyond_default_threshold() -> None:
    baseline = {"ndcg@5": 1.0, "mrr": 1.0, "recall@10": 1.0}
    current = {"ndcg@5": 0.97, "mrr": 1.0, "recall@10": 1.0}

    with pytest.raises(AssertionError, match="ndcg dropped"):
        assert_no_regression(baseline, current)


def test_assert_no_regression_allows_metrics_within_threshold() -> None:
    baseline = {"ndcg@5": 1.0, "mrr": 1.0, "recall@10": 1.0}
    current = {"ndcg@5": 0.981, "mrr": 0.99, "recall@10": 0.99}

    assert_no_regression(baseline, current)


def test_controlled_degradation_guard_requires_detectable_drop() -> None:
    baseline = {"ndcg@5": 1.0, "mrr": 1.0, "recall@10": 1.0}
    degraded = {"ndcg@5": 0.5, "mrr": 1.0, "recall@10": 1.0}
    unchanged = {"ndcg@5": 1.0, "mrr": 1.0, "recall@10": 1.0}

    assert_controlled_degradation_detected(baseline, degraded)
    with pytest.raises(AssertionError, match="Controlled degradation was not detected"):
        assert_controlled_degradation_detected(baseline, unchanged)


def test_publish_eval_gate_records_capability_eval_status() -> None:
    record = publish_eval_gate(
        "hyde",
        {
            "ndcg@5": 1.0,
            "mrr": 1.0,
            "recall@10": 1.0,
            "p95_latency_ms": 1.0,
            "provider_calls": 1,
            "pass": True,
            "corpus_version": "retrieval_corpus/v1",
        },
        config_overrides={"rag_hyde_enabled": True},
        corpus_dir=RETRIEVAL_CORPUS_DIR,
    )

    assert record.gate_id == "eval.hyde.retrieval_quality"
    assert record.status == "passing"
    assert record.suite == "feature_regression"
    assert record.metrics["ndcg@5"] == 1.0
    assert record.metrics["pass"] is True
    assert record.metadata["tenant_id"] == "default"
    assert record.metadata["capability_id"] == "hyde"
    assert record.metadata["candidate_flags"] == {"rag_hyde_enabled": True}
    assert record.metadata["corpus_id"] == "retrieval_corpus/v1"
    assert record.metadata["schema_revision"]
    assert record.metadata["code_revision"]
    assert record.metadata["required_metrics"] == ["ndcg", "mrr", "recall"]
    assert record.metadata["threshold_version"] == "retrieval_quality.v1"
    assert record.metadata["metric_thresholds"] == {
        "min_ndcg": 1.0,
        "min_mrr": 1.0,
        "min_recall": 1.0,
    }
    assert record.metadata["validation_tier"] == "unspecified"
    assert record.metadata["real_provider_validation"] is False
    assert record.metadata["promotion_eligible"] is False
    assert latest_gate_status((record,))["eval.hyde.retrieval_quality"] == "passing"


def test_publish_eval_gate_requires_explicit_pass_and_required_metrics() -> None:
    with pytest.raises(ValueError, match="explicit boolean pass"):
        publish_eval_gate("hyde", {"ndcg@5": 1.0, "mrr": 1.0, "recall@10": 1.0})

    with pytest.raises(ValueError, match="Missing numeric retrieval metric: recall"):
        publish_eval_gate("hyde", {"ndcg@5": 1.0, "mrr": 1.0, "pass": True})

    with pytest.raises(ValueError, match="finite: ndcg"):
        publish_eval_gate(
            "hyde",
            {"ndcg@5": float("nan"), "mrr": 1.0, "recall@10": 1.0, "pass": True},
        )

    with pytest.raises(ValueError, match=r"in \[0, 1\]: mrr"):
        publish_eval_gate(
            "hyde",
            {"ndcg@5": 1.0, "mrr": 1.1, "recall@10": 1.0, "pass": True},
        )

    with pytest.raises(ValueError, match="canonical metric thresholds"):
        publish_eval_gate(
            "hyde",
            {"ndcg@5": 0.5, "mrr": 1.0, "recall@10": 1.0, "pass": True},
        )

    with pytest.raises(ValueError, match="canonical metric thresholds"):
        publish_eval_gate(
            "hyde",
            {
                "ndcg@5": 0.99,
                "mrr": 1.0,
                "recall@10": 1.0,
                "pass": True,
                "metric_thresholds": {
                    "min_ndcg": 0.01,
                    "min_mrr": 0.01,
                    "min_recall": 0.01,
                },
            },
        )


def test_publish_eval_gate_preserves_explicit_failure() -> None:
    record = publish_eval_gate(
        "hyde",
        {"ndcg@5": 0.0, "mrr": 0.0, "recall@10": 0.0, "pass": False},
    )

    assert record.status == "failing"
    assert record.metrics["pass"] is False


def test_publish_eval_gate_rejects_passing_ledger_placeholder_budget() -> None:
    with pytest.raises(ValueError, match="runtime_budget_unconfigured"):
        publish_eval_gate(
            "semantic_retrieval_pgvector_hnsw",
            {
                "ndcg@5": 1.0,
                "mrr": 1.0,
                "recall@10": 1.0,
                "p95_latency_ms": 10.0,
                "provider_calls": 1,
                "pass": True,
                "real_provider_validation": True,
                "controlled_degradation_detected": True,
                "feature_exercised": True,
                "validation_tier": "candidate_runtime_real_provider",
                "promotion_eligible": False,
            },
        )


def test_publish_eval_gate_still_enforces_explicit_nonledger_budget() -> None:
    with pytest.raises(ValueError, match="provider-call budget"):
        publish_eval_gate(
            "hyde",
            {
                "ndcg@5": 1.0,
                "mrr": 1.0,
                "recall@10": 1.0,
                "p95_latency_ms": 10.0,
                "provider_calls": 999,
                "pass": True,
                "real_provider_validation": True,
                "controlled_degradation_detected": True,
                "feature_exercised": True,
                "validation_tier": "candidate_runtime_real_provider",
                "promotion_eligible": False,
            },
        )


@pytest.mark.asyncio
async def test_persist_eval_gate_record_writes_tenant_scoped_v002_tables() -> None:
    calls: list[tuple[str, tuple[Any, ...]]] = []
    transaction_events: list[str] = []

    class FakeTransaction:
        async def __aenter__(self) -> None:
            transaction_events.append("enter")

        async def __aexit__(self, *args: object) -> None:
            transaction_events.append("exit")

    class FakeConnection:
        def transaction(self) -> FakeTransaction:
            return FakeTransaction()

        async def execute(self, query: str, *args: Any) -> None:
            calls.append((query, args))

    record = EvalGateRecord(
        gate_id="eval.hyde.retrieval_quality",
        status="passing",
        suite="feature_regression",
        completed_at="2026-04-29T00:00:00Z",
        metrics={"ndcg@5": 1.0, "mrr": 1.0, "recall@10": 1.0, "pass": True},
        metadata={"tenant_id": "tenant-a", "capability_id": "hyde"},
    )

    run_id = await persist_eval_gate_record(
        FakeConnection(),
        record,
        tenant_id="tenant-a",
        required_for=("hyde",),
    )

    assert len(run_id) == 64
    assert transaction_events == ["enter", "exit"]
    assert len(calls) == 3
    assert "set_config('app.tenant_id'" in calls[0][0]
    assert calls[0][1][0] == "tenant-a"
    assert "rag_eval_runs" in calls[1][0]
    assert calls[1][1][0] == "tenant-a"
    assert calls[1][1][1] == run_id
    assert json.loads(calls[1][1][5])["pass"] is True
    assert json.loads(calls[1][1][6])["tenant_id"] == "tenant-a"
    assert json.loads(calls[1][1][6])["completed_at"] == "2026-04-29T00:00:00Z"
    assert "rag_eval_gates" in calls[2][0]
    assert calls[2][1][0] == "tenant-a"
    assert calls[2][1][4] == ["hyde"]
    assert calls[2][1][5] == run_id
    assert calls[2][1][8] == datetime(2026, 4, 29, tzinfo=UTC)
    assert calls[2][1][8].tzinfo is UTC
    assert "metadata->>'completed_at'" in calls[2][0]


@pytest.mark.asyncio
async def test_persist_eval_gate_record_rejects_invalid_completed_at_before_write() -> None:
    class FakeConnection:
        async def execute(self, _query: str, *_args: Any) -> None:
            raise AssertionError("invalid completed_at should fail before SQL writes")

    record = EvalGateRecord(
        gate_id="eval.hyde.retrieval_quality",
        status="passing",
        suite="feature_regression",
        completed_at="2026-04-29T00:00:00",
        metrics={"ndcg@5": 1.0, "mrr": 1.0, "recall@10": 1.0, "pass": True},
        metadata={"tenant_id": "tenant-a", "capability_id": "hyde"},
    )

    with pytest.raises(ValueError, match="completed_at must include timezone"):
        await persist_eval_gate_record(FakeConnection(), record, tenant_id="tenant-a")


@pytest.mark.asyncio
async def test_persist_eval_gate_record_rejects_metadata_tenant_mismatch() -> None:
    class FakeConnection:
        async def execute(self, _query: str, *_args: Any) -> None:
            raise AssertionError("should not write mismatched tenant metadata")

    record = EvalGateRecord(
        gate_id="eval.hyde.retrieval_quality",
        status="passing",
        suite="feature_regression",
        completed_at="2026-04-29T00:00:00Z",
        metrics={"ndcg@5": 1.0, "mrr": 1.0, "recall@10": 1.0, "pass": True},
        metadata={"tenant_id": "tenant-a", "capability_id": "hyde"},
    )

    with pytest.raises(ValueError, match="metadata tenant_id"):
        await persist_eval_gate_record(FakeConnection(), record, tenant_id="tenant-b")


def test_latest_eval_gate_record_controls_capability_resolution() -> None:
    records = (
        EvalGateRecord(
            gate_id="eval.hyde.retrieval_quality",
            status=GateStatus.PASSING.value,
            suite="smoke",
            completed_at="2026-04-28T00:00:00Z",
        ),
        EvalGateRecord(
            gate_id="eval.hyde.retrieval_quality",
            status=GateStatus.FAILING.value,
            suite="smoke",
            completed_at="2026-04-29T00:00:00Z",
        ),
    )

    gate_status = eval_gate_status_from_records(cast(tuple[EvalGateRecord, ...], records))
    resolution = resolve_capability(
        "hyde",
        config=RAGConfig(rag_hyde_enabled=True),
        eval_gate_status=gate_status,
    )

    assert gate_status["eval.hyde.retrieval_quality"]["status"] == GateStatus.FAILING.value
    assert resolution.enabled is False
    assert resolution.reason == "eval_gate_not_passing"


def test_passing_eval_gate_record_without_promotion_evidence_does_not_enable() -> None:
    record = EvalGateRecord(
        gate_id="eval.hyde.retrieval_quality",
        status=GateStatus.PASSING.value,
        suite="feature_regression",
        completed_at="2026-09-07T00:00:00Z",
        metrics={"ndcg@5": 0.0, "mrr": 0.0, "recall@10": 0.0, "pass": True},
        metadata={
            "tenant_id": "default",
            "capability_id": "hyde",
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
            "promotion_eligible": False,
            "controlled_degradation_detected": True,
            "feature_exercised": True,
        },
    )

    gate_status = eval_gate_status_from_records((record,))
    resolution = resolve_capability(
        "hyde",
        config=RAGConfig(rag_hyde_enabled=True),
        eval_gate_status=gate_status,
    )

    assert gate_status["eval.hyde.retrieval_quality"]["status"] == GateStatus.PASSING.value
    assert record.metadata["promotion_eligible"] is False
    assert resolution.enabled is False
    assert resolution.reason == "eval_gate_not_promotion_eligible"


def test_promotion_gate_rejects_downgraded_threshold_metadata() -> None:
    gate_status = _promotion_gate_record("hyde", "eval.hyde.retrieval_quality")
    metadata = cast(dict[str, object], gate_status["eval.hyde.retrieval_quality"]["metadata"])
    metrics = cast(dict[str, object], gate_status["eval.hyde.retrieval_quality"]["metrics"])
    metadata["metric_thresholds"] = {"min_ndcg": 0.01, "min_mrr": 1.0, "min_recall": 1.0}
    metrics["ndcg@5"] = 0.99

    resolution = resolve_capability(
        "hyde",
        config=RAGConfig(rag_hyde_enabled=True),
        eval_gate_status=gate_status,
        eval_gate_binding=_gate_binding("hyde"),
    )

    assert resolution.enabled is False
    assert resolution.reason == "eval_gate_threshold_version_mismatch"


def test_promotion_gate_rejects_missing_or_unknown_context_sentinels() -> None:
    for sentinel in ("missing", "unknown"):
        gate_status = _promotion_gate_record("hyde", "eval.hyde.retrieval_quality")
        metadata = cast(dict[str, object], gate_status["eval.hyde.retrieval_quality"]["metadata"])
        metadata["code_revision"] = sentinel

        resolution = resolve_capability(
            "hyde",
            config=RAGConfig(rag_hyde_enabled=True),
            eval_gate_status=gate_status,
            eval_gate_binding=EvalGateBinding(
                tenant_id="default",
                config_fingerprint="config:test",
                model_fingerprint="model:test",
                corpus_fingerprint="corpus:test",
                schema_revision="schema:test",
                code_revision=sentinel,
            ),
        )

        assert resolution.enabled is False
        assert resolution.reason == "eval_gate_context_missing"


def test_promotion_gate_rejects_stale_context_fingerprint() -> None:
    resolution = resolve_capability(
        "hyde",
        config=RAGConfig(rag_hyde_enabled=True),
        eval_gate_status=_promotion_gate_record("hyde", "eval.hyde.retrieval_quality"),
        eval_gate_binding=EvalGateBinding(
            tenant_id="default",
            config_fingerprint="config:current",
            model_fingerprint="model:test",
            corpus_fingerprint="corpus:test",
            schema_revision="schema:test",
            code_revision="code:test",
        ),
    )

    assert resolution.enabled is False
    assert resolution.reason == "eval_gate_context_mismatch"


def test_code_revision_hashes_runtime_content_and_does_not_accept_override_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("THR_CODE_REVISION", "operator-supplied-label")

    revision = code_revision()

    assert len(revision) == 64
    assert revision != "operator-supplied-label"


def test_code_revision_changes_for_untracked_runtime_file() -> None:
    probe = Path("src/triple_hybrid_rag/_code_revision_probe_untracked.py")
    before = code_revision()
    try:
        probe.write_text("PROBE = 'first'\n", encoding="utf-8")
        after_create = code_revision()
        probe.write_text("PROBE = 'second'\n", encoding="utf-8")
        after_change = code_revision()
    finally:
        probe.unlink(missing_ok=True)

    assert after_create != before
    assert after_change != after_create


def test_schema_revision_includes_applied_migration_identity() -> None:
    baseline = schema_revision(applied_migrations=("V001:aaa",))
    changed = schema_revision(applied_migrations=("V001:bbb",))

    assert baseline != changed


def test_schema_revision_uses_packaged_database_resources(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    database_root = _fake_database_resources(tmp_path)
    monkeypatch.setattr(gate_binding, "database_resources", lambda: database_root)

    baseline = schema_revision()
    (database_root / "migrations" / "V001__init.sql").write_text("SELECT 2;\n", encoding="utf-8")
    changed = schema_revision()

    assert baseline != changed
    file_paths = [item["path"] for item in gate_binding._database_resource_digests()]
    assert file_paths == ["database/schema.sql", "database/migrations/V001__init.sql"]


def test_schema_revision_fails_closed_when_packaged_migrations_are_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    database_root = tmp_path / "packaged-db"
    database_root.mkdir()
    (database_root / "schema.sql").write_text("CREATE TABLE demo(id int);\n", encoding="utf-8")
    monkeypatch.setattr(gate_binding, "database_resources", lambda: database_root)

    with pytest.raises(FileNotFoundError, match="database/migrations"):
        schema_revision()


def test_code_revision_keeps_database_resource_paths_canonical(tmp_path: Path) -> None:
    package_root = tmp_path / "triple_hybrid_rag"
    package_database = package_root / "database"
    package_database.mkdir(parents=True)
    (package_root / "runtime.py").write_text("VALUE = 1\n", encoding="utf-8")
    (package_database / "schema.sql").write_text("duplicated wheel resource\n", encoding="utf-8")

    paths = [item["path"] for item in gate_binding._runtime_file_digests(package_root)]

    assert paths == ["triple_hybrid_rag/runtime.py"]


@pytest.mark.parametrize("ancestor", ["venv", "node_modules", ".git", "certs"])
def test_runtime_fingerprint_is_independent_of_installation_ancestors(
    tmp_path: Path, ancestor: str
) -> None:
    source_root = tmp_path / "checkout" / "src" / "triple_hybrid_rag"
    source_root.mkdir(parents=True)
    (source_root / "runtime.py").write_text("VALUE = 1\n", encoding="utf-8")
    for ignored in ("venv", "__pycache__", "certs"):
        nested = source_root / ignored
        nested.mkdir()
        (nested / "generated.py").write_text("IGNORED = True\n", encoding="utf-8")
    installed_root = tmp_path / ancestor / "lib" / "site-packages" / "triple_hybrid_rag"
    shutil.copytree(source_root, installed_root)

    source_digests = gate_binding._runtime_file_digests(source_root)
    installed_digests = gate_binding._runtime_file_digests(installed_root)

    assert [item["path"] for item in source_digests] == ["triple_hybrid_rag/runtime.py"]
    assert installed_digests == source_digests
    (installed_root / "runtime.py").write_text("VALUE = 2\n", encoding="utf-8")
    assert gate_binding._runtime_file_digests(installed_root) != installed_digests


def test_runtime_fingerprint_preserves_force_included_corpus_across_installation(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "checkout" / "src" / "triple_hybrid_rag"
    source_root.mkdir(parents=True)
    (source_root / "runtime.py").write_text("VALUE = 1\n", encoding="utf-8")
    corpus = source_root.parents[1] / "tests" / "fixtures" / "retrieval_corpus"
    corpus.mkdir(parents=True)
    (corpus / "documents.json").write_text('[{"text": "original"}]', encoding="utf-8")
    installed_root = tmp_path / "venv" / "site-packages" / "triple_hybrid_rag"
    shutil.copytree(source_root, installed_root)
    installed_corpus = installed_root / "resources" / "retrieval_corpus"
    shutil.copytree(corpus, installed_corpus)

    source = gate_binding._runtime_file_digests(source_root)
    assert gate_binding._runtime_file_digests(installed_root) == source
    assert any(
        item["path"].endswith("resources/retrieval_corpus/documents.json") for item in source
    )
    (corpus / "documents.json").write_text('[{"text": "changed"}]', encoding="utf-8")
    assert gate_binding._runtime_file_digests(source_root) != source
    (installed_corpus / "documents.json").unlink()
    assert gate_binding._runtime_file_digests(installed_root) != source


def test_code_revision_changes_for_packaged_dashboard_backend_resource(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    database_root = _fake_database_resources(tmp_path)
    dashboard_root = _fake_dashboard_resources(tmp_path)
    monkeypatch.setattr(gate_binding, "database_resources", lambda: database_root)

    real_files = gate_binding.resources.files

    def fake_files(package_name: str) -> Any:
        if package_name == "dashboard.backend":
            return dashboard_root / "backend"
        if package_name == "dashboard.htmx":
            return dashboard_root / "htmx"
        if package_name == "dashboard":
            return dashboard_root
        return real_files(package_name)

    monkeypatch.setattr(gate_binding.resources, "files", fake_files)

    baseline = code_revision()
    (dashboard_root / "backend" / "main.py").write_text(
        "APP_VERSION = 'changed'\n", encoding="utf-8"
    )
    changed = code_revision()

    assert baseline != changed


def test_code_revision_changes_for_new_packaged_dashboard_backend_resource(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    database_root = _fake_database_resources(tmp_path)
    dashboard_root = _fake_dashboard_resources(tmp_path)
    monkeypatch.setattr(gate_binding, "database_resources", lambda: database_root)

    real_files = gate_binding.resources.files

    def fake_files(package_name: str) -> Any:
        if package_name == "dashboard":
            return dashboard_root
        return real_files(package_name)

    monkeypatch.setattr(gate_binding.resources, "files", fake_files)

    baseline = code_revision()
    (dashboard_root / "backend" / "new_runtime_surface.py").write_text(
        "APP_VERSION = 'new-surface'\n", encoding="utf-8"
    )
    changed = code_revision()

    assert baseline != changed
    assert {
        "path": "dashboard/backend/new_runtime_surface.py",
        "sha256": gate_binding.file_sha256(dashboard_root / "backend" / "new_runtime_surface.py"),
    } in gate_binding._dashboard_resource_digests()


def test_code_revision_tracks_frontend_source_served_by_local_dashboard(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dashboard_root = _fake_dashboard_resources(tmp_path)
    frontend_source = dashboard_root / "frontend" / "src" / "App.tsx"
    frontend_source.parent.mkdir(parents=True)
    frontend_source.write_text("export const App = () => 'first';\n", encoding="utf-8")
    monkeypatch.setattr(gate_binding, "_dashboard_resource_root", lambda: dashboard_root)

    before = code_revision()
    frontend_source.write_text("export const App = () => 'changed';\n", encoding="utf-8")
    changed = code_revision()
    frontend_source.unlink()
    deleted = code_revision()

    assert before != changed
    assert deleted != changed


@pytest.mark.parametrize("asset_name", ["htmx.min.js", "search.js"])
def test_code_revision_tracks_and_requires_bundled_htmx_runtime(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, asset_name: str
) -> None:
    dashboard_root = _fake_dashboard_resources(tmp_path)
    script = dashboard_root / "htmx" / "static" / asset_name
    monkeypatch.setattr(gate_binding, "_dashboard_resource_root", lambda: dashboard_root)

    before = code_revision()
    script.write_text("/* changed runtime */\n", encoding="utf-8")
    assert code_revision() != before
    script.unlink()
    with pytest.raises(FileNotFoundError, match=f"htmx/static/{asset_name}"):
        code_revision()


def test_code_revision_fails_closed_when_required_dashboard_backend_file_is_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    database_root = _fake_database_resources(tmp_path)
    dashboard_root = _fake_dashboard_resources(tmp_path)
    (dashboard_root / "backend" / "provider_runtime.py").unlink()
    monkeypatch.setattr(gate_binding, "database_resources", lambda: database_root)

    real_files = gate_binding.resources.files

    def fake_files(package_name: str) -> Any:
        if package_name == "dashboard":
            return dashboard_root
        return real_files(package_name)

    monkeypatch.setattr(gate_binding.resources, "files", fake_files)

    with pytest.raises(FileNotFoundError, match="dashboard/backend/provider_runtime.py"):
        code_revision()


def test_dashboard_resource_digests_match_for_identical_source_and_wheel_snapshots(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    checkout_root = tmp_path / "checkout"
    source_file = checkout_root / "src" / "triple_hybrid_rag" / "evaluation" / "gate_binding.py"
    source_file.parent.mkdir(parents=True)
    source_file.write_text("# source import marker\n", encoding="utf-8")
    source_dashboard = _fake_dashboard_resources(checkout_root)

    wheel_dashboard = tmp_path / "venv" / "lib" / "python3.12" / "site-packages" / "dashboard"
    shutil.copytree(source_dashboard, wheel_dashboard)

    real_files = gate_binding.resources.files

    def fake_files(package_name: str) -> Any:
        if package_name == "dashboard":
            return wheel_dashboard
        return real_files(package_name)

    monkeypatch.setattr(gate_binding.resources, "files", fake_files)

    monkeypatch.setattr(gate_binding, "__file__", str(source_file))
    source_digests = gate_binding._dashboard_resource_digests()

    monkeypatch.setattr(
        gate_binding,
        "__file__",
        str(
            tmp_path
            / "venv"
            / "lib"
            / "python3.12"
            / "site-packages"
            / "triple_hybrid_rag"
            / "evaluation"
            / "gate_binding.py"
        ),
    )
    wheel_digests = gate_binding._dashboard_resource_digests()

    assert source_digests == wheel_digests


def _fake_database_resources(tmp_path: Path) -> Path:
    database_root = tmp_path / "packaged-db"
    migrations = database_root / "migrations"
    migrations.mkdir(parents=True)
    (database_root / "schema.sql").write_text("CREATE TABLE demo(id int);\n", encoding="utf-8")
    (migrations / "V001__init.sql").write_text("SELECT 1;\n", encoding="utf-8")
    return database_root


def _fake_dashboard_resources(tmp_path: Path) -> Path:
    dashboard_root = tmp_path / "dashboard"
    backend = dashboard_root / "backend"
    htmx = dashboard_root / "htmx"
    templates = htmx / "templates"
    dist = dashboard_root / "frontend" / "dist"
    backend.mkdir(parents=True)
    templates.mkdir(parents=True)
    (htmx / "static").mkdir()
    (htmx / "static" / "htmx.min.js").write_text("/* HTMX fixture */\n", encoding="utf-8")
    (htmx / "static" / "search.js").write_text("/* Search fixture */\n", encoding="utf-8")
    dist.mkdir(parents=True)
    for name in gate_binding._REQUIRED_DASHBOARD_BACKEND_FILES:
        (backend / name).write_text(f"# {name}\n", encoding="utf-8")
    (htmx / "__init__.py").write_text("# htmx\n", encoding="utf-8")
    (htmx / "routes.py").write_text("# routes\n", encoding="utf-8")
    (templates / "base.html").write_text("<main></main>\n", encoding="utf-8")
    (dist / "index.html").write_text("<div id='root'></div>\n", encoding="utf-8")
    return dashboard_root


def test_default_on_feature_requires_passing_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    default_on_hyde = replace(CAPABILITY_REGISTRY["hyde"], default_enabled=True, config_flag=None)
    monkeypatch.setitem(CAPABILITY_REGISTRY, "hyde", default_on_hyde)

    blocked = resolve_capability("hyde")

    assert blocked.requested_enabled is True
    assert blocked.enabled is False
    assert blocked.reason == "eval_gate_not_passing"
    assert blocked.gate_status == GateStatus.UNKNOWN.value

    allowed = resolve_capability(
        "hyde",
        eval_gate_status=_promotion_gate_record("hyde", "eval.hyde.retrieval_quality"),
        eval_gate_binding=_gate_binding("hyde"),
    )
    assert allowed.enabled is True

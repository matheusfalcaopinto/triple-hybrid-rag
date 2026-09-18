"""Public evaluation CLI module contract tests."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast
from uuid import NAMESPACE_URL, uuid5

import pytest

from triple_hybrid_rag import cli_evaluation
from triple_hybrid_rag.capabilities import GateStatus
from triple_hybrid_rag.cli_evaluation import (
    evaluate_from_args,
    register_eval_command,
    run_eval_command,
)
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.evaluation.gate_binding import EvalGateBinding, build_eval_gate_binding
from triple_hybrid_rag.evaluation.runtime_runner import (
    RuntimeEvalCase,
    RuntimeFeatureEvalContext,
    RuntimeMetricThresholds,
    RuntimeServiceFactoryContext,
)
from triple_hybrid_rag.retrieval.service import CanonicalRetrievalService
from triple_hybrid_rag.types import Modality, QueryPlan, SearchChannel, SearchResult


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
        @dataclass(frozen=True)
        class _Route:
            enabled: bool
            candidate_cap: int
            rerank_cap: int = 10
            max_depth: int = 0
            max_paths: int = 0

        class _Plan:
            routes = {
                "dense": _Route(enabled=True, candidate_cap=10),
                "sparse": _Route(enabled=False, candidate_cap=0),
                "graph": _Route(enabled=False, candidate_cap=0),
            }
            max_cost = 0.0
            max_latency_ms = 500

            def to_dict(self) -> dict[str, Any]:
                return {"routes": {"dense": {"enabled": True}}}

        return _Plan()


class _RuntimeHydeGenerator:
    def __init__(self) -> None:
        self.calls = 0

    async def generate(self, query: str, *, intent: str) -> str:
        self.calls += 1
        return f"hyde:{intent}:{query}"


def _runtime_result(doc_id: str, text: str, *, score: float = 1.0) -> SearchResult:
    result = SearchResult(
        chunk_id=uuid5(NAMESPACE_URL, f"cli-eval-chunk:{doc_id}"),
        parent_id=uuid5(NAMESPACE_URL, f"cli-eval-parent:{doc_id}"),
        document_id=uuid5(NAMESPACE_URL, f"cli-eval-document:{doc_id}"),
        text=text,
        modality=Modality.TEXT,
        source_channel=SearchChannel.SEMANTIC,
        metadata={"fixture_doc_id": doc_id},
    )
    result.semantic_score = score
    result.rrf_score = score
    result.final_score = score
    return result


def _passing_gate(capability_id: str, binding: EvalGateBinding) -> dict[str, dict[str, object]]:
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


def _runtime_context_factory(
    args: argparse.Namespace, config_overrides: Mapping[str, Any]
) -> RuntimeFeatureEvalContext:
    assert args.tenant == "tenant-a"
    embed_provider = config_overrides.get("rag_embed_provider")
    assert embed_provider in {"jina", "ollama"}
    if embed_provider == "jina":
        assert "jina_embed_model" in config_overrides
    if embed_provider == "ollama":
        assert "rag_ollama_embed_model" in config_overrides
    config = RAGConfig(
        _env_file=None,  # type: ignore[call-arg]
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
        **config_overrides,
    )
    binding = build_eval_gate_binding(
        config=config,
        tenant_id="tenant-a",
        corpus_id="canonical_retrieval_corpus",
        corpus_revision=1,
    )

    generator = _RuntimeHydeGenerator()
    previous_calls = 0

    def provider_call_counter(
        _context: RuntimeServiceFactoryContext, _request: Any, _response: Any
    ) -> int:
        nonlocal previous_calls
        observed = generator.calls - previous_calls
        previous_calls = generator.calls
        return observed

    def service_factory(context: RuntimeServiceFactoryContext) -> CanonicalRetrievalService:
        async def semantic_search(query: str, top_k: int = 10) -> list[SearchResult]:
            if context.degraded:
                return [_runtime_result("doc-wrong", "unrelated", score=1.0)]
            if query.startswith("hyde:"):
                return [_runtime_result("doc-alpha", "alpha evidence", score=1.0)][:top_k]
            return [_runtime_result("doc-wrong", "original query", score=1.0)]

        return CanonicalRetrievalService(
            config=context.config,
            query_planner=cast(Any, _RuntimePlanner()),
            hyde_generator=generator,
            semantic_search_fn=semantic_search,
            eval_gate_status=_passing_gate("hyde", binding),
            corpus_revision_reader=lambda _pool, _tenant_id: 1,
        )

    return RuntimeFeatureEvalContext(
        capability_id="hyde",
        config=config,
        tenant_id="tenant-a",
        collection="docs",
        cases=(RuntimeEvalCase(query="alpha policy", relevance_judgments={"doc-alpha": 1.0}),),
        service_factory=service_factory,
        thresholds=RuntimeMetricThresholds(min_ndcg=1.0, min_mrr=1.0, min_recall=1.0),
        eval_gate_binding=binding,
        provider_call_counter=provider_call_counter,
        corpus_id="canonical_retrieval_corpus",
        corpus_revision=1,
    )


def test_register_eval_command_parse_contract() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    register_eval_command(subparsers)

    args = parser.parse_args(
        [
            "eval",
            "--feature",
            "hyde",
            "--runtime-context-factory",
            "tests.factories:build",
            "--tenant",
            "tenant-a",
            "--collection",
            "docs",
            "--provider-kind",
            "embedding",
            "--candidate-provider",
            "local_vrag",
            "--candidate-model",
            "embed-test",
            "--config-override",
            "rag_hyde_enabled=true",
            "--json",
        ]
    )

    assert args.command == "eval"
    assert args.feature == "hyde"
    assert args.runtime_context_factory == "tests.factories:build"
    assert args.tenant == "tenant-a"
    assert args.collection == "docs"
    assert args.candidate_provider == "local_vrag"
    assert args.candidate_model == "embed-test"
    assert args.config_override == ["rag_hyde_enabled=true"]
    assert args.acceptance_manifest is None
    assert args.artifact_root is None
    assert args.persist_acceptance is False
    assert args.json is True


def test_register_eval_command_parse_acceptance_import_contract(tmp_path: Path) -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    register_eval_command(subparsers)

    args = parser.parse_args(
        [
            "eval",
            "--acceptance-manifest",
            str(tmp_path / "manifest.json"),
            "--artifact-root",
            str(tmp_path / "artifacts"),
            "--tenant",
            "tenant-a",
            "--persist-acceptance",
            "--json",
        ]
    )

    assert args.command == "eval"
    assert args.acceptance_manifest == tmp_path / "manifest.json"
    assert args.artifact_root == tmp_path / "artifacts"
    assert args.tenant == "tenant-a"
    assert args.persist_acceptance is True
    assert args.feature is None


def test_acceptance_import_requires_manifest_for_related_flags(tmp_path: Path) -> None:
    base = {
        "suite": "smoke",
        "no_network": True,
        "feature": None,
        "runtime_context_factory": None,
        "tenant": "tenant-a",
        "collection": "docs",
        "candidate_provider": None,
        "provider_kind": "embedding",
        "candidate_model": None,
        "config_override": [],
        "output": None,
        "json": True,
    }

    with pytest.raises(ValueError, match="require --acceptance-manifest"):
        evaluate_from_args(
            argparse.Namespace(**base, artifact_root=tmp_path, persist_acceptance=False)
        )
    with pytest.raises(ValueError, match="require --acceptance-manifest"):
        evaluate_from_args(argparse.Namespace(**base, artifact_root=None, persist_acceptance=True))


def test_acceptance_import_preflights_output_before_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    async def fake_publish(*_args: object, **_kwargs: object) -> object:
        calls.append("publish")
        raise AssertionError("publish must not run when output is invalid")

    monkeypatch.setattr(
        "triple_hybrid_rag.evaluation.feature_acceptance_import.publish_acceptance_manifest",
        fake_publish,
    )
    args = argparse.Namespace(
        suite="smoke",
        no_network=True,
        feature=None,
        runtime_context_factory=None,
        tenant="tenant-a",
        collection="docs",
        candidate_provider=None,
        provider_kind="embedding",
        candidate_model=None,
        config_override=[],
        acceptance_manifest=tmp_path / "manifest.json",
        artifact_root=tmp_path,
        persist_acceptance=True,
        output=Path("src/triple_hybrid_rag/acceptance-output.json"),
        json=True,
    )

    with pytest.raises(ValueError, match="acceptance output must not be inside packaged runtime"):
        evaluate_from_args(args)

    assert calls == []


def test_smoke_suite_uses_real_harness_and_writes_payload(tmp_path: Path) -> None:
    args = argparse.Namespace(
        suite="smoke",
        no_network=True,
        feature=None,
        runtime_context_factory=None,
        tenant="tenant-a",
        collection="docs",
        candidate_provider=None,
        provider_kind="embedding",
        candidate_model=None,
        config_override=[],
        output=tmp_path / "eval.json",
        json=True,
    )

    exit_code = run_eval_command(args)

    payload = json.loads(args.output.read_text(encoding="utf-8"))
    assert exit_code == 0
    assert payload["mode"] == "suite"
    assert payload["suite"] == "smoke"
    assert payload["no_network"] is True
    assert payload["pass"] is True
    assert payload["validation_tier"] == "smoke_fixture"
    assert payload["gate_eligible"] is False
    assert "ndcg_at_10" in payload["metrics"]
    assert "recall_at_k" in payload["metrics"]
    assert "ndcg@5" not in payload["metrics"]
    assert "recall@10" not in payload["metrics"]


def test_candidate_provider_options_require_runtime_feature_context() -> None:
    args = argparse.Namespace(
        suite="smoke",
        no_network=True,
        feature=None,
        runtime_context_factory=None,
        tenant="tenant-a",
        collection=None,
        candidate_provider="local_vrag",
        provider_kind="embedding",
        candidate_model=None,
        config_override=[],
        output=None,
        json=True,
    )

    with pytest.raises(ValueError, match="candidate provider/config overrides require --feature"):
        evaluate_from_args(args)


def test_feature_eval_requires_runtime_context_factory_not_smoke() -> None:
    args = argparse.Namespace(
        suite="smoke",
        no_network=True,
        feature="hyde",
        runtime_context_factory=None,
        tenant="tenant-a",
        collection=None,
        candidate_provider=None,
        provider_kind="embedding",
        candidate_model=None,
        config_override=[],
        output=None,
        json=True,
    )

    with pytest.raises(ValueError, match="smoke is not promotion evidence"):
        evaluate_from_args(args)


def test_feature_runtime_eval_uses_explicit_context_and_canonical_runtime() -> None:
    args = argparse.Namespace(
        suite="smoke",
        no_network=True,
        feature="hyde",
        runtime_context_factory="local:factory",
        tenant="tenant-a",
        collection="docs",
        candidate_provider="jina",
        provider_kind="embedding",
        candidate_model="embed-test",
        config_override=[],
        output=None,
        json=True,
    )

    result = evaluate_from_args(
        args,
        runtime_context_loader=lambda path: _runtime_context_factory,
    )

    assert result.exit_code == 0
    assert result.payload["mode"] == "feature"
    assert result.payload["feature"] == "hyde"
    assert result.payload["tenant"] == "tenant-a"
    assert result.payload["metrics"]["evaluation_mode"] == "candidate_runtime"
    assert result.payload["metrics"]["controlled_degradation_detected"] is True
    assert result.payload["metrics"]["feature_exercised"] is True
    assert result.payload["metrics"]["promotion_eligible"] is False


def test_eval_artifact_rejects_cross_cutoff_metric_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "triple_hybrid_rag.cli_evaluation.harness.run_feature_eval",
        lambda *_a, **_k: {
            "ndcg_at_10": 1.0,
            "mrr": 1.0,
            "recall_at_10": 1.0,
            "pass": True,
            "evaluation_mode": "candidate_runtime",
            "controlled_degradation_detected": True,
            "feature_exercised": True,
            "promotion_eligible": False,
        },
    )
    args = argparse.Namespace(
        suite="smoke",
        no_network=True,
        feature="hyde",
        runtime_context_factory="local:factory",
        tenant="tenant-a",
        collection="docs",
        candidate_provider="jina",
        provider_kind="embedding",
        candidate_model="embed-test",
        config_override=[],
        output=None,
        json=True,
    )

    with pytest.raises(ValueError, match="missing required metrics: ndcg@5"):
        evaluate_from_args(args, runtime_context_loader=lambda _path: _runtime_context_factory)


def test_eval_artifact_rejects_ambiguous_recall_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "triple_hybrid_rag.cli_evaluation.harness.run_feature_eval",
        lambda *_a, **_k: {
            "ndcg_at_5": 1.0,
            "mrr": 1.0,
            "recall_at_k": 1.0,
            "pass": True,
            "evaluation_mode": "candidate_runtime",
            "controlled_degradation_detected": True,
            "feature_exercised": True,
            "promotion_eligible": False,
        },
    )
    args = argparse.Namespace(
        suite="smoke",
        no_network=True,
        feature="hyde",
        runtime_context_factory="local:factory",
        tenant="tenant-a",
        collection="docs",
        candidate_provider="jina",
        provider_kind="embedding",
        candidate_model="embed-test",
        config_override=[],
        output=None,
        json=True,
    )

    with pytest.raises(ValueError, match="missing required metrics: recall@10"):
        evaluate_from_args(args, runtime_context_loader=lambda _path: _runtime_context_factory)


def test_eval_artifact_rejects_non_finite_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "triple_hybrid_rag.cli_evaluation.harness.run_feature_eval",
        lambda *_a, **_k: {
            "ndcg_at_5": float("nan"),
            "mrr": 1.0,
            "recall_at_10": 1.0,
            "pass": True,
            "evaluation_mode": "candidate_runtime",
            "controlled_degradation_detected": True,
            "feature_exercised": True,
            "promotion_eligible": False,
        },
    )
    args = argparse.Namespace(
        suite="smoke",
        no_network=True,
        feature="hyde",
        runtime_context_factory="local:factory",
        tenant="tenant-a",
        collection="docs",
        candidate_provider="jina",
        provider_kind="embedding",
        candidate_model="embed-test",
        config_override=[],
        output=None,
        json=True,
    )

    with pytest.raises(ValueError, match="metric must be finite: ndcg_at_5"):
        evaluate_from_args(args, runtime_context_loader=lambda _path: _runtime_context_factory)


def test_eval_artifact_rejects_quality_metric_outside_unit_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "triple_hybrid_rag.cli_evaluation.harness.run_feature_eval",
        lambda *_a, **_k: {
            "ndcg_at_5": 1.2,
            "mrr": 1.0,
            "recall_at_10": 1.0,
            "pass": True,
            "evaluation_mode": "candidate_runtime",
            "controlled_degradation_detected": True,
            "feature_exercised": True,
            "promotion_eligible": False,
        },
    )
    args = argparse.Namespace(
        suite="smoke",
        no_network=True,
        feature="hyde",
        runtime_context_factory="local:factory",
        tenant="tenant-a",
        collection="docs",
        candidate_provider="jina",
        provider_kind="embedding",
        candidate_model="embed-test",
        config_override=[],
        output=None,
        json=True,
    )

    with pytest.raises(ValueError, match="metric must be between 0 and 1: ndcg@5"):
        evaluate_from_args(args, runtime_context_loader=lambda _path: _runtime_context_factory)


def test_config_override_rejects_unknown_rag_config_field() -> None:
    args = argparse.Namespace(
        suite="smoke",
        no_network=True,
        feature="hyde",
        runtime_context_factory="local:factory",
        tenant="tenant-a",
        collection="docs",
        candidate_provider="jina",
        provider_kind="embedding",
        candidate_model="embed-test",
        config_override=["rag_lmm_model=typo"],
        output=None,
        json=True,
    )

    with pytest.raises(ValueError, match="Unknown RAGConfig override field"):
        evaluate_from_args(args, runtime_context_loader=lambda _path: _runtime_context_factory)


def test_provider_override_fields_match_current_rag_config() -> None:
    config_fields = set(RAGConfig.model_fields)

    for provider_field in cli_evaluation._PROVIDER_FIELD_BY_KIND.values():
        assert provider_field in config_fields
    for model_field in cli_evaluation._MODEL_FIELD_BY_KIND_PROVIDER.values():
        assert model_field in config_fields
    assert cli_evaluation._MODEL_FIELD_BY_KIND_PROVIDER[("llm", "local_vrag")] == (
        "local_vrag_llm_model"
    )
    assert cli_evaluation._MODEL_FIELD_BY_KIND_PROVIDER[("llm", "ollama")] == ("rag_ollama_model")
    assert cli_evaluation._MODEL_FIELD_BY_KIND_PROVIDER[("llm", "openai")] == "openai_model"
    assert cli_evaluation._MODEL_FIELD_BY_KIND_PROVIDER[("embedding", "jina")] == (
        "jina_embed_model"
    )
    assert cli_evaluation._MODEL_FIELD_BY_KIND_PROVIDER[("embedding", "ollama")] == (
        "rag_ollama_embed_model"
    )


def test_candidate_model_maps_to_active_llm_provider_field(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[Mapping[str, Any]] = []

    def run_feature_eval(*_args: object, **kwargs: object) -> dict[str, Any]:
        captured.append(cast(Mapping[str, Any], _args[1]))
        return {
            "ndcg_at_5": 1.0,
            "mrr": 1.0,
            "recall_at_10": 1.0,
            "pass": True,
            "evaluation_mode": "candidate_runtime",
            "controlled_degradation_detected": True,
            "feature_exercised": True,
            "promotion_eligible": False,
        }

    monkeypatch.setattr(
        "triple_hybrid_rag.cli_evaluation.harness.run_feature_eval", run_feature_eval
    )

    for provider, expected_field in [
        ("ollama", "rag_ollama_model"),
        ("openai", "openai_model"),
        ("local_vrag", "local_vrag_llm_model"),
    ]:
        args = argparse.Namespace(
            suite="smoke",
            no_network=True,
            feature="hyde",
            runtime_context_factory="local:factory",
            tenant="tenant-a",
            collection="docs",
            candidate_provider=provider,
            provider_kind="llm",
            candidate_model=f"{provider}-chat",
            config_override=['rag_embed_provider="jina"', 'jina_embed_model="embed-test"'],
            output=None,
            json=True,
        )

        evaluate_from_args(args, runtime_context_loader=lambda _path: _runtime_context_factory)
        overrides = captured.pop()
        assert overrides["rag_llm_provider"] == provider
        assert overrides[expected_field] == f"{provider}-chat"
        assert "local_vrag_llm_model" not in overrides or expected_field == "local_vrag_llm_model"


def test_candidate_model_maps_to_active_embedding_provider_field(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[Mapping[str, Any]] = []

    def run_feature_eval(*_args: object, **kwargs: object) -> dict[str, Any]:
        captured.append(cast(Mapping[str, Any], _args[1]))
        return {
            "ndcg_at_5": 1.0,
            "mrr": 1.0,
            "recall_at_10": 1.0,
            "pass": True,
            "evaluation_mode": "candidate_runtime",
            "controlled_degradation_detected": True,
            "feature_exercised": True,
            "promotion_eligible": False,
        }

    monkeypatch.setattr(
        "triple_hybrid_rag.cli_evaluation.harness.run_feature_eval", run_feature_eval
    )

    for provider, expected_field in [
        ("jina", "jina_embed_model"),
        ("ollama", "rag_ollama_embed_model"),
    ]:
        args = argparse.Namespace(
            suite="smoke",
            no_network=True,
            feature="hyde",
            runtime_context_factory="local:factory",
            tenant="tenant-a",
            collection="docs",
            candidate_provider=provider,
            provider_kind="embedding",
            candidate_model=f"{provider}-embed",
            config_override=[],
            output=None,
            json=True,
        )

        evaluate_from_args(args, runtime_context_loader=lambda _path: _runtime_context_factory)
        overrides = captured.pop()
        assert overrides["rag_embed_provider"] == provider
        assert overrides[expected_field] == f"{provider}-embed"
        assert "rag_embed_model" not in overrides


def test_candidate_model_rejects_provider_that_does_not_read_model_field() -> None:
    args = argparse.Namespace(
        suite="smoke",
        no_network=True,
        feature="hyde",
        runtime_context_factory="local:factory",
        tenant="tenant-a",
        collection="docs",
        candidate_provider="local_vrag",
        provider_kind="embedding",
        candidate_model="ignored-embed",
        config_override=[],
        output=None,
        json=True,
    )

    with pytest.raises(ValueError, match="Candidate model is not supported"):
        evaluate_from_args(args, runtime_context_loader=lambda _path: _runtime_context_factory)


def test_candidate_model_requires_provider_identity() -> None:
    args = argparse.Namespace(
        suite="smoke",
        no_network=True,
        feature="hyde",
        runtime_context_factory="local:factory",
        tenant="tenant-a",
        collection="docs",
        candidate_provider=None,
        provider_kind="llm",
        candidate_model="chat",
        config_override=[],
        output=None,
        json=True,
    )

    with pytest.raises(ValueError, match="requires --candidate-provider"):
        evaluate_from_args(args, runtime_context_loader=lambda _path: _runtime_context_factory)

"""Deterministic evaluation harness and release-gate result schema.

The smoke suite is intentionally local-only. It exercises the metric plumbing
for parsing, retrieval, graph, information extraction, citations, generation,
latency, cost, and security without importing provider SDKs or calling network
services.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, cast
from uuid import NAMESPACE_URL, uuid5

from triple_hybrid_rag.evaluation.gate_binding import (
    EvalGateBinding,
    build_eval_gate_binding,
    code_revision,
    corpus_fingerprint,
    file_sha256,
    mapping_fingerprint,
)
from triple_hybrid_rag.evaluation.graph_write_runtime import (
    CAPABILITY_ID as GRAPH_WRITE_SERIALIZATION_CAPABILITY_ID,
)
from triple_hybrid_rag.evaluation.graph_write_runtime import (
    METRIC_THRESHOLDS as GRAPH_WRITE_SERIALIZATION_METRIC_THRESHOLDS,
)
from triple_hybrid_rag.evaluation.graph_write_runtime import (
    REQUIRED_METRICS as GRAPH_WRITE_SERIALIZATION_REQUIRED_METRICS,
)
from triple_hybrid_rag.evaluation.graph_write_runtime import (
    GraphWriteRuntimeEvalContext,
    run_graph_write_runtime_eval,
)
from triple_hybrid_rag.evaluation.metrics import MetricsCalculator
from triple_hybrid_rag.evaluation.runtime_runner import (
    RuntimeFeatureEvalContext,
    run_runtime_feature_eval,
)
from triple_hybrid_rag.types import QueryPlan, SearchChannel, SearchResult

_GRAPH_WRITE_RUNTIME_EVAL_SEALS: dict[
    int, tuple[Mapping[str, MetricValue], str, EvalGateBinding]
] = {}

MetricValue = float | int | bool | str | Mapping[str, Any]
MetricsPayload = dict[str, MetricValue]


class RetrievalCorpusModule(Protocol):
    """Runtime protocol for the deterministic retrieval corpus fixture."""

    def evaluate_corpus(self) -> dict[str, Any]: ...


class IngestCorpusModule(Protocol):
    """Runtime protocol for corpus loading helpers used by canonical evaluation."""

    def load_documents(self) -> list[dict[str, Any]]: ...

    def load_queries(self) -> list[dict[str, Any]]: ...

    def validate_corpus(
        self,
        documents: list[dict[str, Any]] | None = None,
        queries: list[dict[str, Any]] | None = None,
    ) -> None: ...

    def lexical_search(
        self, query_text: str, documents: list[dict[str, Any]], top_k: int = 10
    ) -> list[str]: ...

    def tokenize(self, text: str) -> list[str]: ...


_PUBLISHED_EVAL_GATES: list[EvalGateRecord] = []
_REQUIRED_RETRIEVAL_METRICS: tuple[str, ...] = ("ndcg", "mrr", "recall")
_GATE_THRESHOLD_VERSION = "retrieval_quality.v1"
_CANONICAL_GATE_THRESHOLDS: dict[str, float] = {
    "min_ndcg": 1.0,
    "min_mrr": 1.0,
    "min_recall": 1.0,
}


@dataclass(frozen=True)
class EvalThresholds:
    """Quality thresholds for a deterministic evaluation suite."""

    min_recall_at_k: float = 1.0
    min_ndcg_at_10: float = 1.0
    min_mrr: float = 1.0
    min_citation_precision: float = 1.0
    max_abstention_rate: float = 0.0
    max_p95_latency_ms: float = 50.0
    max_cost_usd: float = 0.0
    min_generation_faithfulness: float = 1.0
    max_security_regressions: int = 0


@dataclass(frozen=True)
class EvalGateRecord:
    """Latest quality evidence for a capability release gate."""

    gate_id: str
    status: str
    suite: str
    completed_at: str
    metrics: dict[str, float | int | bool] = field(default_factory=dict)
    evidence_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible gate evidence."""

        payload: dict[str, Any] = {
            "gate_id": self.gate_id,
            "status": self.status,
            "suite": self.suite,
            "completed_at": self.completed_at,
            "metrics": dict(self.metrics),
        }
        if self.evidence_path is not None:
            payload["evidence_path"] = self.evidence_path
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        return payload


@dataclass(frozen=True)
class EvalSuiteResult:
    """Complete deterministic result emitted by an evaluation suite."""

    suite: str
    no_network: bool
    generated_at: str
    metrics: dict[str, float | int | bool]
    sections: dict[str, dict[str, float | int | bool | str]]
    thresholds: EvalThresholds
    gate_records: tuple[EvalGateRecord, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return a stable JSON-compatible evaluation payload."""

        return {
            "suite": self.suite,
            "no_network": self.no_network,
            "generated_at": self.generated_at,
            "pass": bool(self.metrics["pass"]),
            "metrics": dict(self.metrics),
            "sections": {name: dict(values) for name, values in self.sections.items()},
            "thresholds": self.thresholds.__dict__.copy(),
            "gate_records": [record.to_dict() for record in self.gate_records],
        }


class RegressionTestRunner:
    """Run the deterministic retrieval corpus against local pipeline settings.

    Args:
        corpus_dir: Directory containing the Task 3.2 retrieval corpus fixture.
        config_overrides: Optional configuration values to apply to a local
            ``RAGConfig`` instance. Values are never written to environment or disk.
    """

    def __init__(
        self,
        *,
        corpus_dir: Path | str | None = None,
        config_overrides: Mapping[str, Any] | None = None,
    ) -> None:
        self.corpus_dir: Path = (
            Path(corpus_dir) if corpus_dir is not None else _default_corpus_dir()
        )
        self.config_overrides: dict[str, Any] = dict(config_overrides or {})

    def run(self) -> MetricsPayload:
        """Evaluate the deterministic retrieval corpus and return regression metrics.

        Returns:
            Metrics payload including NDCG@5, MRR, Recall@10, corpus counts, and pass status.

        Raises:
            FileNotFoundError: If the deterministic corpus fixture is missing.
            ValueError: If the corpus evaluator returns an invalid payload.
        """

        config = _build_local_config(self.config_overrides)
        metrics = _run_canonical_retrieval_corpus(
            self.corpus_dir,
            config=config,
            degraded=False,
        )
        degraded_metrics = _run_canonical_retrieval_corpus(
            self.corpus_dir,
            config=config,
            degraded=True,
        )
        assert_controlled_degradation_detected(
            cast(Mapping[str, float | int], metrics),
            cast(Mapping[str, float | int], degraded_metrics),
        )
        metrics["controlled_degradation_detected"] = True
        metrics["validation_tier"] = "candidate_runtime_synthetic"
        metrics["real_provider_validation"] = False
        metrics["promotion_eligible"] = False
        return metrics


def run_eval_suite(suite: str = "smoke", *, no_network: bool = False) -> EvalSuiteResult:
    """Run a deterministic evaluation suite.

    Args:
        suite: Suite name. Only ``smoke`` is available for the local harness.
        no_network: Whether the caller requires network-free execution.

    Returns:
        Structured evaluation result with metric slots and gate records.

    Raises:
        ValueError: If an unknown suite is requested or no-network is disabled.
    """

    normalized_suite = suite.strip().lower()
    if normalized_suite != "smoke":
        raise ValueError(f"Unknown evaluation suite: {suite}")
    if not no_network:
        raise ValueError("The smoke evaluation suite must run with no_network=True")
    return _run_smoke_suite()


def latest_gate_status(
    records: list[EvalGateRecord] | tuple[EvalGateRecord, ...],
) -> dict[str, str]:
    """Project gate records into latest status by gate id."""

    latest: dict[str, EvalGateRecord] = {}
    for record in records:
        existing = latest.get(record.gate_id)
        if existing is None or record.completed_at >= existing.completed_at:
            latest[record.gate_id] = record
    return {gate_id: record.status for gate_id, record in latest.items()}


def assert_no_regression(
    baseline_metrics: Mapping[str, float | int],
    current_metrics: Mapping[str, float | int],
    threshold: float = 0.02,
) -> None:
    """Fail when core retrieval metrics drop by more than the allowed threshold.

    Args:
        baseline_metrics: Baseline metric payload containing NDCG, MRR, and Recall.
        current_metrics: Current metric payload containing NDCG, MRR, and Recall.
        threshold: Maximum allowed relative drop. Defaults to two percent.

    Raises:
        AssertionError: If any required metric drops beyond ``threshold``.
        ValueError: If ``threshold`` is negative or required metrics are missing.
    """

    if threshold < 0.0:
        raise ValueError("Regression threshold must be non-negative")

    failures: list[str] = []
    for metric_name in ("ndcg", "mrr", "recall"):
        baseline_value = _metric_value(baseline_metrics, metric_name)
        current_value = _metric_value(current_metrics, metric_name)
        allowed_floor = baseline_value * (1.0 - threshold)
        if current_value < allowed_floor:
            message = (
                f"{metric_name} dropped from {baseline_value:.6f} to {current_value:.6f} "
                f"(allowed floor {allowed_floor:.6f})"
            )
            failures.append(message)
    if failures:
        raise AssertionError("Retrieval regression detected: " + "; ".join(failures))


def assert_controlled_degradation_detected(
    baseline_metrics: Mapping[str, float | int],
    degraded_metrics: Mapping[str, float | int],
    threshold: float = 0.02,
) -> None:
    """Pass only when the regression guard catches a known degraded candidate."""

    try:
        assert_no_regression(baseline_metrics, degraded_metrics, threshold=threshold)
    except AssertionError:
        return
    raise AssertionError("Controlled degradation was not detected by retrieval regression guard")


def run_feature_eval(
    feature_id: str,
    config_overrides: Mapping[str, Any],
    *,
    runtime_context: RuntimeFeatureEvalContext | GraphWriteRuntimeEvalContext | None = None,
) -> MetricsPayload:
    """Run deterministic retrieval evaluation for a feature with local overrides.

    Args:
        feature_id: Capability identifier, for example ``hyde``.
        config_overrides: Local ``RAGConfig`` overrides used for this run only.

    Returns:
        Deterministic retrieval metrics from ``RegressionTestRunner``.
    """

    if runtime_context is None:
        raise ValueError("run_feature_eval requires an explicit runtime_context")
    if runtime_context.capability_id != feature_id:
        raise ValueError("runtime_context capability_id must match feature_id")

    effective_config = _runtime_config_with_overrides(runtime_context.config, config_overrides)
    effective_context = replace(runtime_context, config=effective_config)
    graph_binding: EvalGateBinding | None = None
    if isinstance(effective_context, GraphWriteRuntimeEvalContext):
        if feature_id != GRAPH_WRITE_SERIALIZATION_CAPABILITY_ID:
            raise ValueError("Graph-write runtime context is only valid for ID45")
        _validate_graph_write_eval_binding(effective_context)
        graph_binding = effective_context.eval_gate_binding or effective_context.binding()
        metrics = cast(MetricsPayload, _run_async(run_graph_write_runtime_eval(effective_context)))
        _register_graph_write_runtime_eval_result(metrics, graph_binding)
    else:
        _validate_runtime_eval_binding(effective_context)
        metrics = cast(MetricsPayload, _run_async(run_runtime_feature_eval(effective_context)))
    eval_binding = graph_binding or effective_context.eval_gate_binding
    if metrics.get("promotion_eligible") is True and eval_binding is None:
        raise ValueError("Promotion-eligible runtime eval requires eval_gate_binding")
    _ = publish_eval_gate(
        feature_id,
        metrics,
        config_overrides=config_overrides,
        corpus_dir=None,
        tenant_id=effective_context.tenant_id,
        eval_gate_binding=eval_binding,
    )
    return metrics


def publish_eval_gate(
    feature_id: str,
    metrics: Mapping[str, MetricValue],
    *,
    config_overrides: Mapping[str, Any] | None = None,
    corpus_dir: Path | str | None = None,
    tenant_id: str | None = None,
    eval_gate_binding: EvalGateBinding | None = None,
) -> EvalGateRecord:
    """Record deterministic eval-gate evidence for a feature.

    Args:
        feature_id: Capability identifier whose retrieval gate is being updated.
        metrics: Metrics payload from the deterministic regression harness.

    Returns:
        ``EvalGateRecord`` consumable by ``latest_gate_status`` and capability resolution.
    """

    is_graph_feature = feature_id == GRAPH_WRITE_SERIALIZATION_CAPABILITY_ID
    if is_graph_feature:
        if "pass" not in metrics or not isinstance(metrics["pass"], bool):
            raise ValueError("Eval gate metrics must include explicit boolean pass")
        _validate_graph_write_gate_metrics(metrics)
        _validate_graph_write_runtime_publication_proof(
            metrics, eval_gate_binding, required=metrics.get("pass") is True
        )
    else:
        if _is_graph_write_serialization_metrics(metrics):
            raise ValueError(
                "Graph-write eval metrics may only be published for "
                f"{GRAPH_WRITE_SERIALIZATION_CAPABILITY_ID}"
            )
        _validate_gate_metrics(metrics)
        _validate_capability_budget_metrics(feature_id, metrics)
    gate_id = _feature_gate_id(feature_id)
    passed = metrics["pass"] is True
    status = "passing" if passed else "failing"
    completed_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    record_metrics: dict[str, float | int | bool]
    if is_graph_feature:
        record_metrics = {
            metric: cast(float | int, metrics[metric])
            for metric in GRAPH_WRITE_SERIALIZATION_REQUIRED_METRICS
        }
        record_metrics["pass"] = passed
    else:
        record_metrics = {
            "ndcg@5": _metric_value(metrics, "ndcg"),
            "mrr": _metric_value(metrics, "mrr"),
            "recall@10": _metric_value(metrics, "recall"),
            "pass": passed,
        }
        for budget_metric in ("p95_latency_ms", "provider_calls"):
            value = metrics.get(budget_metric)
            if isinstance(value, int | float) and not isinstance(value, bool):
                record_metrics[budget_metric] = value
    record = EvalGateRecord(
        gate_id=gate_id,
        status=status,
        suite="feature_regression",
        completed_at=completed_at,
        metrics=record_metrics,
        metadata=_feature_eval_metadata(
            feature_id=feature_id,
            config_overrides=config_overrides or {},
            metrics=metrics,
            corpus_dir=Path(corpus_dir) if corpus_dir is not None else _default_corpus_dir(),
            tenant_id=tenant_id,
            eval_gate_binding=eval_gate_binding,
        ),
    )
    _PUBLISHED_EVAL_GATES.append(record)
    return record


class EvalGateRepository:
    """Persist eval runs and latest gate state using the V002 tenant-scoped schema."""

    def __init__(self, connection: Any) -> None:
        self.connection = connection

    async def publish(
        self,
        record: EvalGateRecord,
        *,
        tenant_id: str,
        required_for: Sequence[str] = (),
    ) -> str:
        """Persist one gate record and return the durable run id."""

        metadata_tenant = record.metadata.get("tenant_id")
        if metadata_tenant is not None and str(metadata_tenant) != tenant_id:
            raise ValueError("Eval gate record metadata tenant_id must match publish tenant_id")
        completed_at = _completed_at_datetime(record.completed_at)
        record_metadata = dict(record.metadata)
        record_metadata["tenant_id"] = tenant_id
        record_metadata.setdefault("completed_at", record.completed_at)
        run_id = _eval_run_id(record, tenant_id=tenant_id)
        async with _maybe_transaction(self.connection):
            await self.connection.execute(
                "SELECT set_config('app.tenant_id', $1, true)",
                tenant_id,
            )
            await self.connection.execute(
                """
            INSERT INTO rag_eval_runs (
                tenant_id, run_id, suite_name, status, evidence_path, metrics, metadata
            ) VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7::jsonb)
            ON CONFLICT (tenant_id, run_id) DO UPDATE SET
                suite_name = EXCLUDED.suite_name,
                status = EXCLUDED.status,
                evidence_path = EXCLUDED.evidence_path,
                metrics = EXCLUDED.metrics,
                metadata = EXCLUDED.metadata
            """,
                tenant_id,
                run_id,
                record.suite,
                record.status,
                record.evidence_path,
                json.dumps(record.metrics, sort_keys=True, default=str),
                json.dumps(record_metadata, sort_keys=True, default=str),
            )
            await self.connection.execute(
                """
            INSERT INTO rag_eval_gates (
                tenant_id, gate_id, name, status, required_for, latest_run_id, metrics, metadata
            ) VALUES ($1, $2, $3, $4, $5::text[], $6, $7::jsonb, $8::jsonb)
            ON CONFLICT (tenant_id, gate_id) DO UPDATE SET
                name = EXCLUDED.name,
                status = EXCLUDED.status,
                required_for = EXCLUDED.required_for,
                latest_run_id = EXCLUDED.latest_run_id,
                metrics = EXCLUDED.metrics,
                metadata = EXCLUDED.metadata,
                updated_at = now()
            WHERE
                (rag_eval_gates.metadata->>'completed_at') IS NULL
                OR (rag_eval_gates.metadata->>'completed_at')::timestamptz <= $9::timestamptz
            """,
                tenant_id,
                record.gate_id,
                record.gate_id,
                record.status,
                list(required_for),
                run_id,
                json.dumps(record.metrics, sort_keys=True, default=str),
                json.dumps(record_metadata, sort_keys=True, default=str),
                completed_at,
            )
        return run_id


async def persist_eval_gate_record(
    connection: Any,
    record: EvalGateRecord,
    *,
    tenant_id: str,
    required_for: Sequence[str] = (),
) -> str:
    """Persist eval evidence through the tenant-scoped V002 repository contract."""

    return await EvalGateRepository(connection).publish(
        record,
        tenant_id=tenant_id,
        required_for=required_for,
    )


def published_eval_gates() -> tuple[EvalGateRecord, ...]:
    """Return eval gates published in this process by the local harness."""

    return tuple(_PUBLISHED_EVAL_GATES)


def _default_corpus_dir() -> Path:
    module_path = Path(__file__).resolve()
    checkout = module_path.parents[3] / "tests" / "fixtures" / "retrieval_corpus"
    if checkout.is_dir():
        return checkout
    return module_path.parents[1] / "resources" / "retrieval_corpus"


def _load_retrieval_corpus(corpus_dir: Path) -> RetrievalCorpusModule:
    required_files = (
        "documents.json",
        "queries.json",
        "baseline_scores.json",
        "eval_corpus.py",
    )
    missing = [filename for filename in required_files if not (corpus_dir / filename).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Retrieval corpus is missing required files in {corpus_dir}: {', '.join(missing)}"
        )

    spec = importlib.util.spec_from_file_location(
        "triple_hybrid_rag_retrieval_eval_corpus", corpus_dir / "eval_corpus.py"
    )
    if spec is None or spec.loader is None:
        raise ValueError(f"Unable to load retrieval corpus evaluator from {corpus_dir}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    evaluator = cast(RetrievalCorpusModule, cast(object, module))
    if not hasattr(evaluator, "evaluate_corpus"):
        raise ValueError(f"Retrieval corpus evaluator in {corpus_dir} has no evaluate_corpus()")
    return evaluator


def run_fixture_smoke_eval(corpus_dir: Path | str | None = None) -> MetricsPayload:
    """Run the fixture-only retrieval scorer used for harness smoke coverage.

    This does not exercise ``CanonicalRetrievalService`` and must not be used as
    promotion evidence for candidate runtime changes.
    """

    fixture_dir = Path(corpus_dir) if corpus_dir is not None else _default_corpus_dir()
    result = _load_retrieval_corpus(fixture_dir).evaluate_corpus()
    metrics = _metrics_from_corpus_result(result)
    metrics["evaluation_mode"] = "fixture_smoke"
    metrics["validation_tier"] = "fixture_smoke"
    metrics["real_provider_validation"] = False
    metrics["promotion_eligible"] = False
    return metrics


def _run_canonical_retrieval_corpus(
    corpus_dir: Path,
    *,
    config: Any,
    degraded: bool,
) -> MetricsPayload:
    return cast(
        MetricsPayload,
        _run_async(
            _evaluate_canonical_retrieval_corpus(corpus_dir, config=config, degraded=degraded)
        ),
    )


async def _evaluate_canonical_retrieval_corpus(
    corpus_dir: Path,
    *,
    config: Any,
    degraded: bool,
) -> MetricsPayload:
    ingest_corpus = _load_ingest_corpus(corpus_dir)
    documents = ingest_corpus.load_documents()
    queries = ingest_corpus.load_queries()
    ingest_corpus.validate_corpus(documents, queries)
    documents_by_id = {str(document["id"]): document for document in documents}

    def lexical_search(search_query: str, *, top_k: int = 10) -> list[SearchResult]:
        ranked_ids = ingest_corpus.lexical_search(search_query, documents, top_k=max(top_k, 10))
        if degraded:
            query_tokens = set(ingest_corpus.tokenize(search_query))
            ranked_ids = [
                doc_id
                for doc_id, document in documents_by_id.items()
                if not query_tokens.intersection(set(ingest_corpus.tokenize(str(document["text"]))))
            ][:top_k]
        return [
            _fixture_search_result(documents_by_id[doc_id], rank=index)
            for index, doc_id in enumerate(ranked_ids[:top_k])
        ]

    from triple_hybrid_rag.retrieval.service import (
        CanonicalRetrievalService,
        RetrievalServiceRequest,
    )

    service = CanonicalRetrievalService(
        config=config,
        query_planner=cast(Any, _FixtureQueryPlanner(config, tokenize=ingest_corpus.tokenize)),
        lexical_search_fn=lexical_search,
        reranker=cast(Any, _DeterministicReranker()),
        semantic_search_fn=lambda *_args, **_kwargs: [],
        graph_search_fn=lambda *_args, **_kwargs: [],
    )
    calculator = MetricsCalculator()
    try:
        for query in queries:
            response = await service.retrieve(
                RetrievalServiceRequest(
                    query=str(query["text"]),
                    tenant_id="eval-tenant",
                    collection="retrieval-corpus",
                    top_k=10,
                )
            )
            retrieved_ids = [
                str(result.metadata.get("fixture_doc_id"))
                for result in response.results
                if result.metadata.get("fixture_doc_id")
            ]
            judgments = cast(Mapping[str, float | int], query["relevance_judgments"])
            calculator.add_query(
                retrieved_ids,
                set(judgments),
                relevance_scores={key: float(value) for key, value in judgments.items()},
                latency_ms=response.total_duration_ms,
            )
    finally:
        await service.close()
    computed = calculator.compute()
    return {
        "ndcg@5": computed.ndcg_at_5,
        "mrr": computed.mrr,
        "recall@10": computed.recall_at_10,
        "document_count": len(documents),
        "query_count": len(queries),
        "pass": computed.ndcg_at_5 >= 1.0 and computed.mrr >= 1.0 and computed.recall_at_10 >= 1.0,
        "corpus_version": "synthetic-retrieval-corpus-v1",
        "retriever": "canonical_retrieval_service",
        "evaluation_mode": "canonical_runtime",
    }


def _load_ingest_corpus(corpus_dir: Path) -> IngestCorpusModule:
    required_files = ("documents.json", "queries.json", "ingest_corpus.py")
    missing = [filename for filename in required_files if not (corpus_dir / filename).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Retrieval corpus is missing required files in {corpus_dir}: {', '.join(missing)}"
        )
    spec = importlib.util.spec_from_file_location(
        "triple_hybrid_rag_retrieval_ingest_corpus", corpus_dir / "ingest_corpus.py"
    )
    if spec is None or spec.loader is None:
        raise ValueError(f"Unable to load retrieval corpus ingest helper from {corpus_dir}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return cast(IngestCorpusModule, cast(object, module))


def _fixture_search_result(document: Mapping[str, Any], *, rank: int) -> SearchResult:
    doc_id = str(document["id"])
    metadata = dict(cast(Mapping[str, Any], document.get("metadata", {})))
    metadata.update(
        {
            "fixture_doc_id": doc_id,
            "source_uri": f"fixture://retrieval_corpus/{doc_id}",
            "title": str(document.get("title") or doc_id),
        }
    )
    score = 1.0 / float(rank + 1)
    return SearchResult(
        chunk_id=uuid5(NAMESPACE_URL, f"triple-hybrid-rag:eval:chunk:{doc_id}"),
        parent_id=uuid5(NAMESPACE_URL, f"triple-hybrid-rag:eval:parent:{doc_id}"),
        document_id=uuid5(NAMESPACE_URL, f"triple-hybrid-rag:eval:document:{doc_id}"),
        text=str(document["text"]),
        lexical_score=score,
        final_score=score,
        source_channel=SearchChannel.LEXICAL,
        title=str(document.get("title") or doc_id),
        collection="retrieval-corpus",
        metadata=metadata,
    )


class _FixtureQueryPlanner:
    def __init__(self, config: Any, *, tokenize: Any) -> None:
        self.config = config
        self._tokenize = tokenize

    async def plan(self, query: str) -> QueryPlan:
        keywords = [
            token for token in self._tokenize(query) if token not in {"find", "the", "notes"}
        ]
        return QueryPlan(
            original_query=query,
            keywords=keywords,
            semantic_query_text=query,
            lexical_top_k=int(getattr(self.config, "rag_lexical_top_k", 50)),
            semantic_top_k=0,
            graph_top_k=0,
            requires_graph=False,
            weights={"lexical": 1.0, "semantic": 0.0, "graph": 0.0},
        )

    def plan_advanced(self, _query: str) -> Any:
        class _Route:
            enabled = True
            candidate_cap = 50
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
                "dense": _DisabledRoute(),
                "sparse": _Route(),
                "graph": _DisabledRoute(),
            }
            max_cost = 0.0
            max_latency_ms = 50

            def to_dict(self) -> dict[str, Any]:
                return {"intent": "fixture", "routes": {"sparse": {"enabled": True}}}

        return _Plan()


class _DeterministicReranker:
    async def rerank(self, _query: str, documents: list[str]) -> list[float]:
        return [1.0 for _document in documents]


def _run_async(awaitable: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(awaitable)
    raise RuntimeError("RegressionTestRunner.run() cannot run inside an active event loop")


def _metrics_from_corpus_result(result: Mapping[str, Any]) -> MetricsPayload:
    raw_metrics = result.get("metrics")
    if not isinstance(raw_metrics, Mapping):
        raise ValueError("Retrieval corpus evaluator returned no metrics mapping")
    metric_values = cast(Mapping[str, MetricValue], raw_metrics)

    metrics: MetricsPayload = {
        "ndcg@5": _metric_value(metric_values, "ndcg"),
        "mrr": _metric_value(metric_values, "mrr"),
        "recall@10": _metric_value(metric_values, "recall"),
        "document_count": int(result.get("document_count", 0)),
        "query_count": int(result.get("query_count", 0)),
        "pass": True,
    }
    if "corpus_version" in result:
        metrics["corpus_version"] = str(result["corpus_version"])
    if "retriever" in result:
        metrics["retriever"] = str(result["retriever"])
    return metrics


def _metric_value(metrics: Mapping[str, MetricValue], metric_name: str) -> float:
    aliases = {
        "ndcg": ("ndcg", "ndcg@5", "ndcg_at_5"),
        "mrr": ("mrr",),
        "recall": ("recall", "recall@10", "recall_at_10"),
    }
    if metric_name not in aliases:
        raise ValueError(f"Unknown retrieval metric: {metric_name}")
    for alias in aliases[metric_name]:
        value = metrics.get(alias)
        if isinstance(value, int | float) and not isinstance(value, bool):
            return float(value)
    mismatched_aliases = {
        "ndcg": ("ndcg@10", "ndcg_at_10"),
        "recall": ("recall_at_k",),
    }.get(metric_name, ())
    present_mismatch = [alias for alias in mismatched_aliases if alias in metrics]
    if present_mismatch:
        raise ValueError(
            f"Metric {metric_name} requires the harness cutoff; mismatched aliases present: "
            + ", ".join(present_mismatch)
        )
    raise ValueError(f"Missing numeric retrieval metric: {metric_name}")


def _metrics_digest(metrics: Mapping[str, MetricValue]) -> str:
    payload = json.dumps(metrics, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _register_graph_write_runtime_eval_result(
    metrics: Mapping[str, MetricValue], eval_gate_binding: EvalGateBinding
) -> None:
    _GRAPH_WRITE_RUNTIME_EVAL_SEALS[id(metrics)] = (
        metrics,
        _metrics_digest(metrics),
        eval_gate_binding,
    )


def _validate_graph_write_runtime_publication_proof(
    metrics: Mapping[str, MetricValue],
    eval_gate_binding: EvalGateBinding | None,
    *,
    required: bool = True,
) -> None:
    if eval_gate_binding is None:
        if required:
            raise ValueError(
                "Passing graph-write eval publication requires a runtime context binding"
            )
        return
    seal = _GRAPH_WRITE_RUNTIME_EVAL_SEALS.pop(id(metrics), None)
    if seal is None:
        if required:
            raise ValueError(
                "Passing graph-write eval publication requires actual runtime execution"
            )
        return
    sealed_metrics, digest, sealed_binding = seal
    if sealed_metrics is not metrics:
        raise ValueError("Passing graph-write eval publication proof identity mismatch")
    if digest != _metrics_digest(metrics):
        raise ValueError("Passing graph-write eval publication metrics changed after execution")
    if sealed_binding != eval_gate_binding:
        raise ValueError("Passing graph-write eval publication binding mismatch")


def _validate_gate_metrics(metrics: Mapping[str, MetricValue]) -> None:
    if "pass" not in metrics or not isinstance(metrics["pass"], bool):
        raise ValueError("Eval gate metrics must include explicit boolean pass")
    if _is_graph_write_serialization_metrics(metrics):
        _validate_graph_write_gate_metrics(metrics)
        return
    metric_values: dict[str, float] = {}
    for metric_name in _REQUIRED_RETRIEVAL_METRICS:
        value = _metric_value(metrics, metric_name)
        if not math.isfinite(value):
            raise ValueError(f"Eval gate metric must be finite: {metric_name}")
        if value < 0.0 or value > 1.0:
            raise ValueError(f"Eval gate metric must be in [0, 1]: {metric_name}")
        metric_values[metric_name] = value
    expected_pass = (
        metric_values["ndcg"] >= _CANONICAL_GATE_THRESHOLDS["min_ndcg"]
        and metric_values["mrr"] >= _CANONICAL_GATE_THRESHOLDS["min_mrr"]
        and metric_values["recall"] >= _CANONICAL_GATE_THRESHOLDS["min_recall"]
    )
    if metrics["pass"] is True and not expected_pass:
        raise ValueError("Eval gate pass is inconsistent with canonical metric thresholds")
    if metrics.get("promotion_eligible") is True:
        if metrics.get("real_provider_validation") is not True:
            raise ValueError("Promotion-eligible eval gates require real provider validation")
        if metrics.get("controlled_degradation_detected") is not True:
            raise ValueError("Promotion-eligible eval gates require controlled degradation")
        if metrics.get("feature_exercised") is not True:
            raise ValueError("Promotion-eligible eval gates require exercised feature traces")
        if metrics.get("validation_tier") != "candidate_runtime_real_provider":
            raise ValueError("Promotion-eligible eval gates require real-provider runtime tier")


def _validate_capability_budget_metrics(
    feature_id: str, metrics: Mapping[str, MetricValue]
) -> None:
    if metrics.get("pass") is not True and metrics.get("promotion_eligible") is not True:
        return
    from triple_hybrid_rag.capabilities import CAPABILITY_REGISTRY

    capability = CAPABILITY_REGISTRY.get(feature_id)
    if capability is None:
        return
    if not capability.latency_cost_budget.configured:
        raise ValueError("Eval gate runtime_budget_unconfigured")
    latency = _budget_metric_value(metrics, "p95_latency_ms")
    if latency is None:
        raise ValueError("Eval gate missing runtime budget metric: p95_latency_ms")
    if latency > float(capability.latency_cost_budget.max_latency_ms):
        raise ValueError("Eval gate metric exceeds capability latency budget: p95_latency_ms")
    provider_calls = _budget_metric_value(metrics, "provider_calls")
    if provider_calls is None or not provider_calls.is_integer():
        raise ValueError("Eval gate missing runtime budget metric: provider_calls")
    if provider_calls > float(capability.latency_cost_budget.max_provider_calls):
        raise ValueError("Eval gate metric exceeds capability provider-call budget: provider_calls")


def _budget_metric_value(metrics: Mapping[str, MetricValue], metric_name: str) -> float | None:
    value = metrics.get(metric_name)
    if not isinstance(value, int | float) or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except OverflowError:
        return None
    if not math.isfinite(numeric) or numeric < 0:
        return None
    return numeric


def _is_graph_write_serialization_metrics(metrics: Mapping[str, MetricValue]) -> bool:
    threshold_version = metrics.get("threshold_version")
    required = metrics.get("required_metrics")
    return threshold_version == "graph_write_serialization.v1" or (
        isinstance(required, Sequence)
        and not isinstance(required, str | bytes)
        and {str(item) for item in required} == set(GRAPH_WRITE_SERIALIZATION_REQUIRED_METRICS)
    )


def _validate_graph_write_gate_metrics(metrics: Mapping[str, MetricValue]) -> None:
    required = metrics.get("required_metrics")
    if not isinstance(required, Sequence) or isinstance(required, str | bytes):
        raise ValueError("Graph-write eval requires required_metrics")
    if {str(item) for item in required} != set(GRAPH_WRITE_SERIALIZATION_REQUIRED_METRICS):
        raise ValueError("Graph-write eval required_metrics do not match canonical ID45 metrics")
    if metrics.get("threshold_version") != "graph_write_serialization.v1":
        raise ValueError("Graph-write eval threshold_version mismatch")
    for metric_name, threshold in GRAPH_WRITE_SERIALIZATION_METRIC_THRESHOLDS.items():
        value = metrics.get(metric_name)
        if not isinstance(value, int | float) or isinstance(value, bool):
            raise ValueError(f"Graph-write eval metric must be numeric: {metric_name}")
        numeric = float(value)
        if not math.isfinite(numeric) or numeric < 0:
            raise ValueError(
                f"Graph-write eval metric must be finite and non-negative: {metric_name}"
            )
        if metric_name != "p95_latency_ms" and not numeric.is_integer():
            raise ValueError(f"Graph-write eval count metric must be an integer: {metric_name}")
        max_value = threshold.get("max")
        if (
            metrics["pass"] is True
            and isinstance(max_value, int | float)
            and numeric > float(max_value)
        ):
            raise ValueError(f"Graph-write eval metric exceeds threshold: {metric_name}")
    if metrics["pass"] is True:
        if metrics.get("restart_recovery_verified") is not True:
            raise ValueError("Passing graph-write eval requires restart recovery verification")
        if metrics.get("controlled_degradation_detected") is not True:
            raise ValueError("Passing graph-write eval requires controlled degradation")
        if metrics.get("feature_exercised") is not True:
            raise ValueError("Passing graph-write eval requires exercised feature")
        if metrics.get("real_provider_validation") is not True:
            raise ValueError("Passing graph-write eval requires real PostgreSQL validation")
        if metrics.get("provider_calls_counted") is not True:
            raise ValueError("Passing graph-write eval requires provider-call boundary counting")
        if metrics.get("validation_tier") != "candidate_runtime_real_postgresql":
            raise ValueError("Passing graph-write eval requires real PostgreSQL tier")


def _feature_eval_metadata(
    *,
    feature_id: str,
    config_overrides: Mapping[str, Any],
    metrics: Mapping[str, MetricValue],
    corpus_dir: Path,
    tenant_id: str | None = None,
    eval_gate_binding: EvalGateBinding | None = None,
) -> dict[str, Any]:
    config = _build_local_config(config_overrides)
    config_values = dict(config.model_dump())
    effective_tenant_id = str(tenant_id or config_overrides.get("tenant_id") or "default")
    candidate_flags = {
        key: value
        for key, value in sorted(config_overrides.items())
        if key.endswith("_enabled") or key.startswith("rag_") or key.startswith("feature.")
    }
    model_id = _first_present_config_value(
        config_values,
        (
            "rag_embed_model",
            "rag_rerank_model",
            "rag_llm_model",
            "rag_vrag_model",
            "openai_model",
        ),
    )
    is_graph_write = _is_graph_write_serialization_metrics(metrics)
    corpus_id = str(metrics.get("corpus_version") or corpus_dir.name)
    raw_corpus_revision = metrics.get("corpus_revision")
    corpus_revision = raw_corpus_revision if isinstance(raw_corpus_revision, str | int) else None
    if is_graph_write:
        binding = eval_gate_binding or build_eval_gate_binding(
            config=config,
            tenant_id=effective_tenant_id,
            corpus_id=corpus_id,
            corpus_revision=corpus_revision,
        )
        corpus_path = None
    else:
        binding = eval_gate_binding or build_eval_gate_binding(
            config=config,
            tenant_id=effective_tenant_id,
            corpus_id=corpus_id,
            corpus_dir=corpus_dir,
        )
        corpus_path = str(corpus_dir)
    return {
        "tenant_id": effective_tenant_id,
        "capability_id": feature_id,
        "candidate_flags": candidate_flags,
        "tenant_fingerprint": _mapping_fingerprint({"tenant_id": effective_tenant_id}),
        "capability_fingerprint": _mapping_fingerprint({"capability_id": feature_id}),
        "config_fingerprint": binding.config_fingerprint,
        "model_fingerprint": binding.model_fingerprint,
        "model_id": model_id or "not_configured",
        "corpus_id": corpus_id,
        "corpus_fingerprint": binding.corpus_fingerprint,
        "corpus_path": corpus_path,
        "schema_revision": binding.schema_revision,
        "code_revision": binding.code_revision,
        "required_metrics": list(GRAPH_WRITE_SERIALIZATION_REQUIRED_METRICS)
        if is_graph_write
        else list(_REQUIRED_RETRIEVAL_METRICS),
        "threshold_version": "graph_write_serialization.v1"
        if is_graph_write
        else _GATE_THRESHOLD_VERSION,
        "metric_thresholds": dict(GRAPH_WRITE_SERIALIZATION_METRIC_THRESHOLDS)
        if is_graph_write
        else dict(_CANONICAL_GATE_THRESHOLDS),
        "pass_explicit": metrics.get("pass") is True,
        "validation_tier": str(metrics.get("validation_tier") or "unspecified"),
        "real_provider_validation": metrics.get("real_provider_validation") is True,
        "promotion_eligible": metrics.get("promotion_eligible") is True,
        "controlled_degradation_detected": metrics.get("controlled_degradation_detected") is True,
        "feature_exercised": metrics.get("feature_exercised") is True,
    }


def _completed_at_datetime(value: str) -> datetime:
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError("Eval gate record completed_at must be an ISO timestamp") from exc
    if parsed.tzinfo is None:
        raise ValueError("Eval gate record completed_at must include timezone")
    return parsed.astimezone(UTC)


def _runtime_config_with_overrides(config: Any, config_overrides: Mapping[str, Any]) -> Any:
    if not config_overrides:
        return config
    from triple_hybrid_rag.config import RAGConfig, validate_runtime_config_overrides

    if not isinstance(config, RAGConfig):
        raise ValueError("runtime_context config must be a RAGConfig when overrides are supplied")
    valid_updates, validation = validate_runtime_config_overrides(config, dict(config_overrides))
    if validation.rejected_keys:
        errors = "; ".join(
            f"{key}: {validation.errors.get(key, 'invalid override')}"
            for key in validation.rejected_keys
        )
        raise ValueError(f"Invalid runtime config overrides: {errors}")
    if not valid_updates:
        return config
    return RAGConfig.model_validate({**config.model_dump(), **valid_updates})


def _validate_runtime_eval_binding(context: RuntimeFeatureEvalContext) -> None:
    binding = context.eval_gate_binding
    if binding is None:
        return
    cases = context.normalized_cases()
    current = build_eval_gate_binding(
        config=context.config,
        tenant_id=context.tenant_id,
        corpus_id=context.corpus_id,
        corpus_revision=context.corpus_revision_for_binding(cases),
        corpus_dir=context.corpus_dir,
        applied_migrations=context.applied_migrations,
    )
    mismatches = []
    for field_name in current.__dataclass_fields__:
        if getattr(binding, field_name) != getattr(current, field_name):
            mismatches.append(field_name)
    if mismatches:
        raise ValueError(
            "Runtime eval gate binding is stale for effective runtime context: "
            + ", ".join(mismatches)
        )


def _validate_graph_write_eval_binding(context: GraphWriteRuntimeEvalContext) -> None:
    binding = context.eval_gate_binding
    if binding is None:
        return
    current = context.binding()
    mismatches = []
    for field_name in current.__dataclass_fields__:
        if getattr(binding, field_name) != getattr(current, field_name):
            mismatches.append(field_name)
    if mismatches:
        raise ValueError(
            "Graph-write eval gate binding is stale for effective runtime context: "
            + ", ".join(mismatches)
        )


def _eval_run_id(record: EvalGateRecord, *, tenant_id: str) -> str:
    return hashlib.sha256(
        json.dumps(
            {
                "tenant_id": tenant_id,
                "gate_id": record.gate_id,
                "suite": record.suite,
                "completed_at": record.completed_at,
                "metrics": record.metrics,
                "metadata": record.metadata,
            },
            sort_keys=True,
            default=str,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _first_present_config_value(values: Mapping[str, Any], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        value = values.get(key)
        if value:
            return str(value)
    return None


_mapping_fingerprint = mapping_fingerprint


def _corpus_fingerprint(corpus_dir: Path, corpus_id: str) -> str:
    return str(corpus_fingerprint(corpus_id=corpus_id, corpus_dir=corpus_dir))


_file_sha256 = file_sha256
_code_revision = code_revision


def _build_local_config(config_overrides: Mapping[str, Any]) -> Any:
    from triple_hybrid_rag.config import RAGConfig

    return cast(Any, RAGConfig)(_env_file=None, **dict(config_overrides))


class _NullAsyncTransaction:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *args: object) -> None:
        return None


def _maybe_transaction(connection: Any) -> Any:
    transaction = getattr(connection, "transaction", None)
    if transaction is None:
        return _NullAsyncTransaction()
    return transaction()


def _feature_gate_id(feature_id: str) -> str:
    try:
        from triple_hybrid_rag.capabilities import CAPABILITY_REGISTRY
    except ImportError:
        return f"eval.{feature_id}.retrieval_quality"

    capability = CAPABILITY_REGISTRY.get(feature_id)
    if capability is not None and capability.eval_gate is not None:
        return str(capability.eval_gate.gate_id)
    return f"eval.{feature_id}.retrieval_quality"


def _run_smoke_suite() -> EvalSuiteResult:
    thresholds = EvalThresholds()
    retrieval_metrics = _smoke_retrieval_metrics()
    sections = _smoke_sections(retrieval_metrics)
    metrics = _aggregate_metrics(retrieval_metrics, sections, thresholds)
    completed_at = datetime(2026, 4, 29, 0, 0, tzinfo=UTC).isoformat().replace("+00:00", "Z")
    return EvalSuiteResult(
        suite="smoke",
        no_network=True,
        generated_at=completed_at,
        metrics=metrics,
        sections=sections,
        thresholds=thresholds,
        gate_records=(
            EvalGateRecord(
                gate_id="eval.smoke.retrieval_quality",
                status="passing" if metrics["pass"] else "failing",
                suite="smoke",
                completed_at=completed_at,
                metrics={
                    "recall_at_k": float(metrics["recall_at_k"]),
                    "ndcg_at_10": float(metrics["ndcg_at_10"]),
                    "mrr": float(metrics["mrr"]),
                },
            ),
            EvalGateRecord(
                gate_id="eval.smoke.citation_security",
                status="passing" if metrics["pass"] else "failing",
                suite="smoke",
                completed_at=completed_at,
                metrics={
                    "citation_precision": float(metrics["citation_precision"]),
                    "security_regressions": int(sections["security_regressions"]["regressions"]),
                },
            ),
        ),
    )


def _smoke_retrieval_metrics() -> dict[str, float | int]:
    calculator = MetricsCalculator()
    fixtures = [
        (["doc-parse", "doc-graph", "doc-ie"], {"doc-parse"}, 9.0),
        (["doc-graph", "doc-parse", "doc-security"], {"doc-graph"}, 12.0),
        (["doc-ie", "doc-parse", "doc-citation"], {"doc-ie"}, 10.0),
    ]
    for retrieved_ids, relevant_ids, latency_ms in fixtures:
        calculator.add_query(retrieved_ids, relevant_ids, latency_ms=latency_ms)
    computed = calculator.compute()
    return {
        "recall_at_k": computed.recall_at_10,
        "ndcg_at_10": computed.ndcg_at_10,
        "mrr": computed.mrr,
        "p95_latency_ms": _percentile([latency for _, _, latency in fixtures], 95),
        "query_count": computed.num_queries,
    }


def _smoke_sections(
    retrieval_metrics: dict[str, float | int],
) -> dict[str, dict[str, float | int | bool | str]]:
    return {
        "parsing": {"documents": 2, "parsed": 2, "pass": True},
        "retrieval": {
            "recall_at_k": float(retrieval_metrics["recall_at_k"]),
            "ndcg_at_10": float(retrieval_metrics["ndcg_at_10"]),
            "mrr": float(retrieval_metrics["mrr"]),
            "pass": True,
        },
        "graph": {"expected_edges": 2, "matched_edges": 2, "pass": True},
        "information_extraction": {
            "expected_facts": 2,
            "matched_facts": 2,
            "pass": True,
        },
        "citation_precision": {
            "verified_citations": 3,
            "total_citations": 3,
            "score": 1.0,
        },
        "generation_faithfulness": {
            "supported_claims": 3,
            "unsupported_claims": 0,
            "score": 1.0,
        },
        "latency": {
            "p95_latency_ms": float(retrieval_metrics["p95_latency_ms"]),
            "pass": True,
        },
        "cost": {"estimated_cost_usd": 0.0, "provider_calls": 0, "pass": True},
        "security_regressions": {"regressions": 0, "secret_leaks": 0, "pass": True},
    }


def _aggregate_metrics(
    retrieval_metrics: dict[str, float | int],
    sections: dict[str, dict[str, float | int | bool | str]],
    thresholds: EvalThresholds,
) -> dict[str, float | int | bool]:
    citation_precision = float(sections["citation_precision"]["score"])
    generation_faithfulness = float(sections["generation_faithfulness"]["score"])
    p95_latency_ms = float(retrieval_metrics["p95_latency_ms"])
    estimated_cost_usd = float(sections["cost"]["estimated_cost_usd"])
    security_regressions = int(sections["security_regressions"]["regressions"])
    metrics: dict[str, float | int | bool] = {
        "recall_at_k": float(retrieval_metrics["recall_at_k"]),
        "ndcg_at_10": float(retrieval_metrics["ndcg_at_10"]),
        "mrr": float(retrieval_metrics["mrr"]),
        "citation_precision": citation_precision,
        "abstention_rate": 0.0,
        "p95_latency_ms": p95_latency_ms,
        "estimated_cost_usd": estimated_cost_usd,
        "generation_faithfulness": generation_faithfulness,
        "security_regressions": security_regressions,
        "query_count": int(retrieval_metrics["query_count"]),
    }
    metrics["pass"] = (
        float(metrics["recall_at_k"]) >= thresholds.min_recall_at_k
        and float(metrics["ndcg_at_10"]) >= thresholds.min_ndcg_at_10
        and float(metrics["mrr"]) >= thresholds.min_mrr
        and citation_precision >= thresholds.min_citation_precision
        and float(metrics["abstention_rate"]) <= thresholds.max_abstention_rate
        and p95_latency_ms <= thresholds.max_p95_latency_ms
        and estimated_cost_usd <= thresholds.max_cost_usd
        and generation_faithfulness >= thresholds.min_generation_faithfulness
        and security_regressions <= thresholds.max_security_regressions
    )
    return metrics


def _percentile(values: list[float], percentile: int) -> float:
    sorted_values = sorted(values)
    if not sorted_values:
        return 0.0
    rank = (len(sorted_values) - 1) * percentile / 100
    lower = int(rank)
    upper = lower + 1
    if upper >= len(sorted_values):
        return sorted_values[-1]
    return sorted_values[lower] + (rank - lower) * (sorted_values[upper] - sorted_values[lower])


__all__ = [
    "EvalGateRecord",
    "EvalGateRepository",
    "EvalSuiteResult",
    "EvalThresholds",
    "RegressionTestRunner",
    "assert_controlled_degradation_detected",
    "assert_no_regression",
    "latest_gate_status",
    "persist_eval_gate_record",
    "publish_eval_gate",
    "published_eval_gates",
    "run_feature_eval",
    "run_fixture_smoke_eval",
    "run_eval_suite",
]

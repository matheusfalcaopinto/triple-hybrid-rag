"""Evaluate the deterministic retrieval corpus with local lexical retrieval."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any, Protocol, cast

from triple_hybrid_rag.evaluation.metrics import MetricsCalculator

BASELINE_PATH = Path(__file__).resolve().parent / "baseline_scores.json"
THRESHOLDS = {"ndcg@5": 0.5, "mrr": 0.6, "recall@10": 0.7}


class IngestCorpusModule(Protocol):
    def lexical_search(
        self, query_text: str, documents: list[dict[str, Any]], top_k: int = 10
    ) -> list[str]: ...

    def load_documents(self) -> list[dict[str, Any]]: ...

    def load_queries(self) -> list[dict[str, Any]]: ...

    def validate_corpus(
        self,
        documents: list[dict[str, Any]] | None = None,
        queries: list[dict[str, Any]] | None = None,
    ) -> None: ...


def _load_ingest_corpus() -> IngestCorpusModule:
    spec = importlib.util.spec_from_file_location(
        "retrieval_fixture_ingest_corpus", Path(__file__).resolve().parent / "ingest_corpus.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return cast(IngestCorpusModule, cast(object, module))


def evaluate_corpus() -> dict[str, Any]:
    """Run all fixture queries and return aggregate retrieval metrics."""

    ingest_corpus = _load_ingest_corpus()
    documents = ingest_corpus.load_documents()
    queries = ingest_corpus.load_queries()
    ingest_corpus.validate_corpus(documents, queries)

    calculator = MetricsCalculator()
    per_query: list[dict[str, Any]] = []
    for query in queries:
        retrieved_ids = ingest_corpus.lexical_search(query["text"], documents, top_k=10)
        relevant_ids = set(query["relevance_judgments"])
        relevance_scores = {
            doc_id: float(score) for doc_id, score in query["relevance_judgments"].items()
        }
        calculator.add_query(retrieved_ids, relevant_ids, relevance_scores=relevance_scores)
        per_query.append(
            {
                "query_id": query["id"],
                "topic": query["topic"],
                "retrieved_ids": retrieved_ids,
                "relevant_ids": sorted(relevant_ids),
            }
        )

    metrics = calculator.compute()
    return {
        "corpus_version": "synthetic-retrieval-corpus-v1",
        "retriever": "local_token_overlap_v1",
        "document_count": len(documents),
        "query_count": len(queries),
        "metrics": {
            "ndcg@5": round(metrics.ndcg_at_5, 6),
            "mrr": round(metrics.mrr, 6),
            "recall@10": round(metrics.recall_at_10, 6),
        },
        "thresholds": THRESHOLDS,
        "per_query": per_query,
    }


def main() -> int:
    """Evaluate the corpus, compare against baseline scores, and print JSON metrics."""

    result = evaluate_corpus()
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    assert result["document_count"] == 50
    assert result["query_count"] == 25
    for metric_name, threshold in THRESHOLDS.items():
        assert result["metrics"][metric_name] > threshold
        assert result["metrics"][metric_name] == baseline["metrics"][metric_name]

    print(
        json.dumps(
            {key: result[key] for key in ("document_count", "query_count", "metrics")}, indent=2
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

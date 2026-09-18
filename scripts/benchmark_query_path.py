#!/usr/bin/env python3
"""Deterministic no-network query-path benchmark for runtime budgets."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.retrieval.service import CanonicalRetrievalService, RetrievalServiceRequest

QUERY_FIXTURES: tuple[str, ...] = (
    "refund policy lookup",
    "compare onboarding policy tradeoffs",
    "map relationships between invoices and vendors",
    "debug failing retrieval timeout",
    "remember my prior preference",
    "find the table on page three",
)


async def main() -> int:
    args = _parse_args()
    if not args.fake_providers:
        raise SystemExit("benchmark_query_path.py only supports --fake-providers in this task")

    config = RAGConfig(
        rag_query_planner_enabled=False,
        rag_graph_enabled=True,
        rag_rerank_enabled=False,
        rag_safety_threshold=0.0,
        rag_runtime_max_total_candidates=24,
        rag_runtime_max_candidates_per_route=4,
        rag_runtime_max_rerank_candidates=8,
        rag_runtime_provider_timeout_ms=750,
        rag_runtime_max_estimated_cost=0.01,
    )
    service = CanonicalRetrievalService(
        config=config,
        lexical_search_fn=_fake_search("lexical"),
        semantic_search_fn=_fake_search("semantic"),
        graph_search_fn=_fake_search("graph"),
    )

    durations_ms: list[float] = []
    route_counts: Counter[str] = Counter()
    budget_degraded = 0
    for index in range(args.queries):
        query = QUERY_FIXTURES[index % len(QUERY_FIXTURES)]
        started = time.perf_counter()
        result = await service.retrieve(
            RetrievalServiceRequest(query=query, trace_id=f"bench-{index}")
        )
        durations_ms.append((time.perf_counter() - started) * 1000)
        trace_policy = result.metadata["trace"]["route_policy"]
        advanced_routes = trace_policy["advanced_plan"]["routes"]
        for route_name, route in advanced_routes.items():
            if route["enabled"]:
                route_counts[route_name] += 1
        if trace_policy["runtime_budget"]["degraded"]:
            budget_degraded += 1

    payload = {
        "query_count": args.queries,
        "p50_ms": round(_percentile(durations_ms, 50), 3),
        "p95_ms": round(_percentile(durations_ms, 95), 3),
        "max_ms": round(max(durations_ms) if durations_ms else 0.0, 3),
        "route_counts": dict(sorted(route_counts.items())),
        "budget_metadata": {
            "max_total_candidates": config.rag_runtime_max_total_candidates,
            "max_candidates_per_route": config.rag_runtime_max_candidates_per_route,
            "max_rerank_candidates": config.rag_runtime_max_rerank_candidates,
            "provider_timeout_ms": config.rag_runtime_provider_timeout_ms,
            "max_estimated_cost": config.rag_runtime_max_estimated_cost,
            "budget_degraded_queries": budget_degraded,
        },
        "pass": bool(args.queries > 0 and durations_ms and max(durations_ms) < args.max_ms),
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0 if payload["pass"] else 1


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fake-providers", action="store_true", default=True)
    parser.add_argument("--queries", type=int, default=25)
    parser.add_argument("--output", default=".sisyphus/evidence/query-benchmark.json")
    parser.add_argument("--max-ms", type=float, default=1000.0)
    return parser.parse_args()


def _fake_search(route_name: str) -> Any:
    async def search(query: str, *, top_k: int) -> list[dict[str, Any]]:
        query_key = "-".join(query.lower().split()[:3]) or "query"
        return [
            {
                "id": f"{route_name}-{query_key}-{index}",
                "text": f"{route_name} evidence {index} for {query_key}",
                "score": round(1.0 / (index + 1), 6),
            }
            for index in range(top_k)
        ]

    return search


def _percentile(values: list[float], percentile: int) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * percentile / 100
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = rank - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

"""Graph-related CLI seams for durable queue status and Granger validation."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import fields, is_dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, cast
from uuid import UUID, uuid4

from triple_hybrid_rag.config import RAGConfig, get_settings
from triple_hybrid_rag.config_runtime import effective_tenant_runtime_config
from triple_hybrid_rag.graph.durable_queue import PostgresGraphWriteQueue
from triple_hybrid_rag.graph.granger_causality import (
    GrangerValidationStatus,
    GrangerValidationSummary,
    InMemoryGrangerCausalityValidator,
    load_granger_inputs_from_db,
)
from triple_hybrid_rag.graph.queued_writer import handle_graph_write
from triple_hybrid_rag.graph.write_queue import (
    AuditGraphWriteQueueStatusReader,
    GraphWriteOperation,
    GraphWriteQueueState,
)
from triple_hybrid_rag.graph.write_runtime import ensure_graph_write_allowed
from triple_hybrid_rag.tenant import TenantScopedPool, assert_tenant_scope

GRAPH_COMMANDS = frozenset(
    {
        "graph-queue-status",
        "graph-queue-recover",
        "graph-queue-retry",
        "graph-validate-granger",
        "graph-provider-status",
        "graph-provenance-url-health",
        "graph-cascade-reevaluate",
        "graph-temporal-decay",
        "graph-event-append",
        "graph-event-replay",
        "graph-extract",
        "graph-ontology-suggest",
        "graph-fact-promote",
        "graph-vote-tally",
        "graph-claim-dispute",
        "graph-contradictions",
        "graph-importance-score",
        "graph-credibility-score",
        "graph-evidence-localize",
        "graph-investigation-enqueue",
        "graph-investigation-next",
        "graph-investigation-status",
    }
)


class GraphProviderFactory(Protocol):
    async def __call__(
        self, provider: str, *, settings: RAGConfig, pool: Any | None, tenant_id: str
    ) -> Any: ...


def register_graph_commands(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Register graph commands without owning the top-level CLI dispatcher."""

    graph_queue = subparsers.add_parser(
        "graph-queue-status", help="Show durable graph write queue status"
    )
    graph_queue.add_argument("--tenant", default="default")
    graph_queue.add_argument("--limit", type=int, default=100)
    graph_queue.add_argument("--json", action="store_true")

    graph_queue_recover = subparsers.add_parser(
        "graph-queue-recover",
        help="Recover failed or pending durable graph write queue operations",
    )
    graph_queue_recover.add_argument("--tenant", required=True)
    graph_queue_recover.add_argument("--limit", type=int, default=100)
    graph_queue_recover.add_argument("--json", action="store_true")

    graph_queue_retry = subparsers.add_parser(
        "graph-queue-retry", help="Retry one failed durable graph write queue operation"
    )
    graph_queue_retry.add_argument("--tenant", required=True)
    graph_queue_retry.add_argument("--operation-id", required=True)
    graph_queue_retry.add_argument("--json", action="store_true")

    granger = subparsers.add_parser(
        "graph-validate-granger", help="Validate graph Granger metadata"
    )
    granger.add_argument("--tenant", default="default")
    granger.add_argument("--topic", default="default")
    granger.add_argument("--limit", type=int, default=200)
    granger.add_argument("--json", action="store_true")

    provider = subparsers.add_parser(
        "graph-provider-status", help="Probe a tenant-scoped graph provider read path"
    )
    provider.add_argument("--tenant", default="default")
    provider.add_argument("--provider", required=True, choices=sorted(_SUPPORTED_GRAPH_PROVIDERS))
    provider.add_argument("--collection", default="general")
    provider.add_argument("--limit", type=int, default=1)
    provider.add_argument("--json", action="store_true")

    provenance = subparsers.add_parser(
        "graph-provenance-url-health",
        help="Validate provenance/citation URLs without fetching remote content",
    )
    provenance.add_argument("--tenant", default="default")
    provenance.add_argument("--url", action="append", required=True)
    provenance.add_argument("--allow-host", action="append", default=[])
    provenance.add_argument("--json", action="store_true")

    cascade = subparsers.add_parser(
        "graph-cascade-reevaluate", help="Run deterministic cascade re-evaluation"
    )
    cascade.add_argument("--tenant", default="default")
    cascade.add_argument("--fact-id", required=True)
    cascade.add_argument("--event-id", required=True)
    cascade.add_argument(
        "--trigger",
        default="fact_updated",
        choices=("fact_updated", "fact_promoted", "fact_contested"),
    )
    cascade.add_argument("--confidence", type=float, default=1.0)
    cascade.add_argument("--dependency", action="append", default=[])
    cascade.add_argument("--max-depth", type=int, default=3)
    cascade.add_argument("--min-dependency-confidence", type=float, default=0.0)
    cascade.add_argument("--persist", action="store_true")
    cascade.add_argument("--json", action="store_true")

    decay = subparsers.add_parser(
        "graph-temporal-decay", help="Apply the graph temporal decay policy to one confidence"
    )
    decay.add_argument("--confidence", type=float, required=True)
    decay.add_argument(
        "--information-type",
        required=True,
        choices=("breaking_news", "market_data", "policy", "structural"),
    )
    decay.add_argument("--fact-timestamp", required=True)
    decay.add_argument("--reference-timestamp", required=True)
    decay.add_argument("--disabled", action="store_true")
    decay.add_argument("--json", action="store_true")

    event_append = subparsers.add_parser(
        "graph-event-append", help="Append one graph fact lifecycle event"
    )
    _add_graph_event_args(event_append)
    event_append.add_argument("--persist", action="store_true")
    event_append.add_argument("--json", action="store_true")

    event_replay = subparsers.add_parser(
        "graph-event-replay", help="Replay persisted graph fact lifecycle events for a topic"
    )
    event_replay.add_argument("--tenant", default="default")
    event_replay.add_argument("--topic", required=True)
    event_replay.add_argument("--persist", action="store_true")
    event_replay.add_argument("--json", action="store_true")

    extract = subparsers.add_parser(
        "graph-extract",
        help="Extract tenant-scoped graph entities and relations from one text chunk",
    )
    extract.add_argument("--tenant", required=True)
    extract.add_argument("--subject", required=True)
    extract.add_argument("--collection", default="general")
    extract.add_argument("--chunk-id", required=True)
    extract.add_argument("--document-id", required=True)
    extract.add_argument("--text", required=True)
    extract.add_argument("--source-id", required=True)
    extract.add_argument("--json", action="store_true")

    ontology = subparsers.add_parser(
        "graph-ontology-suggest", help="Create a pending ontology label suggestion payload"
    )
    ontology.add_argument("--tenant", required=True)
    ontology.add_argument("--label", required=True)
    ontology.add_argument("--kind", required=True, choices=("entity", "relation"))
    ontology.add_argument("--definition", default=None)
    ontology.add_argument("--example", action="append", default=[])
    ontology.add_argument("--confidence", type=float, default=0.5)
    ontology.add_argument("--source", default="heuristic", choices=("llm", "heuristic", "manual"))
    ontology.add_argument("--source-chunk-id", default=None)
    ontology.add_argument("--domain", default="general")
    ontology.add_argument("--actor", default="cli")
    ontology.add_argument("--json", action="store_true")

    promote = subparsers.add_parser(
        "graph-fact-promote", help="Route/promote one candidate fact with provenance checks"
    )
    promote.add_argument("--tenant", required=True)
    promote.add_argument("--candidate-json", required=True)
    promote.add_argument("--manual-review-approved", action="store_true")
    promote.add_argument(
        "--operation-id", default=None, help="Idempotency key for durable promotion"
    )
    promote.add_argument("--json", action="store_true")

    vote = subparsers.add_parser(
        "graph-vote-tally", help="Cast blind ballots and explicitly tally one contested fact"
    )
    vote.add_argument("--tenant", required=True)
    vote.add_argument("--fact-id", required=True)
    vote.add_argument("--fact-type", required=True)
    vote.add_argument("--ballot-json", action="append", required=True)
    vote.add_argument("--tally-at", required=True)
    vote.add_argument("--information-type", default=None)
    vote.add_argument("--fact-timestamp", default=None)
    vote.add_argument("--json", action="store_true")

    dispute = subparsers.add_parser(
        "graph-claim-dispute", help="Mark two claims disputed with keep-both semantics"
    )
    dispute.add_argument("--tenant", required=True)
    dispute.add_argument("--left-claim-id", required=True)
    dispute.add_argument("--right-claim-id", required=True)
    dispute.add_argument("--reason", required=True)
    dispute.add_argument("--source-event-id", default=None)
    dispute.add_argument("--json", action="store_true")

    contradictions = subparsers.add_parser(
        "graph-contradictions", help="Detect contradictions between candidate and existing facts"
    )
    contradictions.add_argument("--tenant", required=True)
    contradictions.add_argument("--candidate-json", action="append", required=True)
    contradictions.add_argument("--existing-json", action="append", default=[])
    contradictions.add_argument("--range-rule-json", action="append", default=[])
    contradictions.add_argument("--escalation-threshold", type=float, default=0.8)
    contradictions.add_argument("--json", action="store_true")

    importance = subparsers.add_parser(
        "graph-importance-score", help="Compute TEXXR importance for one graph fact"
    )
    importance.add_argument("--tenant", required=True)
    importance.add_argument("--fact-json", required=True)
    importance.add_argument("--query-entity", action="append", default=[])
    importance.add_argument("--reference-time", default=None)
    importance.add_argument("--json", action="store_true")

    credibility = subparsers.add_parser(
        "graph-credibility-score", help="Score one source credibility assignment"
    )
    credibility.add_argument("--tenant", required=True)
    credibility.add_argument("--source-id", required=True)
    credibility.add_argument("--tier", required=True)
    credibility.add_argument("--topic", default=None)
    credibility.add_argument("--topic-adjustment", type=float, default=0.0)
    credibility.add_argument("--metadata-json", default="{}")
    credibility.add_argument("--json", action="store_true")

    localize = subparsers.add_parser(
        "graph-evidence-localize",
        help="Resolve a candidate fact to its tenant-scoped document/chunk evidence links",
    )
    localize.add_argument("--tenant", required=True)
    localize.add_argument("--fact-id", required=True)
    localize.add_argument("--json", action="store_true")

    investigation_enqueue = subparsers.add_parser(
        "graph-investigation-enqueue",
        help="Persist a follow-up investigation topic through the graph audit queue",
    )
    investigation_enqueue.add_argument("--tenant", required=True)
    investigation_enqueue.add_argument("--topic", required=True)
    investigation_enqueue.add_argument("--contradiction-count", type=int, required=True)
    investigation_enqueue.add_argument("--source-credibility-gap", type=float, required=True)
    investigation_enqueue.add_argument("--metadata-json", default="{}")
    investigation_enqueue.add_argument("--now", default=None)
    investigation_enqueue.add_argument("--json", action="store_true")

    investigation_next = subparsers.add_parser(
        "graph-investigation-next",
        help="Lease the next durable graph investigation item",
    )
    investigation_next.add_argument("--tenant", required=True)
    investigation_next.add_argument("--lease-owner", default="graph-cli")
    investigation_next.add_argument("--now", default=None)
    investigation_next.add_argument("--json", action="store_true")

    investigation_status = subparsers.add_parser(
        "graph-investigation-status",
        help="Show durable graph investigation queue state",
    )
    investigation_status.add_argument("--tenant", required=True)
    investigation_status.add_argument("--json", action="store_true")


def is_graph_command(command: str | None) -> bool:
    return command in GRAPH_COMMANDS


def run_graph_command(args: argparse.Namespace, *, pool: Any | None = None) -> dict[str, Any]:
    """Run a graph command and return its JSON-compatible payload."""

    if args.command == "graph-queue-status":
        return asyncio.run(graph_queue_status_payload(args, pool=pool))
    if args.command == "graph-queue-recover":
        return asyncio.run(graph_queue_recover_payload(args, pool=pool))
    if args.command == "graph-queue-retry":
        return asyncio.run(graph_queue_retry_payload(args, pool=pool))
    if args.command == "graph-validate-granger":
        return asyncio.run(graph_validate_granger_payload(args, pool=pool))
    if args.command == "graph-provider-status":
        return asyncio.run(graph_provider_status_payload(args, pool=pool))
    if args.command == "graph-provenance-url-health":
        return graph_provenance_url_health_payload(args)
    if args.command == "graph-cascade-reevaluate":
        return asyncio.run(graph_cascade_reevaluate_payload(args, pool=pool))
    if args.command == "graph-temporal-decay":
        return graph_temporal_decay_payload(args)
    if args.command == "graph-event-append":
        return asyncio.run(graph_event_append_payload(args, pool=pool))
    if args.command == "graph-event-replay":
        return asyncio.run(graph_event_replay_payload(args, pool=pool))
    if args.command == "graph-extract":
        return asyncio.run(graph_extract_payload(args))
    if args.command == "graph-ontology-suggest":
        return asyncio.run(graph_ontology_suggest_payload(args, pool=pool))
    if args.command == "graph-fact-promote":
        return asyncio.run(graph_fact_promote_payload(args, pool=pool))
    if args.command == "graph-vote-tally":
        return graph_vote_tally_payload(args)
    if args.command == "graph-claim-dispute":
        return asyncio.run(graph_claim_dispute_payload(args, pool=pool))
    if args.command == "graph-contradictions":
        return graph_contradictions_payload(args)
    if args.command == "graph-importance-score":
        return graph_importance_score_payload(args)
    if args.command == "graph-credibility-score":
        return graph_credibility_score_payload(args)
    if args.command == "graph-evidence-localize":
        return asyncio.run(graph_evidence_localize_payload(args, pool=pool))
    if args.command == "graph-investigation-enqueue":
        return asyncio.run(graph_investigation_enqueue_payload(args, pool=pool))
    if args.command == "graph-investigation-next":
        return asyncio.run(graph_investigation_next_payload(args, pool=pool))
    if args.command == "graph-investigation-status":
        return asyncio.run(graph_investigation_status_payload(args, pool=pool))
    raise ValueError(f"unsupported graph command: {args.command}")


async def graph_queue_status_payload(
    args: argparse.Namespace, *, pool: Any | None = None
) -> dict[str, Any]:
    tenant_id = str(args.tenant)
    owned_pool = None
    try:
        limit = _bounded_graph_queue_limit(getattr(args, "limit", 100))
        db_pool = pool
        settings = get_settings()
        if db_pool is None:
            db_pool = owned_pool = await _create_pool(settings)
        scoped_pool = _tenant_pool(db_pool, tenant_id)
        settings = await effective_tenant_runtime_config(
            scoped_pool, tenant_id=tenant_id, base_config=settings
        )
        if _durable_graph_write_queue_enabled(settings):
            state = await PostgresGraphWriteQueue(scoped_pool).status(tenant_id, limit=limit)
        else:
            state = await AuditGraphWriteQueueStatusReader(scoped_pool).status(
                tenant_id, limit=limit
            )
        return _queue_payload(tenant_id=tenant_id, state=state)
    except Exception as exc:  # noqa: BLE001 - CLI must render explicit operator errors
        return {
            "command": "graph-queue-status",
            "tenant_id": tenant_id,
            "status": "error",
            "external_services_used": False,
            "error": {"type": type(exc).__name__, "message": str(exc)},
        }
    finally:
        if owned_pool is not None:
            await owned_pool.close()


async def graph_queue_recover_payload(
    args: argparse.Namespace, *, pool: Any | None = None
) -> dict[str, Any]:
    tenant_id = str(args.tenant)
    owned_pool = None
    try:
        limit = _bounded_graph_queue_limit(getattr(args, "limit", 100))
        db_pool = pool
        settings = get_settings()
        if db_pool is None:
            db_pool = owned_pool = await _create_pool(settings)
        scoped_pool = _tenant_pool(db_pool, tenant_id)
        settings = await effective_tenant_runtime_config(
            scoped_pool, tenant_id=tenant_id, base_config=settings
        )
        await ensure_graph_write_allowed(scoped_pool, settings, tenant_id)
        queue = PostgresGraphWriteQueue(scoped_pool)
        handler = _graph_write_handler(config=settings, tenant_id=tenant_id)
        results: list[Any] = []
        for _ in range(limit):
            claim = await queue.claim(tenant_id, owner_id="graph-queue-recover")
            if claim is None:
                break
            results.append(await queue.apply(claim, handler))
        completed_count, failed_count = _graph_queue_result_counts(results)
        return {
            "command": "graph-queue-recover",
            "external_services_used": False,
            "tenant_id": tenant_id,
            "status": _graph_queue_action_status(completed_count, failed_count),
            "limit": limit,
            "recovered_count": completed_count,
            "completed_count": completed_count,
            "failed_count": failed_count,
            "results": _jsonable(results),
        }
    except Exception as exc:  # noqa: BLE001 - CLI must render explicit operator errors
        return {
            "command": "graph-queue-recover",
            "tenant_id": tenant_id,
            "status": "error",
            "external_services_used": False,
            "error": {"type": type(exc).__name__, "message": str(exc)},
        }
    finally:
        if owned_pool is not None:
            await owned_pool.close()


async def graph_queue_retry_payload(
    args: argparse.Namespace, *, pool: Any | None = None
) -> dict[str, Any]:
    tenant_id = str(args.tenant)
    operation_id = _non_empty_text(getattr(args, "operation_id", ""), "operation_id")
    owned_pool = None
    try:
        db_pool = pool
        settings = get_settings()
        if db_pool is None:
            db_pool = owned_pool = await _create_pool(settings)
        scoped_pool = _tenant_pool(db_pool, tenant_id)
        settings = await effective_tenant_runtime_config(
            scoped_pool, tenant_id=tenant_id, base_config=settings
        )
        await ensure_graph_write_allowed(scoped_pool, settings, tenant_id)
        queue = PostgresGraphWriteQueue(scoped_pool)
        retry_result = await queue.retry_failed(tenant_id, operation_id)
        claim = await queue.claim(
            tenant_id, owner_id="graph-queue-retry", operation_id=operation_id
        )
        if claim is None:
            raise LookupError(f"graph write operation is not retryable: {operation_id}")
        handler = _graph_write_handler(config=settings, tenant_id=tenant_id)
        apply_result = await queue.apply(claim, handler)
        completed_count, failed_count = _graph_queue_result_counts([apply_result])
        return {
            "command": "graph-queue-retry",
            "external_services_used": False,
            "tenant_id": tenant_id,
            "operation_id": operation_id,
            "status": _graph_queue_action_status(completed_count, failed_count),
            "completed_count": completed_count,
            "failed_count": failed_count,
            "retry": _jsonable(retry_result),
            "result": _jsonable(apply_result),
        }
    except Exception as exc:  # noqa: BLE001 - CLI must render explicit operator errors
        return {
            "command": "graph-queue-retry",
            "tenant_id": tenant_id,
            "operation_id": operation_id,
            "status": "error",
            "external_services_used": False,
            "error": {"type": type(exc).__name__, "message": str(exc)},
        }
    finally:
        if owned_pool is not None:
            await owned_pool.close()


async def graph_validate_granger_payload(
    args: argparse.Namespace,
    *,
    pool: Any | None = None,
    tester: Any | None = None,
) -> dict[str, Any]:
    tenant_id = str(args.tenant)
    topic_id = str(args.topic)
    limit = int(getattr(args, "limit", 200))
    owned_pool = None
    try:
        db_pool = pool
        if db_pool is None:
            settings = get_settings()
            db_pool = owned_pool = await _create_pool(settings)
        edges, series = await load_granger_inputs_from_db(
            _tenant_pool(db_pool, tenant_id), tenant_id=tenant_id, topic_id=topic_id, limit=limit
        )
        validator = InMemoryGrangerCausalityValidator(tester=tester)
        summary = validator.validate_edges(edges, series, tenant_id=tenant_id, topic_id=topic_id)
        payload = summary.to_record()
        payload.update(
            {
                "command": "graph-validate-granger",
                "status": _summary_status(summary),
                "series_count": len(series),
            }
        )
        return payload
    except Exception as exc:  # noqa: BLE001 - CLI must render explicit operator errors
        return {
            "command": "graph-validate-granger",
            "tenant_id": tenant_id,
            "topic_id": topic_id,
            "status": "error",
            "edge_count": 0,
            "series_count": 0,
            "external_services_used": False,
            "error": {"type": type(exc).__name__, "message": str(exc)},
        }
    finally:
        if owned_pool is not None:
            await owned_pool.close()


async def graph_provider_status_payload(
    args: argparse.Namespace,
    *,
    pool: Any | None = None,
    provider_factory: GraphProviderFactory | None = None,
) -> dict[str, Any]:
    """Probe the selected graph provider through its tenant-scoped read contract."""

    tenant_id = str(args.tenant)
    provider = _normalize_provider(str(args.provider))
    limit = max(1, int(getattr(args, "limit", 1)))
    owned_pool = None
    store: Any | None = None
    try:
        settings = get_settings()
        db_pool = pool
        if db_pool is None and provider in _POOL_BACKED_GRAPH_PROVIDERS:
            db_pool = owned_pool = await _create_pool(settings)
        if provider_factory is not None:
            store = await provider_factory(
                provider, settings=settings, pool=db_pool, tenant_id=tenant_id
            )
        else:
            store = await _graph_store_for_provider(
                provider, settings=settings, pool=db_pool, tenant_id=tenant_id
            )
        health = await _probe_graph_store(
            store, provider=provider, tenant_id=tenant_id, limit=limit
        )
        return {
            "command": "graph-provider-status",
            "tenant_id": tenant_id,
            "collection": str(getattr(args, "collection", "general")),
            "provider": provider,
            "status": "ready" if health["ready"] else "not_ready",
            "external_services_used": provider not in {"postgres", "sql_fallback", "networkx"},
            "health": health,
        }
    except Exception as exc:  # noqa: BLE001 - CLI must render explicit operator errors
        return {
            "command": "graph-provider-status",
            "tenant_id": tenant_id,
            "provider": provider,
            "status": "error",
            "external_services_used": provider not in {"postgres", "sql_fallback", "networkx"},
            "error": {"type": type(exc).__name__, "message": str(exc)},
        }
    finally:
        close = getattr(store, "close", None)
        if close is not None:
            await _maybe_await(close())
        if owned_pool is not None:
            await owned_pool.close()


def graph_provenance_url_health_payload(args: argparse.Namespace) -> dict[str, Any]:
    """Validate citation/provenance URLs without performing network I/O."""

    from urllib.parse import urlparse

    tenant_id = str(args.tenant)
    allowed_hosts = {str(host).casefold() for host in getattr(args, "allow_host", []) or ()}
    results: list[dict[str, Any]] = []
    for raw_url in getattr(args, "url", []) or ():
        url = str(raw_url)
        parsed = urlparse(url)
        reasons: list[str] = []
        if parsed.scheme not in {"http", "https"}:
            reasons.append("scheme must be http or https")
        if not parsed.netloc:
            reasons.append("host is required")
        hostname = (parsed.hostname or "").casefold()
        if allowed_hosts and hostname not in allowed_hosts:
            reasons.append("host is not in allow list")
        results.append(
            {
                "url": url,
                "scheme": parsed.scheme,
                "host": hostname,
                "valid": not reasons,
                "reasons": reasons,
                "reachable": None,
                "reachability_status": "not_checked",
            }
        )
    invalid_count = sum(1 for result in results if not result["valid"])
    return {
        "command": "graph-provenance-url-health",
        "tenant_id": tenant_id,
        "status": "pass" if invalid_count == 0 else "failed",
        "checked_count": len(results),
        "invalid_count": invalid_count,
        "reachable": None,
        "reachability_status": "not_checked",
        "external_services_used": False,
        "results": results,
    }


async def graph_cascade_reevaluate_payload(
    args: argparse.Namespace, *, pool: Any | None = None
) -> dict[str, Any]:
    """Run cascade re-evaluation using the real graph cascade engine."""

    tenant_id = str(args.tenant)
    owned_pool = None
    try:
        from triple_hybrid_rag.graph.cascade_reeval import (
            AuditCascadeReevaluationRepository,
            CascadeReevalConfig,
            CascadeReevaluationService,
            CascadeTrigger,
            CascadeTriggerType,
            cascade_record_to_record,
        )

        service = CascadeReevaluationService(
            config=CascadeReevalConfig(
                max_depth=max(0, int(getattr(args, "max_depth", 3))),
                min_dependency_confidence=float(getattr(args, "min_dependency_confidence", 0.0)),
            )
        )
        for dependency_text in getattr(args, "dependency", []) or ():
            service.add_dependency(
                _parse_cascade_dependency(str(dependency_text), tenant_id=tenant_id)
            )
        trigger = CascadeTrigger(
            tenant_id=tenant_id,
            fact_id=str(args.fact_id),
            trigger_type=CascadeTriggerType(str(args.trigger)),
            event_id=str(args.event_id),
            occurred_at=_parse_datetime(getattr(args, "occurred_at", None)),
            base_confidence=float(args.confidence),
            reason=str(args.trigger),
        )
        persisted = False
        if bool(getattr(args, "persist", False)):
            db_pool = pool
            if db_pool is None:
                settings = get_settings()
                db_pool = owned_pool = await _create_pool(settings)
            records = await AuditCascadeReevaluationRepository(
                _tenant_pool(db_pool, tenant_id)
            ).reevaluate(
                trigger,
                dependencies=service.store.dependencies_for_tenant(tenant_id),
                config=service.config,
            )
            persisted = True
        else:
            records = service.reevaluate(trigger)
        return {
            "command": "graph-cascade-reevaluate",
            "tenant_id": tenant_id,
            "status": "pass",
            "record_count": len(records),
            "persisted": persisted,
            "dependencies_persisted": persisted,
            "external_services_used": False,
            "records": [cascade_record_to_record(record) for record in records],
        }
    except Exception as exc:  # noqa: BLE001 - CLI must render explicit operator errors
        return {
            "command": "graph-cascade-reevaluate",
            "tenant_id": tenant_id,
            "status": "error",
            "external_services_used": False,
            "error": {"type": type(exc).__name__, "message": str(exc)},
        }
    finally:
        if owned_pool is not None:
            await owned_pool.close()


def graph_temporal_decay_payload(args: argparse.Namespace) -> dict[str, Any]:
    """Apply temporal decay to one confidence value with explicit timestamps."""

    from triple_hybrid_rag.graph.temporal_decay import (
        apply_temporal_decay,
        temporal_decay_factor,
    )

    enabled = not bool(getattr(args, "disabled", False))
    fact_timestamp = _parse_datetime(args.fact_timestamp)
    reference_timestamp = _parse_datetime(args.reference_timestamp)
    factor = temporal_decay_factor(
        information_type=str(args.information_type),
        fact_timestamp=fact_timestamp,
        reference_timestamp=reference_timestamp,
    )
    decayed = apply_temporal_decay(
        confidence=float(args.confidence),
        information_type=str(args.information_type),
        fact_timestamp=fact_timestamp,
        reference_timestamp=reference_timestamp,
        enabled=enabled,
    )
    return {
        "command": "graph-temporal-decay",
        "status": "pass",
        "enabled": enabled,
        "confidence": float(args.confidence),
        "decay_factor": factor if enabled else 1.0,
        "decayed_confidence": decayed,
        "information_type": str(args.information_type),
        "fact_timestamp": fact_timestamp.isoformat(),
        "reference_timestamp": reference_timestamp.isoformat(),
        "external_services_used": False,
    }


async def graph_event_append_payload(
    args: argparse.Namespace, *, pool: Any | None = None
) -> dict[str, Any]:
    """Append one graph lifecycle event through the real event-sourcing engine."""

    tenant_id = str(args.tenant)
    owned_pool = None
    try:
        from triple_hybrid_rag.graph.event_sourcing import (
            AuditEventGraphEventStore,
            GraphEventType,
            GraphFactEvent,
            InMemoryEventSourcedGraph,
            graph_event_to_record,
        )

        event = GraphFactEvent(
            tenant_id=tenant_id,
            topic_id=str(args.topic),
            fact_id=str(args.fact_id),
            event_type=GraphEventType(str(args.event_type)),
            occurred_at=_parse_datetime(args.occurred_at),
            actor=str(args.actor),
            source_id=str(args.source_id),
            confidence=float(args.confidence),
            payload=_parse_json_object(str(getattr(args, "payload_json", "{}")), "payload-json"),
            metadata=_parse_json_object(str(getattr(args, "metadata_json", "{}")), "metadata-json"),
            sequence=int(getattr(args, "sequence", 0)),
        )
        persisted = False
        if bool(getattr(args, "persist", False)):
            db_pool = pool
            if db_pool is None:
                settings = get_settings()
                db_pool = owned_pool = await _create_pool(settings)
            projection = await AuditEventGraphEventStore(
                _tenant_pool(db_pool, tenant_id)
            ).append_event(event)
            persisted = True
        else:
            projection = InMemoryEventSourcedGraph().append_event(event)
        return {
            "command": "graph-event-append",
            "tenant_id": tenant_id,
            "topic_id": str(args.topic),
            "status": "pass",
            "persisted": persisted,
            "external_services_used": False,
            "event": graph_event_to_record(event),
            "projection": _jsonable(projection),
        }
    except Exception as exc:  # noqa: BLE001 - CLI must render explicit operator errors
        return {
            "command": "graph-event-append",
            "tenant_id": tenant_id,
            "status": "error",
            "external_services_used": False,
            "error": {"type": type(exc).__name__, "message": str(exc)},
        }
    finally:
        if owned_pool is not None:
            await owned_pool.close()


async def graph_event_replay_payload(
    args: argparse.Namespace, *, pool: Any | None = None
) -> dict[str, Any]:
    """Replay persisted graph events for one tenant/topic."""

    tenant_id = str(args.tenant)
    owned_pool = None
    try:
        if not bool(getattr(args, "persist", False)):
            raise ValueError(
                "graph-event-replay requires --persist so a durable event store is explicit"
            )
        from triple_hybrid_rag.graph.event_sourcing import AuditEventGraphEventStore

        db_pool = pool
        if db_pool is None:
            settings = get_settings()
            db_pool = owned_pool = await _create_pool(settings)
        projections = await AuditEventGraphEventStore(
            _tenant_pool(db_pool, tenant_id)
        ).replay_events(tenant_id=tenant_id, topic_id=str(args.topic))
        return {
            "command": "graph-event-replay",
            "tenant_id": tenant_id,
            "topic_id": str(args.topic),
            "status": "pass",
            "projection_count": len(projections),
            "persisted": True,
            "external_services_used": False,
            "projections": [_jsonable(projection) for projection in projections],
        }
    except Exception as exc:  # noqa: BLE001 - CLI must render explicit operator errors
        return {
            "command": "graph-event-replay",
            "tenant_id": tenant_id,
            "topic_id": str(getattr(args, "topic", "")),
            "status": "error",
            "external_services_used": False,
            "error": {"type": type(exc).__name__, "message": str(exc)},
        }
    finally:
        if owned_pool is not None:
            await owned_pool.close()


async def graph_extract_payload(
    args: argparse.Namespace,
    *,
    extractor: Any | None = None,
    config: RAGConfig | None = None,
) -> dict[str, Any]:
    """Extract graph entities/relations through the configured extractor."""

    tenant_id = assert_tenant_scope(str(args.tenant))
    subject_id = _required_text(getattr(args, "subject", ""), "subject")
    settings = config or get_settings()
    if not bool(getattr(settings, "rag_entity_extraction_enabled", False)):
        return _error_payload(
            "graph-extract",
            tenant_id,
            "ValueError",
            "Entity extraction is disabled; configure rag_entity_extraction_enabled",
            subject_id=subject_id,
        )
    try:
        from triple_hybrid_rag.core.entity_extractor import EntityRelationExtractor
        from triple_hybrid_rag.types import ChildChunk

        chunk = ChildChunk(
            id=UUID(str(args.chunk_id)),
            document_id=UUID(str(args.document_id)),
            tenant_id=tenant_id,
            text=_required_text(args.text, "text"),
            token_count=len(str(args.text).split()),
            metadata={
                "collection": str(getattr(args, "collection", "general")),
                "source_id": _required_text(args.source_id, "source_id"),
                "subject_id": subject_id,
            },
        )
        active_extractor = extractor or EntityRelationExtractor(settings)
        result = await active_extractor.extract([chunk])
        entities = [_jsonable(entity) for entity in getattr(result, "entities", [])]
        relations = [_jsonable(relation) for relation in getattr(result, "relations", [])]
        for record in entities + relations:
            if isinstance(record, dict):
                record.setdefault("tenant_id", tenant_id)
                record.setdefault("source_id", str(args.source_id))
                metadata = record.setdefault("metadata", {})
                if isinstance(metadata, dict):
                    metadata["tenant_id"] = tenant_id
                    metadata["subject_id"] = subject_id
                    metadata["source_id"] = str(args.source_id)
        return {
            "command": "graph-extract",
            "tenant_id": tenant_id,
            "subject_id": subject_id,
            "collection": str(getattr(args, "collection", "general")),
            "status": str(getattr(result, "status", "succeeded")),
            "entity_count": len(entities),
            "relation_count": len(relations),
            "fallback_used": bool(getattr(result, "fallback_used", False)),
            "provider": str(getattr(result, "provider", "unknown")),
            "extractor_id": str(getattr(result, "extractor_id", "unknown")),
            "model_id": str(getattr(result, "model_id", "")),
            "error": getattr(result, "error", None),
            "warnings": list(getattr(result, "warnings", []) or []),
            "external_services_used": extractor is None,
            "entities": entities,
            "relations": relations,
        }
    except Exception as exc:  # noqa: BLE001
        return _error_payload(
            "graph-extract", tenant_id, type(exc).__name__, str(exc), subject_id=subject_id
        )


async def graph_ontology_suggest_payload(
    args: argparse.Namespace,
    *,
    pool: Any | None = None,
    repository: Any | None = None,
    config: RAGConfig | None = None,
) -> dict[str, Any]:
    tenant_id = assert_tenant_scope(str(args.tenant))
    settings = config or get_settings()
    if not bool(getattr(settings, "rag_ontology_review_enabled", False)):
        return _error_payload(
            "graph-ontology-suggest",
            tenant_id,
            "ValueError",
            "Ontology review is disabled; configure rag_ontology_review_enabled",
        )
    owned_pool = None
    try:
        from triple_hybrid_rag.graph.ontology_suggestions import (
            AsyncDBOntologySuggestionRepository,
            OntologySuggestion,
            OntologySuggestionLabelKind,
            OntologySuggestionSource,
            compute_suggestion_confidence,
            infer_domain,
            normalize_ontology_label,
        )

        label_kind = OntologySuggestionLabelKind(str(args.kind))
        source = OntologySuggestionSource(str(args.source))
        confidence = float(getattr(args, "confidence", 0.0))
        if confidence == 0.0:
            confidence = compute_suggestion_confidence(source, frequency=len(args.example) or 1)
        metadata = {"actor": str(args.actor), "cli_command": "graph-ontology-suggest"}
        repo = repository
        persisted = repo is not None or pool is not None
        if repo is None and pool is not None:
            repo = AsyncDBOntologySuggestionRepository(_tenant_pool(pool, tenant_id))
        if repo is not None:
            suggestion = await repo.create_suggestion(
                tenant_id=tenant_id,
                label=str(args.label),
                label_kind=label_kind,
                definition=getattr(args, "definition", None),
                examples=list(getattr(args, "example", []) or []),
                confidence=confidence,
                source=source,
                source_chunk_id=getattr(args, "source_chunk_id", None),
                metadata=metadata,
                domain=str(args.domain),
            )
        else:
            suggestion = OntologySuggestion(
                id=uuid4(),
                tenant_id=tenant_id,
                label=str(args.label),
                label_kind=label_kind,
                normalized_label=normalize_ontology_label(str(args.label)),
                definition=getattr(args, "definition", None),
                examples=list(getattr(args, "example", []) or []),
                confidence=confidence,
                source=source,
                source_chunk_id=getattr(args, "source_chunk_id", None),
                metadata=metadata,
                domain=str(args.domain) or infer_domain(str(args.label)),
            )
        return {
            "command": "graph-ontology-suggest",
            "tenant_id": tenant_id,
            "status": "pass",
            "persisted": persisted,
            "external_services_used": False,
            "suggestion": _jsonable(suggestion),
        }
    except Exception as exc:  # noqa: BLE001
        return _error_payload("graph-ontology-suggest", tenant_id, type(exc).__name__, str(exc))
    finally:
        if owned_pool is not None:
            await owned_pool.close()


async def graph_fact_promote_payload(
    args: argparse.Namespace,
    *,
    pool: Any | None = None,
    store: Any | None = None,
    config: RAGConfig | None = None,
) -> dict[str, Any]:
    tenant_id = assert_tenant_scope(str(args.tenant))
    try:
        from triple_hybrid_rag.graph.fact_promotion import GraphFactPromotionService
        from triple_hybrid_rag.graph.fact_promotion_db import AsyncPostgresGraphFactStore

        data = _parse_json_or_file(str(args.candidate_json), "candidate-json")
        candidate = _candidate_fact_from_payload(data, tenant_id=tenant_id)
        settings = config or get_settings()
        owned_pool = None
        try:
            if store is None:
                db_pool = pool
                if db_pool is None:
                    db_pool = owned_pool = await _create_pool(settings)
                scoped_pool = _tenant_pool(db_pool, tenant_id)
                settings = await effective_tenant_runtime_config(
                    scoped_pool, tenant_id=tenant_id, base_config=settings
                )
                if settings.rag_graph_write_queue_enabled:
                    from triple_hybrid_rag.graph.queued_writer import queued_fact_promote_command

                    routed, promoted = await queued_fact_promote_command(
                        queue=PostgresGraphWriteQueue(scoped_pool),
                        pool=scoped_pool,
                        config=settings,
                        candidate=candidate,
                        manual_review_approved=bool(getattr(args, "manual_review_approved", False)),
                        operation_id=getattr(args, "operation_id", None),
                        created_at_from_queue=True,
                    )
                else:
                    fact_store = AsyncPostgresGraphFactStore(scoped_pool)
                    async with fact_store.transaction(tenant_id) as tx_store:
                        service = GraphFactPromotionService(store=tx_store, config=settings)
                        submitted = await service.submit_candidate(candidate)
                        routed = await service.route_candidate(submitted, actor="graph-cli")
                        promoted = await service.promote_candidate(
                            submitted.fact_id,
                            manual_review_approved=bool(
                                getattr(args, "manual_review_approved", False)
                            ),
                        )
            else:
                service = GraphFactPromotionService(store=store, config=settings)
                submitted = await service.submit_candidate(candidate)
                routed = await service.route_candidate(submitted, actor="graph-cli")
                promoted = await service.promote_candidate(
                    submitted.fact_id,
                    manual_review_approved=bool(getattr(args, "manual_review_approved", False)),
                )
        finally:
            if owned_pool is not None:
                await owned_pool.close()
        return {
            "command": "graph-fact-promote",
            "tenant_id": tenant_id,
            "status": "pass",
            "external_services_used": False,
            "candidate": _jsonable(promoted.candidate),
            "route": _jsonable(routed),
            "promotion": _jsonable(promoted),
            "promoted": bool(promoted.promoted),
            "keep_both": bool(promoted.candidate.metadata.get("keep_both", False)),
        }
    except Exception as exc:  # noqa: BLE001
        return _error_payload("graph-fact-promote", tenant_id, type(exc).__name__, str(exc))


def graph_vote_tally_payload(args: argparse.Namespace) -> dict[str, Any]:
    tenant_id = assert_tenant_scope(str(args.tenant))
    try:
        from triple_hybrid_rag.graph.voting import (
            BlindVoteBallot,
            BlindVotingConfig,
            BlindVotingProtocol,
            VoteChoice,
        )

        ballots_data = [_parse_json_or_file(raw, "ballot-json") for raw in args.ballot_json]
        source_weights = {
            str(item["source_id"]): float(item.get("source_weight", item.get("weight", 1.0)))
            for item in ballots_data
        }
        protocol = BlindVotingProtocol(config=BlindVotingConfig(source_weights=source_weights))
        receipts = []
        for raw_item in ballots_data:
            item = dict(raw_item)
            _enforce_payload_tenant(item, tenant_id, "ballot-json")
            item["tenant_id"] = tenant_id
            item.setdefault("fact_id", str(args.fact_id))
            item.setdefault("fact_type", str(args.fact_type))
            if str(item["fact_id"]) != str(args.fact_id):
                raise ValueError("ballot-json fact_id must match --fact-id")
            if str(item["fact_type"]) != str(args.fact_type):
                raise ValueError("ballot-json fact_type must match --fact-type")
            item["choice"] = VoteChoice(str(item["choice"]))
            item["submitted_at"] = _parse_datetime(item["submitted_at"])
            item.pop("source_weight", None)
            item.pop("weight", None)
            receipt = protocol.cast_vote(BlindVoteBallot(**item))
            receipts.append(receipt)
        tally = protocol.tally_fact(
            tenant_id=tenant_id,
            fact_id=str(args.fact_id),
            fact_type=str(args.fact_type),
            tally_timestamp=_parse_datetime(args.tally_at),
            information_type=getattr(args, "information_type", None),
            fact_timestamp=_parse_datetime(args.fact_timestamp)
            if getattr(args, "fact_timestamp", None)
            else None,
        )
        return {
            "command": "graph-vote-tally",
            "tenant_id": tenant_id,
            "status": "pass",
            "external_services_used": False,
            "receipts": [_jsonable(receipt) for receipt in receipts],
            "tally": _jsonable(tally),
            "keep_both": getattr(tally.outcome, "value", tally.outcome) == "contested",
        }
    except Exception as exc:  # noqa: BLE001
        return _error_payload("graph-vote-tally", tenant_id, type(exc).__name__, str(exc))


async def graph_claim_dispute_payload(
    args: argparse.Namespace,
    *,
    pool: Any | None = None,
    service: Any | None = None,
) -> dict[str, Any]:
    tenant_id = assert_tenant_scope(str(args.tenant))
    try:
        from triple_hybrid_rag.graph.claim_chains import ClaimChainService
        from triple_hybrid_rag.provenance import AsyncDBProvenanceRepository

        owned_pool = None
        try:
            if service is None:
                db_pool = pool
                if db_pool is None:
                    db_pool = owned_pool = await _create_pool(get_settings())
                active_service = ClaimChainService(
                    provenance_repository=AsyncDBProvenanceRepository(
                        _tenant_pool(db_pool, tenant_id)
                    )
                )
            else:
                active_service = service
            resolution = await active_service.resolve_conflict(
                tenant_id,
                str(args.left_claim_id),
                str(args.right_claim_id),
                str(args.reason),
                source_event_id=getattr(args, "source_event_id", None),
            )
        finally:
            if owned_pool is not None:
                await owned_pool.close()
        return {
            "command": "graph-claim-dispute",
            "tenant_id": tenant_id,
            "status": "pass",
            "external_services_used": False,
            "resolution": _jsonable(resolution),
            "keep_both": True,
        }
    except Exception as exc:  # noqa: BLE001
        return _error_payload("graph-claim-dispute", tenant_id, type(exc).__name__, str(exc))


def graph_contradictions_payload(args: argparse.Namespace) -> dict[str, Any]:
    tenant_id = assert_tenant_scope(str(args.tenant))
    try:
        from triple_hybrid_rag.graph.contradiction_detection import (
            ContradictionDetectionConfig,
            NumericalRangeRule,
            detect_contradictions,
        )

        candidates = [_fact_payload_with_tenant(raw, tenant_id) for raw in args.candidate_json]
        existing = [
            _fact_payload_with_tenant(raw, tenant_id) for raw in getattr(args, "existing_json", [])
        ]
        rules = [
            NumericalRangeRule(**_parse_json_or_file(raw, "range-rule-json"))
            for raw in getattr(args, "range_rule_json", [])
        ]
        findings = detect_contradictions(
            candidates,
            existing,
            config=ContradictionDetectionConfig(
                escalation_threshold=float(args.escalation_threshold),
                numerical_range_rules=tuple(rules),
            ),
        )
        return {
            "command": "graph-contradictions",
            "tenant_id": tenant_id,
            "status": "pass" if findings else "no_findings",
            "external_services_used": False,
            "finding_count": len(findings),
            "findings": [_jsonable(finding) for finding in findings],
        }
    except Exception as exc:  # noqa: BLE001
        return _error_payload("graph-contradictions", tenant_id, type(exc).__name__, str(exc))


def graph_importance_score_payload(args: argparse.Namespace) -> dict[str, Any]:
    tenant_id = assert_tenant_scope(str(args.tenant))
    try:
        from triple_hybrid_rag.graph.importance import score_fact_importance

        fact = _parse_json_or_file(str(args.fact_json), "fact-json")
        _enforce_payload_tenant(fact, tenant_id, "fact-json")
        fact["tenant_id"] = tenant_id
        score = score_fact_importance(
            fact,
            reference_time=_parse_datetime(args.reference_time)
            if getattr(args, "reference_time", None)
            else None,
            query_entities=tuple(getattr(args, "query_entity", []) or ()),
        )
        return {
            "command": "graph-importance-score",
            "tenant_id": tenant_id,
            "status": "pass",
            "external_services_used": False,
            "score": _jsonable(score),
        }
    except Exception as exc:  # noqa: BLE001
        return _error_payload("graph-importance-score", tenant_id, type(exc).__name__, str(exc))


def graph_credibility_score_payload(args: argparse.Namespace) -> dict[str, Any]:
    tenant_id = assert_tenant_scope(str(args.tenant))
    try:
        from triple_hybrid_rag.graph.credibility import (
            SourceCredibilityRecord,
            score_source_credibility,
        )

        metadata = _parse_json_object(str(getattr(args, "metadata_json", "{}")), "metadata-json")
        record = SourceCredibilityRecord(
            tenant_id=tenant_id,
            source_id=_required_text(args.source_id, "source_id"),
            tier=str(args.tier),
            topic_id=getattr(args, "topic", None),
            topic_adjustment=float(getattr(args, "topic_adjustment", 0.0)),
            metadata=metadata,
        )
        return {
            "command": "graph-credibility-score",
            "tenant_id": tenant_id,
            "status": "pass",
            "external_services_used": False,
            "record": _jsonable(record),
            "score": _jsonable(score_source_credibility(record)),
        }
    except Exception as exc:  # noqa: BLE001
        return _error_payload("graph-credibility-score", tenant_id, type(exc).__name__, str(exc))


async def graph_evidence_localize_payload(
    args: argparse.Namespace, *, pool: Any | None = None
) -> dict[str, Any]:
    """Resolve persisted candidate-fact evidence to canonical tenant-bound refs."""

    tenant_id = assert_tenant_scope(str(args.tenant))
    owned_pool = None
    try:
        from triple_hybrid_rag.graph.fact_promotion_db import AsyncPostgresGraphFactStore

        db_pool = pool
        if db_pool is None:
            db_pool = owned_pool = await _create_pool(get_settings())
        store = AsyncPostgresGraphFactStore(_tenant_pool(db_pool, tenant_id))
        candidate = await store.get_candidate(str(args.fact_id))
        if candidate is None or candidate.tenant_id != tenant_id:
            raise ValueError("candidate fact not found for tenant")
        links = list(candidate.evidence_links)
        legacy_links = await _load_legacy_candidate_evidence_links(
            db_pool, tenant_id=tenant_id, fact_id=str(args.fact_id)
        )
        links_by_id = {link.evidence_id: link for link in links}
        for link in legacy_links:
            links_by_id.setdefault(link.evidence_id, link)
        resolved_links = list(links_by_id.values())
        if not resolved_links:
            raise ValueError("candidate fact has no persisted evidence links")
        return {
            "command": "graph-evidence-localize",
            "tenant_id": tenant_id,
            "status": "pass",
            "external_services_used": False,
            "candidate": _jsonable(candidate),
            "evidence_count": len(resolved_links),
            "evidence_links": [_jsonable(link) for link in resolved_links],
            "document_ids": sorted({link.document_id for link in resolved_links}),
            "chunk_ids": sorted({link.chunk_id for link in resolved_links}),
            "occurrence_ids": sorted(
                {str(link.occurrence_id) for link in resolved_links if link.occurrence_id}
            ),
        }
    except Exception as exc:  # noqa: BLE001
        return _error_payload("graph-evidence-localize", tenant_id, type(exc).__name__, str(exc))
    finally:
        if owned_pool is not None:
            await owned_pool.close()


async def graph_investigation_enqueue_payload(
    args: argparse.Namespace, *, pool: Any | None = None, queue: Any | None = None
) -> dict[str, Any]:
    """Persist one investigation topic through the durable audit-backed queue."""

    tenant_id = assert_tenant_scope(str(args.tenant))
    owned_pool = None
    try:
        from triple_hybrid_rag.graph.investigation_queue import (
            AsyncAuditInvestigationQueue,
            InvestigationTopic,
        )

        metadata = _parse_json_object(str(getattr(args, "metadata_json", "{}")), "metadata-json")
        active_queue = queue
        if active_queue is None:
            db_pool = pool
            if db_pool is None:
                db_pool = owned_pool = await _create_pool(get_settings())
            active_queue = AsyncAuditInvestigationQueue(db_pool)
        result = await _maybe_await(
            active_queue.enqueue_topic(
                InvestigationTopic(
                    tenant_id=tenant_id,
                    topic=_required_text(args.topic, "topic"),
                    contradiction_count=int(args.contradiction_count),
                    source_credibility_gap=float(args.source_credibility_gap),
                    metadata=metadata,
                ),
                now=_parse_datetime(args.now) if getattr(args, "now", None) else None,
            )
        )
        return {
            "command": "graph-investigation-enqueue",
            "tenant_id": tenant_id,
            "status": "accepted" if result.accepted else "suppressed",
            "external_services_used": False,
            "state_repository": "AsyncAuditInvestigationQueue",
            "accepted": result.accepted,
            "reason": result.reason,
            "item": _jsonable(result.item.to_record()) if result.item is not None else None,
            "suppressed_by": _jsonable(result.suppressed_by.to_record())
            if result.suppressed_by is not None
            else None,
        }
    except Exception as exc:  # noqa: BLE001
        return _error_payload(
            "graph-investigation-enqueue", tenant_id, type(exc).__name__, str(exc)
        )
    finally:
        if owned_pool is not None:
            await owned_pool.close()


async def graph_investigation_next_payload(
    args: argparse.Namespace, *, pool: Any | None = None, queue: Any | None = None
) -> dict[str, Any]:
    """Lease one durable investigation item for graph follow-up."""

    tenant_id = assert_tenant_scope(str(args.tenant))
    owned_pool = None
    try:
        from triple_hybrid_rag.graph.investigation_queue import AsyncAuditInvestigationQueue

        active_queue = queue
        if active_queue is None:
            db_pool = pool
            if db_pool is None:
                db_pool = owned_pool = await _create_pool(get_settings())
            active_queue = AsyncAuditInvestigationQueue(db_pool)
        result = await _maybe_await(
            active_queue.pop_next(
                tenant_id=tenant_id,
                now=_parse_datetime(args.now) if getattr(args, "now", None) else None,
                lease_owner=str(getattr(args, "lease_owner", "graph-cli")),
            )
        )
        return {
            "command": "graph-investigation-next",
            "tenant_id": tenant_id,
            "status": "leased" if result.has_item else "empty",
            "external_services_used": False,
            "state_repository": "AsyncAuditInvestigationQueue",
            "item": _jsonable(result.item.to_record()) if result.item is not None else None,
            "dispatch": _jsonable(result.dispatch.to_record())
            if result.dispatch is not None
            else None,
            "reason": result.reason,
        }
    except Exception as exc:  # noqa: BLE001
        return _error_payload("graph-investigation-next", tenant_id, type(exc).__name__, str(exc))
    finally:
        if owned_pool is not None:
            await owned_pool.close()


async def graph_investigation_status_payload(
    args: argparse.Namespace, *, pool: Any | None = None, queue: Any | None = None
) -> dict[str, Any]:
    """Read durable graph investigation queue state for a tenant."""

    tenant_id = assert_tenant_scope(str(args.tenant))
    owned_pool = None
    try:
        from triple_hybrid_rag.graph.investigation_queue import AsyncAuditInvestigationQueue

        active_queue = queue
        if active_queue is None:
            db_pool = pool
            if db_pool is None:
                db_pool = owned_pool = await _create_pool(get_settings())
            active_queue = AsyncAuditInvestigationQueue(db_pool)
        try:
            state = await _maybe_await(active_queue.state(tenant_id=tenant_id))
        except TypeError:
            if queue is None:
                raise
            state = await _maybe_await(active_queue.state())
        return {
            "command": "graph-investigation-status",
            "tenant_id": tenant_id,
            "status": "pass",
            "external_services_used": False,
            "state_repository": "AsyncAuditInvestigationQueue",
            "queue": _jsonable(state),
        }
    except Exception as exc:  # noqa: BLE001
        return _error_payload("graph-investigation-status", tenant_id, type(exc).__name__, str(exc))
    finally:
        if owned_pool is not None:
            await owned_pool.close()


def emit_graph_payload(payload: dict[str, Any], *, json_output: bool) -> None:
    del json_output
    print(json.dumps(_jsonable(payload), default=str, indent=2))


_SUPPORTED_GRAPH_PROVIDERS = frozenset(
    {"postgres", "sql_fallback", "neo4j", "puppygraph", "tigergraph", "networkx"}
)
_POOL_BACKED_GRAPH_PROVIDERS = frozenset({"postgres", "sql_fallback"})


def _add_graph_event_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--tenant", default="default")
    parser.add_argument("--topic", required=True)
    parser.add_argument("--fact-id", required=True)
    parser.add_argument(
        "--event-type",
        required=True,
        choices=("FACT_ADDED", "CONTESTED", "OVERRIDDEN", "EXPIRED", "PINNED"),
    )
    parser.add_argument("--occurred-at", required=True)
    parser.add_argument("--actor", required=True)
    parser.add_argument("--source-id", required=True)
    parser.add_argument("--confidence", type=float, required=True)
    parser.add_argument("--payload-json", default="{}")
    parser.add_argument("--metadata-json", default="{}")
    parser.add_argument("--sequence", type=int, default=0)


def _normalize_provider(provider: str) -> str:
    normalized = provider.strip().casefold().replace("-", "_")
    aliases = {"postgresql": "postgres", "sql": "sql_fallback", "sql_graph": "sql_fallback"}
    normalized = aliases.get(normalized, normalized)
    if normalized not in _SUPPORTED_GRAPH_PROVIDERS:
        supported = ", ".join(sorted(_SUPPORTED_GRAPH_PROVIDERS))
        raise ValueError(f"unsupported graph provider: {provider!r}; expected one of {supported}")
    return normalized


async def _graph_store_for_provider(
    provider: str, *, settings: RAGConfig, pool: Any | None, tenant_id: str
) -> Any:
    del tenant_id
    if provider in {"postgres", "sql_fallback"}:
        if pool is None:
            raise ValueError("postgres graph provider requires a database pool")
        from triple_hybrid_rag.graph.backends import SQLGraphStoreAdapter

        return SQLGraphStoreAdapter(pool)
    if provider == "neo4j":
        from triple_hybrid_rag.graph.backends import Neo4jGraphStore

        return Neo4jGraphStore()
    if provider == "puppygraph":
        from triple_hybrid_rag.graph.backends import PuppyGraphStoreAdapter
        from triple_hybrid_rag.graph.puppygraph import PuppyGraphClient

        puppy_client = PuppyGraphClient(settings)
        connected = await puppy_client.connect()
        if not connected:
            raise RuntimeError("puppygraph provider is not configured or not reachable")
        return PuppyGraphStoreAdapter(puppy_client)
    if provider == "tigergraph":
        from triple_hybrid_rag.graph.backends import TigerGraphStoreAdapter
        from triple_hybrid_rag.graph.tigergraph import TigerGraphClient

        tiger_client = TigerGraphClient(settings)
        connected = await tiger_client.connect()
        if not connected:
            raise RuntimeError("tigergraph provider is not configured or not reachable")
        return TigerGraphStoreAdapter(tiger_client)
    if provider == "networkx":
        from triple_hybrid_rag.graph.backends import NetworkXGraphStoreAdapter
        from triple_hybrid_rag.graph.networkx_traversal import NetworkXGraphTraversal

        return NetworkXGraphStoreAdapter(NetworkXGraphTraversal())
    raise AssertionError(f"unhandled graph provider: {provider}")


async def _probe_graph_store(
    store: Any, *, provider: str, tenant_id: str, limit: int
) -> dict[str, Any]:
    health = getattr(store, "health", None)
    if health is not None:
        result = await _maybe_await(health())
        record = _jsonable(result)
        if isinstance(record, dict):
            ready = bool(record.get("ready", record.get("ok", False)))
            return {
                "provider": provider,
                "ready": ready,
                "status": record.get("status", "ready" if ready else "not_ready"),
                "details": record,
            }
    list_nodes = getattr(store, "list_nodes", None)
    if list_nodes is None:
        raise ValueError(f"graph provider {provider!r} does not expose list_nodes or health")
    nodes = await _maybe_await(list_nodes(tenant_id=tenant_id, limit=limit, filters={}))
    return {
        "provider": provider,
        "ready": True,
        "status": "ready",
        "operation": "list_nodes",
        "node_count": len(nodes),
    }


def _error_payload(
    command: str, tenant_id: str, error_type: str, message: str, **extra: Any
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "command": command,
        "tenant_id": tenant_id,
        "status": "error",
        "external_services_used": False,
        "error": {"type": error_type, "message": message},
    }
    payload.update(extra)
    return payload


def _required_text(value: object, label: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"{label} is required")
    return text


def _parse_json_or_file(raw: str, label: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("@"):
        text = Path(text[1:]).read_text(encoding="utf-8")
    else:
        candidate_path = Path(text)
        if text and not text.startswith("{") and candidate_path.exists():
            text = candidate_path.read_text(encoding="utf-8")
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} must be a JSON object or @path to one") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return dict(value)


def _enforce_payload_tenant(payload: Mapping[str, Any], tenant_id: str, label: str) -> None:
    observed = payload.get("tenant_id")
    if observed is not None and str(observed) != tenant_id:
        raise ValueError(f"{label} tenant_id must match --tenant")


def _fact_payload_with_tenant(raw: str, tenant_id: str) -> dict[str, Any]:
    payload = _parse_json_or_file(raw, "fact-json")
    _enforce_payload_tenant(payload, tenant_id, "fact-json")
    payload["tenant_id"] = tenant_id
    return payload


async def _load_legacy_candidate_evidence_links(
    pool: Any, *, tenant_id: str, fact_id: str
) -> list[Any]:
    from triple_hybrid_rag.contracts import ArtifactKind, EvidenceLink, SpanOffsets

    async with _tenant_pool(pool, tenant_id).acquire() as conn:
        candidate = await conn.fetchrow(
            """
            SELECT evidence_ids
            FROM rag_candidate_facts
            WHERE tenant_id = $1 AND fact_id = $2::uuid AND deleted_at IS NULL
            """,
            tenant_id,
            fact_id,
        )
        if candidate is None:
            return []
        evidence_ids = list(candidate["evidence_ids"] or [])
        if not evidence_ids:
            return []
        rows = await conn.fetch(
            """
            SELECT evidence_id, tenant_id, owner_type, owner_public_id, owner_id, document_id,
                   chunk_id, occurrence_id, page_start, page_end, char_start, char_end, weight,
                   extractor_id, model_id, provider, provider_version, citation_label, metadata,
                   created_at
            FROM rag_evidence_links
            WHERE tenant_id = $1 AND evidence_id = ANY($2::text[])
            ORDER BY array_position($2::text[], evidence_id)
            """,
            tenant_id,
            evidence_ids,
        )
    links: list[EvidenceLink] = []
    for row in rows:
        owner_id = row["owner_public_id"] or str(row["owner_id"] or fact_id)
        links.append(
            EvidenceLink(
                evidence_id=str(row["evidence_id"]),
                tenant_id=str(row["tenant_id"]),
                owner_type=ArtifactKind(str(row["owner_type"] or ArtifactKind.RELATION.value)),
                owner_id=str(owner_id),
                document_id=str(row["document_id"] or ""),
                chunk_id=str(row["chunk_id"] or ""),
                occurrence_id=str(row["occurrence_id"]) if row["occurrence_id"] else None,
                span_offsets=SpanOffsets(
                    page_start=row["page_start"],
                    page_end=row["page_end"],
                    char_start=row["char_start"],
                    char_end=row["char_end"],
                ),
                weight=float(row["weight"] or 1.0),
                extractor_id=str(row["extractor_id"] or ""),
                model_id=str(row["model_id"] or ""),
                provider=str(row["provider"] or ""),
                provider_version=str(row["provider_version"] or ""),
                citation_label=str(row["citation_label"] or row["evidence_id"]),
                created_at=_parse_datetime(row["created_at"]),
                metadata=dict(row["metadata"] or {})
                if isinstance(row["metadata"] or {}, Mapping)
                else {},
            )
        )
    return links


def _candidate_fact_from_payload(data: Mapping[str, Any], *, tenant_id: str) -> Any:
    from triple_hybrid_rag.contracts import ArtifactKind, EvidenceLink, SpanOffsets
    from triple_hybrid_rag.graph.fact_promotion import (
        CandidateFactRecord,
        stable_candidate_fact_id,
    )

    _enforce_payload_tenant(data, tenant_id, "candidate-json")
    subject = _required_text(data.get("subject"), "candidate-json subject")
    predicate = _required_text(data.get("predicate"), "candidate-json predicate")
    object_value = _required_text(
        data.get("object_value") or data.get("object"), "candidate-json object_value"
    )
    confidence = _unit_float(data.get("confidence", 0.0), "candidate-json confidence")
    evidence_values = data.get("evidence") or data.get("evidence_links")
    if not isinstance(evidence_values, Sequence) or isinstance(evidence_values, (str, bytes)):
        raise ValueError("candidate-json evidence must be a non-empty array")
    if any(not isinstance(item, Mapping) for item in evidence_values):
        raise ValueError("candidate-json evidence entries must be objects")
    evidence_payloads = [dict(item) for item in evidence_values]
    if not evidence_payloads:
        raise ValueError("candidate-json evidence must be a non-empty array")

    first = evidence_payloads[0]
    document_id = _required_text(data.get("document_id") or first.get("document_id"), "document_id")
    chunk_id = _required_text(data.get("chunk_id") or first.get("chunk_id"), "chunk_id")
    fact_id = str(
        data.get("fact_id")
        or stable_candidate_fact_id(
            tenant_id=tenant_id,
            subject=subject,
            predicate=predicate,
            object_value=object_value,
            chunk_id=chunk_id,
        )
    )

    extractor_id = str(data.get("extractor_id") or "graph-cli")
    model_id = str(data.get("model_id") or "local-deterministic")
    provider = str(data.get("provider") or "local")
    provider_version = str(data.get("provider_version") or "cli-v1")
    extractor_version = str(data.get("extractor_version") or "cli-candidate-v1")

    links: list[EvidenceLink] = []
    for index, evidence in enumerate(evidence_payloads, start=1):
        _enforce_payload_tenant(evidence, tenant_id, f"candidate-json evidence[{index}]")
        evidence_id = _required_text(
            evidence.get("evidence_id")
            or evidence.get("occurrence_id")
            or evidence.get("chunk_id"),
            f"candidate-json evidence[{index}].evidence_id",
        )
        span_value = evidence.get("span_offsets")
        span_mapping = span_value if isinstance(span_value, Mapping) else {}
        links.append(
            EvidenceLink(
                evidence_id=evidence_id,
                tenant_id=tenant_id,
                owner_type=ArtifactKind.RELATION,
                owner_id=fact_id,
                document_id=_required_text(
                    evidence.get("document_id"), f"candidate-json evidence[{index}].document_id"
                ),
                chunk_id=_required_text(
                    evidence.get("chunk_id"), f"candidate-json evidence[{index}].chunk_id"
                ),
                occurrence_id=_candidate_occurrence_id(
                    evidence.get("occurrence_id"),
                    f"candidate-json evidence[{index}].occurrence_id",
                ),
                span_offsets=SpanOffsets.from_dict(span_mapping),
                weight=_unit_float(
                    evidence.get("weight", 1.0), f"candidate-json evidence[{index}].weight"
                ),
                extractor_id=str(evidence.get("extractor_id") or extractor_id),
                model_id=str(evidence.get("model_id") or model_id),
                provider=str(evidence.get("provider") or provider),
                provider_version=str(evidence.get("provider_version") or provider_version),
                citation_label=str(evidence.get("citation_label") or evidence_id),
                metadata=dict(evidence.get("metadata") or {})
                if isinstance(evidence.get("metadata") or {}, Mapping)
                else {},
            )
        )

    occurrence_id = _candidate_occurrence_id(
        data.get("occurrence_id"), "candidate-json occurrence_id"
    )
    matching_occurrences = {
        link.occurrence_id
        for link in links
        if link.document_id == document_id and link.chunk_id == chunk_id and link.occurrence_id
    }
    if occurrence_id is not None and occurrence_id not in matching_occurrences:
        raise ValueError("candidate-json occurrence_id has no matching evidence")
    if occurrence_id is None and len(matching_occurrences) == 1:
        occurrence_id = next(iter(matching_occurrences))

    metadata = data.get("metadata")
    return CandidateFactRecord(
        fact_id=fact_id,
        tenant_id=tenant_id,
        document_id=document_id,
        chunk_id=chunk_id,
        occurrence_id=occurrence_id,
        subject=subject,
        predicate=predicate,
        object_value=object_value,
        confidence=confidence,
        evidence_links=links,
        extractor_id=extractor_id,
        extractor_version=extractor_version,
        model_id=model_id,
        provider=provider,
        provider_version=provider_version,
        metadata=dict(metadata) if isinstance(metadata, Mapping) else {},
    )


def _candidate_occurrence_id(value: object, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a UUID")
    try:
        return str(UUID(value.strip()))
    except ValueError as exc:
        raise ValueError(f"{label} must be a UUID") from exc


def _unit_float(value: object, label: str) -> float:
    try:
        number = float(cast(Any, value))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be numeric") from exc
    if not math.isfinite(number) or number < 0.0 or number > 1.0:
        raise ValueError(f"{label} must be finite and between 0 and 1")
    return number


def _parse_cascade_dependency(raw: str, *, tenant_id: str) -> Any:
    from triple_hybrid_rag.graph.cascade_reeval import FactDependency

    parts = raw.split(":")
    if len(parts) < 2 or not parts[0].strip() or not parts[1].strip():
        raise ValueError(
            "dependency must be upstream_fact_id:downstream_fact_id[:type[:confidence]]"
        )
    dependency_type = parts[2].strip() if len(parts) >= 3 and parts[2].strip() else "depends_on"
    confidence = float(parts[3]) if len(parts) >= 4 and parts[3].strip() else 1.0
    return FactDependency(
        tenant_id=tenant_id,
        upstream_fact_id=parts[0].strip(),
        downstream_fact_id=parts[1].strip(),
        dependency_type=dependency_type,
        confidence=confidence,
    )


def _parse_json_object(raw: str, label: str) -> dict[str, object]:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} must be a JSON object") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return dict(value)


def _parse_datetime(value: object) -> datetime:
    if value is None:
        return datetime.now(UTC)
    if isinstance(value, datetime):
        return value
    text = str(value).strip()
    if text.endswith("Z"):
        text = f"{text[:-1]}+00:00"
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed


async def _maybe_await(value: Any) -> Any:
    if hasattr(value, "__await__"):
        return await value
    return value


def _graph_write_handler(*, config: RAGConfig, tenant_id: str) -> Any:
    async def _handler(operation: GraphWriteOperation, conn: Any) -> Any:
        if operation.tenant_id != tenant_id:
            raise ValueError("queued graph write tenant does not match authorized tenant")
        return await _maybe_await(handle_graph_write(operation, conn, config=config))

    return _handler


def _durable_graph_write_queue_enabled(settings: RAGConfig) -> bool:
    return bool(getattr(settings, "rag_graph_write_queue_enabled", False))


def _bounded_graph_queue_limit(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError("graph queue recovery limit must be an integer from 1 to 100")
    if isinstance(value, int):
        limit = value
    elif isinstance(value, float):
        if not value.is_integer():
            raise ValueError("graph queue recovery limit must be an integer from 1 to 100")
        limit = int(value)
    elif isinstance(value, str):
        text = value.strip()
        digits = text[1:] if text.startswith(("+", "-")) else text
        if not digits or not digits.isdecimal():
            raise ValueError("graph queue recovery limit must be an integer from 1 to 100")
        limit = int(text)
    else:
        raise ValueError("graph queue recovery limit must be an integer from 1 to 100")
    if not 1 <= limit <= 100:
        raise ValueError("graph queue recovery limit must be between 1 and 100")
    return limit


def _graph_queue_result_counts(results: Sequence[Any]) -> tuple[int, int]:
    completed = 0
    failed = 0
    for result in results:
        if isinstance(result, Mapping):
            accepted = result.get("accepted")
            entry = result.get("entry")
            if isinstance(entry, Mapping):
                status = entry.get("status")
            else:
                status = getattr(entry, "status", None)
        else:
            accepted = getattr(result, "accepted", None)
            entry = getattr(result, "entry", None)
            status = getattr(entry, "status", None)
        status_value = getattr(status, "value", status)
        if accepted is True and status_value == "completed":
            completed += 1
        else:
            failed += 1
    return completed, failed


def _graph_queue_action_status(completed_count: int, failed_count: int) -> str:
    if failed_count:
        return "error"
    if completed_count:
        return "pass"
    return "empty"


def _non_empty_text(value: object, field_name: str) -> str:
    text = str(value).strip()
    if not text:
        raise ValueError(f"{field_name} must be non-empty")
    return text


def _queue_payload(*, tenant_id: str, state: GraphWriteQueueState) -> dict[str, Any]:
    status = "empty"
    if state.failed_count:
        status = "error"
    elif state.pending_count or state.running_count:
        status = "active"
    elif state.completed_count:
        status = "completed"
    return {
        "command": "graph-queue-status",
        "external_services_used": False,
        "tenant_id": tenant_id,
        "status": status,
        "queue": dict(state.to_record()),
    }


def _summary_status(summary: GrangerValidationSummary) -> str:
    if summary.edge_count == 0:
        return GrangerValidationStatus.INSUFFICIENT_DATA.value
    statuses = {result.status for result in summary.results}
    if GrangerValidationStatus.ERROR in statuses:
        return GrangerValidationStatus.ERROR.value
    if statuses == {GrangerValidationStatus.UNAVAILABLE}:
        return GrangerValidationStatus.UNAVAILABLE.value
    if statuses <= {GrangerValidationStatus.INSUFFICIENT_DATA}:
        return GrangerValidationStatus.INSUFFICIENT_DATA.value
    if summary.unvalidated_count:
        return "failed"
    if summary.validated_count == summary.edge_count:
        return "pass"
    return GrangerValidationStatus.INSUFFICIENT_DATA.value


def _tenant_pool(pool: Any, tenant_id: str) -> TenantScopedPool:
    if isinstance(pool, TenantScopedPool):
        return pool.for_tenant(tenant_id)
    return TenantScopedPool(pool, tenant_id)


async def _create_pool(settings: RAGConfig) -> Any:
    asyncpg_module = __import__("asyncpg")
    return await asyncpg_module.create_pool(
        settings.database_url,
        min_size=1,
        max_size=max(1, int(getattr(settings, "database_pool_size", 1))),
    )


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, datetime):
        return value.isoformat()
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable({field.name: getattr(value, field.name) for field in fields(value)})
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_jsonable(item) for item in value]
    if hasattr(value, "value"):
        return value.value
    if hasattr(value, "to_record"):
        return _jsonable(value.to_record())
    if hasattr(value, "graph_query_metadata"):
        return _jsonable(value.graph_query_metadata)
    return value

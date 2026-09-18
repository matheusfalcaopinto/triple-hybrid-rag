"""Authenticated graph maintenance API router.

The router is intentionally mountable: dashboard code supplies server-resolved
request context, including tenant membership, subject identity, effective config,
and a tenant-capable pool. Request headers may select tenant in the host app,
but this module never treats headers as authorization.
"""

from __future__ import annotations

import inspect
import socket
import ssl
from asyncio import StreamReader, StreamWriter, open_connection, wait_for
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields, is_dataclass, replace
from datetime import UTC, datetime
from ipaddress import ip_address
from typing import Any, NamedTuple, Protocol
from urllib.parse import urlparse, urlunparse

import httpx
from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field, field_validator

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.graph.durable_queue import PostgresGraphWriteQueue
from triple_hybrid_rag.graph.queued_writer import handle_graph_write
from triple_hybrid_rag.graph.write_queue import (
    AuditGraphWriteQueueStatusReader,
    GraphWriteOperation,
    GraphWriteQueueState,
)
from triple_hybrid_rag.graph.write_runtime import ensure_graph_write_allowed
from triple_hybrid_rag.providers import create_graph_store
from triple_hybrid_rag.tenant import TenantScopedPool

_WRITE_ROLES = frozenset({"owner", "admin", "member", "editor"})
_LOCAL_GRAPH_PROVIDERS = frozenset({"postgres", "networkx"})
_MAX_URL_REDIRECTS = 3
_URL_FETCH_TIMEOUT_SECONDS = 5.0
_URL_FETCH_MAX_BYTES = 2048
_URL_FETCH_MAX_HEADER_BYTES = 16_384
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})


class GraphStoreFactory(Protocol):
    def __call__(self, **kwargs: Any) -> object: ...


class UrlResolver(Protocol):
    def __call__(self, host: str) -> Sequence[str]: ...


class UrlHttpClientFactory(Protocol):
    def __call__(self) -> object: ...


class _ValidatedFetchUrl(NamedTuple):
    url: str
    host: str
    address: str


@dataclass(frozen=True)
class AuthorizedGraphOperationsContext:
    """Server-resolved context for authenticated graph maintenance operations."""

    config: RAGConfig
    tenant_id: str
    subject_id: str
    pool: Any | None = None
    roles: Sequence[str] = ()
    can_write: bool = False
    graph_store_factory: GraphStoreFactory = create_graph_store
    graph_store_metadata: Mapping[str, Any] | None = None
    allow_http_url_checks: bool = False
    allow_external_graph_provider_checks: bool = False
    url_http_client_factory: UrlHttpClientFactory | None = None
    url_resolver: UrlResolver | None = None


AuthorizeGraphOperationsRequest = Callable[
    [Request], AuthorizedGraphOperationsContext | Awaitable[AuthorizedGraphOperationsContext]
]


class UrlHealthRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    urls: list[str] = Field(min_length=1, max_length=100)
    allow_hosts: list[str] = Field(default_factory=list, max_length=100)
    fetch_http: bool = False

    @field_validator("urls", "allow_hosts")
    @classmethod
    def _items_must_be_non_empty(cls, value: list[str]) -> list[str]:
        return [_non_empty(item, "URL/host entries must be non-empty") for item in value]


class CascadeDependencyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    upstream_fact_id: str = Field(min_length=1, max_length=240)
    downstream_fact_id: str = Field(min_length=1, max_length=240)
    dependency_type: str = Field(default="depends_on", min_length=1, max_length=120)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class CascadeReevaluateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fact_id: str = Field(min_length=1, max_length=240)
    event_id: str = Field(min_length=1, max_length=240)
    trigger: str = Field(default="fact_updated")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    dependencies: list[CascadeDependencyRequest] = Field(default_factory=list, max_length=500)
    max_depth: int = Field(default=3, ge=0, le=25)
    min_dependency_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    occurred_at: datetime | None = None


class TemporalDecayRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confidence: float = Field(ge=0.0, le=1.0)
    information_type: str = Field(min_length=1)
    fact_timestamp: datetime
    reference_timestamp: datetime
    enabled: bool = True


class GraphEventRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    topic_id: str = Field(min_length=1, max_length=240)
    fact_id: str = Field(min_length=1, max_length=240)
    event_type: str = Field(min_length=1)
    occurred_at: datetime
    actor: str | None = Field(default=None, max_length=240)
    source_id: str = Field(min_length=1, max_length=240)
    confidence: float = Field(ge=0.0, le=1.0)
    payload: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    sequence: int = Field(default=0, ge=0)


class GraphReplayRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    topic_id: str = Field(min_length=1, max_length=240)
    visible_only: bool = False


class GraphQueueRecoverRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    limit: int = Field(default=100, ge=1, le=100)


class GraphQueueRetryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operation_id: str = Field(min_length=1, max_length=240)


async def _resolve_graph_operations_context(
    request: Request, authorize_request: AuthorizeGraphOperationsRequest | None
) -> AuthorizedGraphOperationsContext:
    callback = authorize_request or getattr(
        request.app.state, "graph_operations_authorize_request", None
    )
    if callback is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Graph operations API is not mounted with an authorization dependency",
        )
    raw = callback(request)
    context = await raw if inspect.isawaitable(raw) else raw
    if not isinstance(context, AuthorizedGraphOperationsContext):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Graph operations authorization dependency returned an invalid context",
        )
    _validate_context(context)
    return context


def build_graph_operations_router(
    authorize_request: AuthorizeGraphOperationsRequest | None = None,
) -> APIRouter:
    """Build the authenticated ``/v1/graphs`` maintenance router."""

    api = APIRouter(prefix="/v1/graphs", tags=["graphs", "graph-maintenance"])

    async def context_dependency(request: Request) -> AuthorizedGraphOperationsContext:
        return await _resolve_graph_operations_context(request, authorize_request)

    @api.get("/provider-status")
    async def provider_status_endpoint(request: Request, limit: int = 1) -> dict[str, Any]:
        context = await context_dependency(request)
        try:
            return await provider_status_payload(context, limit=limit)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except Exception as exc:
            raise _dependency_error(exc) from exc

    @api.post("/provenance-url-health")
    async def provenance_url_health_endpoint(
        body: UrlHealthRequest, request: Request
    ) -> dict[str, Any]:
        context = await context_dependency(request)
        if body.fetch_http and not context.allow_http_url_checks:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="HTTP URL checks are disabled for this deployment",
            )
        return await provenance_url_health_payload(context, body)

    @api.post("/cascade-reevaluate", status_code=status.HTTP_201_CREATED)
    async def cascade_reevaluate_endpoint(
        body: CascadeReevaluateRequest, request: Request
    ) -> dict[str, Any]:
        context = await context_dependency(request)
        _require_write(context)
        try:
            return await cascade_reevaluate_payload(context, body)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except Exception as exc:
            raise _dependency_error(exc) from exc

    @api.post("/temporal-decay")
    async def temporal_decay_endpoint(
        body: TemporalDecayRequest, request: Request
    ) -> dict[str, Any]:
        context = await context_dependency(request)
        try:
            return temporal_decay_payload(context, body)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    @api.post("/events", status_code=status.HTTP_201_CREATED)
    async def append_event_endpoint(body: GraphEventRequest, request: Request) -> dict[str, Any]:
        context = await context_dependency(request)
        _require_write(context)
        try:
            return await append_graph_event_payload(context, body)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except Exception as exc:
            raise _dependency_error(exc) from exc

    @api.get("/events/replay")
    async def replay_events_endpoint(
        request: Request, topic_id: str, visible_only: bool = False
    ) -> dict[str, Any]:
        context = await context_dependency(request)
        body = GraphReplayRequest(topic_id=topic_id, visible_only=visible_only)
        try:
            return await replay_graph_events_payload(context, body)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except Exception as exc:
            raise _dependency_error(exc) from exc

    return api


router = build_graph_operations_router()


def build_graph_write_queue_router(
    authorize_request: AuthorizeGraphOperationsRequest | None = None,
) -> APIRouter:
    """Build the authenticated ``/v1/graph/write-queue`` operations router."""

    api = APIRouter(prefix="/v1/graph/write-queue", tags=["graphs", "graph-write-queue"])

    async def context_dependency(request: Request) -> AuthorizedGraphOperationsContext:
        return await _resolve_graph_operations_context(request, authorize_request)

    @api.get("")
    async def graph_write_queue_status_endpoint(
        request: Request, limit: int = 100
    ) -> dict[str, Any]:
        context = await context_dependency(request)
        try:
            return await graph_write_queue_status_payload(context, limit=limit)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            raise _dependency_error(exc) from exc

    @api.post("/recover")
    async def graph_write_queue_recover_endpoint(
        body: GraphQueueRecoverRequest, request: Request
    ) -> dict[str, Any]:
        context = await context_dependency(request)
        _require_write(context)
        try:
            return await graph_write_queue_recover_payload(context, limit=body.limit)
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except Exception as exc:
            raise _dependency_error(exc) from exc

    @api.post("/retry")
    async def graph_write_queue_retry_endpoint(
        body: GraphQueueRetryRequest, request: Request
    ) -> dict[str, Any]:
        context = await context_dependency(request)
        _require_write(context)
        try:
            return await graph_write_queue_retry_payload(context, operation_id=body.operation_id)
        except HTTPException:
            raise
        except LookupError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except Exception as exc:
            raise _dependency_error(exc) from exc

    return api


graph_write_queue_router = build_graph_write_queue_router()


async def graph_write_queue_status_payload(
    context: AuthorizedGraphOperationsContext, *, limit: int = 100
) -> dict[str, Any]:
    pool = _required_pool(context, "graph write queue status")
    bounded_limit = _bounded_graph_queue_limit(limit)
    scoped_pool = _tenant_pool(context, pool=pool)
    if _graph_write_queue_enabled(context):
        state = await PostgresGraphWriteQueue(scoped_pool).status(
            context.tenant_id, limit=bounded_limit
        )
    else:
        state = await AuditGraphWriteQueueStatusReader(scoped_pool).status(
            context.tenant_id, limit=bounded_limit
        )
        state = replace(state, enabled=False)
    return _base_response(
        context,
        operation="graph_write_queue_status",
        status=_queue_status(state),
        external_services_used=False,
        queue=state.to_record(),
    )


async def graph_write_queue_recover_payload(
    context: AuthorizedGraphOperationsContext, *, limit: int = 100
) -> dict[str, Any]:
    limit = _bounded_graph_queue_limit(limit)
    pool = _required_pool(context, "graph write queue recovery")
    scoped_pool = _tenant_pool(context, pool=pool)
    await ensure_graph_write_allowed(scoped_pool, context.config, context.tenant_id)
    queue = PostgresGraphWriteQueue(scoped_pool)
    handler = _graph_write_handler(config=context.config, tenant_id=context.tenant_id)
    results: list[Any] = []
    for _ in range(limit):
        claim = await queue.claim(
            context.tenant_id, owner_id=f"graph-write-queue-api:{context.subject_id}"
        )
        if claim is None:
            break
        results.append(await queue.apply(claim, handler))
    completed_count, failed_count = _graph_queue_result_counts(results)
    return _base_response(
        context,
        operation="graph_write_queue_recover",
        status=_graph_queue_action_status(completed_count, failed_count),
        external_services_used=False,
        limit=limit,
        recovered_count=completed_count,
        completed_count=completed_count,
        failed_count=failed_count,
        results=results,
    )


async def graph_write_queue_retry_payload(
    context: AuthorizedGraphOperationsContext, *, operation_id: str
) -> dict[str, Any]:
    pool = _required_pool(context, "graph write queue retry")
    scoped_pool = _tenant_pool(context, pool=pool)
    await ensure_graph_write_allowed(scoped_pool, context.config, context.tenant_id)
    queue = PostgresGraphWriteQueue(scoped_pool)
    retry_result = await queue.retry_failed(context.tenant_id, operation_id)
    claim = await queue.claim(
        context.tenant_id,
        owner_id=f"graph-write-queue-api:{context.subject_id}",
        operation_id=operation_id,
    )
    if claim is None:
        raise LookupError(f"graph write operation is not retryable: {operation_id}")
    handler = _graph_write_handler(config=context.config, tenant_id=context.tenant_id)
    apply_result = await queue.apply(claim, handler)
    completed_count, failed_count = _graph_queue_result_counts([apply_result])
    return _base_response(
        context,
        operation="graph_write_queue_retry",
        status=_graph_queue_action_status(completed_count, failed_count),
        external_services_used=False,
        operation_id=operation_id,
        completed_count=completed_count,
        failed_count=failed_count,
        retry=retry_result,
        result=apply_result,
    )


async def provider_status_payload(
    context: AuthorizedGraphOperationsContext, *, limit: int = 1
) -> dict[str, Any]:
    provider = _configured_graph_provider(context.config)
    if not bool(getattr(context.config, "rag_graph_enabled", True)):
        return _base_response(
            context,
            operation="provider_status",
            provider=provider,
            status="disabled",
            health={"provider": provider, "ready": False, "status": "disabled"},
            external_services_used=False,
        )
    bounded_limit = max(1, min(int(limit), 100))
    store = context.graph_store_factory(
        provider_name=provider,
        config=context.config,
        tenant_id=context.tenant_id,
        context_id=f"graph-operations:{context.subject_id}",
        no_network=_graph_provider_no_network(context, provider),
        metadata={"pool": _tenant_pool(context), **dict(context.graph_store_metadata or {})},
    )
    try:
        health = await _probe_graph_store(
            store, provider=provider, tenant_id=context.tenant_id, limit=bounded_limit
        )
    finally:
        close = getattr(store, "close", None)
        if close is not None:
            await _maybe_await(close())
    return _base_response(
        context,
        operation="provider_status",
        provider=provider,
        status="ready" if health["ready"] else "not_ready",
        health=health,
        external_services_used=provider not in _LOCAL_GRAPH_PROVIDERS,
    )


async def provenance_url_health_payload(
    context: AuthorizedGraphOperationsContext, body: UrlHealthRequest
) -> dict[str, Any]:
    allowed_hosts = {host.casefold() for host in body.allow_hosts}
    results = [_url_validation_record(url, allowed_hosts=allowed_hosts) for url in body.urls]
    if body.fetch_http:
        for result in results:
            if not result["valid"]:
                result["reachability_status"] = "not_checked"
                continue
            result.update(
                await _url_reachability_record(
                    str(result["url"]), context=context, allowed_hosts=allowed_hosts
                )
            )
    invalid_count = sum(1 for result in results if not result["valid"])
    reachability_checked_count = sum(
        1 for result in results if result.get("reachability_status") != "not_checked"
    )
    http_attempted_count = sum(1 for result in results if result.get("request_attempted") is True)
    failed_reachability = sum(
        1
        for result in results
        if result.get("reachability_status") == "checked" and result.get("reachable") is False
    )
    return _base_response(
        context,
        operation="url_validation",
        status="pass" if invalid_count == 0 and failed_reachability == 0 else "failed",
        checked_count=len(results),
        invalid_count=invalid_count,
        reachability_checked_count=reachability_checked_count,
        http_attempted_count=http_attempted_count,
        validation_type="syntax_and_policy",
        reachable=(
            None
            if not body.fetch_http
            else bool(
                reachability_checked_count > 0
                and all(result.get("reachable") is True for result in results)
            )
        ),
        reachability_status="checked" if reachability_checked_count > 0 else "not_checked",
        external_services_used=http_attempted_count > 0,
        results=results,
    )


async def cascade_reevaluate_payload(
    context: AuthorizedGraphOperationsContext, body: CascadeReevaluateRequest
) -> dict[str, Any]:
    from triple_hybrid_rag.graph.cascade_reeval import (
        AuditCascadeReevaluationRepository,
        CascadeReevalConfig,
        CascadeTrigger,
        CascadeTriggerType,
        FactDependency,
        cascade_record_to_record,
    )

    pool = _required_pool(context, "cascade re-evaluation")
    trigger = CascadeTrigger(
        tenant_id=context.tenant_id,
        fact_id=body.fact_id,
        trigger_type=CascadeTriggerType(body.trigger),
        event_id=body.event_id,
        occurred_at=body.occurred_at or datetime.now(UTC),
        base_confidence=body.confidence,
        reason=body.trigger,
        metadata={"subject_id": context.subject_id, "api_operation": "cascade_reevaluate"},
    )
    dependencies = tuple(
        FactDependency(
            tenant_id=context.tenant_id,
            upstream_fact_id=dependency.upstream_fact_id,
            downstream_fact_id=dependency.downstream_fact_id,
            dependency_type=dependency.dependency_type,
            confidence=dependency.confidence,
            created_at=trigger.occurred_at,
            metadata={"subject_id": context.subject_id, "source_event_id": trigger.event_id},
        )
        for dependency in body.dependencies
    )
    records = await AuditCascadeReevaluationRepository(_tenant_pool(context, pool=pool)).reevaluate(
        trigger,
        dependencies=dependencies,
        config=CascadeReevalConfig(
            max_depth=body.max_depth,
            min_dependency_confidence=body.min_dependency_confidence,
        ),
    )
    return _base_response(
        context,
        operation="cascade_reevaluate",
        status="pass",
        persisted=True,
        dependencies_persisted=True,
        record_count=len(records),
        records=[cascade_record_to_record(record) for record in records],
    )


def temporal_decay_payload(
    context: AuthorizedGraphOperationsContext, body: TemporalDecayRequest
) -> dict[str, Any]:
    from triple_hybrid_rag.graph.temporal_decay import apply_temporal_decay, temporal_decay_factor

    factor = temporal_decay_factor(
        information_type=body.information_type,
        fact_timestamp=body.fact_timestamp,
        reference_timestamp=body.reference_timestamp,
    )
    decayed = apply_temporal_decay(
        confidence=body.confidence,
        information_type=body.information_type,
        fact_timestamp=body.fact_timestamp,
        reference_timestamp=body.reference_timestamp,
        enabled=body.enabled,
    )
    return _base_response(
        context,
        operation="temporal_decay",
        status="pass",
        enabled=body.enabled,
        confidence=body.confidence,
        decay_factor=factor if body.enabled else 1.0,
        decayed_confidence=decayed,
        information_type=body.information_type,
        fact_timestamp=body.fact_timestamp.isoformat(),
        reference_timestamp=body.reference_timestamp.isoformat(),
        external_services_used=False,
    )


async def append_graph_event_payload(
    context: AuthorizedGraphOperationsContext, body: GraphEventRequest
) -> dict[str, Any]:
    from triple_hybrid_rag.graph.event_sourcing import (
        AuditEventGraphEventStore,
        GraphEventType,
        GraphFactEvent,
        graph_event_to_record,
    )

    pool = _required_pool(context, "graph event append")
    event = GraphFactEvent(
        tenant_id=context.tenant_id,
        topic_id=body.topic_id,
        fact_id=body.fact_id,
        event_type=GraphEventType(body.event_type),
        occurred_at=body.occurred_at,
        actor=context.subject_id,
        source_id=body.source_id,
        confidence=body.confidence,
        payload=dict(body.payload),
        metadata=_graph_event_metadata(context, body),
        sequence=body.sequence,
    )
    projection = await AuditEventGraphEventStore(_tenant_pool(context, pool=pool)).append_event(
        event
    )
    return _base_response(
        context,
        operation="event_append",
        status="pass",
        persisted=True,
        event=graph_event_to_record(event),
        projection=_jsonable(projection),
    )


async def replay_graph_events_payload(
    context: AuthorizedGraphOperationsContext, body: GraphReplayRequest
) -> dict[str, Any]:
    from triple_hybrid_rag.graph.event_sourcing import AuditEventGraphEventStore

    pool = _required_pool(context, "graph event replay")
    projections = await AuditEventGraphEventStore(_tenant_pool(context, pool=pool)).replay_events(
        tenant_id=context.tenant_id, topic_id=body.topic_id
    )
    filtered = [
        projection
        for projection in projections
        if not body.visible_only or projection.is_query_visible
    ]
    return _base_response(
        context,
        operation="event_replay",
        status="pass",
        persisted=True,
        topic_id=body.topic_id,
        projection_count=len(filtered),
        projections=[_jsonable(projection) for projection in filtered],
    )


def _validate_context(context: AuthorizedGraphOperationsContext) -> None:
    if not context.tenant_id.strip():
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Tenant is required")
    if not context.subject_id.strip():
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Subject is required")


def _require_write(context: AuthorizedGraphOperationsContext) -> None:
    roles = {str(role).strip().lower() for role in context.roles if str(role).strip()}
    if not context.can_write or not roles.intersection(_WRITE_ROLES):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Graph operation requires tenant write membership",
        )


def _required_pool(context: AuthorizedGraphOperationsContext, operation: str) -> Any:
    if context.pool is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"{operation} requires a durable pool",
        )
    return context.pool


def _tenant_pool(context: AuthorizedGraphOperationsContext, *, pool: Any | None = None) -> Any:
    source = context.pool if pool is None else pool
    if isinstance(source, TenantScopedPool):
        return source.for_tenant(context.tenant_id)
    if source is not None and hasattr(source, "acquire"):
        return TenantScopedPool(source, context.tenant_id)
    return source


def _graph_write_handler(*, config: RAGConfig, tenant_id: str) -> Any:
    async def _handler(operation: GraphWriteOperation, conn: Any) -> Any:
        if operation.tenant_id != tenant_id:
            raise ValueError("queued graph write tenant does not match authorized tenant")
        return await _maybe_await(handle_graph_write(operation, conn, config=config))

    return _handler


def _graph_write_queue_enabled(context: AuthorizedGraphOperationsContext) -> bool:
    return bool(getattr(context.config, "rag_graph_write_queue_enabled", False))


def _bounded_graph_queue_limit(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError("graph queue limit must be an integer from 1 to 100")
    if isinstance(value, int):
        limit = value
    elif isinstance(value, float):
        if not value.is_integer():
            raise ValueError("graph queue limit must be an integer from 1 to 100")
        limit = int(value)
    elif isinstance(value, str):
        text = value.strip()
        digits = text[1:] if text.startswith(("+", "-")) else text
        if not digits or not digits.isdecimal():
            raise ValueError("graph queue limit must be an integer from 1 to 100")
        limit = int(text)
    else:
        raise ValueError("graph queue limit must be an integer from 1 to 100")
    if not 1 <= limit <= 100:
        raise ValueError("graph queue limit must be between 1 and 100")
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


def _queue_status(state: GraphWriteQueueState) -> str:
    if state.failed_count:
        return "error"
    if state.pending_count or state.running_count:
        return "active"
    if state.completed_count:
        return "completed"
    return "empty"


def _configured_graph_provider(config: RAGConfig) -> str:
    provider = str(getattr(config, "rag_graph_store_provider", "postgres") or "postgres")
    normalized = provider.strip().casefold().replace("-", "_")
    return {"postgresql": "postgres", "sql": "postgres", "sql_fallback": "postgres"}.get(
        normalized, normalized
    )


def _graph_provider_no_network(context: AuthorizedGraphOperationsContext, provider: str) -> bool:
    metadata = dict(context.graph_store_metadata or {})
    if "no_network" in metadata:
        return bool(metadata["no_network"])
    return (
        provider not in _LOCAL_GRAPH_PROVIDERS and not context.allow_external_graph_provider_checks
    )


async def _probe_graph_store(
    store: object, *, provider: str, tenant_id: str, limit: int
) -> dict[str, Any]:
    health = getattr(store, "health", None)
    if health is not None:
        record = _jsonable(await _maybe_await(health()))
        if isinstance(record, dict):
            ready = bool(record.get("ready", record.get("ok", False)))
            return {
                "provider": provider,
                "ready": ready,
                "status": str(record.get("status", "ready" if ready else "not_ready")),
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


def _url_validation_record(url: str, *, allowed_hosts: set[str]) -> dict[str, Any]:
    parsed = urlparse(url)
    reasons: list[str] = []
    if parsed.scheme not in {"http", "https"}:
        reasons.append("scheme must be http or https")
    if not parsed.netloc:
        reasons.append("host is required")
    if parsed.username or parsed.password:
        reasons.append("credentials are not allowed in URL")
    hostname = (parsed.hostname or "").casefold()
    if allowed_hosts and not _host_allowed(hostname, allowed_hosts):
        reasons.append("host is not in allow list")
    return {
        "url": url,
        "scheme": parsed.scheme,
        "host": hostname,
        "valid": not reasons,
        "reasons": reasons,
        "validation_type": "url_validation",
        "reachable": None,
        "reachability_status": "not_checked",
        "request_attempted": False,
    }


async def _url_reachability_record(
    url: str, *, context: AuthorizedGraphOperationsContext, allowed_hosts: set[str]
) -> dict[str, Any]:
    request_attempted = False
    try:
        current = _validate_fetchable_url(url, context=context, allowed_hosts=allowed_hosts)
        redirects = 0
        while True:
            response = (
                await _fetch_url_with_injected_client(current.url, context)
                if context.url_http_client_factory is not None
                else await _fetch_url_pinned(current)
            )
            request_attempted = True
            if response["http_status"] in _REDIRECT_STATUSES:
                location = response.get("location")
                redirects += 1
                if not location or redirects > _MAX_URL_REDIRECTS:
                    return _reachability_failure(
                        "redirect_limit_exceeded", redirects, request_attempted=True
                    )
                redirect_url = str(httpx.URL(current.url).join(str(location)))
                current = _validate_fetchable_url(
                    redirect_url, context=context, allowed_hosts=allowed_hosts
                )
                continue
            return {
                "reachable": 200 <= int(response["http_status"]) < 400,
                "reachability_status": "checked",
                "http_status": response["http_status"],
                "final_url": _redacted_url(current.url),
                "redirect_count": redirects,
                "bytes_read": response["bytes_read"],
                "truncated": response["truncated"],
                "request_attempted": True,
                "failure_reason": None
                if 200 <= int(response["http_status"]) < 400
                else "http_error",
            }
    except Exception as exc:
        return _reachability_failure(str(exc), 0, request_attempted=request_attempted)


def _validate_fetchable_url(
    url: str, *, context: AuthorizedGraphOperationsContext, allowed_hosts: set[str]
) -> _ValidatedFetchUrl:
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or not parsed.hostname:
        raise ValueError("URL must be absolute http(s)")
    if parsed.username or parsed.password:
        raise ValueError("URL credentials are not allowed")
    host = parsed.hostname.rstrip(".").casefold()
    if allowed_hosts and not _host_allowed(host, allowed_hosts):
        raise ValueError("URL host is not in allow list")
    if host in {"localhost", "metadata.google.internal"} or host.endswith(".localhost"):
        raise ValueError("URL host is blocked")
    addresses = tuple(_resolve_url_host(context, host))
    if not addresses:
        raise ValueError("URL host did not resolve")
    safe_addresses: list[str] = []
    for address in addresses:
        if _is_blocked_url_address(address):
            raise ValueError("URL resolved to a blocked address")
        safe_addresses.append(str(ip_address(address)))
    normalized = urlunparse(
        parsed._replace(scheme=parsed.scheme.lower(), netloc=parsed.netloc.lower(), fragment="")
    )
    return _ValidatedFetchUrl(url=normalized, host=host, address=safe_addresses[0])


def _resolve_url_host(context: AuthorizedGraphOperationsContext, host: str) -> Sequence[str]:
    resolver = context.url_resolver or _default_url_resolver
    return resolver(host)


def _default_url_resolver(host: str) -> Sequence[str]:
    try:
        parsed = ip_address(host)
    except ValueError:
        records = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
        return tuple(str(sockaddr[0]) for *_prefix, sockaddr in records)
    return (str(parsed),)


def _is_blocked_url_address(value: str) -> bool:
    address = ip_address(value)
    return (
        address.is_loopback
        or address.is_private
        or address.is_link_local
        or address.is_multicast
        or address.is_reserved
        or address.is_unspecified
    )


def _url_http_client(context: AuthorizedGraphOperationsContext) -> Any:
    if context.url_http_client_factory is not None:
        return context.url_http_client_factory()
    return httpx.AsyncClient(timeout=_URL_FETCH_TIMEOUT_SECONDS, trust_env=False)


async def _fetch_url_with_injected_client(
    url: str, context: AuthorizedGraphOperationsContext
) -> dict[str, Any]:
    async with _url_http_client(context) as client:
        async with client.stream(
            "GET",
            url,
            headers={
                "Accept-Encoding": "identity",
                "Range": f"bytes=0-{_URL_FETCH_MAX_BYTES - 1}",
            },
            follow_redirects=False,
        ) as response:
            bytes_read = 0
            truncated = False
            async for chunk in response.aiter_bytes():
                bytes_read += len(chunk)
                if bytes_read > _URL_FETCH_MAX_BYTES:
                    truncated = True
                    break
            return {
                "http_status": response.status_code,
                "location": response.headers.get("location"),
                "bytes_read": min(bytes_read, _URL_FETCH_MAX_BYTES),
                "truncated": truncated,
            }


async def _fetch_url_pinned(target: _ValidatedFetchUrl) -> dict[str, Any]:
    parsed = urlparse(target.url)
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    ssl_context = ssl.create_default_context() if parsed.scheme == "https" else None
    reader: StreamReader
    writer: StreamWriter
    reader, writer = await wait_for(
        open_connection(
            target.address,
            port,
            ssl=ssl_context,
            server_hostname=target.host if ssl_context is not None else None,
        ),
        timeout=_URL_FETCH_TIMEOUT_SECONDS,
    )
    try:
        request_target = parsed.path or "/"
        if parsed.query:
            request_target = f"{request_target}?{parsed.query}"
        writer.write(
            (
                f"GET {request_target} HTTP/1.1\r\n"
                f"Host: {_host_header(parsed)}\r\n"
                "User-Agent: triple-hybrid-rag-graph-url-health/1\r\n"
                "Accept: */*\r\n"
                "Accept-Encoding: identity\r\n"
                f"Range: bytes=0-{_URL_FETCH_MAX_BYTES - 1}\r\n"
                "Connection: close\r\n"
                "\r\n"
            ).encode("ascii")
        )
        await wait_for(writer.drain(), timeout=_URL_FETCH_TIMEOUT_SECONDS)
        return await _read_http_response(reader)
    finally:
        writer.close()
        await _maybe_await(writer.wait_closed())


async def _read_http_response(reader: StreamReader) -> dict[str, Any]:
    header_bytes = b""
    while b"\r\n\r\n" not in header_bytes:
        chunk = await wait_for(reader.read(1024), timeout=_URL_FETCH_TIMEOUT_SECONDS)
        if not chunk:
            break
        header_bytes += chunk
        if len(header_bytes) > _URL_FETCH_MAX_HEADER_BYTES:
            raise ValueError("HTTP response headers exceeded limit")
    header_block, separator, body_prefix = header_bytes.partition(b"\r\n\r\n")
    if not separator:
        raise ValueError("HTTP response did not include complete headers")
    header_lines = header_block.decode("iso-8859-1").split("\r\n")
    status_parts = header_lines[0].split(" ", 2)
    if len(status_parts) < 2 or not status_parts[1].isdigit():
        raise ValueError("HTTP response status line is invalid")
    headers: dict[str, str] = {}
    for line in header_lines[1:]:
        if ":" not in line:
            continue
        name, value = line.split(":", 1)
        headers[name.strip().casefold()] = value.strip()
    bytes_read = min(len(body_prefix), _URL_FETCH_MAX_BYTES)
    truncated = len(body_prefix) > _URL_FETCH_MAX_BYTES
    while bytes_read < _URL_FETCH_MAX_BYTES and not truncated:
        chunk = await wait_for(
            reader.read(_URL_FETCH_MAX_BYTES - bytes_read + 1),
            timeout=_URL_FETCH_TIMEOUT_SECONDS,
        )
        if not chunk:
            break
        bytes_read += len(chunk)
        if bytes_read > _URL_FETCH_MAX_BYTES:
            bytes_read = _URL_FETCH_MAX_BYTES
            truncated = True
    return {
        "http_status": int(status_parts[1]),
        "location": headers.get("location"),
        "bytes_read": bytes_read,
        "truncated": truncated,
    }


def _host_header(parsed: Any) -> str:
    host = parsed.hostname or ""
    if parsed.port is not None:
        return f"{host}:{parsed.port}"
    return host


def _host_allowed(host: str, allowed_hosts: set[str]) -> bool:
    normalized = host.rstrip(".").casefold()
    return normalized in allowed_hosts


def _reachability_failure(
    reason: str, redirects: int, *, request_attempted: bool
) -> dict[str, Any]:
    return {
        "reachable": False,
        "reachability_status": "checked",
        "redirect_count": redirects,
        "failure_reason": reason,
        "request_attempted": request_attempted,
    }


def _redacted_url(url: str) -> str:
    parsed = urlparse(url)
    host = parsed.hostname or ""
    if parsed.port is not None:
        host = f"{host}:{parsed.port}"
    return urlunparse(parsed._replace(netloc=host, fragment=""))


def _graph_event_metadata(
    context: AuthorizedGraphOperationsContext, body: GraphEventRequest
) -> dict[str, Any]:
    metadata = dict(body.metadata)
    if body.actor:
        metadata["claimed_actor"] = body.actor
    metadata["subject_id"] = context.subject_id
    metadata["api_operation"] = "graph_event_append"
    return metadata


def _base_response(context: AuthorizedGraphOperationsContext, **payload: Any) -> dict[str, Any]:
    return {
        "api_version": "v1",
        "tenant_id": context.tenant_id,
        "subject_id": context.subject_id,
        **{key: _jsonable(value) for key, value in payload.items()},
    }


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
    if hasattr(value, "graph_query_metadata"):
        return _jsonable(value.graph_query_metadata)
    try:
        return asdict(value)
    except Exception:
        return str(value)


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


def _dependency_error(exc: Exception) -> HTTPException:
    return HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))


def _non_empty(value: str, message: str) -> str:
    stripped = str(value).strip()
    if not stripped:
        raise ValueError(message)
    return stripped

"""Redacted observability and query trace helpers.

This module is deliberately SDK-free and local-only. It provides a small
trace/audit service that records structured events while hashing sensitive query,
document, URL, and secret material before the payload can be logged or persisted.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
import uuid
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import Enum
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any

from triple_hybrid_rag.contracts import (
    ArtifactKind,
    Citation,
    EvidenceLink,
    PolicyCheck,
    QueryTrace,
    QueryTraceStep,
    SpanOffsets,
    TraceStepStatus,
)
from triple_hybrid_rag.provenance import AuditEvent

SECRET_PATTERN = re.compile(
    r"(?i)(bearer\s+[a-z0-9._\-]{12,}|sk-[a-z0-9._\-]{12,}|jina_[a-z0-9._\-]{12,}|"
    r"api[_-]?key\s*[:=]\s*[^\s,;}]+|token\s*[:=]\s*[^\s,;}]+|secret\s*[:=]\s*[^\s,;}]+)"
)
URL_PATTERN = re.compile(r"^[a-z][a-z0-9+.-]*://", re.IGNORECASE)
WINDOWS_ABSOLUTE_PATH_PATTERN = re.compile(r"^[a-zA-Z]:[\\/]")

logger = logging.getLogger(__name__)
_REQUEST_ID_CONTEXT: ContextVar[str | None] = ContextVar("request_id", default=None)
_TRACE_SPANS: list[TraceSpanRecord] = []
_TRACE_SPAN_LOCK = threading.RLock()

SECRET_KEY_PARTS = (
    "api_key",
    "apikey",
    "authorization",
    "bearer",
    "credential",
    "password",
    "secret",
    "token",
)
TEXT_KEY_PARTS = (
    "answer",
    "body",
    "comment",
    "content",
    "document",
    "message",
    "prompt",
    "query",
    "quoted_text",
    "source_text",
    "span_text",
    "text",
)
URL_KEY_PARTS = ("source_uri", "uri", "url")
PATH_KEY_PARTS = ("directory", "file_path", "filepath", "path", "source_path")
ID_KEY_PARTS = (
    "chunk_id",
    "collection",
    "content_hash",
    "correlation_id",
    "document_id",
    "evidence_id",
    "evidence_ids",
    "label",
    "owner_id",
    "parent_id",
    "provider",
    "provider_name",
    "provider_names",
    "query_hash",
    "route",
    "source_span_ids",
    "span_id",
    "step_id",
    "tenant_id",
    "trace_id",
)


@dataclass(frozen=True)
class RedactionPolicy:
    """Configuration for deterministic local redaction."""

    redact_queries: bool = True
    redact_document_text: bool = True
    redact_urls: bool = True
    include_previews: bool = False
    preview_chars: int = 32
    long_text_threshold: int = 256


@dataclass(frozen=True)
class ObservabilityEvent:
    """Structured trace or audit event with a redacted payload."""

    event_id: str
    event_type: str
    tenant_id: str
    trace_id: str
    correlation_id: str
    route: str | None = None
    provider_names: list[str] = field(default_factory=list)
    latency_ms: float | None = None
    cost_usd: float | None = None
    status: str = "completed"
    payload: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.utcnow)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible event payload."""

        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "tenant_id": self.tenant_id,
            "trace_id": self.trace_id,
            "correlation_id": self.correlation_id,
            "route": self.route,
            "provider_names": list(self.provider_names),
            "latency_ms": self.latency_ms,
            "cost_usd": self.cost_usd,
            "status": self.status,
            "payload": dict(self.payload),
            "created_at": self.created_at.isoformat(),
        }


@dataclass(frozen=True)
class TraceSpanRecord:
    """Dependency-free structured span with redacted attributes."""

    span_id: str
    name: str
    trace_id: str
    request_id: str
    parent_span_id: str | None = None
    tenant_id: str | None = None
    span_type: str | None = None
    status: str = "completed"
    duration_ms: float = 0.0
    attributes: dict[str, Any] = field(default_factory=dict)
    started_at: datetime = field(default_factory=datetime.utcnow)
    ended_at: datetime = field(default_factory=datetime.utcnow)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible span payload."""

        return {
            "span_id": self.span_id,
            "name": self.name,
            "trace_id": self.trace_id,
            "request_id": self.request_id,
            "parent_span_id": self.parent_span_id,
            "tenant_id": self.tenant_id,
            "span_type": self.span_type,
            "status": self.status,
            "duration_ms": self.duration_ms,
            "attributes": dict(self.attributes),
            "started_at": self.started_at.isoformat(),
            "ended_at": self.ended_at.isoformat(),
        }


class RequestIdMiddleware:
    """ASGI middleware that binds one UUID request ID per HTTP request."""

    header_name = "x-request-id"

    response_header_name = b"x-request-id"

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        request_id = _request_id_from_headers(scope.get("headers") or ()) or new_request_id()
        state = scope.setdefault("state", {})
        if isinstance(state, dict):
            state["request_id"] = request_id
        token = bind_request_id(request_id)

        async def send_with_request_id(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                headers = list(message.get("headers") or [])
                headers = [
                    (name, value)
                    for name, value in headers
                    if name.lower() != self.response_header_name
                ]
                headers.append((self.response_header_name, request_id.encode("ascii")))
                message = {**message, "headers": headers}
            await send(message)

        try:
            logger.debug("Request started", extra={"request_id": request_id})
            await self.app(scope, receive, send_with_request_id)
        finally:
            logger.debug("Request finished", extra={"request_id": request_id})
            reset_request_id(token)


class RedactedObservabilityService:
    """In-memory trace/audit service with deterministic redaction."""

    def __init__(self, policy: RedactionPolicy | None = None, sink: Any | None = None) -> None:
        self.policy = policy or RedactionPolicy()
        self.sink = sink
        self.events: list[ObservabilityEvent] = []
        self.query_traces: list[QueryTrace] = []
        self.trace_spans: list[TraceSpanRecord] = []

    def record_span(self, span: TraceSpanRecord) -> TraceSpanRecord:
        """Record one already-redacted local trace span."""

        self.trace_spans.append(span)
        self.record_event(
            "span",
            tenant_id=span.tenant_id or "unknown",
            trace_id=span.trace_id,
            correlation_id=span.request_id,
            route=span.name,
            latency_ms=span.duration_ms,
            status=span.status,
            payload=span.to_dict(),
        )
        return span

    def record_event(
        self,
        event_type: str,
        *,
        tenant_id: str,
        trace_id: str,
        correlation_id: str | None = None,
        route: str | None = None,
        provider_names: Sequence[str] | None = None,
        latency_ms: float | None = None,
        cost_usd: float | None = None,
        status: str = "completed",
        payload: Mapping[str, Any] | None = None,
    ) -> ObservabilityEvent:
        """Record one redacted observability event."""

        event = ObservabilityEvent(
            event_id=f"{trace_id}:{event_type}:{len(self.events) + 1}",
            event_type=event_type,
            tenant_id=tenant_id,
            trace_id=trace_id,
            correlation_id=correlation_id or trace_id,
            route=route,
            provider_names=[str(provider) for provider in provider_names or ()],
            latency_ms=latency_ms,
            cost_usd=cost_usd,
            status=status,
            payload=redact_payload(payload or {}, self.policy),
        )
        self.events.append(event)
        return event

    def record_ingestion_event(
        self,
        *,
        tenant_id: str,
        trace_id: str,
        document_id: str,
        payload: Mapping[str, Any] | None = None,
        status: str = "completed",
        latency_ms: float | None = None,
    ) -> ObservabilityEvent:
        """Record a redacted ingestion event."""

        return self.record_event(
            "ingestion",
            tenant_id=tenant_id,
            trace_id=trace_id,
            route="ingestion",
            status=status,
            latency_ms=latency_ms,
            payload={"document_id": document_id, **dict(payload or {})},
        )

    def record_retrieval_event(
        self,
        *,
        tenant_id: str,
        trace_id: str,
        route: str,
        query: str,
        provider_names: Sequence[str] | None = None,
        latency_ms: float | None = None,
        cost_usd: float | None = None,
        payload: Mapping[str, Any] | None = None,
    ) -> ObservabilityEvent:
        """Record a redacted retrieval event."""

        return self.record_event(
            "retrieval",
            tenant_id=tenant_id,
            trace_id=trace_id,
            route=route,
            provider_names=provider_names,
            latency_ms=latency_ms,
            cost_usd=cost_usd,
            payload={"query": query, **dict(payload or {})},
        )

    def record_provider_event(
        self,
        *,
        tenant_id: str,
        trace_id: str,
        provider_name: str,
        provider_kind: str,
        status: str,
        latency_ms: float | None = None,
        cost_usd: float | None = None,
        error: str | None = None,
        fallback_to: str | None = None,
        payload: Mapping[str, Any] | None = None,
    ) -> ObservabilityEvent:
        """Record a provider call, including failures and local fallbacks."""

        event_payload: dict[str, Any] = {
            "provider_name": provider_name,
            "provider_kind": provider_kind,
            "fallback_to": fallback_to,
            **dict(payload or {}),
        }
        if error:
            event_payload["error"] = _redact_error(error, self.policy)
        return self.record_event(
            "provider",
            tenant_id=tenant_id,
            trace_id=trace_id,
            provider_names=[provider_name],
            latency_ms=latency_ms,
            cost_usd=cost_usd,
            status=status,
            payload=event_payload,
        )

    def record_policy_decision(
        self,
        check: PolicyCheck,
        *,
        trace_id: str,
        correlation_id: str | None = None,
    ) -> ObservabilityEvent:
        """Record a policy decision without leaking policy metadata secrets."""

        return self.record_event(
            "policy",
            tenant_id=check.tenant_id,
            trace_id=trace_id,
            correlation_id=correlation_id,
            route=check.action,
            status=check.decision.value,
            payload={
                "check_id": check.check_id,
                "resource_type": check.resource_type.value,
                "resource_id": check.resource_id,
                "subject": check.subject,
                "action": check.action,
                "decision": check.decision.value,
                "constraints": check.constraints,
                "reason": check.reason,
            },
        )

    def record_eval_event(
        self,
        *,
        tenant_id: str,
        trace_id: str,
        evaluator: str,
        status: str,
        score: float | None = None,
        payload: Mapping[str, Any] | None = None,
    ) -> ObservabilityEvent:
        """Record an evaluation-style observability event."""

        return self.record_event(
            "eval",
            tenant_id=tenant_id,
            trace_id=trace_id,
            route=evaluator,
            status=status,
            payload={"evaluator": evaluator, "score": score, **dict(payload or {})},
        )

    def record_audit_event(
        self,
        *,
        tenant_id: str,
        trace_id: str,
        actor: str,
        action: str,
        resource_type: ArtifactKind,
        resource_id: str,
        outcome: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> AuditEvent:
        """Create and record a durable audit event with redacted metadata."""

        event = AuditEvent(
            event_id=f"{trace_id}:audit:{len(self.events) + 1}",
            tenant_id=tenant_id,
            actor=actor,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            outcome=outcome,
            metadata=redact_payload(metadata or {}, self.policy),
        )
        self.record_event(
            "audit",
            tenant_id=tenant_id,
            trace_id=trace_id,
            route=action,
            status=outcome,
            payload={
                "actor": actor,
                "action": action,
                "resource_type": resource_type.value,
                "resource_id": resource_id,
                "outcome": outcome,
                "metadata": event.metadata,
            },
        )
        return event

    def build_query_trace(
        self,
        *,
        trace_id: str,
        tenant_id: str,
        query: str,
        steps: Sequence[QueryTraceStep | Mapping[str, Any]],
        citations: Sequence[Citation] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> QueryTrace:
        """Build a durable QueryTrace with redacted query, steps, and metadata."""

        trace = QueryTrace(
            trace_id=trace_id,
            tenant_id=tenant_id,
            query=stable_hash(query),
            steps=[
                self._redact_step(_coerce_step(index, step))
                for index, step in enumerate(steps, start=1)
            ],
            citations=[self._redact_citation(citation) for citation in citations or ()],
            metadata=redact_payload(
                {"query_hash": stable_hash(query), **dict(metadata or {})}, self.policy
            ),
        )
        return trace

    def build_retrieval_query_trace(
        self,
        *,
        trace_id: str,
        tenant_id: str,
        query: str,
        trace_metadata: Mapping[str, Any],
        citations: Sequence[Citation] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> QueryTrace:
        """Convert canonical retrieval metadata into a redacted QueryTrace."""

        stages = [str(stage) for stage in trace_metadata.get("stages", [])]
        timings = _mapping(trace_metadata.get("timings_ms"))
        steps = [
            QueryTraceStep(
                step_id=f"{trace_id}:{stage}:{index}",
                name=stage,
                status=TraceStepStatus.COMPLETED,
                provider=_provider_for_stage(stage, trace_metadata),
                duration_ms=float(timings.get(stage, 0.0) or 0.0),
                inputs={"query_hash": stable_hash(query)}
                if stage in {"planning", "semantic", "lexical", "graph"}
                else {},
                outputs=_stage_outputs(stage, trace_metadata),
            )
            for index, stage in enumerate(stages, start=1)
        ]
        return self.build_query_trace(
            trace_id=trace_id,
            tenant_id=tenant_id,
            query=query,
            steps=steps,
            citations=citations,
            metadata={"trace": dict(trace_metadata), **dict(metadata or {})},
        )

    async def record_query_trace(self, trace: QueryTrace) -> None:
        """Persist a redacted query trace locally and into an optional sink."""

        redacted = self.redact_query_trace(trace)
        self.query_traces.append(redacted)
        self.record_event(
            "query_trace",
            tenant_id=redacted.tenant_id,
            trace_id=redacted.trace_id,
            route="query_trace",
            payload=query_trace_to_dict(redacted),
        )
        if self.sink is not None:
            await self.sink.record_query_trace(redacted)

    def redact_query_trace(self, trace: QueryTrace) -> QueryTrace:
        """Return a copy of a QueryTrace with all sensitive fields redacted."""

        return QueryTrace(
            trace_id=trace.trace_id,
            tenant_id=trace.tenant_id,
            query=stable_hash(trace.query)
            if not trace.query.startswith("sha256:")
            else trace.query,
            steps=[self._redact_step(step) for step in trace.steps],
            citations=[self._redact_citation(citation) for citation in trace.citations],
            created_at=trace.created_at,
            metadata=redact_payload(trace.metadata, self.policy),
        )

    def _redact_step(self, step: QueryTraceStep) -> QueryTraceStep:
        return QueryTraceStep(
            step_id=step.step_id,
            name=step.name,
            status=step.status,
            provider=step.provider,
            duration_ms=step.duration_ms,
            inputs=redact_payload(step.inputs, self.policy),
            outputs=redact_payload(step.outputs, self.policy),
            error=_redact_error(step.error, self.policy) if step.error else None,
        )

    def _redact_citation(self, citation: Citation) -> Citation:
        return replace(
            citation,
            evidence_links=[
                self._redact_evidence(evidence) for evidence in citation.evidence_links
            ],
            quoted_text=stable_hash(citation.quoted_text) if citation.quoted_text else "",
            source_uri=stable_hash(citation.source_uri)
            if citation.source_uri and self.policy.redact_urls
            else citation.source_uri,
            metadata=redact_payload(citation.metadata, self.policy),
        )

    def _redact_evidence(self, evidence: EvidenceLink) -> EvidenceLink:
        return replace(evidence, metadata=redact_payload(evidence.metadata, self.policy))


def redact_payload(value: Any, policy: RedactionPolicy | None = None) -> Any:
    """Return a JSON-compatible copy with sensitive values replaced by hashes."""

    active_policy = policy or RedactionPolicy()
    return _redact_value(value, active_policy, key_path=())


def stable_hash(value: Any) -> str:
    """Return a stable sha256-prefixed hash for arbitrary JSON-like values."""

    if isinstance(value, bytes):
        raw = value
    elif isinstance(value, str):
        raw = value.encode("utf-8")
    else:
        raw = json.dumps(_json_safe(value), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"sha256:{hashlib.sha256(raw).hexdigest()}"


def query_trace_to_dict(trace: QueryTrace) -> dict[str, Any]:
    """Serialize a QueryTrace to JSON-compatible data without private helpers."""

    return {
        "trace_id": trace.trace_id,
        "tenant_id": trace.tenant_id,
        "query": trace.query,
        "steps": [
            {
                "step_id": step.step_id,
                "name": step.name,
                "status": step.status.value,
                "provider": step.provider,
                "duration_ms": step.duration_ms,
                "inputs": dict(step.inputs),
                "outputs": dict(step.outputs),
                "error": step.error,
            }
            for step in trace.steps
        ],
        "citations": [citation.to_dict() for citation in trace.citations],
        "created_at": trace.created_at.isoformat(),
        "metadata": dict(trace.metadata),
    }


def new_request_id() -> str:
    """Return a fresh UUID request identifier."""

    return str(uuid.uuid4())


def bind_request_id(request_id: str | None = None) -> Token[str | None]:
    """Bind a request ID for CLI, service, or ASGI execution contexts."""

    return _REQUEST_ID_CONTEXT.set(request_id or new_request_id())


def reset_request_id(token: Token[str | None]) -> None:
    """Restore the previous request ID context."""

    _REQUEST_ID_CONTEXT.reset(token)


def get_request_id() -> str:
    """Return the active request ID, creating one for non-ASGI callers."""

    request_id = _REQUEST_ID_CONTEXT.get()
    if request_id is None:
        request_id = new_request_id()
        _REQUEST_ID_CONTEXT.set(request_id)
    return request_id


@contextmanager
def trace_span(
    name: str,
    *,
    trace_id: str | None = None,
    request_id: str | None = None,
    parent_span_id: str | None = None,
    tenant_id: str | None = None,
    span_type: str | None = None,
    attributes: Mapping[str, Any] | None = None,
    service: RedactedObservabilityService | None = None,
    policy: RedactionPolicy | None = None,
):
    """Create a structured local span and redact payloads before reporting."""

    active_policy = policy or (service.policy if service is not None else RedactionPolicy())
    active_request_id = request_id or get_request_id()
    active_trace_id = trace_id or active_request_id
    span_id = str(uuid.uuid4())
    started_at = datetime.utcnow()
    started = time.perf_counter()
    mutable_attributes: dict[str, Any] = dict(attributes or {})
    status = "completed"

    try:
        yield mutable_attributes
    except Exception as exc:
        status = "failed"
        mutable_attributes["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        ended_at = datetime.utcnow()
        duration_ms = (time.perf_counter() - started) * 1000
        span = TraceSpanRecord(
            span_id=span_id,
            name=name,
            trace_id=active_trace_id,
            request_id=active_request_id,
            parent_span_id=parent_span_id,
            tenant_id=tenant_id,
            span_type=span_type,
            status=status,
            duration_ms=duration_ms,
            attributes=redact_payload(mutable_attributes, active_policy),
            started_at=started_at,
            ended_at=ended_at,
        )
        with _TRACE_SPAN_LOCK:
            _TRACE_SPANS.append(span)
        if service is not None:
            service.record_span(span)


def get_trace_report(*, limit: int = 50) -> dict[str, Any]:
    """Return aggregate local trace data without raw span content."""

    with _TRACE_SPAN_LOCK:
        spans = list(_TRACE_SPANS)
    total_spans = len(spans)
    spans_by_name: dict[str, int] = {}
    spans_by_status: dict[str, int] = {}
    for span in spans:
        spans_by_name[span.name] = spans_by_name.get(span.name, 0) + 1
        spans_by_status[span.status] = spans_by_status.get(span.status, 0) + 1
    total_duration_ms = sum(span.duration_ms for span in spans)
    safe_limit = max(0, limit)

    return {
        "total_spans": total_spans,
        "spans_by_name": spans_by_name,
        "spans_by_status": spans_by_status,
        "average_duration_ms": total_duration_ms / total_spans if total_spans else 0.0,
        "recent_spans": [span.to_dict() for span in spans[-safe_limit:]],
    }


def reset_trace_report() -> None:
    """Clear local span state for deterministic tests and short-lived CLIs."""

    with _TRACE_SPAN_LOCK:
        _TRACE_SPANS.clear()


def _redact_value(value: Any, policy: RedactionPolicy, *, key_path: tuple[str, ...]) -> Any:
    key = key_path[-1].lower() if key_path else ""
    if isinstance(value, Mapping):
        return {
            str(item_key): _redact_value(item_value, policy, key_path=(*key_path, str(item_key)))
            for item_key, item_value in value.items()
        }
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_redact_value(item, policy, key_path=key_path) for item in value]
    if isinstance(value, bytes):
        return _redaction(value, "bytes", policy)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, SpanOffsets):
        return {
            "page_start": value.page_start,
            "page_end": value.page_end,
            "char_start": value.char_start,
            "char_end": value.char_end,
        }
    if isinstance(value, str):
        return _redact_string(value, key, policy)
    return value


def _redact_string(value: str, key: str, policy: RedactionPolicy) -> Any:
    lowered = key.lower()
    if value.startswith("sha256:"):
        return value
    if _is_identifier_key(lowered):
        return SECRET_PATTERN.sub("[REDACTED_SECRET]", value)
    if _is_secret_key(lowered) or SECRET_PATTERN.search(value):
        return _redaction(value, "secret", policy)
    if _is_path_key(lowered) and _is_absolute_path(value):
        return _path_redaction(value)
    if policy.redact_urls and (_is_url_key(lowered) or URL_PATTERN.match(value)):
        return _redaction(value, "url", policy)
    if _is_text_key(lowered, policy) or (
        policy.redact_document_text and len(value) > policy.long_text_threshold
    ):
        return _redaction(value, "text", policy)
    return value


def _redaction(value: Any, redaction_type: str, policy: RedactionPolicy) -> dict[str, Any]:
    redacted: dict[str, Any] = {
        "redacted": True,
        "type": redaction_type,
        "hash": stable_hash(value),
        "length": len(value) if isinstance(value, (str, bytes, bytearray)) else None,
    }
    if (
        policy.include_previews
        and redaction_type not in {"secret", "url"}
        and isinstance(value, str)
    ):
        redacted["preview"] = SECRET_PATTERN.sub("[REDACTED_SECRET]", value[: policy.preview_chars])
    return redacted


def _redact_error(error: str | None, policy: RedactionPolicy) -> str | None:
    if error is None:
        return None
    if SECRET_PATTERN.search(error):
        return stable_hash(error)
    return SECRET_PATTERN.sub("[REDACTED_SECRET]", error)


def _is_secret_key(key: str) -> bool:
    return any(part in key for part in SECRET_KEY_PARTS)


def _is_text_key(key: str, policy: RedactionPolicy) -> bool:
    if not policy.redact_queries and key == "query":
        return False
    if not policy.redact_document_text and key in {"text", "content", "document", "document_text"}:
        return False
    return any(part == key or key.endswith(f"_{part}") or part in key for part in TEXT_KEY_PARTS)


def _is_url_key(key: str) -> bool:
    return any(part == key or key.endswith(f"_{part}") or part in key for part in URL_KEY_PARTS)


def _is_path_key(key: str) -> bool:
    return any(part == key or key.endswith(f"_{part}") for part in PATH_KEY_PARTS)


def _is_identifier_key(key: str) -> bool:
    return any(part == key or key.endswith(f"_{part}") for part in ID_KEY_PARTS)


def _is_absolute_path(value: str) -> bool:
    return value.startswith("/") or WINDOWS_ABSOLUTE_PATH_PATTERN.match(value) is not None


def _path_redaction(value: str) -> dict[str, Any]:
    basename = (
        PureWindowsPath(value).name
        if WINDOWS_ABSOLUTE_PATH_PATTERN.match(value)
        else PurePosixPath(value).name
    )
    return {
        "redacted": True,
        "type": "path",
        "basename": basename,
        "hash": stable_hash(value),
    }


def _request_id_from_headers(headers: Sequence[tuple[bytes, bytes]]) -> str | None:
    for name, value in headers:
        if name.lower() == RequestIdMiddleware.response_header_name:
            candidate = value.decode("ascii", errors="ignore")
            try:
                return str(uuid.UUID(candidate))
            except ValueError:
                return None
    return None


def _coerce_step(index: int, step: QueryTraceStep | Mapping[str, Any]) -> QueryTraceStep:
    if isinstance(step, QueryTraceStep):
        return step
    status_value = str(step.get("status", TraceStepStatus.COMPLETED.value))
    return QueryTraceStep(
        step_id=str(step.get("step_id") or f"step-{index}"),
        name=str(step.get("name") or "step"),
        status=TraceStepStatus(status_value),
        provider=_optional_string(step.get("provider")),
        duration_ms=float(step.get("duration_ms", 0.0) or 0.0),
        inputs=dict(_mapping(step.get("inputs"))),
        outputs=dict(_mapping(step.get("outputs"))),
        error=_optional_string(step.get("error")),
    )


def _provider_for_stage(stage: str, trace_metadata: Mapping[str, Any]) -> str | None:
    providers = _mapping(trace_metadata.get("providers"))
    provider = providers.get(stage)
    return str(provider) if provider else None


def _stage_outputs(stage: str, trace_metadata: Mapping[str, Any]) -> dict[str, Any]:
    if stage in {"lexical", "semantic", "graph"}:
        counts = _mapping(trace_metadata.get("channel_counts"))
        return {"candidate_count": counts.get(stage, 0)}
    if stage == "policy":
        return {"route_policy": trace_metadata.get("route_policy", {})}
    if stage in {"hyde", "query_expansion"}:
        enhancement_status = _mapping(trace_metadata.get("enhancement_status"))
        return {"enhancement_status": enhancement_status.get(stage, {})}
    return {}


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _optional_string(value: Any) -> str | None:
    return str(value) if value is not None else None


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_json_safe(item) for item in value]
    if isinstance(value, bytes):
        return value.hex()
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        return value.isoformat()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


TraceAuditService = RedactedObservabilityService
QueryTraceService = RedactedObservabilityService

__all__ = [
    "RequestIdMiddleware",
    "ObservabilityEvent",
    "QueryTraceService",
    "RedactedObservabilityService",
    "RedactionPolicy",
    "TraceAuditService",
    "TraceSpanRecord",
    "bind_request_id",
    "get_request_id",
    "get_trace_report",
    "new_request_id",
    "query_trace_to_dict",
    "redact_payload",
    "reset_request_id",
    "reset_trace_report",
    "stable_hash",
    "trace_span",
]

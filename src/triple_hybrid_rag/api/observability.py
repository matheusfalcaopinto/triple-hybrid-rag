"""Authenticated observability status and redacted Langfuse export previews."""

from __future__ import annotations

import importlib.util
import inspect
from collections.abc import Awaitable, Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field, model_validator

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.observability import get_trace_report, redact_payload, stable_hash

LangfusePayloadType = Literal["trace", "span", "score", "feedback"]
_MAX_EXPORT_PREVIEW_BYTES = 64_000


@dataclass(frozen=True)
class AuthorizedObservabilityContext:
    """Server-resolved tenant context for observability APIs."""

    config: RAGConfig
    tenant_id: str
    subject_id: str
    pool: Any | None = None
    roles: tuple[str, ...] = ()
    is_admin: bool = False


AuthorizeObservabilityRequest = Callable[
    [Request], AuthorizedObservabilityContext | Awaitable[AuthorizedObservabilityContext]
]


class _ObservabilityValidationRoute(APIRoute):
    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        original = super().get_route_handler()

        async def sanitized_handler(request: Request) -> Response:
            try:
                return await original(request)
            except RequestValidationError as exc:
                return JSONResponse(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    content={"detail": _sanitized_validation_errors(exc.errors())},
                )

        return sanitized_handler


class LangfuseExportPreviewRequest(BaseModel):
    """Bounded redacted export-preview request.

    The API intentionally previews the Langfuse payload that would be exported; it
    does not deliver to Langfuse or call the SDK/network.
    """

    model_config = ConfigDict(extra="forbid")

    payload_type: LangfusePayloadType = "trace"
    payload: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _bounded_payload(self) -> LangfuseExportPreviewRequest:
        size = len(str(self.payload).encode("utf-8"))
        if size > _MAX_EXPORT_PREVIEW_BYTES:
            raise ValueError("payload is too large for observability export preview")
        return self


def build_observability_router(
    authorize_request: AuthorizeObservabilityRequest | None = None,
) -> APIRouter:
    """Build ``/v1/observability`` routes."""

    router = APIRouter(
        prefix="/v1/observability",
        tags=["observability"],
        route_class=_ObservabilityValidationRoute,
    )

    async def context_dependency(request: Request) -> AuthorizedObservabilityContext:
        callback = authorize_request or getattr(
            request.app.state, "observability_authorize_request", None
        )
        if callback is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Observability API is not mounted with an authorization dependency",
            )
        raw = callback(request)
        context = await raw if inspect.isawaitable(raw) else raw
        if not isinstance(context, AuthorizedObservabilityContext):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Observability authorization dependency returned an invalid context",
            )
        if not context.tenant_id.strip():
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Tenant is required")
        if not context.subject_id.strip():
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED, detail="Subject is required"
            )
        return context

    @router.get("/langfuse/status")
    async def langfuse_status(request: Request) -> dict[str, Any]:
        context = await context_dependency(request)
        return _langfuse_status_payload(context)

    @router.get("/langfuse/report")
    async def langfuse_report(
        request: Request, limit: int = Query(default=20, ge=0, le=100)
    ) -> dict[str, Any]:
        context = await context_dependency(request)
        report = _tenant_trace_report(context.tenant_id, limit=limit)
        return {
            **_base_response(context),
            "provider": "langfuse",
            "report": report,
            "network_checked": False,
            "external_export_attempted": False,
        }

    @router.post("/langfuse/export-preview")
    async def langfuse_export_preview(
        body: LangfuseExportPreviewRequest, request: Request
    ) -> dict[str, Any]:
        context = await context_dependency(request)
        status_payload = _langfuse_status_payload(context)
        redacted = redact_payload(
            {
                "tenant_id": context.tenant_id,
                "subject_id": context.subject_id,
                "payload_type": body.payload_type,
                "payload": dict(body.payload),
            }
        )
        return {
            **_base_response(context),
            "provider": "langfuse",
            "payload_type": body.payload_type,
            "configured": status_payload["langfuse"]["configured"],
            "sdk_available": status_payload["langfuse"]["sdk_available"],
            "would_export": status_payload["enabled"]
            and status_payload["langfuse"]["configured"]
            and status_payload["langfuse"]["sdk_available"],
            "delivery_verified": False,
            "network_checked": False,
            "external_export_attempted": False,
            "payload_hash": stable_hash(redacted),
            "redacted_payload": redacted,
        }

    return router


def _base_response(context: AuthorizedObservabilityContext) -> dict[str, Any]:
    return {"tenant_id": context.tenant_id, "subject_id": context.subject_id}


def _langfuse_status_payload(context: AuthorizedObservabilityContext) -> dict[str, Any]:
    config = context.config
    export_sinks = _configured_sinks(config)
    provider_selected = str(getattr(config, "rag_observability_provider", "") or "")
    export_enabled = bool(getattr(config, "rag_retrieval_observability_export_enabled", False))
    langfuse_export_selected = export_enabled and "langfuse" in export_sinks
    selected = provider_selected == "langfuse"
    configured = _langfuse_configured(config)
    sdk_available = importlib.util.find_spec("langfuse") is not None
    enabled = selected or langfuse_export_selected
    availability = configured and sdk_available
    if not enabled:
        readiness_status = "disabled"
    elif not configured:
        readiness_status = "missing_configuration"
    elif not sdk_available:
        readiness_status = "sdk_missing"
    else:
        readiness_status = "configured_no_delivery_probe"
    return {
        **_base_response(context),
        "provider": "langfuse",
        "enabled": enabled,
        "selected_provider": provider_selected or "db_otel",
        "export_enabled": export_enabled,
        "configured_sinks": export_sinks,
        "langfuse": {
            "selected": selected,
            "configured": configured,
            "host_configured": bool(str(getattr(config, "langfuse_host", "") or "").strip()),
            "public_key_configured": bool(
                str(getattr(config, "langfuse_public_key", "") or "").strip()
            ),
            "secret_key_configured": bool(
                str(getattr(config, "langfuse_secret_key", "") or "").strip()
            ),
            "sdk_available": sdk_available,
            "available": availability,
            "timeout_seconds": float(getattr(config, "langfuse_timeout", 0.0) or 0.0),
            "batch_size": int(getattr(config, "langfuse_batch_size", 0) or 0),
            "flush_at": int(getattr(config, "langfuse_flush_at", 0) or 0),
            "flush_interval_seconds": float(getattr(config, "langfuse_flush_interval", 0.0) or 0.0),
        },
        "readiness": {
            "status": readiness_status,
            "ready": False,
            "delivery_verified": False,
            "reason": _readiness_reason(readiness_status),
        },
        "network_checked": False,
        "external_export_attempted": False,
    }


def _configured_sinks(config: RAGConfig) -> list[str]:
    raw = str(getattr(config, "rag_retrieval_observability_export_sinks", "") or "")
    return [sink.strip() for sink in raw.split(",") if sink.strip()]


def _langfuse_configured(config: RAGConfig) -> bool:
    return all(
        str(getattr(config, field, "") or "").strip()
        for field in ("langfuse_host", "langfuse_public_key", "langfuse_secret_key")
    )


def _readiness_reason(readiness_status: str) -> str:
    return {
        "disabled": "Langfuse is not selected as the observability provider or export sink.",
        "missing_configuration": "Langfuse requires host, public key, and secret key before export can be attempted.",
        "sdk_missing": "Langfuse SDK is not installed in this environment.",
        "configured_no_delivery_probe": "Langfuse is configured locally; this endpoint does not perform network delivery probes.",
    }[readiness_status]


def _sanitized_validation_errors(errors: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    sanitized: list[dict[str, Any]] = []
    for error in errors:
        item = {
            "type": str(error.get("type") or "value_error"),
            "loc": list(error.get("loc") or ()),
            "msg": str(error.get("msg") or "Invalid request"),
        }
        sanitized.append(item)
    return sanitized


def _tenant_trace_report(tenant_id: str, *, limit: int) -> dict[str, Any]:
    raw = get_trace_report(limit=100)
    spans = [
        span
        for span in raw.get("recent_spans", [])
        if isinstance(span, Mapping) and span.get("tenant_id") == tenant_id
    ]
    bounded = spans[-limit:] if limit else []
    by_name: dict[str, int] = {}
    by_status: dict[str, int] = {}
    for span in spans:
        name = str(span.get("name") or "unknown")
        status_value = str(span.get("status") or "unknown")
        by_name[name] = by_name.get(name, 0) + 1
        by_status[status_value] = by_status.get(status_value, 0) + 1
    return {
        "total_spans": len(spans),
        "spans_by_name": by_name,
        "spans_by_status": by_status,
        "recent_spans": bounded,
        "source": "local_redacted_trace_report",
    }


__all__ = [
    "AuthorizedObservabilityContext",
    "LangfuseExportPreviewRequest",
    "build_observability_router",
]

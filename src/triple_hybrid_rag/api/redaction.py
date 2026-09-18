"""Authenticated API for governance redaction previews."""

from __future__ import annotations

import inspect
import json
from collections.abc import Awaitable, Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field, field_validator

from triple_hybrid_rag.governance.redaction import redact_governance_value


@dataclass(frozen=True)
class AuthorizedRedactionContext:
    """Trusted server-resolved context for redaction API requests."""

    tenant_id: str
    subject_id: str


AuthorizeRedactionRequest = Callable[
    [Request], AuthorizedRedactionContext | Awaitable[AuthorizedRedactionContext]
]


class RedactionPreviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    payload: Any = Field(description="JSON-compatible payload to redact")

    @field_validator("payload")
    @classmethod
    def _payload_json_bounded(cls, value: Any) -> Any:
        try:
            encoded = json.dumps(value, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError) as exc:
            raise ValueError("payload must be JSON-compatible") from exc
        if len(encoded.encode("utf-8")) > 64_000:
            raise ValueError("payload is too large for redaction preview")
        return value


class _RedactionValidationRoute(APIRoute):
    """Return validation failures without echoing unredacted request input."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        original_handler = super().get_route_handler()

        async def sanitized_handler(request: Request) -> Response:
            try:
                return await original_handler(request)
            except RequestValidationError as exc:
                return JSONResponse(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    content={"detail": _sanitized_validation_errors(exc.errors())},
                )

        return sanitized_handler


def build_redaction_router(
    authorize_request: AuthorizeRedactionRequest | None = None,
) -> APIRouter:
    """Build the public ``/v1/security/redaction`` router."""

    api = APIRouter(
        prefix="/v1/security/redaction",
        tags=["security", "redaction"],
        route_class=_RedactionValidationRoute,
    )

    async def context_dependency(request: Request) -> AuthorizedRedactionContext:
        callback = authorize_request or getattr(
            request.app.state, "redaction_authorize_request", None
        )
        if callback is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Redaction API is not mounted with an authorization dependency",
            )
        raw = callback(request)
        context = await raw if inspect.isawaitable(raw) else raw
        if not isinstance(context, AuthorizedRedactionContext):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Redaction authorization dependency returned an invalid context",
            )
        _validate_context(context)
        return context

    @api.post("/preview")
    async def preview_endpoint(body: RedactionPreviewRequest, request: Request) -> dict[str, Any]:
        context = await context_dependency(request)
        redacted = redact_governance_value(body.payload)
        return {
            "tenant_id": context.tenant_id,
            "subject_id": context.subject_id,
            "redacted": cast(Any, redacted),
            "policy": {
                "secrets": True,
                "sensitive_text": True,
                "absolute_paths": True,
                "urls": True,
            },
        }

    return api


def _sanitized_validation_errors(errors: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    sanitized: list[dict[str, Any]] = []
    for error in errors:
        item: dict[str, Any] = {}
        error_type = error.get("type")
        location = error.get("loc")
        message = error.get("msg")
        if isinstance(error_type, str):
            item["type"] = error_type
        if isinstance(location, (list, tuple)):
            item["loc"] = [str(part) if not isinstance(part, int) else part for part in location]
        if isinstance(message, str):
            item["msg"] = message
        if item:
            sanitized.append(item)
    return sanitized or [{"msg": "Invalid redaction preview request"}]


def _validate_context(context: AuthorizedRedactionContext) -> None:
    if not isinstance(context.tenant_id, str) or not context.tenant_id.strip():
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Tenant is required")
    if not isinstance(context.subject_id, str) or not context.subject_id.strip():
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Not authenticated")


__all__ = [
    "AuthorizedRedactionContext",
    "RedactionPreviewRequest",
    "build_redaction_router",
]

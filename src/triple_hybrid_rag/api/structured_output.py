"""Tenant-authorized, budgeted generation with a provider-enforced JSON schema."""

from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator

from triple_hybrid_rag.agents.budgeted_provider import BudgetedProviderError
from triple_hybrid_rag.api.redaction import _RedactionValidationRoute

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AuthorizedStructuredOutputContext:
    tenant_id: str
    subject_id: str
    provider_factory: Callable[[], object]
    timeout_seconds: float = 120
    max_output_tokens: int = 1024


AuthorizeStructuredOutputRequest = Callable[
    [Request],
    AuthorizedStructuredOutputContext | Awaitable[AuthorizedStructuredOutputContext],
]


class StructuredOutputRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    prompt: str = Field(min_length=1, max_length=16000)
    json_schema: dict[str, Any]
    max_output_tokens: int = Field(default=512, ge=1, le=2048, strict=True)

    @field_validator("json_schema")
    @classmethod
    def _validate_schema(cls, value: dict[str, Any]) -> dict[str, Any]:
        from triple_hybrid_rag.core.structured_output import validate_json_schema

        try:
            return validate_json_schema(value)
        except ImportError:
            raise HTTPException(
                503,
                detail={
                    "reason": "structured_output_dependency_unavailable",
                    "required_extra": "structured",
                },
            ) from None


def build_structured_output_router(
    authorize_request: AuthorizeStructuredOutputRequest,
) -> APIRouter:
    router = APIRouter(
        prefix="/v1/providers",
        tags=["providers"],
        route_class=_RedactionValidationRoute,
    )

    @router.post("/structured-output")
    async def generate(body: StructuredOutputRequest, request: Request) -> dict[str, Any]:
        from triple_hybrid_rag.core.structured_output import validate_json_schema_output

        raw_context = authorize_request(request)
        context = await raw_context if inspect.isawaitable(raw_context) else raw_context
        if not isinstance(context, AuthorizedStructuredOutputContext):
            raise HTTPException(503, detail={"reason": "structured_output_context_unavailable"})
        if not context.subject_id.strip():
            raise HTTPException(401, detail={"reason": "authentication_required"})
        if not context.tenant_id.strip():
            raise HTTPException(403, detail={"reason": "tenant_required"})
        if body.max_output_tokens > context.max_output_tokens:
            raise HTTPException(422, detail={"reason": "configured_output_limit_exceeded"})

        provider: Any = None
        try:
            provider = context.provider_factory()
            generate_with_usage = getattr(provider, "generate_with_usage", None)
            if not callable(generate_with_usage):
                raise HTTPException(503, detail={"reason": "structured_output_unsupported"})
            async with asyncio.timeout(context.timeout_seconds):
                result = await generate_with_usage(
                    body.prompt,
                    tenant_id=context.tenant_id,
                    context=(),
                    max_output_tokens=body.max_output_tokens,
                    json_schema=body.json_schema,
                )
            try:
                output = validate_json_schema_output(result.text, body.json_schema)
            except (ValueError, TypeError, AttributeError):
                raise HTTPException(502, detail={"reason": "structured_output_invalid"}) from None
            return {
                "tenant_id": context.tenant_id,
                "provider": result.usage.provider,
                "model": result.usage.model,
                "output": output,
                "validation": {"schema_valid": True, "output_valid": True},
            }
        except HTTPException:
            raise
        except BudgetedProviderError as exc:
            code = exc.code
            status_code = 429 if code == "budget_exceeded" else 503
            raise HTTPException(status_code, detail={"reason": code}) from None
        except TimeoutError:
            raise HTTPException(504, detail={"reason": "structured_output_timeout"}) from None
        except Exception:
            raise HTTPException(503, detail={"reason": "structured_output_unavailable"}) from None
        finally:
            if provider is not None:
                close = getattr(provider, "aclose", None) or getattr(provider, "close", None)
                if callable(close):
                    try:
                        result = close()
                        if inspect.isawaitable(result):
                            await result
                    except Exception as exc:
                        logger.warning("Structured provider cleanup failed: %s", type(exc).__name__)

    return router


__all__ = [
    "AuthorizedStructuredOutputContext",
    "StructuredOutputRequest",
    "build_structured_output_router",
]

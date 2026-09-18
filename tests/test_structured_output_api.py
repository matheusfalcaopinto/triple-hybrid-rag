"""The public schema-generation API preserves authorized scope and observed usage."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI, HTTPException, Request
from httpx import ASGITransport, AsyncClient

from triple_hybrid_rag.agents.budgeted_provider import (
    BudgetedProviderError,
    LLMGenerationResult,
    LLMGenerationUsage,
)
from triple_hybrid_rag.api.structured_output import (
    AuthorizedStructuredOutputContext,
    build_structured_output_router,
)

_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}


class _Provider:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.closed = False
        self.text = '{"answer":"synthetic answer"}'
        self.error: Exception | None = None
        self.delay = 0.0

    async def generate_with_usage(self, prompt: str, **kwargs: Any) -> LLMGenerationResult:
        self.calls.append({"prompt": prompt, **kwargs})
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return LLMGenerationResult(
            text=self.text,
            usage=LLMGenerationUsage(10, 5, 15, "synthetic-model", "fake"),
        )

    async def close(self) -> None:
        self.closed = True


@pytest.fixture
def provider() -> _Provider:
    return _Provider()


@pytest.fixture
async def client(provider: _Provider) -> AsyncIterator[AsyncClient]:
    app = FastAPI()

    async def authorize(request: Request) -> AuthorizedStructuredOutputContext:
        if request.headers.get("X-Tenant-ID", "tenant-a") != "tenant-a":
            raise HTTPException(403, detail="Not a member")
        if request.headers.get("X-Test-Unauthenticated"):
            raise HTTPException(401, detail="Not authenticated")
        return AuthorizedStructuredOutputContext(
            tenant_id="tenant-a",
            subject_id="subject-a",
            provider_factory=lambda: provider,
            timeout_seconds=0.05,
            max_output_tokens=1024,
        )

    app.include_router(build_structured_output_router(authorize))
    async with AsyncClient(transport=ASGITransport(app), base_url="http://test") as value:
        yield value


def _body(**overrides: Any) -> dict[str, Any]:
    return {"prompt": "Return the answer", "json_schema": _SCHEMA, **overrides}


async def test_generation_passes_authorized_tenant_schema_and_limit(
    client: AsyncClient, provider: _Provider
) -> None:
    response = await client.post("/v1/providers/structured-output", json=_body())
    assert response.status_code == 200, response.text
    assert response.json() == {
        "tenant_id": "tenant-a",
        "provider": "fake",
        "model": "synthetic-model",
        "output": {"answer": "synthetic answer"},
        "validation": {"schema_valid": True, "output_valid": True},
    }
    assert provider.calls == [
        {
            "prompt": "Return the answer",
            "tenant_id": "tenant-a",
            "json_schema": _SCHEMA,
            "max_output_tokens": 512,
            "context": (),
        }
    ]
    assert provider.closed


@pytest.mark.parametrize(
    "overrides",
    [
        {"prompt": " "},
        {"json_schema": {"type": "invalid"}},
        {"json_schema": {"$ref": "https://private.example/schema"}},
        {"max_output_tokens": True},
        {"max_output_tokens": 2049},
        {"tenant_id": "tenant-b"},
        {"base_url": "http://private.example"},
    ],
)
async def test_invalid_request_never_calls_provider(
    client: AsyncClient, provider: _Provider, overrides: dict[str, Any]
) -> None:
    response = await client.post("/v1/providers/structured-output", json=_body(**overrides))
    assert response.status_code == 422
    assert not provider.calls
    assert "private.example" not in response.text


@pytest.mark.parametrize(
    ("headers", "expected"),
    [({"X-Tenant-ID": "tenant-b"}, 403), ({"X-Test-Unauthenticated": "1"}, 401)],
)
async def test_authentication_and_membership_precede_generation(
    client: AsyncClient, provider: _Provider, headers: dict[str, str], expected: int
) -> None:
    response = await client.post("/v1/providers/structured-output", json=_body(), headers=headers)
    assert response.status_code == expected
    assert not provider.calls


async def test_configured_token_ceiling_precedes_provider(
    client: AsyncClient, provider: _Provider
) -> None:
    response = await client.post(
        "/v1/providers/structured-output", json=_body(max_output_tokens=1025)
    )
    assert response.status_code == 422
    assert not provider.calls


async def test_missing_optional_validator_is_actionable_without_provider_call(
    client: AsyncClient, provider: _Provider, monkeypatch: pytest.MonkeyPatch
) -> None:
    from triple_hybrid_rag.core import structured_output

    def unavailable(_schema: Any) -> dict[str, Any]:
        raise ImportError("private-installation-path")

    monkeypatch.setattr(structured_output, "validate_json_schema", unavailable)
    response = await client.post("/v1/providers/structured-output", json=_body())
    assert response.status_code == 503
    assert response.json()["detail"] == {
        "reason": "structured_output_dependency_unavailable",
        "required_extra": "structured",
    }
    assert not provider.calls
    assert "private-installation-path" not in response.text


@pytest.mark.parametrize("text", ['{"answer":123}', '{"answer":"ok","extra":1}', "invalid"])
async def test_invalid_provider_output_is_explicit_and_sanitized(
    client: AsyncClient, provider: _Provider, text: str
) -> None:
    provider.text = text
    response = await client.post("/v1/providers/structured-output", json=_body())
    assert response.status_code == 502
    assert response.json()["detail"]["reason"] == "structured_output_invalid"
    assert provider.closed


@pytest.mark.parametrize(
    ("error", "status_code", "reason"),
    [
        (RuntimeError("secret-value"), 503, "structured_output_unavailable"),
        (BudgetedProviderError("budget_exceeded", "secret-value"), 429, "budget_exceeded"),
        (
            HTTPException(503, detail={"reason": "profile_readiness_not_fresh"}),
            503,
            "profile_readiness_not_fresh",
        ),
    ],
)
async def test_provider_and_budget_errors_fail_closed(
    client: AsyncClient, provider: _Provider, error: Exception, status_code: int, reason: str
) -> None:
    provider.error = error
    response = await client.post("/v1/providers/structured-output", json=_body())
    assert response.status_code == status_code
    assert response.json()["detail"]["reason"] == reason
    assert "secret-value" not in response.text
    assert provider.closed


async def test_generation_timeout_closes_provider(client: AsyncClient, provider: _Provider) -> None:
    provider.delay = 0.15
    response = await client.post("/v1/providers/structured-output", json=_body())
    assert response.status_code == 504
    assert provider.closed


async def test_cleanup_failure_does_not_mask_safe_generation_error(
    client: AsyncClient, provider: _Provider, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fail_close() -> None:
        raise RuntimeError("cleanup-secret")

    monkeypatch.setattr(provider, "close", fail_close)
    provider.text = "invalid"
    response = await client.post("/v1/providers/structured-output", json=_body())
    assert response.status_code == 502
    assert "cleanup-secret" not in response.text


def test_dashboard_mounts_structured_output_route() -> None:
    from dashboard.backend import main

    assert Path(main.__file__).resolve() == (
        Path(__file__).resolve().parents[1] / "dashboard/backend/main.py"
    )
    assert "/v1/providers/structured-output" in main.app.openapi()["paths"]

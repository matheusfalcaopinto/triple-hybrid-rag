"""Dashboard budget-aware provider runtime tests."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any, Protocol, cast

import httpx
import pytest
from fastapi import HTTPException

import triple_hybrid_rag.providers as providers
from dashboard.backend.budget_runtime import _budget_pricing, build_authorized_llm_factory
from triple_hybrid_rag.agents.budgeted_provider import BudgetedProviderError
from triple_hybrid_rag.agents.session_budget import BudgetSessionBinding
from triple_hybrid_rag.config import BudgetModelPricingConfig, RAGConfig


class _LazyProviderLike(Protocol):
    supports_budget_invocations: bool
    __supports_budget_invocations__: bool

    async def generate(
        self,
        prompt: str,
        *,
        tenant_id: str | None = None,
        context: Sequence[str] = (),
        max_output_tokens: int | None = None,
        **kwargs: Any,
    ) -> str: ...

    async def generate_with_usage(
        self,
        prompt: str,
        *,
        tenant_id: str | None = None,
        context: Sequence[str] = (),
        max_output_tokens: int | None = None,
        **kwargs: Any,
    ) -> Any: ...

    async def close(self) -> None: ...


def _rag_config(**values: Any) -> RAGConfig:
    values.setdefault("rag_config_toml_path", "")
    return cast(RAGConfig, cast(Any, RAGConfig)(_env_file=None, **values))


def _lazy_provider(factory: object, **kwargs: Any) -> _LazyProviderLike:
    if not callable(factory):
        raise TypeError("factory must be callable")
    return cast(_LazyProviderLike, factory(**kwargs))


class _ProfileConn:
    def __init__(self, rows: list[dict[str, Any]] | None = None, *, fail: bool = False) -> None:
        self.rows = rows or []
        self.fail = fail
        self.fetchrow_calls = 0

    async def fetchrow(self, _query: str, *args: Any) -> dict[str, Any] | None:
        self.fetchrow_calls += 1
        if self.fail:
            raise RuntimeError("injected profile lookup failure")
        tenant_id = str(args[0])
        for row in self.rows:
            if (
                row.get("tenant_id") == tenant_id
                and row.get("is_active") is True
                and row.get("deleted_at") is None
                and row.get("provider_kind") == "llm"
            ):
                return row
        return None


class _ProfilePool:
    def __init__(self, conn: _ProfileConn) -> None:
        self.conn = conn

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[_ProfileConn]:
        yield self.conn


class _Tx:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class _BudgetProfileConn(_ProfileConn):
    def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
        super().__init__(rows)
        self.budget_rows: dict[tuple[str, str, str], dict[str, Any]] = {}

    def transaction(self) -> _Tx:
        return _Tx()

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        if "rag_llm_provider_profiles" in query:
            return await super().fetchrow(query, *args)
        tenant_id, session_id, subject_id = str(args[0]), str(args[1]), str(args[2])
        row = self.budget_rows.get((tenant_id, session_id, subject_id))
        if row is None:
            return None
        return {
            "metadata": row.get("metadata", {}),
            "tenant_id": tenant_id,
            "session_id": session_id,
            "subject_id": subject_id,
        }

    async def execute(self, query: str, *args: Any) -> str:
        if "set_config" in query:
            return "SELECT 1"
        if "UPDATE rag_session_state" in query:
            tenant_id, session_id, subject_id, metadata_json = (
                str(args[0]),
                str(args[1]),
                str(args[2]),
                str(args[3]),
            )
            self.budget_rows[(tenant_id, session_id, subject_id)]["metadata"] = json.loads(
                metadata_json
            )
            return "UPDATE 1"
        if "INSERT INTO rag_audit_events" in query:
            return "INSERT 0 1"
        raise AssertionError(f"unexpected SQL: {query}")


class _StrictGenerateProvider:
    def __init__(self) -> None:
        self.calls = 0

    async def generate(self, prompt: str, *, tenant_id: str, context: tuple[str, ...] = ()) -> str:
        self.calls += 1
        return f"strict:{prompt}:{tenant_id}:{len(context)}"


def _profile_row(**overrides: Any) -> dict[str, Any]:
    now = datetime.now(UTC)
    row: dict[str, Any] = {
        "id": "00000000-0000-0000-0000-000000000101",
        "tenant_id": "tenant-a",
        "provider_type": "openai_compatible",
        "provider_name": "runtime-profile",
        "provider_kind": "llm",
        "base_url": "https://llm.example.test/v1",
        "model": "profile-model",
        "config": {},
        "has_api_key": False,
        "api_key": None,
        "secret_ciphertext": None,
        "is_active": True,
        "readiness_status": "ready",
        "readiness_checked_at": now,
        "readiness_payload": {"ready": True, "details": {"contract_probe": {"ready": True}}},
        "created_at": now,
        "updated_at": now,
        "deleted_at": None,
    }
    row.update(overrides)
    return row


class _SimpleProvider:
    def __init__(self, *, text: str = "answer") -> None:
        self.text = text
        self.calls: list[dict[str, Any]] = []
        self.closed = False
        self.model = "profile-model"
        self.base_url = "https://llm.example.test/v1"

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        self.calls.append({"prompt": prompt, **kwargs})
        return self.text

    async def close(self) -> None:
        self.closed = True


class _StrictUsageProvider:
    def __init__(self) -> None:
        self.model = "strict-model"
        self.base_url = "https://llm.example.test/v1"
        self.calls: list[dict[str, Any]] = []

    async def generate_with_usage(
        self,
        prompt: str,
        *,
        tenant_id: str,
        context: tuple[str, ...] = (),
        max_output_tokens: int,
    ) -> object:
        self.calls.append(
            {
                "prompt": prompt,
                "tenant_id": tenant_id,
                "context": context,
                "max_output_tokens": max_output_tokens,
            }
        )
        return {"text": "ok"}


@pytest.mark.asyncio
async def test_authorized_factory_lazily_uses_active_llm_profile_model_and_tenant() -> None:
    config = _rag_config(rag_llm_provider="ollama", rag_ollama_model="base-model")
    pool = _ProfilePool(_ProfileConn([_profile_row()]))
    created: list[dict[str, Any]] = []
    provider = _SimpleProvider()

    def provider_factory(**kwargs: Any) -> object:
        created.append(kwargs)
        return provider

    factory = build_authorized_llm_factory(
        config=config,
        tenant_id="tenant-a",
        pool=pool,
        subject_id="alice",
        provider_factory=provider_factory,
    )
    lazy = _lazy_provider(
        factory, config=_rag_config(rag_ollama_model="wrong"), tenant_id="tenant-a"
    )

    answer = await lazy.generate("hello", tenant_id="tenant-a", context=("ctx",))

    assert answer == "answer"
    assert created[0]["model"] == "profile-model"
    assert created[0]["tenant_id"] == "tenant-a"
    assert created[0]["config"] is config
    assert provider.calls[0]["tenant_id"] == "tenant-a"
    assert "max_output_tokens" not in provider.calls[0]


@pytest.mark.asyncio
async def test_authorized_factory_ignores_active_embedding_profile_and_uses_default_config() -> (
    None
):
    config = _rag_config(rag_llm_provider="ollama", rag_ollama_model="base-model")
    pool = _ProfilePool(_ProfileConn([_profile_row(provider_kind="embedding", model="embed")]))
    created: list[dict[str, Any]] = []
    provider = _SimpleProvider()

    def provider_factory(**kwargs: Any) -> object:
        created.append(kwargs)
        return provider

    factory = build_authorized_llm_factory(
        config=config,
        tenant_id="tenant-a",
        pool=pool,
        subject_id="alice",
        provider_factory=provider_factory,
    )
    lazy = _lazy_provider(factory, tenant_id="tenant-a")

    await lazy.generate("hello")

    assert created == [{"config": config, "tenant_id": "tenant-a"}]


@pytest.mark.asyncio
async def test_budget_off_preserves_injected_fake_factory() -> None:
    config = _rag_config(rag_budget_enforcer_enabled=False)
    provider = _SimpleProvider(text="fake-answer")

    def provider_factory(**_kwargs: Any) -> object:
        return provider

    factory = build_authorized_llm_factory(
        config=config,
        tenant_id="tenant-a",
        pool=None,
        subject_id="alice",
        provider_factory=provider_factory,
    )

    assert await _lazy_provider(factory, tenant_id="tenant-a").generate("hello") == "fake-answer"


@pytest.mark.asyncio
async def test_budget_enabled_requires_binding_before_provider_creation() -> None:
    config = _rag_config(rag_budget_enforcer_enabled=True)
    created = False

    def provider_factory(**_kwargs: Any) -> object:
        nonlocal created
        created = True
        return _SimpleProvider()

    conn = _ProfileConn([_profile_row()])
    factory = build_authorized_llm_factory(
        config,
        "tenant-a",
        "alice",
        _ProfilePool(conn),
        None,
        provider_factory,
    )

    with pytest.raises(HTTPException) as exc_info:
        await _lazy_provider(factory, tenant_id="tenant-a").generate("hello")

    assert exc_info.value.status_code == 503
    assert exc_info.value.detail == {"reason": "budget_binding_required"}
    assert created is False
    assert conn.fetchrow_calls == 0


@pytest.mark.asyncio
async def test_authorized_factory_fails_closed_on_profile_lookup_error() -> None:
    config = _rag_config(rag_budget_enforcer_enabled=False)
    called = False

    def provider_factory(**_kwargs: Any) -> object:
        nonlocal called
        called = True
        return _SimpleProvider()

    factory = build_authorized_llm_factory(
        config=config,
        tenant_id="tenant-a",
        pool=_ProfilePool(_ProfileConn(fail=True)),
        subject_id="alice",
        provider_factory=provider_factory,
    )

    with pytest.raises(HTTPException) as exc_info:
        await _lazy_provider(factory, tenant_id="tenant-a").generate("hello")

    assert exc_info.value.status_code == 503
    assert exc_info.value.detail == {"reason": "provider_profiles_unavailable"}
    assert called is False


@pytest.mark.asyncio
async def test_authorized_factory_rejects_cross_tenant_creation_and_generation() -> None:
    config = _rag_config()
    factory = build_authorized_llm_factory(
        config=config,
        tenant_id="tenant-a",
        pool=None,
        subject_id="alice",
        provider_factory=lambda **_kwargs: _SimpleProvider(),
    )

    with pytest.raises(ValueError, match="tenant"):
        factory(tenant_id="tenant-b")

    lazy = _lazy_provider(factory, tenant_id="tenant-a")
    with pytest.raises(ValueError, match="tenant"):
        await lazy.generate("hello", tenant_id="tenant-b")


@pytest.mark.asyncio
async def test_authorized_lazy_provider_delegates_close_after_resolution() -> None:
    config = _rag_config()
    provider = _SimpleProvider()
    factory = build_authorized_llm_factory(
        config=config,
        tenant_id="tenant-a",
        pool=None,
        subject_id="alice",
        provider_factory=lambda **_kwargs: provider,
    )
    lazy = _lazy_provider(factory, tenant_id="tenant-a")

    await lazy.generate("hello")
    await lazy.close()

    assert provider.closed is True


@pytest.mark.asyncio
async def test_budget_wrapper_failure_closes_original_provider() -> None:
    config = _rag_config(rag_budget_enforcer_enabled=True)
    provider = _SimpleProvider()
    binding = BudgetSessionBinding(
        budget_session_id="budget-a",
        tenant_id="tenant-a",
        subject_id="alice",
        expires_at=None,
        metadata={},
    )
    factory = build_authorized_llm_factory(
        config=config,
        tenant_id="tenant-a",
        pool=_ProfilePool(_ProfileConn()),
        subject_id="alice",
        budget_binding=binding,
        provider_factory=lambda **_kwargs: provider,
    )

    with pytest.raises(BudgetedProviderError) as exc_info:
        await _lazy_provider(factory, tenant_id="tenant-a").generate("hello")

    assert exc_info.value.code == "usage_unavailable"
    assert provider.closed is True


@pytest.mark.asyncio
async def test_budget_off_does_not_pass_output_limit_to_strict_generate_signature() -> None:
    config = _rag_config(rag_budget_enforcer_enabled=False)
    provider = _StrictGenerateProvider()
    factory = build_authorized_llm_factory(
        config=config,
        tenant_id="tenant-a",
        pool=None,
        subject_id="alice",
        provider_factory=lambda **_kwargs: provider,
    )

    assert (
        await _lazy_provider(factory, tenant_id="tenant-a").generate("hello")
        == "strict:hello:tenant-a:0"
    )
    assert provider.calls == 1


@pytest.mark.asyncio
async def test_budget_off_actual_ollama_adapter_legacy_generate_omits_output_limit() -> None:
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={"model": "llama-local", "message": {"role": "assistant", "content": "ok"}},
        )

    transport = httpx.MockTransport(handler)
    config = _rag_config(rag_budget_enforcer_enabled=False)
    pool = _ProfilePool(
        _ProfileConn(
            [
                _profile_row(
                    provider_type="ollama",
                    provider_name="ollama",
                    base_url="http://127.0.0.1:11435/v1",
                    model="llama-local",
                )
            ]
        )
    )

    def provider_factory(**kwargs: Any) -> object:
        return providers.create_llm_provider_for_profile(
            **kwargs,
            http_client_factory=lambda **client_kwargs: httpx.AsyncClient(
                transport=transport, **client_kwargs
            ),
        )

    factory = build_authorized_llm_factory(
        config=config,
        tenant_id="tenant-a",
        pool=pool,
        subject_id="alice",
        provider_factory=provider_factory,
    )

    assert await _lazy_provider(factory, tenant_id="tenant-a").generate("hello") == "ok"
    assert requests[0]["model"] == "llama-local"
    assert "options" not in requests[0]


@pytest.mark.asyncio
async def test_lazy_provider_exposes_budget_invocation_markers() -> None:
    config = _rag_config()
    factory = build_authorized_llm_factory(
        config=config,
        tenant_id="tenant-a",
        pool=None,
        subject_id="alice",
        provider_factory=lambda **_kwargs: _SimpleProvider(),
    )

    lazy = _lazy_provider(factory, tenant_id="tenant-a")

    assert lazy.supports_budget_invocations is True
    assert lazy.__supports_budget_invocations__ is True


@pytest.mark.asyncio
async def test_requested_output_tokens_cannot_exceed_configured_budget_ceiling() -> None:
    config = _rag_config(
        rag_budget_enforcer_enabled=False,
        rag_budget_llm_max_output_tokens=4,
    )
    provider = _SimpleProvider()
    created = False

    def provider_factory(**_kwargs: Any) -> object:
        nonlocal created
        created = True
        return provider

    factory = build_authorized_llm_factory(
        config=config,
        tenant_id="tenant-a",
        pool=None,
        subject_id="alice",
        provider_factory=provider_factory,
    )

    with pytest.raises(ValueError, match="exceeds configured budget ceiling"):
        await _lazy_provider(factory, tenant_id="tenant-a").generate("hello", max_output_tokens=5)

    assert created is False
    assert provider.calls == []


@pytest.mark.asyncio
async def test_budget_on_actual_ollama_adapter_uses_usage_path_and_zero_cost_localhost() -> None:
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "model": "llama-local",
                "message": {"role": "assistant", "content": "bounded"},
                "prompt_eval_count": 5,
                "eval_count": 2,
            },
        )

    transport = httpx.MockTransport(handler)
    config = _rag_config(
        rag_budget_enforcer_enabled=True,
        rag_budget_max_tokens_per_session=100,
        rag_budget_max_cost_per_session=0.0,
    )
    conn = _BudgetProfileConn()
    conn.budget_rows[("tenant-a", "budget-a", "alice")] = {"metadata": {}}
    binding = BudgetSessionBinding(
        budget_session_id="budget-a",
        tenant_id="tenant-a",
        subject_id="alice",
        expires_at=None,
        metadata={},
    )

    def provider_factory(**_kwargs: Any) -> object:
        return providers.create_llm_provider(
            provider_name="ollama",
            config=_rag_config(
                rag_ollama_base_url="http://127.0.0.1:11435",
                rag_ollama_model="llama-local",
            ),
            tenant_id="tenant-a",
            metadata={},
        )

    # The factory above returns the real adapter shape. Inject the transport after
    # construction to avoid network while preserving method signatures.
    original_factory = provider_factory

    def transported_factory(**kwargs: Any) -> object:
        provider = original_factory(**kwargs)
        cast(Any, provider)._http_client_factory = lambda **client_kwargs: httpx.AsyncClient(
            transport=transport, **client_kwargs
        )
        return provider

    factory = build_authorized_llm_factory(
        config=config,
        tenant_id="tenant-a",
        pool=_ProfilePool(conn),
        subject_id="alice",
        budget_binding=binding,
        provider_factory=transported_factory,
    )

    assert (
        await _lazy_provider(factory, tenant_id="tenant-a").generate("hello", max_output_tokens=8)
        == "bounded"
    )
    assert requests[0]["options"] == {"num_predict": 8}
    metadata = conn.budget_rows[("tenant-a", "budget-a", "alice")]["metadata"]
    assert metadata["agent_budget"]["used_cost"] == 0.0


@pytest.mark.asyncio
async def test_authorized_lazy_provider_checks_generation_tenant_before_lookup() -> None:
    config = _rag_config()
    conn = _ProfileConn([_profile_row()])
    factory = build_authorized_llm_factory(
        config=config,
        tenant_id="tenant-a",
        pool=_ProfilePool(conn),
        subject_id="alice",
        provider_factory=lambda **_kwargs: _SimpleProvider(),
    )

    with pytest.raises(ValueError, match="tenant"):
        await _lazy_provider(factory, tenant_id="tenant-a").generate("hello", tenant_id="tenant-b")

    assert conn.fetchrow_calls == 0


@pytest.mark.asyncio
async def test_authorized_lazy_provider_serializes_concurrent_first_resolution() -> None:
    config = _rag_config()
    provider = _SimpleProvider()
    conn = _ProfileConn()
    created = 0

    def provider_factory(**_kwargs: Any) -> object:
        nonlocal created
        created += 1
        return provider

    factory = build_authorized_llm_factory(
        config=config,
        tenant_id="tenant-a",
        pool=_ProfilePool(conn),
        subject_id="alice",
        provider_factory=provider_factory,
    )
    lazy = _lazy_provider(factory, tenant_id="tenant-a")

    await asyncio.gather(lazy.generate("one"), lazy.generate("two"))

    assert created == 1
    assert conn.fetchrow_calls == 1
    assert len(provider.calls) == 2


@pytest.mark.asyncio
async def test_budget_off_generate_with_usage_strips_invocation_id_for_real_signatures() -> None:
    config = _rag_config(rag_budget_enforcer_enabled=False)
    provider = _StrictUsageProvider()
    factory = build_authorized_llm_factory(
        config=config,
        tenant_id="tenant-a",
        pool=None,
        subject_id="alice",
        provider_factory=lambda **_kwargs: provider,
    )

    result = await _lazy_provider(factory, tenant_id="tenant-a").generate_with_usage(
        "hello", max_output_tokens=4, invocation_id="stable-call"
    )

    assert result == {"text": "ok"}
    assert provider.calls == [
        {
            "prompt": "hello",
            "tenant_id": "tenant-a",
            "context": (),
            "max_output_tokens": 4,
        }
    ]


def test_budget_pricing_accepts_config_model_values() -> None:
    config = _rag_config(
        rag_budget_model_pricing={
            "paid-model": BudgetModelPricingConfig(prompt_per_1k=0.12, completion_per_1k=0.34)
        },
    )

    pricing = _budget_pricing(config)

    assert pricing["paid-model"].prompt_per_1k == 0.12
    assert pricing["paid-model"].completion_per_1k == 0.34

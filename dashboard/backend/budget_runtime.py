"""Dashboard LLM provider factory with lazy profile and budget binding.

The dashboard authorization layer can build this factory without touching models or
provider endpoints. The returned provider resolves the tenant active LLM profile
only when generation is actually requested.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

from fastapi import HTTPException

from dashboard.backend.provider_runtime import resolve_dashboard_llm_factory
from triple_hybrid_rag.agents.budgeted_provider import BudgetedLLMProvider, TokenPricing
from triple_hybrid_rag.agents.session_budget import BudgetSessionBinding
from triple_hybrid_rag.config import RAGConfig

ProviderFactory = Callable[..., object]


def build_authorized_llm_factory(
    config: RAGConfig,
    tenant_id: str,
    subject_id: str,
    pool: Any | None,
    budget_binding: BudgetSessionBinding | None = None,
    provider_factory: ProviderFactory | None = None,
) -> ProviderFactory:
    """Return a sync factory that creates lazy tenant-authorized LLM providers."""

    if not str(tenant_id or "").strip():
        raise ValueError("tenant_id is required")
    if not str(subject_id or "").strip():
        raise ValueError("subject_id is required")

    def factory(**kwargs: Any) -> object:
        requested_tenant = str(kwargs.pop("tenant_id", tenant_id) or tenant_id)
        if requested_tenant != tenant_id:
            raise ValueError("provider factory tenant does not match authorized tenant")
        kwargs.pop("config", None)
        return LazyAuthorizedLLMProvider(
            config=config,
            tenant_id=tenant_id,
            subject_id=subject_id,
            pool=pool,
            budget_binding=budget_binding,
            provider_factory=provider_factory,
        )

    return factory


class LazyAuthorizedLLMProvider:
    """Resolve active profile and optional budget wrapper at first generation."""

    def __init__(
        self,
        *,
        config: RAGConfig,
        tenant_id: str,
        subject_id: str,
        pool: Any | None,
        budget_binding: BudgetSessionBinding | None,
        provider_factory: ProviderFactory | None,
    ) -> None:
        self.config = config
        self.tenant_id = tenant_id
        self.subject_id = subject_id
        self.pool = pool
        self.budget_binding = budget_binding
        self.provider_factory = provider_factory
        self._provider: object | None = None
        self._provider_is_budgeted = False
        self.supports_budget_invocations = True
        self.__supports_budget_invocations__ = True
        self._init_lock = asyncio.Lock()
        self._closed = False

    async def generate(
        self,
        prompt: str,
        *,
        tenant_id: str | None = None,
        context: Sequence[str] = (),
        max_output_tokens: int | None = None,
        **kwargs: Any,
    ) -> str:
        effective_tenant = tenant_id or self.tenant_id
        if effective_tenant != self.tenant_id:
            raise ValueError("provider tenant does not match authorized tenant")
        requested_output_tokens = (
            _max_output_tokens(self.config, max_output_tokens)
            if max_output_tokens is not None
            else None
        )
        provider = await self._get_provider()
        generate = getattr(provider, "generate", None)
        if not callable(generate):
            raise RuntimeError("dependency_unavailable: authorized LLM provider cannot generate")
        call_kwargs = dict(kwargs)
        if not self._provider_is_budgeted:
            call_kwargs.pop("invocation_id", None)
        call_kwargs.update({"tenant_id": self.tenant_id, "context": context})
        if self._provider_is_budgeted or requested_output_tokens is not None:
            call_kwargs["max_output_tokens"] = requested_output_tokens or _max_output_tokens(
                self.config, None
            )
        response = generate(prompt, **call_kwargs)
        if inspect.isawaitable(response):
            response = await response
        if not isinstance(response, str) or not response.strip():
            raise ValueError("authorized LLM provider returned an empty or invalid response")
        return response

    async def generate_with_usage(
        self,
        prompt: str,
        *,
        tenant_id: str | None = None,
        context: Sequence[str] = (),
        max_output_tokens: int | None = None,
        **kwargs: Any,
    ) -> Any:
        effective_tenant = tenant_id or self.tenant_id
        if effective_tenant != self.tenant_id:
            raise ValueError("provider tenant does not match authorized tenant")
        requested_output_tokens = _max_output_tokens(self.config, max_output_tokens)
        provider = await self._get_provider()
        generate_with_usage = getattr(provider, "generate_with_usage", None)
        if not callable(generate_with_usage):
            raise RuntimeError(
                "dependency_unavailable: authorized LLM provider cannot report usage"
            )
        call_kwargs = dict(kwargs)
        if not self._provider_is_budgeted:
            call_kwargs.pop("invocation_id", None)
        call_kwargs.update(
            {
                "tenant_id": self.tenant_id,
                "context": context,
                "max_output_tokens": requested_output_tokens,
            }
        )
        response = generate_with_usage(prompt, **call_kwargs)
        if inspect.isawaitable(response):
            response = await response
        return response

    async def _get_provider(self) -> object:
        if self._closed:
            raise RuntimeError("authorized LLM provider is closed")
        if self._provider is not None:
            return self._provider
        async with self._init_lock:
            if self._closed:
                raise RuntimeError("authorized LLM provider is closed")
            if self._provider is not None:
                return self._provider
            if bool(getattr(self.config, "rag_budget_enforcer_enabled", False)):
                self._require_budget_binding()
            resolved_factory = await resolve_dashboard_llm_factory(
                config=self.config,
                tenant_id=self.tenant_id,
                pool=self.pool,
                provider_factory=self.provider_factory,
                default_provider_factory=self.provider_factory,
            )
            provider = resolved_factory(config=self.config, tenant_id=self.tenant_id)
            if bool(getattr(self.config, "rag_budget_enforcer_enabled", False)):
                try:
                    provider = self._budgeted_provider(provider)
                    self._provider_is_budgeted = True
                except Exception:
                    await _close_provider(provider)
                    raise
            self._provider = provider
            return provider

    def _require_budget_binding(self) -> BudgetSessionBinding:
        binding = self.budget_binding
        if binding is None:
            raise HTTPException(
                status_code=503,
                detail={"reason": "budget_binding_required"},
            )
        if binding.tenant_id != self.tenant_id or binding.subject_id != self.subject_id:
            raise HTTPException(
                status_code=403,
                detail={"reason": "budget_binding_scope_mismatch"},
            )
        return binding

    def _budgeted_provider(self, provider: object) -> BudgetedLLMProvider:
        binding = self._require_budget_binding()
        if self.pool is None or not hasattr(self.pool, "acquire"):
            raise HTTPException(
                status_code=503,
                detail={"reason": "budget_store_unavailable"},
            )
        return BudgetedLLMProvider(
            cast(Any, provider),
            binding.service(self.pool, self.config),
            self.config,
            tenant_id=self.tenant_id,
            subject_id=self.subject_id,
            budget_session_id=binding.budget_session_id,
            pricing=_budget_pricing(self.config),
        )

    async def close(self) -> None:
        self._closed = True
        if self._provider is not None:
            await _close_provider(self._provider)
            self._provider = None

    async def aclose(self) -> None:
        await self.close()


def _max_output_tokens(config: RAGConfig, requested: int | None) -> int:
    ceiling = getattr(config, "rag_budget_llm_max_output_tokens", 1024)
    if type(ceiling) is not int or ceiling <= 0:
        raise ValueError("rag_budget_llm_max_output_tokens must be a positive integer")
    if requested is None:
        return ceiling
    if type(requested) is not int or requested <= 0:
        raise ValueError("max_output_tokens must be a positive integer")
    if requested > ceiling:
        raise ValueError("max_output_tokens exceeds configured budget ceiling")
    return requested


def _budget_pricing(config: RAGConfig) -> dict[str, TokenPricing]:
    raw = getattr(config, "rag_budget_model_pricing", {}) or {}
    if not isinstance(raw, Mapping):
        return {}
    pricing: dict[str, TokenPricing] = {}
    for model, value in raw.items():
        if isinstance(value, TokenPricing):
            pricing[str(model)] = value
            continue
        if hasattr(value, "model_dump"):
            value = value.model_dump()
        if not isinstance(value, Mapping):
            continue
        pricing[str(model)] = TokenPricing(
            prompt_per_1k=float(value.get("prompt_per_1k", 0.0) or 0.0),
            completion_per_1k=float(value.get("completion_per_1k", 0.0) or 0.0),
        )
    return pricing


async def _close_provider(provider: object) -> None:
    close = getattr(provider, "close", None)
    if callable(close):
        result = close()
        if inspect.isawaitable(result):
            await result
        return
    aclose = getattr(provider, "aclose", None)
    if callable(aclose):
        result = aclose()
        if inspect.isawaitable(result):
            await result


__all__ = ["LazyAuthorizedLLMProvider", "build_authorized_llm_factory"]

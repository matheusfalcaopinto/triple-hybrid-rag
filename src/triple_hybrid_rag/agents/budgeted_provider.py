"""Budget-aware LLM provider wrapper.

The wrapper reserves durable session budget before invoking a provider and only
finalizes the reservation with usage counters observed from the backend.
"""

from __future__ import annotations

import hashlib
import inspect
import ipaddress
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, cast
from urllib.parse import urlsplit
from uuid import uuid4

from triple_hybrid_rag.agents.session_budget import SessionBudgetError, SessionBudgetService
from triple_hybrid_rag.config import RAGConfig


class BudgetedProviderError(RuntimeError):
    """Raised when budgeted provider execution cannot safely proceed."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class LLMGenerationUsage:
    """Observed backend usage for one LLM generation."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    model: str
    provider: str

    def __post_init__(self) -> None:
        _require_nonnegative_int(self.prompt_tokens, "prompt_tokens")
        _require_nonnegative_int(self.completion_tokens, "completion_tokens")
        _require_nonnegative_int(self.total_tokens, "total_tokens")
        if self.prompt_tokens <= 0 or self.total_tokens <= 0:
            raise BudgetedProviderError(
                "invalid_usage", "provider usage must include positive prompt and total tokens"
            )
        if self.prompt_tokens + self.completion_tokens > self.total_tokens:
            raise BudgetedProviderError(
                "invalid_usage",
                "provider total_tokens is lower than prompt_tokens + completion_tokens",
            )
        _require_text(self.model, "model")
        _require_text(self.provider, "provider")

    def to_dict(self) -> dict[str, object]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "model": self.model,
            "provider": self.provider,
        }


@dataclass(frozen=True)
class LLMGenerationResult:
    """Text plus observed usage from a provider call."""

    text: str
    usage: LLMGenerationUsage
    raw_usage: Mapping[str, object] | None = None


@dataclass(frozen=True)
class TokenPricing:
    """Per-token pricing in USD."""

    prompt_per_1k: float
    completion_per_1k: float

    def __post_init__(self) -> None:
        _require_nonnegative_float(self.prompt_per_1k, "prompt_per_1k")
        _require_nonnegative_float(self.completion_per_1k, "completion_per_1k")

    def cost_for(self, *, prompt_tokens: int, completion_tokens: int) -> float:
        _require_nonnegative_int(prompt_tokens, "prompt_tokens")
        _require_nonnegative_int(completion_tokens, "completion_tokens")
        return (prompt_tokens / 1000.0 * self.prompt_per_1k) + (
            completion_tokens / 1000.0 * self.completion_per_1k
        )


class UsageAwareLLMProvider(Protocol):
    model: str
    base_url: str

    async def generate_with_usage(
        self,
        prompt: str,
        *,
        tenant_id: str,
        context: Sequence[str] = (),
        max_output_tokens: int,
        json_schema: Mapping[str, object] | None = None,
    ) -> LLMGenerationResult: ...


class BudgetedLLMProvider:
    """Wrap a usage-aware LLM provider with durable session budget enforcement."""

    def __init__(
        self,
        provider: UsageAwareLLMProvider,
        budget_service: SessionBudgetService,
        config: RAGConfig,
        *,
        tenant_id: str,
        subject_id: str,
        budget_session_id: str,
        provider_name: str | None = None,
        pricing: Mapping[str, TokenPricing] | None = None,
    ) -> None:
        _require_usage_callable(provider)
        self.provider = provider
        self.budget_service = budget_service
        self.config = config
        self.tenant_id = _require_text(tenant_id, "tenant_id")
        self.subject_id = _require_text(subject_id, "subject_id")
        self.budget_session_id = _require_text(budget_session_id, "budget_session_id")
        self.provider_name = provider_name or _provider_name(provider)
        self.pricing = dict(pricing or {})

    async def generate(
        self,
        prompt: str,
        *,
        tenant_id: str | None = None,
        context: Sequence[str] = (),
        max_output_tokens: int = 1024,
        invocation_id: str | None = None,
        json_schema: Mapping[str, object] | None = None,
    ) -> str:
        result = await self.generate_with_usage(
            prompt,
            tenant_id=tenant_id or self.tenant_id,
            context=context,
            max_output_tokens=max_output_tokens,
            invocation_id=invocation_id,
            json_schema=json_schema,
        )
        return result.text

    async def generate_with_usage(
        self,
        prompt: str,
        *,
        tenant_id: str | None = None,
        context: Sequence[str] = (),
        max_output_tokens: int,
        invocation_id: str | None = None,
        json_schema: Mapping[str, object] | None = None,
    ) -> LLMGenerationResult:
        _require_usage_callable(self.provider)
        prompt = _require_text(prompt, "prompt")
        effective_tenant = tenant_id or self.tenant_id
        if effective_tenant != self.tenant_id:
            raise BudgetedProviderError("tenant_mismatch", "provider budget tenant mismatch")
        max_output_tokens = _require_positive_int(max_output_tokens, "max_output_tokens")
        model = _require_text(str(getattr(self.provider, "model", "")), "model")
        schema_binding = _json_schema_binding(json_schema)
        if json_schema is not None and not _supports_json_schema_kwarg(self.provider):
            raise BudgetedProviderError(
                "structured_output_unavailable",
                "provider generate_with_usage must accept json_schema before structured budgeted execution",
            )
        prompt_bound = estimate_prompt_token_upper_bound(prompt, context, json_schema=json_schema)
        reserved_tokens = prompt_bound + max_output_tokens
        max_cost = self._estimate_max_cost(
            model=model,
            prompt_tokens=prompt_bound,
            completion_tokens=max_output_tokens,
        )
        reservation_id = budget_reservation_id(
            invocation_id=_require_text(invocation_id or str(uuid4()), "invocation_id"),
            session_id=self.budget_session_id,
            tenant_id=self.tenant_id,
            subject_id=self.subject_id,
            provider=self.provider_name,
            model=model,
            prompt=prompt,
            context=context,
            max_output_tokens=max_output_tokens,
            endpoint=str(getattr(self.provider, "base_url", "")),
            pricing_binding=self._pricing_binding(model),
            json_schema_binding=schema_binding,
        )
        try:
            reservation = await self.budget_service.reserve(
                session_id=self.budget_session_id,
                tenant_id=self.tenant_id,
                subject_id=self.subject_id,
                reservation_id=reservation_id,
                model=model,
                max_tokens=reserved_tokens,
                max_cost=max_cost,
            )
        except SessionBudgetError as exc:
            raise BudgetedProviderError(exc.code, str(exc)) from exc
        if reservation.status == "finalized":
            replay = _result_from_replay(reservation.replay_result)
            if replay is not None:
                return replay
            raise BudgetedProviderError(
                "reservation_already_finalized",
                "budget reservation is already finalized without a replay artifact",
            )
        if reservation.status == "pending" and not reservation.acquired:
            replay = _result_from_replay(reservation.replay_result)
            if replay is not None:
                actual_cost = self._actual_cost(replay.usage)
                try:
                    await self.budget_service.finalize(
                        session_id=self.budget_session_id,
                        tenant_id=self.tenant_id,
                        subject_id=self.subject_id,
                        reservation_id=reservation.reservation_id,
                        actual_tokens=replay.usage.total_tokens,
                        actual_cost=actual_cost,
                        replay_result=_replay_from_result(replay),
                    )
                except SessionBudgetError as exc:
                    raise BudgetedProviderError(exc.code, str(exc)) from exc
                return replay
            raise BudgetedProviderError(
                "reservation_pending",
                "budget reservation is already pending with unknown provider state",
            )
        provider_kwargs: dict[str, object] = {
            "tenant_id": self.tenant_id,
            "context": context,
            "max_output_tokens": max_output_tokens,
        }
        if json_schema is not None:
            provider_kwargs["json_schema"] = json_schema
        result = cast(
            LLMGenerationResult,
            await cast(Any, self.provider).generate_with_usage(prompt, **provider_kwargs),
        )
        self._validate_observed_usage(result.usage)
        if reservation.status == "disabled":
            return result
        actual_cost = self._actual_cost(result.usage)
        try:
            await self.budget_service.finalize(
                session_id=self.budget_session_id,
                tenant_id=self.tenant_id,
                subject_id=self.subject_id,
                reservation_id=reservation.reservation_id,
                actual_tokens=result.usage.total_tokens,
                actual_cost=actual_cost,
                replay_result=_replay_from_result(result),
            )
        except SessionBudgetError as exc:
            raise BudgetedProviderError(exc.code, str(exc)) from exc
        return result

    def _estimate_max_cost(
        self,
        *,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> float | None:
        if getattr(self.config, "rag_budget_max_cost_per_session", None) is None:
            return None
        if _is_zero_cost_local_ollama(self.provider_name, getattr(self.provider, "base_url", "")):
            return 0.0
        pricing = self.pricing.get(model)
        if pricing is None:
            raise BudgetedProviderError(
                "missing_pricing",
                "explicit model pricing is required when session cost budgets are enabled",
            )
        return pricing.cost_for(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)

    def _actual_cost(self, usage: LLMGenerationUsage) -> float | None:
        if getattr(self.config, "rag_budget_max_cost_per_session", None) is None:
            return None
        if _is_zero_cost_local_ollama(usage.provider, getattr(self.provider, "base_url", "")):
            return 0.0
        pricing = self.pricing.get(usage.model)
        if pricing is None:
            raise BudgetedProviderError(
                "missing_pricing",
                "explicit model pricing is required to finalize cost budget usage",
            )
        return pricing.cost_for(
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
        )

    def _pricing_binding(self, model: str) -> str:
        pricing = self.pricing.get(model)
        if pricing is None:
            return "pricing:none"
        return f"pricing:{pricing.prompt_per_1k:.12g}:{pricing.completion_per_1k:.12g}"

    async def close(self) -> None:
        close = getattr(self.provider, "close", None)
        if callable(close):
            result = close()
            if inspect.isawaitable(result):
                await result
            return
        aclose = getattr(self.provider, "aclose", None)
        if callable(aclose):
            result = aclose()
            if inspect.isawaitable(result):
                await result

    async def aclose(self) -> None:
        await self.close()

    def _validate_observed_usage(self, usage: LLMGenerationUsage) -> None:
        if usage.model != str(getattr(self.provider, "model", "")):
            raise BudgetedProviderError(
                "model_mismatch", "provider usage model changed during call"
            )
        if usage.provider != self.provider_name:
            raise BudgetedProviderError(
                "provider_mismatch", "provider usage source changed during call"
            )


def budget_reservation_id(
    *,
    invocation_id: str,
    session_id: str,
    tenant_id: str,
    subject_id: str,
    provider: str,
    model: str,
    prompt: str,
    context: Sequence[str],
    max_output_tokens: int,
    endpoint: str,
    pricing_binding: str,
    json_schema_binding: str | None = None,
) -> str:
    binding = json.dumps(
        [
            _require_text(invocation_id, "invocation_id"),
            _require_text(session_id, "session_id"),
            _require_text(tenant_id, "tenant_id"),
            _require_text(subject_id, "subject_id"),
            _require_text(provider, "provider"),
            _require_text(model, "model"),
            _require_positive_int(max_output_tokens, "max_output_tokens"),
            prompt,
            list(context),
            endpoint,
            pricing_binding,
            *([] if json_schema_binding is None else [json_schema_binding]),
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(binding.encode("utf-8")).hexdigest()[:40]
    return f"llm:{digest}"


def estimate_prompt_token_upper_bound(
    prompt: str,
    context: Sequence[str],
    *,
    json_schema: Mapping[str, object] | None = None,
) -> int:
    prompt = _require_text(prompt, "prompt")
    content_parts: list[str] = [*context, prompt]
    if json_schema is not None:
        content_parts.append(_canonical_json_schema(json_schema))
    content = "\n\n".join(content_parts)
    message_overhead = 16 + (len(context) + 1) * 8
    if json_schema is not None:
        message_overhead += 16
    return max(1, len(content.encode("utf-8"))) + message_overhead


def estimate_token_upper_bound(
    prompt: str,
    context: Sequence[str],
    max_output_tokens: int,
    *,
    json_schema: Mapping[str, object] | None = None,
) -> int:
    max_output_tokens = _require_positive_int(max_output_tokens, "max_output_tokens")
    return (
        estimate_prompt_token_upper_bound(prompt, context, json_schema=json_schema)
        + max_output_tokens
    )


def _replay_from_result(result: LLMGenerationResult) -> dict[str, object]:
    replay: dict[str, object] = {
        "schema_version": 1,
        "kind": "llm_generation",
        "text": result.text,
        "usage": result.usage.to_dict(),
    }
    if result.raw_usage is not None:
        replay["raw_usage"] = dict(result.raw_usage)
    return replay


def _result_from_replay(replay: Mapping[str, object] | None) -> LLMGenerationResult | None:
    if replay is None:
        return None
    if replay.get("schema_version") != 1 or replay.get("kind") != "llm_generation":
        raise BudgetedProviderError("invalid_replay", "persisted replay artifact is unsupported")
    text = replay.get("text")
    usage_raw = replay.get("usage")
    if not isinstance(text, str) or not isinstance(usage_raw, Mapping):
        raise BudgetedProviderError("invalid_replay", "persisted replay artifact is malformed")
    usage = LLMGenerationUsage(
        prompt_tokens=_require_nonnegative_int(usage_raw.get("prompt_tokens"), "prompt_tokens"),
        completion_tokens=_require_nonnegative_int(
            usage_raw.get("completion_tokens"), "completion_tokens"
        ),
        total_tokens=_require_nonnegative_int(usage_raw.get("total_tokens"), "total_tokens"),
        model=_require_text(str(usage_raw.get("model", "")), "model"),
        provider=_require_text(str(usage_raw.get("provider", "")), "provider"),
    )
    raw_usage = replay.get("raw_usage")
    if raw_usage is not None and not isinstance(raw_usage, Mapping):
        raise BudgetedProviderError("invalid_replay", "persisted replay raw_usage is malformed")
    return LLMGenerationResult(
        text=text, usage=usage, raw_usage=dict(raw_usage) if raw_usage is not None else None
    )


def _json_schema_binding(json_schema: Mapping[str, object] | None) -> str | None:
    if json_schema is None:
        return None
    return (
        "json_schema:"
        + hashlib.sha256(_canonical_json_schema(json_schema).encode("utf-8")).hexdigest()
    )


def _canonical_json_schema(json_schema: Mapping[str, object]) -> str:
    return json.dumps(json_schema, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _supports_json_schema_kwarg(provider: object) -> bool:
    method = getattr(provider, "generate_with_usage", None)
    if not callable(method):
        return False
    try:
        signature = inspect.signature(method)
    except (TypeError, ValueError):
        return False
    return any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD or name == "json_schema"
        for name, parameter in signature.parameters.items()
    )


def _provider_name(provider: UsageAwareLLMProvider) -> str:
    capabilities = getattr(provider, "capabilities", None)
    provider_name = getattr(capabilities, "provider_name", None)
    if isinstance(provider_name, str) and provider_name.strip():
        return provider_name.strip()
    return type(provider).__name__


def _is_zero_cost_local_ollama(provider_name: object, base_url: object) -> bool:
    if not isinstance(provider_name, str) or provider_name.strip().lower() != "ollama":
        return False
    if not isinstance(base_url, str) or not base_url.strip():
        return False
    parsed = urlsplit(base_url)
    host = parsed.hostname
    if host is None:
        return False
    normalized = host.lower()
    if normalized == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def _require_usage_callable(provider: object) -> None:
    method = getattr(provider, "generate_with_usage", None)
    if not callable(method):
        raise BudgetedProviderError(
            "usage_unavailable",
            "provider must expose callable generate_with_usage before budgeted execution",
        )


def _require_text(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise BudgetedProviderError("invalid_input", f"{field_name} must be nonempty text")
    return value.strip()


def _require_nonnegative_int(value: object, field_name: str) -> int:
    if type(value) is not int or value < 0:
        raise BudgetedProviderError("invalid_input", f"{field_name} must be a nonnegative integer")
    return value


def _require_positive_int(value: object, field_name: str) -> int:
    if type(value) is not int or value <= 0:
        raise BudgetedProviderError("invalid_input", f"{field_name} must be a positive integer")
    return value


def _require_nonnegative_float(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BudgetedProviderError("invalid_input", f"{field_name} must be finite and nonnegative")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0:
        raise BudgetedProviderError("invalid_input", f"{field_name} must be finite and nonnegative")
    return numeric


__all__ = [
    "BudgetedLLMProvider",
    "BudgetedProviderError",
    "LLMGenerationResult",
    "LLMGenerationUsage",
    "TokenPricing",
    "UsageAwareLLMProvider",
    "budget_reservation_id",
    "estimate_prompt_token_upper_bound",
    "estimate_token_upper_bound",
]

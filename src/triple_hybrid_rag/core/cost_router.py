"""Two-tier LLM cost routing for operation-specific model selection."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from enum import Enum

from triple_hybrid_rag.config import RAGConfig, get_settings

logger = logging.getLogger(__name__)


class CostTier(str, Enum):
    """Supported LLM cost tiers."""

    CHEAP = "cheap"
    EXPENSIVE = "expensive"


class LLMOperation(str, Enum):
    """Known operation classes routed by cost sensitivity."""

    NER = "ner"
    CLASSIFICATION = "classification"
    CHUNKING = "chunking"
    REASONING = "reasoning"
    SYNTHESIS = "synthesis"


@dataclass(frozen=True)
class CostRoute:
    """Resolved model route for one LLM operation."""

    operation: str
    tier: CostTier
    model_id: str
    reason: str

    def to_dict(self) -> dict[str, str]:
        """Return JSON-compatible routing metadata."""

        return {
            "operation": self.operation,
            "tier": self.tier.value,
            "model_id": self.model_id,
            "reason": self.reason,
        }


DEFAULT_OPERATION_TIERS: dict[str, CostTier] = {
    LLMOperation.NER.value: CostTier.CHEAP,
    LLMOperation.CLASSIFICATION.value: CostTier.CHEAP,
    LLMOperation.CHUNKING.value: CostTier.CHEAP,
    LLMOperation.REASONING.value: CostTier.EXPENSIVE,
    LLMOperation.SYNTHESIS.value: CostTier.EXPENSIVE,
}


class CostRouter:
    """Route LLM operations to cheap or expensive model tiers.

    Args:
        config: Optional settings object. Defaults to process settings.
        operation_overrides: Optional per-operation tier/model overrides for tests or callers.
    """

    def __init__(
        self,
        config: RAGConfig | None = None,
        *,
        operation_overrides: dict[str, str | dict[str, str]] | None = None,
    ) -> None:
        self.config: RAGConfig = config or get_settings()
        self._operation_overrides: dict[str, str | dict[str, str]] = {
            **self._parse_config_overrides(self.config.rag_llm_cost_route_overrides),
            **(operation_overrides or {}),
        }

    def route(self, operation: str | LLMOperation) -> CostRoute:
        """Resolve the model route for an LLM operation."""

        operation_name = self._normalize_operation(operation)
        override = self._operation_overrides.get(operation_name)
        tier = DEFAULT_OPERATION_TIERS.get(operation_name, CostTier.EXPENSIVE)
        model_override: str | None = None
        reason = "default operation tier"

        if isinstance(override, str):
            if override in {CostTier.CHEAP.value, CostTier.EXPENSIVE.value}:
                tier = CostTier(override)
                reason = "configured tier override"
            elif override.strip():
                model_override = override.strip()
                tier = self._tier_for_model(model_override)
                reason = "configured model override"
        elif isinstance(override, dict):
            override_tier = override.get("tier")
            override_model = override.get("model") or override.get("model_id")
            if override_tier in {CostTier.CHEAP.value, CostTier.EXPENSIVE.value}:
                tier = CostTier(override_tier)
                reason = "configured tier override"
            if override_model:
                model_override = override_model
                reason = "configured model override"

        model_id = model_override or self.model_for_tier(tier)
        if not self.config.rag_llm_cost_routing_enabled:
            model_id = self.config.openai_model
            tier = CostTier.EXPENSIVE
            reason = "cost routing disabled"
        return CostRoute(operation=operation_name, tier=tier, model_id=model_id, reason=reason)

    def model_for_tier(self, tier: CostTier | str) -> str:
        """Return configured model id for a cost tier."""

        resolved_tier = CostTier(tier)
        if resolved_tier is CostTier.CHEAP:
            return self.config.rag_llm_cheap_model
        return self.config.rag_llm_expensive_model

    def routes_for_operations(self, operations: list[str]) -> dict[str, CostRoute]:
        """Resolve routes for multiple operations in input order."""

        return {operation: self.route(operation) for operation in operations}

    def _tier_for_model(self, model_id: str) -> CostTier:
        if model_id == self.config.rag_llm_cheap_model:
            return CostTier.CHEAP
        return CostTier.EXPENSIVE

    @staticmethod
    def _normalize_operation(operation: str | LLMOperation) -> str:
        value = operation.value if isinstance(operation, LLMOperation) else operation
        normalized = value.strip().lower().replace("-", "_")
        if not normalized:
            raise ValueError("operation must not be empty")
        return normalized

    @staticmethod
    def _parse_config_overrides(raw_value: str) -> dict[str, str | dict[str, str]]:
        if not raw_value.strip():
            return {}
        try:
            payload: object = json.loads(raw_value)
        except json.JSONDecodeError as exc:
            logger.warning("Ignoring invalid LLM cost route override JSON: %s", exc)
            return {}
        if not isinstance(payload, dict):
            logger.warning("Ignoring non-object LLM cost route overrides")
            return {}

        overrides: dict[str, str | dict[str, str]] = {}
        for key, value in payload.items():
            operation = str(key).strip().lower().replace("-", "_")
            if isinstance(value, str):
                overrides[operation] = value.strip()
            elif isinstance(value, dict):
                overrides[operation] = {
                    str(item_key): str(item_value) for item_key, item_value in value.items()
                }
        return overrides


__all__ = [
    "CostRoute",
    "CostRouter",
    "CostTier",
    "DEFAULT_OPERATION_TIERS",
    "LLMOperation",
]

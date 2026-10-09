"""Provider controls shared by the voice runtime and the text harness."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def completion_options(
    *, model: str, base_url: str, max_output_tokens: int, thinking_enabled: bool,
    service_tier: str = "auto",
) -> dict[str, Any]:
    """Translate configured controls without changing the selected model."""
    if service_tier not in ("auto", "default", "fast"):
        raise ValueError("LLM_SERVICE_TIER must be auto, default, or fast")
    if service_tier != "auto" and base_url.rstrip("/") != "https://api.openai.com/v1":
        raise ValueError("LLM_SERVICE_TIER=default/fast requires https://api.openai.com/v1")
    tier_options = {"service_tier": service_tier} if service_tier != "auto" else {}
    if model.lower().startswith("deepseek") or "deepseek.com" in base_url.lower():
        return {
            **tier_options,
            "max_tokens": max_output_tokens,
            "extra_body": {
                "thinking": {"type": "enabled" if thinking_enabled else "disabled"},
            },
        }
    if model.lower() == "gpt-6-luna" and base_url.rstrip("/") == "https://api.openai.com/v1":
        if thinking_enabled:
            raise ValueError(
                "gpt-6-luna with function tools on Chat Completions requires "
                "LLM_THINKING_ENABLED=false"
            )
        return {
            **tier_options,
            "max_completion_tokens": max_output_tokens,
            "reasoning_effort": "none",
        }
    logger.warning(
        "LLM_THINKING_ENABLED=%s: controle não aplicado ao modelo %s; "
        "a tradução para esta API ainda não está implementada. "
        "O provedor manterá seu comportamento padrão de raciocínio.",
        str(thinking_enabled).lower(), model,
    )
    return {**tier_options, "max_completion_tokens": max_output_tokens}

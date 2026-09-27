"""Provider controls shared by the voice runtime and the text harness."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def completion_options(
    *, model: str, base_url: str, max_output_tokens: int, thinking_enabled: bool,
) -> dict[str, Any]:
    """Translate configured controls without changing the selected model."""
    if model.lower().startswith("deepseek") or "deepseek.com" in base_url.lower():
        return {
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
        return {"max_completion_tokens": max_output_tokens, "reasoning_effort": "none"}
    logger.warning(
        "LLM_THINKING_ENABLED=%s: controle não aplicado ao modelo %s; "
        "a tradução para esta API ainda não está implementada. "
        "O provedor manterá seu comportamento padrão de raciocínio.",
        str(thinking_enabled).lower(), model,
    )
    return {"max_completion_tokens": max_output_tokens}

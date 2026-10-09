"""Names shared by settings and script loaders, without loading configuration."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

# Previously functional names and the corrected Twilio spelling are aliases.
# Unused LMStudio/RAG controls must never silently select another provider.
ENV_ALIASES: dict[str, tuple[str, ...]] = {
    "LLM_API_KEY": ("OPENAI_API_KEY",),
    "LLM_BASE_URL": ("OPENAI_BASE_URL",),
    "LLM_MODEL": ("OPENAI_MODEL",),
    "LLM_MAX_OUTPUT_TOKENS": ("OPENAI_MAX_OUTPUT_TOKENS",),
    "LLM_THINKING_ENABLED": ("LLM_DEEPSEEK_THINKING_ENABLED", "DEEPSEEK_THINKING_ENABLED"),
    "CARTESIA_TTS_SAMPLE_RATE": ("CARTESIA_SAMPLE_RATE",),
    "TWILIO_MEDIA_SAMPLE_RATE_HZ": ("TWILIO_SAMPLE_RATE_HZ", "TWILIO_SAMPLE_RATE"),
}


def env_names(name: str) -> tuple[str, ...]:
    """Return canonical name first, followed by accepted compatibility names."""
    upper = name.upper()
    for canonical, aliases in ENV_ALIASES.items():
        if upper in (canonical, *aliases):
            return (canonical, *aliases)
    return (upper,)


def canonical_env_values(values: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve aliases within one source before sources are merged.

    A canonical name wins within that source, including an explicit empty value.
    Normalizing each source separately preserves init > process > dotenv priority.
    """
    result = dict(values)
    spellings = {key.upper(): key for key in values}
    for canonical, aliases in ENV_ALIASES.items():
        selected = next(
            (spellings[name] for name in (canonical, *aliases) if name in spellings), None,
        )
        if selected is None:
            continue
        for key in values:
            if key.upper() in (canonical, *aliases):
                result.pop(key, None)
        result[canonical] = values[selected]
    return result

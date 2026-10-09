#!/usr/bin/env python3
"""List models from the configured LLM endpoint.

The historical filename is kept for existing commands. Configuration uses
LLM_API_KEY and LLM_BASE_URL; OPENAI_* names remain accepted aliases.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for path in (REPO_ROOT, REPO_ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.manual_call_config import load_project_env  # noqa: E402


def main() -> int:
    load_project_env(REPO_ROOT)
    from openai import OpenAI

    from voice_agent.config import Settings

    settings = Settings(_env_file=None)
    if not settings.openai_api_key or not settings.openai_base_url:
        print("Configure LLM_API_KEY e LLM_BASE_URL no arquivo selecionado.")
        return 1

    print("Consultando modelos do serviço configurado em LLM_BASE_URL...")
    try:
        with OpenAI(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
        ) as client:
            models = sorted(model.id for model in client.models.list())
    except Exception as exc:
        # Provider errors may include request headers or signed URLs.
        print(f"Falha ao consultar o serviço: {type(exc).__name__}.")
        return 1

    print(f"Modelos disponíveis: {len(models)}")
    for model in models:
        selected = " (selecionado em LLM_MODEL)" if model == settings.openai_model else ""
        print(f"  {model}{selected}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

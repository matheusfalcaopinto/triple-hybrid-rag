"""Exercise dotenv -> Pipecat -> OpenAI HTTP serialization without a provider call."""

import json
import os
from pathlib import Path

import httpx
import pytest
from openai import AsyncOpenAI

from voice_agent.bot import (
    OpenAILLMContext,
    OpenAILLMService,
    _build_context_tools,
    _build_llm_settings,
)
from voice_agent.config import Settings


@pytest.mark.asyncio
@pytest.mark.parametrize("tier", ["auto", "default", "fast"])
async def test_dotenv_tier_reaches_streaming_http_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tier: str,
) -> None:
    monkeypatch.setattr(os, "environ", {})
    env_path = tmp_path / "test.env"
    env_path.write_text(
        "LLM_MODEL=gpt-6-luna\nLLM_BASE_URL=https://api.openai.com/v1\n"
        f"LLM_SERVICE_TIER={tier}\nLLM_MAX_OUTPUT_TOKENS=4096\n"
        "LLM_THINKING_ENABLED=false\n",
        encoding="utf-8",
    )
    config = Settings(_env_file=env_path)
    payloads = []

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        payloads.append(json.loads(request.content))
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, text="data: [DONE]\n\n",
        )

    llm = OpenAILLMService(
        api_key="offline-only",
        settings=_build_llm_settings(
            model=config.openai_model, base_url=config.openai_base_url,
            max_output_tokens=config.openai_max_output_tokens,
            thinking_enabled=config.llm_thinking_enabled, service_tier=config.llm_service_tier,
        ),
    )
    await llm._client.close()
    tool = {
        "type": "function",
        "function": {"name": "probe", "parameters": {"type": "object", "properties": {}}},
    }
    context = OpenAILLMContext(
        messages=[{"role": "user", "content": "Teste offline."}],
        tools=_build_context_tools([tool]),
    )
    async with AsyncOpenAI(
        api_key="offline-only", base_url=config.openai_base_url, max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    ) as client:
        llm._client = client
        stream = await llm.get_chat_completions(context)
        try:
            async for _ in stream:
                pass
        finally:
            await stream.close()

    assert len(payloads) == 1
    payload = payloads[0]
    assert payload["model"] == "gpt-6-luna"
    assert payload["stream"] is True
    assert payload["tools"] == [tool]
    assert payload["max_completion_tokens"] == 4096
    assert payload["reasoning_effort"] == "none"
    if tier == "auto":
        assert "service_tier" not in payload
    else:
        assert payload["service_tier"] == tier

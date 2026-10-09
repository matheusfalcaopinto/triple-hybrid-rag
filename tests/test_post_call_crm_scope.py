from __future__ import annotations

import importlib
from typing import Any

import pytest


class RecordingPostCallServer:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any], Any]] = []

    async def call_tool_async(self, name: str, arguments: dict[str, Any], context: Any = None):
        self.calls.append((name, arguments, context))
        if name == "get_customer_by_phone":
            return {"success": True, "result": {"id": "customer-a"}}
        if name == "save_call_summary":
            return {"success": True, "result": {"call_id": "call-a"}}
        if name == "update_call_transcript":
            return {"success": True, "result": {"success": True}}
        raise AssertionError(f"Unexpected tool call: {name}")


@pytest.mark.asyncio
async def test_post_call_missing_crm_scope_does_not_lookup_or_write(
    monkeypatch: pytest.MonkeyPatch,
):
    """Skip CRM lookup/write when post-call processing has no trusted CRM scope."""
    post_call = importlib.import_module("voice_agent.services.post_call")
    tools = importlib.import_module("voice_agent.tools")
    server = RecordingPostCallServer()

    monkeypatch.setattr(tools, "get_mcp_server", lambda: server)
    monkeypatch.setattr(post_call.SETTINGS, "auto_save_call_summary", True)
    monkeypatch.setattr(post_call.SETTINGS, "min_call_duration_to_save", 0.0)
    monkeypatch.setattr(post_call.SETTINGS, "use_ai_summary_generation", False)

    async def generate_summary(transcript: str) -> str:
        return "Scoped summary"

    monkeypatch.setattr(post_call, "generate_ai_summary", generate_summary)

    result = await post_call.process_post_call(
        call_sid="CA123",
        caller_phone="+5511999990001",
        duration=12.0,
        messages=[
            {"role": "user", "content": "Tenho interesse no produto."},
            {"role": "assistant", "content": "Posso ajudar com a proposta."},
        ],
    )

    assert result.status == "skipped"
    assert result.reason == "crm_scope_unavailable"
    assert server.calls == []

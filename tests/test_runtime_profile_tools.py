from __future__ import annotations

from types import SimpleNamespace

import pytest

import voice_agent.tools as tool_api
from voice_agent.runtime_profiles import MVP_CORE_TOOL_NAMES, ProfilePreparationError
from voice_agent.tools import get_all_tools, get_tool_handlers
from voice_agent.tools import server as server_module
from voice_agent.tools._execution import ToolExecutionSession
from voice_agent.tools.policy import build_runtime_context


def test_stable_llm_catalog_and_internal_origins_remain_separate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given an unchanged registry and an explicit candidate catalog.
    server = server_module.MCPToolsServer()
    monkeypatch.setattr(tool_api, "get_mcp_server", lambda: server)
    context = build_runtime_context(allowlist=MVP_CORE_TOOL_NAMES)
    session = ToolExecutionSession.from_runtime_context(context)
    try:
        # When both Pipecat surfaces are prepared for this call.
        tools = get_all_tools(allowlist=list(MVP_CORE_TOOL_NAMES), execution_session=session)
        handlers = get_tool_handlers(allowlist=list(MVP_CORE_TOOL_NAMES), execution_session=session)

        # Then order, schemas, handlers and registry remain distinct.
        assert tuple(tool["function"]["name"] for tool in tools) == MVP_CORE_TOOL_NAMES
        assert tuple(handlers) == MVP_CORE_TOOL_NAMES
        assert tools[0]["function"]["parameters"] == server.tools["calculate"]["parameters"]
        assert (
            tools[7]["function"]["parameters"]
            == server.tools["add_customer_fact"]["parameters"]
        )
        assert "response_mode" in tools[7]["function"]["parameters"]["properties"]
        assert "save_call_summary" in server.tools
        assert "save_call_summary" not in handlers

        suite_scope = SimpleNamespace(run_dir="unused")
        for origin, name in (
            ("prefetch", "get_customer_by_phone"),
            ("readback", "get_customer_facts"),
            ("post_call", "save_call_summary"),
        ):
            internal = build_runtime_context(call_test_scope=suite_scope, operation_origin=origin)
            assert name in {tool["name"] for tool in server.list_tools(internal)}
        assert "save_call_summary" not in {tool["function"]["name"] for tool in tools}
    finally:
        session.close()


@pytest.mark.asyncio
async def test_missing_permission_fixture_and_speech_only_dispatch_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given an explicit candidate allowlist, a revoked permission, and a missing fixture.
    server = server_module.MCPToolsServer()
    monkeypatch.setattr(tool_api, "get_mcp_server", lambda: server)
    monkeypatch.setenv("VOICE_AGENT_TOOL_DENYLIST", "create_task")
    with pytest.raises(ProfilePreparationError, match="required call tools are unavailable"):
        get_all_tools(allowlist=list(MVP_CORE_TOOL_NAMES))
    with pytest.raises(ProfilePreparationError, match="required call tools are unavailable"):
        get_tool_handlers(allowlist=list(MVP_CORE_TOOL_NAMES))

    monkeypatch.delenv("VOICE_AGENT_TOOL_DENYLIST")
    suite_scope = SimpleNamespace(run_dir="unused")
    monkeypatch.setattr(server, "_call_test_fixture_tools", lambda _context: frozenset())
    with pytest.raises(ProfilePreparationError, match="required call tools are unavailable"):
        get_all_tools(allowlist=list(MVP_CORE_TOOL_NAMES), call_test_scope=suite_scope)

    # When dispatch is requested outside the authorized catalog, no effect starts.
    invoked: list[str] = []
    server.tools["format_date"]["handler"] = lambda **_arguments: invoked.append("effect")
    context = build_runtime_context(allowlist=MVP_CORE_TOOL_NAMES)
    result = await server.call_tool_async(
        "format_date", {"date_string": "2026-01-01", "format": "iso"}, context,
    )
    assert result["effect_status"] == "not_started"
    assert invoked == []

    from pipecat.frames.frames import FunctionCallFromLLM
    from pipecat.services.openai.llm import OpenAILLMService

    from tests.response_recovery_test_support import eligible_call
    from voice_agent.processors.response_recovery_models import (
        ContinueSpeechOnly,
        ResumeAdmission,
        ResumeToken,
        SpeechOnlyContext,
    )
    from voice_agent.processors.response_unit_models import ResponseId, ResponseOwner

    source, _coordinator, llm, lease = await eligible_call()
    effects: list[str] = []

    async def effect(_params: FunctionCallFromLLM) -> None:
        effects.append("effect")

    async def underlying_dispatch(
        _service: OpenAILLMService, _calls: list[FunctionCallFromLLM],
    ) -> None:
        effects.append("dispatched")

    monkeypatch.setattr(OpenAILLMService, "run_function_calls", underlying_dispatch)
    llm.register_function("calculate", effect)
    admission = ResumeAdmission(
        ResumeToken("synthetic"), lease, ResponseOwner(ResponseId("s"), lease), 1,
    )
    speech_context = SpeechOnlyContext(source, ContinueSpeechOnly(admission, (), "", ""))
    await llm.run_function_calls(
        [FunctionCallFromLLM("calculate", "speech-only", {}, speech_context)],
    )
    assert effects == []

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from triple_hybrid_rag.retrieval.agentic_rag import (
    AgentEvent,
    AgenticRAG,
    AgenticRAGConfig,
    CalculateTool,
    Tool,
    ToolResult,
)


class _ScriptedLLM:
    def __init__(self, responses: Sequence[str | dict[str, Any]]) -> None:
        self.responses = list(responses)
        self.prompts: list[str] = []

    async def __call__(self, prompt: str) -> str | dict[str, Any]:
        self.prompts.append(prompt)
        if not self.responses:
            raise AssertionError("LLM script exhausted")
        return self.responses.pop(0)


class _EchoTool(Tool):
    name = "echo"
    description = "Echo input text"

    async def execute(self, input_text: str) -> ToolResult:
        return ToolResult(tool_name=self.name, success=True, result=f"echo:{input_text}")


class _FailingTool(Tool):
    name = "fail"
    description = "Return a deterministic error"

    async def execute(self, input_text: str) -> ToolResult:
        return ToolResult(
            tool_name=self.name, success=False, result=None, error=f"bad:{input_text}"
        )


def _agent(llm: _ScriptedLLM, tools: list[Tool] | None = None) -> AgenticRAG:
    return AgenticRAG(
        llm_fn=llm,
        tools=tools or [_EchoTool(), _FailingTool(), CalculateTool()],
        config=AgenticRAGConfig(allowed_tools=("echo", "fail", "calculate")),
    )


@pytest.mark.asyncio
async def test_multi_step_react_loop_records_thought_action_observation_final_answer() -> None:
    agent = _agent(
        _ScriptedLLM(
            [
                "Thought: Need a lookup\nAction: echo\nAction Input: alpha",
                "Thought: Observation is enough\nFinal Answer: alpha found",
            ]
        )
    )

    result = await agent.run("Find alpha")

    assert result.answer == "alpha found"
    assert result.total_iterations == 2
    assert result.tools_used == ["echo"]
    assert result.steps[0].action.thought == "Need a lookup"
    assert result.steps[0].action.action == "echo"
    assert result.steps[0].observation == "echo:alpha"


@pytest.mark.asyncio
async def test_json_action_parsing_executes_tool_without_provider_dependencies() -> None:
    agent = _agent(
        _ScriptedLLM(
            [
                '{"thought": "calculate", "action": "calculate", "action_input": "2 + 3"}',
                '{"thought": "done", "final_answer": "5"}',
            ]
        )
    )

    result = await agent.run("Add two numbers")

    assert result.answer == "5"
    assert result.steps[0].action.action == "calculate"
    assert result.steps[0].observation == "5.0"


@pytest.mark.asyncio
async def test_xml_action_parsing_executes_tool_without_provider_dependencies() -> None:
    agent = _agent(
        _ScriptedLLM(
            [
                "<tool_call><thought>echo it</thought><action>echo</action><action_input>xml</action_input></tool_call>",
                "<tool_call><thought>done</thought><final_answer>xml echoed</final_answer></tool_call>",
            ]
        )
    )

    result = await agent.run("Echo XML")

    assert result.answer == "xml echoed"
    assert result.steps[0].action.thought == "echo it"
    assert result.steps[0].observation == "echo:xml"


@pytest.mark.asyncio
async def test_final_answer_detection_stops_without_generating_fallback_answer() -> None:
    llm = _ScriptedLLM(["Thought: done\nFinal Answer: direct answer"])
    agent = _agent(llm)

    result = await agent.run("Answer directly")

    assert result.answer == "direct answer"
    assert result.steps == []
    assert len(llm.prompts) == 1


@pytest.mark.asyncio
async def test_tool_error_becomes_observation_and_loop_can_recover() -> None:
    agent = _agent(
        _ScriptedLLM(
            [
                "Thought: try failing tool\nAction: fail\nAction Input: sample",
                "Thought: handle error\nAction: finish\nAction Input: recovered",
            ]
        )
    )

    result = await agent.run("Use a flaky tool")

    assert result.answer == "recovered"
    assert result.steps[0].observation == "Tool error: bad:sample"
    assert result.steps[0].tool_result is not None
    assert result.steps[0].tool_result.success is False


@pytest.mark.asyncio
async def test_callback_events_emit_observation_before_final_answer() -> None:
    agent = _agent(
        _ScriptedLLM(
            [
                "Thought: echo first\nAction: echo\nAction Input: stream",
                "Thought: done\nAction: finish\nAction Input: final stream",
            ]
        )
    )
    events: list[AgentEvent] = []

    result = await agent.run("Stream steps", on_event=events.append)

    assert result.answer == "final stream"
    event_types = [event.event_type for event in events]
    assert event_types.index("observation") < event_types.index("final_answer")


@pytest.mark.asyncio
async def test_async_event_stream_emits_intermediate_steps_and_completion() -> None:
    agent = _agent(
        _ScriptedLLM(
            [
                "Thought: echo first\nAction: echo\nAction Input: async stream",
                "Thought: done\nAction: finish\nAction Input: final async stream",
            ]
        )
    )

    events = [event async for event in agent.run_events("Stream asynchronously")]

    assert [event.event_type for event in events][-1] == "complete"
    assert [event.event_type for event in events].index("observation") < [
        event.event_type for event in events
    ].index("final_answer")
    assert events[-1].payload["answer"] == "final async stream"


@pytest.mark.asyncio
async def test_chat_mode_preserves_run_result_shape_and_includes_history() -> None:
    llm = _ScriptedLLM(["Thought: use chat\nAction: finish\nAction Input: chat answer"])
    agent = _agent(llm)

    result = await agent.chat(
        [
            {"role": "system", "content": "Be concise"},
            {"role": "user", "content": "What happened earlier?"},
        ]
    )

    assert result.answer == "chat answer"
    assert result.query == "What happened earlier?"
    assert result.metadata["chat_mode"] is True
    assert result.metadata["chat_messages"] == 2
    assert "Conversation History:" in llm.prompts[0]


@pytest.mark.asyncio
async def test_backward_compatible_simple_agentic_rag_usage_still_works() -> None:
    async def llm_fn(prompt: str) -> str:
        assert "Available Tools:" in prompt
        return "Thought: compatible\nAction: finish\nAction Input: old surface answer"

    result = await AgenticRAG(llm_fn=llm_fn, tools=[CalculateTool()]).run("compat")

    assert result.answer == "old surface answer"

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pytest

import triple_hybrid_rag.retrieval.agentic_rag as agentic_module
from triple_hybrid_rag.retrieval.agentic_rag import (
    AgenticRAG,
    AgenticRAGConfig,
    CalculateTool,
    Tool,
    ToolResult,
)


class _ScriptedLLM:
    def __init__(self, responses: Sequence[str]) -> None:
        self._responses = list(responses)
        self.prompts: list[str] = []

    async def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if self._responses:
            return self._responses.pop(0)
        return "Thought: done\nAction: finish\nAction Input: final answer"


class _TrackingTool(Tool):
    name = "track"
    description = "tracking test tool"

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def execute(self, input_text: str) -> ToolResult:
        self.calls.append(input_text)
        return ToolResult(tool_name=self.name, success=True, result=f"tracked:{input_text}")


class _FakeCheckpointRecord:
    def __init__(self, state: Mapping[str, Any], version: int) -> None:
        self.state = dict(state)
        self.version = version


class _FakeCheckpointStore:
    def __init__(self) -> None:
        self.records: dict[tuple[str, str, str, str], _FakeCheckpointRecord] = {}
        self.save_events: list[dict[str, Any]] = []
        self.load_events: list[tuple[str, str, str, str]] = []

    async def load(
        self,
        tenant_id: str,
        namespace: str,
        owner_type: str,
        owner_id: str,
    ) -> _FakeCheckpointRecord | None:
        key = (tenant_id, namespace, owner_type, owner_id)
        self.load_events.append(key)
        return self.records.get(key)

    async def save(
        self,
        tenant_id: str,
        namespace: str,
        owner_type: str,
        owner_id: str,
        state: dict[str, Any],
        metadata: dict[str, Any] | None = None,
    ) -> _FakeCheckpointRecord:
        key = (tenant_id, namespace, owner_type, owner_id)
        previous = self.records.get(key)
        version = 1 if previous is None else previous.version + 1
        record = _FakeCheckpointRecord(state=state, version=version)
        self.records[key] = record
        self.save_events.append(
            {
                "tenant_id": tenant_id,
                "namespace": namespace,
                "owner_type": owner_type,
                "owner_id": owner_id,
                "state": dict(state),
                "metadata": dict(metadata or {}),
                "version": version,
            }
        )
        return record


class _SimpleCheckpointStore:
    def __init__(self) -> None:
        self.records: dict[str, dict[str, Any]] = {}

    async def load(self, checkpoint_id: str) -> dict[str, Any] | None:
        state = self.records.get(checkpoint_id)
        return None if state is None else dict(state)

    async def save(self, checkpoint_id: str, state: Mapping[str, Any]) -> str:
        self.records[checkpoint_id] = dict(state)
        return checkpoint_id


def _checkpoint_config(max_iterations: int = 5) -> AgenticRAGConfig:
    return AgenticRAGConfig(
        max_iterations=max_iterations,
        langgraph_checkpointing_enabled=True,
        allowed_tools=("calculate", "track"),
    )


@pytest.mark.asyncio
async def test_checkpointing_persists_thread_state_with_fake_store() -> None:
    store = _FakeCheckpointStore()
    llm = _ScriptedLLM(
        [
            "Thought: calculate\nAction: calculate\nAction Input: 2 + 5",
            "Thought: done\nAction: finish\nAction Input: seven",
        ]
    )
    agent = AgenticRAG(
        llm_fn=llm,
        tools=[CalculateTool()],
        config=_checkpoint_config(),
        checkpoint_store=store,
    )

    result = await agent.run("What is two plus five?", tenant_id="tenant-a", thread_id="thread-1")

    key = ("tenant-a", "agentic_rag", "thread", "thread-1")
    checkpoint = store.records[key]

    assert result.answer == "seven"
    assert checkpoint.state["thread_id"] == "thread-1"
    assert checkpoint.state["steps"][0]["action"]["action"] == "calculate"
    assert checkpoint.state["answer"] == "seven"
    assert result.metadata["langgraph_checkpointing"]["enabled"] is True
    assert result.metadata["langgraph_checkpointing"]["resumed"] is False


@pytest.mark.asyncio
async def test_checkpointing_disabled_without_thread_or_flag_is_safe() -> None:
    store = _FakeCheckpointStore()
    llm = _ScriptedLLM(
        [
            "Thought: calculate\nAction: calculate\nAction Input: 1 + 1",
            "Thought: done\nAction: finish\nAction Input: two",
        ]
    )
    agent = AgenticRAG(llm_fn=llm, tools=[CalculateTool()], checkpoint_store=store)

    result = await agent.run("What is one plus one?", tenant_id="tenant-a", thread_id="thread-2")

    assert result.answer == "two"
    assert store.save_events == []
    assert result.metadata["langgraph_checkpointing"]["enabled"] is False
    assert result.metadata["langgraph_checkpointing"]["store_configured"] is True


@pytest.mark.asyncio
async def test_missing_optional_langgraph_dependency_disables_checkpointing(monkeypatch: pytest.MonkeyPatch) -> None:
    store = _FakeCheckpointStore()
    llm = _ScriptedLLM(
        [
            "Thought: calculate\nAction: calculate\nAction Input: 3 + 4",
            "Thought: done\nAction: finish\nAction Input: seven",
        ]
    )
    config = _checkpoint_config()
    config.require_langgraph_checkpoint_dependency = True
    monkeypatch.setattr(agentic_module.importlib.util, "find_spec", lambda name: None)
    agent = AgenticRAG(
        llm_fn=llm,
        tools=[CalculateTool()],
        config=config,
        checkpoint_store=store,
    )

    result = await agent.run("What is three plus four?", tenant_id="tenant-a", thread_id="thread-3")

    assert result.answer == "seven"
    assert store.save_events == []
    assert result.metadata["langgraph_checkpointing"]["enabled"] is False
    assert result.metadata["langgraph_checkpointing"]["langgraph_dependency_available"] is False


@pytest.mark.asyncio
async def test_checkpoint_is_saved_after_each_tool_execution() -> None:
    store = _FakeCheckpointStore()
    tool = _TrackingTool()
    llm = _ScriptedLLM(
        [
            "Thought: first\nAction: track\nAction Input: alpha",
            "Thought: second\nAction: track\nAction Input: beta",
            "Thought: done\nAction: finish\nAction Input: tracked both",
        ]
    )
    agent = AgenticRAG(
        llm_fn=llm,
        tools=[tool],
        config=_checkpoint_config(),
        checkpoint_store=store,
    )

    result = await agent.run("Track twice", tenant_id="tenant-a", thread_id="thread-4")

    tool_checkpoints = [
        event
        for event in store.save_events
        if event["metadata"]["checkpoint_reason"] == "after_tool_execution"
    ]

    assert result.answer == "tracked both"
    assert tool.calls == ["alpha", "beta"]
    assert [event["state"]["steps"][-1]["action"]["action_input"] for event in tool_checkpoints] == [
        "alpha",
        "beta",
    ]
    assert all(event["metadata"]["table"] == "rag_checkpoint_state" for event in tool_checkpoints)


@pytest.mark.asyncio
async def test_resume_from_checkpoint_continues_thread_without_reexecuting_prior_tool() -> None:
    store = _FakeCheckpointStore()
    first_llm = _ScriptedLLM(["Thought: first\nAction: track\nAction Input: alpha"])
    first_tool = _TrackingTool()
    first_agent = AgenticRAG(
        llm_fn=first_llm,
        tools=[first_tool],
        config=_checkpoint_config(max_iterations=1),
        checkpoint_store=store,
    )

    first_result = await first_agent.run("Resume me", tenant_id="tenant-a", thread_id="thread-5")

    second_llm = _ScriptedLLM(["Thought: done\nAction: finish\nAction Input: resumed answer"])
    second_tool = _TrackingTool()
    second_agent = AgenticRAG(
        llm_fn=second_llm,
        tools=[second_tool],
        config=_checkpoint_config(),
        checkpoint_store=store,
    )
    second_result = await second_agent.run("Resume me", tenant_id="tenant-a", thread_id="thread-5")

    assert first_tool.calls == ["alpha"]
    assert first_result.steps[0].action.action_input == "alpha"
    assert second_tool.calls == []
    assert len(second_result.steps) == 1
    assert second_result.steps[0].action.action_input == "alpha"
    assert second_result.answer == "resumed answer"
    assert second_result.total_iterations == 2
    assert second_result.metadata["langgraph_checkpointing"]["resumed"] is True
    assert "Observation: tracked:alpha" in second_llm.prompts[0]


@pytest.mark.asyncio
async def test_simple_checkpoint_store_signature_supports_dependency_light_fakes() -> None:
    store = _SimpleCheckpointStore()
    llm = _ScriptedLLM(
        [
            "Thought: calculate\nAction: calculate\nAction Input: 10 / 2",
            "Thought: done\nAction: finish\nAction Input: five",
        ]
    )
    agent = AgenticRAG(
        llm_fn=llm,
        tools=[CalculateTool()],
        config=_checkpoint_config(),
        checkpoint_store=store,
    )

    result = await agent.run("Divide", tenant_id="tenant-a", thread_id="thread-simple")

    assert result.answer == "five"
    assert store.records["thread-simple"]["thread_id"] == "thread-simple"
    assert store.records["thread-simple"]["steps"][0]["tool_result"]["success"] is True

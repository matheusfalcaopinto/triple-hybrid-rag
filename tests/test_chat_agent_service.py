from __future__ import annotations

import asyncio
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any

import pytest

from triple_hybrid_rag.agents.tool_registry import ToolCategory, ToolRegistry
from triple_hybrid_rag.chat.agent_service import (
    ChatAgentExecutionService,
    ChatAgentMode,
    ChatAgentRequest,
    parse_chat_agent_mode,
)
from triple_hybrid_rag.config import RAGConfig


def _config(**overrides: Any) -> Any:
    values: dict[str, Any] = {
        "rag_agentic_rag_enabled": True,
        "rag_agentic_rag_checkpointing_enabled": False,
        "rag_runtime_max_agent_steps": 5,
        "rag_runtime_max_llm_calls": 10,
        "rag_runtime_max_api_calls": 10,
        "rag_budget_audit_path": ".sisyphus/test-chat-budget.jsonl",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


async def _collect(
    service: ChatAgentExecutionService, request: ChatAgentRequest
) -> list[dict[str, Any]]:
    return [event.to_sse_payload() async for event in service.stream(request)]


@pytest.mark.asyncio
async def test_default_agent_preserves_canonical_runner_and_metadata() -> None:
    calls: list[ChatAgentRequest] = []

    async def canonical(request: ChatAgentRequest) -> Mapping[str, Any]:
        calls.append(request)
        return {
            "answer": "canonical answer",
            "answer_status": "answered",
            "evidence": [{"document_id": "doc-1", "citation": "c1"}],
        }

    service = ChatAgentExecutionService(config=_config(), default_runner=canonical)

    events = await _collect(
        service,
        ChatAgentRequest(query="What happened?", tenant_id="tenant-a", agent="default"),
    )

    assert calls and calls[0].tenant_id == "tenant-a"
    assert [event["event"] for event in events] == [
        "metadata",
        "evidence",
        "token",
        "complete",
        "done",
    ]
    assert events[0]["agent"] == "default"
    assert events[2]["token"] == "canonical answer"
    assert events[3]["status"] == "answered"
    assert events[3]["metadata"]["canonical"] is True
    assert events[3]["evidence"] == [{"document_id": "doc-1", "citation": "c1"}]


@pytest.mark.asyncio
async def test_researcher_agent_executes_visible_tool_with_tenant_policy_and_evidence() -> None:
    registry = ToolRegistry(agent_tool_assignments={"researcher": ["lookup"]})
    tool_calls: list[str] = []
    prompts: list[str] = []

    async def lookup(input_text: str) -> str:
        tool_calls.append(input_text)
        return "local evidence: alpha"

    registry.register(
        name="lookup",
        description="Look up local evidence",
        category=ToolCategory.RETRIEVAL,
        parameters_schema={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
        handler=lookup,
        capabilities=("chat.research",),
    )

    async def llm(prompt: str) -> str:
        prompts.append(prompt)
        if "Observation:" not in prompt:
            return "Thought: gather evidence\nAction: lookup\nAction Input: alpha"
        return "Thought: answer from observation\nAction: finish\nAction Input: Answer based on local evidence."

    service = ChatAgentExecutionService(
        config=_config(),
        llm_fn=llm,
        tool_registry=registry,
        capability_gate={"chat.research": True},
    )

    events = await _collect(
        service,
        ChatAgentRequest(
            query="Research alpha",
            tenant_id="tenant-a",
            agent="Researcher",
            collection="local",
        ),
    )

    complete = next(event for event in events if event["event"] == "complete")
    evidence = next(event for event in events if event["event"] == "evidence")

    assert tool_calls == ["alpha"]
    assert complete["agent"] == "researcher"
    assert complete["answer"] == "Answer based on local evidence."
    assert complete["metadata"]["tenant_id"] == "tenant-a"
    assert complete["metadata"]["tool_sandbox"]["allowed_tools"] == ["lookup"]
    assert evidence["items"][0]["tool_name"] == "lookup"
    assert "Researcher chat agent" in prompts[0]


@pytest.mark.asyncio
async def test_critic_agent_fails_closed_when_agentic_flag_is_disabled() -> None:
    service = ChatAgentExecutionService(
        config=_config(rag_agentic_rag_enabled=False),
        llm_fn=lambda _prompt: "Thought: no\nAction: finish\nAction Input: no",
    )

    events = await _collect(
        service,
        ChatAgentRequest(query="Critique this", tenant_id="tenant-a", agent="critic"),
    )

    assert events[0]["event"] == "metadata"
    assert events[1]["event"] == "error"
    assert events[1]["error"] == "RuntimeError"
    assert "requires rag_agentic_rag_enabled" in events[1]["reason"]


@pytest.mark.asyncio
async def test_capability_gate_hides_tool_and_policy_denies_execution() -> None:
    registry = ToolRegistry(agent_tool_assignments={"researcher": ["lookup"]})
    calls: list[str] = []

    async def lookup(input_text: str) -> str:
        calls.append(input_text)
        return "should not run"

    registry.register(
        name="lookup",
        description="Look up local evidence",
        category=ToolCategory.RETRIEVAL,
        parameters_schema={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
        handler=lookup,
        capabilities=("chat.research",),
    )

    async def llm(prompt: str) -> str:
        if "Unknown action" not in prompt:
            return "Thought: gather evidence\nAction: lookup\nAction Input: alpha"
        return "Thought: report missing evidence\nAction: finish\nAction Input: No tool evidence was available."

    service = ChatAgentExecutionService(
        config=_config(),
        llm_fn=llm,
        tool_registry=registry,
        capability_gate={"chat.research": False},
    )

    events = await _collect(
        service,
        ChatAgentRequest(query="Research alpha", tenant_id="tenant-a", agent="researcher"),
    )

    complete = next(event for event in events if event["event"] == "complete")
    assert calls == []
    assert complete["answer"] == "No tool evidence was available."
    assert complete["metadata"]["tool_sandbox"]["allowed_tools"] == []


@pytest.mark.asyncio
async def test_checkpoint_resume_does_not_repeat_prior_tool_effects() -> None:
    registry = ToolRegistry(agent_tool_assignments={"researcher": ["lookup"]})
    tool_calls: list[str] = []

    async def lookup(input_text: str) -> str:
        tool_calls.append(input_text)
        return f"tracked:{input_text}"

    registry.register(
        name="lookup",
        description="Look up local evidence",
        category=ToolCategory.RETRIEVAL,
        parameters_schema={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
        handler=lookup,
    )

    class Store:
        def __init__(self) -> None:
            self.records: dict[tuple[str, str, str, str], Any] = {}

        async def load(self, *args: Any, **kwargs: Any) -> Any | None:
            key = (
                kwargs["tenant_id"],
                kwargs["namespace"],
                kwargs["owner_type"],
                kwargs["owner_id"],
            )
            return self.records.get(key)

        async def save(self, *args: Any, **kwargs: Any) -> None:
            key = (
                kwargs["tenant_id"],
                kwargs["namespace"],
                kwargs["owner_type"],
                kwargs["owner_id"],
            )
            self.records[key] = dict(kwargs["state"])

    store = Store()

    async def first_llm(prompt: str) -> str:
        assert "Observation:" not in prompt
        return "Thought: lookup once\nAction: lookup\nAction Input: alpha"

    first = ChatAgentExecutionService(
        config=_config(
            rag_agentic_rag_checkpointing_enabled=True,
            rag_agentic_max_iterations=1,
            rag_runtime_max_agent_steps=1,
        ),
        llm_fn=first_llm,
        tool_registry=registry,
        checkpoint_store=store,
    )
    first_events = await _collect(
        first,
        ChatAgentRequest(
            query="Resume research", tenant_id="tenant-a", agent="researcher", thread_id="t-1"
        ),
    )
    assert (
        next(event for event in first_events if event["event"] == "complete")["metadata"][
            "langgraph_checkpointing"
        ]["enabled"]
        is True
    )

    async def second_llm(prompt: str) -> str:
        assert "Observation: tracked:alpha" in prompt
        return "Thought: finish after resume\nAction: finish\nAction Input: resumed answer"

    second = ChatAgentExecutionService(
        config=_config(rag_agentic_rag_checkpointing_enabled=True),
        llm_fn=second_llm,
        tool_registry=registry,
        checkpoint_store=store,
    )
    second_events = await _collect(
        second,
        ChatAgentRequest(
            query="Resume research", tenant_id="tenant-a", agent="researcher", thread_id="t-1"
        ),
    )

    complete = next(event for event in second_events if event["event"] == "complete")
    assert tool_calls == ["alpha"]
    assert complete["answer"] == "resumed answer"
    assert complete["metadata"]["langgraph_checkpointing"]["resumed"] is True


def test_parse_chat_agent_mode_aliases_and_rejects_unknown() -> None:
    assert parse_chat_agent_mode("Default") is ChatAgentMode.DEFAULT
    assert parse_chat_agent_mode("research") is ChatAgentMode.RESEARCHER
    assert parse_chat_agent_mode("Critique") is ChatAgentMode.CRITIC
    with pytest.raises(ValueError, match="unsupported chat agent"):
        parse_chat_agent_mode("planner")


def test_real_rag_config_default_keeps_agentic_selector_gated() -> None:
    config = RAGConfig(_env_file=None, rag_config_toml_path="")
    assert config.rag_agentic_rag_enabled is False


@pytest.mark.asyncio
async def test_default_agent_fails_when_canonical_runner_is_missing() -> None:
    service = ChatAgentExecutionService(config=_config())

    events = await _collect(
        service,
        ChatAgentRequest(query="Do not echo this", tenant_id="tenant-a", agent="default"),
    )

    assert [event["event"] for event in events] == ["metadata", "error"]
    assert events[1]["error"] == "RuntimeError"
    assert events[1]["reason"] == "default chat runner is not configured"
    assert events[1]["done"] is True
    assert events[1]["stream_metadata"]["terminal"] is True
    assert "Do not echo this" not in str(events[1])


@pytest.mark.asyncio
async def test_agentic_provider_timeout_returns_terminal_error() -> None:
    started = asyncio.Event()

    async def hanging_llm(_prompt: str) -> str:
        started.set()
        await asyncio.Event().wait()
        return "unreachable"

    service = ChatAgentExecutionService(
        config=_config(rag_runtime_max_latency_ms=20),
        llm_fn=hanging_llm,
    )

    events = await _collect(
        service,
        ChatAgentRequest(query="Research hang", tenant_id="tenant-a", agent="researcher"),
    )

    assert started.is_set()
    assert [event["event"] for event in events] == ["metadata", "error"]
    error = events[1]
    assert error["error"] == "TimeoutError"
    assert error["reason"] == "chat execution exceeded runtime latency budget"
    assert error["done"] is True
    assert error["stream_metadata"]["terminal"] is True
    assert error["stream_metadata"]["budget"]["budget_exhausted"] is True
    assert (
        "latency_budget_exhausted"
        in error["stream_metadata"]["budget"]["usage"]["exhaustion_reasons"]
    )


@pytest.mark.asyncio
async def test_agentic_generic_error_returns_terminal_sse_error() -> None:
    async def failing_llm(_prompt: str) -> str:
        raise RuntimeError("Action generation failed")

    service = ChatAgentExecutionService(config=_config(), llm_fn=failing_llm)

    events = await _collect(
        service,
        ChatAgentRequest(query="Research fail", tenant_id="tenant-a", agent="researcher"),
    )

    assert [event["event"] for event in events] == ["metadata", "error"]
    assert events[1]["error"] == "RuntimeError"
    assert events[1]["reason"] == "Action generation failed"
    assert events[1]["complete"] is False
    assert events[1]["done"] is True
    assert events[1]["stream_metadata"]["terminal"] is True


@pytest.mark.asyncio
async def test_stream_cancellation_propagates_and_finishes_budget(tmp_path: Any) -> None:
    started = asyncio.Event()

    async def canonical(_request: ChatAgentRequest) -> Mapping[str, Any]:
        started.set()
        await asyncio.Event().wait()
        return {"answer": "unreachable"}

    audit_path = tmp_path / "chat-budget.jsonl"
    service = ChatAgentExecutionService(
        config=_config(rag_runtime_max_latency_ms=1000, rag_budget_audit_path=str(audit_path)),
        default_runner=canonical,
    )
    stream = service.stream(ChatAgentRequest(query="cancel", tenant_id="tenant-a", agent="default"))

    first = await anext(stream)
    assert first.to_sse_payload()["event"] == "metadata"
    task = asyncio.create_task(anext(stream))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await stream.aclose()

    assert "cancelled" in audit_path.read_text(encoding="utf-8")

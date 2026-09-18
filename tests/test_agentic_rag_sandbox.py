from __future__ import annotations

import asyncio
from collections.abc import Sequence

import pytest

from triple_hybrid_rag.capabilities import CAPABILITY_REGISTRY, CapabilityLifecycle, GateStatus
from triple_hybrid_rag.evaluation.harness import (
    run_feature_eval,
)
from triple_hybrid_rag.policy import (
    ToolPolicy,
    ToolPolicyContext,
    ToolPolicyDecision,
    ToolResourceLimits,
)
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

    async def __call__(self, prompt: str) -> str:
        if self._responses:
            return self._responses.pop(0)
        return "Thought: done\nAction: finish\nAction Input: final answer"


class _TrackingTool(Tool):
    name = "summarize"
    description = "unsafe summarizer"

    def __init__(self) -> None:
        self.executed = False

    async def execute(self, input_text: str) -> ToolResult:
        self.executed = True
        return ToolResult(tool_name=self.name, success=True, result=input_text)


class _SlowTool(Tool):
    name = "slow"
    description = "slow test tool"

    async def execute(self, input_text: str) -> ToolResult:
        await asyncio.sleep(0.05)
        return ToolResult(tool_name=self.name, success=True, result=input_text)


class _LargeOutputTool(Tool):
    name = "large"
    description = "large output test tool"

    async def execute(self, input_text: str) -> ToolResult:
        return ToolResult(tool_name=self.name, success=True, result="x" * 100)


class _SubjectDenyPolicy(ToolPolicy):
    def evaluate(
        self,
        *,
        tool_name: str,
        context: ToolPolicyContext,
        input_text: str,
        prior_tool_calls: int = 0,
    ) -> ToolPolicyDecision:
        decision = super().evaluate(
            tool_name=tool_name,
            context=context,
            input_text=input_text,
            prior_tool_calls=prior_tool_calls,
        )
        if context.subject_id == "blocked-user":
            return ToolPolicyDecision(
                allowed=False,
                reason="subject_tool_denied",
                tool_name=decision.tool_name,
                limits=decision.limits,
                context=decision.context,
            )
        return decision


class _CheckpointStore:
    def __init__(self, state: dict[str, object]) -> None:
        self.state = state
        self.saved: list[dict[str, object]] = []

    async def load(self, *args: object, **kwargs: object) -> dict[str, object]:
        return self.state

    async def save(self, *args: object, **kwargs: object) -> None:
        self.saved.append(dict(kwargs))


@pytest.mark.asyncio
async def test_allowed_tool_executes_through_public_api_with_audit_trail() -> None:
    llm = _ScriptedLLM(
        [
            "Thought: calculate\nAction: calculate\nAction Input: 2 + 3",
            "Thought: done\nAction: finish\nAction Input: five",
        ]
    )
    agent = AgenticRAG(llm_fn=llm, tools=[CalculateTool()])

    result = await agent.run("What is two plus three?", tenant_id="tenant-a", collection="math")

    assert result.answer == "five"
    assert result.tools_used == ["calculate"]
    assert result.steps[0].tool_result is not None
    assert result.steps[0].tool_result.success is True
    assert result.tool_audit[0]["outcome"] == "executed"
    assert result.metadata["tool_audit"] == result.tool_audit
    assert result.metadata["tool_sandbox"]["allowed_tools"] == ["calculate", "search"]


@pytest.mark.asyncio
async def test_disallowed_tool_fails_closed_before_execution() -> None:
    tool = _TrackingTool()
    llm = _ScriptedLLM(
        [
            "Thought: summarize\nAction: summarize\nAction Input: secret text",
            "Thought: done\nAction: finish\nAction Input: denied safely",
        ]
    )
    agent = AgenticRAG(llm_fn=llm, tools=[tool])

    result = await agent.run("Summarize this")

    assert tool.executed is False
    assert result.steps[0].tool_result is not None
    assert result.steps[0].tool_result.error == "tool_not_allowlisted"
    assert result.tool_audit[0]["outcome"] == "denied"
    assert result.tool_audit[0]["policy_decision"]["allowed"] is False


@pytest.mark.asyncio
async def test_tool_timeout_is_reported_without_leaking_exception() -> None:
    llm = _ScriptedLLM(
        [
            "Thought: slow\nAction: slow\nAction Input: wait",
            "Thought: done\nAction: finish\nAction Input: timeout handled",
        ]
    )
    policy = ToolPolicy(
        allowed_tools=("slow",),
        default_limits=ToolResourceLimits(timeout_seconds=0.001, max_output_chars=100),
    )
    agent = AgenticRAG(llm_fn=llm, tools=[_SlowTool()], tool_policy=policy)

    result = await agent.run("Use slow tool")

    assert result.steps[0].tool_result is not None
    assert result.steps[0].tool_result.error == "tool_timeout_exceeded"
    assert result.tool_audit[0]["outcome"] == "timeout"


@pytest.mark.asyncio
async def test_output_size_cap_truncates_observation_and_records_metadata() -> None:
    llm = _ScriptedLLM(
        [
            "Thought: large\nAction: large\nAction Input: expand",
            "Thought: done\nAction: finish\nAction Input: truncated",
        ]
    )
    policy = ToolPolicy(
        allowed_tools=("large",),
        default_limits=ToolResourceLimits(timeout_seconds=1.0, max_output_chars=10),
    )
    agent = AgenticRAG(llm_fn=llm, tools=[_LargeOutputTool()], tool_policy=policy)

    result = await agent.run("Large output")

    tool_result = result.steps[0].tool_result

    assert result.steps[0].observation == "xxxxxxxxxx...[truncated]"
    assert tool_result is not None
    assert tool_result.metadata["output_truncated"] is True
    assert result.tool_audit[0]["output_truncated"] is True


@pytest.mark.asyncio
async def test_legacy_checkpoint_missing_subject_scope_is_rejected() -> None:
    llm = _ScriptedLLM(["Thought: done\nAction: finish\nAction Input: should not run"])
    checkpoint = _CheckpointStore(
        {
            "thread_id": "thread-1",
            "tenant_id": "tenant-a",
            "collection": "math",
            "allowed_tools": ["calculate"],
            "query": "Calculate",
            "steps": [],
        }
    )
    agent = AgenticRAG(
        llm_fn=llm,
        tools=[CalculateTool()],
        config=AgenticRAGConfig(
            allowed_tools=("calculate",),
            langgraph_checkpointing_enabled=True,
        ),
        checkpoint_store=checkpoint,
    )

    result = await agent.run(
        "Calculate",
        tenant_id="tenant-a",
        collection="math",
        subject_id="subject-a",
        thread_id="thread-1",
    )

    assert not result.success
    assert result.metadata["error_code"] == "checkpoint_scope_mismatch"
    assert checkpoint.saved == []


@pytest.mark.asyncio
async def test_subject_id_is_forwarded_to_tool_policy_and_audit() -> None:
    llm = _ScriptedLLM(
        [
            "Thought: calculate\nAction: calculate\nAction Input: 4 + 4",
            "Thought: done\nAction: finish\nAction Input: denied by subject",
        ]
    )
    agent = AgenticRAG(
        llm_fn=llm,
        tools=[CalculateTool()],
        tool_policy=_SubjectDenyPolicy(allowed_tools=("calculate",)),
    )

    result = await agent.run("Calculate", tenant_id="tenant-a", subject_id="blocked-user")

    decision = result.tool_audit[0]["policy_decision"]
    assert result.metadata["subject_id"] == "blocked-user"
    assert result.steps[0].tool_result is not None
    assert result.steps[0].tool_result.error == "subject_tool_denied"
    assert decision["context"]["subject_id"] == "blocked-user"


@pytest.mark.asyncio
async def test_tenant_and_collection_policy_denial_is_observable() -> None:
    llm = _ScriptedLLM(
        [
            "Thought: calculate\nAction: calculate\nAction Input: 4 + 4",
            "Thought: done\nAction: finish\nAction Input: denied by tenant",
        ]
    )
    policy = ToolPolicy(
        allowed_tools=("calculate",),
        tenant_tool_allowlists={"tenant-a": ("search",)},
        collection_tool_allowlists={"restricted": ("search",)},
    )
    agent = AgenticRAG(llm_fn=llm, tools=[CalculateTool()], tool_policy=policy)

    result = await agent.run("Calculate", tenant_id="tenant-a", collection="restricted")

    decision = result.tool_audit[0]["policy_decision"]

    assert result.steps[0].tool_result is not None
    assert result.steps[0].tool_result.error == "tenant_tool_denied"
    assert decision["context"]["tenant_id"] == "tenant-a"
    assert decision["context"]["collection"] == "restricted"


@pytest.mark.asyncio
async def test_sensitive_collection_resource_limit_denies_tool() -> None:
    llm = _ScriptedLLM(
        [
            "Thought: calculate\nAction: calculate\nAction Input: 1 + 1",
            "Thought: done\nAction: finish\nAction Input: sensitive denied",
        ]
    )
    policy = ToolPolicy(
        allowed_tools=("calculate",),
        per_tool_limits={
            "calculate": ToolResourceLimits(allow_sensitive_collections=False),
        },
    )
    agent = AgenticRAG(llm_fn=llm, tools=[CalculateTool()], tool_policy=policy)

    result = await agent.run("Calculate", collection_is_sensitive=True)

    assert result.steps[0].tool_result is not None
    assert result.steps[0].tool_result.error == "sensitive_collection_tool_denied"
    assert result.tool_audit[0]["policy_decision"]["allowed"] is False


def test_agentic_rag_capability_metadata_is_production_ready_and_safe() -> None:
    capability = CAPABILITY_REGISTRY["agentic_rag"]
    metadata = dict(capability.metadata or {})

    assert capability.default_enabled is False
    assert capability.lifecycle_state == CapabilityLifecycle.PRODUCTION_READY
    assert capability.rollback_state == CapabilityLifecycle.IMPLEMENTED_DISABLED
    assert metadata["safe_default"] == "disabled_or_eval_gated_sandboxed_tools_only"
    assert metadata["eval_gate_evidence_status"] == GateStatus.PASSING.value
    assert metadata["rollback_metadata"].startswith("disable rag_agentic_rag_enabled")


def test_agentic_rag_feature_eval_requires_explicit_runtime_context() -> None:
    with pytest.raises(ValueError, match="explicit runtime_context"):
        run_feature_eval("agentic_rag", {"rag_agentic_rag_enabled": "true"})

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any, cast

import pytest

from triple_hybrid_rag.agents.tool_registry import ToolCategory, ToolRegistry
from triple_hybrid_rag.agents.workforce import (
    SearchAgent,
    WorkforceOrchestrator,
    WorkforceTask,
    default_workforce_tool_registry,
)
from triple_hybrid_rag.agents.workforce_runtime import ProviderWorkforceRuntime
from triple_hybrid_rag.api.workforce import AuthorizedWorkforceContext, _executor_for_context
from triple_hybrid_rag.config import RAGConfig


def _config(**overrides: Any) -> RAGConfig:
    values: dict[str, Any] = {
        "rag_config_toml_path": "",
        "rag_agentic_rag_enabled": True,
        "rag_runtime_max_llm_calls": 8,
        "rag_runtime_max_workflow_concurrency": 2,
    }
    return cast(RAGConfig, cast(Any, RAGConfig)(_env_file=None, **(values | overrides)))


def _registry(calls: list[str]) -> ToolRegistry:
    registry = ToolRegistry()

    async def search(query: str) -> dict[str, Any]:
        calls.append(query)
        await asyncio.sleep(0)
        return {"document_id": "doc-alpha", "occurrence_id": "occ-alpha", "text": "Alpha"}

    registry.register(
        name="hybrid_search",
        description="Search tenant-bound corpus",
        category=ToolCategory.SEARCH,
        parameters_schema={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
        handler=search,
        capabilities=("retrieval",),
    )
    return registry


async def _llm(prompt: str) -> str:
    if "Observation:" not in prompt:
        return "Thought: get evidence\nAction: hybrid_search\nAction Input: alpha"
    return "Thought: answer\nAction: finish\nAction Input: Alpha from the retrieved source."


def _runtime(
    calls: list[str],
    *,
    subject_id: str | None = None,
    collection: str = "general",
    collection_is_sensitive: bool | None = None,
    **overrides: Any,
) -> ProviderWorkforceRuntime:
    return ProviderWorkforceRuntime(
        config=_config(**overrides),
        tenant_id="tenant-a",
        collection=collection,
        subject_id=subject_id,
        collection_is_sensitive=collection_is_sensitive,
        registry=_registry(calls),
        llm_fn=_llm,
        capability_gate={"retrieval": True},
    )


@pytest.mark.asyncio
async def test_workforce_api_accepts_async_executor_factory_with_server_subject() -> None:
    calls: list[dict[str, Any]] = []
    executor = _runtime([], subject_id="subject-uuid")

    async def factory(**kwargs: Any) -> ProviderWorkforceRuntime:
        await asyncio.sleep(0)
        calls.append(dict(kwargs))
        return executor

    context = AuthorizedWorkforceContext(
        config=_config(),
        tenant_id="tenant-a",
        subject_id="subject-uuid",
        collection="payroll",
        executor_factory=factory,
        provider_metadata={"active_profile": "local"},
    )

    resolved = await _executor_for_context(context, None)

    assert resolved is executor
    assert calls == [
        {
            "config": context.config,
            "tenant_id": "tenant-a",
            "collection": "payroll",
            "pool": None,
            "subject_id": "subject-uuid",
            "metadata": {"active_profile": "local"},
        }
    ]


@pytest.mark.asyncio
async def test_workforce_executes_tools_and_provider_and_preserves_evidence() -> None:
    calls: list[str] = []
    result = await _runtime(calls).run(
        [
            WorkforceTask("first", "search", "Find Alpha"),
            WorkforceTask("second", "search", "Find Beta"),
        ],
        run_id="run-1",
    )
    assert result.success
    assert calls == ["alpha", "alpha"]
    assert [item.task_id for item in result.results] == ["first", "second"]
    assert result.metadata["llm_calls"] == 4
    assert result.metadata["tool_calls"] == 2
    assert result.results[0].tool_names == ("hybrid_search",)
    assert result.results[0].metadata["observations"][0]["result"]["occurrence_id"] == "occ-alpha"
    assert result.results[0].metadata["tenant_id"] == "tenant-a"
    assert result.results[0].metadata["subject_id"] == "anonymous"


@pytest.mark.asyncio
async def test_workforce_forwards_server_subject_to_tool_policy_audit_and_metadata() -> None:
    calls: list[str] = []
    runtime = _runtime(calls, subject_id="subject-uuid")

    result = await runtime.run([WorkforceTask("a", "search", "Find Alpha")], run_id="run-subject")

    audit = result.results[0].metadata["tool_audit"][0]["policy_decision"]
    assert result.metadata["subject_id"] == "subject-uuid"
    assert result.results[0].metadata["subject_id"] == "subject-uuid"
    assert audit["context"]["subject_id"] == "subject-uuid"


@pytest.mark.asyncio
async def test_workforce_sensitive_collection_policy_denies_tool_before_handler() -> None:
    calls: list[str] = []
    runtime = _runtime(calls, collection="payroll", collection_is_sensitive=True)

    result = await runtime.run([WorkforceTask("a", "search", "Find Alpha")], run_id="run-sensitive")

    assert not result.success
    assert calls == []
    audit = result.results[0].metadata["tool_audit"][0]["policy_decision"]
    assert audit["allowed"] is False
    assert audit["reason"] == "sensitive_collection_tool_denied"
    assert audit["context"]["collection"] == "payroll"
    assert audit["context"]["collection_is_sensitive"] is True
    assert result.results[0].metadata["collection_is_sensitive"] is True


@pytest.mark.asyncio
async def test_workforce_llm_invocation_id_is_keyword_only_stable_and_scoped() -> None:
    calls: list[str] = []
    seen: list[tuple[str | None, str, str, str, tuple[str, ...]]] = []
    responses = iter(
        [
            "Thought: search\nAction: hybrid_search\nAction Input: alpha",
            "Thought: answer\nAction: finish\nAction Input: Alpha",
        ]
    )

    async def llm(
        prompt: str,
        *,
        invocation_id: str | None = None,
        tenant_id: str,
        subject_id: str,
        collection: str,
        context: Sequence[str],
    ) -> str:
        assert prompt
        seen.append((invocation_id, tenant_id, subject_id, collection, tuple(context)))
        return next(responses)

    llm.__supports_budget_invocations__ = True  # type: ignore[attr-defined]
    runtime = ProviderWorkforceRuntime(
        config=_config(rag_runtime_max_llm_calls=3),
        tenant_id="tenant-a",
        collection="general",
        subject_id="subject-uuid",
        registry=_registry(calls),
        llm_fn=llm,
        capability_gate={"retrieval": True},
    )

    result = await runtime.run([WorkforceTask("a", "search", "Find Alpha")], run_id="run-llm")

    assert result.success
    assert len(seen) == 2
    assert all(item[0] and item[0].startswith("workforce-llm:") for item in seen)
    assert seen[0][0] != seen[1][0]
    assert seen[0][1:4] == ("tenant-a", "subject-uuid", "general")
    assert seen[0][4][:4] == ("workforce", "run-llm", "search", "a")


@pytest.mark.asyncio
async def test_workforce_llm_invocation_id_accepts_dashboard_narrow_signature() -> None:
    calls: list[str] = []
    seen: list[str | None] = []

    async def llm(prompt: str, *, invocation_id: str | None = None) -> str:
        assert prompt
        seen.append(invocation_id)
        if len(seen) == 1:
            return "Thought: search\nAction: hybrid_search\nAction Input: alpha"
        return "Thought: answer\nAction: finish\nAction Input: Alpha"

    runtime = ProviderWorkforceRuntime(
        config=_config(rag_runtime_max_llm_calls=3),
        tenant_id="tenant-a",
        collection="general",
        subject_id="subject-uuid",
        registry=_registry(calls),
        llm_fn=llm,
        capability_gate={"retrieval": True},
    )

    result = await runtime.run([WorkforceTask("a", "search", "Find Alpha")], run_id="run-narrow")

    assert result.success
    assert calls == ["alpha"]
    assert len(seen) == 2
    assert all(item and item.startswith("workforce-llm:") for item in seen)


@pytest.mark.asyncio
async def test_workforce_legacy_llm_signature_still_receives_only_prompt() -> None:
    calls: list[str] = []
    prompts: list[str] = []

    async def llm(prompt: str) -> str:
        prompts.append(prompt)
        if len(prompts) == 1:
            return "Thought: search\nAction: hybrid_search\nAction Input: alpha"
        return "Thought: answer\nAction: finish\nAction Input: Alpha"

    runtime = ProviderWorkforceRuntime(
        config=_config(rag_runtime_max_llm_calls=3),
        tenant_id="tenant-a",
        collection="general",
        subject_id="subject-uuid",
        registry=_registry(calls),
        llm_fn=llm,
        capability_gate={"retrieval": True},
    )

    result = await runtime.run([WorkforceTask("a", "search", "Find Alpha")], run_id="run-legacy")

    assert result.success
    assert len(prompts) == 2
    assert calls == ["alpha"]


@pytest.mark.asyncio
async def test_workforce_retry_reuses_same_logical_invocation_after_failed_run() -> None:
    calls: list[str] = []
    seen: list[str | None] = []
    attempts = 0

    async def llm(
        _prompt: str,
        *,
        invocation_id: str | None = None,
        **_kwargs: Any,
    ) -> str:
        nonlocal attempts
        attempts += 1
        seen.append(invocation_id)
        if attempts == 1:
            raise RuntimeError("transient provider failure")
        if attempts == 2:
            return "Thought: search\nAction: hybrid_search\nAction Input: alpha"
        return "Thought: answer\nAction: finish\nAction Input: Alpha"

    runtime = ProviderWorkforceRuntime(
        config=_config(rag_runtime_max_llm_calls=3),
        tenant_id="tenant-a",
        collection="general",
        subject_id="subject-uuid",
        registry=_registry(calls),
        llm_fn=llm,
        capability_gate={"retrieval": True},
    )
    task = WorkforceTask("a", "search", "Find Alpha")

    failed = await runtime.run([task], run_id="run-retry")
    assert not failed.success
    result = await runtime.run([task], run_id="run-retry")

    assert result.success
    assert calls == ["alpha"]
    assert seen[0] == seen[1]
    assert seen[2] != seen[1]


@pytest.mark.asyncio
async def test_workforce_distinct_tasks_get_distinct_logical_invocation_ids() -> None:
    calls: list[str] = []
    seen: list[str | None] = []

    async def llm(
        _prompt: str,
        *,
        invocation_id: str | None = None,
        context: Sequence[str],
        **_kwargs: Any,
    ) -> str:
        seen.append(invocation_id)
        if context[4] == "agent_step" and len([item for item in seen if item is not None]) % 2 == 1:
            return f"Thought: search\nAction: hybrid_search\nAction Input: {context[3]}"
        return f"Thought: answer\nAction: finish\nAction Input: done {context[3]}"

    runtime = ProviderWorkforceRuntime(
        config=_config(rag_runtime_max_llm_calls=4, rag_runtime_max_workflow_concurrency=1),
        tenant_id="tenant-a",
        collection="general",
        subject_id="subject-uuid",
        registry=_registry(calls),
        llm_fn=llm,
        capability_gate={"retrieval": True},
    )

    result = await runtime.run(
        [WorkforceTask("a", "search", "A"), WorkforceTask("b", "search", "B")],
        run_id="run-distinct",
    )

    assert result.success
    assert seen[0] != seen[2]
    assert calls == ["a", "b"]


@pytest.mark.asyncio
async def test_workforce_shared_call_budget_prevents_extra_provider_calls() -> None:
    calls: list[str] = []
    runtime = _runtime(calls, rag_runtime_max_llm_calls=1)
    result = await runtime.run([WorkforceTask("a", "search", "Find Alpha")], run_id="run-1")
    assert not result.success
    assert result.metadata["llm_calls"] == 1
    assert calls == ["alpha"]


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata", [{"tenant_id": "tenant-b"}, {"collection": "private"}])
async def test_workforce_rejects_scope_mismatch_before_calls(metadata: dict[str, str]) -> None:
    calls: list[str] = []
    with pytest.raises(ValueError, match="does not match"):
        await _runtime(calls).run(
            [WorkforceTask("a", "search", "Find", metadata=metadata)], run_id="r"
        )
    assert calls == []


@pytest.mark.asyncio
async def test_workforce_flag_off_and_checkpoint_dependency_are_explicit() -> None:
    tasks = [WorkforceTask("a", "search", "Find")]
    with pytest.raises(RuntimeError, match="rag_agentic_rag_enabled"):
        await _runtime([], rag_agentic_rag_enabled=False).run(tasks, run_id="r")
    with pytest.raises(RuntimeError, match="checkpoint store"):
        await _runtime([], rag_agentic_rag_checkpointing_enabled=True).run(tasks, run_id="r")


@pytest.mark.asyncio
async def test_missing_or_gated_tools_do_not_fabricate_results() -> None:
    calls: list[str] = []
    runtime = _runtime(calls)
    runtime.capability_gate = {"retrieval": False}
    result = await runtime.dispatch(WorkforceTask("a", "search", "Find"), run_id="r")
    assert not result.success and not result.output
    assert "no permitted tools" in (result.error or "")
    assert calls == []
    runtime.registry = default_workforce_tool_registry()
    result = await runtime.dispatch(WorkforceTask("a", "search", "Find"), run_id="r")
    assert not result.success
    assert "require real handlers" in (result.error or "")


@pytest.mark.asyncio
@pytest.mark.parametrize("output", [None, {}, {"output": "fake", "success": "false"}, ""])
async def test_malformed_executor_output_is_a_failure(output: Any) -> None:
    agent = SearchAgent(callable_agent=lambda _: output)
    result = await agent.run(WorkforceTask("a", "search", "Find"))
    assert not result.success and not result.output


@pytest.mark.asyncio
async def test_empty_and_duplicate_tasks_are_rejected() -> None:
    runtime = WorkforceOrchestrator()
    with pytest.raises(ValueError, match="at least one"):
        await runtime.run([])
    task = WorkforceTask("same", "search", "Find")
    with pytest.raises(ValueError, match="unique"):
        await runtime.run([task, task])


@pytest.mark.asyncio
async def test_provider_workforce_validates_tasks_before_resuming() -> None:
    calls: list[str] = []
    runtime = _runtime(calls)
    with pytest.raises(ValueError, match="at least one"):
        await runtime.run([], run_id="empty")
    task = WorkforceTask("same", "search", "Find")
    with pytest.raises(ValueError, match="unique"):
        await runtime.run([task, task], run_id="duplicates")
    assert calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mutation",
    ["success", "tenant_id", "collection", "run_id", "subject_id", "sensitivity", "objective"],
)
async def test_provider_workforce_rejects_unbound_or_malformed_completed_result(
    mutation: str,
) -> None:
    calls: list[str] = []
    runtime = _runtime(calls)
    task = WorkforceTask("done", "search", "Find Alpha")
    first = await runtime.run([task], run_id="resume")
    completed = first.results[0].to_dict()
    if mutation == "success":
        completed["success"] = "false"
    elif mutation == "objective":
        task = WorkforceTask("done", "search", "Different objective")
    elif mutation == "sensitivity":
        completed["metadata"]["collection_is_sensitive"] = True
    else:
        completed["metadata"][mutation] = "different"
    calls.clear()
    with pytest.raises(ValueError, match="checkpoint"):
        await runtime.run([task], run_id="resume", completed_results={"done": completed})
    assert calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", [-1, True, "1"])
async def test_provider_workforce_rejects_invalid_durable_budget(invalid: Any) -> None:
    calls: list[str] = []
    with pytest.raises(ValueError, match="budget"):
        await _runtime(calls).run(
            [WorkforceTask("a", "search", "Find")],
            run_id="r",
            budget_state={"llm_calls": invalid},
        )
    assert calls == []


@pytest.mark.asyncio
async def test_provider_workforce_cannot_report_execution_without_tool_observation() -> None:
    calls: list[str] = []
    runtime = _runtime(calls)
    runtime.llm_fn = lambda _: "Thought: done\nAction: finish\nAction Input: I completed the search"
    result = await runtime.run([WorkforceTask("a", "search", "Find")], run_id="r")
    assert not result.success
    assert "observation" in (result.results[0].error or "")
    assert calls == []


@pytest.mark.asyncio
async def test_premature_workforce_finish_is_repaired_within_the_same_budget() -> None:
    calls: list[str] = []
    prompts: list[str] = []
    runtime = _runtime(calls)
    responses = iter(
        [
            "Thought: done\nAction: finish\nAction Input: Unsupported answer",
            "Thought: evidence needed\nAction: hybrid_search\nAction Input: alpha",
            "Thought: grounded\nAction: finish\nAction Input: Alpha from the source",
        ]
    )

    async def llm(prompt: str) -> str:
        prompts.append(prompt)
        return next(responses)

    runtime.llm_fn = llm
    result = await runtime.run([WorkforceTask("a", "search", "Find Alpha")], run_id="r")
    assert result.success
    assert calls == ["alpha"]
    assert "Finish rejected" in prompts[1]
    assert result.metadata["llm_calls"] == 3
    assert result.metadata["tool_calls"] == 1
    assert result.results[0].output == "Alpha from the source"


def test_checkpoint_flags_are_real_config_fields_from_environment_and_toml(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setenv("RAG_AGENTIC_RAG_CHECKPOINTING_ENABLED", "true")
    assert _config().rag_agentic_rag_checkpointing_enabled is True
    monkeypatch.delenv("RAG_AGENTIC_RAG_CHECKPOINTING_ENABLED")
    config_path = tmp_path / "runtime.toml"
    config_path.write_text(
        "rag_agentic_rag_checkpointing_enabled = true\nrag_agentic_require_langgraph_checkpoint_dependency = true\n"
    )
    config = cast(
        RAGConfig, cast(Any, RAGConfig)(_env_file=None, rag_config_toml_path=str(config_path))
    )
    assert config.rag_agentic_rag_checkpointing_enabled is True
    assert config.rag_agentic_require_langgraph_checkpoint_dependency is True


@pytest.mark.asyncio
async def test_workforce_shared_budget_is_global_across_parallel_tasks() -> None:
    calls: list[str] = []
    runtime = _runtime(calls, rag_runtime_max_llm_calls=1, rag_runtime_max_workflow_concurrency=2)

    result = await runtime.run(
        [WorkforceTask("a", "search", "Find Alpha"), WorkforceTask("b", "search", "Find Beta")],
        run_id="run-budget",
    )

    assert not result.success
    assert result.metadata["llm_calls"] == 1
    assert result.metadata["tool_calls"] <= 1
    assert len(calls) <= 1


@pytest.mark.asyncio
async def test_workforce_callbacks_checkpoint_results_and_budget_without_rerunning_completed() -> (
    None
):
    calls: list[str] = []
    checkpoints: list[str] = []
    budgets: list[dict[str, int]] = []
    prior = await _runtime(calls).run(
        [WorkforceTask("done", "search", "Already done")], run_id="run-resume"
    )
    completed = {"done": prior.results[0].to_dict()}
    calls.clear()

    async def on_task_result(result: Any) -> None:
        checkpoints.append(result.task_id)

    async def on_budget_update(update: Any) -> None:
        budgets.append(dict(update))

    result = await _runtime(calls).run(
        [
            WorkforceTask("done", "search", "Already done"),
            WorkforceTask("pending", "search", "Find Alpha"),
        ],
        run_id="run-resume",
        completed_results=completed,
        budget_state={"llm_calls": 2, "tool_calls": 1},
        on_task_result=on_task_result,
        on_budget_update=on_budget_update,
    )

    assert result.success
    assert [item.task_id for item in result.results] == ["done", "pending"]
    assert result.results[0] == prior.results[0]
    assert checkpoints == ["pending"]
    assert calls == ["alpha"]
    assert result.metadata["llm_calls"] == 4
    assert result.metadata["tool_calls"] == 2
    assert budgets[0]["llm_calls"] == 3
    assert budgets[0]["tool_calls"] == 1
    assert budgets[0]["elapsed_ms"] >= 0


@pytest.mark.asyncio
async def test_workforce_resume_preserves_elapsed_budget_before_provider_work() -> None:
    calls: list[str] = []
    runtime = _runtime(calls, rag_runtime_max_latency_ms=10)
    with pytest.raises(RuntimeError, match="latency budget exhausted"):
        await runtime.run(
            [WorkforceTask("a", "search", "Find Alpha")],
            run_id="budget-resume",
            budget_state={"elapsed_ms": 10},
        )
    assert not calls


@pytest.mark.asyncio
async def test_workforce_timeout_persists_elapsed_budget_for_resume() -> None:
    calls: list[str] = []
    snapshots: list[dict[str, int]] = []
    runtime = _runtime(calls, rag_runtime_max_latency_ms=10)

    async def blocked_llm(_prompt: str) -> str:
        await asyncio.sleep(1)
        raise AssertionError("provider should be cancelled")

    runtime.llm_fn = blocked_llm
    with pytest.raises(TimeoutError):
        await runtime.run(
            [WorkforceTask("a", "search", "Find Alpha")],
            run_id="timeout",
            on_budget_update=lambda snapshot: snapshots.append(dict(snapshot)),
        )
    assert snapshots[-1]["elapsed_ms"] >= 10
    assert snapshots[-1]["llm_calls"] == 1
    assert not calls


@pytest.mark.asyncio
async def test_workforce_preserves_parallel_dispatch_with_shared_semaphore() -> None:
    active = 0
    peak = 0
    lock = asyncio.Lock()
    both_active = asyncio.Event()

    async def llm(prompt: str) -> str:
        nonlocal active, peak
        async with lock:
            active += 1
            peak = max(peak, active)
            if active == 2:
                both_active.set()
        await both_active.wait()
        async with lock:
            active -= 1
        if "Observation:" not in prompt:
            return "Thought: search\nAction: hybrid_search\nAction Input: query"
        return "Thought: answer\nAction: finish\nAction Input: ok"

    registry = ToolRegistry()
    registry.register(
        name="hybrid_search",
        description="Search tenant-bound corpus",
        category=ToolCategory.SEARCH,
        parameters_schema={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
        handler=lambda query: {"query": query},
    )
    runtime = ProviderWorkforceRuntime(
        config=_config(rag_runtime_max_workflow_concurrency=2, rag_runtime_max_llm_calls=4),
        tenant_id="tenant-a",
        collection="general",
        registry=registry,
        llm_fn=llm,
    )

    result = await runtime.run(
        [WorkforceTask("a", "search", "A"), WorkforceTask("b", "search", "B")],
        run_id="run-parallel",
    )

    assert result.success
    assert peak == 2


@pytest.mark.asyncio
async def test_workforce_document_summarize_uses_shared_llm_budget() -> None:
    prompts: list[str] = []
    seen: list[tuple[str | None, tuple[str, ...]]] = []
    registry = ToolRegistry()
    registry.register(
        name="document_summarize",
        description="Summarize with runtime budget",
        category=ToolCategory.RETRIEVAL,
        parameters_schema={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
        handler=lambda _text: (_ for _ in ()).throw(AssertionError("runtime wrapper required")),
    )

    async def llm(
        prompt: str,
        *,
        invocation_id: str | None = None,
        context: Sequence[str],
        **_kwargs: Any,
    ) -> str:
        prompts.append(prompt)
        seen.append((invocation_id, tuple(context)))
        if len(prompts) == 1:
            return (
                "Thought: summarize\nAction: document_summarize\nAction Input: Alpha document text"
            )
        if len(prompts) == 2:
            return "Alpha summary"
        return "Thought: answer\nAction: finish\nAction Input: Alpha summary"

    runtime = ProviderWorkforceRuntime(
        config=_config(rag_runtime_max_llm_calls=3),
        tenant_id="tenant-a",
        collection="general",
        registry=registry,
        llm_fn=llm,
    )

    result = await runtime.run([WorkforceTask("doc", "document", "Summarize Alpha")], run_id="r")

    assert result.success
    assert result.results[0].tool_names == ("document_summarize",)
    assert result.metadata["llm_calls"] == 3
    assert result.metadata["tool_calls"] == 1
    assert len(seen) == 3
    assert all(item[0] and item[0].startswith("workforce-llm:") for item in seen)
    assert seen[1][1][4] == "document_summarize"
    assert seen[0][0] != seen[1][0] != seen[2][0]
    assert any(
        "Summarize the following tenant-scoped document evidence" in item for item in prompts
    )


@pytest.mark.asyncio
async def test_workforce_document_summarize_claims_llm_budget_before_provider_effect() -> None:
    prompts: list[str] = []
    registry = ToolRegistry()
    registry.register(
        name="document_summarize",
        description="Summarize with runtime budget",
        category=ToolCategory.RETRIEVAL,
        parameters_schema={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
        handler=lambda _text: (_ for _ in ()).throw(AssertionError("runtime wrapper required")),
    )

    async def llm(prompt: str, **_kwargs: Any) -> str:
        prompts.append(prompt)
        return "Thought: summarize\nAction: document_summarize\nAction Input: Alpha document text"

    runtime = ProviderWorkforceRuntime(
        config=_config(rag_runtime_max_llm_calls=1),
        tenant_id="tenant-a",
        collection="general",
        registry=registry,
        llm_fn=llm,
    )

    result = await runtime.run([WorkforceTask("doc", "document", "Summarize Alpha")], run_id="r")

    assert not result.success
    assert len(prompts) == 1
    assert result.metadata["llm_calls"] == 1
    assert result.metadata["tool_calls"] == 1
    observation = result.results[0].metadata["observations"][0]
    assert observation["success"] is False
    assert "LLM call budget exhausted" in observation["error"]

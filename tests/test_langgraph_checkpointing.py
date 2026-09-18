from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from types import SimpleNamespace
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
from triple_hybrid_rag.retrieval.agentic_rag_checkpointing import (
    LangGraphCheckpoint,
    LangGraphCheckpointManager,
    LangGraphPostgresCheckpointStore,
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
async def test_missing_required_langgraph_dependency_prevents_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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

    assert result.answer == ""
    assert result.success is False
    assert result.metadata["error_code"] == "langgraph_dependency_unavailable"
    assert llm.prompts == []
    assert store.save_events == []
    assert result.metadata["langgraph_checkpointing"]["enabled"] is False
    assert result.metadata["langgraph_checkpointing"]["langgraph_dependency_available"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", ["store", "thread"])
async def test_enabled_checkpointing_requires_store_and_thread(missing: str) -> None:
    llm = _ScriptedLLM(["Final Answer: must not run"])
    agent = AgenticRAG(
        llm_fn=llm,
        tools=[CalculateTool()],
        config=_checkpoint_config(),
        checkpoint_store=None if missing == "store" else _FakeCheckpointStore(),
    )
    result = await agent.run("question", thread_id="thread" if missing == "store" else None)
    assert result.success is False
    assert result.metadata["error_code"] == (
        "checkpoint_store_unavailable" if missing == "store" else "checkpoint_thread_required"
    )
    assert llm.prompts == []


@pytest.mark.asyncio
async def test_checkpoint_collection_and_tool_policy_must_match() -> None:
    store = _FakeCheckpointStore()
    first = AgenticRAG(
        llm_fn=_ScriptedLLM(["Action: calculate\nAction Input: 2+3", "Final Answer: five"]),
        tools=[CalculateTool()],
        config=_checkpoint_config(),
        checkpoint_store=store,
    )
    await first.run("question", tenant_id="a", collection="private", thread_id="thread")
    llm = _ScriptedLLM(["Final Answer: must not expose prior evidence"])
    second = AgenticRAG(
        llm_fn=llm, tools=[CalculateTool()], config=_checkpoint_config(), checkpoint_store=store
    )
    result = await second.run("question", tenant_id="a", collection="other", thread_id="thread")
    assert not result.success and result.metadata["error_code"] == "checkpoint_scope_mismatch"
    assert llm.prompts == [] and result.steps == []
    second._tool_policy.allowed_tools = frozenset()
    result = await second.run("question", tenant_id="a", collection="private", thread_id="thread")
    assert not result.success and result.metadata["error_code"] == "checkpoint_tool_policy_changed"
    assert llm.prompts == []


@pytest.mark.asyncio
async def test_new_question_does_not_reuse_prior_tool_observations() -> None:
    store = _FakeCheckpointStore()
    first = AgenticRAG(
        llm_fn=_ScriptedLLM(["Action: calculate\nAction Input: 2+3", "Final Answer: five"]),
        tools=[CalculateTool()],
        config=_checkpoint_config(),
        checkpoint_store=store,
    )
    await first.run("first question", tenant_id="a", thread_id="thread")
    llm = _ScriptedLLM(["Final Answer: new question"])
    second = AgenticRAG(
        llm_fn=llm, tools=[CalculateTool()], config=_checkpoint_config(), checkpoint_store=store
    )
    result = await second.run("second question", tenant_id="a", thread_id="thread")
    assert result.success and result.metadata["langgraph_checkpointing"]["new_query"]
    assert result.tools_used == []
    assert "Observation: 5.0" not in llm.prompts[0]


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
    assert [
        event["state"]["steps"][-1]["action"]["action_input"] for event in tool_checkpoints
    ] == [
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


class _FakePostgresSaver:
    setup_calls = 0
    saved: dict[str, dict[str, Any]] = {}
    deleted_threads: list[str] = []

    @classmethod
    @contextmanager
    def from_conn_string(cls, connection_string: str):
        assert connection_string == "postgresql://example/checkpoints"
        yield cls()

    def setup(self) -> None:
        self.__class__.setup_calls += 1

    def put(
        self,
        config: Mapping[str, Any],
        checkpoint: Mapping[str, Any],
        metadata: Mapping[str, Any],
        new_versions: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        del metadata, new_versions
        thread_id = config["configurable"]["thread_id"]
        self.__class__.saved[thread_id] = dict(checkpoint)
        return config

    def get_tuple(self, config: Mapping[str, Any]) -> SimpleNamespace | None:
        thread_id = config["configurable"]["thread_id"]
        checkpoint = self.__class__.saved.get(thread_id)
        return None if checkpoint is None else SimpleNamespace(checkpoint=checkpoint)

    def list(self, config: Mapping[str, Any]) -> list[SimpleNamespace]:
        thread_id = config["configurable"]["thread_id"]
        checkpoint = self.__class__.saved.get(thread_id)
        return [] if checkpoint is None else [SimpleNamespace(checkpoint=checkpoint)]

    def delete_thread(self, thread_id: str) -> None:
        self.__class__.deleted_threads.append(thread_id)
        self.__class__.saved.pop(thread_id, None)


@pytest.mark.asyncio
async def test_langgraph_postgres_store_uses_postgres_saver_without_auto_setup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _FakePostgresSaver.setup_calls = 0
    _FakePostgresSaver.saved = {}
    _FakePostgresSaver.deleted_threads = []
    monkeypatch.setattr(
        "triple_hybrid_rag.retrieval.agentic_rag_checkpointing._load_postgres_saver",
        lambda: _FakePostgresSaver,
    )
    monkeypatch.setattr(
        "triple_hybrid_rag.retrieval.agentic_rag_checkpointing._postgres_saver",
        _fake_postgres_saver,
    )
    store = LangGraphPostgresCheckpointStore("postgresql://example/checkpoints")
    checkpoint = LangGraphCheckpoint(
        checkpoint_id="checkpoint-1",
        session_id="session-1",
        thread_id="thread-1",
        step_index=2,
        agent_state={"answer": "done"},
        tools_used=["search"],
    )

    await store.put(checkpoint)
    loaded = await store.get_latest("session-1", "thread-1")
    all_checkpoints = await store.get_all("session-1", "thread-1")
    await store.delete_thread("session-1", "thread-1")

    assert _FakePostgresSaver.setup_calls == 0
    assert loaded == checkpoint
    assert all_checkpoints == [checkpoint]
    assert _FakePostgresSaver.deleted_threads == ["lg:ZGVmYXVsdA:c2Vzc2lvbi0x:dGhyZWFkLTE"]


@contextmanager
def _fake_postgres_saver(*_args: Any, **_kwargs: Any):
    yield _FakePostgresSaver()


def test_langgraph_checkpoint_role_validation_rejects_table_owner_membership() -> None:
    from triple_hybrid_rag.retrieval.agentic_rag_checkpointing import (
        _validate_checkpoint_runtime_role,
    )

    class FakeConnection:
        def __init__(self) -> None:
            self.query = ""

        def execute(self, query: str) -> FakeConnection:
            self.query = query
            return self

        def fetchone(self) -> dict[str, object]:
            return {"unsafe": True}

    conn = FakeConnection()

    with pytest.raises(RuntimeError, match="table-owner membership"):
        _validate_checkpoint_runtime_role(conn)

    assert "pg_has_role" in conn.query
    assert "thr_langgraph" in conn.query


@pytest.mark.asyncio
async def test_langgraph_checkpoint_manager_uses_stable_session_id() -> None:
    manager = LangGraphCheckpointManager(
        config=SimpleNamespace(rag_agentic_rag_checkpointing_enabled=True),
        session_id="session-stable",
    )

    saved = await manager.save("thread-1", {"step": 1}, step_index=3)
    loaded = await manager.load("thread-1")

    assert saved is not None
    assert loaded is not None
    assert loaded.session_id == "session-stable"
    assert loaded.agent_state == {"step": 1}

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any

import pytest

from triple_hybrid_rag.agents import WorkforceOrchestrator as ExportedWorkforceOrchestrator
from triple_hybrid_rag.agents.workforce import (
    DeveloperAgent,
    DocumentAgent,
    MultimodalAgent,
    SearchAgent,
    WorkforceAgentInput,
    WorkforceOrchestrator,
    WorkforceTask,
    WorkforceTaskType,
    default_workforce_agents,
    default_workforce_tool_registry,
)


def test_specialized_agents_expose_assigned_registry_tools() -> None:
    registry = default_workforce_tool_registry()
    agents = default_workforce_agents(registry)

    visible_by_agent = {
        agent.agent_id: tuple(tool.schema.name for tool in agent.visible_tools())
        for agent in agents
    }

    assert visible_by_agent == {
        "developer": ("code_review", "code_search"),
        "search": ("graph_lookup", "hybrid_search"),
        "document": ("document_extract", "document_summarize"),
        "multimodal": ("image_describe", "pdf_visual_extract"),
    }
    assert registry.visible_schemas("developer")[0]["category"] == "write"


@pytest.mark.asyncio
async def test_orchestrator_dispatches_tasks_to_matching_specialized_agents() -> None:
    orchestrator = WorkforceOrchestrator()

    result = await orchestrator.run(
        (
            WorkforceTask("task-1", WorkforceTaskType.CODE, "fix parser", "traceback"),
            WorkforceTask("task-2", WorkforceTaskType.SEARCH, "find policy", "tenant docs"),
            WorkforceTask("task-3", WorkforceTaskType.DOCUMENT, "summarize brief", "three pages"),
            WorkforceTask("task-4", WorkforceTaskType.MULTIMODAL, "inspect PDF", "invoice.pdf"),
        )
    )

    assert result.success is False
    assert [item.agent_id for item in result.results] == [
        "developer",
        "search",
        "document",
        "multimodal",
    ]
    assert result.metadata == {
        "task_count": 4,
        "success_count": 0,
        "agent_ids": ["developer", "document", "multimodal", "search"],
    }
    assert all(item.output == "" for item in result.results)
    assert all("dependency_unavailable" in (item.error or "") for item in result.results)


@pytest.mark.asyncio
async def test_parallel_aggregation_keeps_input_order_deterministic() -> None:
    async def delayed_agent(agent_input: WorkforceAgentInput) -> Mapping[str, Any]:
        delays = {"slow": 0.03, "fast": 0.0, "middle": 0.01}
        await asyncio.sleep(delays[agent_input.task.normalized_task_id])
        return {"output": f"finished:{agent_input.task.normalized_task_id}"}

    registry = default_workforce_tool_registry()
    orchestrator = WorkforceOrchestrator(
        agents=(DeveloperAgent(registry=registry, callable_agent=delayed_agent),)
    )

    result = await orchestrator.run(
        (
            WorkforceTask("slow", "code", "first"),
            WorkforceTask("fast", "code", "second"),
            WorkforceTask("middle", "code", "third"),
        )
    )

    assert [item.task_id for item in result.results] == ["slow", "fast", "middle"]
    assert [item.output for item in result.results] == [
        "finished:slow",
        "finished:fast",
        "finished:middle",
    ]


@pytest.mark.asyncio
async def test_unknown_task_type_returns_unsupported_result() -> None:
    orchestrator = WorkforceOrchestrator()

    result = await orchestrator.run((WorkforceTask("task-1", "unknown", "classify this"),))

    assert result.success is False
    assert result.results[0].agent_id == "unsupported"
    assert result.results[0].error == "Unsupported workforce task type: unknown"
    assert result.results[0].to_dict()["task_type"] == "unknown"


@pytest.mark.asyncio
async def test_agent_callable_mapping_output_is_coerced_with_tool_metadata() -> None:
    def callable_agent(agent_input: WorkforceAgentInput) -> Mapping[str, Any]:
        return {
            "output": f"custom:{agent_input.task.objective}",
            "metadata": {"observed_tools": [tool.schema.name for tool in agent_input.tools]},
        }

    agent = SearchAgent(registry=default_workforce_tool_registry(), callable_agent=callable_agent)

    result = await agent.run(WorkforceTask("search-1", "search", "rank results"))

    assert result.output == "custom:rank results"
    assert result.tool_names == ("graph_lookup", "hybrid_search")
    assert result.metadata == {
        "observed_tools": ["graph_lookup", "hybrid_search"],
        "source": "callable_mapping",
        "tool_count": 2,
    }


def test_public_workforce_exports_follow_agents_package_pattern() -> None:
    assert ExportedWorkforceOrchestrator is WorkforceOrchestrator
    assert DeveloperAgent.task_type is WorkforceTaskType.CODE
    assert SearchAgent.task_type is WorkforceTaskType.SEARCH
    assert DocumentAgent.task_type is WorkforceTaskType.DOCUMENT
    assert MultimodalAgent.task_type is WorkforceTaskType.MULTIMODAL

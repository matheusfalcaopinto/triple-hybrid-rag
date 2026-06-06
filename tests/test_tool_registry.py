from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import pytest

from triple_hybrid_rag.agents.tool_registry import ToolCategory, ToolRegistry, register_tool
from triple_hybrid_rag.policy import ToolPolicy
from triple_hybrid_rag.retrieval.agentic_rag import AgenticRAG

OBJECT_SCHEMA = {"type": "object", "properties": {"query": {"type": "string"}}}


class _ScriptedLLM:
    def __init__(self, responses: Sequence[str]) -> None:
        self._responses = list(responses)

    async def __call__(self, prompt: str) -> str:
        if self._responses:
            return self._responses.pop(0)
        return "Thought: done\nAction: finish\nAction Input: final answer"


async def _async_handler(input_text: str) -> str:
    return f"async:{input_text}"


def _text_handler(input_text: str) -> str:
    return f"handled:{input_text}"


def test_registers_schema_and_handler_deterministically() -> None:
    registry = ToolRegistry()

    registry.register(
        name="SearchDocs",
        description="Search project documents",
        category=ToolCategory.SEARCH,
        parameters_schema=OBJECT_SCHEMA,
        handler=_text_handler,
        capabilities=("semantic", "lexical"),
        metadata={"owner": "retrieval"},
    )

    tool = registry.get("searchdocs")

    assert registry.names() == ("searchdocs",)
    assert tool.schema.to_dict() == {
        "name": "searchdocs",
        "description": "Search project documents",
        "category": "search",
        "parameters": OBJECT_SCHEMA,
        "capabilities": ["lexical", "semantic"],
        "metadata": {"owner": "retrieval"},
    }
    assert tool.handler("input") == "handled:input"


def test_duplicate_registration_rejects_by_default_and_allows_explicit_replace() -> None:
    registry = ToolRegistry()
    registry.register(
        name="search",
        description="Search documents",
        category="search",
        parameters_schema=OBJECT_SCHEMA,
        handler=_text_handler,
    )

    with pytest.raises(ValueError, match="Tool already registered"):
        registry.register(
            name="search",
            description="Duplicate",
            category="search",
            parameters_schema=OBJECT_SCHEMA,
            handler=_async_handler,
        )

    registry.register(
        name="search",
        description="Updated search",
        category="retrieval",
        parameters_schema=OBJECT_SCHEMA,
        handler=_async_handler,
        replace_existing=True,
    )

    updated = registry.get("search")
    assert updated.schema.description == "Updated search"
    assert updated.schema.category is ToolCategory.RETRIEVAL


def test_update_changes_existing_schema_and_handler() -> None:
    registry = ToolRegistry()
    registry.register(
        name="graph_lookup",
        description="Graph lookup",
        category="graph",
        parameters_schema=OBJECT_SCHEMA,
        handler=_text_handler,
    )

    updated = registry.update(
        "graph_lookup",
        description="Graph neighborhood lookup",
        category=ToolCategory.GRAPH,
        handler=_async_handler,
        metadata={"version": 2},
    )

    assert updated.schema.description == "Graph neighborhood lookup"
    assert updated.schema.metadata == {"version": 2}
    assert registry.get("graph_lookup").handler is _async_handler


def test_schema_validation_rejects_missing_fields_and_non_object_parameters() -> None:
    registry = ToolRegistry()

    with pytest.raises(ValueError, match="Tool name is required"):
        registry.register(
            name=" ",
            description="Invalid",
            category="search",
            parameters_schema=OBJECT_SCHEMA,
            handler=_text_handler,
        )

    with pytest.raises(ValueError, match="Tool description is required"):
        registry.register(
            name="invalid",
            description=" ",
            category="search",
            parameters_schema=OBJECT_SCHEMA,
            handler=_text_handler,
        )

    with pytest.raises(ValueError, match="Tool handler is required"):
        registry.register(
            name="invalid",
            description="Invalid",
            category="search",
            parameters_schema=OBJECT_SCHEMA,
            handler=cast(Any, "not callable"),
        )

    with pytest.raises(ValueError, match="root must be type=object"):
        registry.register(
            name="invalid",
            description="Invalid",
            category="search",
            parameters_schema={"type": "array"},
            handler=_text_handler,
        )


def test_per_agent_assignment_controls_visible_schemas() -> None:
    registry = ToolRegistry(agent_tool_assignments={"researcher": ("search", "graph")})
    registry.register(
        name="write",
        description="Write record",
        category="write",
        parameters_schema=OBJECT_SCHEMA,
        handler=_text_handler,
    )
    registry.register(
        name="graph",
        description="Graph query",
        category="graph",
        parameters_schema=OBJECT_SCHEMA,
        handler=_text_handler,
    )
    registry.register(
        name="search",
        description="Search docs",
        category="search",
        parameters_schema=OBJECT_SCHEMA,
        handler=_text_handler,
    )

    schemas = registry.visible_schemas("researcher")

    assert [schema["name"] for schema in schemas] == ["graph", "search"]
    assert [schema["category"] for schema in schemas] == ["graph", "search"]


def test_capability_gating_hides_disabled_tools_from_visibility() -> None:
    registry = ToolRegistry(capability_gate={"semantic": True, "write_enabled": False})
    registry.register(
        name="search",
        description="Search docs",
        category="search",
        parameters_schema=OBJECT_SCHEMA,
        handler=_text_handler,
        capabilities=("semantic",),
    )
    registry.register(
        name="write",
        description="Write docs",
        category="write",
        parameters_schema=OBJECT_SCHEMA,
        handler=_text_handler,
        capabilities=("write_enabled",),
    )

    assert [schema["name"] for schema in registry.visible_schemas("any-agent")] == ["search"]
    assert registry.visible_schemas("any-agent", capability_gate=lambda capability: capability == "write_enabled") == [
        registry.get("write").schema.to_dict()
    ]


def test_register_tool_decorator_registers_function_and_preserves_callable() -> None:
    registry = ToolRegistry()

    @register_tool(
        registry,
        name="admin_status",
        description="Return admin status",
        category=ToolCategory.ADMIN,
        parameters_schema=OBJECT_SCHEMA,
        capabilities=("admin_tools",),
    )
    def admin_status(input_text: str) -> str:
        return f"status:{input_text}"

    assert admin_status("ok") == "status:ok"
    assert registry.get("admin_status").handler is admin_status
    assert registry.get("admin_status").schema.category is ToolCategory.ADMIN


@pytest.mark.asyncio
async def test_agentic_rag_compatibility_seam_uses_registry_selected_tools() -> None:
    registry = ToolRegistry(agent_tool_assignments={"rag-agent": ("search", "write")})
    registry.register(
        name="search",
        description="Search registry documents",
        category="search",
        parameters_schema=OBJECT_SCHEMA,
        handler=_async_handler,
        capabilities=("semantic",),
    )
    registry.register(
        name="write",
        description="Write registry documents",
        category="write",
        parameters_schema=OBJECT_SCHEMA,
        handler=_text_handler,
        capabilities=("write_enabled",),
    )
    llm = _ScriptedLLM(
        [
            "Thought: search\nAction: search\nAction Input: registry seam",
            "Thought: done\nAction: finish\nAction Input: registry answer",
        ]
    )
    tools = registry.to_agentic_tools("rag-agent", capability_gate={"semantic": True})
    agent = AgenticRAG(
        llm_fn=llm,
        tools=cast(Any, tools),
        tool_policy=ToolPolicy(allowed_tools=("search",)),
    )

    result = await agent.run("Use registered search")

    assert [tool.name for tool in tools] == ["search"]
    assert result.answer == "registry answer"
    assert result.tools_used == ["search"]
    assert result.steps[0].tool_result is not None
    assert result.steps[0].tool_result.result == "async:registry seam"
    assert result.tool_audit[0]["outcome"] == "executed"

from __future__ import annotations

import asyncio
import importlib.util
import sys
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest


def _load_dual_platform_module() -> ModuleType:
    module_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "triple_hybrid_rag"
        / "agents"
        / "dual_platform.py"
    )
    spec = importlib.util.spec_from_file_location(
        "triple_hybrid_rag.agents.dual_platform", module_path
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


dual_platform = _load_dual_platform_module()
DualPlatformExecutor = dual_platform.DualPlatformExecutor
PlatformTask = dual_platform.PlatformTask


@pytest.mark.asyncio
async def test_executor_runs_two_platforms_successfully_with_identity() -> None:
    async def slack_handler(
        task: Any,
        context: Any,
    ) -> Mapping[str, Any]:
        context.log("dispatch slack")
        context.remember("channel", task.platform)
        return {"output": f"slack:{task.objective}", "metadata": {"handler": "slack"}}

    async def email_handler(
        task: Any,
        context: Any,
    ) -> Mapping[str, Any]:
        context.log("dispatch email")
        context.remember("channel", task.platform)
        return {"output": f"email:{task.objective}", "metadata": {"handler": "email"}}

    executor = DualPlatformExecutor({"slack": slack_handler, "email": email_handler})

    result = await executor.run_for_platforms(
        task_id="task-1",
        objective="summarize release",
        platforms=("slack", "email"),
        tenant_id="tenant-a",
    )

    assert result.success is True
    assert [item.platform for item in result.results] == ["slack", "email"]
    assert [item.output for item in result.results] == [
        "slack:summarize release",
        "email:summarize release",
    ]
    assert [item.tenant_id for item in result.results] == ["tenant-a", "tenant-a"]
    assert [entry.platform for entry in result.memory_entries] == ["slack", "email"]
    assert [entry.message for entry in result.log_entries] == ["dispatch slack", "dispatch email"]
    assert result.metadata == {
        "task_count": 2,
        "success_count": 2,
        "platforms": ["slack", "email"],
        "tenant_ids": ["tenant-a"],
    }


@pytest.mark.asyncio
async def test_out_of_order_completion_keeps_input_order_stable() -> None:
    completion_order: list[str] = []

    async def delayed_handler(
        task: Any,
        context: Any,
    ) -> Mapping[str, Any]:
        delays = {"slow": 0.03, "fast": 0.0, "middle": 0.01}
        await asyncio.sleep(delays[task.platform])
        completion_order.append(task.platform)
        context.log(f"done:{task.platform}")
        return {"output": task.platform}

    executor = DualPlatformExecutor(
        {"slow": delayed_handler, "fast": delayed_handler, "middle": delayed_handler}
    )

    result = await executor.run(
        (
            PlatformTask("same", "slow", "first"),
            PlatformTask("same", "fast", "second"),
            PlatformTask("same", "middle", "third"),
        )
    )

    assert completion_order == ["fast", "middle", "slow"]
    assert [item.platform for item in result.results] == ["slow", "fast", "middle"]
    assert [item.output for item in result.results] == ["slow", "fast", "middle"]
    assert [entry.message for entry in result.log_entries] == [
        "done:slow",
        "done:fast",
        "done:middle",
    ]


@pytest.mark.asyncio
async def test_platform_failure_is_isolated_and_preserves_buffers() -> None:
    async def ok_handler(
        task: Any,
        context: Any,
    ) -> Mapping[str, Any]:
        context.log("ok started")
        context.remember("status", "ok")
        return {"output": "ok"}

    async def failing_handler(task: Any, context: Any) -> str:
        context.log("failing started")
        context.remember("status", "before failure")
        raise RuntimeError(f"boom:{task.platform}")

    executor = DualPlatformExecutor({"ok": ok_handler, "broken": failing_handler})

    result = await executor.run(
        (
            PlatformTask("task-1", "ok", "complete", tenant_id="tenant-a"),
            PlatformTask("task-2", "broken", "complete", tenant_id="tenant-a"),
        )
    )

    assert result.success is False
    assert [item.success for item in result.results] == [True, False]
    assert result.results[0].output == "ok"
    assert result.results[1].error == "RuntimeError: boom:broken"
    assert [entry.value for entry in result.memory_entries] == ["ok", "before failure"]
    assert [entry.message for entry in result.log_entries] == [
        "ok started",
        "failing started",
        "boom:broken",
    ]
    assert result.results[1].log_entries[-1].metadata == {"error_type": "RuntimeError"}
    assert result.metadata["success_count"] == 1


@pytest.mark.asyncio
async def test_memory_log_buffering_is_json_safe_and_tenant_scoped() -> None:
    def handler(task: Any, context: Any) -> Mapping[str, Any]:
        context.log("started", metadata={"payload_keys": sorted(task.payload)})
        context.remember("tokens", {"items": ("alpha", "beta"), "seen": {"x", "y"}})
        return {"output": {"tenant": task.tenant_id, "platform": task.platform}}

    executor = DualPlatformExecutor({"chat": handler})

    result = await executor.run(
        (
            PlatformTask(
                "task-1",
                "chat",
                "collect memory",
                tenant_id="tenant-z",
                payload={"query": "hello"},
            ),
        )
    )

    assert result.results[0].tenant_id == "tenant-z"
    assert result.results[0].memory_entries[0].tenant_id == "tenant-z"
    assert result.results[0].log_entries[0].tenant_id == "tenant-z"
    assert result.to_dict()["memory_entries"] == [
        {
            "task_id": "task-1",
            "platform": "chat",
            "tenant_id": "tenant-z",
            "key": "tokens",
            "value": {"items": ["alpha", "beta"], "seen": ["x", "y"]},
            "metadata": {},
        }
    ]
    assert result.to_dict()["log_entries"][0]["metadata"] == {"payload_keys": ["query"]}


def test_public_dual_platform_export_follows_agents_package_pattern() -> None:
    from triple_hybrid_rag import agents

    assert vars(agents)["DualPlatformExecutor"] is DualPlatformExecutor
    assert DualPlatformExecutor().platforms() == ()

from __future__ import annotations

from typing import Any, cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from triple_hybrid_rag.agents.dual_platform import (
    DualPlatformExecutor,
    PlatformExecutionContext,
    PlatformLogEntry,
    PlatformMemoryRecord,
    PlatformResult,
    PlatformTask,
)
from triple_hybrid_rag.api.dual_platform import (
    AuthorizedDualPlatformContext,
    build_dual_platform_router,
)
from triple_hybrid_rag.config import RAGConfig


def _config(enabled: bool = True) -> RAGConfig:
    return cast(
        RAGConfig,
        cast(Any, RAGConfig)(
            _env_file=None,
            rag_config_toml_path="",
            rag_agentic_rag_enabled=enabled,
        ),
    )


def _task(
    *, task_id: str = "task-a", platform: str = "chat", tenant_id: str = "tenant-a"
) -> PlatformTask:
    return PlatformTask(
        task_id=task_id,
        platform=platform,
        objective="Run a bounded task",
        tenant_id=tenant_id,
        payload={"prompt": "hello"},
    )


@pytest.mark.asyncio
async def test_executor_accepts_matching_structured_platform_result() -> None:
    def handler(task: PlatformTask, context: PlatformExecutionContext) -> PlatformResult:
        context.remember("result", "structured memory", metadata={"from": "context"})
        context.log("structured result accepted", metadata={"from": "context"})
        return PlatformResult(
            task_id=task.task_id,
            platform=task.platform,
            tenant_id=task.tenant_id,
            output={"ok": True},
            memory_entries=(
                PlatformMemoryRecord(
                    task_id=task.task_id,
                    platform=task.platform,
                    tenant_id=task.tenant_id,
                    key="handler",
                    value="structured memory from handler result",
                ),
            ),
            log_entries=(
                PlatformLogEntry(
                    tenant_id=task.tenant_id,
                    task_id=task.task_id,
                    platform=task.platform,
                    level="info",
                    message="structured log from handler result",
                ),
            ),
            metadata={"shape": "structured"},
        )

    result = await DualPlatformExecutor({"chat": handler}).run((_task(),))

    item = result.results[0]
    assert item.success is True
    assert item.task_id == "task-a"
    assert item.platform == "chat"
    assert item.tenant_id == "tenant-a"
    assert item.output == {"ok": True}
    assert item.metadata == {"shape": "structured"}
    assert [entry.tenant_id for entry in item.memory_entries] == ["tenant-a", "tenant-a"]
    assert [entry.tenant_id for entry in item.log_entries] == ["tenant-a", "tenant-a"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "bad_value", "expected_error"),
    (
        ("task_id", "task-b", "different task"),
        ("platform", "browser", "different platform"),
        ("tenant_id", "tenant-b", "different tenant"),
    ),
)
async def test_executor_rejects_structured_result_identity_mismatch_without_leaking_payload(
    field: str,
    bad_value: str,
    expected_error: str,
) -> None:
    def handler(task: PlatformTask, _context: PlatformExecutionContext) -> PlatformResult:
        values = {
            "task_id": task.task_id,
            "platform": task.platform,
            "tenant_id": task.tenant_id,
        }
        values[field] = bad_value
        _ = _context.remember("trusted", "trusted-context-value")
        _ = _context.log("trusted context log")
        return PlatformResult(
            **values,
            output={"foreign_payload": "tenant-b-secret"},
            metadata={"foreign_metadata": "tenant-b-secret"},
        )

    result = await DualPlatformExecutor({"chat": handler, "browser": handler}).run((_task(),))

    item = result.results[0]
    serialized = result.to_dict()
    assert item.success is False
    assert item.task_id == "task-a"
    assert item.platform == "chat"
    assert item.tenant_id == "tenant-a"
    assert item.output is None
    assert expected_error in (item.error or "")
    assert item.metadata["source"] == "handler_contract"
    assert result.metadata["tenant_ids"] == ["tenant-a"]
    assert [entry.value for entry in item.memory_entries] == ["trusted-context-value"]
    assert item.log_entries[0].message == "trusted context log"
    assert item.log_entries[-1].metadata["error_type"] == "ValueError"
    assert "tenant-b-secret" not in repr(serialized)
    assert bad_value not in repr(serialized)


@pytest.mark.asyncio
@pytest.mark.parametrize("entry_kind", ("memory", "log"))
@pytest.mark.parametrize(
    ("field", "bad_value"),
    (
        ("task_id", "task-b"),
        ("platform", "browser"),
        ("tenant_id", "tenant-b"),
    ),
)
async def test_executor_rejects_foreign_structured_result_entries_without_leaking_payload(
    entry_kind: str,
    field: str,
    bad_value: str,
) -> None:
    def handler(task: PlatformTask, context: PlatformExecutionContext) -> PlatformResult:
        context.remember("trusted", "trusted-context-value")
        context.log("trusted context log")
        entry_values = {
            "task_id": task.task_id,
            "platform": task.platform,
            "tenant_id": task.tenant_id,
        }
        entry_values[field] = bad_value
        memory_entries = ()
        log_entries = ()
        if entry_kind == "memory":
            memory_entries = (
                PlatformMemoryRecord(
                    **entry_values,
                    key="foreign",
                    value="tenant-b-secret",
                ),
            )
        else:
            log_entries = (
                PlatformLogEntry(
                    **entry_values,
                    level="info",
                    message="tenant-b-secret",
                ),
            )
        return PlatformResult(
            task_id=task.task_id,
            platform=task.platform,
            tenant_id=task.tenant_id,
            output={"foreign_payload": "tenant-b-secret"},
            memory_entries=memory_entries,
            log_entries=log_entries,
        )

    result = await DualPlatformExecutor({"chat": handler, "browser": handler}).run((_task(),))

    item = result.results[0]
    serialized = result.to_dict()
    assert item.success is False
    assert item.task_id == "task-a"
    assert item.platform == "chat"
    assert item.tenant_id == "tenant-a"
    assert item.output is None
    assert item.metadata["source"] == "handler_contract"
    assert [entry.value for entry in item.memory_entries] == ["trusted-context-value"]
    assert item.log_entries[0].message == "trusted context log"
    assert item.log_entries[-1].metadata["error_type"] == "ValueError"
    assert "tenant-b-secret" not in repr(serialized)
    assert bad_value not in repr(serialized)


def test_dual_platform_api_rejects_handler_returned_foreign_tenant_without_leaking_payload() -> (
    None
):
    def handler(task: PlatformTask, _context: PlatformExecutionContext) -> PlatformResult:
        return PlatformResult(
            task_id=task.task_id,
            platform=task.platform,
            tenant_id="tenant-b",
            output={"foreign_payload": "tenant-b-secret"},
            metadata={"foreign_metadata": "tenant-b-secret"},
        )

    async def context_dependency(_request: object) -> AuthorizedDualPlatformContext:
        return AuthorizedDualPlatformContext(
            tenant_id="tenant-a",
            subject_id="subject-a",
            config=_config(True),
        )

    async def executor_factory(**_kwargs: Any) -> DualPlatformExecutor:
        return DualPlatformExecutor({"chat": handler})

    app = FastAPI()
    app.include_router(
        build_dual_platform_router(
            context_dependency,
            executor_factory=executor_factory,
        )
    )

    response = TestClient(app).post(
        "/v1/agents/dual-platform/runs",
        json={
            "tasks": [
                {
                    "task_id": "task-a",
                    "platform": "chat",
                    "objective": "Run a bounded task",
                }
            ]
        },
    )

    assert response.status_code == 201
    payload = response.json()
    assert payload["tenant_id"] == "tenant-a"
    item = payload["result"]["results"][0]
    assert item["success"] is False
    assert item["task_id"] == "task-a"
    assert item["platform"] == "chat"
    assert item["tenant_id"] == "tenant-a"
    assert item["output"] is None
    assert "different tenant" in item["error"]
    assert item["metadata"]["source"] == "handler_contract"
    assert "tenant-b-secret" not in repr(payload)
    assert "tenant-b" not in repr(payload)

from __future__ import annotations

from typing import Any, cast

import pytest
from fastapi import HTTPException

from dashboard.backend.workflow_controls_runtime import build_dashboard_workflow_control_context
from triple_hybrid_rag.config import RAGConfig


def test_dashboard_workflow_controls_context_uses_server_scope() -> None:
    pool = object()
    context = build_dashboard_workflow_control_context(
        config=RAGConfig.model_validate({}),
        tenant_id="tenant-a",
        subject_id="subject-a",
        pool=pool,
        roles=("operator",),
        is_admin=False,
    )

    assert context.tenant_id == "tenant-a"
    assert context.subject_id == "subject-a"
    assert context.pool is pool
    assert context.roles == ("operator",)


def test_dashboard_openapi_mounts_workflow_controls_paths() -> None:
    from dashboard.backend import main

    cast(Any, main.app).openapi_schema = None
    schema = main.app.openapi()

    for path in (
        "/v1/workflows/status",
        "/v1/workflows/jobs",
        "/v1/workflows/jobs/{job_id}",
        "/v1/workflows/jobs/{job_id}/cancel",
        "/v1/workflows/jobs/{job_id}/retry",
    ):
        assert path in schema["paths"]


@pytest.mark.asyncio
async def test_dashboard_resolve_workflow_pool_uses_separate_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dashboard.backend import main

    content_pool = object()
    workflow_pool = object()
    monkeypatch.setenv("THR_AGENT_DATABASE_URL", "postgresql://agent:secret@workflow.local/agent")
    monkeypatch.setattr(main, "_workflow_pool", workflow_pool)

    resolved = await main._resolve_workflow_pool(
        content_pool, "tenant-a", RAGConfig.model_validate({})
    )

    assert resolved is workflow_pool


@pytest.mark.asyncio
async def test_dashboard_resolve_workflow_pool_fails_closed_when_separate_pool_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dashboard.backend import main

    monkeypatch.setenv("THR_AGENT_DATABASE_URL", "postgresql://agent:secret@workflow.local/agent")
    monkeypatch.setattr(main, "_workflow_pool", None)

    with pytest.raises(HTTPException) as exc_info:
        await main._resolve_workflow_pool(object(), "tenant-a", RAGConfig.model_validate({}))

    assert exc_info.value.status_code == 503
    detail = cast(dict[str, Any], exc_info.value.detail)
    assert detail["reason"] == "workflow_database_unavailable"
    assert detail["source"] == "THR_AGENT_DATABASE_URL"
    assert "secret" not in str(detail["database_url"])

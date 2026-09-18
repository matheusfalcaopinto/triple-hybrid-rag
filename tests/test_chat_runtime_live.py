"""Live PostgreSQL checks for dashboard chat agent checkpoint wiring."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dashboard.backend.chat_runtime import (  # noqa: E402
    DashboardChatRuntimeDeps,
    build_chat_agent_service,
)
from triple_hybrid_rag.chat.agent_service import ChatAgentMode, ChatAgentRequest  # noqa: E402
from triple_hybrid_rag.config import RAGConfig  # noqa: E402
from triple_hybrid_rag.types import RetrievalResult  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]

_DEFAULT_DSN = (
    "postgresql://thr_completion_login:thr_synthetic_runtime_only@127.0.0.1:55439/thr_completion"
)
_REQUIRED_TABLES = {"checkpoint_migrations", "checkpoints", "checkpoint_blobs", "checkpoint_writes"}


def _live_dsn() -> str:
    if os.environ.get("THR_RUN_LIVE_CHAT_CHECKPOINTING") != "1":
        pytest.skip("set THR_RUN_LIVE_CHAT_CHECKPOINTING=1 to run live chat checkpoint checks")
    try:
        has_postgres_saver = importlib.util.find_spec("langgraph.checkpoint.postgres") is not None
    except ModuleNotFoundError:
        has_postgres_saver = False
    if not has_postgres_saver:
        pytest.skip("langgraph-checkpoint-postgres extra is not installed")
    if importlib.util.find_spec("psycopg") is None:
        pytest.skip("psycopg extra is not installed")
    return os.environ.get("THR_CHAT_CHECKPOINT_DATABASE_URL", _DEFAULT_DSN)


def _assert_checkpoint_tables_exist(dsn: str) -> None:
    import psycopg

    with psycopg.connect(dsn) as conn:
        rows = conn.execute(
            """
            SELECT table_name FROM information_schema.tables
            WHERE table_schema = 'thr_langgraph'
            """
        ).fetchall()
    if {row[0] for row in rows} < _REQUIRED_TABLES:
        pytest.skip("thr_langgraph checkpoint tables are not provisioned")


def _config(dsn: str) -> RAGConfig:
    config = RAGConfig(
        _env_file=None,
        rag_config_toml_path="",
        database_url=dsn,
        rag_agentic_rag_enabled=True,
        rag_agentic_rag_checkpointing_enabled=True,
        rag_runtime_max_agent_steps=5,
        rag_runtime_max_llm_calls=10,
        rag_runtime_max_api_calls=10,
        rag_budget_audit_path=".sisyphus/test-chat-live-budget.jsonl",
    )
    return config


class _LiveProvider:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def generate(self, prompt: str, **_kwargs: Any) -> str:
        self.prompts.append(prompt)
        if "Observation:" not in prompt:
            return "Thought: fetch evidence\nAction: retrieve\nAction Input: alpha"
        return "Thought: final\nAction: finish\nAction Input: answer from checkpointed evidence"

    async def close(self) -> None:
        return None


async def _collect(service: Any, request: ChatAgentRequest) -> list[dict[str, Any]]:
    return [event.to_sse_payload() async for event in service.stream(request)]


@pytest.mark.asyncio
async def test_live_chat_runtime_checkpoint_restarts_without_repeating_tool_effects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dsn = _live_dsn()
    _assert_checkpoint_tables_exist(dsn)

    import dashboard.backend.chat_runtime as chat_runtime

    config = _config(dsn)
    tenant_a = f"tenant-a-{uuid4().hex[:8]}"
    tenant_b = f"tenant-b-{uuid4().hex[:8]}"
    session_id = f"session-{uuid4().hex}"
    thread_id = f"thread-{uuid4().hex}"
    tool_calls: list[str] = []

    class FakeCanonicalRetrievalService:
        def __init__(self, **_kwargs: Any) -> None:
            return None

        async def retrieve(self, request: Any) -> RetrievalResult:
            tool_calls.append(f"{request.tenant_id}:{request.query}")
            return RetrievalResult(
                query=str(request.query),
                results=[],
                metadata={"trace_id": "trace-live", "evidence": [], "citations": []},
            )

        async def close(self) -> None:
            return None

    monkeypatch.setattr(chat_runtime, "CanonicalRetrievalService", FakeCanonicalRetrievalService)

    def deps_for(tenant_id: str, subject_id: str = "subject-live") -> DashboardChatRuntimeDeps:
        return DashboardChatRuntimeDeps(
            config=config,
            request=SimpleNamespace(
                headers={"X-Session-ID": session_id}, cookies={}, state=SimpleNamespace()
            ),
            tenant_id=tenant_id,
            subject_id=subject_id,
            db_pool=None,
            policy_service=None,
            canonical_query_runner=lambda *_args, **_kwargs: {},
            retrieval_request_cls=SimpleNamespace,
            sse_frame=lambda event, payload: f"event: {event}\ndata: {payload}\n\n",
            provider_factory=lambda **_kwargs: _LiveProvider(),
        )

    first = build_chat_agent_service(
        deps_for(tenant_a), mode=ChatAgentMode.RESEARCHER, collection="general"
    )
    first_events = await _collect(
        first,
        ChatAgentRequest(
            query="research alpha",
            tenant_id=tenant_a,
            agent="researcher",
            thread_id=thread_id,
        ),
    )
    first_complete = next(event for event in first_events if event["event"] == "complete")
    assert first_complete["metadata"]["langgraph_checkpointing"]["enabled"] is True
    assert tool_calls == [f"{tenant_a}:alpha"]

    restarted = build_chat_agent_service(
        deps_for(tenant_a), mode=ChatAgentMode.RESEARCHER, collection="general"
    )
    second_events = await _collect(
        restarted,
        ChatAgentRequest(
            query="research alpha",
            tenant_id=tenant_a,
            agent="researcher",
            thread_id=thread_id,
        ),
    )
    second_complete = next(event for event in second_events if event["event"] == "complete")
    assert second_complete["metadata"]["langgraph_checkpointing"]["resumed"] is True
    assert tool_calls == [f"{tenant_a}:alpha"]

    isolated = build_chat_agent_service(
        deps_for(tenant_b), mode=ChatAgentMode.RESEARCHER, collection="general"
    )
    tenant_b_events = await _collect(
        isolated,
        ChatAgentRequest(
            query="research alpha",
            tenant_id=tenant_b,
            agent="researcher",
            thread_id=thread_id,
        ),
    )
    tenant_b_complete = next(event for event in tenant_b_events if event["event"] == "complete")
    assert tenant_b_complete["metadata"]["langgraph_checkpointing"]["resumed"] is False
    assert tool_calls == [f"{tenant_a}:alpha", f"{tenant_b}:alpha"]

    other_subject = build_chat_agent_service(
        deps_for(tenant_a, "another-subject"), mode=ChatAgentMode.RESEARCHER, collection="general"
    )
    other_events = await _collect(
        other_subject,
        ChatAgentRequest(
            query="research alpha",
            tenant_id=tenant_a,
            subject_id="another-subject",
            agent="researcher",
            thread_id=thread_id,
        ),
    )
    other_complete = next(event for event in other_events if event["event"] == "complete")
    assert other_complete["metadata"]["langgraph_checkpointing"]["resumed"] is False
    assert tool_calls == [f"{tenant_a}:alpha", f"{tenant_b}:alpha", f"{tenant_a}:alpha"]
    for service in (first, isolated, other_subject):
        assert service.checkpoint_manager is not None
        await service.checkpoint_manager.delete_thread(thread_id)

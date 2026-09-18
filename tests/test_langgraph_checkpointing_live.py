"""Live PostgreSQL checks for the LangGraph-backed checkpoint store."""

from __future__ import annotations

import importlib.util
import os
from urllib.parse import urlsplit
from uuid import uuid4

import pytest

from triple_hybrid_rag.retrieval.agentic_rag_checkpointing import (
    LangGraphCheckpoint,
    LangGraphPostgresCheckpointStore,
)

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]

_CHECKPOINT_SCHEMA = "thr_langgraph"
_REQUIRED_TABLES = {"checkpoint_migrations", "checkpoints", "checkpoint_blobs", "checkpoint_writes"}


def _live_dsn() -> str:
    if os.environ.get("THR_RUN_LIVE_LANGGRAPH_CHECKPOINTING") != "1":
        pytest.skip(
            "set THR_RUN_LIVE_LANGGRAPH_CHECKPOINTING=1 to run live LangGraph checkpoint checks"
        )
    missing: list[str] = []
    try:
        has_postgres_saver = importlib.util.find_spec("langgraph.checkpoint.postgres") is not None
    except ModuleNotFoundError:
        has_postgres_saver = False
    if not has_postgres_saver:
        missing.append("langgraph-checkpoint-postgres")
    if importlib.util.find_spec("psycopg") is None:
        missing.append("psycopg")
    if missing:
        pytest.fail(
            "THR_RUN_LIVE_LANGGRAPH_CHECKPOINTING=1 but required live dependencies are "
            f"not installed: {', '.join(missing)}"
        )
    dsn = os.environ.get("THR_LANGGRAPH_CHECKPOINT_DATABASE_URL", "").strip()
    if not dsn:
        pytest.fail(
            "THR_RUN_LIVE_LANGGRAPH_CHECKPOINTING=1 requires explicit "
            "THR_LANGGRAPH_CHECKPOINT_DATABASE_URL"
        )
    parsed = urlsplit(dsn)
    if parsed.scheme not in {"postgresql", "postgres"}:
        pytest.fail("THR_LANGGRAPH_CHECKPOINT_DATABASE_URL must be a PostgreSQL DSN")
    if parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        pytest.fail("live LangGraph checkpoint tests only run against an explicit loopback DSN")
    if not parsed.path or parsed.path == "/":
        pytest.fail("THR_LANGGRAPH_CHECKPOINT_DATABASE_URL must include a database name")
    return dsn


def _checkpoint(
    *, session_id: str, thread_id: str, step_index: int, answer: str
) -> LangGraphCheckpoint:
    return LangGraphCheckpoint(
        checkpoint_id=str(uuid4()),
        session_id=session_id,
        thread_id=thread_id,
        step_index=step_index,
        agent_state={"answer": answer, "step_index": step_index},
        tools_used=["retrieve"],
        metadata={"tenant_id": session_id.split(":", 1)[0]},
    )


def _assert_live_schema_ready(dsn: str) -> None:
    import psycopg

    with psycopg.connect(dsn) as conn:
        role = conn.execute(
            """
            SELECT r.rolsuper, r.rolbypassrls, EXISTS (
                SELECT 1
                FROM pg_class c
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE n.nspname = 'thr_langgraph'
                  AND c.relrowsecurity
                  AND pg_has_role(current_user, c.relowner, 'MEMBER')
            ) AS owns_rls_tables
            FROM pg_roles r
            WHERE r.rolname = current_user
            """
        ).fetchone()
        assert role is not None
        assert role[0] is False
        assert role[1] is False
        assert role[2] is False
        rows = conn.execute(
            """
            SELECT table_name FROM information_schema.tables
            WHERE table_schema = %s
            """,
            (_CHECKPOINT_SCHEMA,),
        ).fetchall()
    found = {row[0] for row in rows}
    missing = sorted(_REQUIRED_TABLES - found)
    if missing:
        pytest.fail(
            "LangGraph checkpoint migration V010 is not provisioned in schema "
            f"{_CHECKPOINT_SCHEMA}; missing tables: {', '.join(missing)}"
        )


@pytest.mark.asyncio
async def test_live_langgraph_postgres_checkpoint_put_get_restart_and_isolation() -> None:
    dsn = _live_dsn()
    _assert_live_schema_ready(dsn)
    tenant_a = f"lg-live-{uuid4().hex}"
    tenant_b = f"lg-live-{uuid4().hex}"
    checkpoint_ns = f"agentic_rag:{uuid4().hex}"
    session_a = f"{tenant_a}:session:{uuid4().hex}"
    session_b = f"{tenant_b}:session:{uuid4().hex}"
    thread_id = f"thread:{uuid4().hex}"
    first_store = LangGraphPostgresCheckpointStore(
        dsn,
        checkpoint_ns=checkpoint_ns,
        tenant_id=tenant_a,
        schema=_CHECKPOINT_SCHEMA,
    )
    cleanup_store = first_store
    try:
        checkpoint_1 = _checkpoint(
            session_id=session_a, thread_id=thread_id, step_index=1, answer="draft"
        )
        checkpoint_2 = _checkpoint(
            session_id=session_a, thread_id=thread_id, step_index=2, answer="final"
        )

        await first_store.put(checkpoint_1)
        await first_store.put(checkpoint_2)

        restarted_store = LangGraphPostgresCheckpointStore(
            dsn,
            checkpoint_ns=checkpoint_ns,
            tenant_id=tenant_a,
            schema=_CHECKPOINT_SCHEMA,
        )
        latest = await restarted_store.get_latest(session_a, thread_id)
        all_checkpoints = await restarted_store.get_all(session_a, thread_id)
        isolated_same_namespace = await restarted_store.get_latest(session_b, thread_id)
        isolated_other_tenant = await LangGraphPostgresCheckpointStore(
            dsn,
            checkpoint_ns=checkpoint_ns,
            tenant_id=tenant_b,
            schema=_CHECKPOINT_SCHEMA,
        ).get_latest(session_a, thread_id)

        assert latest is not None
        assert latest.checkpoint_id == checkpoint_2.checkpoint_id
        assert latest.agent_state["answer"] == "final"
        assert [checkpoint.checkpoint_id for checkpoint in all_checkpoints] == [
            checkpoint_1.checkpoint_id,
            checkpoint_2.checkpoint_id,
        ]
        assert isolated_same_namespace is None
        assert isolated_other_tenant is None
        await restarted_store.delete_thread(session_a, thread_id)
        assert await restarted_store.get_latest(session_a, thread_id) is None
    finally:
        await cleanup_store.delete_thread(session_a, thread_id)


@pytest.mark.asyncio
async def test_live_workforce_factory_checkpoint_reopens_and_isolates_context(monkeypatch):
    from dashboard.backend.workforce_runtime import build_workforce_checkpoint_store
    from triple_hybrid_rag.config import RAGConfig

    dsn = _live_dsn()
    _assert_live_schema_ready(dsn)
    monkeypatch.setenv("THR_AGENT_DATABASE_URL", dsn)
    config = RAGConfig.model_validate(
        {
            "database_url": "postgresql://unused:synthetic@content.invalid/content",
            "rag_config_toml_path": "",
            "rag_agentic_rag_checkpointing_enabled": True,
        }
    )
    tenant = f"wf-checkpoint-{uuid4().hex}"
    subject_id = f"synthetic-user-{uuid4().hex}"
    collection = f"docs-{uuid4().hex}"
    owner_id = f"owner-{uuid4().hex}"
    context = {"tenant_id": tenant, "subject_id": subject_id, "collection": collection}
    first = build_workforce_checkpoint_store(config=config, **context)
    assert first is not None
    assert first.manager._store.connection_string == dsn
    state = {"tenant_id": tenant, "answer": "synthetic durable observation", "steps": []}
    try:
        await first.save(owner_id=owner_id, state=state)
        reopened = build_workforce_checkpoint_store(config=config, **context)
        assert reopened is not None
        assert await reopened.load(owner_id=owner_id) == state
        for field, value in (
            ("tenant_id", f"{tenant}-other"),
            ("subject_id", f"{subject_id}-other"),
            ("collection", f"{collection}-other"),
        ):
            other = build_workforce_checkpoint_store(config=config, **{**context, field: value})
            assert other is not None
            assert await other.load(owner_id=owner_id) is None
    finally:
        if first is not None:
            await first.manager.delete_thread(owner_id)

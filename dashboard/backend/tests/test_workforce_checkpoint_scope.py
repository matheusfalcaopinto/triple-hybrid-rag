"""The dashboard assembles durable checkpoints without test-only app.state injection."""

from types import SimpleNamespace
from typing import Any, cast

import pytest

from dashboard.backend.workforce_runtime import (
    build_dashboard_workforce_executor,
    build_workforce_checkpoint_store,
)
from triple_hybrid_rag.chat.agent_service import CheckpointManagerStore
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.retrieval.agentic_rag_checkpointing import (
    LangGraphPostgresCheckpointStore,
)


def _config(**updates: Any) -> RAGConfig:
    config = cast(
        RAGConfig,
        cast(Any, RAGConfig)(
            _env_file=None,
            rag_config_toml_path="",
            rag_agentic_rag_checkpointing_enabled=True,
        ),
    )
    return config.model_copy(update=updates)


def _store(config: RAGConfig, **updates: str) -> CheckpointManagerStore:
    context = {"tenant_id": "tenant-a", "subject_id": "user-a", "collection": "docs"}
    context.update(updates)
    store = build_workforce_checkpoint_store(config=config, **context)
    assert store is not None
    return store


def test_workforce_executor_assembles_durable_store_using_workflow_database(monkeypatch):
    workflow_url = "postgresql://runtime:synthetic@workflow.local/agents"
    monkeypatch.setenv("THR_AGENT_DATABASE_URL", workflow_url)
    executor = build_dashboard_workforce_executor(
        config=_config(),
        tenant_id="tenant-a",
        subject_id="user-a",
        collection="docs",
        pool=SimpleNamespace(acquire=lambda: None),
    )
    adapter = executor.checkpoint_store
    assert isinstance(adapter, CheckpointManagerStore)
    store = adapter.manager._store
    assert isinstance(store, LangGraphPostgresCheckpointStore)
    assert store.connection_string == workflow_url
    assert store.tenant_id == "tenant-a"


def test_workforce_checkpoint_namespace_survives_restart_and_isolates_scope():
    first = _store(_config()).manager
    assert first._session_id == _store(_config()).manager._session_id
    for field, value in (
        ("tenant_id", "tenant-b"),
        ("subject_id", "user-b"),
        ("collection", "other"),
    ):
        assert first._session_id != _store(_config(), **{field: value}).manager._session_id
    assert first._session_id != _store(_config(rag_ollama_model="other")).manager._session_id
    assert "user-a" not in first._session_id


def test_workforce_checkpoint_disabled_never_resolves_database(monkeypatch):
    monkeypatch.setattr(
        "dashboard.backend.workforce_runtime.resolve_workflow_database",
        lambda _: pytest.fail("disabled checkpoint must not resolve database"),
    )
    assert (
        build_workforce_checkpoint_store(
            config=_config(rag_agentic_rag_checkpointing_enabled=False),
            tenant_id="tenant-a",
            subject_id="user-a",
            collection="docs",
        )
        is None
    )


def test_workforce_checkpoint_rejects_missing_authenticated_subject():
    with pytest.raises(ValueError, match="authenticated"):
        _store(_config(), subject_id="")


async def test_workforce_checkpoint_dependency_failure_propagates_before_execution(monkeypatch):
    def unavailable():
        raise ImportError("synthetic postgres checkpoint dependency unavailable")

    monkeypatch.setattr(
        "triple_hybrid_rag.retrieval.agentic_rag_checkpointing._load_postgres_saver",
        unavailable,
    )
    with pytest.raises(ImportError, match="dependency unavailable"):
        await _store(_config()).load(owner_id="thread-1")

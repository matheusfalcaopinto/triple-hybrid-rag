from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast

import pytest

from dashboard.backend.chat_runtime import (
    DashboardChatRuntimeDeps,
    _checkpoint_manager,
    _checkpoint_namespace,
)
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.retrieval.agentic_rag_checkpointing import (
    LangGraphPostgresCheckpointStore,
)


def _deps() -> DashboardChatRuntimeDeps:
    return DashboardChatRuntimeDeps(
        config=cast(Any, RAGConfig)(_env_file=None, rag_config_toml_path=""),
        request=SimpleNamespace(headers={"X-Session-ID": "attacker-chosen"}),
        tenant_id="tenant-a",
        subject_id="authenticated-user-a",
        db_pool=None,
        policy_service=None,
        canonical_query_runner=lambda *args: {},
        retrieval_request_cls=SimpleNamespace,
        sse_frame=lambda *args: "",
    )


def test_chat_checkpoint_manager_uses_workflow_database_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deps = replace(
        _deps(),
        config=_deps().config.model_copy(update={"rag_agentic_rag_checkpointing_enabled": True}),
        workflow_database_url="postgresql://agent:secret@workflow.local/agent",
    )
    monkeypatch.setattr(
        "dashboard.backend.chat_runtime._postgres_checkpoint_dependency_available", lambda: True
    )

    manager = _checkpoint_manager(deps, collection="general")

    assert manager is not None
    store = manager._store
    assert isinstance(store, LangGraphPostgresCheckpointStore)
    assert store.connection_string == "postgresql://agent:secret@workflow.local/agent"


def test_chat_checkpoint_namespace_separates_users_even_with_same_session_and_thread() -> None:
    deps = _deps()
    namespace = _checkpoint_namespace(deps, collection="general")
    assert namespace == _checkpoint_namespace(_deps(), collection="general")
    assert namespace != _checkpoint_namespace(
        replace(deps, subject_id="authenticated-user-b"), collection="general"
    )
    assert namespace != _checkpoint_namespace(
        replace(deps, tenant_id="tenant-b"), collection="general"
    )
    assert namespace != _checkpoint_namespace(deps, collection="other")
    changed = replace(deps, config=deps.config.model_copy(update={"rag_ollama_model": "changed"}))
    assert namespace != _checkpoint_namespace(changed, collection="general")
    assert "authenticated-user" not in namespace


def test_chat_checkpoint_requires_a_server_resolved_subject() -> None:
    with pytest.raises(ValueError, match="authenticated subject"):
        _checkpoint_namespace(replace(_deps(), subject_id=""), collection="general")

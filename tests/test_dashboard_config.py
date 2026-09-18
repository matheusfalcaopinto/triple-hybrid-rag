from __future__ import annotations

# pyright: reportMissingTypeStubs=false
import sys
import types
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, TypedDict, cast

import fastapi.dependencies.utils as fastapi_utils
import pytest

if TYPE_CHECKING:
    import asyncpg

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
fastapi_utils.ensure_multipart_is_installed = lambda: None

if "openai" not in sys.modules:
    openai_stub = types.ModuleType("openai")

    class APIStatusError(Exception):
        pass

    class AsyncOpenAI:
        pass

    cast(Any, openai_stub).APIStatusError = APIStatusError
    cast(Any, openai_stub).AsyncOpenAI = AsyncOpenAI
    sys.modules["openai"] = openai_stub

if "tenacity" not in sys.modules:
    tenacity_stub = types.ModuleType("tenacity")

    def retry(*args: object, **kwargs: object):
        _ = (args, kwargs)

        def decorator(func: object) -> object:
            return func

        return decorator

    def stop_after_attempt(*args: object, **kwargs: object) -> object:
        _ = (args, kwargs)
        return object()

    def wait_exponential(*args: object, **kwargs: object) -> object:
        _ = (args, kwargs)
        return object()

    class AsyncRetrying:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def __aiter__(self) -> AsyncRetrying:
            return self

        async def __anext__(self) -> object:
            raise StopAsyncIteration

    def retry_if_exception_type(*args: object, **kwargs: object) -> object:
        _ = (args, kwargs)
        return object()

    cast(Any, tenacity_stub).AsyncRetrying = AsyncRetrying
    cast(Any, tenacity_stub).retry = retry
    cast(Any, tenacity_stub).retry_if_exception_type = retry_if_exception_type
    cast(Any, tenacity_stub).stop_after_attempt = stop_after_attempt
    cast(Any, tenacity_stub).wait_exponential = wait_exponential
    sys.modules["tenacity"] = tenacity_stub


class ConfigItem(TypedDict):
    category: str
    type: str
    description: str
    value: object
    min: float
    max: float


class ConfigResponse(TypedDict):
    config: dict[str, ConfigItem]
    categories: list[str]
    audit_history: list[dict[str, object]]


@pytest.mark.asyncio
async def test_api_config_exposes_chunking_and_graph_controls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dashboard.backend import main as dashboard_main
    from triple_hybrid_rag.config import RAGConfig

    monkeypatch.setattr(dashboard_main, "_runtime_config_overrides", {})
    monkeypatch.setattr(dashboard_main, "_get_runtime_settings", lambda: RAGConfig())

    response = cast(ConfigResponse, cast(object, await dashboard_main.get_config()))
    config = response["config"]

    expected_chunking_types = {
        "rag_semantic_chunking_enabled": "boolean",
        "rag_semantic_chunking_strategy": "string",
        "rag_semantic_chunking_min_tokens": "integer",
        "rag_semantic_chunking_max_tokens": "integer",
        "rag_semantic_chunking_sentence_boundary_required": "boolean",
        "rag_semantic_chunking_preserve_code_blocks": "boolean",
        "rag_semantic_chunking_preserve_tables": "boolean",
        "rag_semantic_chunking_embedding_boundary_enabled": "boolean",
        "rag_semantic_chunking_boundary_threshold": "float",
    }
    for key, expected_type in expected_chunking_types.items():
        assert config[key]["category"] == "Chunking"
        assert config[key]["type"] == expected_type

    assert config["rag_semantic_chunking_enabled"]["value"] is False
    assert config["rag_semantic_chunking_embedding_boundary_enabled"]["value"] is False
    assert config["rag_semantic_chunking_boundary_threshold"]["min"] == 0.0
    assert config["rag_semantic_chunking_boundary_threshold"]["max"] == 1.0

    expected_graph_types = {
        "rag_ontology_review_enabled": "boolean",
        "rag_ontology_allowed_entity_types": "array",
        "rag_ontology_allowed_relation_types": "array",
        "rag_ontology_suggestion_confidence_threshold": "float",
        "rag_ontology_unknown_label_policy": "string",
    }
    for key, expected_type in expected_graph_types.items():
        assert config[key]["category"] == "Graph"
        assert config[key]["type"] == expected_type

    assert config["rag_ontology_review_enabled"]["value"] is True
    assert "MATERIAL" in cast(list[str], config["rag_ontology_allowed_entity_types"]["value"])
    assert "SUPPLIES" in cast(list[str], config["rag_ontology_allowed_relation_types"]["value"])
    assert "Chunking" in response["categories"]
    assert "Graph" in response["categories"]


@pytest.mark.asyncio
async def test_api_config_redacts_secret_values_and_credentialed_urls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dashboard.backend import main as dashboard_main
    from triple_hybrid_rag.config import RAGConfig

    raw_jina_key = "jina_super-secret-config-token"
    raw_database_url = "postgresql://postgres:postgres@localhost:54332/rag_db"
    monkeypatch.setattr(dashboard_main, "_runtime_config_overrides", {})
    monkeypatch.setattr(
        dashboard_main,
        "_get_runtime_settings",
        lambda: RAGConfig(jina_api_key=raw_jina_key, database_url=raw_database_url),
    )

    response = cast(ConfigResponse, cast(object, await dashboard_main.get_config()))
    encoded_response = repr(response)

    assert response["config"]["jina_api_key"]["value"] == "<redacted>"
    assert response["config"]["database_url"]["value"] == "<redacted>"
    assert "jina" not in str(response["config"]["jina_api_key"]["value"])
    assert "rag_db" not in str(response["config"]["database_url"]["value"])
    assert raw_jina_key not in encoded_response
    assert raw_database_url not in encoded_response
    assert "postgres:postgres" not in encoded_response


@pytest.mark.asyncio
async def test_api_config_updates_runtime_overrides_without_env_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dashboard.backend import main as dashboard_main
    from triple_hybrid_rag.config import RAGConfig

    persisted: dict[str, object] = {}

    async def fake_persist_runtime_config_overrides(
        pool: object,
        *,
        tenant_id: str,
        overrides: dict[str, object],
        actor: str = "dashboard-admin",
        expires_at: object | None = None,
    ) -> dict[str, object]:
        assert pool is not None
        assert tenant_id == "default"
        assert actor == "dashboard-admin"
        assert expires_at is None
        persisted.update(overrides)
        return {
            "mode": "postgres_runtime_overrides",
            "persisted": True,
            "durable": True,
            "applied": True,
        }

    async def fake_get_runtime_config_audit_history(
        *args: object, **kwargs: object
    ) -> list[object]:
        _ = (args, kwargs)
        return []

    monkeypatch.setattr(dashboard_main, "_runtime_config_overrides", {})
    monkeypatch.setattr(
        dashboard_main,
        "_get_runtime_settings",
        lambda: RAGConfig(rag_embed_provider="local_vrag"),
    )
    monkeypatch.setattr(
        dashboard_main,
        "_persist_runtime_config_overrides",
        fake_persist_runtime_config_overrides,
    )
    monkeypatch.setattr(
        dashboard_main,
        "_get_runtime_config_audit_history",
        fake_get_runtime_config_audit_history,
    )

    class FakeConn:
        async def fetch(self, *_args: object, **_kwargs: object) -> list[object]:
            return []

    class FakePool:
        @asynccontextmanager
        async def acquire(self):
            yield FakeConn()

    response = cast(
        dict[str, object],
        await dashboard_main.update_config(
            dashboard_main.ConfigUpdate(updates={"rag_embed_provider": "jina"}),
            pool=cast("asyncpg.Pool", FakePool()),
        ),
    )
    persistence = cast(dict[str, object], response["persistence"])

    assert response["status"] == "updated"
    assert persistence["env_mutated"] is False
    assert response["updated_keys"] == ["rag_embed_provider"]
    assert response["rejected_keys"] == []
    assert persisted == {"rag_embed_provider": "jina"}
    assert persistence["mode"] == "postgres_runtime_overrides"
    assert persistence["persisted"] is True
    runtime_overrides_key = "_runtime_config_overrides"
    assert getattr(dashboard_main, runtime_overrides_key) == {}


@pytest.mark.asyncio
async def test_provider_readiness_sanitizes_endpoint_and_reports_no_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dashboard.backend import main as dashboard_main

    async def authorized_tenant(*_args: Any, **_kwargs: Any) -> str:
        return "tenant-a"

    async def unavailable_pool() -> None:
        return None

    monkeypatch.setattr(dashboard_main, "_authorized_route_tenant", authorized_tenant)
    monkeypatch.setattr(dashboard_main, "_resolve_db_pool", unavailable_pool)

    response = await dashboard_main.v1_providers_readiness(
        cast(Any, SimpleNamespace(headers={})),
        dashboard_main.ProviderReadinessRequest(
            provider_kind="web_search",
            provider_name="disabled",
            endpoint_url="https://example.test/models?token=raw#frag",
        ),
        db_pool=None,
    )
    readiness = response["readiness"]

    assert readiness["endpoint_url"] == "https://example.test/models"
    assert readiness["persistence"]["persisted"] is False
    assert readiness["persistence"]["reason"] == "persistence_unavailable"


@pytest.mark.asyncio
async def test_active_profile_prefers_latest_llm_row_among_mixed_kinds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dashboard.backend import main as dashboard_main

    now = datetime.now(UTC)
    rows = [
        {
            "id": "11111111-1111-1111-1111-111111111111",
            "tenant_id": "tenant-a",
            "provider_kind": "llm",
            "provider_type": "openai_compatible",
            "provider_name": "openai",
            "is_active": True,
            "deleted_at": None,
            "created_at": now - timedelta(days=2),
            "updated_at": now - timedelta(days=2),
        },
        {
            "id": "22222222-2222-2222-2222-222222222222",
            "tenant_id": "tenant-a",
            "provider_kind": "embedding",
            "provider_type": "ollama",
            "provider_name": "ollama",
            "is_active": True,
            "deleted_at": None,
            "created_at": now - timedelta(hours=1),
            "updated_at": now - timedelta(hours=1),
        },
        {
            "id": "33333333-3333-3333-3333-333333333333",
            "tenant_id": "tenant-a",
            "provider_kind": "llm",
            "provider_type": "ollama",
            "provider_name": "ollama",
            "is_active": True,
            "deleted_at": None,
            "created_at": now - timedelta(minutes=5),
            "updated_at": now - timedelta(minutes=5),
        },
        {
            "id": "44444444-4444-4444-4444-444444444444",
            "tenant_id": "tenant-a",
            "provider_kind": "reranker",
            "provider_type": "local_vrag",
            "provider_name": "local_vrag",
            "is_active": True,
            "deleted_at": None,
            "created_at": now,
            "updated_at": now,
        },
    ]

    class FakeConn:
        def __init__(self) -> None:
            self.calls: list[tuple[str, tuple[Any, ...]]] = []

        async def fetchrow(self, query: str, *params: Any) -> dict[str, Any] | None:
            self.calls.append((query, params))
            tenant_id = params[0]
            provider_kind = params[1] if len(params) > 1 else None
            candidates = [
                row
                for row in rows
                if row["tenant_id"] == tenant_id
                and row["deleted_at"] is None
                and row["is_active"]
                and (provider_kind is None or row["provider_kind"] == provider_kind)
            ]
            candidates.sort(key=lambda row: (row["updated_at"], row["created_at"]), reverse=True)
            return candidates[0] if candidates else None

    class FakePool:
        def __init__(self) -> None:
            self.conn = FakeConn()

        @asynccontextmanager
        async def acquire(self):
            yield self.conn

    pool = FakePool()
    profile = await dashboard_main._active_profile(pool, "tenant-a", provider_kind="llm")

    assert profile is not None
    assert profile["id"] == "33333333-3333-3333-3333-333333333333"
    assert profile["provider_kind"] == "llm"
    assert pool.conn.calls[0][1] == ("tenant-a", "llm")


@pytest.mark.asyncio
async def test_generate_answer_uses_llm_profile_provider_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import triple_hybrid_rag.providers as providers
    from dashboard.backend import main as dashboard_main

    profile = {
        "id": "55555555-5555-5555-5555-555555555555",
        "tenant_id": "tenant-a",
        "provider_kind": "llm",
        "provider_type": "openai_compatible",
        "provider_name": "openai_compatible",
        "base_url": "https://profile.example.test/v1",
        "model": "profile-chat",
        "config": {"temperature": 0.1},
        "is_active": True,
        "deleted_at": None,
        "readiness_status": "ready",
        "readiness_checked_at": datetime.now(UTC),
        "has_api_key": False,
        "secret_ciphertext": None,
    }
    captured: dict[str, Any] = {}

    class FakeProvider:
        async def generate(
            self, prompt: str, *, tenant_id: str, context: tuple[str, ...] = ()
        ) -> str:
            captured["generate"] = {
                "prompt": prompt,
                "tenant_id": tenant_id,
                "context": context,
            }
            return "profile answer"

    async def fake_active_profile(*args: Any, **kwargs: Any) -> dict[str, Any] | None:
        _ = (args, kwargs)
        return profile

    def fake_create_llm_provider_for_profile(**kwargs: Any) -> FakeProvider:
        captured["factory"] = kwargs
        return FakeProvider()

    monkeypatch.setattr(dashboard_main, "_active_profile", fake_active_profile)
    monkeypatch.setattr(dashboard_main, "_profile_is_fresh", lambda _profile: True)
    monkeypatch.setattr(
        providers, "create_llm_provider_for_profile", fake_create_llm_provider_for_profile
    )

    (
        answer,
        provider_info,
        generation,
        answer_status,
        generation_status,
        verification,
    ) = await dashboard_main._generate_answer(
        dashboard_main.get_settings(),
        dashboard_main.DashboardRetrievalRequest(
            query="What changed?",
            tenant_id="tenant-a",
            collection="general",
            top_k=3,
        ),
        SimpleNamespace(metadata={"citations": [], "context_pack": []}, results=[]),
        db_pool=None,
    )

    assert answer == "profile answer"
    assert provider_info["provider_name"] == "openai"
    assert provider_info["provider_type"] == "openai_compatible"
    assert provider_info["provider_kind"] == "llm"
    assert captured["factory"]["provider_name"] == "openai"
    assert captured["factory"]["provider_type"] == "openai_compatible"
    assert captured["factory"]["provider_kind"] == "llm"
    assert captured["generate"]["tenant_id"] == "tenant-a"
    assert generation["generation_status"] == "succeeded"
    assert answer_status == "generated"
    assert generation_status == "succeeded"
    assert verification == "verified"

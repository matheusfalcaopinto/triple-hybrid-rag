from __future__ import annotations

# pyright: reportMissingTypeStubs=false
import sys
import types
from pathlib import Path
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
    ) -> None:
        assert pool is not None
        assert tenant_id == "default"
        assert actor == "dashboard-admin"
        assert expires_at is None
        persisted.update(overrides)

    async def fake_get_runtime_config_audit_history(*args: object, **kwargs: object) -> list[object]:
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

    response = cast(
        dict[str, object],
        await dashboard_main.update_config(
            dashboard_main.ConfigUpdate(updates={"rag_embed_provider": "jina"}),
            pool=cast("asyncpg.Pool", object()),
        ),
    )
    persistence = cast(dict[str, object], response["persistence"])

    assert response["status"] == "updated"
    assert persistence["env_mutated"] is False
    assert response["updated_keys"] == ["rag_embed_provider"]
    assert response["rejected_keys"] == []
    assert persisted == {"rag_embed_provider": "jina"}
    runtime_overrides_key = "_runtime_config_overrides"
    assert getattr(dashboard_main, runtime_overrides_key) == {"rag_embed_provider": "jina"}

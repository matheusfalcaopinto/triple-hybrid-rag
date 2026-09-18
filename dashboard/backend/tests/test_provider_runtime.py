"""Dashboard provider runtime resolver tests."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import pytest
from fastapi import HTTPException

from dashboard.backend.provider_runtime import (
    hydrate_effective_provider_profiles,
    resolve_dashboard_llm_factory,
)
from triple_hybrid_rag.agents.execution_binding import configuration_fingerprint
from triple_hybrid_rag.config import RAGConfig


class _ProfileConn:
    def __init__(self, rows: list[dict[str, Any]] | None = None, *, fail: bool = False) -> None:
        self.rows = rows or []
        self.fail = fail
        self.queries: list[tuple[str, tuple[Any, ...]]] = []

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        self.queries.append((query, args))
        if self.fail:
            raise RuntimeError("injected profile lookup failure")
        tenant_id = str(args[0])
        provider_kind = str(args[1]) if len(args) > 1 else "llm"
        for row in self.rows:
            if (
                row.get("tenant_id") == tenant_id
                and row.get("deleted_at") is None
                and row.get("is_active") is True
                and row.get("provider_kind") == provider_kind
            ):
                return row
        return None


class _ProfilePool:
    def __init__(self, conn: _ProfileConn) -> None:
        self.conn = conn

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[_ProfileConn]:
        yield self.conn


def _profile_row(**overrides: Any) -> dict[str, Any]:
    now = datetime.now(UTC)
    row: dict[str, Any] = {
        "id": "00000000-0000-0000-0000-000000000101",
        "tenant_id": "tenant-a",
        "provider_type": "openai_compatible",
        "provider_name": "runtime-profile",
        "provider_kind": "llm",
        "base_url": "https://llm.example.test/v1",
        "model": "profile-model",
        "config": {"temperature": 0, "api_key": "must-not-forward"},
        "has_api_key": False,
        "api_key": None,
        "secret_ciphertext": None,
        "is_active": True,
        "readiness_status": "ready",
        "readiness_checked_at": now,
        "readiness_payload": {"ready": True, "details": {"contract_probe": {"ready": True}}},
        "created_at": now,
        "updated_at": now,
        "deleted_at": None,
    }
    row.update(overrides)
    return row


@pytest.mark.asyncio
async def test_resolve_dashboard_llm_factory_uses_fresh_active_llm_profile() -> None:
    config = cast(Any, RAGConfig)(
        _env_file=None, rag_llm_provider="ollama", rag_ollama_model="base-model"
    )
    pool = _ProfilePool(_ProfileConn([_profile_row()]))
    created: list[dict[str, Any]] = []

    def provider_factory(**kwargs: Any) -> object:
        created.append(kwargs)
        return {"provider": kwargs["provider_name"], "model": kwargs["model"]}

    factory = await resolve_dashboard_llm_factory(
        config=config,
        tenant_id="tenant-a",
        pool=pool,
        provider_factory=provider_factory,
    )

    provider = factory(
        config=cast(Any, RAGConfig)(_env_file=None, rag_llm_provider="fake"), tenant_id="tenant-a"
    )

    assert provider == {"provider": "openai", "model": "profile-model"}
    assert created[0]["config"] is config
    assert created[0]["tenant_id"] == "tenant-a"
    assert created[0]["provider_kind"] == "llm"
    assert created[0]["api_key"] is None
    assert created[0]["profile_config"] == {"temperature": 0}


@pytest.mark.asyncio
async def test_resolve_dashboard_llm_factory_ignores_active_embedding_profile() -> None:
    config = cast(Any, RAGConfig)(
        _env_file=None, rag_llm_provider="ollama", rag_ollama_model="base-model"
    )
    pool = _ProfilePool(
        _ProfileConn([_profile_row(provider_kind="embedding", model="embedding-model")])
    )
    default_calls: list[dict[str, Any]] = []

    def default_provider_factory(**kwargs: Any) -> object:
        default_calls.append(kwargs)
        return {"provider": "default"}

    factory = await resolve_dashboard_llm_factory(
        config=config,
        tenant_id="tenant-a",
        pool=pool,
        default_provider_factory=default_provider_factory,
    )

    assert factory(tenant_id="tenant-a") == {"provider": "default"}
    assert default_calls[0]["config"] is config
    assert default_calls[0]["tenant_id"] == "tenant-a"


@pytest.mark.asyncio
async def test_resolve_dashboard_llm_factory_fails_on_stale_active_profile() -> None:
    config = cast(Any, RAGConfig)(_env_file=None)
    pool = _ProfilePool(
        _ProfileConn([_profile_row(readiness_checked_at=datetime.now(UTC) - timedelta(minutes=16))])
    )

    with pytest.raises(HTTPException) as exc_info:
        await resolve_dashboard_llm_factory(config=config, tenant_id="tenant-a", pool=pool)

    assert exc_info.value.status_code == 503
    assert cast(dict[str, Any], exc_info.value.detail)["reason"] == "profile_readiness_not_fresh"


@pytest.mark.parametrize(
    "checked_at",
    ["not-a-timestamp", 1, {}, datetime.now(UTC) + timedelta(days=1)],
)
async def test_invalid_or_future_readiness_requires_a_new_probe(checked_at: Any) -> None:
    from dashboard.backend.main import _profile_is_fresh

    assert _profile_is_fresh(_profile_row(readiness_checked_at=checked_at)) is False
    pool = _ProfilePool(_ProfileConn([_profile_row(readiness_checked_at=checked_at)]))
    with pytest.raises(HTTPException) as exc_info:
        await resolve_dashboard_llm_factory(
            config=cast(Any, RAGConfig)(_env_file=None), tenant_id="tenant-a", pool=pool
        )
    assert exc_info.value.status_code == 503
    assert cast(dict[str, Any], exc_info.value.detail)["reason"] == "profile_readiness_not_fresh"


@pytest.mark.parametrize(
    "payload", [None, {}, {"ready": True}, {"details": {"contract_probe": {"ready": "true"}}}]
)
async def test_active_legacy_readiness_fails_before_provider_creation(payload: Any) -> None:
    profile = _profile_row(readiness_payload=payload)
    config = cast(Any, RAGConfig)(_env_file=None)
    calls: list[Any] = []
    with pytest.raises(HTTPException) as exc_info:
        await resolve_dashboard_llm_factory(
            config=config,
            tenant_id="tenant-a",
            pool=_ProfilePool(_ProfileConn([profile])),
            provider_factory=lambda **kwargs: calls.append(kwargs),
        )
    assert exc_info.value.status_code == 503
    assert cast(dict[str, Any], exc_info.value.detail)["reason"] == "profile_readiness_not_fresh"
    assert calls == []
    with pytest.raises(HTTPException) as hydrate_error:
        await hydrate_effective_provider_profiles(
            config, _ProfilePool(_ProfileConn([profile])), "tenant-a"
        )
    assert hydrate_error.value.status_code == 503


@pytest.mark.asyncio
async def test_resolve_dashboard_llm_factory_fails_when_encrypted_secret_unavailable() -> None:
    config = cast(Any, RAGConfig)(_env_file=None, provider_secret_key="")
    pool = _ProfilePool(
        _ProfileConn([_profile_row(has_api_key=True, secret_ciphertext="encrypted-secret")])
    )

    with pytest.raises(HTTPException) as exc_info:
        await resolve_dashboard_llm_factory(config=config, tenant_id="tenant-a", pool=pool)

    assert exc_info.value.status_code == 503
    assert cast(dict[str, Any], exc_info.value.detail)["reason"] == "provider_secret_unavailable"


@pytest.mark.asyncio
async def test_resolve_dashboard_llm_factory_fails_closed_on_profile_lookup_error() -> None:
    config = cast(Any, RAGConfig)(_env_file=None, rag_llm_provider="ollama")
    pool = _ProfilePool(_ProfileConn(fail=True))
    called = False

    def default_provider_factory(**_kwargs: Any) -> object:
        nonlocal called
        called = True
        return object()

    with pytest.raises(HTTPException) as exc_info:
        await resolve_dashboard_llm_factory(
            config=config,
            tenant_id="tenant-a",
            pool=pool,
            default_provider_factory=default_provider_factory,
        )

    assert exc_info.value.status_code == 503
    assert cast(dict[str, Any], exc_info.value.detail)["reason"] == "provider_profiles_unavailable"
    assert called is False


@pytest.mark.asyncio
async def test_resolve_dashboard_llm_factory_rejects_cross_tenant_reuse() -> None:
    config = cast(Any, RAGConfig)(_env_file=None)
    pool = _ProfilePool(_ProfileConn([_profile_row()]))

    factory = await resolve_dashboard_llm_factory(
        config=config,
        tenant_id="tenant-a",
        pool=pool,
        provider_factory=lambda **_kwargs: object(),
    )

    with pytest.raises(ValueError, match="tenant"):
        factory(tenant_id="tenant-b")


@pytest.mark.asyncio
async def test_hydrate_effective_provider_profiles_applies_active_embedding_rerank_and_llm() -> (
    None
):
    now = datetime.now(UTC)
    config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_embed_provider="jina",
        jina_embed_model="override-embed",
        rag_rerank_provider="local",
        rag_rerank_model="override-rerank",
        rag_llm_provider="ollama",
        rag_ollama_model="override-chat",
        local_vrag_api_base="https://base-local-vrag.example.test",
    )
    rows = [
        _profile_row(
            id="00000000-0000-0000-0000-000000000201",
            provider_kind="embedding",
            provider_type="ollama",
            provider_name="ollama",
            base_url="http://127.0.0.1:11435",
            model="nomic-embed-text",
            dimensions=768,
            readiness_checked_at=now,
        ),
        _profile_row(
            id="00000000-0000-0000-0000-000000000202",
            provider_kind="reranker",
            provider_type="local_vrag",
            provider_name="local_vrag",
            base_url="https://127.0.0.1:9444",
            model="rerank-profile",
            top_n=7,
            readiness_checked_at=now,
        ),
        _profile_row(
            id="00000000-0000-0000-0000-000000000203",
            provider_kind="llm",
            provider_type="openai_compatible",
            provider_name="openai_compatible",
            base_url="http://127.0.0.1:9999/v1",
            model="chat-profile",
            readiness_checked_at=now,
        ),
    ]

    hydrated = await hydrate_effective_provider_profiles(
        config, _ProfilePool(_ProfileConn(rows)), "tenant-a"
    )

    assert hydrated.rag_embed_provider == "ollama"
    assert hydrated.rag_ollama_embed_model == "nomic-embed-text"
    assert hydrated.rag_embed_model == "nomic-embed-text"
    assert hydrated.rag_embed_dim_store == 768
    assert hydrated.rag_ollama_base_url == "http://127.0.0.1:11435"
    assert hydrated.rag_rerank_provider == "local_vrag"
    assert hydrated.rag_rerank_model == "rerank-profile"
    assert hydrated.rag_rerank_api_base == "https://127.0.0.1:9444"
    assert hydrated.local_vrag_api_base == "https://base-local-vrag.example.test"
    assert hydrated.rag_llm_provider == "openai"
    assert hydrated.openai_model == "chat-profile"
    assert hydrated.openai_base_url == "http://127.0.0.1:9999/v1"
    assert configuration_fingerprint(hydrated) != configuration_fingerprint(config)


@pytest.mark.asyncio
async def test_hydrate_effective_provider_profiles_applies_active_ocr_profile_model() -> None:
    now = datetime.now(UTC)
    config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_ocr_provider="local_vrag",
        rag_ocr_model="base-ocr-model",
        rag_embed_model="base-embed-model",
        local_vrag_api_base="https://base-local-vrag.example.test",
    )
    rows = [
        _profile_row(
            id="00000000-0000-0000-0000-000000000204",
            provider_kind="ocr",
            provider_type="local_vrag",
            provider_name="local_vrag",
            base_url="https://ocr-profile.example.test/v1",
            model="profile-ocr-model",
            readiness_checked_at=now,
        ),
    ]

    hydrated = await hydrate_effective_provider_profiles(
        config, _ProfilePool(_ProfileConn(rows)), "tenant-a", provider_kinds=("ocr",)
    )

    assert hydrated.rag_ocr_provider == "local_vrag"
    assert hydrated.rag_ocr_model == "profile-ocr-model"
    assert hydrated.rag_ocr_api_base == "https://ocr-profile.example.test/v1"
    assert hydrated.local_vrag_api_base == "https://base-local-vrag.example.test"
    assert hydrated.rag_embed_model == "base-embed-model"
    assert config.rag_ocr_model == "base-ocr-model"
    assert config.local_vrag_api_base == "https://base-local-vrag.example.test"


@pytest.mark.asyncio
async def test_hydrate_effective_provider_profiles_keeps_local_vrag_kind_endpoints_distinct() -> (
    None
):
    from triple_hybrid_rag.core.local_vrag_embedder import LocalVisualRAGEmbedder
    from triple_hybrid_rag.core.local_vrag_ocr import LocalVisualRAGOCR
    from triple_hybrid_rag.core.local_vrag_reranker import LocalVisualRAGReranker

    now = datetime.now(UTC)
    config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_embed_provider="local_vrag",
        rag_embed_model="base-embed-model",
        rag_embed_dim_store=128,
        rag_rerank_provider="local_vrag",
        rag_rerank_model="base-rerank-model",
        rag_ocr_provider="local_vrag",
        rag_ocr_model="base-ocr-model",
        local_vrag_api_base="https://legacy-shared.example.test",
    )
    rows = [
        _profile_row(
            id="00000000-0000-0000-0000-000000000205",
            provider_kind="embedding",
            provider_type="local_vrag",
            provider_name="local_vrag",
            base_url="https://embed-profile.example.test/v1",
            model="profile-embed-model",
            dimensions=768,
            readiness_checked_at=now,
        ),
        _profile_row(
            id="00000000-0000-0000-0000-000000000206",
            provider_kind="reranker",
            provider_type="local_vrag",
            provider_name="local_vrag",
            base_url="https://rerank-profile.example.test/v1",
            model="profile-rerank-model",
            readiness_checked_at=now,
        ),
        _profile_row(
            id="00000000-0000-0000-0000-000000000207",
            provider_kind="ocr",
            provider_type="local_vrag",
            provider_name="local_vrag",
            base_url="https://ocr-profile.example.test/v1",
            model="profile-ocr-model",
            readiness_checked_at=now,
        ),
    ]

    hydrated = await hydrate_effective_provider_profiles(
        config,
        _ProfilePool(_ProfileConn(rows)),
        "tenant-a",
        provider_kinds=("embedding", "ocr", "reranker"),
    )

    assert hydrated.local_vrag_api_base == "https://legacy-shared.example.test"
    assert hydrated.rag_embed_api_base == "https://embed-profile.example.test/v1"
    assert hydrated.rag_rerank_api_base == "https://rerank-profile.example.test/v1"
    assert hydrated.rag_ocr_api_base == "https://ocr-profile.example.test/v1"

    embedder = LocalVisualRAGEmbedder(hydrated)
    reranker = LocalVisualRAGReranker(hydrated)
    ocr = LocalVisualRAGOCR(hydrated)

    assert embedder.api_base == "https://embed-profile.example.test"
    assert embedder.model == "profile-embed-model"
    assert embedder.storage_dimensions == 768
    assert reranker.api_base == "https://rerank-profile.example.test"
    assert reranker.model == "profile-rerank-model"
    assert ocr.api_base == "https://ocr-profile.example.test"
    assert ocr.model == "profile-ocr-model"
    assert config.local_vrag_api_base == "https://legacy-shared.example.test"


@pytest.mark.asyncio
async def test_hydrate_effective_provider_profiles_local_vrag_llm_keeps_shared_base_for_implicit_clients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RAG_EMBED_API_BASE", raising=False)
    monkeypatch.delenv("RAG_RERANK_API_BASE", raising=False)
    monkeypatch.delenv("RAG_OCR_API_BASE", raising=False)
    from triple_hybrid_rag.core.local_vrag_embedder import LocalVisualRAGEmbedder
    from triple_hybrid_rag.core.local_vrag_ocr import LocalVisualRAGOCR
    from triple_hybrid_rag.core.local_vrag_reranker import LocalVisualRAGReranker

    now = datetime.now(UTC)
    config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_config_toml_path="",
        rag_llm_provider="local_vrag",
        local_vrag_llm_model="base-local-chat",
        openai_base_url="https://base-chat.example.test/v1",
        rag_embed_provider="local_vrag",
        rag_rerank_provider="local_vrag",
        rag_ocr_provider="local_vrag",
        local_vrag_api_base="https://legacy-shared.example.test",
    )
    rows = [
        _profile_row(
            id="00000000-0000-0000-0000-000000000208",
            provider_kind="llm",
            provider_type="local_vrag",
            provider_name="local_vrag",
            base_url="https://llm-profile.example.test/v1",
            model="profile-local-chat",
            readiness_checked_at=now,
        ),
    ]

    hydrated = await hydrate_effective_provider_profiles(
        config,
        _ProfilePool(_ProfileConn(rows)),
        "tenant-a",
        provider_kinds=("llm",),
    )

    assert hydrated.local_vrag_llm_model == "profile-local-chat"
    assert hydrated.openai_base_url == "https://llm-profile.example.test/v1"
    assert hydrated.local_vrag_api_base == "https://legacy-shared.example.test"
    assert LocalVisualRAGEmbedder(hydrated).api_base == "https://legacy-shared.example.test"
    assert LocalVisualRAGReranker(hydrated).api_base == "https://legacy-shared.example.test"
    assert LocalVisualRAGOCR(hydrated).api_base == "https://legacy-shared.example.test"
    assert config.local_vrag_api_base == "https://legacy-shared.example.test"


@pytest.mark.asyncio
async def test_hydrate_effective_provider_profiles_fails_closed_on_stale_active_profile() -> None:
    config = cast(Any, RAGConfig)(_env_file=None, rag_embed_provider="local_vrag")
    stale = _profile_row(
        provider_kind="embedding",
        provider_type="ollama",
        provider_name="ollama",
        model="nomic-embed-text",
        dimensions=768,
        readiness_checked_at=datetime.now(UTC) - timedelta(minutes=16),
    )

    with pytest.raises(HTTPException) as exc_info:
        await hydrate_effective_provider_profiles(
            config, _ProfilePool(_ProfileConn([stale])), "tenant-a"
        )

    assert exc_info.value.status_code == 503
    assert cast(dict[str, Any], exc_info.value.detail) == {
        "reason": "profile_readiness_not_fresh",
        "provider_kind": "embedding",
    }


@pytest.mark.asyncio
async def test_hydrate_effective_provider_profiles_fails_closed_on_lookup_error() -> None:
    config = cast(Any, RAGConfig)(_env_file=None, rag_embed_provider="local_vrag")

    with pytest.raises(HTTPException) as exc_info:
        await hydrate_effective_provider_profiles(
            config, _ProfilePool(_ProfileConn(fail=True)), "tenant-a"
        )

    assert exc_info.value.status_code == 503
    assert cast(dict[str, Any], exc_info.value.detail)["reason"] == "provider_profiles_unavailable"

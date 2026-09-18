"""Grounded answer synthesis tests for the versioned query API."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import uuid
from contextlib import AbstractAsyncContextManager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.policy import TenantPolicyService
from triple_hybrid_rag.types import QueryPlan, RetrievalResult, SearchChannel, SearchResult

TENANT_HEADERS = {
    "X-Tenant-ID": "tenant-a",
    "X-Subject-ID": "alice",
    "X-Subject-Tenants": "tenant-a",
}
FOREIGN_TENANT_HEADERS = {
    "X-Tenant-ID": "tenant-b",
    "X-Subject-ID": "bob",
    "X-Subject-Tenants": "tenant-b",
}


class _FakeEncoding:
    def encode(self, text: str) -> list[str]:
        return text.split()


def _install_optional_dependency_stubs() -> None:
    if "tiktoken" not in sys.modules:
        fake_tiktoken = ModuleType("tiktoken")
        fake_tiktoken_any = cast(Any, fake_tiktoken)
        fake_tiktoken_any.encoding_for_model = lambda _model: _FakeEncoding()
        fake_tiktoken_any.get_encoding = lambda _encoding: _FakeEncoding()
        sys.modules["tiktoken"] = fake_tiktoken
    if "python_multipart" not in sys.modules:
        fake_python_multipart = ModuleType("python_multipart")
        cast(Any, fake_python_multipart).__version__ = "0.0.13"
        sys.modules["python_multipart"] = fake_python_multipart


def _load_dashboard_main() -> ModuleType:
    _install_optional_dependency_stubs()
    module_path = Path(__file__).resolve().parents[1] / "main.py"
    spec = importlib.util.spec_from_file_location(
        "dashboard_query_answer_synthesis_under_test", module_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.app.state.allow_header_auth_fallback = True
    return module


class FakeConnection:
    def __init__(self) -> None:
        self.execute_calls: list[tuple[Any, ...]] = []
        self.profile_rows: list[dict[str, Any]] = []

    async def execute(self, *args: Any) -> str:
        self.execute_calls.append(args)
        return "INSERT 0 1"

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        if "rag_llm_provider_profiles" not in query:
            return []
        tenant_id = str(args[0]) if args else ""
        rows = [
            dict(row)
            for row in self.profile_rows
            if row.get("tenant_id") == tenant_id and row.get("deleted_at") is None
        ]
        return sorted(
            rows, key=lambda row: (not bool(row.get("is_active")), str(row.get("created_at")))
        )

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        rows = await self.fetch(query, *args)
        kind = args[1] if len(args) > 1 else None
        active = [
            row
            for row in rows
            if row.get("is_active") and (kind is None or row.get("provider_kind") == kind)
        ]
        active.sort(
            key=lambda row: (str(row.get("updated_at", "")), str(row.get("created_at", ""))),
            reverse=True,
        )
        return active[0] if active else None


class FakeAcquire(AbstractAsyncContextManager[FakeConnection]):
    def __init__(self, connection: FakeConnection) -> None:
        self.connection = connection

    async def __aenter__(self) -> FakeConnection:
        return self.connection

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        return None


class FakePool:
    def __init__(self) -> None:
        self.connection = FakeConnection()

    def acquire(self) -> FakeAcquire:
        return FakeAcquire(self.connection)

    def seed_profile(self, profile: dict[str, Any]) -> None:
        self.connection.profile_rows.append(dict(profile))


class FakeRetrievalService:
    def __init__(self) -> None:
        self.requests: list[Any] = []
        self.close_calls = 0

    async def retrieve(self, request: Any) -> RetrievalResult:
        self.requests.append(request)
        chunk_id = uuid.UUID("00000000-0000-0000-0000-000000000041")
        result = SearchResult(
            chunk_id=chunk_id,
            occurrence_id=uuid.UUID("00000000-0000-0000-0000-000000000043"),
            parent_id=chunk_id,
            document_id=uuid.UUID("00000000-0000-0000-0000-000000000042"),
            text="Refunds require a receipt within 30 days.",
            semantic_score=0.9,
            rrf_score=0.8,
            rerank_score=0.7,
            final_score=0.7,
            source_channel=SearchChannel.SEMANTIC,
            metadata={"tenant_id": "tenant-a", "evidence_id": "evidence-1"},
        )
        return RetrievalResult(
            query=request.query,
            query_plan=QueryPlan(original_query=request.query),
            results=[result],
            semantic_results=[result],
            metadata={
                "trace_id": "trace-answer",
                "trace": {
                    "stages": ["policy", "semantic"],
                    "timings_ms": {"policy": 1.0, "semantic": 2.0},
                    "channel_counts": {"semantic": 1, "lexical": 0, "graph": 0},
                    "route_policy": {
                        "tenant_id": "tenant-a",
                        "collection": request.collection or "general",
                        "runtime_budget": {"allowed": True},
                    },
                },
                "context_pack": [
                    {
                        "rank": 1,
                        "chunk_id": str(chunk_id),
                        "text": "Refunds require a receipt within 30 days.",
                    }
                ],
                "evidence": {
                    "evidence-1": {
                        "evidence_id": "evidence-1",
                        "tenant_id": "tenant-a",
                        "owner_type": "chunk",
                        "owner_id": str(chunk_id),
                        "document_id": "00000000-0000-0000-0000-000000000042",
                        "chunk_id": str(chunk_id),
                        "span_offsets": {
                            "page_start": 1,
                            "page_end": 1,
                            "char_start": 0,
                            "char_end": 39,
                        },
                        "weight": 0.7,
                        "extractor_id": "test",
                        "model_id": "test",
                        "provider": "semantic",
                        "provider_version": "1",
                        "citation_label": "[c1]",
                        "created_at": "2026-04-29T12:00:00",
                        "metadata": {"span_text": "Refunds require a receipt within 30 days."},
                    }
                },
                "citations": [
                    {
                        "citation_id": "citation-1",
                        "tenant_id": "tenant-a",
                        "label": "[c1]",
                        "evidence_links": [
                            {
                                "evidence_id": "evidence-1",
                                "tenant_id": "tenant-a",
                                "owner_type": "chunk",
                                "owner_id": str(chunk_id),
                                "document_id": "00000000-0000-0000-0000-000000000042",
                                "chunk_id": str(chunk_id),
                                "span_offsets": {
                                    "page_start": 1,
                                    "page_end": 1,
                                    "char_start": 0,
                                    "char_end": 39,
                                },
                                "weight": 0.7,
                                "extractor_id": "test",
                                "model_id": "test",
                                "provider": "semantic",
                                "provider_version": "1",
                                "citation_label": "[c1]",
                                "created_at": "2026-04-29T12:00:00",
                                "metadata": {
                                    "span_text": "Refunds require a receipt within 30 days."
                                },
                            }
                        ],
                        "document_id": "00000000-0000-0000-0000-000000000042",
                        "chunk_id": str(chunk_id),
                        "page_range": {"page_start": 1, "page_end": 1},
                        "quoted_text": "Refunds require a receipt within 30 days.",
                        "created_at": "2026-04-29T12:00:00",
                        "metadata": {"evidence_ids": ["evidence-1"]},
                    }
                ],
                "source_spans": {
                    "evidence-1": {
                        "tenant_id": "tenant-a",
                        "document_id": "00000000-0000-0000-0000-000000000042",
                        "chunk_id": str(chunk_id),
                        "span_offsets": {
                            "page_start": 1,
                            "page_end": 1,
                            "char_start": 0,
                            "char_end": 39,
                        },
                        "text": "Refunds require a receipt within 30 days.",
                        "content_hash": None,
                        "metadata": {},
                    }
                },
                "verification_status": "citations_ready",
                "query_trace": {"trace_id": "trace-answer", "steps": [], "metadata": {}},
            },
        )

    async def close(self) -> None:
        self.close_calls += 1


class RecordingLLMProvider:
    def __init__(
        self, answer: str = "Refunds require a receipt [c1] and manager approval [c99]"
    ) -> None:
        self.answer = answer
        self.prompts: list[str] = []
        self.contexts: list[list[str]] = []
        self.close_calls = 0
        self.tenant_id = ""

    async def generate(self, prompt: str, *, tenant_id: str, context: list[str]) -> str:
        self.tenant_id = tenant_id
        self.prompts.append(prompt)
        self.contexts.append(context)
        return self.answer

    async def close(self) -> None:
        self.close_calls += 1


class FailingLLMProvider:
    async def generate(self, prompt: str, *, tenant_id: str, context: list[str]) -> str:
        del prompt, tenant_id, context
        raise RuntimeError("provider unavailable")

    async def close(self) -> None:
        return None


class SlowLLMProvider:
    def __init__(self) -> None:
        self.close_calls: int = 0

    async def generate(self, prompt: str, *, tenant_id: str, context: list[str]) -> str:
        del prompt, tenant_id, context
        await asyncio.sleep(1.0)
        return "Refunds require a receipt [c1]"

    async def close(self) -> None:
        self.close_calls += 1


def _configure_app(
    monkeypatch: Any,
    main_module: Any,
    pool: FakePool,
    service: FakeRetrievalService,
    config: RAGConfig,
    tenant_configs: dict[str, dict[str, Any]] | None = None,
) -> None:
    monkeypatch.setattr(main_module, "get_settings", lambda: config)
    cast(Any, main_module)._policy_service = TenantPolicyService(
        config=config,
        tenant_configs=tenant_configs or {"default": {}, "tenant-a": {}},
    )
    main_module.app.dependency_overrides[main_module.get_db_pool] = lambda: pool
    monkeypatch.setattr(main_module, "create_retrieval_service", lambda **_kwargs: service)


def _clear_app(main_module: Any) -> None:
    main_module.app.dependency_overrides.clear()
    cast(Any, main_module)._policy_service = None
    cast(Any, main_module)._runtime_config_overrides.clear()


def _profile_row(
    *,
    tenant_id: str = "tenant-a",
    profile_id: str = "00000000-0000-0000-0000-000000000101",
    provider_type: str = "local_vrag",
    model: str = "profile-chat",
    base_url: str = "https://localhost:8087/v1",
    is_active: bool = True,
    readiness_status: str = "ready",
    readiness_checked_at: datetime | None = None,
    has_api_key: bool = False,
    secret_ciphertext: str | None = None,
) -> dict[str, Any]:
    now = datetime.now(UTC)
    return {
        "id": profile_id,
        "tenant_id": tenant_id,
        "provider_type": provider_type,
        "provider_kind": "llm",
        "display_name": "Runtime Profile",
        "base_url": base_url,
        "model": model,
        "config": {},
        "has_api_key": has_api_key,
        "secret_updated_at": now if has_api_key else None,
        "is_active": is_active,
        "readiness_status": readiness_status,
        "readiness_checked_at": readiness_checked_at or now,
        "readiness_payload": {"ready": True, "details": {"contract_probe": {"ready": True}}},
        "created_at": now,
        "updated_at": now,
        "deleted_at": None,
        "secret_ciphertext": secret_ciphertext,
        "source": "dashboard",
    }


def test_answer_context_pack_is_bounded_without_mutating_retrieval_metadata() -> None:
    main = _load_dashboard_main()
    context_pack = [
        {"rank": 1, "text": "A" * 24, "evidence_id": "evidence-1"},
        {"rank": 2, "text": "B" * 24, "evidence_id": "evidence-2"},
    ]

    bounded = main._bounded_answer_context_pack(context_pack, max_tokens=4)

    assert sum(len(item["text"]) for item in bounded) <= 16
    assert bounded[0]["evidence_id"] == "evidence-1"
    assert bounded[1]["evidence_id"] == "evidence-2"
    assert context_pack[0]["text"] == "A" * 24
    assert context_pack[1]["text"] == "B" * 24


def test_v1_query_returns_retrieval_only_when_llm_unconfigured(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    service = FakeRetrievalService()
    _configure_app(
        monkeypatch,
        main,
        pool,
        service,
        RAGConfig(default_tenant_id="default", rag_llm_provider=""),
    )

    try:
        response = TestClient(main.app).post(
            "/v1/query", json={"query": "What is the refund rule?"}, headers=TENANT_HEADERS
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == ""
    assert body["answer_status"] == "retrieval_only"
    assert body["generation_status"] == "not_run"
    assert body["verification_status"] == "not_run"
    assert body["answer_provider"] == {
        "provider_name": None,
        "model": None,
        "configured": False,
    }
    assert body["metadata"]["answer_generation"]["generation_status"] == "not_run"
    assert body["metadata"]["answer_generation"]["reason"] == "llm_unconfigured"
    assert body["metadata"]["answer_generation"]["ran"] is False


def test_canonical_query_uses_effective_tenant_config_and_server_subject(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool, service = FakePool(), FakeRetrievalService()
    base = cast(Any, RAGConfig)(_env_file=None, rag_config_toml_path="", rag_llm_provider="")
    effective = base.model_copy(update={"rag_semantic_enabled": False})
    _configure_app(monkeypatch, main, pool, service, base)
    calls: list[dict[str, Any]] = []

    @main.app.middleware("http")
    async def trusted_auth_fixture(request: Any, call_next: Any) -> Any:
        request.state.auth_user = SimpleNamespace(user_id="trusted-server-user")
        return await call_next(request)

    async def effective_config(
        actual_pool: Any, tenant_id: str, *, provider_kinds: Any = ()
    ) -> RAGConfig:
        assert actual_pool is pool
        assert tenant_id == "tenant-a"
        assert provider_kinds is None
        return cast(RAGConfig, effective)

    def service_factory(**kwargs: Any) -> FakeRetrievalService:
        calls.append(kwargs)
        return service

    monkeypatch.setattr(main, "_effective_tenant_config", effective_config)
    monkeypatch.setattr(main, "create_retrieval_service", service_factory)
    try:
        response = TestClient(main.app).post(
            "/v1/query",
            json={"query": "refund rule"},
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)
    assert response.status_code == 200
    assert calls[0]["config"] is effective
    assert service.requests[0].subject.subject_id == "trusted-server-user"
    assert service.requests[0].subject.allowed_tenant_ids == ("tenant-a",)


def test_profile_lookup_failure_never_selects_legacy_provider(monkeypatch: Any) -> None:
    main = _load_dashboard_main()

    class BrokenConnection(FakeConnection):
        async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
            raise RuntimeError("synthetic profile lookup failure")

    pool = FakePool()
    pool.connection = BrokenConnection()
    with pytest.raises(HTTPException) as error:
        asyncio.run(main._active_profile(pool, "tenant-a", provider_kind="llm"))
    assert error.value.status_code == 503
    assert cast(Any, error.value.detail)["reason"] == "provider_profiles_unavailable"


def test_failed_retrieval_closes_original_service_and_does_not_generate(monkeypatch: Any) -> None:
    main = _load_dashboard_main()

    class FailedRetrieval(FakeRetrievalService):
        async def retrieve(self, request: Any) -> RetrievalResult:
            raise RuntimeError("synthetic retrieval failure")

    pool, service = FakePool(), FailedRetrieval()
    _configure_app(
        monkeypatch,
        main,
        pool,
        service,
        cast(Any, RAGConfig)(_env_file=None, rag_config_toml_path="", rag_llm_provider="ollama"),
    )

    async def forbidden_generation(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("generation must not run after failed retrieval")

    monkeypatch.setattr(main, "_generate_answer", forbidden_generation)
    try:
        response = TestClient(main.app).post(
            "/v1/query",
            json={"query": "refund rule"},
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)
    assert response.status_code == 503
    assert response.json()["detail"]["reason"] == "retrieval_failed"
    assert service.close_calls == 1


def test_v1_query_no_provider_reports_generation_not_run_not_mocked_success(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    service = FakeRetrievalService()
    _configure_app(
        monkeypatch,
        main,
        pool,
        service,
        RAGConfig(default_tenant_id="default", rag_llm_provider=""),
    )

    try:
        response = TestClient(main.app).post(
            "/v1/query", json={"query": "What is the refund rule?"}, headers=TENANT_HEADERS
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == ""
    assert body["answer_status"] == "retrieval_only"
    assert body["generation_status"] == "not_run"
    assert body["verification_status"] == "not_run"
    assert body["metadata"]["answer_generation"]["answer_status"] == "retrieval_only"
    assert body["metadata"]["answer_generation"]["generation_status"] == "not_run"
    assert body["metadata"]["answer_generation"]["reason"] == "llm_unconfigured"
    assert body["metadata"]["answer_generation"]["ran"] is False
    assert body["metadata"]["answer_verification"]["reason"] == "llm_unconfigured"


def test_v1_query_generated_provider_returns_verified_answer(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    service = FakeRetrievalService()
    provider = RecordingLLMProvider(answer="Refunds require a receipt within 30 days [c1]")
    config = RAGConfig(
        default_tenant_id="default",
        rag_llm_provider="openai",
        rag_judge_enabled=False,
    )
    _configure_app(monkeypatch, main, pool, service, config)

    import triple_hybrid_rag.providers as providers

    monkeypatch.setattr(providers, "create_llm_provider", lambda **_kwargs: provider)

    try:
        response = TestClient(main.app).post(
            "/v1/query", json={"query": "What is the refund rule?"}, headers=TENANT_HEADERS
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Refunds require a receipt within 30 days [c1]"
    assert body["answer_status"] == "generated"
    assert body["generation_status"] == "succeeded"
    assert body["verification_status"] == "verified"
    assert body["results"][0]["occurrence_id"] == "00000000-0000-0000-0000-000000000043"
    assert body["metadata"]["answer_generation"]["answer_status"] == "generated"
    assert body["metadata"]["answer_generation"]["ran"] is True
    assert body["metadata"]["answer_verification"]["ran"] is True


def test_v1_query_does_not_verify_answers_without_citable_evidence(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    service = FakeRetrievalService()

    async def retrieve_without_evidence(request: Any) -> RetrievalResult:
        service.requests.append(request)
        return RetrievalResult(
            query=request.query,
            query_plan=QueryPlan(original_query=request.query),
            results=[],
            semantic_results=[],
            metadata={
                "trace_id": "trace-no-evidence",
                "trace": {"channel_counts": {"semantic": 0, "lexical": 0, "graph": 0}},
                "evidence": {},
                "citations": [],
                "context_pack": [],
            },
        )

    service.retrieve = retrieve_without_evidence  # type: ignore[method-assign]
    provider = RecordingLLMProvider(answer="There is no citable context.")
    _configure_app(
        monkeypatch,
        main,
        pool,
        service,
        RAGConfig(default_tenant_id="default", rag_llm_provider="openai"),
    )

    import triple_hybrid_rag.providers as providers

    monkeypatch.setattr(providers, "create_llm_provider", lambda **_kwargs: provider)

    try:
        response = TestClient(main.app).post(
            "/v1/query", json={"query": "What evidence exists?"}, headers=TENANT_HEADERS
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    body = response.json()
    assert body["total_results"] == 0
    assert body["evidence"] == {}
    assert body["citations"] == []
    assert body["verification_status"] == "not_verified"
    assert body["metadata"]["answer_generation"]["reason"] == "missing_citable_evidence"
    assert body["metadata"]["answer_verification"]["reason"] == "missing_citable_evidence"


def test_v1_query_local_vrag_reports_local_model(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    service = FakeRetrievalService()
    provider = RecordingLLMProvider(answer="Refunds require a receipt within 30 days [c1]")
    config = RAGConfig(
        default_tenant_id="default",
        rag_llm_provider="local_vrag",
        local_vrag_llm_model="chat",
        openai_model="gpt-example",
        rag_judge_enabled=False,
    )
    _configure_app(monkeypatch, main, pool, service, config)

    import triple_hybrid_rag.providers as providers

    created_kwargs: list[dict[str, Any]] = []

    def create_provider(**kwargs: Any) -> RecordingLLMProvider:
        created_kwargs.append(kwargs)
        return provider

    monkeypatch.setattr(providers, "create_llm_provider", create_provider)

    try:
        response = TestClient(main.app).post(
            "/v1/query", json={"query": "What is the refund rule?"}, headers=TENANT_HEADERS
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    body = response.json()
    assert body["answer_status"] == "generated"
    assert body["answer_provider"] == {
        "provider_name": "local_vrag",
        "model": "chat",
        "configured": True,
    }
    assert created_kwargs == [
        {
            "provider_name": "local_vrag",
            "config": config,
            "tenant_id": "tenant-a",
        }
    ]


def test_v1_query_active_tenant_profile_overrides_legacy_config_only_for_tenant(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    pool.seed_profile(_profile_row())
    pool.seed_profile(
        {
            **_profile_row(profile_id="00000000-0000-0000-0000-000000000102"),
            "provider_kind": "embedding",
            "model": "embedding-must-not-generate",
            "updated_at": datetime.now(UTC) + timedelta(seconds=1),
        }
    )
    service = FakeRetrievalService()
    profile_provider = RecordingLLMProvider(answer="Refunds require a receipt within 30 days [c1]")
    legacy_provider = RecordingLLMProvider(answer="Legacy config answer [c1]")
    config = RAGConfig(
        default_tenant_id="default",
        rag_llm_provider="openai",
        openai_model="legacy-model",
        rag_judge_enabled=False,
    )
    _configure_app(
        monkeypatch,
        main,
        pool,
        service,
        config,
        tenant_configs={"default": {}, "tenant-a": {}, "tenant-b": {}},
    )

    import triple_hybrid_rag.providers as providers

    created_profile_kwargs: list[dict[str, Any]] = []

    def create_profile_provider(**kwargs: Any) -> RecordingLLMProvider:
        created_profile_kwargs.append(kwargs)
        return profile_provider

    monkeypatch.setattr(providers, "create_llm_provider_for_profile", create_profile_provider)
    monkeypatch.setattr(providers, "create_llm_provider", lambda **_kwargs: legacy_provider)

    try:
        tenant_response = TestClient(main.app).post(
            "/v1/query", json={"query": "What is the refund rule?"}, headers=TENANT_HEADERS
        )
        foreign_response = TestClient(main.app).post(
            "/v1/query", json={"query": "What is the refund rule?"}, headers=FOREIGN_TENANT_HEADERS
        )
    finally:
        _clear_app(main)

    assert tenant_response.status_code == 200
    tenant_body = tenant_response.json()
    assert tenant_body["answer"] == "Refunds require a receipt within 30 days [c1]"
    assert tenant_body["answer_provider"] == {
        "provider_name": "local_vrag",
        "provider_kind": "llm",
        "model": "profile-chat",
        "configured": True,
        "provider_type": "local_vrag",
        "profile_id": "00000000-0000-0000-0000-000000000101",
    }
    assert created_profile_kwargs[0]["model"] == "profile-chat"
    assert created_profile_kwargs[0]["base_url"] == "https://localhost:8087/v1"
    assert config.rag_llm_provider == "openai"
    assert config.openai_model == "legacy-model"

    assert foreign_response.status_code == 200
    foreign_body = foreign_response.json()
    assert foreign_body["answer"] == "Legacy config answer [c1]"
    assert foreign_body["answer_provider"] == {
        "provider_name": "openai",
        "model": "legacy-model",
        "configured": True,
    }


def test_v1_query_parses_jsonb_string_profile_config_for_provider(monkeypatch: Any) -> None:
    """JSONB profile config arrives as a string; the provider must still receive it."""

    main = _load_dashboard_main()
    pool = FakePool()
    pool.seed_profile(
        {
            **_profile_row(),
            "config": '{"send_metadata": false, "reasoning_format": "qwen3"}',
        }
    )
    service = FakeRetrievalService()
    profile_provider = RecordingLLMProvider(answer="MiniCPM5 answer [c1]")
    legacy_provider = RecordingLLMProvider(answer="Legacy config answer [c1]")
    config = RAGConfig(
        default_tenant_id="default",
        rag_llm_provider="local_vrag",
        local_vrag_llm_model="openbmb/MiniCPM5-2B-GGUF",
        rag_judge_enabled=False,
    )
    _configure_app(
        monkeypatch,
        main,
        pool,
        service,
        config,
        tenant_configs={"default": {}, "tenant-a": {}},
    )

    import triple_hybrid_rag.providers as providers

    created_profile_kwargs: list[dict[str, Any]] = []

    def create_profile_provider(**kwargs: Any) -> RecordingLLMProvider:
        created_profile_kwargs.append(kwargs)
        return profile_provider

    monkeypatch.setattr(providers, "create_llm_provider_for_profile", create_profile_provider)
    monkeypatch.setattr(providers, "create_llm_provider", lambda **_kwargs: legacy_provider)

    try:
        response = TestClient(main.app).post(
            "/v1/query", json={"query": "What is the refund rule?"}, headers=TENANT_HEADERS
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    assert created_profile_kwargs[0]["profile_config"] == {
        "send_metadata": False,
        "reasoning_format": "qwen3",
    }


def test_v1_query_stale_active_profile_returns_retrieval_only_without_provider_call(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    pool.seed_profile(_profile_row(readiness_checked_at=datetime.now(UTC) - timedelta(minutes=16)))
    service = FakeRetrievalService()
    config = RAGConfig(default_tenant_id="default", rag_llm_provider="openai")
    _configure_app(monkeypatch, main, pool, service, config)

    import triple_hybrid_rag.providers as providers

    def fail_provider_call(**_kwargs: Any) -> object:
        raise AssertionError("provider should not be created")

    monkeypatch.setattr(providers, "create_llm_provider_for_profile", fail_provider_call)
    monkeypatch.setattr(providers, "create_llm_provider", fail_provider_call)

    try:
        response = TestClient(main.app).post(
            "/v1/query", json={"query": "What is the refund rule?"}, headers=TENANT_HEADERS
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == ""
    assert body["answer_status"] == "retrieval_only"
    assert body["generation_status"] == "profile_readiness_not_fresh"
    assert body["metadata"]["answer_generation"]["reason"] == "profile_readiness_not_fresh"
    assert body["answer_provider"] == {
        "provider_name": "local_vrag",
        "provider_kind": "llm",
        "model": "profile-chat",
        "configured": True,
        "provider_type": "local_vrag",
        "profile_id": "00000000-0000-0000-0000-000000000101",
    }


def test_v1_query_secret_decryption_failure_returns_provider_error_without_leak(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    pool.seed_profile(
        _profile_row(
            provider_type="openai_compatible",
            model="profile-gpt",
            base_url="https://api.openai.com/v1",
            has_api_key=True,
            secret_ciphertext="encrypted-secret-value",
        )
    )
    service = FakeRetrievalService()
    config = RAGConfig(default_tenant_id="default", rag_llm_provider="openai")
    _configure_app(monkeypatch, main, pool, service, config)

    import triple_hybrid_rag.providers as providers

    def fail_provider_call(**_kwargs: Any) -> object:
        raise AssertionError("provider should not be created")

    monkeypatch.setattr(providers, "create_llm_provider_for_profile", fail_provider_call)
    monkeypatch.setattr(providers, "create_llm_provider", fail_provider_call)

    try:
        response = TestClient(main.app).post(
            "/v1/query", json={"query": "What is the refund rule?"}, headers=TENANT_HEADERS
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == ""
    assert body["answer_status"] == "retrieval_only"
    assert body["generation_status"] == "provider_error"
    assert body["metadata"]["answer_generation"]["error"] == "ProviderSecretUnavailableError"
    serialized = str(body)
    assert "encrypted-secret-value" not in serialized
    assert "cryptography" not in serialized


def test_v1_query_generates_grounded_answer_and_filters_unknown_citations(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    service = FakeRetrievalService()
    provider = RecordingLLMProvider()
    config = RAGConfig(
        default_tenant_id="default",
        rag_llm_provider="openai",
        rag_context_compression_max_tokens=4,
    )
    _configure_app(monkeypatch, main, pool, service, config)

    import triple_hybrid_rag.providers as providers

    monkeypatch.setattr(providers, "create_llm_provider", lambda **_kwargs: provider)

    try:
        response = TestClient(main.app).post(
            "/v1/query", json={"query": "What is the refund rule?"}, headers=TENANT_HEADERS
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Refunds require a receipt [c1] and manager approval"
    assert "[c99]" not in body["answer"]
    assert body["answer_status"] == "verification_failed"
    assert body["generation_status"] == "verification_failed"
    assert body["verification_status"] == "verification_failed"
    assert "unsupported_claim" in body["refusal_status"]["reason"]
    assert body["cited_labels"] == ["[c1]"]
    assert body["answer_provider"]["provider_name"] == "openai"
    assert body["metadata"]["answer_generation"]["unknown_citation_labels"] == ["[c99]"]
    assert "What is the refund rule?" in provider.prompts[0]
    assert "context_pack" in provider.prompts[0]
    prompt_payload = json.loads(provider.prompts[0])
    answer_context_pack = prompt_payload["context_pack"]
    assert len(answer_context_pack[0]["text"]) <= 16
    assert prompt_payload["citations"] == [{"label": "[c1]", "evidence_ids": ["evidence-1"]}]
    assert "span_text" not in provider.prompts[0]
    assert provider.contexts[0][0] == (
        "Answer using only the supplied context_pack and cite claims with the provided "
        "citation labels."
    )
    assert len(provider.contexts[0]) == 1
    assert provider.close_calls == 1


def test_v1_query_marks_unsupported_answer_as_verification_failed(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    service = FakeRetrievalService()
    provider = RecordingLLMProvider(answer="Manager approval is required [c1].")
    config = RAGConfig(default_tenant_id="default", rag_llm_provider="openai")
    _configure_app(monkeypatch, main, pool, service, config)

    import triple_hybrid_rag.providers as providers

    monkeypatch.setattr(providers, "create_llm_provider", lambda **_kwargs: provider)

    try:
        response = TestClient(main.app).post(
            "/v1/query", json={"query": "What is the refund rule?"}, headers=TENANT_HEADERS
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    body = response.json()
    assert body["answer_status"] == "verification_failed"
    assert body["generation_status"] == "verification_failed"
    assert body["verification_status"] == "verification_failed"
    assert "unsupported_claim" in body["refusal_status"]["reason"]
    assert body["metadata"]["answer_verification"]["ran"] is True


def test_v1_query_degrades_to_retrieval_only_on_provider_failure(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    service = FakeRetrievalService()
    config = RAGConfig(default_tenant_id="default", rag_llm_provider="openai")
    _configure_app(monkeypatch, main, pool, service, config)

    import triple_hybrid_rag.providers as providers

    monkeypatch.setattr(providers, "create_llm_provider", lambda **_kwargs: FailingLLMProvider())

    try:
        response = TestClient(main.app).post(
            "/v1/query", json={"query": "What is the refund rule?"}, headers=TENANT_HEADERS
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == ""
    assert body["answer_status"] == "retrieval_only"
    assert body["generation_status"] == "provider_error"
    assert body["metadata"]["answer_generation"]["error"] == "RuntimeError"


def test_v1_query_uses_verified_extractive_answer_on_answer_timeout(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    service = FakeRetrievalService()
    provider = SlowLLMProvider()
    config = RAGConfig(
        default_tenant_id="default",
        rag_llm_provider="openai",
        openai_model="chat",
        rag_runtime_provider_timeout_ms=120000,
        rag_answer_timeout=0.01,
    )
    _configure_app(monkeypatch, main, pool, service, config)

    import triple_hybrid_rag.providers as providers

    monkeypatch.setattr(providers, "create_llm_provider", lambda **_kwargs: provider)

    try:
        response = TestClient(main.app).post(
            "/v1/query", json={"query": "What is the refund rule?"}, headers=TENANT_HEADERS
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Refunds require a receipt within 30 days [c1]."
    assert body["answer_status"] == "generated"
    assert body["generation_status"] == "extractive_fallback"
    assert body["verification_status"] == "verified"
    assert body["answer_provider"] == {
        "provider_name": "deterministic_extractive",
        "model": "citation_context",
        "configured": True,
        "upstream_provider_name": "openai",
        "upstream_model": "chat",
    }
    assert body["metadata"]["answer_generation"]["reason"] == "provider_timeout"
    assert body["metadata"]["answer_generation"]["error"] == "TimeoutError"
    assert body["metadata"]["answer_verification"]["ran"] is True
    assert provider.close_calls == 1


def test_v1_query_denies_external_llm_for_sensitive_collection(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    service = FakeRetrievalService()
    config = RAGConfig(default_tenant_id="default", rag_llm_provider="openai")
    _configure_app(
        monkeypatch,
        main,
        pool,
        service,
        config,
        tenant_configs={
            "default": {},
            "tenant-a": {"policy": {"sensitive_collections": ["restricted"]}},
        },
    )

    try:
        response = TestClient(main.app).post(
            "/v1/query",
            json={"query": "What is the refund rule?", "collection": "restricted"},
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == ""
    assert body["answer_status"] == "retrieval_only"
    assert body["generation_status"] == "sensitive_external_provider_blocked"
    assert body["refusal_status"] == {
        "refused": True,
        "reason": "sensitive_external_provider_blocked",
    }
    assert body["metadata"]["answer_generation"]["policy"]["sensitive"] is True

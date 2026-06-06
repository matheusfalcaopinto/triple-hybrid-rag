from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast
from uuid import UUID

from fastapi.testclient import TestClient

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.types import RetrievalResult, SearchChannel, SearchResult


class _FakeEncoding:
    def encode(self, text: str) -> list[str]:
        return text.split()

    def decode(self, tokens: list[str]) -> str:
        return " ".join(tokens)


def _install_optional_dependency_stubs() -> None:
    if "tiktoken" not in sys.modules:
        fake_tiktoken = ModuleType("tiktoken")
        fake_tiktoken_any = cast(Any, fake_tiktoken)
        fake_tiktoken_any.encoding_for_model = lambda _model: _FakeEncoding()
        fake_tiktoken_any.get_encoding = lambda _encoding: _FakeEncoding()
        sys.modules["tiktoken"] = fake_tiktoken
    if "python_multipart" not in sys.modules:
        fake_python_multipart = ModuleType("python_multipart")
        fake_python_multipart_any = cast(Any, fake_python_multipart)
        fake_python_multipart_any.__version__ = "0.0.13"
        fake_python_multipart_any.__path__ = []
        fake_multipart = ModuleType("python_multipart.multipart")
        cast(Any, fake_multipart).parse_options_header = lambda _value: (b"", {})
        fake_python_multipart_any.multipart = fake_multipart
        sys.modules["python_multipart"] = fake_python_multipart
        sys.modules["python_multipart.multipart"] = fake_multipart
    if "openai" not in sys.modules:
        fake_openai = ModuleType("openai")
        cast(Any, fake_openai).AsyncOpenAI = object
        cast(Any, fake_openai).APIStatusError = Exception
        sys.modules["openai"] = fake_openai
    if "tenacity" not in sys.modules:
        fake_tenacity = ModuleType("tenacity")
        fake_tenacity_any = cast(Any, fake_tenacity)
        fake_tenacity_any.AsyncRetrying = object
        fake_tenacity_any.retry = lambda *args, **kwargs: (lambda func: func)
        fake_tenacity_any.retry_if_exception_type = lambda *_args, **_kwargs: None
        fake_tenacity_any.stop_after_attempt = lambda *_args, **_kwargs: None
        fake_tenacity_any.wait_exponential = lambda *_args, **_kwargs: None
        sys.modules["tenacity"] = fake_tenacity


def _load_dashboard_main() -> ModuleType:
    _install_optional_dependency_stubs()
    module_path = Path(__file__).resolve().parents[1] / "dashboard" / "backend" / "main.py"
    spec = importlib.util.spec_from_file_location("dashboard_sse_streaming_under_test", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _retrieval_result(query: str) -> RetrievalResult:
    chunk_id = UUID("00000000-0000-0000-0000-000000000099")
    result = SearchResult(
        chunk_id=chunk_id,
        parent_id=chunk_id,
        document_id=UUID("00000000-0000-0000-0000-000000000100"),
        text="Streaming answers cite retrieved context.",
        semantic_score=0.9,
        rrf_score=0.8,
        rerank_score=0.7,
        final_score=0.7,
        source_channel=SearchChannel.SEMANTIC,
        metadata={"tenant_id": "tenant-a"},
    )
    return RetrievalResult(
        query=query,
        results=[result],
        semantic_results=[result],
        metadata={
            "trace_id": "trace-stream",
            "trace": {"channel_counts": {"semantic": 1, "lexical": 0, "graph": 0}},
            "context_pack": [{"text": result.text}],
            "citations": [],
            "evidence": {},
        },
    )


class _FakeRetrievalService:
    def __init__(self) -> None:
        self.closed = False

    async def retrieve(self, request: Any) -> RetrievalResult:
        return _retrieval_result(str(request.query))

    async def close(self) -> None:
        self.closed = True


class _FakePolicyService:
    async def resolve_context(self, **_kwargs: Any) -> Any:
        return SimpleNamespace(collection_policy=SimpleNamespace(collection="general", is_sensitive=False))

    def evaluate_provider(self, **_kwargs: Any) -> Any:
        return SimpleNamespace(decision=self.policy_decision, reason="allowed")

    @property
    def policy_decision(self) -> Any:
        main = sys.modules["dashboard_sse_streaming_under_test"]
        return cast(Any, main).PolicyDecision.ALLOW


class _FakeStreamingProvider:
    async def stream_generate(self, *_args: Any, **_kwargs: Any) -> Any:
        async def tokens() -> Any:
            yield "Alpha "
            yield "Beta"

        return tokens()

    async def close(self) -> None:
        return None


class _FailingStreamingProvider:
    async def stream_generate(self, *_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("sk-secret-value should never leak")

    async def close(self) -> None:
        return None


def _configure_app(
    main: ModuleType,
    *,
    streaming_enabled: bool,
    provider: Any | None = None,
) -> TestClient:
    main_any = cast(Any, main)
    config = RAGConfig(
        _env_file=None,
        rag_answer_streaming_enabled=streaming_enabled,
        rag_llm_provider="openai",
        openai_model="fake-model",
    )
    main_any.app.dependency_overrides[main_any.get_tenant_id] = lambda: "tenant-a"
    main_any.app.dependency_overrides[main_any.get_optional_db_pool] = lambda: object()
    main_any.app.dependency_overrides[main_any.get_db_pool] = lambda: object()
    main_any.app.dependency_overrides[main_any.get_policy_svc] = lambda: _FakePolicyService()
    main_any._get_runtime_settings = lambda: config
    main_any.create_retrieval_service = lambda **_kwargs: _FakeRetrievalService()

    async def answer_provider_descriptor(**_kwargs: Any) -> dict[str, Any]:
        return {
            "source": "legacy_config",
            "provider_name": "openai",
            "provider_type": None,
            "model": "fake-model",
            "profile_id": None,
        }

    main_any._answer_provider_descriptor = answer_provider_descriptor
    if provider is not None:
        main_any.create_streaming_llm_provider = lambda **_kwargs: provider
    return TestClient(main_any.app)


def test_streaming_disabled_returns_clean_error_and_non_streaming_query_still_works() -> None:
    main = _load_dashboard_main()
    main_any = cast(Any, main)
    client = _configure_app(main, streaming_enabled=False, provider=_FakeStreamingProvider())

    async def synthesize_grounded_answer(**_kwargs: Any) -> dict[str, Any]:
        return {
            "answer": "Non-streaming answer.",
            "answer_status": "generated",
            "generation_status": "succeeded",
            "refusal_status": {"refused": False, "reason": None},
            "cited_labels": [],
            "provider": {"provider_name": "fake", "model": "fake-model", "configured": True},
            "policy": {},
            "unknown_citation_labels": [],
            "error": None,
        }

    async def verify_synthesized_answer(**_kwargs: Any) -> dict[str, Any]:
        return {
            "status": "verified",
            "ran": True,
            "accepted": True,
            "abstained": False,
            "reason": None,
            "policy": "test",
        }

    async def persist_query_trace(**_kwargs: Any) -> None:
        return None

    main_any._synthesize_grounded_answer = synthesize_grounded_answer
    main_any._verify_synthesized_answer = verify_synthesized_answer
    main_any._persist_query_trace = persist_query_trace

    stream_response = client.get("/v1/query/stream", params={"query": "stream this"})
    assert stream_response.status_code == 409
    assert stream_response.json()["detail"]["reason"] == "streaming_disabled"

    query_response = client.post("/v1/query", json={"query": "regular query"})
    assert query_response.status_code == 200
    assert query_response.json()["answer"] == "Non-streaming answer."
    main_any.app.dependency_overrides.clear()


def test_streaming_happy_path_emits_ordered_tokens_and_completion() -> None:
    main = _load_dashboard_main()
    main_any = cast(Any, main)
    client = _configure_app(main, streaming_enabled=True, provider=_FakeStreamingProvider())

    response = client.get("/v1/query/stream", params={"query": "stream this"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    body = response.text
    assert 'event: token\ndata: {"token":"Alpha "}' in body
    assert body.index('{"token":"Alpha "}') < body.index('{"token":"Beta"}')
    assert 'event: complete\ndata: {' in body
    assert '"answer":"Alpha Beta"' in body
    assert '"token_count":2' in body
    main_any.app.dependency_overrides.clear()


def test_streaming_failure_emits_safe_error_event_without_secret_leak() -> None:
    main = _load_dashboard_main()
    main_any = cast(Any, main)
    client = _configure_app(main, streaming_enabled=True, provider=_FailingStreamingProvider())

    response = client.get("/v1/query/stream", params={"query": "stream this"})

    assert response.status_code == 200
    assert "event: error" in response.text
    assert '"reason":"provider_error"' in response.text
    assert "RuntimeError" in response.text
    assert "sk-secret-value" not in response.text
    main_any.app.dependency_overrides.clear()


def test_streaming_config_defaults_disabled() -> None:
    config = RAGConfig(_env_file=None)

    assert config.rag_answer_streaming_enabled is False

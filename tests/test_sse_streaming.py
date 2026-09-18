from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast
from uuid import UUID

import pytest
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
    module.app.state.allow_header_auth_fallback = True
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
        return SimpleNamespace(
            collection_policy=SimpleNamespace(collection="general", is_sensitive=False)
        )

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


def _parsed_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    frames = []
    for block in text.strip().split("\n\n"):
        values = dict(line.split(": ", 1) for line in block.splitlines())
        frames.append((values["event"], json.loads(values["data"])))
    return frames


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
    main_any.get_settings = lambda: config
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

    async def active_profile(*_args: Any, **_kwargs: Any) -> None:
        return None

    main_any._active_profile = active_profile
    if provider is not None:
        main_any.create_streaming_llm_provider = lambda **_kwargs: provider
    return TestClient(main_any.app)


@pytest.mark.parametrize("path", ["/v1/query/stream", "/v1/chat/stream"])
def test_streaming_routes_preserve_selected_collection(path: str, monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    client = _configure_app(main, streaming_enabled=False)
    requests: list[Any] = []

    async def run_query(request: Any, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
        requests.append(request)
        return {"answer": "Collection-scoped answer", "total_results": 0}

    async def record_history(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(main, "_run_canonical_query", run_query)
    monkeypatch.setattr(main, "_record_query_history", record_history)
    response = client.get(
        path,
        params={"query": "scope", "collection": "research"},
        headers={"X-Tenant-ID": "tenant-a", "X-Subject-Tenants": "tenant-a"},
    )
    assert response.status_code == 200
    assert [event for event, _ in _parsed_sse(response.text)] == ["token", "complete", "done"]
    assert len(requests) == 1
    assert requests[0].collection == "research"
    assert requests[0].tenant_id == "tenant-a"
    cast(Any, main).app.dependency_overrides.clear()


def test_streaming_disabled_preserves_buffered_canonical_query_compatibility() -> None:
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
    assert stream_response.status_code == 200
    events = _parsed_sse(stream_response.text)
    assert [name for name, _ in events] == ["token", "complete", "done"]
    assert events[0][1]["token"] == "Non-streaming answer."

    query_response = client.post("/v1/query", json={"query": "regular query"})
    assert query_response.status_code == 200
    assert query_response.json()["answer"] == "Non-streaming answer."
    main_any.app.dependency_overrides.clear()


def test_streaming_happy_path_emits_ordered_tokens_and_completion(monkeypatch: Any) -> None:
    import triple_hybrid_rag.providers as providers

    main = _load_dashboard_main()
    main_any = cast(Any, main)
    client = _configure_app(main, streaming_enabled=True, provider=_FakeStreamingProvider())
    monkeypatch.setattr(providers, "create_llm_provider", lambda **kw: _FakeStreamingProvider())

    response = client.get("/v1/query/stream", params={"query": "stream this"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    body = response.text
    assert [p["token"] for e, p in _parsed_sse(body) if e == "token"] == ["Alpha ", "Beta"]
    assert "event: complete\ndata: {" in body
    assert '"answer":"Alpha Beta"' in body
    assert '"token_count":2' in body
    main_any.app.dependency_overrides.clear()


def test_streaming_failure_emits_safe_error_event_without_secret_leak(monkeypatch: Any) -> None:
    import triple_hybrid_rag.providers as providers

    main = _load_dashboard_main()
    main_any = cast(Any, main)
    client = _configure_app(main, streaming_enabled=True, provider=_FailingStreamingProvider())
    monkeypatch.setattr(providers, "create_llm_provider", lambda **kw: _FailingStreamingProvider())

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


def test_chat_stream_researcher_dispatches_selector_to_agentic_runtime(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    main_any = cast(Any, main)
    client = _configure_app(main, streaming_enabled=True)
    config = RAGConfig(
        _env_file=None,
        rag_config_toml_path="",
        rag_agentic_rag_enabled=True,
        rag_agentic_rag_checkpointing_enabled=False,
        rag_runtime_max_agent_steps=5,
        rag_runtime_max_llm_calls=10,
        rag_runtime_max_api_calls=10,
        rag_budget_audit_path=".sisyphus/test-chat-api-budget.jsonl",
    )
    main_any._get_runtime_settings = lambda: config
    main_any.get_settings = lambda: config

    import dashboard.backend.chat_runtime as chat_runtime

    class FakeCanonicalRetrievalService:
        calls: list[Any] = []

        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        async def retrieve(self, request: Any) -> RetrievalResult:
            self.calls.append(request)
            return _retrieval_result(str(request.query))

        async def close(self) -> None:
            return None

    class FakeChatProvider:
        def __init__(self) -> None:
            self.prompts: list[str] = []

        async def generate(self, prompt: str, **_kwargs: Any) -> str:
            self.prompts.append(prompt)
            if "Observation:" not in prompt:
                return "Thought: retrieve local evidence\nAction: retrieve\nAction Input: stream evidence"
            return "Thought: answer from evidence\nAction: finish\nAction Input: researched answer"

        async def close(self) -> None:
            return None

    provider = FakeChatProvider()
    monkeypatch.setattr(chat_runtime, "CanonicalRetrievalService", FakeCanonicalRetrievalService)
    main_any.app.state.chat_llm_provider_factory = lambda **_kwargs: provider

    response = client.get(
        "/v1/chat/stream",
        params={"query": "research this", "agent": "Researcher", "thread_id": "thread-api"},
        headers={"X-Tenant-ID": "tenant-a", "X-Subject-Tenants": "tenant-a"},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert 'event: metadata\ndata: {"agent":"researcher"' in response.text
    assert "event: evidence" in response.text
    assert "canonical_retrieval_service" in response.text
    assert '"answer":"researched answer"' in response.text
    assert FakeCanonicalRetrievalService.calls[0].tenant_id == "tenant-a"
    assert "Researcher chat agent" in provider.prompts[0]
    delattr(main_any.app.state, "chat_llm_provider_factory")
    main_any.app.dependency_overrides.clear()


def test_chat_runtime_reports_checkpoint_dependency_unavailable(monkeypatch: Any) -> None:
    _load_dashboard_main()
    import dashboard.backend.chat_runtime as chat_runtime

    config = cast(
        RAGConfig,
        SimpleNamespace(
            database_url="postgresql://example/runtime",
            rag_agentic_rag_enabled=True,
            rag_agentic_rag_checkpointing_enabled=True,
            rag_runtime_max_agent_steps=5,
            rag_runtime_max_llm_calls=10,
            rag_runtime_max_api_calls=10,
            rag_budget_audit_path=".sisyphus/test-chat-api-budget.jsonl",
        ),
    )
    deps = chat_runtime.DashboardChatRuntimeDeps(
        config=config,
        request=SimpleNamespace(headers={}, cookies={}, state=SimpleNamespace()),
        tenant_id="tenant-a",
        subject_id="subject-a",
        db_pool=None,
        policy_service=None,
        canonical_query_runner=lambda *_args, **_kwargs: {},
        retrieval_request_cls=SimpleNamespace,
        sse_frame=lambda event, payload: f"event: {event}\ndata: {payload}\n\n",
    )

    monkeypatch.setattr(chat_runtime, "_postgres_checkpoint_dependency_available", lambda: False)

    assert chat_runtime._checkpoint_backend(deps, "thread-1") == "dependency_unavailable"
    assert chat_runtime._checkpoint_manager(deps) is None


@pytest.mark.asyncio
async def test_chat_runtime_default_stream_times_out_with_terminal_error() -> None:
    _load_dashboard_main()
    import dashboard.backend.chat_runtime as chat_runtime

    async def hanging_query(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        await asyncio.Event().wait()
        return {"answer": "unreachable"}

    config = cast(
        RAGConfig,
        SimpleNamespace(
            rag_runtime_max_latency_ms=20,
            rag_agentic_rag_enabled=False,
            rag_budget_audit_path=".sisyphus/test-chat-api-budget.jsonl",
        ),
    )
    deps = chat_runtime.DashboardChatRuntimeDeps(
        config=config,
        request=SimpleNamespace(headers={}, cookies={}, state=SimpleNamespace()),
        tenant_id="tenant-a",
        subject_id="subject-a",
        db_pool=None,
        policy_service=None,
        canonical_query_runner=hanging_query,
        retrieval_request_cls=SimpleNamespace,
        sse_frame=lambda event, payload: f"event: {event}\ndata: {payload}\n\n",
    )

    frames = [
        frame
        async for frame in chat_runtime.chat_stream_events(
            query="hang", agent="default", collection="general", thread_id=None, deps=deps
        )
    ]

    assert len(frames) == 1
    assert frames[0].startswith("event: error")
    assert "chat execution exceeded runtime latency budget" in frames[0]
    assert "'done': True" in frames[0]
    assert "'terminal': True" in frames[0]


@pytest.mark.asyncio
async def test_chat_runtime_closes_owned_provider_when_agent_times_out() -> None:
    _load_dashboard_main()
    import dashboard.backend.chat_runtime as chat_runtime

    class HangingProvider:
        def __init__(self) -> None:
            self.closed = False
            self.started = asyncio.Event()

        async def generate(self, _prompt: str, **_kwargs: Any) -> str:
            self.started.set()
            await asyncio.Event().wait()
            return "unreachable"

        async def close(self) -> None:
            self.closed = True

    provider = HangingProvider()
    config = cast(
        RAGConfig,
        SimpleNamespace(
            rag_agentic_rag_enabled=True,
            rag_agentic_rag_checkpointing_enabled=False,
            rag_agentic_require_langgraph_checkpoint_dependency=False,
            rag_agentic_max_iterations=5,
            rag_agentic_max_tool_calls=10,
            rag_agentic_tool_timeout_seconds=30.0,
            rag_runtime_max_agent_steps=5,
            rag_runtime_max_llm_calls=10,
            rag_runtime_max_api_calls=10,
            rag_runtime_max_latency_ms=20,
            rag_budget_audit_path=".sisyphus/test-chat-api-budget.jsonl",
        ),
    )
    deps = chat_runtime.DashboardChatRuntimeDeps(
        config=config,
        request=SimpleNamespace(headers={}, cookies={}, state=SimpleNamespace()),
        tenant_id="tenant-a",
        subject_id="subject-a",
        db_pool=None,
        policy_service=None,
        canonical_query_runner=lambda *_args, **_kwargs: {},
        retrieval_request_cls=SimpleNamespace,
        sse_frame=lambda event, payload: f"event: {event}\ndata: {payload}\n\n",
        provider_factory=lambda **_kwargs: provider,
    )

    frames = [
        frame
        async for frame in chat_runtime.chat_stream_events(
            query="research hang",
            agent="researcher",
            collection="general",
            thread_id="thread-a",
            deps=deps,
        )
    ]

    assert provider.started.is_set()
    assert provider.closed is True
    assert len(frames) == 2
    assert frames[0].startswith("event: metadata")
    assert frames[1].startswith("event: error")
    assert "chat execution exceeded runtime latency budget" in frames[1]


@pytest.mark.parametrize("route", ["/v1/query/stream", "/v1/chat/stream"])
def test_streaming_uses_native_factory_grounding_and_canonical_trace(
    monkeypatch: Any, route: str
) -> None:
    import triple_hybrid_rag.providers as providers

    main = _load_dashboard_main()
    app = cast(Any, main)
    client = _configure_app(main, streaming_enabled=True)
    calls: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []

    class Provider:
        closed = False

        async def stream_generate(self, prompt: str, **kwargs: Any) -> Any:
            calls.append({"prompt": json.loads(prompt), **kwargs})
            yield "Alpha "
            yield "Beta"

        async def generate(self, *_args: Any, **_kwargs: Any) -> str:
            pytest.fail("Enabled answer stream must not use buffered generation")

        async def close(self) -> None:
            self.closed = True

    provider = Provider()
    monkeypatch.setattr(providers, "create_llm_provider", lambda **kw: provider)

    async def trace(**kwargs: Any) -> None:
        traces.append(kwargs)

    async def history(*_args: Any, **kwargs: Any) -> dict[str, Any]:
        return kwargs

    app._persist_query_trace = trace
    app._record_query_history = history
    response = client.get(route, params={"query": "ground this"})
    assert response.status_code == 200
    events = _parsed_sse(response.text)
    assert [p["token"] for e, p in events if e == "token"] == ["Alpha ", "Beta"]
    assert all(p["provisional"] for e, p in events if e == "token")
    complete = next(p for e, p in events if e == "complete")
    assert complete["answer"] == "Alpha Beta"
    assert complete["trace_id"] == "trace-stream"
    assert complete["search_results"][0]["document_id"]
    assert complete["stream_metadata"]["replace_provisional"] is True
    assert complete["stream_metadata"]["mode"] == "provider"
    assert calls[0]["tenant_id"] == "tenant-a"
    assert calls[0]["prompt"]["query"] == "ground this"
    assert (
        calls[0]["prompt"]["context_pack"][0]["text"] == "Streaming answers cite retrieved context."
    )
    assert "cite claims" in calls[0]["context"][0]
    assert traces[0]["tenant_id"] == "tenant-a"
    assert traces[0]["payload"]["answer"] == complete["answer"]
    assert provider.closed


def test_streaming_partial_failure_is_terminal_and_preserves_failed_trace(monkeypatch: Any) -> None:
    import triple_hybrid_rag.providers as providers

    main = _load_dashboard_main()
    app = cast(Any, main)
    client = _configure_app(main, streaming_enabled=True)
    traces: list[dict[str, Any]] = []

    class Provider:
        closed = False

        async def stream_generate(self, *_args: Any, **_kwargs: Any) -> Any:
            yield "Incomplete "
            raise RuntimeError("private raw document material")

        async def close(self) -> None:
            self.closed = True

    provider = Provider()
    monkeypatch.setattr(providers, "create_llm_provider", lambda **kw: provider)

    async def trace(**kwargs: Any) -> None:
        traces.append(kwargs)

    app._persist_query_trace = trace
    response = client.get("/v1/query/stream", params={"query": "ground this"})
    events = _parsed_sse(response.text)
    assert [event for event, _ in events] == ["token", "error"]
    assert events[-1][1]["discard_partial"] is True
    assert events[-1][1]["reason"] == "provider_error"
    assert "private raw document material" not in response.text
    assert traces[0]["payload"]["generation_status"] == "provider_error"
    assert provider.closed


@pytest.mark.asyncio
async def test_default_chat_delivers_first_token_before_completion_and_cancels_producer() -> None:
    _load_dashboard_main()
    import dashboard.backend.chat_runtime as runtime

    started = asyncio.Event()
    finished = asyncio.Event()
    cancelled = asyncio.Event()

    async def query(*_args: Any, **kwargs: Any) -> dict[str, Any]:
        try:
            started.set()
            await kwargs["on_token"]("First")
            await finished.wait()
            return {"answer": "First final", "total_results": 0}
        finally:
            cancelled.set()

    deps = runtime.DashboardChatRuntimeDeps(
        config=RAGConfig(
            _env_file=None, rag_config_toml_path="", rag_answer_streaming_enabled=True
        ),
        request=SimpleNamespace(),
        tenant_id="tenant-a",
        subject_id="subject-a",
        db_pool=None,
        policy_service=None,
        canonical_query_runner=query,
        retrieval_request_cls=SimpleNamespace,
        sse_frame=lambda e, p: json.dumps({"event": e, **p}),
    )
    stream = runtime.chat_stream_events(
        query="x", agent="default", collection="general", thread_id=None, deps=deps
    )
    first = json.loads(await asyncio.wait_for(anext(stream), timeout=1))
    assert first["event"] == "token" and first["token"] == "First"
    assert started.is_set() and not finished.is_set()
    await stream.aclose()
    await asyncio.wait_for(cancelled.wait(), timeout=1)


@pytest.mark.asyncio
async def test_canonical_stream_timeout_discards_partial_answer(monkeypatch: Any) -> None:
    import triple_hybrid_rag.providers as providers

    main = _load_dashboard_main()
    app = cast(Any, main)
    tokens = []

    class Provider:
        closed = False

        async def stream_generate(self, *_args: Any, **_kwargs: Any) -> Any:
            yield "Partial"
            await asyncio.Event().wait()

        async def close(self) -> None:
            self.closed = True

    provider = Provider()
    monkeypatch.setattr(providers, "create_llm_provider", lambda **kw: provider)
    _configure_app(main, streaming_enabled=True)
    config = RAGConfig(
        _env_file=None,
        rag_config_toml_path="",
        rag_llm_provider="openai",
        rag_answer_streaming_enabled=True,
        rag_answer_timeout=0.01,
    )

    async def token(text: str) -> None:
        tokens.append(text)

    result = await app._generate_answer(
        config,
        app.DashboardRetrievalRequest(query="x", tenant_id="tenant-a"),
        _retrieval_result("x"),
        None,
        on_token=token,
    )
    assert tokens == ["Partial"]
    assert result[0] == ""
    assert result[2]["reason"] == "provider_timeout"
    assert result[4] == "provider_error"
    assert provider.closed


def test_streaming_final_answer_filters_provisional_unknown_citations(monkeypatch: Any) -> None:
    import triple_hybrid_rag.providers as providers

    main = _load_dashboard_main()
    app = cast(Any, main)
    client = _configure_app(main, streaming_enabled=True, provider=_FailingStreamingProvider())

    class Provider:
        async def stream_generate(self, *_args: Any, **_kwargs: Any) -> Any:
            yield "Grounded [c99]"

        async def close(self) -> None:
            return None

    monkeypatch.setattr(providers, "create_llm_provider", lambda **kw: Provider())
    response = client.get("/v1/query/stream", params={"query": "cite this"})
    events = _parsed_sse(response.text)
    assert events[0][1]["token"] == "Grounded [c99]"
    complete = next(p for e, p in events if e == "complete")
    assert complete["answer"] == "Grounded"
    assert complete["verification_status"] == "verification_failed"
    assert complete["stream_metadata"]["replace_provisional"] is True
    assert complete["metadata"]["answer_generation"]["unknown_citation_labels"] == ["[c99]"]
    assert not hasattr(app, "_provider_stream_sse_events")


def test_streaming_missing_provider_capability_fails_without_buffered_fallback(
    monkeypatch: Any,
) -> None:
    import triple_hybrid_rag.providers as providers

    main = _load_dashboard_main()
    client = _configure_app(main, streaming_enabled=True)

    class Provider:
        closed = False

        async def generate(self, *_args: Any, **_kwargs: Any) -> str:
            pytest.fail("Unsupported answer streaming must fail explicitly")

        async def close(self) -> None:
            self.closed = True

    provider = Provider()
    monkeypatch.setattr(providers, "create_llm_provider", lambda **kw: provider)
    response = client.get("/v1/query/stream", params={"query": "stream this"})
    events = _parsed_sse(response.text)
    assert [e for e, _ in events] == ["error"]
    assert events[0][1]["reason"] == "answer_streaming_unavailable"
    assert provider.closed


@pytest.mark.asyncio
async def test_streaming_budget_binding_uses_accounted_generation(monkeypatch: Any) -> None:
    from test_budgeted_provider import _FakeConn, _FakePool, _UsageProvider

    import triple_hybrid_rag.providers as providers
    from triple_hybrid_rag.agents.session_budget import BudgetSessionBinding

    main = _load_dashboard_main()
    app = cast(Any, main)
    _configure_app(main, streaming_enabled=True)
    config = RAGConfig(
        _env_file=None,
        rag_config_toml_path="",
        rag_answer_streaming_enabled=True,
        rag_llm_provider="openai",
        rag_budget_enforcer_enabled=True,
        rag_budget_max_tokens_per_session=10000,
        rag_budget_max_cost_per_session=None,
    )
    conn = _FakeConn()
    conn.rows[("tenant-a", "budget-session", "subject-a")] = {"metadata": {}}
    pool = _FakePool(conn)

    class Provider(_UsageProvider):
        async def stream_generate(self, *_args: Any, **_kwargs: Any) -> Any:
            pytest.fail("Budget accounting must not be bypassed for streaming")
            yield "unreachable"

    provider = Provider(provider_name="openai")
    monkeypatch.setattr(providers, "create_llm_provider", lambda **kw: provider)
    tokens = []

    async def token(text: str) -> None:
        tokens.append(text)

    binding = BudgetSessionBinding(
        tenant_id="tenant-a",
        subject_id="subject-a",
        budget_session_id="budget-session",
        expires_at=None,
        metadata={},
    )
    result = await app._generate_answer(
        config,
        app.DashboardRetrievalRequest(query="x", tenant_id="tenant-a"),
        _retrieval_result("x"),
        pool,
        budget_binding=binding,
        on_token=token,
    )
    assert provider.calls == 1 and provider.closed and not tokens
    assert result[2].get("streaming_mode") == "buffered_budget", result[2]
    state = conn.rows[("tenant-a", "budget-session", "subject-a")]["metadata"]["agent_budget"]
    assert state["used_tokens"] == 5 and state["reserved_tokens"] == 0
    assert len(state["reservations"]) == 1
    assert next(iter(state["reservations"].values()))["status"] == "finalized"


@pytest.mark.asyncio
async def test_streaming_uses_tenant_active_profile_and_keeps_sensitive_policy(
    monkeypatch: Any,
) -> None:
    import triple_hybrid_rag.providers as providers

    main = _load_dashboard_main()
    app = cast(Any, main)
    _configure_app(main, streaming_enabled=True)
    calls: list[dict[str, Any]] = []

    async def profile(_pool: Any, tenant: str, *, provider_kind: str) -> dict[str, Any]:
        assert provider_kind == "llm"
        return {
            "id": tenant + "-profile",
            "provider_type": "openai_compatible",
            "provider_name": "openai",
            "provider_kind": "llm",
            "model": tenant + "-model",
            "base_url": "https://example.invalid/v1",
        }

    app._active_profile = profile
    app._profile_is_fresh = lambda p: True

    class Provider:
        async def stream_generate(self, _prompt: str, **kw: Any) -> Any:
            yield kw["tenant_id"]

        async def close(self) -> None:
            return None

    def factory(**kw: Any) -> Provider:
        calls.append(kw)
        return Provider()

    monkeypatch.setattr(providers, "create_llm_provider_for_profile", factory)
    config = RAGConfig(_env_file=None, rag_config_toml_path="", rag_answer_streaming_enabled=True)
    tokens = []

    async def token(text: str) -> None:
        tokens.append(text)

    for tenant in ("tenant-a", "tenant-b"):
        result = await app._generate_answer(
            config,
            app.DashboardRetrievalRequest(query="x", tenant_id=tenant),
            _retrieval_result("x"),
            None,
            on_token=token,
        )
        assert result[1]["profile_id"] == tenant + "-profile"
    assert tokens == ["tenant-a", "tenant-b"]
    assert [(call["tenant_id"], call["model"]) for call in calls] == [
        ("tenant-a", "tenant-a-model"),
        ("tenant-b", "tenant-b-model"),
    ]
    app._policy_service = SimpleNamespace(
        tenant_configs={"tenant-a": {"policy": {"sensitive_collections": ["general"]}}}
    )
    result = await app._generate_answer(
        config,
        app.DashboardRetrievalRequest(query="x", tenant_id="tenant-a"),
        _retrieval_result("x"),
        None,
        on_token=token,
    )
    assert result[2]["reason"] == "sensitive_external_provider_blocked"
    assert len(calls) == 2 and len(tokens) == 2


@pytest.mark.asyncio
async def test_canonical_generation_cancellation_closes_stream_and_provider(
    monkeypatch: Any,
) -> None:
    import triple_hybrid_rag.providers as providers

    main = _load_dashboard_main()
    app = cast(Any, main)
    _configure_app(main, streaming_enabled=True)
    started = asyncio.Event()
    stream_closed = asyncio.Event()

    class Provider:
        closed = False

        async def stream_generate(self, *_args: Any, **_kwargs: Any) -> Any:
            try:
                yield "First"
                await asyncio.Event().wait()
            finally:
                stream_closed.set()

        async def close(self) -> None:
            self.closed = True

    provider = Provider()
    monkeypatch.setattr(providers, "create_llm_provider", lambda **kw: provider)

    async def token(_text: str) -> None:
        started.set()

    config = RAGConfig(
        _env_file=None,
        rag_config_toml_path="",
        rag_llm_provider="openai",
        rag_answer_streaming_enabled=True,
    )
    task = asyncio.create_task(
        app._generate_answer(
            config,
            app.DashboardRetrievalRequest(query="x", tenant_id="tenant-a"),
            _retrieval_result("x"),
            None,
            on_token=token,
        )
    )
    await asyncio.wait_for(started.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert provider.closed and stream_closed.is_set()


@pytest.mark.parametrize("path", ["/v1/query", "/v1/query/stream", "/v1/chat/stream"])
def test_query_history_uses_the_returned_canonical_trace(path: str, monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    client = _configure_app(main, streaming_enabled=False)
    recorded: list[dict[str, Any]] = []

    async def run_query(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {"answer": "Grounded answer", "total_results": 3, "trace_id": "canonical-history"}

    async def record_history(query: str, count: int, **kwargs: Any) -> dict[str, Any]:
        recorded.append({"query": query, "count": count, **kwargs})
        return {}

    monkeypatch.setattr(main, "_run_canonical_query", run_query)
    monkeypatch.setattr(main, "_record_query_history", record_history)
    headers = {"X-Tenant-ID": "tenant-a", "X-Subject-Tenants": "tenant-a"}
    if path == "/v1/query":
        response = client.post(path, json={"query": "history"}, headers=headers)
    else:
        response = client.get(path, params={"query": "history"}, headers=headers)
    assert response.status_code == 200
    assert recorded == [
        {"query": "history", "count": 3, "tenant_id": "tenant-a", "trace_id": "canonical-history"}
    ]
    cast(Any, main).app.dependency_overrides.clear()

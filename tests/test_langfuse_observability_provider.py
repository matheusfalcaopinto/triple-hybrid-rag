from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.contracts import QueryTrace, QueryTraceStep, TraceStepStatus
from triple_hybrid_rag.providers import (
    FACTORY_OBSERVABILITY,
    LangfuseObservabilityProvider,
    ProviderConfigurationError,
    build_default_provider_registry,
    create_observability_provider,
)


class _FakeTraceConn:
    def __init__(self) -> None:
        self.execute_calls: list[tuple[Any, ...]] = []

    async def execute(self, query: str, *args: Any) -> None:
        self.execute_calls.append((query, *args))


class _FakeTracePool:
    def __init__(self) -> None:
        self.conn = _FakeTraceConn()

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[_FakeTraceConn]:
        yield self.conn


class _FakeObservation:
    def __init__(self, client: _FakeLangfuseClient, method: str, kwargs: dict[str, Any]) -> None:
        self.client = client
        self.method = method
        self.kwargs = kwargs

    def __enter__(self) -> _FakeObservation:
        self.client._record(self.method, self.kwargs)
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def start_as_current_observation(self, **kwargs: Any) -> _FakeObservation:
        return _FakeObservation(self.client, "observation", kwargs)


class _FakeLangfuseClient:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.flush_calls = 0
        self.close_calls = 0

    def create_trace_id(self, *, seed: str | None = None) -> str:
        import hashlib

        return hashlib.sha256(str(seed or "trace").encode("utf-8")).hexdigest()[:32]

    def start_as_current_observation(self, **kwargs: Any) -> _FakeObservation:
        return _FakeObservation(self, "observation", kwargs)

    def create_score(self, **kwargs: Any) -> None:
        self._record("score", kwargs)

    def flush(self) -> None:
        self.flush_calls += 1

    def close(self) -> None:
        self.close_calls += 1

    def _record(self, method: str, kwargs: dict[str, Any]) -> None:
        if self.fail:
            raise RuntimeError("export failed with token sk-raw-langfuse-secret-123456789")
        self.calls.append((method, kwargs))


def _trace() -> QueryTrace:
    return QueryTrace(
        trace_id="trace-langfuse-1",
        tenant_id="tenant-a",
        query="raw customer query with sk-raw-query-secret-123456789",
        steps=[
            QueryTraceStep(
                step_id="step-1",
                name="semantic",
                status=TraceStepStatus.COMPLETED,
                provider="jina",
                duration_ms=7.0,
                inputs={"query": "raw customer query"},
                outputs={"document_text": "raw document body must never leave"},
            )
        ],
        metadata={"api_key": "sk-raw-metadata-secret-123456789"},
    )


@pytest.mark.asyncio
async def test_langfuse_exports_redacted_trace_score_feedback_and_persists_locally() -> None:
    pool = _FakeTracePool()
    client = _FakeLangfuseClient()
    config = RAGConfig(
        rag_observability_provider="langfuse",
        langfuse_host="https://langfuse.example.test",
        langfuse_public_key="pk-test",
        langfuse_secret_key="sk-test-langfuse-secret",
    )

    provider = create_observability_provider(
        config=config,
        metadata={"pool": pool, "client": client},
        no_network=False,
    )

    assert isinstance(provider, LangfuseObservabilityProvider)
    await provider.record_query_trace(_trace())
    await provider.record_score(
        name="answer_quality",
        value=0.8,
        trace_id="trace-langfuse-1",
        metadata={"comment": "contains private user wording"},
    )
    await provider.record_feedback(
        trace_id="trace-langfuse-1",
        feedback_id="feedback-1",
        rating=1,
        outcome="helpful",
        comment="raw feedback text",
        metadata={"secret_token": "sk-feedback-secret-123456789"},
    )
    await provider.close()

    exported = json.dumps(client.calls, sort_keys=True)
    local_write = json.dumps(pool.conn.execute_calls, sort_keys=True)

    assert len(pool.conn.execute_calls) == 1
    assert [call[0] for call in client.calls].count("observation") == 2
    assert [call[0] for call in client.calls].count("score") == 2
    assert client.flush_calls >= 1
    assert "raw customer query" not in exported
    assert "raw document body" not in exported
    assert "raw feedback text" not in exported
    assert "sk-feedback-secret" not in exported
    assert "sha256:" in exported
    assert "raw customer query" not in local_write


@pytest.mark.asyncio
async def test_langfuse_export_failure_is_nonfatal_and_keeps_local_trace() -> None:
    pool = _FakeTracePool()
    client = _FakeLangfuseClient(fail=True)
    config = RAGConfig(
        rag_observability_provider="langfuse",
        langfuse_host="https://langfuse.example.test",
        langfuse_public_key="pk-test",
        langfuse_secret_key="sk-test-langfuse-secret",
    )
    provider = create_observability_provider(
        config=config,
        metadata={"pool": pool, "client": client},
        no_network=False,
    )

    assert isinstance(provider, LangfuseObservabilityProvider)
    await provider.record_query_trace(_trace())

    assert len(pool.conn.execute_calls) == 1
    assert provider.export_errors
    assert "sk-raw-langfuse-secret" not in json.dumps(provider.export_errors)


def test_langfuse_config_is_typed_optional_and_registry_exposes_no_fake_runtime() -> None:
    config = RAGConfig()
    registry = build_default_provider_registry()

    assert config.rag_observability_provider == "db_otel"
    assert "langfuse" in registry.allowed_values(FACTORY_OBSERVABILITY)
    assert "fake" not in registry.allowed_values(FACTORY_OBSERVABILITY)
    assert registry.capabilities_for(FACTORY_OBSERVABILITY, "langfuse").requires_configuration
    with pytest.raises(ProviderConfigurationError):
        create_observability_provider(
            provider_name="langfuse",
            config=config,
            no_network=False,
        )


@pytest.mark.skipif(
    not (
        os.getenv("LANGFUSE_HOST")
        and os.getenv("LANGFUSE_PUBLIC_KEY")
        and os.getenv("LANGFUSE_SECRET_KEY")
    ),
    reason="Live Langfuse smoke requires LANGFUSE_HOST, LANGFUSE_PUBLIC_KEY, and LANGFUSE_SECRET_KEY",
)
def test_live_langfuse_smoke_is_env_gated() -> None:
    config = RAGConfig(rag_observability_provider="langfuse")
    provider = create_observability_provider(config=config, no_network=False)
    assert isinstance(provider, LangfuseObservabilityProvider)
    assert provider.configured is True

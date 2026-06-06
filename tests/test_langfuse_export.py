from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import pytest

from triple_hybrid_rag.capabilities import CapabilityLifecycle, capability_matrix
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.contracts import QueryTrace, QueryTraceStep, TraceStepStatus
from triple_hybrid_rag.observability import TraceSpanRecord
from triple_hybrid_rag.providers import (
    FACTORY_OBSERVABILITY,
    DBOTelObservabilityProvider,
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


class _FakeLangfuseClient:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.flush_calls = 0
        self.close_calls = 0

    def trace(self, **kwargs: Any) -> None:
        self._record("trace", kwargs)

    def span(self, **kwargs: Any) -> None:
        self._record("span", kwargs)

    def score(self, **kwargs: Any) -> None:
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
                error="provider token sk-step-secret-123456789 failed",
            )
        ],
        metadata={
            "api_key": "sk-raw-metadata-secret-123456789",
            "provider_payload": {"authorization": "Bearer raw-provider-token-123456789"},
        },
    )


def _span() -> TraceSpanRecord:
    return TraceSpanRecord(
        span_id="span-langfuse-1",
        name="retrieval.span",
        trace_id="trace-langfuse-1",
        request_id="request-langfuse-1",
        tenant_id="tenant-a",
        span_type="retrieval",
        duration_ms=4.2,
        attributes={
            "prompt": "raw prompt must not leave",
            "api_key": "sk-span-secret-123456789",
            "source_uri": "https://private.example.test/document",
        },
    )


@pytest.mark.asyncio
async def test_langfuse_exports_redacted_trace_span_score_and_feedback() -> None:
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
        no_network=True,
    )

    assert isinstance(provider, LangfuseObservabilityProvider)
    await provider.record_query_trace(_trace())
    await provider.record_span(_span())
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
    retained = json.dumps(provider.exported_payloads, sort_keys=True)
    local_write = json.dumps(pool.conn.execute_calls, sort_keys=True)

    assert len(pool.conn.execute_calls) == 1
    assert [call[0] for call in client.calls].count("trace") == 1
    assert [call[0] for call in client.calls].count("span") == 2
    assert [call[0] for call in client.calls].count("score") == 2
    assert client.flush_calls >= 1
    assert "sha256:" in exported
    for forbidden in (
        "raw customer query",
        "raw document body",
        "raw prompt",
        "raw feedback text",
        "private user wording",
        "sk-feedback-secret",
        "sk-raw-metadata-secret",
        "raw-provider-token",
        "private.example.test",
    ):
        assert forbidden not in exported
        assert forbidden not in retained
    assert "raw customer query" not in local_write


@pytest.mark.asyncio
async def test_langfuse_disabled_or_fallback_default_uses_db_otel_only() -> None:
    pool = _FakeTracePool()
    provider = create_observability_provider(
        config=RAGConfig(_env_file=None),
        metadata={"pool": pool},
        no_network=True,
    )

    assert isinstance(provider, DBOTelObservabilityProvider)
    await provider.record_query_trace(_trace())

    local_write = json.dumps(pool.conn.execute_calls, sort_keys=True)
    assert len(pool.conn.execute_calls) == 1
    assert "raw customer query" not in local_write
    assert "raw document body" not in local_write
    assert "sha256:" in local_write


@pytest.mark.asyncio
async def test_langfuse_disabled_or_fallback_export_failure_keeps_local_trace() -> None:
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
        no_network=True,
    )

    assert isinstance(provider, LangfuseObservabilityProvider)
    await provider.record_query_trace(_trace())

    assert len(pool.conn.execute_calls) == 1
    assert provider.export_errors
    assert "sk-raw-langfuse-secret" not in json.dumps(provider.export_errors)


@pytest.mark.asyncio
async def test_langfuse_factory_accepts_injected_client_factory_without_sdk_or_keys() -> None:
    created: list[dict[str, Any]] = []
    client = _FakeLangfuseClient()

    def client_factory(**kwargs: Any) -> _FakeLangfuseClient:
        created.append(kwargs)
        return client

    provider = create_observability_provider(
        provider_name="langfuse",
        config=RAGConfig(_env_file=None),
        metadata={"client_factory": client_factory},
        no_network=True,
    )

    assert isinstance(provider, LangfuseObservabilityProvider)
    await provider.record_score(name="factory_score", value=1.0, trace_id="trace-langfuse-1")

    assert created
    assert client.calls[0][0] == "score"
    assert created[0]["public_key"] == ""
    assert created[0]["secret_key"] == ""


def test_langfuse_config_and_registry_are_optional_by_default() -> None:
    config = RAGConfig(_env_file=None)
    registry = build_default_provider_registry()

    assert config.rag_observability_provider == "db_otel"
    assert config.langfuse_host == ""
    assert "langfuse" in registry.allowed_values(FACTORY_OBSERVABILITY)
    assert registry.capabilities_for(FACTORY_OBSERVABILITY, "langfuse").requires_configuration
    with pytest.raises(ProviderConfigurationError):
        create_observability_provider(
            provider_name="langfuse",
            config=config,
            no_network=False,
        )


def test_langfuse_capability_registry_metadata_is_production_ready() -> None:
    capability = capability_matrix()["langfuse_observability"]
    metadata = capability["metadata"]

    assert capability["lifecycle_state"] == CapabilityLifecycle.PRODUCTION_READY.value
    assert capability["requires_eval_gate"] is False
    assert capability["rollback_state"] == CapabilityLifecycle.IMPLEMENTED_DISABLED.value
    assert metadata["safe_default"] == "optional_not_default_observability_provider"
    assert metadata["eval_gate_evidence_status"] == "passing"
    assert metadata["eval_gate_evidence_source"] == "tests/test_langfuse_export.py"
    assert metadata["evidence_file"] == ".sisyphus/evidence/task-5.11-langfuse.txt"
    assert metadata["disabled_evidence_file"] == ".sisyphus/evidence/task-5.11-langfuse-disabled.txt"
    assert metadata["security_boundary"] == "redacted_payloads_only"

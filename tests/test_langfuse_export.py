from __future__ import annotations

import json
import socketserver
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from http.server import BaseHTTPRequestHandler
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
    assert [call[0] for call in client.calls].count("observation") == 3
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


class _LangfuseCollectorHandler(BaseHTTPRequestHandler):
    calls: list[tuple[str, bytes]] = []

    def do_POST(self) -> None:
        length = int(self.headers.get("content-length", "0") or "0")
        body = self.rfile.read(length)
        self.__class__.calls.append((self.path, body))
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"ok":true}')

    def log_message(self, *args: Any) -> None:
        return None


def _collector_paths() -> list[str]:
    return [path for path, _body in _LangfuseCollectorHandler.calls]


def _reset_otel_tracer_provider_for_langfuse_tests() -> None:
    trace_mod = pytest.importorskip("opentelemetry.trace")
    once_mod = pytest.importorskip("opentelemetry.util._once")
    trace_mod._TRACER_PROVIDER = None
    trace_mod._TRACER_PROVIDER_SET_ONCE = once_mod.Once()


@pytest.mark.asyncio
async def test_langfuse_provider_delivers_trace_and_score_to_local_http_collector() -> None:
    _reset_otel_tracer_provider_for_langfuse_tests()
    langfuse_mod = pytest.importorskip("langfuse")
    export_mod = pytest.importorskip("opentelemetry.sdk.trace.export")
    _LangfuseCollectorHandler.calls = []
    server = socketserver.TCPServer(("127.0.0.1", 0), _LangfuseCollectorHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    expected_path = {"value": "/api/public/otel/v1/traces"}

    class _PostingSpanExporter(export_mod.SpanExporter):  # type: ignore[name-defined]
        def export(self, spans: Any) -> Any:
            import urllib.request

            body = json.dumps(
                [
                    {
                        "name": span.name,
                        "attributes": dict(getattr(span, "attributes", {}) or {}),
                    }
                    for span in spans
                ],
                sort_keys=True,
            ).encode("utf-8")
            request = urllib.request.Request(
                f"http://127.0.0.1:{server.server_address[1]}/api/public/otel/v1/traces",
                data=body,
                method="POST",
                headers={"content-type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=2):
                pass
            return export_mod.SpanExportResult.SUCCESS

        def shutdown(self) -> None:
            return None

    def client_factory(**kwargs: Any) -> Any:
        client_options = {
            k: v for k, v in kwargs.items() if k in {"timeout", "flush_at", "flush_interval"}
        }
        return langfuse_mod.Langfuse(
            public_key="pk-lf-test",
            secret_key="sk-lf-test",
            host=f"http://127.0.0.1:{server.server_address[1]}",
            span_exporter=_PostingSpanExporter(),
            **client_options,
        )

    try:
        provider = create_observability_provider(
            provider_name="langfuse",
            config=RAGConfig(_env_file=None),
            metadata={
                "client_factory": client_factory,
                "timeout": 2.0,
                "flush_at": 1,
                "flush_interval": 0.1,
                "require_delivery_confirmation": True,
                "delivery_verifier": lambda: expected_path["value"] in _collector_paths(),
            },
            no_network=True,
        )

        assert isinstance(provider, LangfuseObservabilityProvider)
        assert await provider.record_query_trace(_trace()) is True
        expected_path["value"] = "/api/public/ingestion"
        assert (
            await provider.record_score(
                name="answer_quality", value=0.8, trace_id="trace-langfuse-1"
            )
            is True
        )
        await provider.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
        _reset_otel_tracer_provider_for_langfuse_tests()

    paths = _collector_paths()
    assert "/api/public/otel/v1/traces" in paths
    assert "/api/public/ingestion" in paths
    body_blob = b"\n".join(body for _path, body in _LangfuseCollectorHandler.calls)
    for forbidden in (
        b"raw customer query",
        b"raw document body",
        b"sk-raw-metadata-secret",
        b"raw-provider-token",
    ):
        assert forbidden not in body_blob


@pytest.mark.asyncio
async def test_langfuse_provider_uses_modern_observation_api_without_legacy_methods() -> None:
    client = _FakeLangfuseClient()

    provider = create_observability_provider(
        provider_name="langfuse",
        config=RAGConfig(_env_file=None),
        metadata={"client": client},
        no_network=True,
    )

    assert isinstance(provider, LangfuseObservabilityProvider)
    assert await provider.record_query_trace(_trace()) is True
    await provider.flush()

    assert [call[0] for call in client.calls].count("observation") == 2
    assert client.flush_calls >= 1
    assert not hasattr(client, "trace")
    assert not hasattr(client, "span")
    assert not hasattr(client, "score")


@pytest.mark.asyncio
async def test_langfuse_provider_reports_unconfirmed_delivery_when_required() -> None:
    pytest.importorskip("langfuse")

    provider = create_observability_provider(
        provider_name="langfuse",
        config=RAGConfig(_env_file=None),
        metadata={
            "host": "http://127.0.0.1:9",
            "public_key": "pk-lf-test",
            "secret_key": "sk-lf-test",
            "timeout": 0.1,
            "flush_at": 1,
            "flush_interval": 0.1,
            "require_delivery_confirmation": True,
        },
        no_network=False,
    )

    assert isinstance(provider, LangfuseObservabilityProvider)
    assert await provider.record_query_trace(_trace()) is False
    assert provider.export_errors
    assert "raw customer query" not in json.dumps(provider.export_errors)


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


def test_langfuse_capability_registry_metadata_tracks_scaffold_until_integration_proof() -> None:
    capability = capability_matrix()["langfuse_observability"]
    metadata = capability["metadata"]

    assert capability["lifecycle_state"] == CapabilityLifecycle.SCAFFOLD_ONLY.value
    assert capability["requires_eval_gate"] is True
    assert capability["rollback_state"] == CapabilityLifecycle.ABSENT.value
    assert metadata["safe_default"] == "optional_not_default_observability_provider"
    assert metadata["eval_gate_evidence_status"] == "passing"
    assert metadata["eval_gate_evidence_source"] == "tests/test_langfuse_export.py"
    assert metadata["evidence_file"] == ".sisyphus/evidence/task-5.11-langfuse.txt"
    assert (
        metadata["disabled_evidence_file"] == ".sisyphus/evidence/task-5.11-langfuse-disabled.txt"
    )
    assert metadata["security_boundary"] == "redacted_payloads_only"

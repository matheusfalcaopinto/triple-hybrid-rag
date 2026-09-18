from __future__ import annotations

import importlib
import json
import sys
from types import ModuleType
from typing import Any, cast

import pytest

fake_openai = ModuleType("openai")
cast(Any, fake_openai).AsyncOpenAI = object
cast(Any, fake_openai).APIStatusError = Exception
sys.modules.setdefault("openai", fake_openai)
if "tenacity" not in sys.modules:
    fake_tenacity = ModuleType("tenacity")
    fake_tenacity_any = cast(Any, fake_tenacity)
    fake_tenacity_any.AsyncRetrying = object
    fake_tenacity_any.retry = lambda *_args, **_kwargs: (lambda fn: fn)
    fake_tenacity_any.retry_if_exception_type = lambda *_args, **_kwargs: None
    fake_tenacity_any.stop_after_attempt = lambda *_args, **_kwargs: None
    fake_tenacity_any.wait_exponential = lambda *_args, **_kwargs: None
    sys.modules["tenacity"] = fake_tenacity

from dataclasses import replace  # noqa: E402

from triple_hybrid_rag.capabilities import (  # noqa: E402
    CapabilityLifecycle,
    capability_matrix,
)
from triple_hybrid_rag.config import RAGConfig  # noqa: E402
from triple_hybrid_rag.evaluation.harness import publish_eval_gate  # noqa: E402
from triple_hybrid_rag.retrieval.observability import (  # noqa: E402
    LangfuseRetrievalObservabilitySink,
    LocalRetrievalObservabilitySink,
    OTelRetrievalObservabilitySink,
    PrometheusRetrievalObservabilitySink,
    RetrievalObservabilityConfig,
    RetrievalObservabilityExporter,
)
from triple_hybrid_rag.retrieval.service import (  # noqa: E402
    CanonicalRetrievalService,
    RetrievalServiceRequest,
)


class _FailingSink:
    name = "failing"

    async def export(self, payload: dict[str, Any]) -> None:
        del payload
        raise RuntimeError("sink failed with token sk-raw-export-secret-123456789")


def _trace_metadata() -> dict[str, Any]:
    return {
        "trace_id": "retrieval-export-1",
        "stages": ["planning", "semantic", "fusion"],
        "timings_ms": {"planning": 1.0, "semantic": 2.0, "fusion": 3.0},
        "route_policy": {
            "tenant_id": "tenant-a",
            "absolute_path": "/home/user/private/source.md",
        },
        "channel_counts": {"lexical": 0, "semantic": 1, "graph": 0},
        "enhancement_status": {},
        "warnings": [],
        "providers": {"semantic": "jina"},
        "raw_prompt": "do not export this prompt",
        "document_text": "do not export this document body",
        "api_key": "sk-raw-export-secret-123456789",
        "source_uri": "https://private.example.test/document",
    }


@pytest.mark.asyncio
async def test_exporter_is_disabled_by_safe_default() -> None:
    exporter = RetrievalObservabilityExporter.from_rag_config(RAGConfig(_env_file=None))

    summary = await exporter.export_retrieval_trace(
        trace_id="trace-disabled",
        tenant_id="tenant-a",
        query="raw query",
        trace_metadata=_trace_metadata(),
        result_count=0,
        refused=True,
        total_duration_ms=5.0,
    )

    assert summary == {
        "enabled": False,
        "reason": "disabled",
        "sinks": [],
        "exported": False,
    }
    assert exporter.exported_payloads == []
    assert exporter.export_errors == []


@pytest.mark.asyncio
async def test_exporter_reports_unavailable_remote_sinks_and_keeps_local_payloads() -> None:
    config = RetrievalObservabilityConfig(
        enabled=True,
        sinks=("local", "otel", "langfuse", "prometheus"),
        service_name="retrieval-test",
        environment="unit",
    )
    exporter = RetrievalObservabilityExporter(config)

    summary = await exporter.export_retrieval_trace(
        trace_id="retrieval-export-1",
        tenant_id="tenant-a",
        query="raw query with bearer abcdefghijklmnop",
        trace_metadata=_trace_metadata(),
        result_count=1,
        refused=False,
        total_duration_ms=10.5,
    )

    assert summary["exported_sinks"][0] == "local"
    assert summary["exported_sinks"][-1] == "prometheus"
    assert "langfuse" in summary["failed_sinks"]
    assert summary["status"] == "partial_export"
    assert summary["exported"] is False
    assert summary["local_exported"] is True
    assert summary["error_count"] == len(summary["failed_sinks"])
    assert len(exporter.exported_payloads) == 1
    payload = exporter.exported_payloads[0]
    serialized = json.dumps(payload, sort_keys=True)
    assert payload["schema_version"] == "retrieval-observability/v1"
    assert payload["resource"]["service.name"] == "retrieval-test"
    assert len(payload["spans"]) == 3
    if "otel" in summary["failed_sinks"]:
        assert cast(OTelRetrievalObservabilitySink, exporter.sinks[1]).payloads == []
    else:
        assert (
            "resourceSpans" in cast(OTelRetrievalObservabilitySink, exporter.sinks[1]).payloads[0]
        )
    assert cast(LangfuseRetrievalObservabilitySink, exporter.sinks[2]).payloads == []
    assert (
        cast(PrometheusRetrievalObservabilitySink, exporter.sinks[3]).payloads[0][
            "retrieval_queries_total"
        ]
        == 1.0
    )
    for forbidden in (
        "raw query",
        "bearer abcdefghijklmnop",
        "do not export this prompt",
        "do not export this document body",
        "sk-raw-export-secret",
        "private.example.test",
        "/home/user/private/source.md",
    ):
        assert forbidden not in serialized
    assert "sha256:" in serialized


@pytest.mark.asyncio
async def test_otel_sink_uses_real_sdk_with_in_memory_exporter() -> None:
    export_mod = pytest.importorskip("opentelemetry.sdk.trace.export")

    class _MemoryExporter(export_mod.SpanExporter):  # type: ignore[name-defined]
        def __init__(self) -> None:
            self.spans: list[Any] = []

        def export(self, spans: Any) -> Any:
            self.spans.extend(spans)
            return export_mod.SpanExportResult.SUCCESS

        def shutdown(self) -> None:
            return None

    memory_exporter = _MemoryExporter()
    otel_sink = OTelRetrievalObservabilitySink(span_exporter=memory_exporter)
    exporter = RetrievalObservabilityExporter(
        RetrievalObservabilityConfig(enabled=True, sinks=("otel",)),
        sinks=[otel_sink],
    )

    summary = await exporter.export_retrieval_trace(
        trace_id="retrieval-otel-sdk",
        tenant_id="tenant-a",
        query="raw query",
        trace_metadata=_trace_metadata(),
        result_count=1,
        refused=False,
        total_duration_ms=5.0,
    )

    assert summary["exported_sinks"] == ["otel"]
    assert summary["status"] == "exported"
    assert len(memory_exporter.spans) == 4
    assert "resourceSpans" in otel_sink.payloads[0]


@pytest.mark.asyncio
async def test_exporter_hashes_nested_tenant_collection_and_namespace_fields() -> None:
    exporter = RetrievalObservabilityExporter(
        RetrievalObservabilityConfig(enabled=True, sinks=("local",))
    )

    await exporter.export_retrieval_trace(
        trace_id="trace-nested-redaction",
        tenant_id="tenant-sensitive",
        query="redact namespace",
        trace_metadata={
            "stages": ["planning"],
            "route_policy": {
                "tenant_id": "tenant-sensitive",
                "collection": "legal-matters",
                "store_namespace": "tenant-sensitive/legal-matters",
                "nested": {"namespace": "private-namespace"},
            },
        },
        result_count=0,
        refused=False,
        total_duration_ms=1.0,
    )

    serialized = json.dumps(exporter.exported_payloads, sort_keys=True)
    for forbidden in (
        "tenant-sensitive",
        "legal-matters",
        "tenant-sensitive/legal-matters",
        "private-namespace",
    ):
        assert forbidden not in serialized
    assert serialized.count("sha256:") >= 4


@pytest.mark.asyncio
async def test_sink_failure_is_isolated_and_redacted() -> None:
    local_sink = LocalRetrievalObservabilitySink()
    exporter = RetrievalObservabilityExporter(
        RetrievalObservabilityConfig(enabled=True, sinks=("local",)),
        sinks=[_FailingSink(), local_sink],
    )

    summary = await exporter.export_retrieval_trace(
        trace_id="trace-failure",
        tenant_id="tenant-a",
        query="raw query",
        trace_metadata=_trace_metadata(),
        result_count=1,
        refused=False,
        total_duration_ms=5.0,
    )

    assert summary["exported_sinks"] == ["local"]
    assert summary["error_count"] == 1
    assert len(local_sink.payloads) == 1
    assert "sk-raw-export-secret" not in json.dumps(exporter.export_errors, sort_keys=True)


@pytest.mark.asyncio
async def test_canonical_retrieval_service_emits_export_metadata_without_network() -> None:
    local_sink = LocalRetrievalObservabilitySink()
    exporter = RetrievalObservabilityExporter(
        RetrievalObservabilityConfig(enabled=True, sinks=("local",)),
        sinks=[local_sink],
    )
    config = RAGConfig(
        _env_file=None,
        rag_query_planner_enabled=False,
        rag_lexical_enabled=False,
        rag_semantic_enabled=False,
        rag_graph_enabled=False,
        rag_rerank_enabled=False,
        rag_diversity_enabled=False,
        rag_context_compression_enabled=False,
        rag_safety_threshold=0.0,
    )
    service = CanonicalRetrievalService(config=config, observability_exporter=exporter)

    result = await service.retrieve(
        RetrievalServiceRequest(
            query="raw service query sk-service-secret-123456789",
            tenant_id="tenant-a",
            trace_id="trace-service-export",
        )
    )

    assert result.metadata["observability_export"]["enabled"] is True
    assert result.metadata["observability_export"]["exported_sinks"] == ["local"]
    assert len(local_sink.payloads) == 1
    exported = json.dumps(local_sink.payloads, sort_keys=True)
    assert "raw service query" not in exported
    assert "sk-service-secret" not in exported
    assert "planning" in exported


def test_capability_metadata_keeps_retrieval_observability_gated_until_eval_proof() -> None:
    capability = capability_matrix()["observability_in_retrieval"]
    metadata = capability["metadata"]

    assert capability["lifecycle_state"] == CapabilityLifecycle.IMPLEMENTED_GATED.value
    assert capability["requires_eval_gate"] is True
    assert capability["rollback_state"] == CapabilityLifecycle.IMPLEMENTED_DISABLED.value
    assert metadata["ledger_feature_id"] == "20"
    assert metadata["safe_default"] == "disabled_no_network_export_sinks"
    assert metadata["eval_gate_evidence_status"] == "passing"
    assert metadata["eval_gate_evidence_source"] == "tests/test_retrieval_observability_export.py"
    assert (
        metadata["evidence_file"]
        == ".sisyphus/evidence/task-7.12-retrieval-observability-export.txt"
    )


def test_config_default_and_rollback_posture_are_safe() -> None:
    default_config = RAGConfig(_env_file=None)
    enabled_config = RAGConfig(
        _env_file=None,
        rag_retrieval_observability_export_enabled=True,
        rag_retrieval_observability_export_sinks="local,otel,prometheus",
    )
    rolled_back = enabled_config.model_copy(
        update={
            "rag_retrieval_observability_export_enabled": False,
            "rag_retrieval_observability_export_sinks": "",
        }
    )

    assert default_config.rag_retrieval_observability_export_enabled is False
    assert default_config.rag_retrieval_observability_export_sinks == ""
    assert RetrievalObservabilityConfig.from_rag_config(default_config).active_sinks == ()
    assert RetrievalObservabilityConfig.from_rag_config(enabled_config).active_sinks == (
        "local",
        "otel",
        "prometheus",
    )
    assert RetrievalObservabilityConfig.from_rag_config(rolled_back).active_sinks == ()


def test_deterministic_eval_gate_can_publish_passing_retrieval_observability_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    active_capabilities = importlib.import_module("triple_hybrid_rag.capabilities")
    monkeypatch.setitem(
        active_capabilities.CAPABILITY_REGISTRY,
        "observability_in_retrieval",
        replace(
            active_capabilities.CAPABILITY_REGISTRY["observability_in_retrieval"],
            latency_cost_budget=active_capabilities.LatencyCostBudget(
                max_latency_ms=500, cost_tier="test", max_provider_calls=0
            ),
        ),
    )

    record = publish_eval_gate(
        "observability_in_retrieval",
        {
            "ndcg": 1.0,
            "mrr": 1.0,
            "recall": 1.0,
            "pass": True,
            "p95_latency_ms": 1.0,
            "provider_calls": 0,
        },
    )

    assert record.gate_id == "eval.observability_in_retrieval.ledger_lifecycle"
    assert record.status == "passing"

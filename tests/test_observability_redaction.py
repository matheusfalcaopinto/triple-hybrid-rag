from __future__ import annotations

import json
from importlib import import_module
from typing import Any, cast
from uuid import UUID

from triple_hybrid_rag.contracts import ArtifactKind, PolicyCheck, PolicyDecision

_observability = import_module("triple_hybrid_rag.observability")
RedactedObservabilityService = cast(Any, _observability).RedactedObservabilityService
get_request_id = cast(Any, _observability).get_request_id
get_trace_report = cast(Any, _observability).get_trace_report
redact_payload = cast(Any, _observability).redact_payload
reset_trace_report = cast(Any, _observability).reset_trace_report
trace_span = cast(Any, _observability).trace_span


def test_redacts_raw_query_document_url_and_api_keys() -> None:
    service = RedactedObservabilityService()
    event = service.record_retrieval_event(
        tenant_id="tenant-a",
        trace_id="trace-redact-1",
        route="hybrid",
        query="What is Alice's private refund token?",
        provider_names=["jina"],
        latency_ms=12.5,
        cost_usd=0.004,
        payload={
            "document_text": "Sensitive document body with a social security number and private notes.",
            "source_uri": "https://example.invalid/private/policy.pdf?token=raw-token",
            "headers": {"Authorization": "Bearer sk-test-secret-token-123456789"},
            "openai_api_key": "sk-test-secret-token-123456789",
            "evidence_ids": ["evidence-1"],
            "tenant_id": "tenant-a",
        },
    )

    encoded = json.dumps(event.to_dict(), sort_keys=True)

    assert event.tenant_id == "tenant-a"
    assert event.trace_id == "trace-redact-1"
    assert event.provider_names == ["jina"]
    assert "sha256:" in encoded
    assert "What is Alice" not in encoded
    assert "Sensitive document body" not in encoded
    assert "example.invalid/private" not in encoded
    assert "sk-test-secret" not in encoded
    assert "evidence-1" in encoded


def test_failed_provider_call_records_fallback_without_secret_leakage() -> None:
    service = RedactedObservabilityService()
    event = service.record_provider_event(
        tenant_id="tenant-a",
        trace_id="trace-provider-1",
        provider_name="jina",
        provider_kind="embedding",
        status="failed",
        error="HTTP 401 Authorization Bearer jina_super_secret_token_123456789 failed",
        fallback_to="local-vrag",
        payload={"request": {"query": "private query text"}},
    )

    encoded = json.dumps(event.to_dict(), sort_keys=True)

    assert event.status == "failed"
    assert event.payload["fallback_to"] == "local-vrag"
    assert event.payload["provider_name"] == "jina"
    assert "jina_super_secret" not in encoded
    assert "private query text" not in encoded
    assert "sha256:" in encoded


def test_policy_decision_trace_preserves_decision_and_redacts_constraints() -> None:
    service = RedactedObservabilityService()
    check = PolicyCheck(
        check_id="check-1",
        tenant_id="tenant-a",
        resource_type=ArtifactKind.DOCUMENT,
        resource_id="doc-1",
        subject="user:reader",
        action="read",
        decision=PolicyDecision.DENY,
        constraints={
            "collection": "sensitive",
            "api_key": "sk-test-secret-token-123456789",
            "source_uri": "file:///private/source.pdf",
        },
        reason="sensitive_external_provider_blocked",
    )

    event = service.record_policy_decision(check, trace_id="trace-policy-1")
    encoded = json.dumps(event.to_dict(), sort_keys=True)

    assert event.event_type == "policy"
    assert event.status == "deny"
    assert event.payload["decision"] == "deny"
    assert event.payload["reason"] == "sensitive_external_provider_blocked"
    assert "sk-test-secret" not in encoded
    assert "file:///private/source.pdf" not in encoded
    assert "sha256:" in encoded


def test_redact_payload_hashes_sensitive_document_fields_by_default() -> None:
    payload = redact_payload(
        {
            "text": "raw source text should not leave the process",
            "metadata": {"content_hash": "sha256:already-safe", "chunk_id": "chunk-1"},
        }
    )

    encoded = json.dumps(payload, sort_keys=True)

    assert "raw source text" not in encoded
    assert payload["text"]["hash"].startswith("sha256:")
    assert payload["metadata"]["chunk_id"] == "chunk-1"


def test_trace_span_redacts_secrets_prompts_tokens_urls_and_paths() -> None:
    reset_trace_report()
    service = RedactedObservabilityService()

    with trace_span(
        "embedding",
        trace_id="trace-span-1",
        tenant_id="tenant-a",
        span_type="embedding",
        service=service,
        attributes={
            "prompt": "Summarize this private prompt verbatim",
            "document_content": "Raw document content should never be persisted",
            "api_key": "sk-test-secret-token-123456789",
            "headers": {"Authorization": "Bearer secret-token-123456789"},
            "source_url": "https://example.invalid/search?token=raw-token",
            "source_path": "/tmp/private/customer/refunds.pdf",
        },
    ) as span:
        span["generated_tokens"] = "token token token"

    report = get_trace_report(limit=5)
    encoded_report = json.dumps(report, sort_keys=True)
    encoded_service = json.dumps([event.to_dict() for event in service.events], sort_keys=True)

    UUID(report["recent_spans"][0]["request_id"])
    assert report["total_spans"] == 1
    assert report["spans_by_name"] == {"embedding": 1}
    assert report["spans_by_status"] == {"completed": 1}
    assert "sha256:" in encoded_report
    assert "Summarize this private prompt" not in encoded_report
    assert "Raw document content" not in encoded_report
    assert "sk-test-secret" not in encoded_report
    assert "secret-token" not in encoded_report
    assert "token=raw-token" not in encoded_report
    assert "/tmp/private/customer" not in encoded_report
    assert "refunds.pdf" in encoded_report
    assert "Raw document content" not in encoded_service
    assert get_request_id() == report["recent_spans"][0]["request_id"]

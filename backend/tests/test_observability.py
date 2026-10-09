"""P1.6 observability and privacy tests."""

from datetime import UTC, datetime, timedelta

import httpx
import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.config import settings
from control_plane.events.broker import event_broker
from control_plane.observability.metrics import metrics
from control_plane.observability.sanitizer import REDACTED, sanitize_for_logging
from control_plane.services.call_engine import HttpCallEngineClient, StartOutboundCallCommand

SERVICE_TOKEN = "metrics-service-token"


@pytest.fixture(autouse=True)
def reset_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    metrics.reset()
    monkeypatch.setattr(settings, "call_engine_service_bearer_token", SERVICE_TOKEN)


def test_sanitizer_redacts_sensitive_nested_payloads() -> None:
    payload = {
        "Authorization": "Bearer super-secret-token",
        "caller_phone": "+1 (555) 100-2000",
        "email": "lead@example.com",
        "recording_url": "https://recordings.example.test/r.wav?token=abc",
        "payload": {
            "transcript": "Meu email e lead@example.com e meu telefone +55 11 99999-8888",
            "tool_args": {"password": "secret", "safe": "kept"},
        },
    }

    clean = sanitize_for_logging(payload)

    assert clean["Authorization"] == REDACTED
    assert clean["recording_url"] == REDACTED
    assert clean["payload"]["transcript"] == REDACTED
    assert clean["payload"]["tool_args"] == REDACTED
    rendered = repr(clean)
    assert "super-secret-token" not in rendered
    assert "lead@example.com" not in rendered
    assert "+55 11 99999-8888" not in rendered


@pytest.mark.asyncio
async def test_metrics_endpoint_requires_service_bearer(client: AsyncClient) -> None:
    response = await client.get("/metrics")
    assert response.status_code == 401

    authorized = await client.get(
        "/metrics",
        headers={"Authorization": f"Bearer {SERVICE_TOKEN}"},
    )
    assert authorized.status_code == 200
    assert "control_plane_ingest_events_total" in authorized.text


@pytest.mark.asyncio
async def test_call_engine_retry_metrics_are_bounded() -> None:
    requests = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        if requests == 1:
            return httpx.Response(500, json={"detail": "temporary"})
        return httpx.Response(
            200,
            json={
                "schema_version": 1,
                "product_call_id": "11111111-1111-4111-8111-111111111111",
                "engine_call_id": "22222222-2222-4222-8222-222222222222",
                "provider": "twilio",
                "provider_call_sid": "CA00000000000000000000000000000001",
                "direction": "outbound",
                "status": "dialing",
                "trace_id": "trace-secret-should-not-be-label",
                "created_at": datetime.now(UTC).isoformat(),
            },
        )

    client = HttpCallEngineClient(
        "https://engine.test",
        "service-token",
        total_timeout_seconds=5,
        transport=httpx.MockTransport(handler),
    )
    await client.start_outbound_call(
        StartOutboundCallCommand(
            product_call_id="11111111-1111-4111-8111-111111111111",
            tenant_id="tenant-a",
            agent_id="agent-a",
            to_number="+15550000002",
            from_number="+15550000001",
            trace_id="trace-secret-should-not-be-label",
        ),
        idempotency_key="22222222-2222-4222-8222-222222222222",
    )

    body = metrics.render_prometheus()
    assert (
        "control_plane_call_engine_command_retries_total"
        '{command="start_outbound_call",reason="retryable_status"} 1'
    ) in body
    assert 'outcome="accepted"' in body
    assert "trace-secret-should-not-be-label" not in body


@pytest.mark.asyncio
async def test_ingest_metrics_and_sse_trace_id(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    from tests.test_call_policy_ownership import seed_default_call_policy_graph

    tenant_id = "11111111-1111-4111-8111-111111111111"
    await seed_default_call_policy_graph(
        db_session, tenant_id=tenant_id, runtime_id="runtime-demo", tenant_name="Tenant"
    )
    queue = await event_broker.subscribe(tenant_id, "calls")

    event = {
        "event_id": "33333333-3333-4333-8333-333333333333",
        "schema_version": 1,
        "event_type": "call.created",
        "occurred_at": (datetime.now(UTC) - timedelta(seconds=2)).isoformat(),
        "sequence": 1,
        "product_call_id": "44444444-4444-4444-8444-444444444444",
        "engine_call_id": "55555555-5555-4555-8555-555555555555",
        "provider": "twilio",
        "provider_call_sid": "CA00000000000000000000000000000001",
        "tenant_id": tenant_id,
        "trace_id": "trace-ingest-1",
        "payload": {
            "direction": "outbound",
            "status": "dialing",
            "provider_status": "initiated",
            "from_e164": "+15550000001",
            "to_e164": "+15550000002",
            "agent_id": "agent-demo",
            "agent_version_id": "agent-version-demo",
            "runtime_id": "runtime-demo",
            "metadata": {},
        },
    }

    response = await client.post(
        "/api/v1/ingest/call-events",
        json=event,
        headers={"Authorization": f"Bearer {SERVICE_TOKEN}"},
    )
    published = queue.get_nowait()
    await event_broker.unsubscribe(tenant_id, "calls", queue)

    assert response.status_code == 202
    assert published["data"]["trace_id"] == "trace-ingest-1"

    body = metrics.render_prometheus()
    assert 'control_plane_ingest_events_total{event_type="call.created",status="accepted"} 1' in body
    assert 'control_plane_ingest_lag_seconds_sum{event_type="call.created"}' in body
    assert 'control_plane_sse_subscribers{channel="calls"}' in body
    assert "trace-ingest-1" not in body

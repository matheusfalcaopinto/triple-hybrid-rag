"""Call-engine HTTP client tests."""

from datetime import UTC, datetime

import httpx
import pytest

from control_plane.config import settings
from control_plane.services.call_engine import (
    CallEngineError,
    HandoffCallCommand,
    HttpCallEngineClient,
    StartOutboundCallCommand,
    StartWarmHandoffCommand,
    check_call_engine_ready,
    get_call_engine_client,
)


def _command() -> StartOutboundCallCommand:
    return StartOutboundCallCommand(
        product_call_id="11111111-1111-4111-8111-111111111111",
        tenant_id="tenant-demo",
        agent_id="agent-demo",
        to_number="+15550000002",
        from_number="+15550000001",
        trace_id="trace-contract-v1",
    )


def _response_payload() -> dict[str, object]:
    return {
        "schema_version": 1,
        "product_call_id": "11111111-1111-4111-8111-111111111111",
        "engine_call_id": "22222222-2222-4222-8222-222222222222",
        "provider": "twilio",
        "provider_call_sid": "CA00000000000000000000000000000001",
        "direction": "outbound",
        "status": "dialing",
        "trace_id": "trace-contract-v1",
        "created_at": datetime.now(UTC).isoformat(),
    }


@pytest.mark.asyncio
async def test_http_client_retries_retryable_status_with_same_idempotency_key() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) < 3:
            return httpx.Response(500, json={"detail": "temporary"})
        return httpx.Response(200, json=_response_payload())

    client = HttpCallEngineClient(
        "https://engine.test",
        "service-token",
        total_timeout_seconds=5,
        transport=httpx.MockTransport(handler),
    )

    result = await client.start_outbound_call(_command(), idempotency_key="22222222-2222-4222-8222-222222222222")

    assert result.engine_call_id == "22222222-2222-4222-8222-222222222222"
    assert len(requests) == 3
    assert {request.headers["Idempotency-Key"] for request in requests} == {"22222222-2222-4222-8222-222222222222"}


@pytest.mark.asyncio
async def test_http_client_preserves_accepted_pending_disposition() -> None:
    payload = _response_payload()
    payload["provider_call_sid"] = None
    payload["status"] = "created"
    client = HttpCallEngineClient(
        "https://engine.test",
        "service-token",
        transport=httpx.MockTransport(
            lambda request: httpx.Response(202, json=payload)
        ),
    )

    result = await client.start_outbound_call(
        _command(),
        idempotency_key="22222222-2222-4222-8222-222222222222",
    )

    assert result.accepted_pending is True
    assert result.status == "created"
    assert result.provider_call_sid is None


@pytest.mark.asyncio
async def test_http_client_normalizes_legacy_warm_handoff_accepted_to_bridging() -> None:
    client = HttpCallEngineClient(
        "https://engine.test",
        "service-token",
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                202,
                json={
                    "schema_version": 2,
                    "handoff_id": "hof_http",
                    "engine_handoff_id": "eng_hof_http",
                    "media_session_id": "media_http",
                    "signaling_url": "/v2/handoffs/eng_hof_http/signaling",
                    "status": "accepted",
                    "trace_id": "trace-http",
                    "expires_at": datetime.now(UTC).isoformat(),
                },
            )
        ),
    )

    result = await client.start_warm_handoff(
        StartWarmHandoffCommand(
            product_call_id="11111111-1111-4111-8111-111111111111",
            engine_call_id="22222222-2222-4222-8222-222222222222",
            handoff_id="hof_http",
            tenant_id="tenant-demo",
            operator_user_id="operator-http",
            trace_id="trace-http",
            intro_text=None,
            fallback_mode="pstn_cold_transfer",
            handoff_e164="+15550009999",
        ),
        idempotency_key="33333333-3333-4333-8333-333333333333",
    )

    assert result.status == "bridging"


@pytest.mark.asyncio
async def test_http_client_posts_pstn_handoff_command_to_engine_call() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "schema_version": 1,
                "product_call_id": "11111111-1111-4111-8111-111111111111",
                "engine_call_id": "22222222-2222-4222-8222-222222222222",
                "status": "handoff",
                "handoff_e164": "+15550009999",
                "trace_id": "trace-handoff",
            },
        )

    client = HttpCallEngineClient(
        "https://engine.test",
        "service-token",
        transport=httpx.MockTransport(handler),
    )

    result = await client.handoff_call(
        HandoffCallCommand(
            product_call_id="11111111-1111-4111-8111-111111111111",
            engine_call_id="22222222-2222-4222-8222-222222222222",
            tenant_id="tenant-demo",
            handoff_e164="+15550009999",
            reason="timeout",
            trace_id="trace-handoff",
        ),
        idempotency_key="33333333-3333-4333-8333-333333333333",
    )

    assert result.status == "handoff"
    assert requests[0].url.path == "/v1/calls/22222222-2222-4222-8222-222222222222/handoff"
    assert requests[0].headers["Idempotency-Key"] == "33333333-3333-4333-8333-333333333333"


@pytest.mark.asyncio
@pytest.mark.parametrize("engine_status", ["failed", "canceled"])
async def test_http_client_rejects_terminal_command_replay(engine_status: str) -> None:
    payload = _response_payload()
    payload["status"] = engine_status
    client = HttpCallEngineClient(
        "https://engine.test",
        "service-token",
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=payload)
        ),
    )

    with pytest.raises(CallEngineError, match=f"terminal command status {engine_status}"):
        await client.start_outbound_call(
            _command(),
            idempotency_key="22222222-2222-4222-8222-222222222222",
        )


@pytest.mark.asyncio
async def test_http_client_rejects_uncontracted_success_status() -> None:
    client = HttpCallEngineClient(
        "https://engine.test",
        "service-token",
        transport=httpx.MockTransport(
            lambda request: httpx.Response(204)
        ),
    )

    with pytest.raises(CallEngineError, match="unexpected HTTP 204"):
        await client.start_outbound_call(
            _command(),
            idempotency_key="22222222-2222-4222-8222-222222222222",
        )


@pytest.mark.asyncio
async def test_http_client_does_not_retry_permanent_4xx() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(400, json={"detail": "bad command"})

    client = HttpCallEngineClient(
        "https://engine.test",
        "service-token",
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(CallEngineError, match="returned HTTP 400") as exc_info:
        await client.start_outbound_call(_command(), idempotency_key="22222222-2222-4222-8222-222222222222")

    assert len(requests) == 1
    assert "bad command" not in str(exc_info.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("schema_version", 2, "schema_version"),
        ("product_call_id", "99999999-9999-4999-8999-999999999999", "product_call_id"),
        ("trace_id", "wrong-trace", "trace_id"),
        ("direction", "inbound", "direction"),
        ("provider_call_sid", 123, "provider_call_sid"),
        ("created_at", "not-a-date", "created_at"),
    ],
)
async def test_http_client_rejects_invalid_command_response_payload(
    field: str,
    value: object,
    message: str,
) -> None:
    payload = _response_payload()
    payload[field] = value

    client = HttpCallEngineClient(
        "https://engine.test",
        "service-token",
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload)),
    )

    with pytest.raises(CallEngineError, match=message):
        await client.start_outbound_call(_command(), idempotency_key="22222222-2222-4222-8222-222222222222")


@pytest.mark.asyncio
async def test_http_client_rejects_missing_command_response_fields() -> None:
    payload = _response_payload()
    del payload["engine_call_id"]

    client = HttpCallEngineClient(
        "https://engine.test",
        "service-token",
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload)),
    )

    with pytest.raises(CallEngineError, match="engine_call_id"):
        await client.start_outbound_call(_command(), idempotency_key="22222222-2222-4222-8222-222222222222")


@pytest.mark.asyncio
async def test_http_client_converts_invalid_json_response() -> None:
    client = HttpCallEngineClient(
        "https://engine.test",
        "service-token",
        transport=httpx.MockTransport(lambda request: httpx.Response(200, content=b"{")),
    )

    with pytest.raises(CallEngineError, match="invalid JSON"):
        await client.start_outbound_call(_command(), idempotency_key="22222222-2222-4222-8222-222222222222")


def test_http_client_factory_does_not_use_runtime_bearer_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "call_engine_mode", "http")
    monkeypatch.setattr(settings, "call_engine_base_url", "https://engine.test")
    monkeypatch.setattr(settings, "call_engine_service_bearer_token", "")
    monkeypatch.setattr(settings, "runtime_service_bearer_token", "runtime-token")

    with pytest.raises(CallEngineError, match="CALL_ENGINE_SERVICE_BEARER_TOKEN"):
        get_call_engine_client()


@pytest.mark.asyncio
async def test_call_engine_readiness_does_not_use_runtime_bearer_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "call_engine_mode", "http")
    monkeypatch.setattr(settings, "call_engine_base_url", "https://engine.test")
    monkeypatch.setattr(settings, "call_engine_service_bearer_token", "")
    monkeypatch.setattr(settings, "runtime_service_bearer_token", "runtime-token")

    issues = await check_call_engine_ready()

    assert issues == ["CALL_ENGINE_SERVICE_BEARER_TOKEN is required in http mode"]

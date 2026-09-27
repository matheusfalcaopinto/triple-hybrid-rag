from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
from starlette.websockets import WebSocketDisconnect
from twilio.request_validator import RequestValidator


async def _post(
    path: str,
    *,
    headers: dict[str, str] | None = None,
    data: dict[str, str] | None = None,
):
    from voice_agent.app import app

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="https://voice.test") as client:
        return await client.post(path, headers=headers, data=data or {})


async def _get(path: str, *, headers: dict[str, str] | None = None):
    from voice_agent.app import app

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="https://voice.test") as client:
        return await client.get(path, headers=headers)


async def _post_json(
    path: str,
    *,
    headers: dict[str, str] | None = None,
    json: dict[str, str] | None = None,
):
    from voice_agent.app import app

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="https://voice.test") as client:
        return await client.post(path, headers=headers, json=json or {})


def _twilio_headers(url: str, params: dict[str, str], token: str) -> dict[str, str]:
    signature = RequestValidator(token).compute_signature(url, params)
    return {"X-Twilio-Signature": signature}


def _stream_element(twiml: str) -> ET.Element:
    stream = ET.fromstring(twiml).find("./Connect/Stream")
    assert stream is not None
    return stream


def test_legacy_twilio_runtime_defaults_disabled(monkeypatch):
    from voice_agent.config import Settings

    monkeypatch.delenv("LEGACY_TWILIO_RUNTIME_ENABLED", raising=False)

    assert Settings(_env_file=None).legacy_twilio_runtime_enabled is False


async def test_info_reports_manual_twilio_readiness_without_exposing_secrets(monkeypatch):
    from voice_agent import app as app_module

    monkeypatch.setattr(app_module.SETTINGS, "legacy_twilio_runtime_enabled", True)
    monkeypatch.setattr(app_module.SETTINGS, "app_public_domain", "voice.example.com")
    monkeypatch.setattr(app_module.SETTINGS, "twilio_account_sid", "AC-sensitive")
    monkeypatch.setattr(app_module.SETTINGS, "twilio_auth_token", "token-sensitive")
    monkeypatch.setattr(app_module.SETTINGS, "twilio_phone_number", "+12025550123")
    monkeypatch.setattr(app_module.SETTINGS, "openai_api_key", "llm-sensitive")
    monkeypatch.setattr(app_module.SETTINGS, "cartesia_api_key", "voice-sensitive")
    monkeypatch.setattr(app_module.SETTINGS, "cartesia_voice_id", "voice-id-sensitive")

    response = await _get("/info")

    assert response.status_code == 200
    assert response.json()["config"]["manual_twilio_ready"] is True
    assert response.json()["config"]["manual_twilio_issues"] == []
    assert "sensitive" not in response.text


async def test_control_drain_requires_service_bearer(monkeypatch):
    from voice_agent import app as app_module

    app_module.AppState._instance = app_module.AppState()
    monkeypatch.setattr(app_module.SETTINGS, "service_api_bearer_token", "secret")

    response = await _post("/control/drain")

    assert response.status_code == 401
    assert app_module.AppState.get().is_draining is False


async def test_control_drain_accepts_service_bearer(monkeypatch):
    from voice_agent import app as app_module

    app_module.AppState._instance = app_module.AppState()
    monkeypatch.setattr(app_module.SETTINGS, "service_api_bearer_token", "secret")

    response = await _post("/control/drain", headers={"Authorization": "Bearer secret"})

    assert response.status_code == 200
    assert app_module.AppState.get().is_draining is True


async def test_outbound_api_requires_service_bearer(monkeypatch):
    from voice_agent import app as app_module

    monkeypatch.setattr(app_module.SETTINGS, "service_api_bearer_token", "secret")

    response = await _post("/api/outbound-call", data={"to_number": "+15550001001"})

    assert response.status_code == 401


async def test_sessions_requires_service_bearer(monkeypatch):
    from voice_agent import app as app_module

    app_module.AppState._instance = app_module.AppState()
    monkeypatch.setattr(app_module.SETTINGS, "service_api_bearer_token", "secret")

    response = await _get("/sessions")

    assert response.status_code == 401


async def test_sessions_accepts_service_bearer(monkeypatch):
    from voice_agent import app as app_module

    app_module.AppState._instance = app_module.AppState()
    monkeypatch.setattr(app_module.SETTINGS, "service_api_bearer_token", "secret")

    response = await _get("/sessions", headers={"Authorization": "Bearer secret"})

    assert response.status_code == 200
    assert response.json() == {"active_sessions": 0, "sessions": []}


async def test_invalid_twilio_signature_rejects_before_inbound_mutation(monkeypatch):
    from voice_agent import app as app_module

    app_module._call_mapping.clear()
    app_module.AppState._instance = app_module.AppState()
    monkeypatch.setattr(app_module.SETTINGS, "legacy_twilio_runtime_enabled", True)
    monkeypatch.setattr(app_module.SETTINGS, "app_env", "production")
    monkeypatch.setattr(app_module.SETTINGS, "twilio_signature_bypass", False)
    monkeypatch.setattr(app_module.SETTINGS, "twilio_auth_token", "auth-token")
    monkeypatch.setattr(app_module.SETTINGS, "app_public_domain", None)

    response = await _post(
        "/incoming-call",
        headers={"X-Twilio-Signature": "bad"},
        data={"CallSid": "CA123", "From": "+15550001001", "To": "+15550001002"},
    )

    assert response.status_code == 403
    assert "CA123" not in app_module._call_mapping


async def test_legacy_twilio_runtime_disabled_blocks_inbound_before_mapping(monkeypatch):
    from voice_agent import app as app_module

    app_module._call_mapping.clear()
    app_module.AppState._instance = app_module.AppState()
    monkeypatch.setattr(app_module.SETTINGS, "legacy_twilio_runtime_enabled", False)

    response = await _post(
        "/incoming-call",
        data={"CallSid": "CA123", "From": "+15550001001", "To": "+15550001002"},
    )

    assert response.status_code == 403
    assert response.json()["detail"] == "legacy Twilio runtime is disabled"
    assert app_module._call_mapping == {}
    assert app_module.AppState.get().sessions == {}
    assert app_module.AppState.get().active_calls == 0


async def test_valid_twilio_signature_allows_inbound_mutation(monkeypatch):
    from voice_agent import app as app_module

    app_module._call_mapping.clear()
    app_module.AppState._instance = app_module.AppState()
    monkeypatch.setattr(app_module.SETTINGS, "legacy_twilio_runtime_enabled", True)
    monkeypatch.setattr(app_module.secrets, "token_urlsafe", lambda _: "inbound-token")
    monkeypatch.setattr(app_module.SETTINGS, "app_env", "production")
    monkeypatch.setattr(app_module.SETTINGS, "twilio_signature_bypass", False)
    monkeypatch.setattr(app_module.SETTINGS, "twilio_auth_token", "auth-token")
    monkeypatch.setattr(app_module.SETTINGS, "app_public_domain", None)

    params = {"CallSid": "CA123", "From": "+15550001001", "To": "+15550001002"}
    headers = _twilio_headers("https://voice.test/incoming-call", params, "auth-token")

    response = await _post("/incoming-call", headers=headers, data=params)

    assert response.status_code == 200
    assert "CA123" in app_module._call_mapping
    stream = _stream_element(response.text)
    stream_url = stream.attrib["url"]
    parameter = stream.find("Parameter")
    assert stream_url == "wss://voice.test/media-stream"
    assert "?" not in stream_url
    assert "media_token=" not in response.text
    assert "CA123" not in response.text
    assert parameter is not None
    assert parameter.attrib == {"name": "media_token", "value": "inbound-token"}
    assert app_module._call_mapping["CA123"]["token_hash"] not in response.text
    assert "call_sid=" not in response.text
    assert "+15550001001" not in response.text
    assert "caller_phone=" not in response.text


async def test_explicit_test_bypass_allows_callback_without_signature(monkeypatch):
    from voice_agent import app as app_module

    app_module._call_mapping.clear()
    app_module.AppState._instance = app_module.AppState()
    monkeypatch.setattr(app_module.SETTINGS, "legacy_twilio_runtime_enabled", True)
    monkeypatch.setattr(app_module.secrets, "token_urlsafe", lambda _: "dev-token")
    monkeypatch.setattr(app_module.SETTINGS, "app_env", "test")
    monkeypatch.setattr(app_module.SETTINGS, "twilio_signature_bypass", True)
    monkeypatch.setattr(app_module.SETTINGS, "app_public_domain", None)

    response = await _post(
        "/incoming-call",
        data={"CallSid": "CA456", "From": "+15550001001", "To": "+15550001002"},
    )

    assert response.status_code == 200
    assert "CA456" in app_module._call_mapping
    stream = _stream_element(response.text)
    assert stream.attrib["url"] == "wss://voice.test/media-stream"
    parameter = stream.find("Parameter")
    assert parameter is not None
    assert parameter.attrib == {"name": "media_token", "value": "dev-token"}


async def test_inbound_media_url_converts_https_override_to_wss(monkeypatch):
    from voice_agent import app as app_module

    app_module._call_mapping.clear()
    app_module.AppState._instance = app_module.AppState()
    monkeypatch.setattr(app_module.SETTINGS, "legacy_twilio_runtime_enabled", True)
    monkeypatch.setattr(app_module.secrets, "token_urlsafe", lambda _: "inbound-token")
    monkeypatch.setattr(app_module.SETTINGS, "app_env", "production")
    monkeypatch.setattr(app_module.SETTINGS, "twilio_signature_bypass", False)
    monkeypatch.setattr(app_module.SETTINGS, "twilio_auth_token", "auth-token")
    monkeypatch.setattr(app_module.SETTINGS, "app_public_domain", "voice.example.com")
    monkeypatch.setattr(app_module.SETTINGS, "app_scheme_override", "https")

    params = {"CallSid": "CA123", "From": "+15550001001", "To": "+15550001002"}
    headers = _twilio_headers("https://voice.example.com/incoming-call", params, "auth-token")

    response = await _post("/incoming-call", headers=headers, data=params)

    assert response.status_code == 200
    stream = _stream_element(response.text)
    assert stream.attrib["url"] == "wss://voice.example.com/media-stream"
    assert "https://voice.example.com/media-stream" not in response.text


async def test_outbound_twiml_keeps_phone_out_of_media_url(monkeypatch):
    from voice_agent import app as app_module

    app_module._call_mapping.clear()
    monkeypatch.setattr(app_module.SETTINGS, "legacy_twilio_runtime_enabled", True)
    monkeypatch.setattr(app_module.secrets, "token_urlsafe", lambda _: "outbound-token")
    monkeypatch.setattr(app_module.SETTINGS, "app_env", "production")
    monkeypatch.setattr(app_module.SETTINGS, "twilio_signature_bypass", False)
    monkeypatch.setattr(app_module.SETTINGS, "twilio_auth_token", "auth-token")
    monkeypatch.setattr(app_module.SETTINGS, "app_public_domain", "voice.example.com")

    params = {
        "CallSid": "CA789",
        "From": "+15550001002",
        "To": "+15550001001",
    }
    headers = _twilio_headers(
        "https://voice.example.com/outbound-call",
        params,
        "auth-token",
    )

    response = await _post("/outbound-call", headers=headers, data=params)

    assert response.status_code == 200
    assert app_module._call_mapping["CA789"]["caller_phone"] == "+15550001001"
    stream = _stream_element(response.text)
    stream_url = stream.attrib["url"]
    parameter = stream.find("Parameter")
    assert stream_url == "wss://voice.example.com/media-stream"
    assert "?" not in stream_url
    assert "media_token=" not in response.text
    assert "call_sid=" not in response.text
    assert "direction=" not in response.text
    assert parameter is not None
    assert parameter.attrib == {"name": "media_token", "value": "outbound-token"}
    assert "+15550001001" not in response.text
    assert "caller_phone=" not in response.text


async def test_outbound_media_url_converts_https_override_to_wss(monkeypatch):
    from voice_agent import app as app_module

    app_module._call_mapping.clear()
    monkeypatch.setattr(app_module.SETTINGS, "legacy_twilio_runtime_enabled", True)
    monkeypatch.setattr(app_module.secrets, "token_urlsafe", lambda _: "outbound-token")
    monkeypatch.setattr(app_module.SETTINGS, "app_env", "production")
    monkeypatch.setattr(app_module.SETTINGS, "twilio_signature_bypass", False)
    monkeypatch.setattr(app_module.SETTINGS, "twilio_auth_token", "auth-token")
    monkeypatch.setattr(app_module.SETTINGS, "app_public_domain", "voice.example.com")
    monkeypatch.setattr(app_module.SETTINGS, "app_scheme_override", "https")

    params = {
        "CallSid": "CA789",
        "From": "+15550001002",
        "To": "+15550001001",
    }
    headers = _twilio_headers(
        "https://voice.example.com/outbound-call",
        params,
        "auth-token",
    )

    response = await _post("/outbound-call", headers=headers, data=params)

    assert response.status_code == 200
    stream = _stream_element(response.text)
    assert stream.attrib["url"] == "wss://voice.example.com/media-stream"
    assert "https://voice.example.com/media-stream" not in response.text


async def test_legacy_twilio_runtime_disabled_blocks_call_placement_provider(monkeypatch):
    from voice_agent import app as app_module
    from voice_agent.services import outbound as outbound_module

    provider_called = False

    def _provider():
        nonlocal provider_called
        provider_called = True
        raise AssertionError("outbound provider should not be called")

    app_module._call_mapping.clear()
    app_module.AppState._instance = app_module.AppState()
    monkeypatch.setattr(app_module.SETTINGS, "legacy_twilio_runtime_enabled", False)
    monkeypatch.setattr(app_module.SETTINGS, "service_api_bearer_token", "secret")
    monkeypatch.setattr(outbound_module, "get_outbound_service", _provider)

    response = await _post_json(
        "/api/outbound-call",
        headers={"Authorization": "Bearer secret"},
        json={"to_number": "+15550001001"},
    )

    assert response.status_code == 403
    assert response.json()["detail"] == "legacy Twilio runtime is disabled"
    assert provider_called is False
    assert app_module._call_mapping == {}
    assert app_module.AppState.get().sessions == {}
    assert app_module.AppState.get().active_calls == 0


def test_legacy_twilio_runtime_disabled_closes_media_ws_without_session(monkeypatch):
    from voice_agent import app as app_module

    app_module._call_mapping.clear()
    app_module.AppState._instance = app_module.AppState()
    monkeypatch.setattr(app_module.SETTINGS, "legacy_twilio_runtime_enabled", False)

    with pytest.raises(WebSocketDisconnect) as exc_info:
        with TestClient(app_module.app).websocket_connect("/media-stream") as websocket:
            websocket.receive_text()

    assert exc_info.value.code == 1008
    assert app_module._call_mapping == {}
    assert app_module.AppState.get().sessions == {}
    assert app_module.AppState.get().active_calls == 0


def test_media_session_token_is_hash_bound_and_one_time(monkeypatch):
    from voice_agent import app as app_module

    app_module._call_mapping.clear()
    monkeypatch.setattr(app_module.secrets, "token_urlsafe", lambda _: "plain-token")

    token = app_module._register_call_mapping("CA123", "+15550001001")

    assert token == "plain-token"
    assert app_module._call_mapping["CA123"]["token_hash"] != "plain-token"
    assert app_module._consume_call_mapping("CA123", "wrong-token") is None
    assert app_module._consume_call_mapping("CA123", token) == "+15550001001"
    assert app_module._consume_call_mapping("CA123", token) is None


def test_media_session_token_preserves_trusted_call_type(monkeypatch):
    from voice_agent import app as app_module

    app_module._call_mapping.clear()
    monkeypatch.setattr(app_module.secrets, "token_urlsafe", lambda _: "plain-token")

    token = app_module._register_call_mapping(
        "CA123",
        "+15550001001",
        call_type="outbound_followup",
    )

    assert app_module._consume_call_mapping_details("CA123", token) == (
        "+15550001001",
        "outbound_followup",
    )


def test_media_session_token_expires(monkeypatch):
    from voice_agent import app as app_module

    app_module._call_mapping.clear()
    monkeypatch.setattr(app_module.time, "time", lambda: 1000.0)
    token = app_module._register_call_mapping("CA123", "+15550001001")

    monkeypatch.setattr(app_module.time, "time", lambda: 1000.0 + app_module._CALL_MAPPING_TTL + 1)

    assert app_module._consume_call_mapping("CA123", token) is None
    assert "CA123" not in app_module._call_mapping


def test_media_session_token_is_extracted_from_pipecat_body_custom_parameters():
    from voice_agent import app as app_module

    assert (
        app_module._media_token_from_call_data(
            {
                "stream_id": "MZ123",
                "call_id": "CA123",
                "body": {"media_token": "plain-token"},
            }
        )
        == "plain-token"
    )


def test_media_session_token_accepts_nested_twilio_start_fallback():
    from voice_agent import app as app_module

    assert (
        app_module._media_token_from_call_data(
            {
                "stream_id": "MZ123",
                "call_id": "CA123",
                "body": {
                    "event": "start",
                    "start": {
                        "callSid": "CA123",
                        "customParameters": {"media_token": "fallback-token"},
                    },
                },
            }
        )
        == "fallback-token"
    )

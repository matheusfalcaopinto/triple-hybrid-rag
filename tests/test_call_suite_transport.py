from __future__ import annotations

import inspect

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from voice_agent import app as app_module
from voice_agent.call_validation import ScopeError, SuiteStore
from voice_agent.media_session import MediaSessionProtocolError
from voice_agent.transports.validated_twilio_serializer import ValidatedTwilioFrameSerializer

PHONE = "+55 (11) 0000-0007"


@pytest.fixture(autouse=True)
def reset_app_state(monkeypatch: pytest.MonkeyPatch) -> None:
    app_module.AppState._instance = app_module.AppState()
    app_module._call_mapping.clear()
    monkeypatch.setattr(app_module.SETTINGS, "legacy_twilio_runtime_enabled", True)
    monkeypatch.setattr(app_module.SETTINGS, "app_public_domain", "voice.example.invalid")
    monkeypatch.setattr(app_module.SETTINGS, "app_scheme_override", "https")
    monkeypatch.setattr(app_module.SETTINGS, "twilio_account_sid", "AC123")
    monkeypatch.setattr(app_module.SETTINGS, "twilio_auth_token", "auth-token")


def _prepare_run(tmp_path, monkeypatch: pytest.MonkeyPatch) -> tuple[SuiteStore, object]:
    run_dir = tmp_path / "suite-run"
    store = SuiteStore.prepare(run_dir, PHONE, run_id="run-transport", chain_id="chain")
    monkeypatch.setenv("VOICE_AGENT_SUITE_RUN", str(run_dir))
    return store, run_dir


def _post_form(path: str, data: dict[str, str]) -> object:
    with TestClient(app_module.app) as client:
        return client.post(path, data=data)


def test_invalid_twilio_signature_does_not_bind_or_consume_reservation(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, _run_dir = _prepare_run(tmp_path, monkeypatch)
    try:
        store.reserve_call("V3", "inbound", PHONE)

        def reject_signature(*_args: object, **_kwargs: object) -> None:
            raise HTTPException(status_code=403, detail="bad signature")

        monkeypatch.setattr(app_module, "validate_twilio_callback", reject_signature)
        rejected = _post_form(
            "/incoming-call",
            {
                "CallSid": "CA-SIG",
                "From": PHONE,
                "To": "+55 (11) 1111-1111",
                "Direction": "inbound",
            },
        )
        assert rejected.status_code == 403
        with pytest.raises(ScopeError):
            store.get_scope("CA-SIG")

        monkeypatch.setattr(app_module, "validate_twilio_callback", lambda *_args: None)
        accepted = _post_form(
            "/incoming-call",
            {
                "CallSid": "CA-SIG",
                "From": PHONE,
                "To": "+55 (11) 1111-1111",
                "Direction": "inbound",
            },
        )
        assert accepted.status_code == 200
        assert "<Stream" in accepted.text
        assert store.get_scope("CA-SIG").call_sid == "CA-SIG"
    finally:
        store.close()


def test_callback_phone_and_existing_binding_isolate_other_calls(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, _run_dir = _prepare_run(tmp_path, monkeypatch)
    try:
        store.reserve_call("V3", "inbound", PHONE)
        monkeypatch.setattr(app_module, "validate_twilio_callback", lambda *_args: None)

        wrong_phone = _post_form(
            "/incoming-call",
            {
                "CallSid": "CA-WRONG-PHONE",
                "From": "+55 (11) 9999-9999",
                "To": "+55 (11) 1111-1111",
                "Direction": "inbound",
            },
        )
        assert wrong_phone.status_code == 403
        with pytest.raises(ScopeError):
            store.get_scope("CA-WRONG-PHONE")

        bound = _post_form(
            "/incoming-call",
            {
                "CallSid": "CA-BOUND",
                "From": PHONE,
                "To": "+55 (11) 1111-1111",
                "Direction": "inbound",
            },
        )
        assert bound.status_code == 200

        other_call = _post_form(
            "/incoming-call",
            {
                "CallSid": "CA-OTHER",
                "From": PHONE,
                "To": "+55 (11) 1111-1111",
                "Direction": "inbound",
            },
        )
        assert other_call.status_code == 403
        with pytest.raises(ScopeError):
            store.get_scope("CA-OTHER")
    finally:
        store.close()


def test_outbound_twilio_direction_binds_to_outbound_reservation(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, _run_dir = _prepare_run(tmp_path, monkeypatch)
    try:
        store.reserve_call("V1", "outbound", PHONE)
        monkeypatch.setattr(app_module, "validate_twilio_callback", lambda *_args: None)

        response = _post_form(
            "/outbound-call",
            {
                "CallSid": "CA-OUT",
                "From": "+55 (11) 1111-1111",
                "To": PHONE,
                "Direction": "outbound-api",
            },
        )

        assert response.status_code == 200
        assert store.get_scope("CA-OUT").call_sid == "CA-OUT"
    finally:
        store.close()


def test_terminal_status_callback_persists_after_app_state_removal(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, _run_dir = _prepare_run(tmp_path, monkeypatch)
    try:
        store.reserve_call("V1", "outbound", PHONE)
        store.bind_call("CA-STATUS", PHONE, "outbound")
        store.close_call("CA-STATUS", reason="media_disconnected")
        monkeypatch.setattr(app_module, "validate_twilio_callback", lambda *_args: None)
        assert app_module.AppState.get().get_session("CA-STATUS") is None

        response = _post_form(
            "/call-status",
            {
                "CallSid": "CA-STATUS",
                "CallStatus": "completed",
                "CallDuration": "42",
            },
        )

        assert response.status_code == 200
        receipts = SuiteStore(store.run_dir).receipts()
        provider = [receipt for receipt in receipts if receipt["kind"] == "provider_status"]
        assert provider[-1]["payload"]["status"] == "completed"
    finally:
        store.close()


@pytest.mark.asyncio
async def test_active_twilio_serializer_validates_stream_identity() -> None:
    source = inspect.getsource(app_module.media_stream)
    assert "ValidatedTwilioFrameSerializer" in source

    serializer = ValidatedTwilioFrameSerializer(
        stream_sid="MZ-EXPECTED",
        call_sid="CA-SERIALIZER",
        account_sid="AC123",
        auth_token="auth-token",
        params=ValidatedTwilioFrameSerializer.InputParams(auto_hang_up=False),
    )

    with pytest.raises(MediaSessionProtocolError):
        await serializer.deserialize(
            '{"event":"media","streamSid":"MZ-WRONG","media":{"payload":""}}'
        )

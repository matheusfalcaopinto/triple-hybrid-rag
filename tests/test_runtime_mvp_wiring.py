from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from fastapi import WebSocket
from fastapi.testclient import TestClient
from pipecat.transports.websocket.fastapi import FastAPIWebsocketTransport
from twilio.request_validator import RequestValidator

from voice_agent import app as app_module
from voice_agent import bot as bot_module
from voice_agent import config
from voice_agent.processors.runtime_frames import CallId, CallScope, OutputEpoch, RunId, StreamId
from voice_agent.runtime_mvp_session import MvpCallContinuationCoordinator, RuntimeMvpSession
from voice_agent.runtime_profiles import (
    BASELINE_PROFILE,
    load_runtime_profile,
)
from voice_agent.transports.observed_twilio import (
    ObservedTwilioTransport,
    ObservedTwilioWebsocketClient,
)
from voice_agent.transports.playback_ledger import LedgerStatus
from voice_agent.transports.validated_twilio_serializer import ValidatedTwilioFrameSerializer


@pytest.fixture
def media_route(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    app_module.AppState._instance = app_module.AppState()
    app_module._call_mapping.clear()
    monkeypatch.delenv("VOICE_AGENT_SUITE_RUN", raising=False)
    monkeypatch.setattr(app_module.SETTINGS, "legacy_twilio_runtime_enabled", True)
    monkeypatch.setattr(app_module.SETTINGS, "app_env", "production")
    monkeypatch.setattr(app_module.SETTINGS, "twilio_signature_bypass", False)
    monkeypatch.setattr(app_module.SETTINGS, "twilio_auth_token", "inert-signing-token")
    monkeypatch.setattr(app_module.SETTINGS, "app_public_domain", None)
    monkeypatch.setattr(app_module.SETTINGS, "runtime_evidence_dir", tmp_path)
    monkeypatch.setattr(app_module.SETTINGS, "runtime_profile_id", "baseline")
    monkeypatch.setattr(config, "RUNTIME_PROFILE", BASELINE_PROFILE)
    return TestClient(app_module.app)


def _authorized_token(client: TestClient, call_sid: str) -> str:
    fields = {"CallSid": call_sid, "From": "+15550001001", "To": "+15550001002"}
    signed = RequestValidator("inert-signing-token").compute_signature(
        "http://testserver/incoming-call", fields,
    )
    response = client.post("/incoming-call", data=fields, headers={"X-Twilio-Signature": signed})
    assert response.status_code == 200
    parameter = ET.fromstring(response.text).find("./Connect/Stream/Parameter")
    assert parameter is not None
    return parameter.attrib["value"]


def _connect(client: TestClient, call_sid: str, stream_sid: str, token: str) -> None:
    with client.websocket_connect("/media-stream") as socket:
        socket.send_json({"event": "start", "streamSid": stream_sid, "start": {
            "callSid": call_sid, "customParameters": {"media_token": token},
        }})


def test_active_route_selects_one_scoped_adapter_only_for_mvp(
    media_route: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pipecat.runner import utils as runner_utils

    observed: list[tuple[str, RuntimeMvpSession | None, FastAPIWebsocketTransport]] = []

    async def parse(socket: WebSocket) -> tuple[None, dict[str, str | dict[str, str]]]:
        message = await socket.receive_json()
        return None, {
            "stream_id": message["streamSid"],
            "call_id": message["start"]["callSid"],
            "body": {"media_token": message["start"]["customParameters"]["media_token"]},
        }

    async def run(*, transport: FastAPIWebsocketTransport, call_sid: str, **kwargs: object) -> None:
        session = kwargs.get("mvp_session")
        assert session is None or isinstance(session, RuntimeMvpSession)
        observed.append((call_sid, session, transport))
        serializer = transport._params.serializer
        assert isinstance(serializer, ValidatedTwilioFrameSerializer)
        if session is not None:
            assert session.active
            assert session.scope.call == call_sid
            assert isinstance(transport, ObservedTwilioTransport)
            assert isinstance(transport._client, ObservedTwilioWebsocketClient)
            assert session.observer is transport._client.observer
            hook = serializer._mark_hook
            assert hook is not None and hook.ledger is session.ledger
        else:
            assert type(transport) is FastAPIWebsocketTransport
            assert serializer._mark_hook is None

    monkeypatch.setattr(runner_utils, "parse_telephony_websocket", parse)
    monkeypatch.setattr(bot_module, "run_bot", run)
    baseline_token = _authorized_token(media_route, "CA-BASE")

    def forbidden_candidate(*args: object, **kwargs: object) -> None:
        pytest.fail("baseline constructed candidate media state")

    with monkeypatch.context() as baseline:
        baseline.setattr(RuntimeMvpSession, "__init__", forbidden_candidate)
        baseline.setattr(ObservedTwilioTransport, "__init__", forbidden_candidate)
        _connect(media_route, "CA-BASE", "MZ-BASE", baseline_token)
    assert observed[0][1] is None

    monkeypatch.setattr(config, "RUNTIME_PROFILE", load_runtime_profile("mvp-core"))
    monkeypatch.setattr(app_module.SETTINGS, "runtime_profile_id", "mvp-core")
    for call_sid in ("CA-FIRST", "CA-SECOND"):
        token = _authorized_token(media_route, call_sid)
        _connect(media_route, call_sid, f"MZ-{call_sid}", token)

    first = observed[1][1]
    second = observed[2][1]
    assert isinstance(first, RuntimeMvpSession)
    assert isinstance(second, RuntimeMvpSession)
    assert first is not second and first.ledger is not second.ledger
    assert all(isinstance(transport, ObservedTwilioTransport) for _, _, transport in observed[1:])
    assert not first.active and not second.active
    assert first.observer.resolve_mark("unknown") is None
    assert first.ledger.snapshot().epoch == OutputEpoch(1)
    assert app_module.AppState.get().sessions == {}


@pytest.mark.parametrize("failure", ("invalid_token", "invalid_stream", "setup", "cancel"))
def test_invalid_binding_or_setup_failure_leaves_no_live_session(
    media_route: TestClient, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    from pipecat.runner import utils as runner_utils

    entered: list[RuntimeMvpSession] = []

    async def parse(socket: WebSocket) -> tuple[None, dict[str, str | dict[str, str]]]:
        message = await socket.receive_json()
        return None, {
            "stream_id": "" if failure == "invalid_stream" else message["streamSid"],
            "call_id": message["start"]["callSid"],
            "body": {"media_token": message["start"]["customParameters"]["media_token"]},
        }

    async def run(**kwargs: object) -> None:
        session = kwargs["mvp_session"]
        assert isinstance(session, RuntimeMvpSession)
        entered.append(session)
        if failure == "cancel":
            raise app_module.asyncio.CancelledError
        raise RuntimeError("inert setup failure")

    monkeypatch.setattr(runner_utils, "parse_telephony_websocket", parse)
    monkeypatch.setattr(bot_module, "run_bot", run)
    monkeypatch.setattr(config, "RUNTIME_PROFILE", load_runtime_profile("mvp-core"))
    monkeypatch.setattr(app_module.SETTINGS, "runtime_profile_id", "mvp-core")
    token = _authorized_token(media_route, "CA-FAIL")
    if failure == "invalid_token":
        token = "incorrect"
    _connect(media_route, "CA-FAIL", "MZ-FAIL", token)
    assert len(entered) == (1 if failure in {"setup", "cancel"} else 0)
    assert all(not session.active for session in entered)
    assert app_module.AppState.get().sessions == {}
    assert app_module.AppState.get().active_calls == 0


def test_session_coordinator_and_mark_receipts_share_one_owner() -> None:
    session = RuntimeMvpSession(
        load_runtime_profile("mvp-core"), CallScope(RunId("run"), CallId("CA-A"), StreamId("MZ-A")),
    )
    coordinator = MvpCallContinuationCoordinator(
        session, "execution-a", ambiguous_ack_guard=False,
    )
    try:
        assert coordinator.mvp_session is session
        assert session.coordinator is coordinator
        assert session.mark_hook().ledger is session.ledger
    finally:
        session.close()
    assert coordinator.mvp_session is None
    assert session.coordinator is None
    assert session.ledger.activate_epoch(OutputEpoch(1)).status is LedgerStatus.NON_MONOTONIC_EPOCH


async def test_foreign_call_cannot_reuse_candidate_session_before_tool_setup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voice_agent import tools as tools_module

    session = RuntimeMvpSession(
        load_runtime_profile("mvp-core"), CallScope(RunId("run"), CallId("CA-A"), StreamId("MZ-A")),
    )

    def forbidden(**kwargs: object) -> None:
        pytest.fail("foreign call reached tool setup")

    monkeypatch.setattr(tools_module, "get_all_tools", forbidden)
    with pytest.raises(RuntimeError, match="mvp_session_authority_mismatch"):
        await bot_module.run_bot(transport=None, call_sid="CA-B", mvp_session=session)
    assert session.active and session.coordinator is None
    session.close()

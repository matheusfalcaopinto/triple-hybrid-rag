"""Published v2 artifacts must execute through the actual consumer boundary."""

import hashlib
import json
import re
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
import yaml
from httpx import AsyncClient
from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import ValidationError as SchemaValidationError
from pydantic import ValidationError
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.config import settings
from control_plane.db.models.call import Call, CallEngineEventInbox, CallEvent
from control_plane.schemas.ingest import HANDOFF_PAYLOAD_ADAPTER, parse_call_engine_event
from control_plane.services.call_engine import (
    HandoffCallCommand,
    HttpCallEngineClient,
    StartOutboundCallCommand,
    StartWarmHandoffCommand,
)
from tests.test_call_policy_ownership import seed_default_call_policy_graph

CONTRACT_ROOT = Path(__file__).resolve().parents[2] / "contracts/call-engine/v2"
SERVICE_TOKEN = "test-v2-contract-service-token"
HEADERS = {"Authorization": f"Bearer {SERVICE_TOKEN}"}


def _validator() -> Draft202012Validator:
    resources = []
    for version in ("v1", "v2"):
        for path in (CONTRACT_ROOT.parent / version / "events").glob("*.json"):
            schema = json.loads(path.read_text())
            resources.append((schema["$id"], Resource.from_contents(schema)))
    registry = Registry().with_resources(resources)
    schema = json.loads((CONTRACT_ROOT / "events/envelope.schema.json").read_text())
    Draft202012Validator.check_schema(schema)
    checker = FormatChecker()
    # jsonschema's optional RFC3339 dependency is not part of the locked backend.
    # Keep date-time checks effective using the existing standard library.
    @checker.checks("date-time", raises=ValueError)
    def aware_rfc3339(value: object) -> bool:
        if not isinstance(value, str):
            return True
        if re.fullmatch(
            r"\d{4}-\d{2}-\d{2}[Tt]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:[Zz]|[+-]\d{2}:\d{2})",
            value,
        ) is None:
            return False
        return datetime.fromisoformat(value.upper().replace("Z", "+00:00")).tzinfo is not None

    return Draft202012Validator(schema, registry=registry, format_checker=checker)


@pytest.fixture(autouse=True)
def service_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "call_engine_service_bearer_token", SERVICE_TOKEN)


@pytest.mark.parametrize("fixture", sorted((CONTRACT_ROOT / "fixtures/valid").glob("*.json")))
def test_published_v2_valid_fixture_passes_actual_parser(fixture: Path) -> None:
    raw = json.loads(fixture.read_text())
    _validator().validate(raw)
    event = parse_call_engine_event(raw)
    assert event.schema_version == 2


@pytest.mark.parametrize("fixture", sorted((CONTRACT_ROOT / "fixtures/invalid").glob("*.json")))
def test_published_v2_invalid_fixture_fails_schema_and_actual_parser(fixture: Path) -> None:
    raw = json.loads(fixture.read_text())
    with pytest.raises(SchemaValidationError):
        _validator().validate(raw)
    with pytest.raises(ValidationError):
        parse_call_engine_event(raw)


def test_v2_manifest_covers_all_artifacts_with_current_hashes() -> None:
    manifest = CONTRACT_ROOT / "manifest.sha256"
    listed = set()
    for line in manifest.read_text().splitlines():
        checksum, relative = line.split(maxsplit=1)
        path = CONTRACT_ROOT.parents[2] / relative
        assert hashlib.sha256(path.read_bytes()).hexdigest() == checksum
        listed.add(path)
    assert listed == {path for path in CONTRACT_ROOT.rglob("*") if path.is_file() and path != manifest}


def test_handoff_published_payload_schema_matches_executable_model() -> None:
    published = json.loads((CONTRACT_ROOT / "events/call.handoff.schema.json").read_text())
    published.pop("$schema")
    published.pop("$id")
    assert published == HANDOFF_PAYLOAD_ADAPTER.json_schema()


@pytest.mark.asyncio
async def test_v2_published_commands_match_current_client_paths_and_payloads() -> None:
    resources = []
    for version in ("v1", "v2"):
        path = CONTRACT_ROOT.parent / version / "openapi.yaml"
        resources.append(
            (
                path.as_uri(),
                Resource.from_contents(
                    yaml.safe_load(path.read_text()),
                    default_specification=DRAFT202012,
                ),
            )
        )
    registry = Registry().with_resources(resources)
    specification = yaml.safe_load((CONTRACT_ROOT / "openapi.yaml").read_text())
    assert set(specification["paths"]) == {
        "/api/v2/ingest/call-events",
        "/v1/calls/outbound",
        "/v1/calls/{engine_call_id}",
        "/v1/calls/{engine_call_id}/handoff",
        "/v2/handoffs/warm",
    }
    common = {"product_call_id": str(uuid4()), "tenant_id": "tenant", "trace_id": "trace"}
    commands = [
        ("/v1/calls/outbound", StartOutboundCallCommand(
            **common, agent_id="agent", to_number="+15550000001", from_number=None,
            metadata={"provider": "meta", "channel": "whatsapp"},
        )),
        ("/v1/calls/{engine_call_id}/handoff", HandoffCallCommand(
            **common, engine_call_id=str(uuid4()), handoff_e164="+15550000002", reason=None,
        )),
        ("/v2/handoffs/warm", StartWarmHandoffCommand(
            **common, engine_call_id=str(uuid4()), handoff_id="handoff", operator_user_id="user",
            intro_text="Operator joining", fallback_mode="browser_offline",
        )),
    ]
    for path, command in commands:
        reference = specification["paths"][path]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["$ref"]
        schema = {"$ref": (CONTRACT_ROOT / "openapi.yaml").as_uri() + reference}
        Draft202012Validator(schema, registry=registry).validate(command.to_payload())

    seen_requests: list[tuple[str, dict[str, str], dict[str, object]]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        seen_requests.append((request.url.path, dict(request.headers), payload))
        if request.url.path == "/v1/calls/outbound":
            return httpx.Response(
                201,
                json={
                    "schema_version": 1,
                    "product_call_id": payload["product_call_id"],
                    "engine_call_id": str(uuid4()),
                    "provider": "meta",
                    "provider_call_sid": "CA00000000000000000000000000000001",
                    "direction": "outbound",
                    "status": "dialing",
                    "trace_id": payload["trace_id"],
                    "created_at": "2026-09-07T12:00:00Z",
                },
            )
        if request.url.path == f"/v1/calls/{commands[1][1].engine_call_id}/handoff":
            return httpx.Response(
                200,
                json={
                    "schema_version": 1,
                    "product_call_id": payload["product_call_id"],
                    "engine_call_id": payload["engine_call_id"],
                    "status": "transfer_requested",
                    "handoff_e164": payload["handoff_e164"],
                    "trace_id": payload["trace_id"],
                },
            )
        if request.url.path == "/v2/handoffs/warm":
            return httpx.Response(
                202,
                json={
                    "schema_version": 2,
                    "handoff_id": payload["handoff_id"],
                    "engine_handoff_id": str(uuid4()),
                    "media_session_id": str(uuid4()),
                    "signaling_url": "/v2/handoffs/handoff/signaling",
                    "status": "bridging",
                    "trace_id": payload["trace_id"],
                    "expires_at": "2026-09-07T12:10:00Z",
                    "state": "intro_pending",
                },
            )
        return httpx.Response(404)

    client = HttpCallEngineClient(
        "http://call-engine.test",
        SERVICE_TOKEN,
        max_attempts=1,
        transport=httpx.MockTransport(handler),
    )
    await client.start_outbound_call(commands[0][1], idempotency_key=str(uuid4()))
    await client.handoff_call(commands[1][1], idempotency_key=str(uuid4()))
    await client.start_warm_handoff(commands[2][1], idempotency_key=str(uuid4()))

    assert [request[0] for request in seen_requests] == [
        "/v1/calls/outbound",
        f"/v1/calls/{commands[1][1].engine_call_id}/handoff",
        "/v2/handoffs/warm",
    ]
    for request, (_, command) in zip(seen_requests, commands, strict=True):
        _, headers, body = request
        assert headers["authorization"] == f"Bearer {SERVICE_TOKEN}"
        assert headers["idempotency-key"]
        assert body == command.to_payload()


@pytest.mark.asyncio
async def test_v2_ingest_route_accepts_published_created_fixture(
    client: AsyncClient, db_session: AsyncSession,
) -> None:
    event = json.loads((CONTRACT_ROOT / "fixtures/valid/call.created.json").read_text())
    await seed_default_call_policy_graph(
        db_session,
        tenant_id=event["tenant_id"],
        agent_id=event["payload"]["agent_id"],
        agent_version_id=event["payload"]["agent_version_id"],
        runtime_id=event["payload"]["runtime_id"],
        tenant_name="Contract tenant",
    )
    response = await client.post("/api/v2/ingest/call-events", json=event, headers=HEADERS)
    assert response.status_code == 202, response.text
    assert response.json()["projected_sequence"] == 1


def _stream(tenant_id: str, provider: str, channel: str, phase: str) -> list[dict]:
    base = {
        "schema_version": 2, "occurred_at": "2026-09-07T12:00:00Z",
        "product_call_id": str(uuid4()), "engine_call_id": str(uuid4()),
        "provider": provider, "channel": channel, "provider_call_sid": None,
        "tenant_id": tenant_id, "trace_id": "v2-handoff-regression",
    }
    handoff = {
        "source_event_type": "handoff.requested", "handoff_id": "hnd_one",
        "engine_handoff_id": str(uuid4()), "media_session_id": str(uuid4()),
        "operator_user_id": "usr_one", "expires_at": "2026-09-07T12:10:00Z",
        "state": "intro_pending", "fallback_mode": "browser_offline",
        "handoff_e164": None, "metadata": {"test": True},
    } if phase == "requested" else {
        "source_event_type": "handoff.fallback.transfer_requested",
        "handoff_e164": "+15550000003", "reason": "browser unavailable", "metadata": {},
    }
    events = [
        ("call.created", {
            "direction": "outbound", "status": "dialing", "agent_id": "agent-demo",
            "agent_version_id": "agent-version-demo", "runtime_id": None,
            "from_e164": "+15550000001", "to_e164": "+15550000002", "metadata": {},
        }),
        ("call.handoff", handoff),
        ("call.ended", {
            "status": "completed", "ended_at": "2026-09-07T12:00:30Z",
            "duration_seconds": 30, "metadata": {},
        }),
    ]
    return [
        {**base, "event_id": str(uuid4()), "sequence": index,
         "event_type": event_type, "payload": payload}
        for index, (event_type, payload) in enumerate(events, start=1)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("provider,channel,phase", [
    ("twilio", "pstn", "requested"), ("meta", "whatsapp", "requested"),
    ("fake", "browser", "requested"), ("twilio", "pstn", "fallback_transfer_requested"),
])
async def test_handoff_closes_gap_as_audit_and_replays_without_identity_changes(
    client: AsyncClient, db_session: AsyncSession, provider: str, channel: str, phase: str,
) -> None:
    tenant_id = str(uuid4())
    await seed_default_call_policy_graph(
        db_session,
        tenant_id=tenant_id,
        tenant_name="Handoff tenant",
    )
    created, handoff, ended = _stream(tenant_id, provider, channel, phase)
    for event in (created, ended):
        response = await client.post("/api/v2/ingest/call-events", json=event, headers=HEADERS)
        assert response.status_code == 202, response.text
    assert response.json()["status"] == "stored"
    assert response.json()["projected_sequence"] == 1
    response = await client.post("/api/v2/ingest/call-events", json=handoff, headers=HEADERS)
    assert response.status_code == 202, response.text
    assert response.json()["projected_sequence"] == 3
    assert response.json()["projected_events"] == 2
    call = (await db_session.execute(select(Call))).scalar_one()
    assert (call.status, call.provider, call.channel) == ("completed", provider, channel)
    raw_before = (await db_session.execute(select(CallEngineEventInbox).order_by(
        CallEngineEventInbox.sequence,
    ))).scalars().all()
    snapshots = [(row.event_id, row.sequence, deepcopy(row.raw_event)) for row in raw_before]
    for _ in range(2):
        replay = await client.post(
            f"/api/v1/ingest/call-events/{created['engine_call_id']}/replay", headers=HEADERS,
        )
        assert replay.status_code == 202, replay.text
        assert replay.json()["replayed_events"] == 3
        assert replay.json()["projected_sequence"] == 3
        await db_session.refresh(call)
        assert (call.status, call.provider, call.channel) == ("completed", provider, channel)
    rows = (await db_session.execute(select(CallEngineEventInbox).order_by(
        CallEngineEventInbox.sequence,
    ))).scalars().all()
    assert [(row.event_id, row.sequence, row.raw_event) for row in rows] == snapshots
    audits = (await db_session.execute(select(CallEvent).where(
        CallEvent.event_type == "call.handoff",
    ))).scalars().all()
    assert len(audits) == 1
    assert audits[0].payload == handoff["payload"]
    duplicate = await client.post("/api/v1/ingest/call-events", json=handoff, headers=HEADERS)
    assert duplicate.status_code == 202
    assert duplicate.json()["status"] == "duplicate"
    changed = deepcopy(handoff)
    changed["payload"]["metadata"]["changed"] = True
    conflict = await client.post("/api/v2/ingest/call-events", json=changed, headers=HEADERS)
    assert conflict.status_code == 409


@pytest.mark.asyncio
@pytest.mark.parametrize("changed", [
    {"tenant_id": "another-tenant"}, {"product_call_id": str(uuid4())},
    {"provider": "fake", "channel": "browser"},
])
async def test_handoff_cannot_reassign_tenant_or_original_call_transport(
    client: AsyncClient, db_session: AsyncSession, changed: dict,
) -> None:
    tenant_id = str(uuid4())
    await seed_default_call_policy_graph(
        db_session,
        tenant_id=tenant_id,
        tenant_name="Transport tenant",
    )
    created, handoff, _ = _stream(tenant_id, "twilio", "pstn", "requested")
    response = await client.post("/api/v2/ingest/call-events", json=created, headers=HEADERS)
    assert response.status_code == 202
    handoff.update(changed)
    response = await client.post("/api/v2/ingest/call-events", json=handoff, headers=HEADERS)
    assert response.status_code == 409, response.text
    call = (await db_session.execute(select(Call))).scalar_one()
    assert (call.provider, call.channel, call.status, call.projected_sequence) == (
        "twilio", "pstn", "queued", 1,
    )
    assert (await db_session.execute(select(CallEngineEventInbox).where(
        CallEngineEventInbox.event_id == handoff["event_id"],
    ))).scalar_one_or_none() is None


@pytest.mark.parametrize("change", [
    {"source_event_type": "handoff.bridged"}, {"handoff_channel": "pstn"},
    {"status": "completed"}, {"operator_user_id": ""}, {"engine_handoff_id": ""},
    {"expires_at": "2026-09-07T12:10:00"}, {"state": ""}, {"fallback_mode": ""},
])
def test_v2_handoff_rejects_undefined_or_malformed_payload(change: dict) -> None:
    _, handoff, _ = _stream("tenant", "twilio", "pstn", "requested")
    handoff["payload"].update(change)
    with pytest.raises(ValidationError):
        parse_call_engine_event(handoff)


@pytest.mark.asyncio
async def test_v2_route_requires_service_auth_and_schema_two(client: AsyncClient) -> None:
    created, handoff, _ = _stream("tenant", "twilio", "pstn", "requested")
    response = await client.post("/api/v2/ingest/call-events", json=created)
    assert response.status_code == 401
    created["schema_version"] = 1
    created.pop("channel")
    response = await client.post("/api/v2/ingest/call-events", json=created, headers=HEADERS)
    assert response.status_code == 422
    handoff["schema_version"] = 1
    handoff.pop("channel")
    response = await client.post("/api/v1/ingest/call-events", json=handoff, headers=HEADERS)
    assert response.status_code == 422

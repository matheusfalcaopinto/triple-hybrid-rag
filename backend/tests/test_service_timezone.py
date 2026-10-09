"""Offline authority, snapshot and receipt contracts for operational timezones."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import pytest
import yaml
from fastapi import HTTPException, Response
from jsonschema import Draft202012Validator
from pydantic import ValidationError
from sqlalchemy import delete, func, select

from control_plane.api.routers.calls import initiate_outbound_call
from control_plane.db.models.call import Call, CallEvent
from control_plane.db.models.campaign import CampaignEnrollment
from control_plane.db.models.establishment import Establishment
from control_plane.db.models.simulation import AgentSimulation
from control_plane.schemas.call import OutboundCallRequest
from control_plane.schemas.establishment import EstablishmentCreate, EstablishmentUpdate
from control_plane.schemas.simulation import SimulationCreateRequest
from control_plane.services.call_engine import (
    CallEngineError,
    StartAgentSimulationCommand,
    StartOutboundCallCommand,
)
from control_plane.services.campaign_service import campaign_service
from control_plane.services.simulation_service import create_simulation
from tests.test_agent_simulation_durability import (
    _CountingSimulationEngine,
    _persist_operator,
    _published_agent,
)
from tests.test_campaign_dialer import _lead, _seed_ready_campaign
from tests.test_outbound_policy import CapturingEngine


def _digest(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()).hexdigest()


class ReceiptEngine(_CountingSimulationEngine):
    """Protocol double; its synthetic receipt never represents real inference."""

    def __init__(self, fault=None):
        super().__init__()
        self.commands = []
        self.fault = fault

    async def start_agent_simulation(self, command, *, idempotency_key):
        self.commands.append(command)
        result = await super().start_agent_simulation(command, idempotency_key=idempotency_key)
        receipt = dict(result.effective_config)
        receipt.pop("config_sha256", None)
        receipt["service_timezone"] = getattr(command, "service_timezone", None)
        receipt["system_prompt_sha256"] = hashlib.sha256(
            (command.prompt + "\nsynthetic context " + str(receipt["service_timezone"])).encode(),
        ).hexdigest()
        if self.fault == "zone":
            receipt["service_timezone"] = "Asia/Tokyo"
        elif self.fault == "missing_zone":
            receipt.pop("service_timezone")
        elif self.fault == "effective_hash":
            receipt["system_prompt_sha256"] = "invalid"
        elif self.fault == "missing_effective_hash":
            receipt.pop("system_prompt_sha256")
        elif self.fault == "original_hash":
            receipt["prompt_sha256"] = receipt["system_prompt_sha256"]
        receipt["config_sha256"] = _digest(receipt)
        if self.fault == "digest":
            receipt["config_sha256"] = "f" * 64
        elif self.fault == "missing_digest":
            receipt.pop("config_sha256")
        return replace(result, effective_config=receipt)


@pytest.mark.parametrize("zone", ["UTC", "America/Sao_Paulo", "Asia/Tokyo"])
def test_establishment_accepts_zoneinfo_keys_unchanged(zone):
    assert EstablishmentCreate(name="Clinic", timezone=zone).timezone == zone
    assert EstablishmentUpdate(timezone=zone).timezone == zone


@pytest.mark.parametrize("zone", ["", "Mars/Olympus", "../UTC", "/etc/passwd", " UTC "])
@pytest.mark.parametrize("schema", [EstablishmentCreate, EstablishmentUpdate])
def test_establishment_rejects_invalid_timezone(schema, zone):
    with pytest.raises(ValidationError):
        schema(**({"name": "Clinic"} if schema is EstablishmentCreate else {}), timezone=zone)


def test_establishment_timezone_defaults_and_optional_update_remain_explicit():
    assert EstablishmentCreate(name="Clinic").timezone == "UTC"
    assert EstablishmentUpdate().model_dump(exclude_unset=True) == {}
    assert EstablishmentUpdate(timezone=None).timezone is None
    with pytest.raises(ValidationError):
        EstablishmentCreate(name="Clinic", timezone=None)


@pytest.mark.parametrize("zone", [None, "UTC", "Asia/Tokyo"])
def test_commands_preserve_optional_top_level_zone(zone):
    simulation = StartAgentSimulationCommand(
        simulation_id="sim", tenant_id="tenant", agent_id="agent", agent_version_id="version",
        call_id="call", trace_id="trace", prompt="unchanged", model_config={}, tools_config={},
        service_timezone=zone,
    )
    outbound = StartOutboundCallCommand(
        product_call_id="call", tenant_id="tenant", agent_id="agent", to_number="+15550000002",
        from_number=None, trace_id="trace", service_timezone=zone,
    )
    assert simulation.to_payload()["service_timezone"] == zone
    assert outbound.to_payload()["service_timezone"] == zone
    assert simulation.to_payload()["prompt"] == "unchanged"


@pytest.mark.parametrize("zone", ["absent", None, "UTC", "Asia/Tokyo"])
def test_published_outbound_zone_is_additive_and_optional(zone):
    root = Path(__file__).resolve().parents[2]
    specification = yaml.safe_load((root / "contracts/call-engine/v1/openapi.yaml").read_text())
    schema = specification["components"]["schemas"]["StartOutboundCallCommand"]
    payload = StartOutboundCallCommand(
        product_call_id=str(uuid4()), tenant_id="tenant", agent_id="agent",
        to_number="+15550000002", from_number=None, trace_id="trace",
    ).to_payload()
    if zone == "absent":
        payload.pop("service_timezone")
    else:
        payload["service_timezone"] = zone
    Draft202012Validator(schema).validate(payload)
    assert "service_timezone" not in schema["required"]


def test_published_v1_manifest_still_binds_all_artifacts():
    root = Path(__file__).resolve().parents[2]
    contract = root / "contracts/call-engine/v1"
    manifest = contract / "manifest.sha256"
    listed = set()
    for line in manifest.read_text().splitlines():
        digest, relative = line.split(maxsplit=1)
        path = root / relative
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        listed.add(path)
    assert listed == {path for path in contract.rglob("*") if path.is_file() and path != manifest}


async def _seed(session, zone="UTC", suffix="tz"):
    agent, version = await _published_agent(
        session, establishment_id=f"est_{suffix}", agent_id=f"agent_{suffix}",
        version_id=f"version_{suffix}",
    )
    establishment = await session.get(Establishment, agent.establishment_id)
    establishment.timezone = zone
    user = await _persist_operator(session, f"operator_{suffix}", agent.establishment_id)
    await session.flush()
    return agent, version, establishment, user


async def _create(session, agent, user, engine, request=None):
    return await create_simulation(
        session, agent_id=agent.id, user=user, engine_client=engine,
        request=request or SimulationCreateRequest(client_request_key=str(uuid4())),
        enforce_provider_mode=lambda request: None,
    )


async def test_simulation_authority_is_per_tenant_and_pinned_across_replay(db_session):
    engine = ReceiptEngine()
    for zone, suffix in [("UTC", "one"), ("Asia/Tokyo", "two")]:
        agent, version, establishment, user = await _seed(db_session, zone, suffix)
        request = SimulationCreateRequest(
            client_request_key=str(uuid4()), provider_mode="live", allow_live_provider=True,
            metadata={"service_timezone": "America/Sao_Paulo", "engine_receipt": {"spoof": True}},
        )
        created = await _create(db_session, agent, user, engine, request)
        assert created.response.operation_status == "succeeded"
        command = engine.commands[-1]
        assert command.tenant_id == establishment.id
        assert command.service_timezone == zone
        assert command.metadata["service_timezone"] == zone
        assert command.metadata["engine_receipt"] is None
        assert command.prompt == version.prompt
        saved = await db_session.get(AgentSimulation, created.response.simulation_id)
        assert saved.metadata_json["service_timezone"] == zone
        assert created.response.effective_config["service_timezone"] == zone
        establishment.timezone = "Europe/Lisbon"
        await db_session.commit()
        before = len(engine.commands)
        replay = await _create(db_session, agent, user, engine, request)
        assert replay.response == created.response
        assert len(engine.commands) == before
        assert saved.metadata_json["service_timezone"] == zone
        fresh = await _create(db_session, agent, user, engine)
        assert fresh.response.operation_status == "succeeded"
        assert engine.commands[-1].service_timezone == "Europe/Lisbon"


async def test_simulation_unauthorized_tenant_has_no_dispatch(db_session):
    own, _, _, user = await _seed(db_session, "UTC", "own")
    foreign, _, _, _ = await _seed(db_session, "Asia/Tokyo", "foreign")
    assert own.establishment_id != foreign.establishment_id
    engine = ReceiptEngine()
    with pytest.raises(HTTPException) as error:
        await _create(db_session, foreign, user, engine)
    assert error.value.status_code == 403
    assert engine.commands == []


@pytest.mark.parametrize("zone", ["", "Mars/Olympus"])
async def test_legacy_invalid_zone_blocks_simulation_before_engine(db_session, zone):
    agent, _, _, user = await _seed(db_session, zone)
    engine = ReceiptEngine()
    with pytest.raises(HTTPException) as error:
        await _create(db_session, agent, user, engine)
    assert error.value.status_code == 422
    assert error.value.detail["code"] == "invalid_service_timezone"
    assert engine.commands == []
    assert await db_session.scalar(select(func.count()).select_from(AgentSimulation)) == 0


async def test_missing_establishment_timezone_has_no_default(db_session):
    from control_plane.services.service_timezone import resolve_service_timezone

    with pytest.raises(HTTPException) as error:
        await resolve_service_timezone(db_session, "absent-establishment")
    assert error.value.status_code == 422
    assert error.value.detail["code"] == "invalid_service_timezone"


@pytest.mark.parametrize("fault", [
    "zone", "missing_zone", "effective_hash", "missing_effective_hash", "original_hash",
    "digest", "missing_digest",
])
async def test_live_receipt_divergence_fences_session(db_session, fault):
    agent, _, _, user = await _seed(db_session)
    engine = ReceiptEngine(fault)
    created = await _create(db_session, agent, user, engine, SimulationCreateRequest(
        client_request_key=str(uuid4()), provider_mode="live", allow_live_provider=True,
    ))
    assert created.response.operation_status == "uncertain"
    assert not created.response.can_submit
    assert created.response.engine_simulation_id  # Identity retained for cleanup.
    assert engine.starts == 1


class FailOnceEngine(CapturingEngine):
    async def start_outbound_call(self, command, *, idempotency_key):
        result = await super().start_outbound_call(command, idempotency_key=idempotency_key)
        if len(self.commands) == 1:
            raise CallEngineError("isolated uncertain dispatch")
        return result


async def test_manual_outbound_pins_zone_before_failed_dispatch_and_reuses_it(db_session, monkeypatch):
    agent, version, establishment, user = await _seed(db_session, "UTC")
    engine = FailOnceEngine()
    monkeypatch.setattr("control_plane.api.routers.calls.get_call_engine_client", lambda: engine)
    request = OutboundCallRequest(
        provider="fake", channel="pstn", to_e164="+15550002003", agent_id=agent.id,
        idempotency_key="timezone-replay",
    )
    with pytest.raises(HTTPException) as error:
        await initiate_outbound_call(request, db_session, user, Response(), establishment.id)
    assert error.value.status_code == 503
    assert engine.commands[0].service_timezone == "UTC"
    call = await db_session.scalar(select(Call).where(Call.establishment_id == establishment.id))
    snapshot = await db_session.scalar(select(CallEvent).where(
        CallEvent.call_id == call.id, CallEvent.event_type == "service_timezone_snapshot",
    ))
    assert snapshot.payload == {"service_timezone": "UTC"}
    establishment.timezone = "Asia/Tokyo"
    await db_session.commit()
    await initiate_outbound_call(request, db_session, user, Response(), establishment.id)
    assert len(engine.commands) == 2
    assert engine.commands[1].service_timezone == "UTC"
    assert engine.commands[1].metadata["call_plan_prompt"] == version.prompt
    assert engine.commands[1].metadata["prompt_sha256"] == hashlib.sha256(version.prompt.encode()).hexdigest()
    await initiate_outbound_call(request, db_session, user, Response(), establishment.id)
    assert len(engine.commands) == 2


async def test_manual_invalid_zone_has_zero_engine_dispatch(db_session, monkeypatch):
    agent, _, establishment, user = await _seed(db_session, "invalid-zone")
    engine = CapturingEngine()
    monkeypatch.setattr("control_plane.api.routers.calls.get_call_engine_client", lambda: engine)
    with pytest.raises(HTTPException) as error:
        await initiate_outbound_call(OutboundCallRequest(
            provider="fake", channel="pstn", to_e164="+15550002003", agent_id=agent.id,
            idempotency_key="invalid-zone",
        ), db_session, user, Response(), establishment.id)
    assert error.value.status_code == 422
    assert engine.commands == []


@pytest.mark.parametrize("zone", ["UTC", "Asia/Tokyo", "invalid-zone"])
async def test_campaign_uses_establishment_zone_not_schedule(db_session, zone):
    campaign = await _seed_ready_campaign(db_session, include_legacy_runtime=False)
    establishment = await db_session.get(Establishment, campaign.establishment_id)
    establishment.timezone = zone
    lead = _lead("timezone_lead", "+15550002004")
    enrollment = CampaignEnrollment(
        id="timezone_enrollment", campaign_id=campaign.id, lead_id=lead.id,
        status="in_progress", attempts=1,
    )
    db_session.add_all([lead, enrollment])
    await db_session.flush()
    engine = CapturingEngine()
    if zone == "invalid-zone":
        with pytest.raises(HTTPException) as error:
            await campaign_service.dispatch_enrollment(
                db_session, campaign, enrollment, lead, engine_client=engine,
            )
        assert error.value.status_code == 422
        assert engine.commands == []
        return
    call = await campaign_service.dispatch_enrollment(
        db_session, campaign, enrollment, lead, engine_client=engine,
    )
    assert engine.commands[0].service_timezone == zone
    assert campaign.schedule["timezone"] == "UTC"
    snapshot = await db_session.scalar(select(CallEvent).where(
        CallEvent.call_id == call.id, CallEvent.event_type == "service_timezone_snapshot",
    ))
    assert snapshot.payload == {"service_timezone": zone}


async def test_campaign_retry_keeps_first_zone_after_establishment_change(db_session):
    campaign = await _seed_ready_campaign(db_session, include_legacy_runtime=False)
    establishment = await db_session.get(Establishment, campaign.establishment_id)
    establishment.timezone = "Asia/Tokyo"
    lead = _lead("retry_lead", "+15550002005")
    enrollment = CampaignEnrollment(
        id="retry_enrollment", campaign_id=campaign.id, lead_id=lead.id,
        status="in_progress", attempts=1,
    )
    db_session.add_all([lead, enrollment])
    await db_session.flush()
    engine = FailOnceEngine()
    with pytest.raises(CallEngineError, match="isolated"):
        await campaign_service.dispatch_enrollment(
            db_session, campaign, enrollment, lead, engine_client=engine,
        )
    establishment.timezone = "UTC"
    await db_session.commit()
    await campaign_service.dispatch_enrollment(
        db_session, campaign, enrollment, lead, engine_client=engine,
    )
    assert len(engine.commands) == 2
    assert {command.service_timezone for command in engine.commands} == {"Asia/Tokyo"}
    assert len({command.product_call_id for command in engine.commands}) == 1


async def test_invalid_pinned_call_zone_is_rejected_without_rereading_tenant(db_session, monkeypatch):
    from control_plane.services import service_timezone

    agent, _, establishment, user = await _seed(db_session)
    engine = FailOnceEngine()
    monkeypatch.setattr("control_plane.api.routers.calls.get_call_engine_client", lambda: engine)
    request = OutboundCallRequest(
        provider="fake", channel="pstn", to_e164="+15550002003", agent_id=agent.id,
        idempotency_key="invalid-pinned-zone",
    )
    with pytest.raises(HTTPException):
        await initiate_outbound_call(request, db_session, user, Response(), establishment.id)
    snapshot = await db_session.scalar(select(CallEvent).where(
        CallEvent.event_type == "service_timezone_snapshot",
    ))
    snapshot.payload = {"service_timezone": None}
    await db_session.commit()

    async def forbidden_reread(*args):
        raise AssertionError("must not replace the pinned value")

    monkeypatch.setattr(service_timezone, "resolve_service_timezone", forbidden_reread)
    with pytest.raises(HTTPException) as error:
        await initiate_outbound_call(request, db_session, user, Response(), establishment.id)
    assert error.value.status_code == 422
    assert len(engine.commands) == 1


async def test_legacy_call_without_snapshot_cannot_invent_timezone_on_retry(db_session, monkeypatch):
    agent, _, establishment, user = await _seed(db_session)
    engine = FailOnceEngine()
    monkeypatch.setattr("control_plane.api.routers.calls.get_call_engine_client", lambda: engine)
    request = OutboundCallRequest(
        provider="fake", channel="pstn", to_e164="+15550002003", agent_id=agent.id,
        idempotency_key="missing-pinned-zone",
    )
    with pytest.raises(HTTPException):
        await initiate_outbound_call(request, db_session, user, Response(), establishment.id)
    await db_session.execute(delete(CallEvent).where(CallEvent.event_type == "service_timezone_snapshot"))
    establishment.timezone = "Asia/Tokyo"
    await db_session.commit()
    with pytest.raises(HTTPException) as error:
        await initiate_outbound_call(request, db_session, user, Response(), establishment.id)
    assert error.value.status_code == 409
    assert error.value.detail["code"] == "service_timezone_snapshot_missing"
    assert len(engine.commands) == 1
    assert await db_session.scalar(select(func.count()).select_from(CallEvent)) == 0

"""P0 contract/domain foundation tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError
from sqlalchemy import UniqueConstraint

from control_plane.db.models import (
    ApiKey,
    Call,
    CallToolLog,
    CampaignAttempt,
    EstablishmentCrmBinding,
    HandoffRequest,
    PhoneNumber,
    WhatsAppCallPermission,
)
from control_plane.schemas.ingest import parse_call_engine_event
from control_plane.services.capabilities import CAPABILITIES

REPO_ROOT = Path(__file__).resolve().parents[2]


def _unique_columns(model: type, name: str) -> tuple[str, ...]:
    for constraint in model.__table__.constraints:
        if isinstance(constraint, UniqueConstraint) and constraint.name == name:
            return tuple(column.name for column in constraint.columns)
    raise AssertionError(f"unique constraint not found: {name}")


def test_call_engine_v2_contract_separates_channel_from_provider() -> None:
    jsonschema = pytest.importorskip("jsonschema")
    openapi = yaml.safe_load((REPO_ROOT / "contracts/call-engine/v2/openapi.yaml").read_text())
    manifest = (REPO_ROOT / "contracts/call-engine/v2/manifest.sha256").read_text()
    envelope = json.loads(
        (REPO_ROOT / "contracts/call-engine/v2/events/envelope.schema.json").read_text()
    )
    valid_fixture = json.loads(
        (REPO_ROOT / "contracts/call-engine/v2/fixtures/valid/call.created.json").read_text()
    )
    invalid_fixture = json.loads(
        (
            REPO_ROOT / "contracts/call-engine/v2/fixtures/invalid/provider-as-channel.json"
        ).read_text()
    )

    assert openapi["components"]["schemas"]["Channel"]["enum"] == ["pstn", "whatsapp", "browser"]
    assert openapi["components"]["schemas"]["Provider"]["enum"] == ["twilio", "meta", "fake"]
    assert openapi["paths"]["/v1/calls/outbound"]["post"]["x-v1-compatible"] is True
    assert "contracts/call-engine/v2/events/envelope.schema.json" in manifest
    assert "contracts/call-engine/v2/fixtures/valid/call.created.json" in manifest
    assert envelope["properties"]["provider"]["enum"] == ["twilio", "meta", "fake"]
    assert envelope["properties"]["channel"]["enum"] == ["pstn", "whatsapp", "browser"]
    jsonschema.Draft202012Validator.check_schema(envelope)
    parse_call_engine_event(valid_fixture)
    assert valid_fixture["provider"] == "meta"
    assert valid_fixture["channel"] == "whatsapp"
    assert invalid_fixture["provider"] == "whatsapp"
    assert invalid_fixture["provider"] not in envelope["properties"]["provider"]["enum"]
    with pytest.raises(ValidationError):
        parse_call_engine_event(invalid_fixture)


def test_p0_domain_models_expose_required_constraints_and_fields() -> None:
    assert "channel" in Call.__table__.columns
    assert tuple(Call.__table__.columns["provider"].type.enums) == ("twilio", "meta", "fake")
    assert "channel" in PhoneNumber.__table__.columns
    assert tuple(PhoneNumber.__table__.columns["provider"].type.enums) == (
        "twilio",
        "meta",
        "fake",
    )

    assert _unique_columns(
        WhatsAppCallPermission,
        "uq_whatsapp_permissions_establishment_phone_provider",
    ) == ("establishment_id", "phone_e164", "provider")
    assert "lease_owner" in HandoffRequest.__table__.columns
    assert "locked_until" in HandoffRequest.__table__.columns

    assert CampaignAttempt.__tablename__ == "campaign_attempts"
    assert _unique_columns(
        CampaignAttempt,
        "uq_campaign_attempts_campaign_enrollment_attempt",
    ) == ("campaign_id", "enrollment_id", "attempt_number")
    assert "lease_owner" in CampaignAttempt.__table__.columns
    assert "locked_until" in CampaignAttempt.__table__.columns

    assert EstablishmentCrmBinding.__tablename__ == "establishment_crm_bindings"
    assert _unique_columns(
        EstablishmentCrmBinding,
        "uq_establishment_crm_bindings_est_provider_account",
    ) == ("establishment_id", "provider", "external_account_id")

    assert ApiKey.__tablename__ == "api_keys"
    assert _unique_columns(ApiKey, "uq_api_keys_key_hash") == ("key_hash",)
    assert not ApiKey.__table__.columns["establishment_id"].nullable
    assert "key_hash" in ApiKey.__table__.columns
    assert "key_prefix" in ApiKey.__table__.columns
    assert "rate_limit_per_minute" in ApiKey.__table__.columns

    for column in ("invocation_id", "trace_id", "schema_hash", "outcome"):
        assert column in CallToolLog.__table__.columns


def test_launch_capabilities_are_not_promoted_to_production_without_live_evidence() -> None:
    assert CAPABILITIES["crm.customer_lookup"].state == "candidate"
    assert CAPABILITIES["knowledge.textual_lookup"].state == "candidate"
    assert CAPABILITIES["handoff.live_transfer"].state == "candidate"
    assert CAPABILITIES["campaigns.dialer"].state == "candidate"
    assert CAPABILITIES["integrations.whatsapp_messaging"].state == "unavailable"

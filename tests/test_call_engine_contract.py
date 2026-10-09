from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
CONTRACT_ROOT = ROOT / "contracts" / "call-engine" / "v1"
VALID_FIXTURES = CONTRACT_ROOT / "fixtures" / "valid"
INVALID_FIXTURES = CONTRACT_ROOT / "fixtures" / "invalid"
EVENTS = {
    "call.created",
    "call.ringing",
    "call.in_progress",
    "call.answered",
    "call.ended",
    "call.failed",
    "amd.classified",
    "transcript.segment",
    "tool.started",
    "tool.completed",
    "recording.available",
    "runtime.error",
}


def _load_ingest_contract_model() -> type:
    spec = importlib.util.spec_from_file_location(
        "control_plane_ingest_contract",
        ROOT / "backend" / "src" / "control_plane" / "schemas" / "ingest.py",
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CallEngineEventEnvelopeV1


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    assert isinstance(value, dict)
    return value


def test_contract_has_one_valid_and_invalid_fixture_per_event() -> None:
    valid_names = {path.stem for path in VALID_FIXTURES.glob("*.json")}
    invalid_names = {path.stem for path in INVALID_FIXTURES.glob("*.json")}

    assert valid_names == EVENTS
    assert invalid_names == EVENTS


def test_all_valid_fixtures_load_into_strict_consumer_model() -> None:
    model = _load_ingest_contract_model()

    for fixture in sorted(VALID_FIXTURES.glob("*.json")):
        event = model.model_validate(_read_json(fixture))
        assert event.schema_version == 1
        assert event.sequence >= 1
        assert event.event_type == fixture.stem


def test_all_invalid_fixtures_are_rejected() -> None:
    model = _load_ingest_contract_model()

    for fixture in sorted(INVALID_FIXTURES.glob("*.json")):
        with pytest.raises(ValidationError):
            model.model_validate(_read_json(fixture))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema_version", 2),
        ("event_type", "call.provider_invented_this"),
        ("sequence", 0),
        ("occurred_at", "2026-08-24T12:00:00"),
    ],
)
def test_envelope_rejects_incompatible_or_unbounded_values(field: str, value: Any) -> None:
    model = _load_ingest_contract_model()
    payload = _read_json(VALID_FIXTURES / "call.created.json")
    payload[field] = value

    with pytest.raises(ValidationError):
        model.model_validate(payload)


def test_envelope_rejects_extra_fields_but_metadata_is_extensible() -> None:
    model = _load_ingest_contract_model()
    payload = _read_json(VALID_FIXTURES / "call.created.json")
    payload["unexpected"] = True

    with pytest.raises(ValidationError):
        model.model_validate(payload)

    payload.pop("unexpected")
    payload["payload"]["metadata"]["future_optional_field"] = {"nested": True}
    model.model_validate(payload)


def test_json_schema_envelope_references_every_typed_payload() -> None:
    envelope = _read_json(CONTRACT_ROOT / "events" / "envelope.schema.json")

    assert set(envelope["properties"]["event_type"]["enum"]) == EVENTS
    assert envelope["additionalProperties"] is False
    assert len(envelope["oneOf"]) == len(EVENTS)
    for event_type in EVENTS:
        schema_path = CONTRACT_ROOT / "events" / f"{event_type}.schema.json"
        schema = _read_json(schema_path)
        assert schema["additionalProperties"] is False
        assert schema["type"] == "object"


def test_openapi_declares_commands_errors_auth_and_event_ingest() -> None:
    spec = yaml.safe_load((CONTRACT_ROOT / "openapi.yaml").read_text())

    assert spec["openapi"] == "3.1.0"
    assert spec["components"]["securitySchemes"]["serviceBearer"]["scheme"] == "bearer"
    assert "/v1/calls/outbound" in spec["paths"]
    assert "/v1/calls/{engine_call_id}/end" in spec["paths"]
    assert "/v1/calls/{engine_call_id}/events" in spec["paths"]
    ingest = spec["paths"]["/api/v1/ingest/call-events"]["post"]
    assert ingest["requestBody"]["content"]["application/json"]["schema"]["$ref"] == (
        "./events/envelope.schema.json"
    )
    assert set(ingest["responses"]) >= {"202", "400", "401", "409", "422", "429", "503"}


def test_manifest_checksums_cover_every_published_contract_file() -> None:
    manifest = CONTRACT_ROOT / "manifest.sha256"
    listed: set[Path] = set()

    for line in manifest.read_text().splitlines():
        expected, relative = line.split(maxsplit=1)
        path = ROOT / relative
        listed.add(path)
        assert path.is_file()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected

    published = {path for path in CONTRACT_ROOT.rglob("*") if path.is_file() and path != manifest}
    assert listed == published

from __future__ import annotations

from typing import Any

import pytest

from triple_hybrid_rag.cli_graph import _candidate_fact_from_payload

DOCUMENT = "11111111-1111-4111-8111-111111111111"
CHUNK = "22222222-2222-4222-8222-222222222222"
OCCURRENCE = "33333333-3333-4333-8333-333333333333"
OTHER_OCCURRENCE = "44444444-4444-4444-8444-444444444444"


def _payload() -> dict[str, Any]:
    return {
        "tenant_id": "tenant-a",
        "subject": "Alpha",
        "predicate": "MENTIONS",
        "object_value": "Beta",
        "confidence": 0.9,
        "document_id": DOCUMENT,
        "chunk_id": CHUNK,
        "evidence": [
            {
                "evidence_id": "public-evidence-id",
                "document_id": DOCUMENT,
                "chunk_id": CHUNK,
                "occurrence_id": OCCURRENCE,
            }
        ],
    }


@pytest.mark.parametrize("explicit", [True, False])
def test_cli_preserves_proven_candidate_occurrence(explicit: bool) -> None:
    payload = _payload()
    if explicit:
        payload["occurrence_id"] = OCCURRENCE
    candidate = _candidate_fact_from_payload(payload, tenant_id="tenant-a")
    assert candidate.occurrence_id == OCCURRENCE
    assert candidate.evidence_links[0].evidence_id == "public-evidence-id"
    assert candidate.evidence_links[0].occurrence_id == OCCURRENCE


def test_cli_preserves_legacy_identity_and_ambiguous_occurrences() -> None:
    payload = _payload()
    single = _candidate_fact_from_payload(payload, tenant_id="tenant-a")
    payload["evidence"].append(
        {**payload["evidence"][0], "evidence_id": "second", "occurrence_id": OTHER_OCCURRENCE}
    )
    ambiguous = _candidate_fact_from_payload(payload, tenant_id="tenant-a")
    assert ambiguous.occurrence_id is None
    assert ambiguous.fact_id == single.fact_id
    assert len(ambiguous.evidence_links) == 2
    for evidence in payload["evidence"]:
        evidence.pop("occurrence_id")
    legacy = _candidate_fact_from_payload(payload, tenant_id="tenant-a")
    assert legacy.occurrence_id is None
    assert legacy.fact_id == single.fact_id


@pytest.mark.parametrize("field", ["document_id", "chunk_id"])
def test_cli_does_not_borrow_occurrences_from_other_content(field: str) -> None:
    payload = _payload()
    payload[field] = "55555555-5555-4555-8555-555555555555"
    candidate = _candidate_fact_from_payload(payload, tenant_id="tenant-a")
    assert candidate.occurrence_id is None
    payload["occurrence_id"] = OCCURRENCE
    with pytest.raises(ValueError, match="occurrence_id.*matching evidence"):
        _candidate_fact_from_payload(payload, tenant_id="tenant-a")


def test_cli_rejects_conflicting_explicit_occurrence() -> None:
    payload = _payload()
    payload["occurrence_id"] = OTHER_OCCURRENCE
    with pytest.raises(ValueError, match="occurrence_id.*matching evidence"):
        _candidate_fact_from_payload(payload, tenant_id="tenant-a")


@pytest.mark.parametrize("value", [False, 42, {}, [], "", " ", "not-an-occurrence"])
@pytest.mark.parametrize("location", ["candidate", "evidence"])
def test_cli_rejects_invalid_occurrence_references(value: Any, location: str) -> None:
    payload = _payload()
    target = payload if location == "candidate" else payload["evidence"][0]
    target["occurrence_id"] = value
    with pytest.raises(ValueError, match="occurrence_id"):
        _candidate_fact_from_payload(payload, tenant_id="tenant-a")


def test_cli_rejects_malformed_evidence_without_silently_discarding_it() -> None:
    payload = _payload()
    payload["evidence"].append("missing origin")
    with pytest.raises(ValueError, match="evidence.*object"):
        _candidate_fact_from_payload(payload, tenant_id="tenant-a")


def test_cli_rejects_foreign_tenant_occurrence_evidence() -> None:
    payload = _payload()
    payload["evidence"][0]["tenant_id"] = "tenant-b"
    with pytest.raises(ValueError, match="tenant_id must match"):
        _candidate_fact_from_payload(payload, tenant_id="tenant-a")

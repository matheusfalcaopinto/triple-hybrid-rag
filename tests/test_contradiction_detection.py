from __future__ import annotations

from datetime import datetime

import pytest

from triple_hybrid_rag.graph.contradiction_detection import (  # pyright: ignore[reportMissingImports]
    ContradictionDetectionConfig,
    ContradictionDetector,
    ContradictionType,
    FactClaim,
    NumericalRangeRule,
    detect_contradictions,
)

NOW = datetime(2026, 5, 15, 12, 0, 0)


def _fact(
    fact_id: str,
    subject: str,
    predicate: str,
    object_value: str,
    *,
    confidence: float = 0.9,
    valid_from: datetime | None = NOW,
    valid_until: datetime | None = None,
    metadata: dict[str, object] | None = None,
) -> FactClaim:
    return FactClaim(
        tenant_id="tenant-a",
        fact_id=fact_id,
        subject=subject,
        predicate=predicate,
        object_value=object_value,
        confidence=confidence,
        valid_from=valid_from,
        valid_until=valid_until,
        source_id=f"source-{fact_id}",
        metadata=metadata or {},
    )


def test_same_subject_predicate_with_different_object_is_detected() -> None:
    existing = _fact("fact-existing", "Acme", "owned_by", "Globex", confidence=0.8)
    candidate = _fact("fact-candidate", " acme ", "OWNED BY", "Initech", confidence=0.9)

    findings = detect_contradictions([candidate], [existing])

    assert len(findings) == 1
    finding = findings[0]
    assert finding.contradiction_type is ContradictionType.SAME_PREDICATE_DIFFERENT_OBJECT
    assert finding.conflicting_fact == existing
    assert finding.score == pytest.approx(0.824)
    assert finding.escalation is not None
    assert finding.claim_chain_metadata["link_type"] == "contradicts"
    assert finding.claim_chain_metadata["metadata"]["conflict_id"] == "fact-existing"


def test_same_predicate_match_with_same_object_is_not_contradiction() -> None:
    existing = _fact("fact-existing", "Acme", "owned_by", "Globex")
    candidate = _fact("fact-candidate", "ACME", "OWNED_BY", "globex")

    assert detect_contradictions([candidate], [existing]) == ()


def test_mutually_exclusive_location_at_same_valid_time_is_detected() -> None:
    existing = _fact("fact-existing", "Shipment 42", "located_in", "Berlin")
    candidate = _fact("fact-candidate", "Shipment 42", "located_in", "Paris")

    findings = ContradictionDetector().detect([candidate], [existing])

    location_findings = [
        finding
        for finding in findings
        if finding.contradiction_type is ContradictionType.MUTUALLY_EXCLUSIVE_LOCATION
    ]

    assert len(location_findings) == 1
    assert location_findings[0].score == pytest.approx(0.936)
    assert location_findings[0].escalation is not None
    assert "same valid time" in location_findings[0].reason


def test_expired_location_window_does_not_conflict_with_current_location() -> None:
    existing = _fact(
        "fact-existing",
        "Shipment 42",
        "located_in",
        "Berlin",
        valid_from=datetime(2026, 5, 1),
        valid_until=datetime(2026, 5, 2),
    )
    candidate = _fact(
        "fact-candidate",
        "Shipment 42",
        "located_in",
        "Paris",
        valid_from=datetime(2026, 5, 15),
    )

    assert ContradictionDetector().detect([candidate], [existing]) == ()


def test_numerical_value_outside_plausible_range_is_detected_against_rule() -> None:
    config = ContradictionDetectionConfig(
        escalation_threshold=0.75,
        numerical_range_rules=(
            NumericalRangeRule("temperature_c", minimum=-90.0, maximum=60.0, unit="C"),
        ),
    )
    candidate = _fact(
        "fact-candidate",
        "Warehouse A",
        "temperature_c",
        "125 C",
        confidence=0.95,
    )

    findings = ContradictionDetector(config).detect([candidate], [])

    assert len(findings) == 1
    finding = findings[0]
    assert finding.contradiction_type is ContradictionType.NUMERICAL_RANGE_VIOLATION
    assert finding.conflicting_rule is not None
    assert finding.score == pytest.approx(0.969)
    assert finding.escalation is not None
    assert finding.claim_chain_metadata["metadata"]["conflict_kind"] == "rule"


def test_numerical_value_inside_plausible_range_is_not_flagged() -> None:
    config = ContradictionDetectionConfig(
        numerical_range_rules=(NumericalRangeRule("battery_percent", minimum=0, maximum=100),)
    )
    candidate = _fact("fact-candidate", "Device 7", "battery_percent", "85")

    assert ContradictionDetector(config).detect([candidate], []) == ()


def test_escalation_respects_configurable_threshold() -> None:
    config = ContradictionDetectionConfig(escalation_threshold=0.95)
    existing = _fact("fact-existing", "Acme", "owned_by", "Globex", confidence=0.7)
    candidate = _fact("fact-candidate", "Acme", "owned_by", "Initech", confidence=0.7)

    finding = ContradictionDetector(config).detect([candidate], [existing])[0]

    assert finding.score == pytest.approx(0.788)
    assert finding.escalation is None


def test_findings_are_deterministic_and_claim_chain_compatible() -> None:
    existing = _fact("fact-existing", "Acme", "owned_by", "Globex")
    candidate = _fact("fact-candidate", "Acme", "owned_by", "Initech")

    first = detect_contradictions([candidate], [existing])[0]
    second = detect_contradictions([candidate], [existing])[0]

    assert first.finding_id == second.finding_id
    assert first.score == second.score
    assert first.claim_chain_metadata == second.claim_chain_metadata
    assert first.claim_chain_metadata["owner_type"] == "candidate_fact"
    assert first.claim_chain_metadata["source_type"] == "contradiction_detection"
    assert first.claim_chain_metadata["status_effect"] == "disputed"


def test_mapping_payloads_allow_extraction_style_validation_without_infrastructure() -> None:
    candidate = {
        "tenant_id": "tenant-a",
        "fact_id": "candidate-map",
        "subject": "Acme",
        "predicate": "owned_by",
        "object_value": "Initech",
        "confidence": 0.91,
        "t_valid": NOW.isoformat(),
        "metadata": {"claim_id": "claim-123"},
    }
    existing = {
        "tenant_id": "tenant-a",
        "fact_id": "existing-map",
        "subject": "Acme",
        "predicate": "owned_by",
        "object": "Globex",
        "confidence": 0.92,
        "valid_from": NOW,
    }

    findings = ContradictionDetector().detect([candidate], [existing])

    assert len(findings) == 1
    assert findings[0].candidate_fact.metadata["claim_id"] == "claim-123"
    assert findings[0].conflicting_fact is not None
    assert findings[0].conflicting_fact.fact_id == "existing-map"


def test_tenant_scope_prevents_cross_tenant_contradictions() -> None:
    candidate = _fact("candidate", "Acme", "owned_by", "Initech")
    existing = FactClaim(
        tenant_id="tenant-b",
        fact_id="existing",
        subject="Acme",
        predicate="owned_by",
        object_value="Globex",
    )

    assert detect_contradictions([candidate], [existing]) == ()

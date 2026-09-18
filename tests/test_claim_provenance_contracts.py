from dataclasses import replace
from datetime import datetime

from triple_hybrid_rag.contracts import Claim, ClaimReviewStatus, stable_claim_id

CREATED_AT = datetime(2026, 5, 6, 12, 0, 0)
UPDATED_AT = datetime(2026, 5, 6, 12, 30, 0)


def _stable_claim_id(
    *,
    tenant_id: str = "tenant-a",
    normalized_claim_text: str = "refunds require receipts within 30 days",
    source_checksum: str = "sha256:source-doc",
    source_span_id: str = "span-7:120-169",
    evidence_ids: list[str] | None = None,
    extractor_id: str = "claim-extractor",
    extractor_version: str = "2026.05",
    model_id: str = "claim-model",
    provider: str = "local",
    provider_version: str = "v1",
) -> str:
    return stable_claim_id(
        tenant_id=tenant_id,
        normalized_claim_text=normalized_claim_text,
        source_checksum=source_checksum,
        source_span_id=source_span_id,
        evidence_ids=evidence_ids or ["evidence-2", "evidence-1"],
        extractor_id=extractor_id,
        extractor_version=extractor_version,
        model_id=model_id,
        provider=provider,
        provider_version=provider_version,
    )


def _claim() -> Claim:
    return Claim(
        claim_id=_stable_claim_id(),
        tenant_id="tenant-a",
        claim_text="Refunds require receipts within 30 days.",
        normalized_claim_text="refunds require receipts within 30 days",
        source_document_id="11111111-4141-4000-8000-000000000001",
        source_chunk_id="11111111-4141-4000-8000-000000000002",
        source_span_id="span-7:120-169",
        evidence_ids=["evidence-1", "evidence-2"],
        source_checksum="sha256:source-doc",
        extractor_id="claim-extractor",
        extractor_version="2026.05",
        compiler_model="claim-compiler-v1",
        model_id="claim-model",
        provider="local",
        provider_version="v1",
        extraction_strategy="sentence-boundary-v1",
        confidence=0.91,
        review_status=ClaimReviewStatus.REVIEW_REQUIRED,
        supersedes_claim_id="claim_v1:sha256:older",
        contradicts_claim_id="claim_v1:sha256:conflict",
        metadata={"source": "unit-test", "review": {"required": True}},
        created_at=CREATED_AT,
        updated_at=UPDATED_AT,
    )


def test_claim_to_dict_from_dict_round_trip_preserves_required_fields() -> None:
    claim = _claim()

    payload = claim.to_dict()
    restored = Claim.from_dict(payload)

    assert restored == claim
    assert payload == {
        "claim_id": claim.claim_id,
        "tenant_id": "tenant-a",
        "claim_text": "Refunds require receipts within 30 days.",
        "normalized_claim_text": "refunds require receipts within 30 days",
        "source_document_id": "11111111-4141-4000-8000-000000000001",
        "source_chunk_id": "11111111-4141-4000-8000-000000000002",
        "source_span_id": "span-7:120-169",
        "occurrence_id": None,
        "evidence_ids": ["evidence-1", "evidence-2"],
        "source_checksum": "sha256:source-doc",
        "extractor_id": "claim-extractor",
        "extractor_version": "2026.05",
        "compiler_model": "claim-compiler-v1",
        "model_id": "claim-model",
        "provider": "local",
        "provider_version": "v1",
        "extraction_strategy": "sentence-boundary-v1",
        "confidence": 0.91,
        "review_status": "review_required",
        "supersedes_claim_id": "claim_v1:sha256:older",
        "contradicts_claim_id": "claim_v1:sha256:conflict",
        "metadata": {"source": "unit-test", "review": {"required": True}},
        "created_at": CREATED_AT.isoformat(),
        "updated_at": UPDATED_AT.isoformat(),
    }


def test_claim_json_round_trip_preserves_review_status_enum() -> None:
    claim = _claim()

    restored = Claim.from_json(claim.to_json())

    assert restored == claim
    assert restored.review_status is ClaimReviewStatus.REVIEW_REQUIRED


def test_claim_occurrence_round_trip_keeps_legacy_identity_and_reads_old_payload() -> None:
    from dataclasses import replace

    legacy = _claim()
    current = replace(legacy, occurrence_id="11111111-4141-4000-8000-000000000003")
    assert Claim.from_json(current.to_json()) == current
    assert current.claim_id == legacy.claim_id
    old_payload = legacy.to_dict()
    old_payload.pop("occurrence_id")
    assert Claim.from_dict(old_payload) == legacy


def test_stable_claim_id_is_stable_for_identical_inputs() -> None:
    first = _stable_claim_id(evidence_ids=["evidence-1", "evidence-2"])
    second = _stable_claim_id(evidence_ids=["evidence-2", "evidence-1"])

    assert first == second
    assert first.startswith("claim_v1:sha256:")


def test_stable_claim_id_changes_for_immutable_identity_inputs() -> None:
    baseline = _stable_claim_id()

    variants = [
        _stable_claim_id(tenant_id="tenant-b"),
        _stable_claim_id(normalized_claim_text="refunds require manager approval"),
        _stable_claim_id(source_checksum="sha256:different-source"),
        _stable_claim_id(source_span_id="span-8:10-50"),
        _stable_claim_id(evidence_ids=["evidence-3"]),
        _stable_claim_id(extractor_id="other-extractor"),
        _stable_claim_id(extractor_version="2026.06"),
        _stable_claim_id(model_id="other-model"),
        _stable_claim_id(provider="remote"),
        _stable_claim_id(provider_version="v2"),
    ]

    assert all(claim_id != baseline for claim_id in variants)


def test_stable_claim_id_excludes_mutable_claim_fields() -> None:
    claim = _claim()

    recomputed = stable_claim_id(
        tenant_id=claim.tenant_id,
        normalized_claim_text=claim.normalized_claim_text,
        source_checksum=claim.source_checksum,
        source_span_id=claim.source_span_id,
        evidence_ids=claim.evidence_ids,
        extractor_id=claim.extractor_id,
        extractor_version=claim.extractor_version,
        model_id=claim.model_id,
        provider=claim.provider,
        provider_version=claim.provider_version,
    )

    mutated = replace(
        claim,
        confidence=0.2,
        review_status=ClaimReviewStatus.REJECTED,
        supersedes_claim_id=None,
        contradicts_claim_id=None,
        metadata={"changed": True},
        created_at=datetime(2026, 5, 7, 1, 0, 0),
        updated_at=datetime(2026, 5, 7, 1, 30, 0),
    )

    assert recomputed == claim.claim_id
    assert (
        stable_claim_id(
            tenant_id=mutated.tenant_id,
            normalized_claim_text=mutated.normalized_claim_text,
            source_checksum=mutated.source_checksum,
            source_span_id=mutated.source_span_id,
            evidence_ids=mutated.evidence_ids,
            extractor_id=mutated.extractor_id,
            extractor_version=mutated.extractor_version,
            model_id=mutated.model_id,
            provider=mutated.provider,
            provider_version=mutated.provider_version,
        )
        == claim.claim_id
    )

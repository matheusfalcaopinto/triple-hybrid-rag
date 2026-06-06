# pyright: reportMissingImports=false, reportMissingTypeStubs=false, reportExplicitAny=false, reportAny=false

from __future__ import annotations

import json
from typing import Any, cast

from triple_hybrid_rag.export.wiki import (
    WikiClaimChainSnapshot,
    WikiClaimSnapshot,
    WikiDocumentSnapshot,
    WikiExportSnapshot,
    build_wiki_export_bundle,
)


def test_export_marks_superseded_non_authoritative_and_disputed_not_false_deterministically() -> (
    None
):
    snapshot = WikiExportSnapshot(
        tenant_id="tenant-a",
        collection="docs",
        documents=(
            WikiDocumentSnapshot(
                document_id="doc-chain",
                tenant_id="tenant-a",
                title="Claim Chain Source",
                source_checksum="sha256:doc-chain",
                collection="docs",
                claim_ids=("claim-current", "claim-disputed", "claim-old"),
            ),
        ),
        claims=(
            _claim("claim-current", "Current claim replaces the old claim."),
            _claim("claim-old", "Old claim remains auditable."),
            _claim("claim-disputed", "Disputed claim needs review."),
        ),
        claim_chains=(
            WikiClaimChainSnapshot(
                chain_id="chain-supersedes-001",
                tenant_id="tenant-a",
                source_claim_id="claim-current",
                target_claim_id="claim-old",
                link_type="supersedes",
                status_effect="superseded",
                source_type="review_action",
                source_event_id="review-event-72-supersedes",
                reviewer_subject_id="reviewer-1",
                confidence=0.9,
            ),
            WikiClaimChainSnapshot(
                chain_id="chain-contradicts-001",
                tenant_id="tenant-a",
                source_claim_id="claim-disputed",
                target_claim_id="claim-current",
                link_type="contradicts",
                status_effect="disputed",
                source_type="promotion_conflict",
                source_event_id="promotion-conflict-72",
                reviewer_subject_id="reviewer-2",
                confidence=0.8,
            ),
            WikiClaimChainSnapshot(
                chain_id="chain-cross-tenant-ignored",
                tenant_id="tenant-b",
                source_claim_id="claim-b",
                target_claim_id="claim-old",
                link_type="invalidates",
                status_effect="invalidated",
                source_type="manual_import_metadata",
                source_event_id="tenant-b-event",
            ),
        ),
    )

    first = build_wiki_export_bundle(snapshot, generated_at="2026-05-07T00:00:00Z")
    second = build_wiki_export_bundle(snapshot, generated_at="2026-05-08T00:00:00Z")

    comparable_paths = sorted(path for path in first.logical_files if path != "manifest.json")
    assert comparable_paths == sorted(
        path for path in second.logical_files if path != "manifest.json"
    )
    assert [first.logical_files[path] for path in comparable_paths] == [
        second.logical_files[path] for path in comparable_paths
    ]
    assert first.content_hash == second.content_hash
    assert {
        "claims/claim-current-current-claim-replaces-the-old-claim.md",
        "claims/claim-disputed-disputed-claim-needs-review.md",
        "claims/claim-old-old-claim-remains-auditable.md",
    }.issubset(first.logical_files)

    old_record = _claim_record_from_file(
        first.logical_files["claims/claim-old-old-claim-remains-auditable.md"]
    )
    current_record = _claim_record_from_file(
        first.logical_files["claims/claim-current-current-claim-replaces-the-old-claim.md"]
    )
    disputed_record = _claim_record_from_file(
        first.logical_files["claims/claim-disputed-disputed-claim-needs-review.md"]
    )

    assert old_record["lifecycle_status"] == "superseded"
    assert old_record["authority"] == "non_authoritative"
    old_summary = cast(dict[str, Any], old_record["chain_summary"])
    old_incoming = cast(list[dict[str, Any]], old_summary["incoming"])
    assert old_summary["current_claim_id"] == "claim-current"
    assert old_incoming[0]["link_type"] == "supersedes"
    assert old_incoming[0]["source_event_id"] == "review-event-72-supersedes"
    assert current_record["lifecycle_status"] == "disputed"
    assert current_record["authority"] == "review_required"
    assert current_record["review_required"] is True
    assert disputed_record["lifecycle_status"] == "disputed"
    assert disputed_record["authority"] == "review_required"
    assert "tenant-b-event" not in b"\n".join(first.logical_files.values()).decode("utf-8")


def _claim(claim_id: str, text: str) -> WikiClaimSnapshot:
    return WikiClaimSnapshot(
        claim_id=claim_id,
        tenant_id="tenant-a",
        claim_text=text,
        normalized_claim_text=text.lower().rstrip("."),
        review_status="approved",
        source_document_id="doc-chain",
        source_chunk_id=f"chunk-{claim_id}",
        source_span_id=f"span-{claim_id}",
        evidence_ids=(f"ev-{claim_id}",),
    )


def _claim_record_from_file(content: bytes) -> dict[str, Any]:
    text = content.decode("utf-8")
    fenced = text.split("```json\n", 1)[1].split("\n```", 1)[0]
    record = json.loads(fenced)
    assert isinstance(record, dict)
    return cast(dict[str, Any], record)

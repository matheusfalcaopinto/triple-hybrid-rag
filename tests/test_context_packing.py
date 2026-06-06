# ruff: noqa: E402

from __future__ import annotations

import pytest

pytest.importorskip("openai")

from triple_hybrid_rag.retrieval.context_packing import (
    ContextCandidate,
    ContextPacker,
    ContextPackingBudget,
)


def test_packed_context_preserves_heading_and_span_metadata() -> None:
    packer = ContextPacker(
        ContextPackingBudget(max_tokens=80, max_candidates=3, near_clone_threshold=0.75)
    )
    candidates = [
        ContextCandidate(
            text="Refunds require an itemized receipt within 30 days.",
            score=0.96,
            citation_label="[c1]",
            evidence_id="evidence-1",
            document_id="doc-1",
            chunk_id="chunk-1",
            page=2,
            span_start=10,
            span_end=62,
            heading_path=("Policies", "Refunds"),
            metadata={"source_uri": "file:///policy.pdf"},
        ),
        ContextCandidate(
            text="Refunds require an itemized receipt within thirty days.",
            score=0.92,
            citation_label="[c2]",
            evidence_id="evidence-duplicate",
            document_id="doc-1",
            chunk_id="chunk-duplicate",
            page=2,
            span_start=10,
            span_end=64,
            heading_path=("Policies", "Refunds"),
        ),
        ContextCandidate(
            text="Manager approval is required for refunds over 500 dollars.",
            score=0.7,
            citation_label="[c3]",
            evidence_id="evidence-2",
            document_id="doc-2",
            chunk_id="chunk-2",
            page=4,
            span_start=100,
            span_end=158,
            heading_path=("Approvals",),
        ),
    ]

    packed = packer.pack(candidates)

    assert packed.candidate_count == 3
    assert packed.omitted_count == 1
    assert packed.evidence_ids == ["evidence-1", "evidence-2"]
    first = packed.items[0]
    assert first.citation_label == "[c1]"
    assert first.heading_path == ("Policies", "Refunds")
    assert first.document_id == "doc-1"
    assert first.page == 2
    assert first.span_start == 10
    assert first.span_end == 62
    assert first.metadata["source_uri"] == "file:///policy.pdf"
    assert "[c1] | Policies > Refunds" in packed.text


def test_packer_enforces_token_and_candidate_budgets() -> None:
    packer = ContextPacker(ContextPackingBudget(max_tokens=8, max_candidates=1))

    packed = packer.pack(
        [
            {"text": "short cited context", "score": 0.9, "evidence_id": "e1"},
            {"text": "another short cited context", "score": 0.8, "evidence_id": "e2"},
        ]
    )

    assert len(packed.items) == 1
    assert packed.token_count <= 8
    assert packed.omitted_count == 1

"""Occurrence provenance must survive the runtime's citation conversion."""

from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace
from uuid import uuid4

import pytest

from triple_hybrid_rag.citations import verify_answer_citations
from triple_hybrid_rag.retrieval.service import (
    _citation_explain_payload,
    _coerce_result,
    _expand_to_parents,
    _hydrate_results_from_occurrence_view,
)
from triple_hybrid_rag.types import SearchChannel, SearchResult


def _payload(*, legacy: bool = False):
    result = SearchResult(
        occurrence_id=None if legacy else uuid4(),
        text="The answer beacon is cerulean.",
        metadata={"char_start": 0, "char_end": 29},
    )
    return result, _citation_explain_payload([result], tenant_id="tenant-a", refused=False)


@pytest.mark.parametrize("legacy", [False, True])
def test_runtime_citation_roundtrip_preserves_occurrence_and_zero_offset(legacy):
    result, payload = _payload(legacy=legacy)
    expected = str(result.occurrence_id) if result.occurrence_id else None
    citation = payload["_citation_objects"][0]
    evidence = citation.evidence_links[0]
    span = payload["source_spans"][evidence.evidence_id]
    assert citation.occurrence_id == evidence.occurrence_id == expected
    assert payload["citations"][0]["occurrence_id"] == expected
    assert payload["evidence"][evidence.evidence_id]["occurrence_id"] == expected
    assert span["occurrence_id"] == expected
    assert span["span_offsets"]["char_start"] == 0
    verdict = verify_answer_citations(
        "The answer beacon is cerulean [c1].",
        [citation],
        evidence_map={evidence.evidence_id: evidence},
        source_spans={evidence.evidence_id: span},
        tenant_id="tenant-a",
    )
    assert verdict.accepted


@pytest.mark.parametrize("replaced_surface", ["citation", "evidence", "span"])
def test_verifier_rejects_different_occurrence_even_with_identical_content(replaced_surface):
    _, payload = _payload()
    citation = payload["_citation_objects"][0]
    evidence = citation.evidence_links[0]
    span = payload["source_spans"][evidence.evidence_id]
    other_occurrence = str(uuid4())
    if replaced_surface == "citation":
        citation = replace(citation, occurrence_id=other_occurrence)
    elif replaced_surface == "evidence":
        evidence = replace(evidence, occurrence_id=other_occurrence)
    else:
        span = {**span, "occurrence_id": other_occurrence}
    verdict = verify_answer_citations(
        "The answer beacon is cerulean [c1].",
        [citation],
        evidence_map={evidence.evidence_id: evidence},
        source_spans={evidence.evidence_id: span},
        tenant_id="tenant-a",
    )
    assert not verdict.accepted
    assert "stale_span" in {issue.code for issue in verdict.issues}


class _HydrationConnection:
    def __init__(self, rows):
        self.rows = rows

    @asynccontextmanager
    async def transaction(self):
        yield

    async def fetchrow(self, query, *args):
        return self.rows[0] if self.rows else None

    async def fetch(self, query, *args):
        return self.rows


@pytest.mark.parametrize("matches", [1, 2])
async def test_legacy_hydration_only_attaches_an_unambiguous_occurrence(matches):
    result = SearchResult(text="Shared content")
    rows = [
        {
            "child_id": result.chunk_id,
            "document_id": result.document_id,
            "parent_id": result.parent_id,
            "occurrence_id": uuid4(),
            "source_uri": f"file:///synthetic/{index}.txt",
            "char_start": index * 20,
            "char_end": index * 20 + 14,
        }
        for index in range(matches)
    ]
    await _hydrate_results_from_occurrence_view(
        _HydrationConnection(rows), [result], tenant_id="tenant-a", collection=None
    )
    if matches == 1:
        assert result.occurrence_id == rows[0]["occurrence_id"]
        assert result.metadata["occurrence_id"] == str(result.occurrence_id)
    else:
        assert result.occurrence_id is None
        assert "occurrence_id" not in result.metadata
        assert "source_uri" not in result.metadata


@pytest.mark.parametrize("as_mapping", [True, False])
def test_provider_conversion_preserves_distinct_provenance_ids(as_mapping):
    ids = {key: uuid4() for key in ("chunk_id", "parent_id", "document_id", "occurrence_id")}
    source = {**ids, "text": "Exact cited text", "metadata": {"char_start": 0, "char_end": 16}}
    result = _coerce_result(
        source if as_mapping else SimpleNamespace(**source), SearchChannel.GRAPH
    )
    for key, expected in ids.items():
        assert getattr(result, key) == expected


@pytest.mark.parametrize("legacy", [False, True])
async def test_parent_context_does_not_replace_cited_child_identity_or_text(legacy):
    child = SearchResult(
        occurrence_id=None if legacy else uuid4(),
        text="Exact cited child",
        metadata={"char_start": 0, "char_end": 17},
    )

    class Connection:
        async def fetch(self, *_args):
            return [{"id": child.parent_id, "text": "Broader parent context with more claims"}]

    class Pool:
        @asynccontextmanager
        async def acquire(self):
            yield Connection()

    results = await _expand_to_parents(Pool(), [child], tenant_id="tenant-a")
    payload = _citation_explain_payload(results, tenant_id="tenant-a", refused=False)
    citation = payload["_citation_objects"][0]
    evidence = citation.evidence_links[0]
    assert results[0].text == "Broader parent context with more claims"
    assert evidence.chunk_id == str(child.chunk_id)
    assert evidence.metadata["span_text"] == child.text
    assert evidence.occurrence_id == (str(child.occurrence_id) if child.occurrence_id else None)


async def test_hydration_rejects_a_declared_occurrence_that_does_not_match_its_source():
    result = SearchResult(occurrence_id=uuid4(), text="Shared content")
    results = [result]
    await _hydrate_results_from_occurrence_view(
        _HydrationConnection([]), results, tenant_id="tenant-a", collection=None
    )
    assert results == []

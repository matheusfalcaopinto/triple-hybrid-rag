from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from typing import Any

import pytest

from triple_hybrid_rag.contracts import ArtifactKind, EvidenceLink, SpanOffsets
from triple_hybrid_rag.graph.backends import (
    GraphBackendError,
    GraphEdge,
    _edge_payload,
    _evidence_links_from_rows,
    _payload_to_edge_row,
    _row_to_edge,
    _row_to_evidence,
)
from triple_hybrid_rag.types import TripleProvenance


def _evidence_link(*, owner_id: str = "edge-1", tenant_id: str = "tenant-a") -> EvidenceLink:
    return EvidenceLink(
        evidence_id="evidence-1",
        tenant_id=tenant_id,
        owner_type=ArtifactKind.RELATION,
        owner_id=owner_id,
        document_id="doc-1",
        chunk_id="chunk-1",
        occurrence_id="occ-1",
        span_offsets=SpanOffsets(char_start=2, char_end=7),
        weight=0.75,
        extractor_id="extractor-a",
        model_id="model-a",
        provider="provider-a",
        provider_version="v1",
        citation_label="[1]",
        created_at=datetime(2026, 1, 1),
    )


def _edge(**kwargs: Any) -> GraphEdge:
    return GraphEdge(
        edge_id=str(kwargs.pop("edge_id", "edge-1")),
        tenant_id=str(kwargs.pop("tenant_id", "tenant-a")),
        source_id="source-1",
        target_id="target-1",
        relation_type="MENTIONS",
        **kwargs,
    )


def test_owner_evidence_reader_preserves_all_declared_links_without_primary_document() -> None:
    first = _evidence_link()
    second = replace(first, evidence_id="evidence-2", document_id="doc-2", chunk_id="chunk-2")
    links = _evidence_links_from_rows(
        [{"id": "edge-1", "metadata": {"evidence_links": [first.to_dict(), second.to_dict()]}}],
        tenant_id="tenant-a",
    )
    assert links == [first, second]


def test_owner_evidence_reader_rejects_declared_link_from_another_relation() -> None:
    with pytest.raises(GraphBackendError, match="owner mismatch"):
        _evidence_links_from_rows(
            [
                {
                    "id": "edge-1",
                    "metadata": {"evidence_links": [_evidence_link(owner_id="other").to_dict()]},
                }
            ],
            tenant_id="tenant-a",
        )


def test_graph_edge_provenance_document_id_is_mirrored_to_payload_storage_field() -> None:
    payload = _edge_payload(
        _edge(
            provenance=TripleProvenance(
                source="extractor",
                document_id="doc-from-provenance",
                chunk_id="chunk-from-provenance",
                confidence=0.6,
            )
        )
    )

    assert payload["document_id"] == "doc-from-provenance"
    assert payload["metadata"]["document_id"] == "doc-from-provenance"
    assert payload["metadata"]["chunk_id"] == "chunk-from-provenance"
    assert payload["source_parent_id"] is None


def test_graph_edge_reader_falls_back_to_validated_metadata_document_id() -> None:
    edge = _row_to_edge(
        {
            "id": "edge-1",
            "subject_entity_id": "source-1",
            "object_entity_id": "target-1",
            "relation_type": "MENTIONS",
            "confidence": 0.5,
            "document_id": None,
            "metadata": {"document_id": "doc-from-metadata", "chunk_id": "chunk-1"},
        },
        tenant_id="tenant-a",
    )

    assert edge.document_id == "doc-from-metadata"
    assert edge.evidence_links[0].document_id == "doc-from-metadata"


def test_mapping_top_level_chunk_and_occurrence_ids_are_preserved_as_evidence_metadata() -> None:
    payload = _edge_payload(
        {
            "edge_id": "edge-1",
            "tenant_id": "tenant-a",
            "source_id": "source-1",
            "target_id": "target-1",
            "relation_type": "MENTIONS",
            "confidence": 0.7,
            "document_id": "doc-1",
            "chunk_id": "chunk-top",
            "occurrence_id": "occ-top",
        }
    )

    assert payload["document_id"] == "doc-1"
    assert payload["metadata"]["chunk_id"] == "chunk-top"
    assert payload["metadata"]["occurrence_id"] == "occ-top"
    evidence = _row_to_evidence(_payload_to_edge_row(payload), tenant_id="tenant-a")
    assert evidence is not None
    assert evidence.chunk_id == "chunk-top"
    assert evidence.occurrence_id == "occ-top"


def test_graph_edge_evidence_links_are_validated_and_serialized_for_relation_owner() -> None:
    payload = _edge_payload(_edge(evidence_links=[_evidence_link()]))

    assert payload["document_id"] == "doc-1"
    assert payload["metadata"]["evidence_links"] == [
        {
            "evidence_id": "evidence-1",
            "tenant_id": "tenant-a",
            "owner_type": "relation",
            "owner_id": "edge-1",
            "document_id": "doc-1",
            "chunk_id": "chunk-1",
            "occurrence_id": "occ-1",
            "span_offsets": {
                "page_start": None,
                "page_end": None,
                "char_start": 2,
                "char_end": 7,
            },
            "weight": 0.75,
            "extractor_id": "extractor-a",
            "model_id": "model-a",
            "provider": "provider-a",
            "provider_version": "v1",
            "citation_label": "[1]",
            "created_at": "2026-01-01T00:00:00",
            "metadata": {},
        }
    ]


@pytest.mark.parametrize(
    "bad_link, message",
    [
        (_evidence_link(tenant_id="tenant-b"), "tenant"),
        (_evidence_link(owner_id="edge-other"), "owner"),
        (
            EvidenceLink(
                evidence_id="evidence-1",
                tenant_id="tenant-a",
                owner_type=ArtifactKind.CHUNK,
                owner_id="edge-1",
                document_id="doc-1",
                chunk_id="chunk-1",
                span_offsets=SpanOffsets(),
                weight=1.0,
                extractor_id="extractor-a",
                model_id="model-a",
                provider="provider-a",
                provider_version="v1",
                citation_label="[1]",
            ),
            "relation",
        ),
    ],
)
def test_graph_edge_evidence_links_reject_cross_tenant_owner_or_kind(
    bad_link: EvidenceLink, message: str
) -> None:
    with pytest.raises(GraphBackendError, match=message):
        _edge_payload(_edge(evidence_links=[bad_link]))


def test_source_parent_id_is_not_fabricated_from_chunk_id() -> None:
    payload = _edge_payload(_edge(metadata={"document_id": "doc-1", "chunk_id": "chunk-1"}))

    assert payload["document_id"] == "doc-1"
    assert payload["source_parent_id"] is None
    assert payload["metadata"]["chunk_id"] == "chunk-1"


def test_conflicting_storage_and_metadata_document_id_still_fails_closed() -> None:
    with pytest.raises(GraphBackendError, match="conflicting relation evidence document_id"):
        _edge_payload(_edge(document_id="doc-explicit", metadata={"document_id": "doc-meta"}))


def test_reader_conflicting_storage_and_metadata_document_id_fails_closed() -> None:
    with pytest.raises(
        GraphBackendError, match="conflicting relation (storage|evidence) document_id"
    ):
        _row_to_edge(
            {
                "id": "edge-1",
                "subject_entity_id": "source-1",
                "object_entity_id": "target-1",
                "relation_type": "MENTIONS",
                "confidence": 0.5,
                "document_id": "doc-column",
                "metadata": {"document_id": "doc-metadata", "chunk_id": "chunk-1"},
            },
            tenant_id="tenant-a",
        )


def test_multiple_evidence_links_preserved_without_forcing_single_primary_document() -> None:
    link_a = _evidence_link()
    link_b = EvidenceLink(
        evidence_id="evidence-2",
        tenant_id="tenant-a",
        owner_type=ArtifactKind.RELATION,
        owner_id="edge-1",
        document_id="doc-2",
        chunk_id="chunk-2",
        occurrence_id="occ-2",
        span_offsets=SpanOffsets(char_start=10, char_end=18),
        weight=0.5,
        extractor_id="extractor-b",
        model_id="model-b",
        provider="provider-b",
        provider_version="v1",
        citation_label="[2]",
        created_at=datetime(2026, 1, 2),
    )

    payload = _edge_payload(_edge(evidence_links=[link_a, link_b]))

    assert payload["document_id"] is None
    assert "document_id" not in payload["metadata"]
    assert [item["document_id"] for item in payload["metadata"]["evidence_links"]] == [
        "doc-1",
        "doc-2",
    ]


def test_primary_document_can_coexist_with_corroborating_evidence_from_other_document() -> None:
    payload = _edge_payload(
        _edge(
            document_id="primary-doc",
            evidence_links=[_evidence_link()],
        )
    )

    assert payload["document_id"] == "primary-doc"
    assert payload["metadata"]["document_id"] == "primary-doc"
    assert payload["metadata"]["evidence_links"][0]["document_id"] == "doc-1"


@pytest.mark.parametrize(
    "link_patch, message",
    [
        ({"tenant_id": "tenant-b"}, "tenant"),
        ({"owner_id": "edge-other"}, "owner"),
        ({"owner_type": "chunk"}, "relation"),
    ],
)
def test_mapping_evidence_links_validate_declared_tenant_owner_and_kind(
    link_patch: dict[str, Any], message: str
) -> None:
    link = _evidence_link().to_dict()
    link.update(link_patch)

    with pytest.raises(GraphBackendError, match=message):
        _edge_payload(
            {
                "edge_id": "edge-1",
                "tenant_id": "tenant-a",
                "source_id": "source-1",
                "target_id": "target-1",
                "metadata": {"document_id": "doc-primary"},
                "evidence_links": [link],
            }
        )


def test_declared_evidence_links_roundtrip_in_reader_when_complete() -> None:
    link_a = _evidence_link()
    link_b = EvidenceLink(
        evidence_id="evidence-2",
        tenant_id="tenant-a",
        owner_type=ArtifactKind.RELATION,
        owner_id="edge-1",
        document_id="doc-2",
        chunk_id="chunk-2",
        occurrence_id="occ-2",
        span_offsets=SpanOffsets(char_start=10, char_end=18),
        weight=0.5,
        extractor_id="extractor-b",
        model_id="model-b",
        provider="provider-b",
        provider_version="v1",
        citation_label="[2]",
        created_at=datetime(2026, 1, 2),
    )
    payload = _edge_payload(_edge(document_id="primary-doc", evidence_links=[link_a, link_b]))

    edge = _row_to_edge(_payload_to_edge_row(payload), tenant_id="tenant-a")

    assert [link.evidence_id for link in edge.evidence_links] == ["evidence-1", "evidence-2"]
    assert [link.document_id for link in edge.evidence_links] == ["doc-1", "doc-2"]
    assert edge.document_id == "primary-doc"


def test_metadata_evidence_links_validate_declared_tenant_owner_and_kind() -> None:
    bad_link = _evidence_link().to_dict()
    bad_link["tenant_id"] = "tenant-b"

    with pytest.raises(GraphBackendError, match="tenant"):
        _edge_payload(_edge(metadata={"evidence_links": [bad_link]}))


def test_reader_rejects_metadata_evidence_links_with_wrong_owner() -> None:
    bad_link = _evidence_link().to_dict()
    bad_link["owner_id"] = "edge-other"

    with pytest.raises(GraphBackendError, match="owner"):
        _row_to_edge(
            {
                "id": "edge-1",
                "subject_entity_id": "source-1",
                "object_entity_id": "target-1",
                "relation_type": "MENTIONS",
                "confidence": 0.5,
                "document_id": "doc-column",
                "metadata": {"evidence_links": [bad_link]},
            },
            tenant_id="tenant-a",
        )


@pytest.mark.parametrize("primary_kind", ["column", "provenance"])
def test_corroborating_link_does_not_supply_a_different_primary_documents_chunk(
    primary_kind: str,
) -> None:
    primary: dict[str, Any] = (
        {"document_id": "primary-doc"}
        if primary_kind == "column"
        else {"provenance": TripleProvenance(document_id="primary-doc")}
    )
    payload = _edge_payload(_edge(**primary, evidence_links=[_evidence_link()]))
    assert payload["document_id"] == "primary-doc"
    assert not payload["metadata"].get("chunk_id")
    assert not payload["metadata"].get("occurrence_id")
    assert payload["metadata"]["evidence_links"][0]["occurrence_id"] == "occ-1"


def test_partial_occurrence_links_do_not_infer_a_primary_occurrence() -> None:
    from dataclasses import replace

    link = _evidence_link()
    payload = _edge_payload(
        _edge(evidence_links=[link, replace(link, evidence_id="evidence-2", occurrence_id=None)])
    )
    assert payload["document_id"] == "doc-1"
    assert payload["metadata"]["chunk_id"] == "chunk-1"
    assert not payload["metadata"].get("occurrence_id")


def test_path_reader_preserves_complete_evidence_links() -> None:
    from triple_hybrid_rag.graph.backends import _record_to_path

    payload = _edge_payload(_edge(evidence_links=[_evidence_link()]))
    path = _record_to_path({"edges": [_payload_to_edge_row(payload)]}, tenant_id="tenant-a")
    assert [link.to_dict() for link in path.edges[0].evidence_links] == [_evidence_link().to_dict()]


@pytest.mark.parametrize("field", ["document_id", "chunk_id", "occurrence_id"])
def test_complete_evidence_reader_rejects_boolean_identifiers(field: str) -> None:
    evidence = _evidence_link().to_dict()
    evidence[field] = True
    with pytest.raises(GraphBackendError, match="malformed"):
        _row_to_edge(
            {"id": "edge-1", "metadata": {"evidence_links": [evidence]}}, tenant_id="tenant-a"
        )

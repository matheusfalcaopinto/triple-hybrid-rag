from dataclasses import replace
from datetime import datetime
from uuid import UUID

import pytest

from triple_hybrid_rag.contracts import ArtifactKind, EvidenceLink, SpanOffsets
from triple_hybrid_rag.graph.fact_promotion import CanonicalGraphFact
from triple_hybrid_rag.graph.fact_promotion_db import (
    _canonical_from_relation_row,
    _relation_from_canonical_fact,
    _stable_public_uuid,
    _validated_evidence_rebind_identity,
)

DOCUMENT = "00000000-0000-0000-0000-000000000101"
CHILD = "00000000-0000-0000-0000-000000000102"


def _evidence() -> EvidenceLink:
    return EvidenceLink(
        evidence_id="original-public-evidence",
        tenant_id="tenant-a",
        owner_id="original-candidate-owner",
        owner_type=ArtifactKind.RELATION,
        document_id=DOCUMENT,
        chunk_id=CHILD,
        occurrence_id="00000000-0000-0000-0000-000000000103",
        span_offsets=SpanOffsets(char_start=0, char_end=4),
        weight=0.8,
        extractor_id="extractor",
        model_id="model",
        provider="local",
        provider_version="v1",
        citation_label="[original]",
        created_at=datetime(2026, 9, 12),
    )


def _fact(links: list[EvidenceLink]) -> CanonicalGraphFact:
    return CanonicalGraphFact(
        relation_id="00000000-0000-0000-0000-000000000201",
        tenant_id="tenant-a",
        subject="Acme",
        predicate="RELATED_TO",
        object_value="Atlas",
        confidence=0.8,
        evidence_links=links,
        candidate_fact_ids=["00000000-0000-0000-0000-000000000202"],
        valid_from=datetime(2026, 9, 12),
    )


def test_legacy_candidate_fact_evidence_rebind_accepts_matching_physical_identity() -> None:
    evidence = replace(_evidence(), owner_id="candidate-public-id")
    existing = {
        "owner_type": "candidate_fact",
        "owner_id": None,
        "owner_public_id": evidence.owner_id,
        "document_id": evidence.document_id,
        "chunk_id": evidence.chunk_id,
        "occurrence_id": evidence.occurrence_id,
        "metadata": {},
    }

    occurrence_id = _validated_evidence_rebind_identity(
        existing,
        evidence,
        owner_uuid=_stable_public_uuid("owner", evidence.tenant_id, evidence.owner_id),
        document_uuid=evidence.document_id,
        chunk_uuid=evidence.chunk_id,
        occurrence_uuid=evidence.occurrence_id,
    )

    assert occurrence_id == evidence.occurrence_id


def test_legacy_candidate_fact_evidence_rebind_rejects_physical_mismatch() -> None:
    evidence = replace(_evidence(), owner_id="candidate-public-id")
    existing = {
        "owner_type": "candidate_fact",
        "owner_id": None,
        "owner_public_id": evidence.owner_id,
        "document_id": "00000000-0000-0000-0000-000000000999",
        "chunk_id": evidence.chunk_id,
        "occurrence_id": evidence.occurrence_id,
        "metadata": {},
    }

    with pytest.raises(ValueError, match="document_id"):
        _validated_evidence_rebind_identity(
            existing,
            evidence,
            owner_uuid=_stable_public_uuid("owner", evidence.tenant_id, evidence.owner_id),
            document_uuid=evidence.document_id,
            chunk_uuid=evidence.chunk_id,
            occurrence_uuid=evidence.occurrence_id,
        )


def test_canonical_source_child_is_never_used_as_parent() -> None:
    evidence = _evidence()
    relation = _relation_from_canonical_fact(_fact([evidence]))

    assert relation.document_id == UUID(DOCUMENT)
    assert relation.source_parent_id is None
    assert relation.metadata["source_evidence_links"] == [evidence.to_dict()]


@pytest.mark.parametrize(
    "other_document", ["legacy-document", "00000000-0000-0000-0000-000000000301"]
)
def test_multiple_source_documents_do_not_choose_an_arbitrary_primary(other_document: str) -> None:
    first = _evidence()
    second = replace(first, evidence_id="corroboration", document_id=other_document)
    for links in ([first, second], [second, first]):
        relation = _relation_from_canonical_fact(_fact(links))
        assert relation.document_id is None
        assert relation.source_parent_id is None
        assert relation.metadata["source_evidence_links"] == [link.to_dict() for link in links]


def test_repeated_evidence_for_one_document_retains_its_document_identity() -> None:
    first = _evidence()
    second = replace(
        first, evidence_id="corroboration", chunk_id="00000000-0000-0000-0000-000000000401"
    )
    relation = _relation_from_canonical_fact(_fact([first, second]))
    assert relation.document_id == UUID(DOCUMENT)
    assert relation.source_parent_id is None


def test_canonical_association_preserves_original_public_source_and_uses_own_identity() -> None:
    source = _evidence()
    fact = _fact([source])
    relation = _relation_from_canonical_fact(fact)
    repeated = _relation_from_canonical_fact(fact)
    [association] = relation.metadata["evidence_links"]

    assert association["owner_id"] == fact.relation_id
    assert association["evidence_id"] != source.evidence_id
    assert association["evidence_id"] == repeated.metadata["evidence_links"][0]["evidence_id"]
    assert association["occurrence_id"] == source.occurrence_id
    assert association["metadata"]["source_evidence_id"] == source.evidence_id
    assert relation.metadata["source_evidence_links"] == [source.to_dict()]

    stored = _canonical_from_relation_row(
        {
            "id": relation.id,
            "tenant_id": fact.tenant_id,
            "relation_type": relation.relation_type.value,
            "confidence": fact.confidence,
            "metadata": relation.metadata,
            "created_at": fact.valid_from,
        }
    )
    assert stored.evidence_links == fact.evidence_links
    assert stored.evidence_refs == [source.evidence_id]


def test_relation_owned_evidence_keeps_its_existing_identity() -> None:
    fact = _fact([_evidence()])
    source = replace(fact.evidence_links[0], owner_id=fact.relation_id)
    fact.evidence_links = [source]
    relation = _relation_from_canonical_fact(fact)
    assert relation.metadata["evidence_links"] == [source.to_dict()]

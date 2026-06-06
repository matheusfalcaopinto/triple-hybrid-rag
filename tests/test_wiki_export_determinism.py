# pyright: reportMissingImports=false

import json
import zipfile
from pathlib import Path

from triple_hybrid_rag.export.wiki import (
    WikiClaimSnapshot,
    WikiDocumentSnapshot,
    WikiEntitySnapshot,
    WikiEvalGateSnapshot,
    WikiExportSnapshot,
    WikiRelationSnapshot,
    WikiTraceSnapshot,
    build_wiki_export_bundle,
)


def _snapshot(*, extra_entities: int = 0) -> WikiExportSnapshot:
    entities = [
        WikiEntitySnapshot(
            entity_id="entity-alpha",
            tenant_id="tenant-a",
            canonical_name="Alpha Entity",
            entity_type="project",
            document_ids=("doc-1",),
            relation_ids=("rel-1",),
            claim_ids=("claim_v1:sha256:alpha",),
        ),
        WikiEntitySnapshot(
            entity_id="entity-beta",
            tenant_id="tenant-a",
            canonical_name="Beta Entity",
            entity_type="project",
            document_ids=("doc-1",),
            relation_ids=("rel-1",),
        ),
    ]
    relations = [
        WikiRelationSnapshot(
            relation_id="rel-1",
            tenant_id="tenant-a",
            relation_type="related_to",
            subject_entity_id="entity-alpha",
            object_entity_id="entity-beta",
            confidence=0.9,
            claim_ids=("claim_v1:sha256:alpha",),
            evidence_ids=("ev-1",),
        )
    ]
    for index in range(extra_entities):
        entity_id = f"entity-extra-{index:03d}"
        relation_id = f"rel-extra-{index:03d}"
        entities.append(
            WikiEntitySnapshot(
                entity_id=entity_id,
                tenant_id="tenant-a",
                canonical_name=f"Extra Entity {index:03d}",
                entity_type="topic",
                document_ids=("doc-1",),
                relation_ids=(relation_id,),
            )
        )
        relations.append(
            WikiRelationSnapshot(
                relation_id=relation_id,
                tenant_id="tenant-a",
                relation_type="mentions",
                subject_entity_id="entity-alpha",
                object_entity_id=entity_id,
            )
        )

    return WikiExportSnapshot(
        tenant_id="tenant-a",
        collection="docs",
        documents=(
            WikiDocumentSnapshot(
                document_id="doc-1",
                tenant_id="tenant-a",
                title="Source Document",
                source_checksum="sha256:doc",
                collection="docs",
                chunk_ids=("chunk-1",),
                evidence_ids=("ev-1",),
                claim_ids=("claim_v1:sha256:alpha",),
            ),
        ),
        entities=tuple(entities),
        relations=tuple(relations),
        claims=(
            WikiClaimSnapshot(
                claim_id="claim_v1:sha256:alpha",
                tenant_id="tenant-a",
                claim_text="Alpha is related to beta.",
                normalized_claim_text="alpha is related to beta",
                review_status="pending_review",
                source_document_id="doc-1",
                source_chunk_id="chunk-1",
                source_span_id="entity-alpha:span-1",
                evidence_ids=("ev-1",),
            ),
        ),
        traces=(
            WikiTraceSnapshot(
                trace_id="trace-1",
                tenant_id="tenant-a",
                query_hash="sha256:query",
                redacted_steps=({"stage": "retrieve"},),
                redacted_metadata={"safe": "value"},
                claim_ids=("claim_v1:sha256:alpha",),
                citation_ids=("cite-1",),
                created_at="2026-05-06T00:00:00Z",
            ),
        ),
        eval_gates=(
            WikiEvalGateSnapshot(
                gate_id="gate-1",
                tenant_id="tenant-a",
                name="retrieval_quality",
                status="passed",
            ),
        ),
    )


def test_wiki_export_bundle_is_byte_deterministic() -> None:
    first = build_wiki_export_bundle(_snapshot(), generated_at="2026-05-06T00:00:00Z")
    second = build_wiki_export_bundle(_snapshot(), generated_at="2026-05-07T00:00:00Z")

    first_files = first.logical_files
    second_files = second.logical_files
    comparable_paths = sorted(path for path in first_files if path != "manifest.json")

    assert comparable_paths == sorted(path for path in second_files if path != "manifest.json")
    assert [first_files[path] for path in comparable_paths] == [
        second_files[path] for path in comparable_paths
    ]
    assert first.content_hash == second.content_hash
    assert first.manifest_hash != second.manifest_hash
    assert b'summary_status="missing"' in first_files["documents/doc-1-source-document.md"]
    assert (
        b"No LLM generation during export" in first_files["entities/entity-alpha-alpha-entity.md"]
    )


def test_wiki_export_zip_serialization_is_deterministic(tmp_path: Path) -> None:
    bundle = build_wiki_export_bundle(_snapshot(), generated_at="2026-05-06T00:00:00Z")
    first_path = bundle.write_zip(tmp_path / "first.zip")
    second_path = bundle.write_zip(tmp_path / "second.zip")

    assert first_path.read_bytes() == second_path.read_bytes()
    with zipfile.ZipFile(first_path) as archive:
        infos = archive.infolist()
        assert [info.filename for info in infos] == sorted(info.filename for info in infos)
        assert {info.date_time for info in infos} == {(1980, 1, 1, 0, 0, 0)}
        assert archive.read("manifest.json").endswith(b"\n")


def test_graph_neighborhood_caps_use_deterministic_truncation_marker() -> None:
    bundle = build_wiki_export_bundle(
        _snapshot(extra_entities=105), generated_at="2026-05-06T00:00:00Z"
    )
    neighborhood = json.loads(bundle.logical_files["graph/neighborhoods/entity-alpha.json"])

    assert neighborhood["truncated"] is True
    assert "__truncated__:entities" in neighborhood["truncation_reason"]
    assert len(neighborhood["entities"]) == 100
    assert [entity["canonical_name"] for entity in neighborhood["entities"]] == sorted(
        entity["canonical_name"] for entity in neighborhood["entities"]
    )

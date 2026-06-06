from typing import Any, cast

from triple_hybrid_rag.contracts import ArtifactKind, ChunkFamily
from triple_hybrid_rag.ingestion.layout import LayoutAwareIngestionBuilder, ParserEscalationConfig
from triple_hybrid_rag.ingestion.loaders import FileType, LoadedDocument, PageContent


def _document_with_page(page: Any) -> LoadedDocument:
    return LoadedDocument(
        file_path="sample.pdf",
        file_type=FileType.PDF,
        file_hash="sha256:test",
        pages=[page],
    )


def test_table_chunk_family_is_atomic_with_source_span() -> None:
    table = "| Metric | Value |\n| --- | --- |\n| Recall | 0.91 |"
    page_text = f"# Results\n\nThe run produced this table.\n\n{table}\n\nConclusion."
    page = cast(Any, PageContent(page_number=2, text=page_text, tables=[table]))
    page.metadata = {
        "figures": [
            {
                "caption": "Figure 1: Recall by modality",
                "bbox": {"x0": 10, "y0": 20, "x1": 200, "y1": 120},
                "char_start": 12,
            }
        ]
    }
    page.ocr_confidence = 0.96

    result = LayoutAwareIngestionBuilder().build(
        _document_with_page(page),
        document_id="doc-layout-1",
        tenant_id="tenant-a",
    )

    table_chunks = [chunk for chunk in result.chunk_artifacts if chunk.family == ChunkFamily.TABLE]
    assert len(table_chunks) == 1
    table_chunk = table_chunks[0]
    assert table_chunk.text == table
    assert table_chunk.metadata["atomic"] is True
    assert table_chunk.metadata["modality"] == "table"
    assert table_chunk.metadata["source_span_id"].startswith("lay-")
    assert table_chunk.page_range.page_start == 2
    assert table_chunk.span_offsets.char_start == page_text.index(table)

    evidence = [link for link in result.evidence_links if link.owner_id == table_chunk.chunk_id]
    assert len(evidence) == 1
    assert evidence[0].owner_type == ArtifactKind.CHUNK
    assert evidence[0].chunk_id == table_chunk.chunk_id
    assert evidence[0].span_offsets == table_chunk.span_offsets
    assert evidence[0].metadata["modality"] == "table"
    assert table_chunk.metadata["evidence_refs"] == [evidence[0].evidence_id]

    figure_chunks = [
        chunk for chunk in result.chunk_artifacts if chunk.family == ChunkFamily.FIGURE
    ]
    assert figure_chunks
    assert figure_chunks[0].metadata["modality"] == "image"
    assert result.page_artifacts[0].layout_json["units"]
    assert result.page_artifacts[0].bbox_map


def test_low_confidence_page_uses_configured_escalation_policy() -> None:
    page = cast(Any, PageContent(page_number=1, text="", has_images=True, image_data=b"fake-image"))
    page.metadata = {"parser_confidence": 0.31}
    local_builder = LayoutAwareIngestionBuilder(
        escalation_config=ParserEscalationConfig(
            confidence_threshold=0.75,
            allow_external_processing=False,
            local_fallback_parser="local_vrag",
            managed_ocr_parser="managed_ocr",
        )
    )

    local_result = local_builder.build(
        _document_with_page(page),
        document_id="doc-low-confidence",
        tenant_id="tenant-a",
    )

    local_decision = local_result.parser_decisions[0]
    assert local_decision.action == "local_fallback"
    assert local_decision.selected_parser == "local_vrag"
    assert local_decision.allow_external_processing is False
    assert local_result.page_artifacts[0].metadata["parser_confidence"] == 0.31
    assert (
        local_result.page_artifacts[0].metadata["parser_escalation"]["action"] == "local_fallback"
    )

    external_builder = LayoutAwareIngestionBuilder(
        escalation_config=ParserEscalationConfig(
            confidence_threshold=0.75,
            allow_external_processing=True,
            local_fallback_parser="local_vrag",
            managed_ocr_parser="managed_ocr",
        )
    )
    external_result = external_builder.build(
        _document_with_page(page),
        document_id="doc-low-confidence",
        tenant_id="tenant-a",
    )

    external_decision = external_result.parser_decisions[0]
    assert external_decision.action == "managed_ocr"
    assert external_decision.selected_parser == "managed_ocr"
    assert external_decision.allow_external_processing is True

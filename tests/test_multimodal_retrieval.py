from triple_hybrid_rag.retrieval.multimodal import (
    ModalityType,
    MultimodalContent,
    MultimodalRetriever,
)


def test_multimodal_retriever_preserves_layout_evidence_metadata() -> None:
    retriever = MultimodalRetriever()
    metadata = {
        "modality": "table",
        "source_span_id": "span-table-1",
        "evidence_refs": ["ev-table-1"],
        "page_start": 3,
    }

    table_content = {"headers": ["Metric", "Value"], "rows": [["Recall", "0.91"]]}
    retriever.add_content(
        content=MultimodalContent(
            content_id="chunk-table-1",
            modality=ModalityType.TABLE,
            content=table_content,
            text_representation="Metric | Value\nRecall | 0.91",
            metadata=metadata,
        )
    )

    results = retriever.retrieve("Recall", modalities=[ModalityType.TABLE], top_k=1)

    assert len(results) == 1
    assert results[0].content_id == "chunk-table-1"
    assert results[0].modality == ModalityType.TABLE
    assert results[0].metadata["evidence_refs"] == ["ev-table-1"]
    assert results[0].metadata["source_span_id"] == "span-table-1"

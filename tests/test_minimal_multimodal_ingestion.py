"""Pixels, text, and page provenance must survive the canonical ingestion path."""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.core.chunker import HierarchicalChunker
from triple_hybrid_rag.ingestion.ingest import Ingestor
from triple_hybrid_rag.ingestion.loaders import FileType, LoadedDocument, PageContent
from triple_hybrid_rag.retrieval.service import _expand_to_parents, _rerank_parents
from triple_hybrid_rag.types import Modality, ParentChunk, SearchResult

pytestmark = pytest.mark.usefixtures("local_tiktoken_encoding")


class RecordingEmbedder:
    storage_dimensions = 4
    provider = "fixture"
    model = "fixture-vl"

    def __init__(self, *, image_failure=False):
        self.texts = []
        self.images = []
        self.image_failure = image_failure

    async def embed_texts(self, texts, *, raise_on_error=False):
        assert raise_on_error
        self.texts.extend(texts)
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    async def embed_images(self, images, normalize=True):
        assert normalize
        self.images.extend(images)
        if self.image_failure:
            raise RuntimeError("visual provider unavailable")
        return [[0.0, 1.0, 0.0, 0.0] for _ in images]


def page(number, text, *, pixels=None, location=None):
    value = PageContent(
        page_number=number, text=text, image_data=pixels, has_images=pixels is not None
    )
    value.metadata = {"source_location": location or f"page {number}"}
    return value


async def ingest(tmp_path, pages, *, enabled=True, image_failure=False):
    path = tmp_path / "synthetic.pdf"
    path.write_bytes(b"synthetic-original")
    config = RAGConfig(
        _env_file=None,
        rag_config_toml_path="",
        rag_multimodal_embedding_enabled=enabled,
        rag_semantic_chunking_enabled=False,
        rag_ingest_embed_retry_attempts=1,
    )
    embedder = RecordingEmbedder(image_failure=image_failure)
    ingestor = Ingestor(config=config, embedder=embedder, tenant_id="tenant-a", dedup_enabled=False)
    ingestor._get_db_pool = AsyncMock(side_effect=RuntimeError("fixture has no database"))
    stored = {}

    async def store(parents, children, options):
        stored.update(parents=parents, children=children, options=options)
        return [str(parent.id) for parent in parents], [str(child.id) for child in children]

    ingestor._store_chunks_compat = store
    result = await ingestor.ingest_file(
        path,
        processed_document=LoadedDocument(
            file_path=str(path), file_type=FileType.PDF, file_hash="fixture", pages=pages
        ),
    )
    return result, stored, embedder


async def test_image_without_ocr_is_indexed_from_pixels(tmp_path):
    result, stored, embedder = await ingest(tmp_path, [page(3, "", pixels=b"pixel-content")])
    assert result.success, result.error
    assert embedder.images == [b"pixel-content"]
    assert embedder.texts == []
    visual = stored["children"][0]
    assert visual.modality == Modality.IMAGE
    assert visual.image_embedding == [0.0, 1.0, 0.0, 0.0]
    assert visual.embedding is None
    assert visual.page == 3
    assert visual.metadata["source_location"] == "page 3"
    assert visual.parent_id == stored["parents"][0].id
    assert visual.document_id == stored["parents"][0].document_id


async def test_ocr_text_and_pixels_have_separate_embeddings_and_shared_location(tmp_path):
    result, stored, embedder = await ingest(
        tmp_path, [page(2, "OCR reference 472", pixels=b"scanned-page")]
    )
    assert result.success, result.error
    assert embedder.texts == ["OCR reference 472"]
    assert embedder.images == [b"scanned-page"]
    text = next(child for child in stored["children"] if child.modality == Modality.TEXT)
    visual = next(child for child in stored["children"] if child.modality == Modality.IMAGE)
    assert text.embedding is not None and text.image_embedding is None
    assert visual.embedding is None and visual.image_embedding is not None
    assert text.parent_id == visual.parent_id
    assert text.page == visual.page == 2
    assert result.stats.chunks_embedded == 2


async def test_repeated_text_keeps_distinct_sheet_locations_and_stable_ids(tmp_path):
    pages = [
        page(1, "Repeated entry", location="sheet Alpha"),
        page(2, "Repeated entry", location="sheet Beta"),
    ]
    first, stored, _ = await ingest(tmp_path, pages)
    second, repeated, _ = await ingest(tmp_path, pages)
    assert first.success and second.success
    children = stored["children"]
    assert len(children) == 2
    assert [child.page for child in children] == [1, 2]
    assert [child.metadata["source_location"] for child in children] == [
        "sheet Alpha",
        "sheet Beta",
    ]
    assert children[0].content_hash == children[1].content_hash
    assert children[0].id != children[1].id
    assert [child.id for child in children] == [child.id for child in repeated["children"]]


async def test_visual_failure_aborts_before_storage(tmp_path):
    result, stored, _ = await ingest(
        tmp_path, [page(1, "Extracted text", pixels=b"pixels")], image_failure=True
    )
    assert not result.success
    assert "embedding" in result.error.lower()
    assert stored == {}


async def test_image_only_with_visual_flag_off_is_an_explicit_error(tmp_path):
    result, stored, embedder = await ingest(
        tmp_path, [page(1, "", pixels=b"pixels")], enabled=False
    )
    assert not result.success
    assert stored == {}
    assert not embedder.images


def test_visual_content_hash_covers_bytes_after_header():
    chunker = HierarchicalChunker(RAGConfig(_env_file=None, rag_config_toml_path=""))
    parent = ParentChunk(document_id=uuid4(), text="image parent")
    first = chunker.create_image_chunk(b"same-header" * 20 + b"red", parent, 0)
    second = chunker.create_image_chunk(b"same-header" * 20 + b"blue", parent, 1)
    assert first.content_hash != second.content_hash


async def test_visual_chunk_identity_uses_pixel_hash_for_same_document_position(tmp_path):
    first_result, first_stored, _ = await ingest(
        tmp_path,
        [page(1, "same text", pixels=b"same-header" * 20 + b"red")],
    )
    second_result, second_stored, _ = await ingest(
        tmp_path,
        [page(1, "same text", pixels=b"same-header" * 20 + b"blue")],
    )

    assert first_result.success
    assert second_result.success
    first_image = next(
        child for child in first_stored["children"] if child.modality == Modality.IMAGE
    )
    second_image = next(
        child for child in second_stored["children"] if child.modality == Modality.IMAGE
    )
    assert first_image.text == second_image.text == "[Image]"
    assert first_image.index_in_parent == second_image.index_in_parent
    assert first_image.document_id == second_image.document_id
    assert first_image.content_hash != second_image.content_hash
    assert first_image.id != second_image.id


async def test_visual_chunk_identity_reuses_same_id_for_same_pixels(tmp_path):
    first_result, first_stored, _ = await ingest(
        tmp_path,
        [page(1, "same text", pixels=b"same-header" * 20 + b"red")],
    )
    second_result, second_stored, _ = await ingest(
        tmp_path,
        [page(1, "same text", pixels=b"same-header" * 20 + b"red")],
    )

    assert first_result.success
    assert second_result.success
    first_image = next(
        child for child in first_stored["children"] if child.modality == Modality.IMAGE
    )
    second_image = next(
        child for child in second_stored["children"] if child.modality == Modality.IMAGE
    )
    assert first_image.content_hash == second_image.content_hash
    assert first_image.id == second_image.id


async def test_visual_pixels_survive_parent_expansion_and_mixed_reranking():
    result = SearchResult(text="[Image]", image_data=b"pixels", modality=Modality.IMAGE, page=2)

    class Pool:
        @asynccontextmanager
        async def acquire(self):
            yield SimpleNamespace(
                fetch=AsyncMock(
                    return_value=[
                        {
                            "id": result.parent_id,
                            "text": "OCR context",
                            "page_start": 2,
                            "page_end": 2,
                            "section_heading": None,
                        }
                    ]
                )
            )

    packed = await _expand_to_parents(Pool(), [result], tenant_id="tenant-a")
    assert packed[0].image_data == b"pixels"
    reranker = SimpleNamespace(
        rerank=AsyncMock(side_effect=AssertionError("visual results require pixels")),
        rerank_mixed=AsyncMock(return_value=[-1.25]),
    )
    ranked = await _rerank_parents(reranker, "a red triangle", packed)
    assert ranked[0].rerank_score == -1.25
    assert reranker.rerank_mixed.call_args.args[1] == [{"image": b"pixels", "text": "OCR context"}]


async def test_visual_reranking_cannot_fall_back_to_text_only_provider():
    reranker = SimpleNamespace(rerank=AsyncMock(return_value=[0.9]))
    with pytest.raises(ValueError, match="(?i)visual|multimodal"):
        await _rerank_parents(
            reranker,
            "triangle",
            [SearchResult(text="image", image_data=b"pixels", modality=Modality.IMAGE)],
        )
    reranker.rerank.assert_not_called()

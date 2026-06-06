"""Tests for ProjectOracle integration adapter.

Uses temporary files on disk and in-memory fixtures. No network,
Docker, or API keys required.
"""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.integration.project_oracle import (
    OracleExportFormat,
    ProjectOracleAdapter,
    _entity_to_dict,
    _loaded_doc_to_oracle,
)
from triple_hybrid_rag.types import Entity, EntityType, LoadedDocument, PageContent

# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════


def _make_text_file(tmp_path: Path, name: str = "test_doc.txt", content: str | None = None) -> Path:
    """Write a temporary text file and return its path."""
    path = tmp_path / name
    path.write_text(content or "Hello world.\nThis is a test document.\n", encoding="utf-8")
    return path


def _make_config(enabled: bool = True) -> RAGConfig:
    """Create a minimal RAGConfig with ProjectOracle toggle."""
    return RAGConfig(
        rag_project_oracle_enabled=enabled,
        database_url="postgresql://unused:unused@localhost:5432/unused",
        openai_api_key="test-key",
        jina_api_key="test-key",
    )


def _make_loaded_doc(
    file_path: str = "/tmp/test.txt",
    title: str = "Test Doc",
    text: str = "Page one content.\nPage two content.",
) -> LoadedDocument:
    """Build a ``LoadedDocument`` without an actual file on disk."""
    from triple_hybrid_rag.ingestion.loaders import FileType

    return LoadedDocument(
        file_path=file_path,
        file_type=FileType.TXT,
        file_hash="abc123",
        pages=[
            PageContent(page_number=1, text="Page one content.", has_images=False),
            PageContent(page_number=2, text="Page two content.", has_images=False),
        ],
        metadata={"title": title, "author": "test"},
    )


def _make_entities() -> list[Entity]:
    """Build sample entities for testing."""
    return [
        Entity(
            id=uuid4(),
            name="OpenAI",
            canonical_name="openai",
            entity_type=EntityType.ORGANIZATION,
            description="AI research company",
        ),
        Entity(
            id=uuid4(),
            name="GPT-5",
            canonical_name="gpt-5",
            entity_type=EntityType.PRODUCT,
            description="Language model",
        ),
    ]


# ═══════════════════════════════════════════════════════════════════════════════
# OracleExportFormat TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestOracleExportFormat:
    """Dataclass construction and field access."""

    def test_default_construction(self) -> None:
        fmt = OracleExportFormat()
        assert fmt.title == ""
        assert fmt.content == ""
        assert fmt.chunks == []
        assert fmt.metadata == {}
        assert fmt.entities == []

    def test_full_construction(self) -> None:
        fmt = OracleExportFormat(
            title="My Doc",
            content="Full text",
            chunks=["chunk1", "chunk2"],
            metadata={"source": "test"},
            entities=[{"name": "AI", "entity_type": "CONCEPT", "confidence": 0.95}],
        )
        assert fmt.title == "My Doc"
        assert fmt.content == "Full text"
        assert len(fmt.chunks) == 2
        assert fmt.metadata["source"] == "test"
        assert fmt.entities[0]["name"] == "AI"
        assert fmt.entities[0]["entity_type"] == "CONCEPT"

    def test_snake_case_field_names(self) -> None:
        """Verify all fields use snake_case per Oracle schema."""
        fmt = OracleExportFormat()
        import dataclasses

        fields = {f.name for f in dataclasses.fields(fmt)}
        for f in fields:
            assert "_" in f or f.islower(), f"Field '{f}' is not snake_case"

    def test_asdict_serialization(self) -> None:
        """dataclasses.asdict should produce a JSON-compatible dict."""
        import dataclasses

        fmt = OracleExportFormat(
            title="T",
            content="C",
            chunks=["a"],
            metadata={"k": "v"},
            entities=[{"name": "E", "entity_type": "TYPE", "confidence": None}],
        )
        d = dataclasses.asdict(fmt)
        assert d["title"] == "T"
        assert d["content"] == "C"
        assert d["chunks"] == ["a"]
        assert d["metadata"]["k"] == "v"
        assert d["entities"][0]["name"] == "E"
        # All top-level keys are snake_case
        assert "entity_type" in d["entities"][0]


# ═══════════════════════════════════════════════════════════════════════════════
# _entity_to_dict TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestEntityToDict:
    def test_converts_entity(self) -> None:
        entity = Entity(
            name="TestCorp",
            canonical_name="testcorp",
            entity_type=EntityType.ORGANIZATION,
            description="A test company",
        )
        result = _entity_to_dict(entity)
        assert result["name"] == "TestCorp"
        assert result["entity_type"] == "ORGANIZATION"
        assert result["confidence"] is None
        assert result["description"] == "A test company"

    def test_falls_back_to_canonical_name(self) -> None:
        entity = Entity(
            name="",
            canonical_name="fallback_name",
            entity_type=EntityType.CONCEPT,
        )
        result = _entity_to_dict(entity)
        assert result["name"] == "fallback_name"


# ═══════════════════════════════════════════════════════════════════════════════
# _loaded_doc_to_oracle TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestLoadedDocToOracle:
    def test_converts_basic_doc(self) -> None:
        doc = _make_loaded_doc()
        entities = _make_entities()
        result = _loaded_doc_to_oracle(doc, entities)

        assert result.title == "Test Doc"
        assert "Page one content." in result.content
        assert "Page two content." in result.content
        assert len(result.chunks) == 2
        assert result.metadata["author"] == "test"
        assert result.metadata["file_type"] == "txt"
        assert len(result.entities) == 2
        assert result.entities[0]["name"] == "OpenAI"

    def test_empty_entities(self) -> None:
        doc = _make_loaded_doc()
        result = _loaded_doc_to_oracle(doc, [])
        assert result.entities == []

    def test_missing_title_falls_back_to_filename(self) -> None:
        doc = _make_loaded_doc(file_path="/data/report.pdf", title="")
        result = _loaded_doc_to_oracle(doc, [])
        assert result.title == "report"


# ═══════════════════════════════════════════════════════════════════════════════
# ProjectOracleAdapter TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestProjectOracleAdapter:
    """Integration-level adapter tests with temporary files."""

    # ── Disabled config ─────────────────────────────────────────────────────

    def test_adapt_document_returns_empty_when_disabled(self) -> None:
        adapter = ProjectOracleAdapter(config=_make_config(enabled=False))
        result = adapter.adapt_document("/nonexistent/file.txt")
        assert isinstance(result, OracleExportFormat)
        assert result.title == ""
        assert result.content == ""

    def test_adapt_corpus_returns_empty_when_disabled(self) -> None:
        adapter = ProjectOracleAdapter(config=_make_config(enabled=False))
        results = adapter.adapt_corpus(["a.txt", "b.txt"])
        assert results == []

    def test_export_json_returns_zero_when_disabled(self, tmp_path: Path) -> None:
        adapter = ProjectOracleAdapter(config=_make_config(enabled=False))
        count = adapter.export_json(
            tmp_path / "out.json", documents=[OracleExportFormat(title="x")]
        )
        assert count == 0
        assert not (tmp_path / "out.json").exists()

    # ── adapt_document ──────────────────────────────────────────────────────

    def test_adapt_document_with_real_file(self, tmp_path: Path) -> None:
        file_path = _make_text_file(tmp_path, "hello.txt", "Hello ProjectOracle!")
        adapter = ProjectOracleAdapter(config=_make_config(enabled=True))
        result = adapter.adapt_document(str(file_path))

        assert result.title == "hello"
        assert "Hello ProjectOracle!" in result.content
        assert len(result.chunks) >= 1
        assert result.metadata["file_path"] == str(file_path)
        assert result.metadata["file_type"] == "txt"

    def test_adapt_document_nonexistent_file_returns_empty(self) -> None:
        adapter = ProjectOracleAdapter(config=_make_config(enabled=True))
        result = adapter.adapt_document("/tmp/no_such_file_12345.txt")
        assert isinstance(result, OracleExportFormat)
        assert result.title == ""

    def test_adapt_document_with_entity_lookup(self, tmp_path: Path) -> None:
        file_path = _make_text_file(tmp_path, "ents.txt", "Entity test.")

        def lookup(path: str) -> list[Entity]:
            return [
                Entity(
                    id=uuid4(),
                    name="DetectedEntity",
                    entity_type=EntityType.CONCEPT,
                )
            ]

        adapter = ProjectOracleAdapter(config=_make_config(enabled=True), entity_lookup=lookup)
        result = adapter.adapt_document(str(file_path))
        assert len(result.entities) == 1
        assert result.entities[0]["name"] == "DetectedEntity"
        assert result.entities[0]["entity_type"] == "CONCEPT"

    # ── adapt_corpus ────────────────────────────────────────────────────────

    def test_adapt_corpus_multiple_documents(self, tmp_path: Path) -> None:
        f1 = _make_text_file(tmp_path, "doc1.txt", "First document.")
        f2 = _make_text_file(tmp_path, "doc2.txt", "Second document.")
        adapter = ProjectOracleAdapter(config=_make_config(enabled=True))
        results = adapter.adapt_corpus([str(f1), str(f2)])

        assert len(results) == 2
        titles = {r.title for r in results}
        assert "doc1" in titles
        assert "doc2" in titles

    def test_adapt_corpus_skips_failed_files(self, tmp_path: Path) -> None:
        good = _make_text_file(tmp_path, "good.txt", "Good doc.")
        adapter = ProjectOracleAdapter(config=_make_config(enabled=True))
        results = adapter.adapt_corpus([str(good), "/tmp/missing_file.txt"])
        # Only the good file should appear
        assert len(results) == 1
        assert results[0].title == "good"

    # ── export_json ─────────────────────────────────────────────────────────

    def test_export_json_writes_file_with_correct_structure(self, tmp_path: Path) -> None:
        out = tmp_path / "export.json"
        docs = [
            OracleExportFormat(title="Doc A", content="Text A"),
            OracleExportFormat(title="Doc B", content="Text B", chunks=["c1"]),
        ]
        adapter = ProjectOracleAdapter(config=_make_config(enabled=True))
        count = adapter.export_json(out, documents=docs)

        assert count == 2
        assert out.exists()

        raw = json.loads(out.read_text(encoding="utf-8"))
        assert raw["version"] == "1.0"
        assert len(raw["documents"]) == 2
        assert raw["documents"][0]["title"] == "Doc A"
        assert raw["documents"][1]["chunks"] == ["c1"]

    def test_export_json_from_doc_ids(self, tmp_path: Path) -> None:
        f1 = _make_text_file(tmp_path, "alpha.txt", "Alpha content.")
        out = tmp_path / "from_ids.json"
        adapter = ProjectOracleAdapter(config=_make_config(enabled=True))
        count = adapter.export_json(out, doc_ids=[str(f1)])
        assert count == 1

        raw = json.loads(out.read_text(encoding="utf-8"))
        assert raw["documents"][0]["title"] == "alpha"

    def test_export_json_empty_no_docs(self, tmp_path: Path) -> None:
        out = tmp_path / "empty.json"
        adapter = ProjectOracleAdapter(config=_make_config(enabled=True))
        count = adapter.export_json(out)
        assert count == 0
        raw = json.loads(out.read_text(encoding="utf-8"))
        assert raw["documents"] == []

    def test_export_json_snake_case_keys(self, tmp_path: Path) -> None:
        """Every key in the JSON output must be snake_case."""
        out = tmp_path / "keys.json"
        docs = [
            OracleExportFormat(
                title="Keys Test",
                content="Content",
                chunks=["c"],
                metadata={"some_key": "val"},
                entities=[{"name": "E", "entity_type": "T", "confidence": 1.0}],
            )
        ]
        adapter = ProjectOracleAdapter(config=_make_config(enabled=True))
        adapter.export_json(out, documents=docs)

        raw = json.loads(out.read_text(encoding="utf-8"))
        for doc in raw["documents"]:
            for key in doc:
                assert "_" in key or key.islower(), f"Top-level key '{key}' is not snake_case"
            for e in doc.get("entities", []):
                for ek in e:
                    assert "_" in ek or ek.islower(), f"Entity key '{ek}' is not snake_case"

    # ── load_json (round-trip) ──────────────────────────────────────────────

    def test_load_json_round_trip(self, tmp_path: Path) -> None:
        out = tmp_path / "roundtrip.json"
        original = [
            OracleExportFormat(
                title="Round Trip",
                content="Doc content",
                chunks=["chunk_a", "chunk_b"],
                metadata={"key": "value"},
                entities=[{"name": "E1", "entity_type": "CONCEPT", "confidence": 0.9}],
            )
        ]
        adapter = ProjectOracleAdapter(config=_make_config(enabled=True))
        adapter.export_json(out, documents=original)

        loaded = ProjectOracleAdapter.load_json(out)
        assert len(loaded) == 1
        assert loaded[0].title == "Round Trip"
        assert loaded[0].content == "Doc content"
        assert loaded[0].chunks == ["chunk_a", "chunk_b"]
        assert loaded[0].metadata["key"] == "value"
        assert loaded[0].entities[0]["name"] == "E1"

    def test_load_json_empty_file(self, tmp_path: Path) -> None:
        path = tmp_path / "empty_export.json"
        path.write_text(json.dumps({"version": "1.0", "documents": []}), encoding="utf-8")
        loaded = ProjectOracleAdapter.load_json(path)
        assert loaded == []

    def test_load_json_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            ProjectOracleAdapter.load_json(tmp_path / "nonexistent.json")

"""Tests for Obsidian-compatible vault export (vault_export.py).

Uses in-memory Document objects and tmp_path for filesystem operations.
No network, Docker, or API keys required.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.export.vault_export import (
    VaultExporter,
    _build_title_map,
    _extract_tags,
    _merge_frontmatter,
    _parse_frontmatter,
    _resolve_wiki_links,
    _serialize_frontmatter,
    _slugify_title,
)
from triple_hybrid_rag.types import Document, FileType, IngestionStatus


def _make_document(
    doc_id: UUID | None = None,
    *,
    title: str = "Test Document",
    file_name: str = "test.md",
    file_path: str = "/tmp/test.md",
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    tenant_id: str = "default",
    created_at: datetime | None = None,
) -> Document:
    return Document(
        id=doc_id or uuid4(),
        title=title,
        file_name=file_name,
        file_path=file_path,
        tags=tags or [],
        metadata=metadata or {},
        tenant_id=tenant_id,
        created_at=created_at or datetime(2025, 1, 15, 10, 0, 0),
        file_type=FileType.TXT,
        ingestion_status=IngestionStatus.COMPLETED,
    )


class TestSlugifyTitle:
    def test_slugify_basic_title(self) -> None:
        assert _slugify_title("My First Document") == "my-first-document"

    def test_slugify_special_characters(self) -> None:
        assert _slugify_title("Hello, World! (2025)") == "hello-world-2025"

    def test_slugify_empty_title_falls_back(self) -> None:
        assert _slugify_title("") == "untitled"

    def test_slugify_non_ascii_title(self) -> None:
        assert _slugify_title("Café Résumé") == "cafe-resume"

    def test_slugify_max_length(self) -> None:
        long_title = "a" * 100
        result = _slugify_title(long_title, max_length=30)
        assert len(result) <= 30
        assert result == "a" * 30

    def test_slugify_only_special_chars(self) -> None:
        assert _slugify_title("!!!") == "untitled"


class TestParseFrontmatter:
    def test_parse_basic_frontmatter(self) -> None:
        text = "---\ntitle: Hello\ntags: [a, b, c]\n---\n\nBody content here."
        meta, body = _parse_frontmatter(text)
        assert meta == {"title": "Hello", "tags": ["a", "b", "c"]}
        assert body.strip() == "Body content here."

    def test_parse_frontmatter_with_datetime(self) -> None:
        text = "---\ncreated: 2025-01-15T10:00:00\n---\nBody."
        meta, body = _parse_frontmatter(text)
        assert "created" in meta
        assert body.strip() == "Body."

    def test_parse_no_frontmatter(self) -> None:
        text = "Just a regular markdown file."
        meta, body = _parse_frontmatter(text)
        assert meta == {}
        assert body == text

    def test_parse_malformed_frontmatter_no_closing(self) -> None:
        text = "---\ntitle: Yes\nNo closing."
        meta, body = _parse_frontmatter(text)
        assert meta == {}

    def test_parse_empty_file(self) -> None:
        meta, body = _parse_frontmatter("")
        assert meta == {}
        assert body == ""

    def test_parse_block_list_and_multiline_values(self) -> None:
        text = "---\ntags:\n  - one\n  - two\nnotes: |\n  line a\n  line b\n---\nBody."
        meta, body = _parse_frontmatter(text)
        assert meta["tags"] == ["one", "two"]
        assert meta["notes"] == "line a\nline b"
        assert body.strip() == "Body."


class TestSerializeFrontmatter:
    def test_serialize_basic(self) -> None:
        result = _serialize_frontmatter({"title": "Test", "tags": ["x", "y"]})
        assert "---\n" in result
        assert "title: Test" in result
        assert "tags: ['x', 'y']" in result

    def test_serialize_with_list_tags(self) -> None:
        result = _serialize_frontmatter({"tags": ["tag1", "tag2"]})
        assert "tags: ['tag1', 'tag2']" in result

    def test_serialize_empty_frontmatter(self) -> None:
        result = _serialize_frontmatter({})
        assert result == "---\n---\n\n"

    def test_serialize_obsidian_format(self) -> None:
        """Generated frontmatter must be valid Obsidian YAML."""
        meta = {
            "title": "My Note",
            "created": "2025-01-15T10:00:00+00:00",
            "source": "/tmp/doc.md",
            "tags": ["research"],
            "aliases": ["Alt Name"],
        }
        result = _serialize_frontmatter(meta)
        assert result.startswith("---")
        assert "title: My Note" in result
        assert "tags: ['research']" in result
        assert "aliases: ['Alt Name']" in result

    def test_serialize_multiline_value_as_yaml_block(self) -> None:
        result = _serialize_frontmatter({"notes": "line a\nline b"})
        assert "notes: |" in result
        assert "  line a" in result
        assert "  line b" in result


def test_merge_frontmatter_preserves_custom_human_fields() -> None:
    merged = _merge_frontmatter(
        {"title": "Old", "human_notes": "keep me", "reviewers": ["alice"]},
        {"title": "New", "document_id": "doc-1"},
    )
    assert merged["title"] == "New"
    assert merged["document_id"] == "doc-1"
    assert merged["human_notes"] == "keep me"
    assert merged["reviewers"] == ["alice"]


class TestTagExtraction:
    def test_extract_tags_from_doc_tags(self) -> None:
        doc = _make_document(tags=["python", "rag"])
        tags = _extract_tags(doc)
        assert "python" in tags
        assert "rag" in tags

    def test_extract_tags_from_metadata_keywords(self) -> None:
        doc = _make_document(metadata={"keywords": ["ml", "ai"]})
        tags = _extract_tags(doc)
        assert "ml" in tags
        assert "ai" in tags

    def test_extract_tags_from_metadata_comma_string(self) -> None:
        doc = _make_document(metadata={"tags": "a, b, c"})
        tags = _extract_tags(doc)
        assert "a" in tags
        assert "b" in tags
        assert "c" in tags

    def test_extract_tags_from_metadata_categories(self) -> None:
        doc = _make_document(metadata={"categories": ["science"]})
        tags = _extract_tags(doc)
        assert "science" in tags

    def test_extract_tags_dedup(self) -> None:
        doc = _make_document(tags=["python"], metadata={"tags": "python, ml"})
        tags = _extract_tags(doc)
        assert tags.count("python") == 1
        assert "ml" in tags


class TestBuildTitleMap:
    def test_basic_title_mapping(self) -> None:
        docs = [_make_document(title="First Doc"), _make_document(title="Second Doc")]
        title_map = _build_title_map(docs)
        assert title_map.get("First Doc") == "first-doc"
        assert title_map.get("Second Doc") == "second-doc"

    def test_duplicate_titles_are_omitted_from_link_map(self) -> None:
        docs = [
            _make_document(title="Same Title", file_name="a.md"),
            _make_document(title="Same Title", file_name="b.md"),
        ]
        title_map = _build_title_map(docs)
        assert "Same Title" not in title_map

    def test_unique_titles_with_colliding_slugs_still_map_to_disambiguated_files(self) -> None:
        docs = [
            _make_document(title="Same Title", file_name="a.md"),
            _make_document(title="Same-Title", file_name="b.md"),
        ]
        title_map = _build_title_map(docs)
        assert title_map["Same Title"] == "same-title"
        assert title_map["Same-Title"] == "same-title-2"


class TestWikiLinkResolution:
    def test_resolve_simple_wiki_links(self) -> None:
        title_map = {"First Doc": "first-doc", "Second Doc": "second-doc"}
        text = "See First Doc and Second Doc for details."
        result = _resolve_wiki_links(text, title_map)
        assert "[[first-doc]]" in result
        assert "[[second-doc]]" in result

    def test_resolve_longest_match_first(self) -> None:
        title_map = {"AI": "ai", "AI Research": "ai-research"}
        text = "AI Research is important."
        result = _resolve_wiki_links(text, title_map)
        assert "[[ai-research]]" in result
        assert "[[ai]]" not in result

    def test_no_wiki_links_when_empty_map(self) -> None:
        text = "Nothing to resolve here."
        result = _resolve_wiki_links(text, {})
        assert result == text


class TestExportDocument:
    @pytest.mark.asyncio
    async def test_export_document_generates_frontmatter(self) -> None:
        config = RAGConfig(_env_file=None, rag_vault_export_enabled=True)
        doc = _make_document(title="My Note", tags=["research"])
        exporter = VaultExporter(config=config)
        markdown = await exporter.export_document(doc)
        assert markdown.startswith("---")
        assert "title: My Note" in markdown
        assert "tags: ['research']" in markdown

    @pytest.mark.asyncio
    async def test_export_document_includes_created_date(self) -> None:
        config = RAGConfig(_env_file=None, rag_vault_export_enabled=True)
        doc = _make_document(created_at=datetime(2025, 3, 1, 12, 0, 0))
        exporter = VaultExporter(config=config)
        markdown = await exporter.export_document(doc)
        assert "2025-03-01" in markdown

    @pytest.mark.asyncio
    async def test_export_document_includes_source(self) -> None:
        config = RAGConfig(_env_file=None, rag_vault_export_enabled=True)
        doc = _make_document(file_path="/data/report.pdf", title="Report")
        exporter = VaultExporter(config=config)
        markdown = await exporter.export_document(doc)
        assert "source: /data/report.pdf" in markdown

    @pytest.mark.asyncio
    async def test_export_document_includes_aliases(self) -> None:
        config = RAGConfig(_env_file=None, rag_vault_export_enabled=True)
        doc = _make_document(
            title="Main Doc",
            metadata={"aliases": ["Primary Reference", "Main"]},
        )
        exporter = VaultExporter(config=config)
        markdown = await exporter.export_document(doc)
        assert "aliases: ['Primary Reference', 'Main']" in markdown

    @pytest.mark.asyncio
    async def test_export_document_resolves_wiki_links(self) -> None:
        config = RAGConfig(_env_file=None, rag_vault_export_enabled=True)
        doc = _make_document(
            title="Doc A",
            metadata={"text": "Refer to Doc B for more details."},
        )
        title_map = {"Doc B": "doc-b"}
        exporter = VaultExporter(config=config)
        markdown = await exporter.export_document(doc, title_map=title_map)
        assert "[[doc-b]]" in markdown

    @pytest.mark.asyncio
    async def test_export_document_includes_content_body(self) -> None:
        config = RAGConfig(_env_file=None, rag_vault_export_enabled=True)
        doc = _make_document(
            title="Content Note",
            metadata={"text": "This is the full document body."},
        )
        exporter = VaultExporter(config=config)
        markdown = await exporter.export_document(doc)
        assert "This is the full document body." in markdown

    @pytest.mark.asyncio
    async def test_export_document_preserves_existing_body(self) -> None:
        config = RAGConfig(_env_file=None, rag_vault_export_enabled=True)
        doc = _make_document(title="Edited Note")
        exporter = VaultExporter(config=config)
        user_notes = "User added this personal note."
        markdown = await exporter.export_document(doc, existing_body=user_notes)
        assert "User added this personal note." in markdown
        assert "title: Edited Note" in markdown


class TestExportVault:
    @pytest.mark.asyncio
    async def test_export_vault_creates_files(self, tmp_path: Path) -> None:
        config = RAGConfig(
            _env_file=None,
            rag_vault_export_enabled=True,
            rag_vault_governance_enabled=False,
            rag_vault_export_dir=str(tmp_path / "vault"),
        )
        docs = [
            _make_document(title="Doc One", tenant_id="t1"),
            _make_document(title="Doc Two", tenant_id="t1"),
        ]
        exporter = VaultExporter(config=config)
        count = await exporter.export_vault(docs)
        assert count == 2
        out_dir = tmp_path / "vault" / "t1"
        assert out_dir.is_dir()
        files = sorted(p.name for p in out_dir.iterdir())
        assert len(files) == 2
        assert any(f.startswith("doc-one") for f in files)
        assert any(f.startswith("doc-two") for f in files)

    @pytest.mark.asyncio
    async def test_export_vault_tenant_scoped(self, tmp_path: Path) -> None:
        config = RAGConfig(
            _env_file=None,
            rag_vault_export_enabled=True,
            rag_vault_export_dir=str(tmp_path / "vault"),
        )
        docs = [
            _make_document(title="Doc A", tenant_id="tenant_a"),
            _make_document(title="Doc B", tenant_id="tenant_b"),
        ]
        exporter = VaultExporter(config=config)
        await exporter.export_vault(docs)
        assert (tmp_path / "vault" / "tenant_a").is_dir()
        assert (tmp_path / "vault" / "tenant_b").is_dir()

    @pytest.mark.asyncio
    async def test_export_vault_files_have_obsidian_frontmatter(self, tmp_path: Path) -> None:
        config = RAGConfig(
            _env_file=None,
            rag_vault_export_enabled=True,
            rag_vault_governance_enabled=False,
            rag_vault_export_dir=str(tmp_path / "vault"),
        )
        docs = [_make_document(title="Note Alpha", tags=["obsidian", "export"], tenant_id="t")]
        exporter = VaultExporter(config=config)
        await exporter.export_vault(docs)
        out_dir = tmp_path / "vault" / "t"
        files = list(out_dir.glob("*.md"))
        assert len(files) == 1
        content = files[0].read_text()
        assert content.startswith("---")
        assert "title: Note Alpha" in content
        assert "obsidian" in content
        assert "export" in content

    @pytest.mark.asyncio
    async def test_export_vault_preserves_user_edits(self, tmp_path: Path) -> None:
        config = RAGConfig(
            _env_file=None,
            rag_vault_export_enabled=True,
            rag_vault_export_dir=str(tmp_path / "vault"),
        )
        tenant_dir = tmp_path / "vault" / "default"
        tenant_dir.mkdir(parents=True)
        existing = "---\ntitle: Old Title\n---\n\nUser personal notes here."
        (tenant_dir / "my-doc.md").write_text(existing)

        doc = _make_document(title="My Doc", metadata={"text": "Fresh content."})
        exporter = VaultExporter(config=config)
        await exporter.export_vault([doc])

        updated = (tenant_dir / "my-doc.md").read_text()
        assert "Fresh content." in updated
        assert "User personal notes here." in updated

    @pytest.mark.asyncio
    async def test_export_vault_preserves_custom_frontmatter_and_multiline_values(
        self, tmp_path: Path
    ) -> None:
        doc_id = uuid4()
        config = RAGConfig(
            _env_file=None,
            rag_vault_export_enabled=True,
            rag_vault_export_dir=str(tmp_path / "vault"),
        )
        tenant_dir = tmp_path / "vault" / "default"
        tenant_dir.mkdir(parents=True)
        (tenant_dir / "my-doc.md").write_text(
            "---\n"
            "title: Human Title\n"
            "human_notes: |\n"
            "  line one\n"
            "  line two\n"
            "reviewers:\n"
            "  - alice\n"
            "---\n\n"
            "Human body.",
            encoding="utf-8",
        )

        doc = _make_document(doc_id=doc_id, title="My Doc", metadata={"text": "Fresh content."})
        await VaultExporter(config=config).export_vault([doc])

        frontmatter, body = _parse_frontmatter((tenant_dir / "my-doc.md").read_text())
        assert frontmatter["document_id"] == str(doc_id)
        assert frontmatter["human_notes"] == "line one\nline two"
        assert frontmatter["reviewers"] == ["alice"]
        assert "Human body." in body
        assert "Fresh content." in body

    @pytest.mark.asyncio
    async def test_export_vault_rejects_mismatched_frontmatter_even_when_body_empty(
        self, tmp_path: Path
    ) -> None:
        config = RAGConfig(
            _env_file=None,
            rag_vault_export_enabled=True,
            rag_vault_governance_enabled=False,
            rag_vault_export_dir=str(tmp_path / "vault"),
        )
        tenant_dir = tmp_path / "vault" / "tenant-a"
        tenant_dir.mkdir(parents=True)
        note_path = tenant_dir / "aurora-guide.md"
        original = "---\ntitle: Aurora Guide\ndocument_id: old-doc\ntenant_id: tenant-a\n---\n"
        note_path.write_text(original, encoding="utf-8")

        doc = _make_document(
            doc_id=uuid4(),
            title="Aurora Guide",
            tenant_id="tenant-a",
            metadata={"text": "Fresh generated body."},
        )

        with pytest.raises(ValueError, match="different document"):
            await VaultExporter(config=config).export_vault([doc])

        frontmatter, body = _parse_frontmatter(note_path.read_text(encoding="utf-8"))
        assert frontmatter["document_id"] == "old-doc"
        assert body == ""

    @pytest.mark.asyncio
    async def test_export_vault_materializes_agent_schema_when_governance_enabled(
        self, tmp_path: Path
    ) -> None:
        config = RAGConfig(
            _env_file=None,
            rag_vault_export_enabled=True,
            rag_vault_governance_enabled=True,
            rag_vault_export_dir=str(tmp_path / "vault"),
        )
        await VaultExporter(config=config).export_vault(
            [_make_document(title="Doc", tenant_id="t")]
        )

        schema = tmp_path / "vault" / "t" / "AGENT_SCHEMA.md"
        assert schema.exists()
        text = schema.read_text(encoding="utf-8")
        assert "Preserve human edits outside generated sections." in text
        assert "Do not auto-resolve contradictory claims or relation disputes." in text

    @pytest.mark.asyncio
    async def test_export_vault_disabled_returns_zero(self, tmp_path: Path) -> None:
        config = RAGConfig(
            _env_file=None,
            rag_vault_export_enabled=False,
            rag_vault_export_dir=str(tmp_path / "vault"),
        )
        docs = [_make_document(title="Never Exported")]
        exporter = VaultExporter(config=config)
        count = await exporter.export_vault(docs)
        assert count == 0

    @pytest.mark.asyncio
    async def test_export_vault_wiki_links_between_documents(self, tmp_path: Path) -> None:
        config = RAGConfig(
            _env_file=None,
            rag_vault_export_enabled=True,
            rag_vault_export_dir=str(tmp_path / "vault"),
        )
        docs = [
            _make_document(title="Doc X", metadata={"text": "Doc X references Doc Y in its body."}),
            _make_document(title="Doc Y", metadata={"text": "Doc Y stands alone."}),
        ]
        exporter = VaultExporter(config=config)
        await exporter.export_vault(docs)
        out_dir = tmp_path / "vault" / "default"
        x_files = list(out_dir.glob("doc-x*.md"))
        assert len(x_files) == 1
        content = x_files[0].read_text()
        assert "[[doc-y" in content

    @pytest.mark.asyncio
    async def test_export_vault_leaves_duplicate_title_references_plain(
        self, tmp_path: Path
    ) -> None:
        config = RAGConfig(
            _env_file=None,
            rag_vault_export_enabled=True,
            rag_vault_export_dir=str(tmp_path / "vault"),
        )
        docs = [
            _make_document(title="Duplicate", metadata={"text": "Link to Duplicate"}),
            _make_document(title="Duplicate", metadata={"text": "Second body"}),
        ]
        exporter = VaultExporter(config=config)
        await exporter.export_vault(docs)
        out_dir = tmp_path / "vault" / "default"

        assert (out_dir / "duplicate.md").is_file()
        assert (out_dir / "duplicate-2.md").is_file()
        content = (out_dir / "duplicate.md").read_text(encoding="utf-8")
        assert "[[duplicate-2]]" not in content
        assert "Link to Duplicate" in content

    @pytest.mark.asyncio
    async def test_export_vault_preserves_existing_note_when_read_fails(
        self, tmp_path: Path
    ) -> None:
        config = RAGConfig(
            _env_file=None,
            rag_vault_export_enabled=True,
            rag_vault_governance_enabled=False,
            rag_vault_export_dir=str(tmp_path / "vault"),
        )
        tenant_dir = tmp_path / "vault" / "tenant-a"
        tenant_dir.mkdir(parents=True)
        note_path = tenant_dir / "aurora-guide.md"
        original = b"\xff\xfeexisting bytes that are not valid utf-8"
        note_path.write_bytes(original)

        with pytest.raises(ValueError, match="could not be read safely"):
            await VaultExporter(config=config).export_vault(
                [
                    _make_document(
                        title="Aurora Guide",
                        tenant_id="tenant-a",
                        metadata={"text": "Fresh generated body."},
                    )
                ]
            )

        assert note_path.read_bytes() == original

    @pytest.mark.asyncio
    async def test_export_vault_uses_configured_dir(self, tmp_path: Path) -> None:
        config = RAGConfig(
            _env_file=None,
            rag_vault_export_enabled=True,
            rag_vault_export_dir=str(tmp_path / "obsidian"),
        )
        docs = [_make_document(title="One Doc")]
        exporter = VaultExporter(config=config)
        await exporter.export_vault(docs)
        assert (tmp_path / "obsidian" / "default").is_dir()

    @pytest.mark.asyncio
    async def test_export_vault_override_output_dir(self, tmp_path: Path) -> None:
        config = RAGConfig(
            _env_file=None,
            rag_vault_export_enabled=True,
            rag_vault_export_dir=str(tmp_path / "unused"),
        )
        docs = [_make_document(title="Doc")]
        exporter = VaultExporter(config=config)
        override = tmp_path / "custom_export"
        await exporter.export_vault(docs, output_dir=override)
        assert (override / "default").is_dir()
        assert not (tmp_path / "unused").exists()


class TestObsidianFrontmatter:
    """Acceptance criteria: valid Obsidian frontmatter."""

    @pytest.mark.asyncio
    async def test_frontmatter_has_required_obsidian_fields(self) -> None:
        config = RAGConfig(_env_file=None, rag_vault_export_enabled=True)
        doc = _make_document(
            title="Obsidian Test",
            tags=["vault"],
            file_path="/src/obsidian.md",
        )
        exporter = VaultExporter(config=config)
        markdown = await exporter.export_document(doc)

        assert "---\n" in markdown

        lines = markdown.split("\n")
        in_frontmatter = False
        frontmatter_keys: set[str] = set()
        for line in lines:
            if line.strip() == "---":
                if not in_frontmatter:
                    in_frontmatter = True
                    continue
                else:
                    break
            if in_frontmatter and ":" in line:
                key = line.split(":")[0].strip()
                frontmatter_keys.add(key)

        for required in ("title", "created", "source"):
            assert required in frontmatter_keys, f"Missing required key: {required}"

    @pytest.mark.asyncio
    async def test_frontmatter_tags_is_list(self) -> None:
        config = RAGConfig(_env_file=None, rag_vault_export_enabled=True)
        doc = _make_document(title="Tagged", tags=["a", "b", "c"])
        exporter = VaultExporter(config=config)
        markdown = await exporter.export_document(doc)
        assert "tags:" in markdown
        assert "[" in markdown.split("tags:")[1].split("\n")[0]
        assert "]" in markdown.split("tags:")[1].split("\n")[0]

    @pytest.mark.asyncio
    async def test_frontmatter_created_valid_iso(self) -> None:
        config = RAGConfig(_env_file=None, rag_vault_export_enabled=True)
        doc = _make_document(title="Timed")
        exporter = VaultExporter(config=config)
        markdown = await exporter.export_document(doc)

        iso_pattern = re.compile(r'created:\s*"?(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})')
        match = iso_pattern.search(markdown)
        assert match is not None, "created field must be valid ISO 8601 timestamp"


class TestConfigDefaults:
    def test_vault_export_enabled_default(self) -> None:
        assert RAGConfig.model_fields["rag_vault_export_enabled"].default is False

    def test_vault_export_dir_default(self) -> None:
        config = RAGConfig(_env_file=None)
        assert config.rag_vault_export_dir == "./vault"

    def test_vault_export_disabled_config(self) -> None:
        config = RAGConfig(_env_file=None, rag_vault_export_enabled=False)
        assert config.rag_vault_export_enabled is False

    def test_vault_export_custom_dir(self) -> None:
        config = RAGConfig(_env_file=None, rag_vault_export_dir="/custom/vault")
        assert config.rag_vault_export_dir == "/custom/vault"


class TestDisabledBehavior:
    @pytest.mark.asyncio
    async def test_exporter_respects_disabled_config(self, tmp_path: Path) -> None:
        config = RAGConfig(
            _env_file=None,
            rag_vault_export_enabled=False,
            rag_vault_export_dir=str(tmp_path / "vault"),
        )
        exporter = VaultExporter(config=config)
        docs = [_make_document(title="Never")]
        count = await exporter.export_vault(docs)
        assert count == 0


class TestExportAnswer:
    """Tests for VaultExporter.export_answer() — filing RAG answers as .md notes."""

    @pytest.mark.asyncio
    async def test_answer_filing_returns_path(self, tmp_path: Path) -> None:
        config = RAGConfig(
            _env_file=None,
            rag_vault_answer_filing_enabled=True,
            rag_vault_export_dir=str(tmp_path / "vault"),
        )
        exporter = VaultExporter(config=config)
        result = await exporter.export_answer(
            answer_text="42 is the answer.",
            query="What is the meaning of life?",
            sources=["Hitchhiker's Guide"],
        )
        assert result is not None
        assert result.endswith(".md")

    @pytest.mark.asyncio
    async def test_answer_filing_disabled_returns_none(self, tmp_path: Path) -> None:
        config = RAGConfig(
            _env_file=None,
            rag_vault_answer_filing_enabled=False,
            rag_vault_export_dir=str(tmp_path / "vault"),
        )
        exporter = VaultExporter(config=config)
        result = await exporter.export_answer(
            answer_text="Some answer.",
            query="Some query?",
            sources=[],
        )
        assert result is None

    @pytest.mark.asyncio
    async def test_answer_note_has_frontmatter(self, tmp_path: Path) -> None:
        config = RAGConfig(
            _env_file=None,
            rag_vault_answer_filing_enabled=True,
            rag_vault_export_dir=str(tmp_path / "vault"),
        )
        exporter = VaultExporter(config=config)
        await exporter.export_answer(
            answer_text="Test answer.",
            query="Test query?",
            sources=["Source A"],
            tags=["custom-tag"],
        )
        answer_file = (tmp_path / "vault" / "answers").glob("*.md")
        files = list(answer_file)
        assert len(files) == 1
        content = files[0].read_text()
        assert content.startswith("---")
        assert "Answer: Test query?" in content
        assert "tags:" in content
        assert "answer" in content
        assert "rag" in content
        assert "custom-tag" in content
        assert "created:" in content
        assert "sources:" in content

    @pytest.mark.asyncio
    async def test_answer_note_has_query_section(self, tmp_path: Path) -> None:
        config = RAGConfig(
            _env_file=None,
            rag_vault_answer_filing_enabled=True,
            rag_vault_export_dir=str(tmp_path / "vault"),
        )
        exporter = VaultExporter(config=config)
        await exporter.export_answer(
            answer_text="Because of gravity.",
            query="Why do things fall?",
            sources=[],
        )
        answer_file = (tmp_path / "vault" / "answers").glob("*.md")
        content = list(answer_file)[0].read_text()
        assert "## Query" in content
        assert "Why do things fall?" in content

    @pytest.mark.asyncio
    async def test_answer_note_has_answer_body(self, tmp_path: Path) -> None:
        config = RAGConfig(
            _env_file=None,
            rag_vault_answer_filing_enabled=True,
            rag_vault_export_dir=str(tmp_path / "vault"),
        )
        exporter = VaultExporter(config=config)
        await exporter.export_answer(
            answer_text="The detailed answer body.",
            query="Q?",
            sources=[],
        )
        answer_file = (tmp_path / "vault" / "answers").glob("*.md")
        content = list(answer_file)[0].read_text()
        assert "## Answer" in content
        assert "The detailed answer body." in content

    @pytest.mark.asyncio
    async def test_answer_note_linked_sources(self, tmp_path: Path) -> None:
        config = RAGConfig(
            _env_file=None,
            rag_vault_answer_filing_enabled=True,
            rag_vault_export_dir=str(tmp_path / "vault"),
        )
        exporter = VaultExporter(config=config)
        await exporter.export_answer(
            answer_text="Answer.",
            query="Query?",
            sources=["Guide to Life", "Manual"],
        )
        answer_file = (tmp_path / "vault" / "answers").glob("*.md")
        content = list(answer_file)[0].read_text()
        assert "## Sources" in content
        assert "[Guide to Life]]" in content or "guide-to-life" in content
        assert "[[Manual|Manual]]" in content or "manual" in content

    @pytest.mark.asyncio
    async def test_answer_note_no_sources_omits_sources_section(self, tmp_path: Path) -> None:
        config = RAGConfig(
            _env_file=None,
            rag_vault_answer_filing_enabled=True,
            rag_vault_export_dir=str(tmp_path / "vault"),
        )
        exporter = VaultExporter(config=config)
        await exporter.export_answer(
            answer_text="Answer.",
            query="Query?",
            sources=[],
        )
        answer_file = (tmp_path / "vault" / "answers").glob("*.md")
        content = list(answer_file)[0].read_text()
        assert "## Sources" not in content

    @pytest.mark.asyncio
    async def test_answer_note_in_answers_subdir(self, tmp_path: Path) -> None:
        config = RAGConfig(
            _env_file=None,
            rag_vault_answer_filing_enabled=True,
            rag_vault_export_dir=str(tmp_path / "vault"),
        )
        exporter = VaultExporter(config=config)
        await exporter.export_answer(
            answer_text="A.",
            query="Q?",
            sources=[],
        )
        assert (tmp_path / "vault" / "answers").is_dir()
        files = list((tmp_path / "vault" / "answers").glob("*.md"))
        assert len(files) == 1

    @pytest.mark.asyncio
    async def test_answer_note_custom_tags_in_frontmatter(self, tmp_path: Path) -> None:
        config = RAGConfig(
            _env_file=None,
            rag_vault_answer_filing_enabled=True,
            rag_vault_export_dir=str(tmp_path / "vault"),
        )
        exporter = VaultExporter(config=config)
        await exporter.export_answer(
            answer_text="Answer.",
            query="Query?",
            sources=[],
            tags=["finance", "quarterly-report"],
        )
        answer_file = (tmp_path / "vault" / "answers").glob("*.md")
        content = list(answer_file)[0].read_text()
        assert "finance" in content
        assert "quarterly-report" in content

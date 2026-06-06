"""Tests for content catalog (index.md) and operation log (log.md).

Uses tmp_path for filesystem isolation. No network, Docker, or API keys.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.export.index_log import IndexLog
from triple_hybrid_rag.types import Document, FileType, IngestionStatus

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _make_doc(
    doc_id: UUID | None = None,
    *,
    title: str = "Test Document",
    file_name: str = "test.md",
    file_path: str = "/tmp/test.md",
    tags: list[str] | None = None,
    created_at: datetime | None = None,
) -> Document:
    return Document(
        id=doc_id or uuid4(),
        title=title,
        file_name=file_name,
        file_path=file_path,
        tags=tags or [],
        metadata={},
        tenant_id="default",
        created_at=created_at or datetime(2025, 1, 15, 10, 0, 0),
        file_type=FileType.TXT,
        ingestion_status=IngestionStatus.COMPLETED,
    )


def _read_raw(path: Path) -> str:
    return path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# IndexLog construction
# ---------------------------------------------------------------------------


class TestIndexLogInit:
    def test_init_default_config(self, tmp_path: Path) -> None:
        log = IndexLog(output_dir=str(tmp_path))
        assert log._output_dir == tmp_path
        assert log._index_path == tmp_path / "index.md"
        assert log._log_path == tmp_path / "log.md"

    def test_init_with_config_override(self, tmp_path: Path) -> None:
        config = RAGConfig(rag_vault_export_dir=str(tmp_path / "custom"))
        log = IndexLog(config=config)
        assert log._output_dir == tmp_path / "custom"

    def test_init_explicit_path_wins(self, tmp_path: Path) -> None:
        config = RAGConfig(rag_vault_export_dir="/nonexistent")
        log = IndexLog(output_dir=str(tmp_path), config=config)
        assert log._output_dir == tmp_path


# ---------------------------------------------------------------------------
# build_index
# ---------------------------------------------------------------------------


class TestBuildIndex:
    def test_build_index_creates_file(self, tmp_path: Path) -> None:
        log = IndexLog(output_dir=str(tmp_path))
        docs = [_make_doc(title="Alpha"), _make_doc(title="Beta")]
        count = log.build_index(docs)
        assert count == 2
        assert log._index_path.exists()

    def test_build_index_content_structure(self, tmp_path: Path) -> None:
        log = IndexLog(output_dir=str(tmp_path))
        doc = _make_doc(title="My Report", file_name="report.pdf", tags=["finance", "urgent"])
        log.build_index([doc])
        raw = _read_raw(log._index_path)
        assert "# Vault Index" in raw
        assert "Document ID" in raw
        assert "Title" in raw
        assert str(doc.id) in raw
        assert "My Report" in raw
        assert "/tmp/test.md" in raw  # file_path in source column
        assert "finance, urgent" in raw

    def test_build_index_overwrites_existing(self, tmp_path: Path) -> None:
        log = IndexLog(output_dir=str(tmp_path))
        log.build_index([_make_doc(title="First")])
        log.build_index([_make_doc(title="Second")])
        raw = _read_raw(log._index_path)
        assert "First" not in raw
        assert "Second" in raw

    def test_build_index_empty_list(self, tmp_path: Path) -> None:
        log = IndexLog(output_dir=str(tmp_path))
        count = log.build_index([])
        assert count == 0
        assert log._index_path.exists()
        raw = _read_raw(log._index_path)
        # Only header rows, no data rows
        assert "| # |" in raw

    def test_build_index_sorts_by_created_at(self, tmp_path: Path) -> None:
        log = IndexLog(output_dir=str(tmp_path))
        older = _make_doc(title="Older", created_at=datetime(2024, 1, 1))
        newer = _make_doc(title="Newer", created_at=datetime(2025, 1, 1))
        log.build_index([newer, older])
        raw = _read_raw(log._index_path)
        older_pos = raw.index("Older")
        newer_pos = raw.index("Newer")
        assert older_pos < newer_pos

    def test_build_index_returns_correct_count(self, tmp_path: Path) -> None:
        log = IndexLog(output_dir=str(tmp_path))
        docs = [_make_doc() for _ in range(10)]
        assert log.build_index(docs) == 10


# ---------------------------------------------------------------------------
# append_log
# ---------------------------------------------------------------------------


class TestAppendLog:
    def test_append_log_creates_file(self, tmp_path: Path) -> None:
        log = IndexLog(output_dir=str(tmp_path))
        log.append_log("EXPORT", {"count": 3})
        assert log._log_path.exists()

    def test_append_log_content(self, tmp_path: Path) -> None:
        log = IndexLog(output_dir=str(tmp_path))
        log.append_log("EXPORT", {"count": 5})
        raw = _read_raw(log._log_path)
        assert "# Operation Log" in raw
        assert "EXPORT" in raw
        assert '"count": 5' in raw or '"count":5' in raw

    def test_append_log_is_append_only(self, tmp_path: Path) -> None:
        log = IndexLog(output_dir=str(tmp_path))
        log.append_log("FIRST")
        log.append_log("SECOND")
        raw = _read_raw(log._log_path)
        first_pos = raw.index("FIRST")
        second_pos = raw.index("SECOND")
        assert first_pos < second_pos

    def test_append_log_without_metadata(self, tmp_path: Path) -> None:
        log = IndexLog(output_dir=str(tmp_path))
        log.append_log("DELETE")
        raw = _read_raw(log._log_path)
        assert "DELETE" in raw
        assert "{}" in raw

    def test_append_log_multiple_entries(self, tmp_path: Path) -> None:
        log = IndexLog(output_dir=str(tmp_path))
        for i in range(5):
            log.append_log("OP", {"index": i})
        raw = _read_raw(log._log_path)
        # Should have 5 data rows (6 lines total: 1 header + 5 entries)
        data_lines = [
            line
            for line in raw.splitlines()
            if line.startswith("|") and "Timestamp" not in line and "---" not in line
        ]
        assert len(data_lines) == 5


# ---------------------------------------------------------------------------
# read_index
# ---------------------------------------------------------------------------


class TestReadIndex:
    def test_read_index_returns_entries(self, tmp_path: Path) -> None:
        log = IndexLog(output_dir=str(tmp_path))
        doc = _make_doc(title="Read Test", file_name="readme.md")
        log.build_index([doc])
        entries = log.read_index()
        assert len(entries) == 1
        entry = entries[0]
        assert entry["title"] == "Read Test"
        assert entry["source"] == "/tmp/test.md"
        assert entry["tags"] == ""

    def test_read_index_multiple_entries(self, tmp_path: Path) -> None:
        log = IndexLog(output_dir=str(tmp_path))
        docs = [_make_doc(title=f"Doc {i}") for i in range(3)]
        log.build_index(docs)
        entries = log.read_index()
        assert len(entries) == 3

    def test_read_index_raises_when_missing(self, tmp_path: Path) -> None:
        log = IndexLog(output_dir=str(tmp_path))
        with pytest.raises(FileNotFoundError, match="index.md not found"):
            log.read_index()

    def test_read_index_field_names(self, tmp_path: Path) -> None:
        log = IndexLog(output_dir=str(tmp_path))
        log.build_index([_make_doc(title="Fields")])
        entries = log.read_index()
        entry = entries[0]
        assert "document_id" in entry
        assert "title" in entry
        assert "source" in entry
        assert "created" in entry
        assert "tags" in entry


# ---------------------------------------------------------------------------
# read_log
# ---------------------------------------------------------------------------


class TestReadLog:
    def test_read_log_returns_entries(self, tmp_path: Path) -> None:
        log = IndexLog(output_dir=str(tmp_path))
        log.append_log("EXPORT", {"count": 10})
        entries = log.read_log()
        assert len(entries) == 1

    def test_read_log_parses_metadata(self, tmp_path: Path) -> None:
        log = IndexLog(output_dir=str(tmp_path))
        log.append_log("EXPORT", {"count": 7, "source": "web"})
        entries = log.read_log()
        meta = entries[0]["metadata"]
        assert isinstance(meta, dict)
        assert meta["count"] == 7
        assert meta["source"] == "web"

    def test_read_log_without_metadata(self, tmp_path: Path) -> None:
        log = IndexLog(output_dir=str(tmp_path))
        log.append_log("PING")
        entries = log.read_log()
        assert entries[0]["operation"] == "PING"
        assert entries[0]["metadata"] == {}

    def test_read_log_multiple_entries(self, tmp_path: Path) -> None:
        log = IndexLog(output_dir=str(tmp_path))
        for i in range(4):
            log.append_log("OP", {"i": i})
        entries = log.read_log()
        assert len(entries) == 4

    def test_read_log_raises_when_missing(self, tmp_path: Path) -> None:
        log = IndexLog(output_dir=str(tmp_path))
        with pytest.raises(FileNotFoundError, match="log.md not found"):
            log.read_log()


# ---------------------------------------------------------------------------
# round-trip
# ---------------------------------------------------------------------------


class TestRoundTrip:
    def test_build_then_read_then_append(self, tmp_path: Path) -> None:
        log = IndexLog(output_dir=str(tmp_path))
        docs = [_make_doc(title=f"Doc {i}") for i in range(2)]
        log.build_index(docs)
        assert len(log.read_index()) == 2

        log.append_log("EXPORT", {"count": 2})
        log.append_log("REBUILD")
        entries = log.read_log()
        assert len(entries) == 2
        assert entries[0]["operation"] == "EXPORT"
        assert entries[1]["operation"] == "REBUILD"


# ---------------------------------------------------------------------------
# config flag
# ---------------------------------------------------------------------------


class TestConfigFlag:
    def test_flag_defaults_to_false(self) -> None:
        config = RAGConfig()
        assert config.rag_index_log_enabled is False

    def test_flag_can_be_enabled(self) -> None:
        config = RAGConfig(rag_index_log_enabled=True)
        assert config.rag_index_log_enabled is True

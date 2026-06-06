"""ProjectOracle integration adapter.

Converts ingested RAG documents into ProjectOracle-compatible format
with full bidirectional support — export to Oracle JSON schema and
potential re-ingestion from Oracle exports.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from triple_hybrid_rag.config import RAGConfig, get_settings
from triple_hybrid_rag.ingestion.loaders import DocumentLoader, LoadedDocument
from triple_hybrid_rag.types import Entity as RAGEntity

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# DATA CONTRACTS
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass
class OracleExportFormat:
    """ProjectOracle-compatible export representation of an ingested document.

    All field names use snake_case to match the Oracle JSON schema contract.

    Attributes:
        title: Document title.
        content: Full document text content.
        chunks: List of chunk-level text fragments.
        metadata: Arbitrary key-value metadata from the source document.
        entities: Extracted entities as plain dicts with ``name``,
            ``entity_type``, and ``confidence`` keys.
    """

    title: str = ""
    content: str = ""
    chunks: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    entities: list[dict[str, Any]] = field(default_factory=list)


# ═══════════════════════════════════════════════════════════════════════════════
# ADAPTER
# ═══════════════════════════════════════════════════════════════════════════════


def _entity_to_dict(entity: RAGEntity) -> dict[str, Any]:
    """Convert a RAG ``Entity`` to a plain dict with Oracle-compatible keys."""
    return {
        "name": entity.name or entity.canonical_name,
        "entity_type": entity.entity_type.value,
        "confidence": None,
        "description": entity.description,
    }


def _loaded_doc_to_oracle(doc: LoadedDocument, entities: list[RAGEntity]) -> OracleExportFormat:
    """Convert a ``LoadedDocument`` + optional entities into ``OracleExportFormat``."""
    title = doc.metadata.get("title") or Path(doc.file_path).stem
    content_parts: list[str] = []
    chunks: list[str] = []

    for page in doc.pages:
        content_parts.append(page.text)
        if page.text.strip():
            chunks.append(page.text.strip())

    content = "\n\n".join(content_parts)

    metadata: dict[str, Any] = dict(doc.metadata)
    metadata.setdefault("file_path", doc.file_path)
    metadata.setdefault("file_type", doc.file_type.value)
    metadata.setdefault("file_hash", doc.file_hash)

    entity_dicts = [_entity_to_dict(e) for e in entities]

    return OracleExportFormat(
        title=title,
        content=content,
        chunks=chunks,
        metadata=metadata,
        entities=entity_dicts,
    )


class ProjectOracleAdapter:
    """Adapter that converts ingested RAG documents into ProjectOracle format.

    Supports single-document, batch, and JSON-file export workflows.
    When ``rag_project_oracle_enabled`` is ``False`` all methods return
    empty results / no-op.

    Args:
        config: Optional ``RAGConfig``. Falls back to ``get_settings()``.
        entity_lookup: Optional callable that returns a list of ``Entity``
            objects given a document path. Used to attach extracted entities
            to the export.
    """

    def __init__(
        self,
        config: RAGConfig | None = None,
        entity_lookup: (Callable[[str], list[RAGEntity]] | None) = None,
    ) -> None:
        self._config = config or get_settings()
        self._entity_lookup = entity_lookup or (lambda _: [])
        self._loader = DocumentLoader()

    # ── Public API ──────────────────────────────────────────────────────────

    def adapt_document(self, document_path: str) -> OracleExportFormat:
        """Load a single document and convert it to ``OracleExportFormat``.

        Args:
            document_path: Absolute or relative path to the source file.

        Returns:
            An ``OracleExportFormat`` instance. If the integration is
            disabled or the file cannot be loaded, returns an empty format.
        """
        if not self._config.rag_project_oracle_enabled:
            logger.info("ProjectOracle integration disabled — returning empty export")
            return OracleExportFormat()

        try:
            loaded = self._loader.load(document_path)
        except Exception:
            logger.exception("Failed to load document %s", document_path)
            return OracleExportFormat()

        if loaded.error:
            logger.warning("Document %s loaded with error: %s", document_path, loaded.error)
            return OracleExportFormat()

        entities = self._entity_lookup(document_path)
        return _loaded_doc_to_oracle(loaded, entities)

    def adapt_corpus(self, doc_ids: list[str]) -> list[OracleExportFormat]:
        """Convert a batch of document paths into ``OracleExportFormat`` list.

        Args:
            doc_ids: List of document file paths.

        Returns:
            List of ``OracleExportFormat`` instances (one per successfully
            loaded document). Failed documents are skipped with a warning.
        """
        if not self._config.rag_project_oracle_enabled:
            return []

        results: list[OracleExportFormat] = []
        for doc_id in doc_ids:
            result = self.adapt_document(doc_id)
            if result.content or result.title:
                results.append(result)
        return results

    def export_json(
        self,
        output_path: Path,
        documents: list[OracleExportFormat] | None = None,
        doc_ids: list[str] | None = None,
    ) -> int:
        """Write Oracle-compatible JSON to *output_path*.

        Accepts either pre-built ``OracleExportFormat`` objects via
        *documents* or source file paths via *doc_ids* (which are converted
        via ``adapt_corpus``).

        The JSON output uses snake_case keys matching the Oracle schema:

        .. code-block:: json

            {
              "version": "1.0",
              "documents": [ { "title": "...", "content": "...", ... } ]
            }

        Args:
            output_path: Destination file path for the JSON export.
            documents: Pre-built export objects (mutually exclusive with
                *doc_ids*).
            doc_ids: Source document paths to convert (mutually exclusive
                with *documents*).

        Returns:
            Number of documents written to the export file.
        """
        if not self._config.rag_project_oracle_enabled:
            return 0

        if documents is not None:
            payload = documents
        elif doc_ids is not None:
            payload = self.adapt_corpus(doc_ids)
        else:
            payload = []

        export: dict[str, Any] = {
            "version": "1.0",
            "documents": [asdict(doc) for doc in payload],
        }

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(export, indent=2, default=str, ensure_ascii=False),
            encoding="utf-8",
        )

        logger.info("Exported %d documents to %s", len(payload), output_path)
        return len(payload)

    @staticmethod
    def load_json(input_path: Path) -> list[OracleExportFormat]:
        """Load a previously exported Oracle JSON file back into objects.

        Args:
            input_path: Path to the JSON export file.

        Returns:
            List of ``OracleExportFormat`` instances reconstructed from the
            JSON file.
        """
        raw = json.loads(input_path.read_text(encoding="utf-8"))
        documents_raw: list[dict[str, Any]] = raw.get("documents", [])
        return [OracleExportFormat(**doc) for doc in documents_raw]

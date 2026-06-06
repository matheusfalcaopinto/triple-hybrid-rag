"""Dependency-light code-aware ingestion hardening helpers.

The module keeps code ingestion deterministic and local-only: source files are
read as text, chunked through stdlib Python AST or a conservative JavaScript-like
scanner, and materialized into the existing ``rag_code_*`` graph record shapes.
It does not import scanned source packages, run builds, contact providers, or
require PostgreSQL.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from triple_hybrid_rag.code_ast_chunker import CodeAstChunkingResult, chunk_code_source_file
from triple_hybrid_rag.code_blast_radius import (
    CodeBlastRadiusReport,
    CodeBlastRadiusService,
    CodeBlastRadiusTarget,
    CodeGraphStoreSnapshotRepository,
)
from triple_hybrid_rag.code_graph import (
    CodeGraphRecords,
    InMemoryCodeGraphStore,
    build_code_graph_records,
)
from triple_hybrid_rag.code_ingestion_contract import (
    CODE_GRAPH_TABLES,
    CODE_INGESTION_EXPLICIT_MODE,
)
from triple_hybrid_rag.code_source_scanner import (
    CodeSourceFile,
    CodeSourceManifest,
    scan_local_code_source,
)
from triple_hybrid_rag.config import RAGConfig, get_settings

CODE_AWARE_INGESTION_EVIDENCE_ID = "code-aware-ingestion:no-infra-ast-graph-v1"
CODE_AWARE_GRAPH_NAMESPACE = CODE_GRAPH_TABLES


@dataclass(frozen=True)
class CodeAwareIngestionRequest:
    """Input for a deterministic code-aware ingestion pass."""

    source_path: str | Path
    tenant_id: str = "default"
    source_root_id: str | None = None
    config: RAGConfig | None = None


@dataclass(frozen=True)
class CodeAwareIngestionResult:
    """Local code-aware ingestion output suitable for tests and adapters."""

    manifest: CodeSourceManifest
    chunking_results: tuple[CodeAstChunkingResult, ...]
    graph_records: CodeGraphRecords
    file_contents: dict[str, str] = field(default_factory=dict)
    graph_namespace: tuple[str, ...] = CODE_AWARE_GRAPH_NAMESPACE
    evidence_ids: tuple[str, ...] = (CODE_AWARE_INGESTION_EVIDENCE_ID,)

    @property
    def parsed_paths(self) -> tuple[str, ...]:
        """Return parsed source paths in deterministic order."""

        return tuple(
            sorted(result.path for result in self.chunking_results if result.parse_status == "parsed")
        )

    def to_public_dict(self) -> dict[str, object]:
        """Return a JSON-safe summary without raw source text."""

        return {
            "evidence_ids": list(self.evidence_ids),
            "graph_namespace": list(self.graph_namespace),
            "manifest": self.manifest.to_public_dict(),
            "parsed_paths": list(self.parsed_paths),
            "parser_status_counts": _parser_status_counts(self.chunking_results),
            "record_counts": {
                "rag_code_files": len(self.graph_records.files),
                "rag_code_modules": len(self.graph_records.modules),
                "rag_code_symbols": len(self.graph_records.symbols),
                "rag_code_edges": len(self.graph_records.edges),
            },
        }


class CodeAwareIngestor:
    """Scan, chunk, and materialize code graph records without live infrastructure."""

    def __init__(self, config: RAGConfig | None = None) -> None:
        self.config: RAGConfig = config or get_settings()

    def ingest_local(self, request: CodeAwareIngestionRequest) -> CodeAwareIngestionResult:
        """Run a local code-aware ingestion pass over an allowed repository path.

        Args:
            request: Source path, tenant, optional root id, and optional config.

        Returns:
            Manifest, AST/scanner chunking results, and ``rag_code_*`` records.

        Raises:
            ValueError: If code-aware ingestion is not explicitly enabled or the
                scanner rejects the source path/caps.
        """

        config = request.config or self.config
        require_code_aware_enabled(config)
        source_path = Path(request.source_path).expanduser().resolve(strict=True)
        source_root_id = request.source_root_id or _source_root_id(source_path)
        manifest = scan_local_code_source(source_path, source_root_id=source_root_id, config=config)
        base_dir = source_path if source_path.is_dir() else source_path.parent
        contents = _read_chunkable_contents(base_dir, manifest)
        chunking_results = tuple(
            chunk_code_source_file(source_file, contents[source_file.path])
            if source_file.path in contents
            else chunk_code_source_file(source_file, b"")
            for source_file in manifest.files
            if source_file.parser_eligible or source_file.language is not None
        )
        parsed_contents: dict[str, str | bytes] = {
            result.path: contents[result.path]
            for result in chunking_results
            if result.parse_status == "parsed" and result.path in contents
        }
        graph_records = build_code_graph_records(
            tenant_id=request.tenant_id,
            chunking_results=list(chunking_results),
            file_contents=parsed_contents,
        )
        return CodeAwareIngestionResult(
            manifest=manifest,
            chunking_results=chunking_results,
            graph_records=graph_records,
            file_contents={key: str(value) for key, value in parsed_contents.items()},
        )

    async def blast_radius_report(
        self,
        result: CodeAwareIngestionResult,
        *,
        tenant_id: str,
        target: CodeBlastRadiusTarget,
    ) -> CodeBlastRadiusReport:
        """Compute static blast-radius information over local graph records."""

        store = InMemoryCodeGraphStore()
        await store.persist(result.graph_records)
        service = CodeBlastRadiusService(CodeGraphStoreSnapshotRepository(store))
        return await service.report(tenant_id=tenant_id, target=target)


def require_code_aware_enabled(config: RAGConfig) -> None:
    """Fail closed unless code-aware ingestion is explicitly enabled."""

    if not is_code_aware_enabled(config):
        raise ValueError(
            "Code-aware ingestion requires RAG_CODE_INGESTION_ENABLED=true and "
            "RAG_CODE_INGESTION_MODE=code."
        )


def is_code_aware_enabled(config: RAGConfig) -> bool:
    """Return whether config allows code-aware ingestion execution."""

    mode = str(getattr(config, "rag_code_ingestion_mode", "disabled")).strip().lower()
    return bool(getattr(config, "rag_code_ingestion_enabled", False)) and mode == CODE_INGESTION_EXPLICIT_MODE


def chunk_code_text(
    *,
    path: str,
    text: str,
    source_root_id: str = "memory",
    language: str | None = None,
) -> CodeAstChunkingResult:
    """Chunk one in-memory code file for focused tests and adapters."""

    encoded = text.encode("utf-8")
    source_language = language or _language_from_path(path)
    source_file = CodeSourceFile(
        path=path,
        size_bytes=len(encoded),
        sha256=hashlib.sha256(encoded).hexdigest(),
        language=source_language,
        parser_eligible=source_language in {"python", "typescript", "javascript"},
        parse_status="degraded",
        source_root_id=source_root_id,
    )
    return chunk_code_source_file(source_file, text)


def _read_chunkable_contents(base_dir: Path, manifest: CodeSourceManifest) -> dict[str, str]:
    contents: dict[str, str] = {}
    for source_file in manifest.files:
        if not source_file.parser_eligible or source_file.parse_status.startswith("skipped_"):
            continue
        path = base_dir / source_file.path
        contents[source_file.path] = path.read_text(encoding="utf-8", errors="replace")
    return contents


def _parser_status_counts(results: tuple[CodeAstChunkingResult, ...]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for result in results:
        counts[result.parse_status] = counts.get(result.parse_status, 0) + 1
    return dict(sorted(counts.items()))


def _source_root_id(source_path: Path) -> str:
    stable = str(source_path).replace("\\", "/")
    return f"code-root:{hashlib.sha256(stable.encode('utf-8')).hexdigest()[:16]}"


def _language_from_path(path: str) -> str | None:
    suffix = Path(path).suffix.lower()
    if suffix == ".py":
        return "python"
    if suffix in {".ts", ".tsx"}:
        return "typescript"
    if suffix in {".js", ".jsx"}:
        return "javascript"
    return None

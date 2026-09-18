"""Local code scanning and explicit canonical persistence.

The module keeps code ingestion deterministic and local-only: source files are
read as text, chunked through stdlib Python AST or a conservative JavaScript-like
scanner, and materialized into the existing ``rag_code_*`` graph record shapes.
Scanning does not execute source code or contact providers. ``persist_result``
explicitly invokes the configured canonical ingestion and PostgreSQL stores.
"""

from __future__ import annotations

import hashlib
import inspect
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

from triple_hybrid_rag.code_ast_chunker import CodeAstChunkingResult, chunk_code_source_file
from triple_hybrid_rag.code_blast_radius import (
    CodeBlastRadiusReport,
    CodeBlastRadiusService,
    CodeBlastRadiusTarget,
    CodeGraphStoreSnapshotRepository,
)
from triple_hybrid_rag.code_graph import (
    AsyncPGCodeGraphStore,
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
class CodeAwarePersistenceResult:
    """Persistence summary for code-aware graph and searchable text writes."""

    documents_processed: int = 0
    parent_chunks: int = 0
    child_chunks: int = 0
    chunks_stored: int = 0
    graph_persisted: bool = False
    documents: tuple[dict[str, object], ...] = ()

    def to_public_dict(self) -> dict[str, object]:
        return {
            "documents_processed": self.documents_processed,
            "parent_chunks": self.parent_chunks,
            "child_chunks": self.child_chunks,
            "chunks_stored": self.chunks_stored,
            "graph_persisted": self.graph_persisted,
            "documents": list(self.documents),
        }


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
            sorted(
                result.path for result in self.chunking_results if result.parse_status == "parsed"
            )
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
    """Scan code locally, then persist it through an explicit async operation."""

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

    async def persist_result(
        self,
        result: CodeAwareIngestionResult,
        *,
        pool: Any,
        tenant_id: str,
        collection: str = "code",
        source_root_id: str | None = None,
        subject_id: str | None = None,
        job_id: str | None = None,
        persist_graph: bool = True,
        graph_store: Any | None = None,
        canonical_service_factory: Callable[..., Any] | None = None,
        config: RAGConfig | None = None,
    ) -> CodeAwarePersistenceResult:
        """Persist code graph records and searchable file contents via canonical ingestion.

        Archive validation remains a caller concern. This method accepts an
        already-scanned ``CodeAwareIngestionResult`` and writes only through
        explicit persistence seams supplied by the caller.
        """

        if pool is None:
            raise ValueError("pool is required for code-aware persistence")
        active_config = config or self.config
        require_code_aware_enabled(active_config)
        from triple_hybrid_rag.tenant import TenantScopedPool

        for records in (
            result.graph_records.files,
            result.graph_records.modules,
            result.graph_records.symbols,
            result.graph_records.edges,
        ):
            if any(record.tenant_id != tenant_id for record in records):
                raise ValueError("Code graph records do not belong to the requested tenant")
        pool = TenantScopedPool(pool, tenant_id)
        active_source_root_id = source_root_id or result.manifest.source_root_id
        graph_persisted = False
        if persist_graph:
            store = graph_store or AsyncPGCodeGraphStore(pool)
            await store.persist(result.graph_records)
            graph_persisted = True

        from triple_hybrid_rag.ingestion.service import (  # noqa: PLC0415
            CanonicalIngestionService,
        )
        from triple_hybrid_rag.types import SourceKind  # noqa: PLC0415

        factory = canonical_service_factory or CanonicalIngestionService
        service = factory(
            config=active_config,
            tenant_id=tenant_id,
            collection=collection,
            pool=pool,
        )
        totals = {
            "documents_processed": 0,
            "parent_chunks": 0,
            "child_chunks": 0,
            "chunks_stored": 0,
        }
        documents: list[dict[str, object]] = []
        try:
            for relative_path, text in sorted(result.file_contents.items()):
                if not text.strip():
                    continue
                source_uri = f"code-archive://{quote(active_source_root_id, safe='')}/{quote(relative_path, safe='/')}"
                ingest_result = await service.ingest_text(
                    text,
                    tenant_id=tenant_id,
                    collection=collection,
                    title=relative_path,
                    source_uri=source_uri,
                    source_kind=SourceKind.TEXT,
                    source_metadata={
                        "ingestion_mode": "code_aware",
                        "source_root_id": active_source_root_id,
                        "relative_path": relative_path,
                        "graph_namespace": list(result.graph_namespace),
                    },
                    subject_id=subject_id,
                    job_id=f"{job_id}:{relative_path}" if job_id else None,
                )
                if not bool(getattr(ingest_result, "success", False)):
                    raise ValueError(
                        f"Canonical ingestion failed for {relative_path}: "
                        f"{getattr(ingest_result, 'error', 'unknown error')}"
                    )
                stats = getattr(ingest_result, "stats", None)
                parent_chunks = int(getattr(stats, "parent_chunks", 0) or 0) if stats else 0
                child_chunks = int(getattr(stats, "child_chunks", 0) or 0) if stats else 0
                chunks_stored = int(getattr(stats, "chunks_stored", 0) or 0) if stats else 0
                receipt = getattr(ingest_result, "receipt", None)
                documents.append(
                    {
                        "relative_path": relative_path,
                        "source_uri": source_uri,
                        "document_id": (
                            str(receipt.document_id)
                            if receipt is not None
                            else (getattr(ingest_result, "metadata", {}) or {}).get("document_id")
                        ),
                        "parent_chunks": parent_chunks,
                        "child_chunks": child_chunks,
                        "chunks_stored": chunks_stored,
                    }
                )
                totals["documents_processed"] += (
                    int(getattr(stats, "documents_processed", 1) or 1) if stats else 1
                )
                totals["parent_chunks"] += parent_chunks
                totals["child_chunks"] += child_chunks
                totals["chunks_stored"] += chunks_stored
        finally:
            close = getattr(service, "close", None)
            if close is not None:
                maybe_awaitable = close()
                if inspect.isawaitable(maybe_awaitable):
                    await maybe_awaitable
        if not documents:
            raise ValueError("Code-aware ingestion produced no searchable source content")
        return CodeAwarePersistenceResult(
            documents_processed=totals["documents_processed"],
            parent_chunks=totals["parent_chunks"],
            child_chunks=totals["child_chunks"],
            chunks_stored=totals["chunks_stored"],
            graph_persisted=graph_persisted,
            documents=tuple(documents),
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
    return (
        bool(getattr(config, "rag_code_ingestion_enabled", False))
        and mode == CODE_INGESTION_EXPLICIT_MODE
    )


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

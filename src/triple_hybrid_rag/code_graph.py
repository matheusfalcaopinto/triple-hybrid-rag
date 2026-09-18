# pyright: reportMissingTypeStubs=false, reportAny=false, reportExplicitAny=false, reportUnknownArgumentType=false, reportUnknownVariableType=false

"""Namespaced code graph persistence for code-aware ingestion.

This module stores code files, modules, symbols, and dependency edges in the
`rag_code_*` namespace only. It consumes parsed code AST chunking results and
does not import or execute scanned source code.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import PurePosixPath
from typing import Any, Protocol, cast

from triple_hybrid_rag.code_ast_chunker import CodeAstChunkingResult, CodeChunk, CodeSpan
from triple_hybrid_rag.code_ingestion_contract import CODE_GRAPH_RELATION_TYPES

CODE_GRAPH_PARSER_ID = "python-ast"
CODE_GRAPH_PARSER_VERSION = "task56-python-ast-v1"
CODE_GRAPH_SOURCE = "code_ast_chunker"
CODE_GRAPH_CONFIDENCE = 1.0


@dataclass(frozen=True)
class CodeFileRecord:
    """Namespaced code file node ready for `rag_code_files`."""

    file_id: str
    tenant_id: str
    source_root_id: str
    relative_path: str
    language: str
    parse_status: str
    file_checksum: str
    size_bytes: int
    source_span: dict[str, int]
    content_hash: str
    parser_id: str
    parser_version: str
    parser_status: str
    confidence: float
    source: str
    provenance_evidence_ids: tuple[str, ...]
    metadata: dict[str, object] = field(default_factory=dict)

    def storage_metadata(self) -> dict[str, object]:
        """Return metadata carrying the full Task 57 node contract."""
        return _node_metadata(self)


@dataclass(frozen=True)
class CodeModuleRecord:
    """Namespaced code module node ready for `rag_code_modules`."""

    module_id: str
    tenant_id: str
    file_id: str
    source_root_id: str
    relative_path: str
    module_path: str
    file_checksum: str
    source_span: dict[str, int]
    content_hash: str
    parser_id: str
    parser_version: str
    parser_status: str
    confidence: float
    source: str
    provenance_evidence_ids: tuple[str, ...]
    unresolved_imports: tuple[dict[str, object], ...] = ()
    metadata: dict[str, object] = field(default_factory=dict)

    def storage_metadata(self) -> dict[str, object]:
        """Return metadata carrying the full Task 57 node contract."""
        payload = _node_metadata(self)
        payload["unresolved_imports"] = list(self.unresolved_imports)
        return payload


@dataclass(frozen=True)
class CodeSymbolRecord:
    """Namespaced code symbol node ready for `rag_code_symbols`."""

    symbol_id: str
    tenant_id: str
    file_id: str
    module_id: str
    source_root_id: str
    relative_path: str
    module_path: str
    symbol_path: str
    symbol_name: str
    symbol_kind: str
    file_checksum: str
    source_span: dict[str, int]
    content_hash: str
    parser_id: str
    parser_version: str
    parser_status: str
    confidence: float
    source: str
    provenance_evidence_ids: tuple[str, ...]
    metadata: dict[str, object] = field(default_factory=dict)

    def storage_metadata(self) -> dict[str, object]:
        """Return metadata carrying the full Task 57 node contract."""
        return _node_metadata(self)


@dataclass(frozen=True)
class CodeEdgeRecord:
    """Namespaced code graph edge ready for `rag_code_edges`."""

    edge_id: str
    tenant_id: str
    source_root_id: str
    relation_type: str
    source_node_type: str
    source_node_id: str
    target_node_type: str
    target_node_id: str
    relative_path: str
    file_checksum: str
    source_span: dict[str, int]
    content_hash: str
    parser_id: str
    parser_version: str
    parser_status: str
    confidence: float
    source: str
    provenance_evidence_ids: tuple[str, ...]
    metadata: dict[str, object] = field(default_factory=dict)

    def storage_metadata(self) -> dict[str, object]:
        """Return metadata carrying the full Task 57 edge contract."""
        payload = _edge_metadata(self)
        payload.update(self.metadata)
        return payload


@dataclass(frozen=True)
class CodeGraphRecords:
    """Complete code graph materialization for one ingestion batch."""

    files: tuple[CodeFileRecord, ...]
    modules: tuple[CodeModuleRecord, ...]
    symbols: tuple[CodeSymbolRecord, ...]
    edges: tuple[CodeEdgeRecord, ...]


class CodeGraphStore(Protocol):
    """Persistence seam for namespaced code graph records."""

    async def persist(self, records: CodeGraphRecords) -> None:
        """Persist records under their tenant and code namespace."""
        ...

    async def list_modules(self, tenant_id: str) -> list[CodeModuleRecord]:
        """List module nodes visible to one tenant."""
        ...

    async def list_files(self, tenant_id: str) -> list[CodeFileRecord]:
        """List file nodes visible to one tenant."""
        ...

    async def list_symbols(self, tenant_id: str) -> list[CodeSymbolRecord]:
        """List symbol nodes visible to one tenant."""
        ...

    async def list_edges(self, tenant_id: str) -> list[CodeEdgeRecord]:
        """List edge records visible to one tenant."""
        ...


class InMemoryCodeGraphStore:
    """Deterministic in-memory store for contract tests and local seams."""

    def __init__(self) -> None:
        self.files: dict[str, CodeFileRecord] = {}
        self.modules: dict[str, CodeModuleRecord] = {}
        self.symbols: dict[str, CodeSymbolRecord] = {}
        self.edges: dict[str, CodeEdgeRecord] = {}

    async def persist(self, records: CodeGraphRecords) -> None:
        self.files.update({record.file_id: record for record in records.files})
        self.modules.update({record.module_id: record for record in records.modules})
        self.symbols.update({record.symbol_id: record for record in records.symbols})
        self.edges.update({record.edge_id: record for record in records.edges})

    async def list_modules(self, tenant_id: str) -> list[CodeModuleRecord]:
        return [record for record in self.modules.values() if record.tenant_id == tenant_id]

    async def list_files(self, tenant_id: str) -> list[CodeFileRecord]:
        return [record for record in self.files.values() if record.tenant_id == tenant_id]

    async def list_symbols(self, tenant_id: str) -> list[CodeSymbolRecord]:
        return [record for record in self.symbols.values() if record.tenant_id == tenant_id]

    async def list_edges(self, tenant_id: str) -> list[CodeEdgeRecord]:
        return [record for record in self.edges.values() if record.tenant_id == tenant_id]


class AsyncPGCodeGraphStore:
    """AsyncPG-backed store for the `rag_code_*` table namespace."""

    def __init__(self, pool: Any) -> None:
        self.pool: Any = pool

    async def persist(self, records: CodeGraphRecords) -> None:
        async with self.pool.acquire() as connection:
            async with connection.transaction():
                for file_record in records.files:
                    await connection.execute(
                        """
                        INSERT INTO rag_code_files (
                            file_id, tenant_id, repository_id, source_uri, relative_path,
                            language, parse_status, content_hash, size_bytes, metadata
                        )
                        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10::jsonb)
                        ON CONFLICT (tenant_id, file_id) DO UPDATE SET
                            parse_status = EXCLUDED.parse_status,
                            content_hash = EXCLUDED.content_hash,
                            size_bytes = EXCLUDED.size_bytes,
                            metadata = EXCLUDED.metadata,
                            updated_at = CURRENT_TIMESTAMP
                        """,
                        file_record.file_id,
                        file_record.tenant_id,
                        file_record.source_root_id,
                        file_record.relative_path,
                        file_record.relative_path,
                        file_record.language,
                        file_record.parse_status,
                        file_record.content_hash,
                        file_record.size_bytes,
                        _json(file_record.storage_metadata()),
                    )
                for module_record in records.modules:
                    await connection.execute(
                        """
                        INSERT INTO rag_code_modules (
                            module_id, tenant_id, file_id, module_name, metadata
                        )
                        VALUES ($1, $2, $3, $4, $5::jsonb)
                        ON CONFLICT (tenant_id, module_id) DO UPDATE SET metadata = EXCLUDED.metadata
                        """,
                        module_record.module_id,
                        module_record.tenant_id,
                        module_record.file_id,
                        module_record.module_path,
                        _json(module_record.storage_metadata()),
                    )
                for symbol_record in records.symbols:
                    await connection.execute(
                        """
                        INSERT INTO rag_code_symbols (
                            symbol_id, tenant_id, file_id, module_id, symbol_name,
                            qualified_name, symbol_kind, start_line, end_line, metadata
                        )
                        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10::jsonb)
                        ON CONFLICT (tenant_id, symbol_id) DO UPDATE SET metadata = EXCLUDED.metadata
                        """,
                        symbol_record.symbol_id,
                        symbol_record.tenant_id,
                        symbol_record.file_id,
                        symbol_record.module_id,
                        symbol_record.symbol_name,
                        symbol_record.symbol_path,
                        symbol_record.symbol_kind,
                        symbol_record.source_span["start_line"],
                        symbol_record.source_span["end_line"],
                        _json(symbol_record.storage_metadata()),
                    )
                for edge_record in records.edges:
                    await connection.execute(
                        """
                        INSERT INTO rag_code_edges (
                            edge_id, tenant_id, repository_id, relation_type, source_node_type,
                            source_node_id, target_node_type, target_node_id, confidence, metadata
                        )
                        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10::jsonb)
                        ON CONFLICT (tenant_id, edge_id) DO UPDATE SET
                            confidence = EXCLUDED.confidence,
                            metadata = EXCLUDED.metadata
                        """,
                        edge_record.edge_id,
                        edge_record.tenant_id,
                        edge_record.source_root_id,
                        edge_record.relation_type,
                        edge_record.source_node_type,
                        edge_record.source_node_id,
                        edge_record.target_node_type,
                        edge_record.target_node_id,
                        edge_record.confidence,
                        _json(edge_record.storage_metadata()),
                    )

    async def list_modules(self, tenant_id: str) -> list[CodeModuleRecord]:
        async with self.pool.acquire() as connection:
            rows = await connection.fetch(
                """
                SELECT module_id, tenant_id, file_id, module_name, metadata
                FROM rag_code_modules
                WHERE tenant_id = $1
                ORDER BY module_name
                """,
                tenant_id,
            )
        return [_module_from_row(row) for row in rows]

    async def list_files(self, tenant_id: str) -> list[CodeFileRecord]:
        async with self.pool.acquire() as connection:
            rows = await connection.fetch(
                """
                SELECT file_id, tenant_id, repository_id, relative_path, language,
                       parse_status, content_hash, size_bytes, metadata
                FROM rag_code_files
                WHERE tenant_id = $1
                ORDER BY relative_path
                """,
                tenant_id,
            )
        return [_file_from_row(row) for row in rows]

    async def list_symbols(self, tenant_id: str) -> list[CodeSymbolRecord]:
        async with self.pool.acquire() as connection:
            rows = await connection.fetch(
                """
                SELECT symbol_id, tenant_id, file_id, module_id, symbol_name,
                       qualified_name, symbol_kind, metadata
                FROM rag_code_symbols
                WHERE tenant_id = $1
                ORDER BY qualified_name
                """,
                tenant_id,
            )
        return [_symbol_from_row(row) for row in rows]

    async def list_edges(self, tenant_id: str) -> list[CodeEdgeRecord]:
        async with self.pool.acquire() as connection:
            rows = await connection.fetch(
                """
                SELECT edge_id, tenant_id, repository_id, relation_type, source_node_type,
                       source_node_id, target_node_type, target_node_id, confidence, metadata
                FROM rag_code_edges
                WHERE tenant_id = $1
                ORDER BY relation_type, edge_id
                """,
                tenant_id,
            )
        return [_edge_from_row(row) for row in rows]


def build_code_graph_records(
    *,
    tenant_id: str,
    chunking_results: list[CodeAstChunkingResult],
    file_contents: dict[str, str | bytes],
    provenance_evidence_ids: dict[str, tuple[str, ...]] | None = None,
) -> CodeGraphRecords:
    """Build namespaced code graph records from parsed chunking results.

    Args:
        tenant_id: Tenant scope for every node and edge.
        chunking_results: Task 56 parser outputs. Only parsed files produce module
            and symbol records.
        file_contents: Repo-relative source text keyed by chunking result path.
        provenance_evidence_ids: Optional evidence IDs keyed by relative path.

    Returns:
        Deterministic file, module, symbol, and edge records.
    """
    parsed_results = [result for result in chunking_results if result.parse_status == "parsed"]
    files: list[CodeFileRecord] = []
    modules: list[CodeModuleRecord] = []
    symbols: list[CodeSymbolRecord] = []

    module_by_name: dict[str, CodeModuleRecord] = {}
    file_by_path: dict[str, CodeFileRecord] = {}
    module_chunk_by_path: dict[str, CodeChunk] = {}

    for result in sorted(parsed_results, key=lambda item: _normalize_relative_path(item.path)):
        module_chunk = _module_chunk(result)
        if module_chunk is None or result.sha256 is None or result.language is None:
            continue
        relative_path = _normalize_relative_path(result.path)
        source_text = _decode_file_content(file_contents[relative_path])
        evidence_ids = _evidence_ids(
            provenance_evidence_ids, result.source_root_id, relative_path, result.sha256
        )
        span = module_chunk.span.to_public_dict()
        file_record = CodeFileRecord(
            file_id=_node_id(tenant_id, result.source_root_id, relative_path, None, None),
            tenant_id=tenant_id,
            source_root_id=result.source_root_id,
            relative_path=relative_path,
            language=result.language,
            parse_status=result.parse_status,
            file_checksum=result.sha256,
            size_bytes=len(source_text.encode("utf-8")),
            source_span=span,
            content_hash=_content_hash(source_text),
            parser_id=CODE_GRAPH_PARSER_ID,
            parser_version=CODE_GRAPH_PARSER_VERSION,
            parser_status=result.parse_status,
            confidence=CODE_GRAPH_CONFIDENCE,
            source=CODE_GRAPH_SOURCE,
            provenance_evidence_ids=evidence_ids,
            metadata={"node_type": "code_file"},
        )
        module_path = module_chunk.qualified_name or module_chunk.module_name
        if module_path is None:
            continue
        module_record = CodeModuleRecord(
            module_id=_node_id(tenant_id, result.source_root_id, relative_path, module_path, None),
            tenant_id=tenant_id,
            file_id=file_record.file_id,
            source_root_id=result.source_root_id,
            relative_path=relative_path,
            module_path=module_path,
            file_checksum=result.sha256,
            source_span=span,
            content_hash=_content_hash(module_chunk.text),
            parser_id=CODE_GRAPH_PARSER_ID,
            parser_version=CODE_GRAPH_PARSER_VERSION,
            parser_status=result.parse_status,
            confidence=CODE_GRAPH_CONFIDENCE,
            source=CODE_GRAPH_SOURCE,
            provenance_evidence_ids=evidence_ids,
            metadata={"node_type": "code_module"},
        )
        files.append(file_record)
        modules.append(module_record)
        file_by_path[relative_path] = file_record
        module_by_name[module_path] = module_record
        module_chunk_by_path[relative_path] = module_chunk

        for symbol_chunk in sorted(result.symbols, key=lambda item: item.qualified_name or ""):
            if symbol_chunk.qualified_name is None or symbol_chunk.symbol_name is None:
                continue
            symbol_record = CodeSymbolRecord(
                symbol_id=_node_id(
                    tenant_id,
                    result.source_root_id,
                    relative_path,
                    module_path,
                    symbol_chunk.qualified_name,
                ),
                tenant_id=tenant_id,
                file_id=file_record.file_id,
                module_id=module_record.module_id,
                source_root_id=result.source_root_id,
                relative_path=relative_path,
                module_path=module_path,
                symbol_path=symbol_chunk.qualified_name,
                symbol_name=symbol_chunk.symbol_name,
                symbol_kind=symbol_chunk.symbol_type or "symbol",
                file_checksum=result.sha256,
                source_span=symbol_chunk.span.to_public_dict(),
                content_hash=_content_hash(symbol_chunk.text),
                parser_id=CODE_GRAPH_PARSER_ID,
                parser_version=CODE_GRAPH_PARSER_VERSION,
                parser_status=result.parse_status,
                confidence=CODE_GRAPH_CONFIDENCE,
                source=CODE_GRAPH_SOURCE,
                provenance_evidence_ids=evidence_ids,
                metadata={"node_type": "code_symbol"},
            )
            symbols.append(symbol_record)

    edges = _build_edges(
        files, modules, symbols, module_by_name, file_by_path, module_chunk_by_path, file_contents
    )
    modules = _attach_unresolved_imports(
        modules, module_by_name, module_chunk_by_path, file_by_path, file_contents
    )
    return CodeGraphRecords(tuple(files), tuple(modules), tuple(symbols), tuple(edges))


def _build_edges(
    files: list[CodeFileRecord],
    modules: list[CodeModuleRecord],
    symbols: list[CodeSymbolRecord],
    module_by_name: dict[str, CodeModuleRecord],
    file_by_path: dict[str, CodeFileRecord],
    module_chunk_by_path: dict[str, CodeChunk],
    file_contents: dict[str, str | bytes],
) -> list[CodeEdgeRecord]:
    edges: list[CodeEdgeRecord] = []
    file_by_id = {record.file_id: record for record in files}
    module_by_id = {record.module_id: record for record in modules}

    for module in modules:
        file_record = file_by_id[module.file_id]
        edges.append(
            _edge(
                relation_type="defines",
                source_node_type="code_file",
                source_node_id=file_record.file_id,
                target_node_type="code_module",
                target_node_id=module.module_id,
                basis=module,
                metadata={"target_status": "resolved", "target_module": module.module_path},
            )
        )

    for symbol in symbols:
        module = module_by_id[symbol.module_id]
        edges.append(
            _edge(
                relation_type="defines",
                source_node_type="code_module",
                source_node_id=module.module_id,
                target_node_type="code_symbol",
                target_node_id=symbol.symbol_id,
                basis=symbol,
                metadata={"target_status": "resolved", "target_symbol": symbol.symbol_path},
            )
        )

    for module in modules:
        source_text = _decode_file_content(file_contents[module.relative_path])
        source_module_chunk = module_chunk_by_path[module.relative_path]
        imports = _code_imports(
            source_text, module.module_path, file_by_path[module.relative_path].language
        )
        for import_record in imports:
            target = _resolve_internal_module(import_record, module_by_name)
            if target is None or target.module_id == module.module_id:
                continue
            target_file = file_by_path[target.relative_path]
            edge_basis = _edge_basis_for_import(module, source_module_chunk.span, import_record)
            common_metadata: dict[str, object] = {
                "import_name": import_record.import_name,
                "target_status": "resolved",
                "target_module": target.module_path,
                "import_style": import_record.import_style,
            }
            edges.append(
                _edge(
                    relation_type="imports",
                    source_node_type="code_module",
                    source_node_id=module.module_id,
                    target_node_type="code_module",
                    target_node_id=target.module_id,
                    basis=edge_basis,
                    metadata=common_metadata,
                )
            )
            edges.append(
                _edge(
                    relation_type="depends_on",
                    source_node_type="code_module",
                    source_node_id=module.module_id,
                    target_node_type="code_module",
                    target_node_id=target.module_id,
                    basis=edge_basis,
                    metadata={**common_metadata, "target_file_id": target_file.file_id},
                )
            )

    deduped: dict[str, CodeEdgeRecord] = {}
    for edge in edges:
        deduped[edge.edge_id] = edge
    return sorted(deduped.values(), key=lambda item: item.edge_id)


@dataclass(frozen=True)
class _ImportRecord:
    import_name: str
    candidates: tuple[str, ...]
    import_style: str
    span: dict[str, int]


def _python_imports(source_text: str, current_module: str) -> list[_ImportRecord]:
    module = ast.parse(source_text)
    line_index = _ImportLineIndex(source_text)
    imports: list[_ImportRecord] = []
    for node in ast.walk(module):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(
                    _ImportRecord(
                        import_name=alias.name,
                        candidates=(alias.name,),
                        import_style="import",
                        span=line_index.node_span(node),
                    )
                )
        elif isinstance(node, ast.ImportFrom):
            base = _import_from_base(current_module, node.module, node.level)
            for alias in node.names:
                candidates: tuple[str, ...]
                if alias.name == "*":
                    candidates = (base,) if base else ()
                    import_name = f"{base}.*" if base else "*"
                else:
                    candidate = f"{base}.{alias.name}" if base else alias.name
                    candidates = (candidate, base) if base else (candidate,)
                    import_name = candidate
                imports.append(
                    _ImportRecord(
                        import_name=import_name,
                        candidates=tuple(candidate for candidate in candidates if candidate),
                        import_style="from_import",
                        span=line_index.node_span(node),
                    )
                )
    return imports


def _code_imports(source_text: str, current_module: str, language: str) -> list[_ImportRecord]:
    if language == "python":
        return _python_imports(source_text, current_module)
    if language in {"typescript", "javascript"}:
        return _javascript_like_imports(source_text, current_module)
    return []


def _javascript_like_imports(source_text: str, current_module: str) -> list[_ImportRecord]:
    imports: list[_ImportRecord] = []
    for match in re.finditer(
        r"(?m)^\s*import\s+(?:[^'\"]+\s+from\s+)?['\"](?P<module>[^'\"]+)['\"]",
        source_text,
    ):
        module_name = match.group("module")
        imports.append(
            _ImportRecord(
                import_name=module_name,
                candidates=_javascript_import_candidates(current_module, module_name),
                import_style="import",
                span=_span_from_offsets(source_text, match.start(), match.end()),
            )
        )
    for match in re.finditer(r"(?m)require\(\s*['\"](?P<module>[^'\"]+)['\"]\s*\)", source_text):
        module_name = match.group("module")
        imports.append(
            _ImportRecord(
                import_name=module_name,
                candidates=_javascript_import_candidates(current_module, module_name),
                import_style="require",
                span=_span_from_offsets(source_text, match.start(), match.end()),
            )
        )
    return imports


def _javascript_import_candidates(current_module: str, imported_module: str) -> tuple[str, ...]:
    normalized = imported_module.replace("\\", "/").removesuffix(".js").removesuffix(".jsx")
    normalized = normalized.removesuffix(".ts").removesuffix(".tsx")
    if normalized.startswith("."):
        current_parts = current_module.split(".")[:-1]
        for part in normalized.split("/"):
            if part in {"", "."}:
                continue
            if part == "..":
                if current_parts:
                    current_parts.pop()
            else:
                current_parts.append(part)
        candidates = [".".join(current_parts)]
    else:
        candidates = [normalized.replace("/", ".")]
    if candidates[0].endswith(".index"):
        candidates.append(candidates[0].removesuffix(".index"))
    return tuple(candidate for candidate in candidates if candidate)


def _attach_unresolved_imports(
    modules: list[CodeModuleRecord],
    module_by_name: dict[str, CodeModuleRecord],
    module_chunk_by_path: dict[str, CodeChunk],
    file_by_path: dict[str, CodeFileRecord],
    file_contents: dict[str, str | bytes],
) -> list[CodeModuleRecord]:
    internal_roots = {name.split(".", maxsplit=1)[0] for name in module_by_name}
    enriched: list[CodeModuleRecord] = []
    for module in modules:
        source_text = _decode_file_content(file_contents[module.relative_path])
        module_chunk = module_chunk_by_path[module.relative_path]
        unresolved: list[dict[str, object]] = []
        for import_record in _code_imports(
            source_text, module.module_path, file_by_path[module.relative_path].language
        ):
            if _resolve_internal_module(import_record, module_by_name) is not None:
                continue
            root_name = import_record.import_name.split(".", maxsplit=1)[0]
            target_status = "unresolved_internal" if root_name in internal_roots else "external"
            unresolved.append(
                {
                    "import_name": import_record.import_name,
                    "target_status": target_status,
                    "import_style": import_record.import_style,
                    "source_span": import_record.span or module_chunk.span.to_public_dict(),
                }
            )
        enriched.append(replace(module, unresolved_imports=tuple(unresolved)))
    return enriched


@dataclass(frozen=True)
class _EdgeBasis:
    tenant_id: str
    source_root_id: str
    relative_path: str
    file_checksum: str
    source_span: dict[str, int]
    content_hash: str
    parser_id: str
    parser_version: str
    parser_status: str
    confidence: float
    source: str
    provenance_evidence_ids: tuple[str, ...]


def _edge_basis_for_import(
    module: CodeModuleRecord, module_span: CodeSpan, import_record: _ImportRecord
) -> _EdgeBasis:
    span = import_record.span or module_span.to_public_dict()
    return _EdgeBasis(
        tenant_id=module.tenant_id,
        source_root_id=module.source_root_id,
        relative_path=module.relative_path,
        file_checksum=module.file_checksum,
        source_span=span,
        content_hash=_content_hash(json.dumps({"import": import_record.import_name, "span": span})),
        parser_id=module.parser_id,
        parser_version=module.parser_version,
        parser_status=module.parser_status,
        confidence=module.confidence,
        source=module.source,
        provenance_evidence_ids=module.provenance_evidence_ids,
    )


def _edge(
    *,
    relation_type: str,
    source_node_type: str,
    source_node_id: str,
    target_node_type: str,
    target_node_id: str,
    basis: CodeModuleRecord | CodeSymbolRecord | _EdgeBasis,
    metadata: dict[str, object],
) -> CodeEdgeRecord:
    if relation_type not in CODE_GRAPH_RELATION_TYPES:
        raise ValueError(f"Unsupported code graph relation type: {relation_type}")
    stable = ":".join(
        [
            basis.tenant_id,
            basis.source_root_id,
            basis.relative_path,
            relation_type,
            source_node_type,
            source_node_id,
            target_node_type,
            target_node_id,
            basis.parser_version,
        ]
    )
    return CodeEdgeRecord(
        edge_id=_stable_hash(stable),
        tenant_id=basis.tenant_id,
        source_root_id=basis.source_root_id,
        relation_type=relation_type,
        source_node_type=source_node_type,
        source_node_id=source_node_id,
        target_node_type=target_node_type,
        target_node_id=target_node_id,
        relative_path=basis.relative_path,
        file_checksum=basis.file_checksum,
        source_span=basis.source_span,
        content_hash=basis.content_hash,
        parser_id=basis.parser_id,
        parser_version=basis.parser_version,
        parser_status=basis.parser_status,
        confidence=basis.confidence,
        source=basis.source,
        provenance_evidence_ids=basis.provenance_evidence_ids,
        metadata=metadata,
    )


def _resolve_internal_module(
    import_record: _ImportRecord, module_by_name: dict[str, CodeModuleRecord]
) -> CodeModuleRecord | None:
    for candidate in import_record.candidates:
        if candidate in module_by_name:
            return module_by_name[candidate]
    return None


def _import_from_base(current_module: str, imported_module: str | None, level: int) -> str:
    if level <= 0:
        return imported_module or ""
    parts = current_module.split(".")
    package_parts = parts[:-level]
    if imported_module:
        package_parts.extend(imported_module.split("."))
    return ".".join(package_parts)


def _module_chunk(result: CodeAstChunkingResult) -> CodeChunk | None:
    return next((chunk for chunk in result.chunks if chunk.chunk_type == "module_overview"), None)


def _node_id(
    tenant_id: str,
    source_root_id: str,
    relative_path: str,
    module_path: str | None,
    symbol_path: str | None,
) -> str:
    stable = ":".join(
        [
            tenant_id,
            source_root_id,
            _normalize_relative_path(relative_path),
            module_path or "",
            symbol_path or "",
            CODE_GRAPH_PARSER_VERSION,
        ]
    )
    return _stable_hash(stable)


def _normalize_relative_path(path: str) -> str:
    normalized = path.replace("\\", "/").strip()
    pure_path = PurePosixPath(normalized)
    if pure_path.is_absolute() or ".." in pure_path.parts or normalized in {"", "."}:
        raise ValueError("Code graph paths must be repo-relative POSIX paths")
    return pure_path.as_posix()


def _content_hash(value: str) -> str:
    return f"sha256:{hashlib.sha256(value.encode('utf-8')).hexdigest()}"


def _stable_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _decode_file_content(content: str | bytes) -> str:
    if isinstance(content, str):
        return content
    return content.decode("utf-8")


def _span_from_offsets(source_text: str, start: int, end: int) -> dict[str, int]:
    lines = source_text.splitlines(keepends=True)
    if not lines:
        lines = [""]
    char_starts: list[int] = []
    byte_starts: list[int] = []
    char_offset = 0
    byte_offset = 0
    for line in lines:
        char_starts.append(char_offset)
        byte_starts.append(byte_offset)
        char_offset += len(line)
        byte_offset += len(line.encode("utf-8"))

    def line_number(offset: int) -> int:
        bounded = min(max(offset, 0), len(source_text))
        selected = 1
        for index, line_start in enumerate(char_starts, start=1):
            if line_start > bounded:
                break
            selected = index
        return selected

    start_line = line_number(start)
    end_line = line_number(max(end - 1, start))
    start_column = len(source_text[char_starts[start_line - 1] : start].encode("utf-8"))
    end_column = len(source_text[char_starts[end_line - 1] : end].encode("utf-8"))
    return {
        "start_line": start_line,
        "end_line": end_line,
        "start_column": start_column,
        "end_column": end_column,
        "start_char": start,
        "end_char": end,
        "start_byte": byte_starts[start_line - 1] + start_column,
        "end_byte": byte_starts[end_line - 1] + end_column,
    }


def _evidence_ids(
    evidence_ids_by_path: dict[str, tuple[str, ...]] | None,
    source_root_id: str,
    relative_path: str,
    file_checksum: str,
) -> tuple[str, ...]:
    if evidence_ids_by_path and relative_path in evidence_ids_by_path:
        return evidence_ids_by_path[relative_path]
    evidence_seed = f"{source_root_id}:{relative_path}:{file_checksum}"
    return (f"code-evidence:{_stable_hash(evidence_seed)[:24]}",)


def _node_metadata(
    record: CodeFileRecord | CodeModuleRecord | CodeSymbolRecord,
) -> dict[str, object]:
    payload = dict(record.metadata)
    payload.update(
        {
            "tenant_id": record.tenant_id,
            "source_root_id": record.source_root_id,
            "relative_path": record.relative_path,
            "file_checksum": record.file_checksum,
            "parser_id": record.parser_id,
            "parser_version": record.parser_version,
            "parser_status": record.parser_status,
            "source_span": record.source_span,
            "content_hash": record.content_hash,
            "confidence": record.confidence,
            "source": record.source,
            "provenance_evidence_ids": list(record.provenance_evidence_ids),
        }
    )
    if isinstance(record, CodeModuleRecord | CodeSymbolRecord):
        payload["module_path"] = record.module_path
    if isinstance(record, CodeSymbolRecord):
        payload["symbol_path"] = record.symbol_path
    return payload


def _edge_metadata(record: CodeEdgeRecord) -> dict[str, object]:
    return {
        "tenant_id": record.tenant_id,
        "source_root_id": record.source_root_id,
        "relative_path": record.relative_path,
        "file_checksum": record.file_checksum,
        "parser_id": record.parser_id,
        "parser_version": record.parser_version,
        "parser_status": record.parser_status,
        "source_span": record.source_span,
        "content_hash": record.content_hash,
        "confidence": record.confidence,
        "source": record.source,
        "provenance_evidence_ids": list(record.provenance_evidence_ids),
        "relation_type": record.relation_type,
        "source_node_type": record.source_node_type,
        "target_node_type": record.target_node_type,
    }


def _json(value: dict[str, object]) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _module_from_row(row: Mapping[str, object]) -> CodeModuleRecord:
    metadata = _row_metadata(row)
    return CodeModuleRecord(
        module_id=str(row["module_id"]),
        tenant_id=str(row["tenant_id"]),
        file_id=str(row["file_id"]),
        source_root_id=str(metadata["source_root_id"]),
        relative_path=str(metadata["relative_path"]),
        module_path=str(row["module_name"]),
        file_checksum=str(metadata["file_checksum"]),
        source_span=_span_from_metadata(metadata),
        content_hash=str(metadata["content_hash"]),
        parser_id=str(metadata["parser_id"]),
        parser_version=str(metadata["parser_version"]),
        parser_status=str(metadata["parser_status"]),
        confidence=_float_from_metadata(metadata, "confidence"),
        source=str(metadata["source"]),
        provenance_evidence_ids=_string_tuple_from_metadata(metadata, "provenance_evidence_ids"),
        unresolved_imports=_dict_tuple_from_metadata(metadata, "unresolved_imports"),
        metadata=metadata,
    )


def _file_from_row(row: Mapping[str, object]) -> CodeFileRecord:
    metadata = _row_metadata(row)
    return CodeFileRecord(
        file_id=str(row["file_id"]),
        tenant_id=str(row["tenant_id"]),
        source_root_id=str(row["repository_id"]),
        relative_path=str(row["relative_path"]),
        language=str(row["language"]),
        parse_status=str(row["parse_status"]),
        file_checksum=str(metadata["file_checksum"]),
        size_bytes=_int_value(row["size_bytes"], "size_bytes"),
        source_span=_span_from_metadata(metadata),
        content_hash=str(row["content_hash"]),
        parser_id=str(metadata["parser_id"]),
        parser_version=str(metadata["parser_version"]),
        parser_status=str(metadata["parser_status"]),
        confidence=_float_from_metadata(metadata, "confidence"),
        source=str(metadata["source"]),
        provenance_evidence_ids=_string_tuple_from_metadata(metadata, "provenance_evidence_ids"),
        metadata=metadata,
    )


def _symbol_from_row(row: Mapping[str, object]) -> CodeSymbolRecord:
    metadata = _row_metadata(row)
    return CodeSymbolRecord(
        symbol_id=str(row["symbol_id"]),
        tenant_id=str(row["tenant_id"]),
        file_id=str(row["file_id"]),
        module_id=str(row["module_id"]),
        source_root_id=str(metadata["source_root_id"]),
        relative_path=str(metadata["relative_path"]),
        module_path=str(metadata["module_path"]),
        symbol_path=str(row["qualified_name"]),
        symbol_name=str(row["symbol_name"]),
        symbol_kind=str(row["symbol_kind"]),
        file_checksum=str(metadata["file_checksum"]),
        source_span=_span_from_metadata(metadata),
        content_hash=str(metadata["content_hash"]),
        parser_id=str(metadata["parser_id"]),
        parser_version=str(metadata["parser_version"]),
        parser_status=str(metadata["parser_status"]),
        confidence=_float_from_metadata(metadata, "confidence"),
        source=str(metadata["source"]),
        provenance_evidence_ids=_string_tuple_from_metadata(metadata, "provenance_evidence_ids"),
        metadata=metadata,
    )


def _edge_from_row(row: Mapping[str, object]) -> CodeEdgeRecord:
    metadata = _row_metadata(row)
    return CodeEdgeRecord(
        edge_id=str(row["edge_id"]),
        tenant_id=str(row["tenant_id"]),
        source_root_id=str(row["repository_id"]),
        relation_type=str(row["relation_type"]),
        source_node_type=str(row["source_node_type"]),
        source_node_id=str(row["source_node_id"]),
        target_node_type=str(row["target_node_type"]),
        target_node_id=str(row["target_node_id"]),
        relative_path=str(metadata["relative_path"]),
        file_checksum=str(metadata["file_checksum"]),
        source_span=_span_from_metadata(metadata),
        content_hash=str(metadata["content_hash"]),
        parser_id=str(metadata["parser_id"]),
        parser_version=str(metadata["parser_version"]),
        parser_status=str(metadata["parser_status"]),
        confidence=_float_value(row["confidence"], "confidence"),
        source=str(metadata["source"]),
        provenance_evidence_ids=_string_tuple_from_metadata(metadata, "provenance_evidence_ids"),
        metadata=metadata,
    )


def _row_metadata(row: Mapping[str, object]) -> dict[str, object]:
    value = row["metadata"]
    if isinstance(value, str):
        loaded = json.loads(value)
        if isinstance(loaded, dict):
            return cast(dict[str, object], loaded)
    if isinstance(value, Mapping):
        return {str(key): item for key, item in value.items()}
    raise TypeError("Code graph row metadata must be a mapping or JSON object string")


def _span_from_metadata(metadata: Mapping[str, object]) -> dict[str, int]:
    span = metadata["source_span"]
    if not isinstance(span, Mapping):
        raise TypeError("Code graph source_span metadata must be a mapping")
    return {str(key): _int_value(value, "source_span") for key, value in span.items()}


def _float_from_metadata(metadata: Mapping[str, object], key: str) -> float:
    value = metadata[key]
    return _float_value(value, key)


def _string_tuple_from_metadata(metadata: Mapping[str, object], key: str) -> tuple[str, ...]:
    value = metadata[key]
    if isinstance(value, list | tuple):
        return tuple(str(item) for item in value)
    raise TypeError(f"Code graph metadata value {key} must be a sequence")


def _dict_tuple_from_metadata(
    metadata: Mapping[str, object], key: str
) -> tuple[dict[str, object], ...]:
    value = metadata.get(key, [])
    if not isinstance(value, list | tuple):
        raise TypeError(f"Code graph metadata value {key} must be a sequence")
    records: list[dict[str, object]] = []
    for item in value:
        if isinstance(item, Mapping):
            records.append({str(key): value for key, value in item.items()})
    return tuple(records)


def _float_value(value: object, key: str) -> float:
    if isinstance(value, int | float | str):
        return float(value)
    raise TypeError(f"Code graph metadata value {key} must be numeric")


def _int_value(value: object, key: str) -> int:
    if isinstance(value, int | str):
        return int(value)
    raise TypeError(f"Code graph metadata value {key} must be an integer")


class _ImportLineIndex:
    def __init__(self, text: str) -> None:
        self.text: str = text
        self.lines: list[str] = text.splitlines(keepends=True)
        self.char_starts: list[int] = []
        char_offset = 0
        for line in self.lines:
            self.char_starts.append(char_offset)
            char_offset += len(line)
        if not self.lines:
            self.char_starts.append(0)

    def node_span(self, node: ast.AST) -> dict[str, int]:
        line_number = getattr(node, "lineno", None)
        end_line_number = getattr(node, "end_lineno", None)
        column = getattr(node, "col_offset", None)
        end_column = getattr(node, "end_col_offset", None)
        if not all(
            isinstance(value, int) for value in (line_number, end_line_number, column, end_column)
        ):
            return {
                "start_line": 1,
                "end_line": 1,
                "start_column": 0,
                "end_column": 0,
                "start_char": 0,
                "end_char": 0,
                "start_byte": 0,
                "end_byte": 0,
            }
        line_number = cast(int, line_number)
        end_line_number = cast(int, end_line_number)
        column = cast(int, column)
        end_column = cast(int, end_column)
        start_char = self._char_offset(line_number, column)
        end_char = self._char_offset(end_line_number, end_column)
        start_byte = sum(len(line.encode("utf-8")) for line in self.lines[: line_number - 1])
        end_byte = sum(len(line.encode("utf-8")) for line in self.lines[: end_line_number - 1])
        return {
            "start_line": line_number,
            "end_line": end_line_number,
            "start_column": column,
            "end_column": end_column,
            "start_char": start_char,
            "end_char": end_char,
            "start_byte": start_byte + column,
            "end_byte": end_byte + end_column,
        }

    def _char_offset(self, line_number: int, byte_column: int) -> int:
        line = self.lines[line_number - 1]
        prefix = line.encode("utf-8")[:byte_column].decode("utf-8")
        return self.char_starts[line_number - 1] + len(prefix)

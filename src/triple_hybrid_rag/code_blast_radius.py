# pyright: reportMissingTypeStubs=false, reportAny=false, reportExplicitAny=false, reportUnknownArgumentType=false, reportUnknownVariableType=false

"""Deterministic static blast-radius reports over Task 57 code graph records."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Literal, Protocol, cast

from triple_hybrid_rag.code_graph import (
    CodeEdgeRecord,
    CodeFileRecord,
    CodeGraphStore,
    CodeModuleRecord,
    CodeSymbolRecord,
)
from triple_hybrid_rag.export.wiki_contract import canonical_json_bytes, normalize_markdown

BLAST_RADIUS_SCHEMA_VERSION = "code_blast_radius.v1"
BLAST_RADIUS_EVIDENCE_POLICY = "static_code_graph_only_no_runtime_impact_claims"

BlastRadiusTargetKind = Literal["file", "module", "symbol"]

type JsonValue = object


@dataclass(frozen=True)
class CodeGraphSnapshot:
    """Read-only code graph records used to generate one report."""

    tenant_id: str
    files: tuple[CodeFileRecord, ...] = ()
    modules: tuple[CodeModuleRecord, ...] = ()
    symbols: tuple[CodeSymbolRecord, ...] = ()
    edges: tuple[CodeEdgeRecord, ...] = ()


@dataclass(frozen=True)
class CodeBlastRadiusTarget:
    """Report target selected by repo-relative path, module path, or symbol path."""

    kind: BlastRadiusTargetKind
    value: str
    source_root_id: str | None = None


@dataclass(frozen=True)
class CodeBlastRadiusReport:
    """Stable blast-radius report with JSON and Markdown renderers."""

    payload: Mapping[str, JsonValue]

    @property
    def report_hash(self) -> str:
        """Return the deterministic report hash."""

        return str(self.payload["report_hash"])

    def to_dict(self) -> dict[str, JsonValue]:
        """Return a copy of the canonical payload."""

        return {str(key): value for key, value in self.payload.items()}

    def to_json(self) -> str:
        """Render deterministic pretty JSON with one trailing newline."""

        return json.dumps(self.payload, sort_keys=True, indent=2, ensure_ascii=False) + "\n"

    def to_markdown(self) -> str:
        """Render deterministic Markdown without speculative runtime claims."""

        target = cast(Mapping[str, JsonValue], self.payload["target"])
        impacted_files = cast(Sequence[Mapping[str, JsonValue]], self.payload["impacted_files"])
        impacted_symbols = cast(Sequence[Mapping[str, JsonValue]], self.payload["impacted_symbols"])
        upstream = cast(Sequence[Mapping[str, JsonValue]], self.payload["upstream_dependencies"])
        downstream = cast(
            Sequence[Mapping[str, JsonValue]], self.payload["downstream_dependencies"]
        )
        limitations = cast(Sequence[str], self.payload["limitations"])
        lines = [
            "# Code Blast Radius Report",
            "",
            f"Schema Version: `{self.payload['schema_version']}`",
            f"Report Hash: `{self.payload['report_hash']}`",
            f"Evidence Policy: `{self.payload['evidence_policy']}`",
            f"Target: `{target['kind']}:{target['value']}`",
            "",
            "## Impacted Files",
            *_markdown_records(
                impacted_files, ("relative_path", "impact_direction", "parser_status")
            ),
            "",
            "## Impacted Symbols",
            *_markdown_records(impacted_symbols, ("symbol_path", "symbol_kind", "relative_path")),
            "",
            "## Upstream Static Dependencies",
            *_markdown_records(upstream, ("source", "relation_type", "target")),
            "",
            "## Downstream Static Dependencies",
            *_markdown_records(downstream, ("source", "relation_type", "target")),
            "",
            "## Limitations",
            *(f"- {item}" for item in limitations),
        ]
        return normalize_markdown("\n".join(lines))


class CodeBlastRadiusSnapshotRepository(Protocol):
    """Read-only seam for loading code graph snapshots."""

    async def load_snapshot(self, tenant_id: str) -> CodeGraphSnapshot:
        """Load tenant-scoped code graph records without mutation."""
        ...


class CodeGraphStoreSnapshotRepository:
    """Snapshot repository backed by the Task 57 code graph store seam."""

    def __init__(self, store: CodeGraphStore) -> None:
        self.store: CodeGraphStore = store

    async def load_snapshot(self, tenant_id: str) -> CodeGraphSnapshot:
        """Load code graph records through stable store list methods."""

        return CodeGraphSnapshot(
            tenant_id=tenant_id,
            files=tuple(await self.store.list_files(tenant_id)),
            modules=tuple(await self.store.list_modules(tenant_id)),
            symbols=tuple(await self.store.list_symbols(tenant_id)),
            edges=tuple(await self.store.list_edges(tenant_id)),
        )


class CodeBlastRadiusService:
    """Build deterministic static blast-radius reports from code graph records."""

    def __init__(self, repository: CodeBlastRadiusSnapshotRepository) -> None:
        self.repository: CodeBlastRadiusSnapshotRepository = repository

    async def report(
        self, *, tenant_id: str, target: CodeBlastRadiusTarget
    ) -> CodeBlastRadiusReport:
        """Generate a report for one file, module, or symbol target."""

        snapshot = await self.repository.load_snapshot(tenant_id)
        builder = _ReportBuilder(snapshot, target)
        return builder.build()


@dataclass
class _ReportBuilder:
    snapshot: CodeGraphSnapshot
    target: CodeBlastRadiusTarget
    files_by_id: dict[str, CodeFileRecord] = field(init=False)
    modules_by_id: dict[str, CodeModuleRecord] = field(init=False)
    symbols_by_id: dict[str, CodeSymbolRecord] = field(init=False)
    node_to_file_id: dict[str, str] = field(init=False)
    outgoing: dict[str, list[CodeEdgeRecord]] = field(init=False)
    incoming: dict[str, list[CodeEdgeRecord]] = field(init=False)

    def __post_init__(self) -> None:
        self.files_by_id = {record.file_id: record for record in self.snapshot.files}
        self.modules_by_id = {record.module_id: record for record in self.snapshot.modules}
        self.symbols_by_id = {record.symbol_id: record for record in self.snapshot.symbols}
        self.node_to_file_id = {
            **{record.file_id: record.file_id for record in self.snapshot.files},
            **{record.module_id: record.file_id for record in self.snapshot.modules},
            **{record.symbol_id: record.file_id for record in self.snapshot.symbols},
        }
        self.outgoing = defaultdict(list)
        self.incoming = defaultdict(list)
        for edge in sorted(self.snapshot.edges, key=_edge_sort_key):
            self.outgoing[edge.source_node_id].append(edge)
            self.incoming[edge.target_node_id].append(edge)

    def build(self) -> CodeBlastRadiusReport:
        target_nodes = self._target_nodes()
        reachable_upstream = self._walk(target_nodes, direction="upstream")
        reachable_downstream = self._walk(target_nodes, direction="downstream")
        impacted_node_ids = set(target_nodes) | reachable_upstream | reachable_downstream
        impacted_file_ids = {
            file_id
            for node_id in impacted_node_ids
            if (file_id := self.node_to_file_id.get(node_id))
        }
        payload_without_hash: dict[str, JsonValue] = {
            "schema_version": BLAST_RADIUS_SCHEMA_VERSION,
            "tenant_id": self.snapshot.tenant_id,
            "source_root_id": self.target.source_root_id,
            "target": self._target_payload(target_nodes),
            "evidence_policy": BLAST_RADIUS_EVIDENCE_POLICY,
            "impacted_files": self._impacted_files(impacted_file_ids, target_nodes),
            "impacted_symbols": self._impacted_symbols(impacted_file_ids, target_nodes),
            "local_imports": self._edge_payloads(target_nodes, direction="downstream"),
            "local_dependents": self._edge_payloads(target_nodes, direction="upstream"),
            "upstream_dependencies": self._edge_payloads_for_nodes(
                reachable_upstream, target_nodes
            ),
            "downstream_dependencies": self._edge_payloads_for_nodes(
                target_nodes, reachable_downstream
            ),
            "unresolved_external_imports": self._unresolved_imports(impacted_file_ids),
            "parser_coverage": self._parser_coverage(),
            "skipped_degraded_files": self._skipped_degraded_files(),
            "limitations": self._limitations(target_nodes),
        }
        report_hash = _hash_payload(payload_without_hash)
        return CodeBlastRadiusReport({**payload_without_hash, "report_hash": report_hash})

    def _target_nodes(self) -> set[str]:
        value = _safe_target_value(self.target)
        if self.target.kind == "file":
            file_records = [
                record
                for record in self.snapshot.files
                if record.relative_path == value
                and _source_root_matches(record, self.target.source_root_id)
            ]
            file_ids = {record.file_id for record in file_records}
            return (
                file_ids
                | {
                    record.module_id
                    for record in self.snapshot.modules
                    if record.file_id in file_ids
                }
                | {
                    record.symbol_id
                    for record in self.snapshot.symbols
                    if record.file_id in file_ids
                }
            )
        if self.target.kind == "module":
            modules = [
                record
                for record in self.snapshot.modules
                if record.module_path == value
                and _source_root_matches(record, self.target.source_root_id)
            ]
            module_ids = {record.module_id for record in modules}
            file_ids = {record.file_id for record in modules}
            return (
                module_ids
                | file_ids
                | {
                    record.symbol_id
                    for record in self.snapshot.symbols
                    if record.module_id in module_ids
                }
            )
        symbols = [
            record
            for record in self.snapshot.symbols
            if record.symbol_path == value
            and _source_root_matches(record, self.target.source_root_id)
        ]
        module_ids = {record.module_id for record in symbols}
        file_ids = {record.file_id for record in symbols}
        return {record.symbol_id for record in symbols} | module_ids | file_ids

    def _walk(
        self, start_nodes: set[str], *, direction: Literal["upstream", "downstream"]
    ) -> set[str]:
        seen: set[str] = set()
        queue: deque[str] = deque(sorted(start_nodes))
        while queue:
            node_id = queue.popleft()
            edges = self.incoming[node_id] if direction == "upstream" else self.outgoing[node_id]
            for edge in sorted(edges, key=_edge_sort_key):
                next_id = edge.source_node_id if direction == "upstream" else edge.target_node_id
                if next_id not in seen and next_id not in start_nodes:
                    seen.add(next_id)
                    queue.append(next_id)
        return seen

    def _target_payload(self, target_nodes: set[str]) -> dict[str, JsonValue]:
        return {
            "kind": self.target.kind,
            "value": _safe_target_value(self.target),
            "matched": bool(target_nodes),
            "node_ids": sorted(target_nodes),
        }

    def _impacted_files(
        self, file_ids: set[str], target_nodes: set[str]
    ) -> list[dict[str, JsonValue]]:
        target_file_ids = {
            file_id for node_id in target_nodes if (file_id := self.node_to_file_id.get(node_id))
        }
        records = [self.files_by_id[file_id] for file_id in file_ids if file_id in self.files_by_id]
        items: list[dict[str, JsonValue]] = []
        for record in sorted(records, key=lambda item: (item.relative_path, item.file_id)):
            items.append(
                {
                    "file_id": record.file_id,
                    "relative_path": record.relative_path,
                    "source_root_id": record.source_root_id,
                    "language": record.language,
                    "parser_status": record.parser_status,
                    "impact_direction": "target"
                    if record.file_id in target_file_ids
                    else "dependent",
                    "source_span": _sorted_mapping(record.source_span),
                    "source": record.source,
                    "confidence": record.confidence,
                }
            )
        return items

    def _impacted_symbols(
        self, file_ids: set[str], target_nodes: set[str]
    ) -> list[dict[str, JsonValue]]:
        records = [record for record in self.snapshot.symbols if record.file_id in file_ids]
        items: list[dict[str, JsonValue]] = []
        for record in sorted(records, key=lambda item: (item.symbol_path, item.symbol_id)):
            items.append(
                {
                    "symbol_id": record.symbol_id,
                    "symbol_path": record.symbol_path,
                    "symbol_name": record.symbol_name,
                    "symbol_kind": record.symbol_kind,
                    "relative_path": record.relative_path,
                    "parser_status": record.parser_status,
                    "impact_direction": "target"
                    if record.symbol_id in target_nodes
                    else "same_file_or_dependent",
                    "source_span": _sorted_mapping(record.source_span),
                    "source": record.source,
                    "confidence": record.confidence,
                }
            )
        return items

    def _edge_payloads(
        self, nodes: set[str], *, direction: Literal["upstream", "downstream"]
    ) -> list[dict[str, JsonValue]]:
        edges: list[CodeEdgeRecord] = []
        for node_id in nodes:
            edges.extend(
                self.incoming[node_id] if direction == "upstream" else self.outgoing[node_id]
            )
        return [_edge_payload(edge, self) for edge in _dedupe_edges(edges)]

    def _edge_payloads_for_nodes(
        self, source_nodes: set[str], target_nodes: set[str]
    ) -> list[dict[str, JsonValue]]:
        edges = [
            edge
            for edge in self.snapshot.edges
            if edge.source_node_id in source_nodes or edge.target_node_id in target_nodes
        ]
        return [_edge_payload(edge, self) for edge in _dedupe_edges(edges)]

    def _unresolved_imports(self, file_ids: set[str]) -> list[dict[str, JsonValue]]:
        imports: list[dict[str, JsonValue]] = []
        for module in sorted(
            self.snapshot.modules, key=lambda item: (item.relative_path, item.module_path)
        ):
            if module.file_id not in file_ids:
                continue
            for item in module.unresolved_imports:
                imports.append(
                    {
                        "module_path": module.module_path,
                        "relative_path": module.relative_path,
                        "import_name": str(item.get("import_name", "")),
                        "target_status": str(item.get("target_status", "unresolved")),
                        "import_style": str(item.get("import_style", "unknown")),
                        "source_span": _json_mapping(item.get("source_span", {})),
                    }
                )
        return sorted(
            imports, key=lambda item: (str(item["relative_path"]), str(item["import_name"]))
        )

    def _parser_coverage(self) -> dict[str, JsonValue]:
        by_status: dict[str, int] = defaultdict(int)
        by_language: dict[str, int] = defaultdict(int)
        for record in self.snapshot.files:
            by_status[record.parser_status] += 1
            by_language[record.language] += 1
        return {
            "total_files": len(self.snapshot.files),
            "by_parser_status": dict(sorted(by_status.items())),
            "by_language": dict(sorted(by_language.items())),
            "parsed_files": by_status.get("parsed", 0),
            "degraded_or_skipped_files": sum(
                count for status, count in by_status.items() if status != "parsed"
            ),
        }

    def _skipped_degraded_files(self) -> list[dict[str, JsonValue]]:
        records = [record for record in self.snapshot.files if record.parser_status != "parsed"]
        return [
            {
                "file_id": record.file_id,
                "relative_path": record.relative_path,
                "language": record.language,
                "parser_status": record.parser_status,
                "limitation": "no symbol-level impact is inferred for degraded or skipped files",
            }
            for record in sorted(records, key=lambda item: (item.relative_path, item.file_id))
        ]

    def _limitations(self, target_nodes: set[str]) -> list[str]:
        limitations = [
            "Report is limited to static code graph records; it does not claim runtime behavior or call impact.",
            "Only resolved local code graph edges are used for impacted files and symbols.",
        ]
        unresolved = self._unresolved_imports({record.file_id for record in self.snapshot.files})
        if unresolved:
            limitations.append(
                "Unresolved or external imports are listed as limitations, not fake nodes."
            )
        if self._skipped_degraded_files():
            limitations.append(
                "Skipped or degraded files may hide static dependencies and symbol impacts."
            )
        if not target_nodes:
            limitations.append("Target did not match any code graph node in the tenant snapshot.")
        return sorted(limitations)


def _edge_payload(edge: CodeEdgeRecord, builder: _ReportBuilder) -> dict[str, JsonValue]:
    return {
        "edge_id": edge.edge_id,
        "relation_type": edge.relation_type,
        "source": _node_label(edge.source_node_id, builder),
        "source_node_type": edge.source_node_type,
        "target": _node_label(edge.target_node_id, builder),
        "target_node_type": edge.target_node_type,
        "relative_path": edge.relative_path,
        "target_status": str(edge.metadata.get("target_status", "resolved")),
        "source_span": _sorted_mapping(edge.source_span),
        "confidence": edge.confidence,
        "source_evidence": edge.source,
        "provenance_evidence_ids": sorted(edge.provenance_evidence_ids),
    }


def _node_label(node_id: str, builder: _ReportBuilder) -> str:
    if node_id in builder.symbols_by_id:
        return builder.symbols_by_id[node_id].symbol_path
    if node_id in builder.modules_by_id:
        return builder.modules_by_id[node_id].module_path
    if node_id in builder.files_by_id:
        return builder.files_by_id[node_id].relative_path
    return node_id


def _edge_sort_key(edge: CodeEdgeRecord) -> tuple[str, str, str, str, str]:
    return (
        edge.relation_type,
        edge.source_node_type,
        edge.source_node_id,
        edge.target_node_type,
        edge.target_node_id,
    )


def _dedupe_edges(edges: Sequence[CodeEdgeRecord]) -> list[CodeEdgeRecord]:
    by_id = {edge.edge_id: edge for edge in edges}
    return sorted(by_id.values(), key=_edge_sort_key)


def _safe_target_value(target: CodeBlastRadiusTarget) -> str:
    value = target.value.strip()
    if target.kind == "file":
        path = PurePosixPath(value.replace("\\", "/"))
        if path.is_absolute() or ".." in path.parts or value in {"", "."}:
            raise ValueError("Blast-radius file targets must be repo-relative POSIX paths")
        return path.as_posix()
    if value.startswith("/") or ".." in value.split(".") or value == "":
        raise ValueError("Blast-radius module and symbol targets must be graph-qualified names")
    return value


def _source_root_matches(
    record: CodeFileRecord | CodeModuleRecord | CodeSymbolRecord, source_root_id: str | None
) -> bool:
    return source_root_id is None or record.source_root_id == source_root_id


def _sorted_mapping(value: Mapping[str, int]) -> dict[str, JsonValue]:
    return {str(key): value[key] for key in sorted(value)}


def _json_mapping(value: object) -> dict[str, JsonValue]:
    if not isinstance(value, Mapping):
        return {}
    return {str(key): _json_value(item) for key, item in sorted(value.items())}


def _json_value(value: object) -> JsonValue:
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in sorted(value.items())}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_json_value(item) for item in value]
    return str(value)


def _hash_payload(payload: Mapping[str, JsonValue]) -> str:
    return f"sha256:{hashlib.sha256(canonical_json_bytes(payload)).hexdigest()}"


def _markdown_records(records: Sequence[Mapping[str, JsonValue]], keys: Sequence[str]) -> list[str]:
    if not records:
        return ["- None"]
    lines: list[str] = []
    for record in records:
        parts = [f"{key}={record.get(key)}" for key in keys if key in record]
        lines.append(f"- {'; '.join(parts)}")
    return lines

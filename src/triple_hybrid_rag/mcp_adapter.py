"""Read-only MCP adapter tools over canonical Triple-Hybrid RAG seams."""

from __future__ import annotations

import asyncio
import base64
import importlib
import inspect
import json
import logging
import posixpath
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, Protocol, cast
from uuid import UUID

if TYPE_CHECKING:
    from triple_hybrid_rag.retrieval.service import RetrievalServiceRequest

import asyncpg

from triple_hybrid_rag.config import RAGConfig, get_settings
from triple_hybrid_rag.graph.backends import GraphEdge, SQLGraphStoreAdapter
from triple_hybrid_rag.image_artifacts import ImageArtifact, preview_image_bytes
from triple_hybrid_rag.policy import (
    SubjectContext,
    TenantPolicyContext,
    TenantPolicyError,
    TenantPolicyService,
)
from triple_hybrid_rag.tenant import TenantScopedPool
from triple_hybrid_rag.types import RetrievalResult, SearchResult

logger = logging.getLogger(__name__)
_mcp_contract = importlib.import_module("triple_hybrid_rag.mcp_contract")
APPROVED_MCP_TOOL_NAMES = cast(tuple[str, ...], _mcp_contract.APPROVED_MCP_TOOL_NAMES)


class RetrievalServiceProtocol(Protocol):
    """Small retrieval seam used by the MCP adapter."""

    async def retrieve(self, request: RetrievalServiceRequest) -> RetrievalResult: ...

    async def close(self) -> None: ...


class MCPContractCapsProtocol(Protocol):
    max_top_k: int
    max_chunk_bytes: int
    max_image_bytes: int
    max_multi_get_count: int
    max_graph_depth: int
    max_graph_nodes: int
    max_graph_edges: int
    timeout_ms: int
    max_response_bytes: int

    def as_dict(self) -> dict[str, int]: ...


JsonDict = dict[str, Any]
ToolArgs = Mapping[str, Any]
ChunkReader = Callable[..., Awaitable[Mapping[str, Any] | None]]
GraphReader = Callable[[str, str, int, int, int], Awaitable[Mapping[str, Any] | Sequence[Any]]]
ProvenanceReader = Callable[[str, ToolArgs], Awaitable[Mapping[str, Any]]]
EvalReader = Callable[[str, str | None], Awaitable[Mapping[str, Any]]]
IngestionReader = Callable[[str, str | None, str | None], Awaitable[Mapping[str, Any]]]
RetrievalServiceFactory = Callable[[], RetrievalServiceProtocol]


@dataclass(frozen=True)
class MCPSessionClaims:
    """Authoritative MCP transport/session claims for tenant-scoped reads."""

    subject_id: str = "mcp-session"
    allowed_tenant_ids: tuple[str, ...] = ("default",)
    roles: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


class MCPReadOnlyAdapter:
    """Execute the approved read-only MCP tools with policy, caps, and redaction."""

    def __init__(
        self,
        *,
        config: RAGConfig | None = None,
        pool: asyncpg.Pool | None = None,
        policy_service: TenantPolicyService | None = None,
        retrieval_service_factory: RetrievalServiceFactory | None = None,
        chunk_reader: ChunkReader | None = None,
        graph_reader: GraphReader | None = None,
        provenance_reader: ProvenanceReader | None = None,
        eval_reader: EvalReader | None = None,
        ingestion_reader: IngestionReader | None = None,
    ) -> None:
        self.config: RAGConfig = config or get_settings()
        self.pool: asyncpg.Pool | None = pool
        self.policy_service: TenantPolicyService = policy_service or TenantPolicyService(
            config=self.config
        )
        self._retrieval_service_factory: RetrievalServiceFactory | None = retrieval_service_factory
        self._chunk_reader: ChunkReader | None = chunk_reader
        self._graph_reader: GraphReader | None = graph_reader
        self._provenance_reader: ProvenanceReader | None = provenance_reader
        self._eval_reader: EvalReader | None = eval_reader
        self._ingestion_reader: IngestionReader | None = ingestion_reader
        self._caps: MCPContractCapsProtocol = _get_mcp_limits(self.config)

    # Simple name → thr_ name alias mapping
    _TOOL_ALIASES: dict[str, str] = {
        "query": "thr_query",
        "ingest": "thr_ingestion_status",
        "status": "thr_eval_gate_status",
        "config": "thr_schema_validate",
        "metrics": "thr_metrics",
        "graph": "thr_graph_neighbors",
        "export": "thr_export",
        "health": "thr_health",
    }

    async def call_tool(
        self, tool_name: str, arguments: ToolArgs, claims: MCPSessionClaims
    ) -> JsonDict:
        """Dispatch an approved read-only MCP tool by name or simple alias."""

        resolved = self._TOOL_ALIASES.get(tool_name, tool_name)
        if resolved not in APPROVED_MCP_TOOL_NAMES:
            return self._error("unknown_tool", f"Unknown MCP tool '{tool_name}'", status=404)
        method = getattr(self, resolved)
        return cast(JsonDict, await method(arguments, claims))

    async def thr_query(self, arguments: ToolArgs, claims: MCPSessionClaims) -> JsonDict:
        async def run() -> JsonDict:
            context = await self._tenant_context(
                arguments, claims, collection=_str_arg(arguments, "collection")
            )
            query = _required_str(arguments, "query")
            top_k, cap_warnings = self._bounded_int(
                "top_k",
                arguments.get("top_k"),
                default=self._caps.max_top_k,
                cap=self._caps.max_top_k,
            )
            service = self._build_retrieval_service(context.tenant_id)
            try:
                from triple_hybrid_rag.retrieval.service import RetrievalServiceRequest

                retrieval = await service.retrieve(
                    RetrievalServiceRequest(
                        query=query,
                        tenant_id=context.tenant_id,
                        collection=_str_arg(arguments, "collection"),
                        top_k=top_k,
                        subject=context.subject,
                        trace_id=_str_arg(arguments, "trace_id"),
                        explain=bool(arguments.get("explain", True)),
                    )
                )
            finally:
                await service.close()
            metadata = _redact_value(dict(retrieval.metadata))
            warnings = [*_json_list(metadata.get("warnings")), *cap_warnings]
            payload: JsonDict = {
                "answer": _safe_str(metadata.get("answer")),
                "answer_status": _safe_str(metadata.get("answer_status") or "retrieval_only"),
                "trace_id": _safe_str(metadata.get("trace_id") or arguments.get("trace_id")),
                "search_results": [
                    self._search_result_payload(result) for result in retrieval.results[:top_k]
                ],
                "citations": _json_list(metadata.get("citations")),
                "warnings": warnings,
                "metadata": self._safe_metadata(metadata),
                "caps": {"top_k": top_k, "max_top_k": self._caps.max_top_k},
            }
            return payload

        return await self._execute(run)

    async def thr_get_chunk(self, arguments: ToolArgs, claims: MCPSessionClaims) -> JsonDict:
        async def run() -> JsonDict:
            context = await self._tenant_context(
                arguments, claims, collection=_str_arg(arguments, "collection")
            )
            chunk_id = _required_str(arguments, "chunk_id")
            max_bytes, cap_warnings = self._bounded_int(
                "max_bytes",
                arguments.get("max_bytes"),
                default=self._caps.max_chunk_bytes,
                cap=self._caps.max_chunk_bytes,
            )
            chunk = await self._read_chunk(
                context.tenant_id,
                chunk_id,
                evidence_chunk_id=_str_arg(arguments, "evidence_chunk_id"),
                occurrence_id=_str_arg(arguments, "occurrence_id"),
                document_id=_str_arg(arguments, "document_id"),
                collection=_str_arg(arguments, "collection"),
            )
            if chunk is None:
                return self._item_error(chunk_id, "not_found", "Chunk not found")
            payload = self._chunk_payload(chunk, max_bytes=max_bytes)
            payload["warnings"] = [*cap_warnings, *_json_list(chunk.get("warnings"))]
            payload["caps"] = {
                "max_bytes": max_bytes,
                "max_chunk_bytes": self._caps.max_chunk_bytes,
            }
            return payload

        return await self._execute(run)

    async def thr_get_chunk_image(self, arguments: ToolArgs, claims: MCPSessionClaims) -> JsonDict:
        async def run() -> JsonDict:
            context = await self._tenant_context(
                arguments, claims, collection=_str_arg(arguments, "collection")
            )
            chunk_id = _required_str(arguments, "chunk_id")
            image_cap = _effective_image_byte_cap(self._caps)
            max_bytes, cap_warnings = self._bounded_int(
                "max_bytes",
                arguments.get("max_bytes"),
                default=image_cap,
                cap=image_cap,
            )
            chunk = await self._read_chunk(
                context.tenant_id,
                chunk_id,
                evidence_chunk_id=_str_arg(arguments, "evidence_chunk_id"),
                occurrence_id=_str_arg(arguments, "occurrence_id"),
                document_id=_str_arg(arguments, "document_id"),
                collection=_str_arg(arguments, "collection"),
                include_image=True,
            )
            if chunk is None:
                return self._item_error(chunk_id, "not_found", "Chunk not found")
            image_data = chunk.get("image_data")
            if not isinstance(image_data, (bytes, bytearray, memoryview)) or len(image_data) == 0:
                return self._item_error(chunk_id, "no_image", "Chunk image not found")
            image_bytes = bytes(image_data)
            try:
                delivered_image = (
                    _stored_image_artifact(image_bytes, chunk)
                    if len(image_bytes) <= max_bytes
                    else preview_image_bytes(
                        image_bytes,
                        source_format=_image_format_from_chunk(chunk),
                        max_bytes=max_bytes,
                    )
                )
            except Exception as exc:
                return self._error(
                    "cap_exceeded",
                    str(exc),
                    status=413,
                    details={"bytes": len(image_bytes), "max_bytes": max_bytes},
                )
            payload = self._chunk_image_payload(
                chunk,
                stored_image_bytes=image_bytes,
                delivered_image=delivered_image,
            )
            payload["warnings"] = [*cap_warnings, *_json_list(chunk.get("warnings"))]
            payload["caps"] = {
                "max_bytes": max_bytes,
                "max_image_bytes": self._caps.max_image_bytes,
                "max_response_bytes": self._caps.max_response_bytes,
            }
            return payload

        return await self._execute(run)

    async def thr_multi_get(self, arguments: ToolArgs, claims: MCPSessionClaims) -> JsonDict:
        async def run() -> JsonDict:
            context = await self._tenant_context(
                arguments, claims, collection=_str_arg(arguments, "collection")
            )
            refs = _chunk_refs(arguments)
            if len(refs) > self._caps.max_multi_get_count:
                return self._error(
                    "cap_exceeded",
                    f"chunk references exceed cap {self._caps.max_multi_get_count}",
                    status=400,
                    details={"cap": self._caps.max_multi_get_count},
                )
            max_bytes, cap_warnings = self._bounded_int(
                "max_bytes_per_chunk",
                arguments.get("max_bytes_per_chunk"),
                default=self._caps.max_chunk_bytes,
                cap=self._caps.max_chunk_bytes,
            )
            default_collection = _str_arg(arguments, "collection")
            items: list[JsonDict] = []
            errors: list[JsonDict] = []
            for ref in refs:
                chunk_id = _required_str(ref, "chunk_id")
                collection = _str_arg(ref, "collection") or default_collection
                chunk = await self._read_chunk(
                    context.tenant_id,
                    chunk_id,
                    evidence_chunk_id=_str_arg(ref, "evidence_chunk_id"),
                    occurrence_id=_str_arg(ref, "occurrence_id"),
                    document_id=_str_arg(ref, "document_id"),
                    collection=collection,
                )
                if chunk is None:
                    error = self._item_error(chunk_id, "not_found", "Chunk not found")["error"]
                    errors.append(cast(JsonDict, error))
                    items.append({"chunk_id": chunk_id, "error": error})
                    continue
                items.append(self._chunk_payload(chunk, max_bytes=max_bytes))
            return {
                "items": items,
                "errors": errors,
                "warnings": cap_warnings,
                "caps": {
                    "count": len(refs),
                    "max_multi_get_count": self._caps.max_multi_get_count,
                    "max_bytes_per_chunk": max_bytes,
                    "max_chunk_bytes": self._caps.max_chunk_bytes,
                },
            }

        return await self._execute(run)

    async def thr_graph_neighbors(self, arguments: ToolArgs, claims: MCPSessionClaims) -> JsonDict:
        async def run() -> JsonDict:
            context = await self._tenant_context(
                arguments, claims, collection=_str_arg(arguments, "collection")
            )
            if not self.config.rag_graph_enabled:
                return self._error(
                    "graph_disabled",
                    "Graph reads are disabled by rag_graph_enabled",
                    status=503,
                )
            entity_id = _required_str(arguments, "entity_id")
            depth, depth_warnings = self._bounded_int(
                "depth", arguments.get("depth"), default=1, cap=self._caps.max_graph_depth
            )
            max_nodes, node_warnings = self._bounded_int(
                "max_nodes",
                arguments.get("max_nodes"),
                default=self._caps.max_graph_nodes,
                cap=self._caps.max_graph_nodes,
            )
            max_edges, edge_warnings = self._bounded_int(
                "max_edges",
                arguments.get("max_edges"),
                default=self._caps.max_graph_edges,
                cap=self._caps.max_graph_edges,
            )
            if self._graph_reader is not None:
                graph = self._graph_payload_from_reader(
                    await self._graph_reader(
                        context.tenant_id, entity_id, depth, max_nodes, max_edges
                    )
                )
            else:
                graph = await self._read_graph_neighbors(
                    context.tenant_id, entity_id, depth, max_edges
                )
            nodes = _json_list(graph.get("nodes"))[:max_nodes]
            edges = _json_list(graph.get("edges"))[:max_edges]
            warnings = [
                *depth_warnings,
                *node_warnings,
                *edge_warnings,
                *_json_list(graph.get("warnings")),
            ]
            return {
                "nodes": _redact_value(nodes),
                "edges": _redact_value(edges),
                "truncated": bool(graph.get("truncated"))
                or len(_json_list(graph.get("nodes"))) > max_nodes
                or len(_json_list(graph.get("edges"))) > max_edges,
                "caps": {"depth": depth, "max_nodes": max_nodes, "max_edges": max_edges},
                "warnings": warnings,
            }

        return await self._execute(run)

    async def thr_schema_validate(self, arguments: ToolArgs, claims: MCPSessionClaims) -> JsonDict:
        async def run() -> JsonDict:
            schema_name = _required_str(arguments, "schema_name")
            payload = arguments.get("payload")
            known = set(APPROVED_MCP_TOOL_NAMES) | {"thr-mcp-readonly/v1"}
            errors: list[JsonDict] = []
            if schema_name not in known:
                errors.append({"path": "schema_name", "message": "unknown bundled schema"})
            if not isinstance(payload, dict):
                errors.append({"path": "payload", "message": "payload must be an object"})
            if schema_name in APPROVED_MCP_TOOL_NAMES and isinstance(payload, dict):
                if schema_name == "thr_multi_get":
                    if "chunk_ids" not in payload and "chunk_refs" not in payload:
                        errors.append(
                            {"path": "chunk_ids", "message": "chunk_ids or chunk_refs required"}
                        )
                else:
                    required = _required_fields_for_tool(schema_name)
                    for field_name in required:
                        if field_name not in payload:
                            errors.append({"path": field_name, "message": "required field missing"})
            return {"valid": not errors, "errors": errors}

        return await self._execute(run, response_cap=False)

    async def thr_provenance_check(self, arguments: ToolArgs, claims: MCPSessionClaims) -> JsonDict:
        async def run() -> JsonDict:
            context = await self._tenant_context(arguments, claims)
            if self._provenance_reader is not None:
                payload = dict(await self._provenance_reader(context.tenant_id, arguments))
            else:
                payload = await self._read_provenance(context.tenant_id, arguments)
            return {
                "status": _safe_str(payload.get("status") or "unknown"),
                "checks": _json_list(payload.get("checks")),
                "warnings": _json_list(payload.get("warnings")),
            }

        return await self._execute(run)

    async def thr_eval_gate_status(self, arguments: ToolArgs, claims: MCPSessionClaims) -> JsonDict:
        async def run() -> JsonDict:
            context = await self._tenant_context(arguments, claims)
            gate_name = _str_arg(arguments, "gate_name")
            if self._eval_reader is not None:
                payload = dict(await self._eval_reader(context.tenant_id, gate_name))
            else:
                payload = await self._read_eval_gates(context.tenant_id, gate_name)
            return {
                "gates": _json_list(payload.get("gates")),
                "computed_at": _safe_str(payload.get("computed_at") or _now_iso()),
                "warnings": _json_list(payload.get("warnings")),
            }

        return await self._execute(run)

    async def thr_ingestion_status(self, arguments: ToolArgs, claims: MCPSessionClaims) -> JsonDict:
        async def run() -> JsonDict:
            context = await self._tenant_context(arguments, claims)
            job_id = _str_arg(arguments, "job_id")
            document_id = _str_arg(arguments, "document_id")
            if self._ingestion_reader is not None:
                payload = dict(await self._ingestion_reader(context.tenant_id, job_id, document_id))
            else:
                payload = await self._read_ingestion_status(context.tenant_id, job_id, document_id)
            return {
                "jobs": _json_list(payload.get("jobs")),
                "documents": _json_list(payload.get("documents")),
                "warnings": _json_list(payload.get("warnings")),
            }

        return await self._execute(run)

    async def thr_health(self, arguments: ToolArgs, claims: MCPSessionClaims) -> JsonDict:
        """Return service health status."""

        async def run() -> JsonDict:
            return {
                "status": "ok",
                "service": "triple-hybrid-rag-mcp",
                "version": "thr-mcp-readonly/v1",
                "transport": self.config.rag_mcp_transport,
                "enabled": self.config.rag_mcp_enabled,
            }

        return await self._execute(run)

    async def thr_metrics(self, arguments: ToolArgs, claims: MCPSessionClaims) -> JsonDict:
        """Return system metrics snapshot."""

        async def run() -> JsonDict:
            return {
                "caps": self._caps.as_dict() if hasattr(self._caps, "as_dict") else {},
                "uptime": _now_iso(),
                "tool_count": len(APPROVED_MCP_TOOL_NAMES),
            }

        return await self._execute(run)

    async def thr_export(self, arguments: ToolArgs, claims: MCPSessionClaims) -> JsonDict:
        """Export data (read-only view of system state)."""

        async def run() -> JsonDict:
            context = await self._tenant_context(arguments, claims)
            export_format = _str_arg(arguments, "format") or "json"
            if export_format not in {"json", "markdown", "zip"}:
                raise ValueError("format must be json, markdown, or zip")
            if self.pool is None:
                return self._error(
                    "storage_unavailable", "Export storage is not configured", status=503
                )
            from triple_hybrid_rag.export.wiki import (
                AsyncPGWikiExportSnapshotRepository,
                WikiExportService,
            )

            bundle = await WikiExportService(
                AsyncPGWikiExportSnapshotRepository(self.config, pool=self.pool)
            ).export(
                tenant_id=context.tenant_id,
            )
            files = [
                {
                    "path": item.path,
                    "media_type": item.media_type,
                    "content": item.content.decode("utf-8"),
                }
                for item in bundle.files
                if export_format != "markdown"
                or item.path.endswith(".md")
                or item.path == "manifest.json"
            ]
            artifact: JsonDict = {"files": files}
            if export_format == "zip":
                import base64
                import io
                import zipfile

                buffer = io.BytesIO()
                with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                    for item in bundle.files:
                        archive.writestr(item.path, item.content)
                artifact = {
                    "media_type": "application/zip",
                    "encoding": "base64",
                    "content": base64.b64encode(buffer.getvalue()).decode("ascii"),
                }
            return {
                "status": "exported",
                "tenant_id": context.tenant_id,
                "format": export_format,
                "exported_at": _now_iso(),
                "caps": self._caps.as_dict() if hasattr(self._caps, "as_dict") else {},
                **artifact,
            }

        return await self._execute(run)

    async def _execute(
        self, operation: Callable[[], Awaitable[JsonDict]], *, response_cap: bool = True
    ) -> JsonDict:
        try:
            payload = await asyncio.wait_for(
                operation(), timeout=max(self._caps.timeout_ms, 1) / 1000
            )
            payload = cast(JsonDict, _redact_value(payload))
            if response_cap:
                capped = self._cap_response(payload)
                if capped is not None:
                    return capped
            return payload
        except TenantPolicyError as exc:
            return self._error(exc.reason, str(exc), status=exc.status_code)
        except TimeoutError:
            return self._error("timeout", "MCP tool call exceeded timeout", status=504)
        except (TypeError, ValueError) as exc:
            return self._error("invalid_arguments", str(exc), status=400)
        except Exception as exc:
            logger.exception("MCP read-only adapter call failed")
            return self._error("internal_error", _redact_error_message(str(exc)), status=500)

    async def _tenant_context(
        self, arguments: ToolArgs, claims: MCPSessionClaims, *, collection: str | None = None
    ) -> TenantPolicyContext:
        requested_tenant = _str_arg(arguments, "tenant_id") or _default_claim_tenant(
            claims, self.config.default_tenant_id
        )
        subject = SubjectContext(
            subject_id=claims.subject_id,
            allowed_tenant_ids=claims.allowed_tenant_ids,
            roles=claims.roles,
            metadata=dict(claims.metadata),
        )
        return await self.policy_service.resolve_context(
            requested_tenant_id=requested_tenant,
            subject=subject,
            collection=collection,
        )

    def _build_retrieval_service(self, tenant_id: str) -> RetrievalServiceProtocol:
        if self._retrieval_service_factory is not None:
            return self._retrieval_service_factory()
        from triple_hybrid_rag.observability import RedactedObservabilityService
        from triple_hybrid_rag.provenance import AsyncDBProvenanceRepository
        from triple_hybrid_rag.retrieval.service import CanonicalRetrievalService

        sink = (
            AsyncDBProvenanceRepository(self._content_pool(tenant_id))
            if self.pool is not None
            else None
        )
        return CanonicalRetrievalService(
            config=self.config,
            pool=self.pool,
            policy_service=self.policy_service,
            trace_service=RedactedObservabilityService(sink=sink),
        )

    def _content_pool(self, tenant_id: str) -> Any:
        if isinstance(self.pool, asyncpg.Pool | TenantScopedPool):
            return TenantScopedPool(self.pool, tenant_id)
        return self.pool

    async def _read_chunk(
        self,
        tenant_id: str,
        chunk_id: str,
        *,
        evidence_chunk_id: str | None = None,
        occurrence_id: str | None = None,
        document_id: str | None = None,
        collection: str | None = None,
        include_image: bool = False,
    ) -> Mapping[str, Any] | None:
        lookup_chunk_id = evidence_chunk_id or chunk_id
        scoped = any((evidence_chunk_id, occurrence_id, document_id, collection))
        if self._chunk_reader is not None:
            return await self._call_chunk_reader(
                tenant_id,
                chunk_id,
                evidence_chunk_id=evidence_chunk_id,
                occurrence_id=occurrence_id,
                document_id=document_id,
                collection=collection,
                include_image=include_image,
                scoped=scoped,
            )
        if self.pool is None:
            return None
        _validate_uuid(chunk_id, "chunk_id")
        _validate_uuid(lookup_chunk_id, "evidence_chunk_id" if evidence_chunk_id else "chunk_id")
        _validate_uuid(occurrence_id, "occurrence_id")
        _validate_uuid(document_id, "document_id")
        async with self._content_pool(tenant_id).acquire() as conn:
            if scoped:
                rows = await conn.fetch(
                    f"""
                    SELECT ro.child_id AS evidence_chunk_id, ro.child_id AS chunk_id,
                           ro.document_id, ro.parent_id, ro.text, ro.page, ro.modality,
                           ro.metadata,
                           {"c.image_data," if include_image else "NULL::bytea AS image_data,"}
                           ro.title, ro.file_name, ro.source_uri, ro.source_uris,
                           ro.occurrence_id, ro.document_id AS occurrence_document_id,
                           ro.parent_id AS occurrence_parent_id, ro.page AS occurrence_page,
                           ro.start_char_offset, ro.end_char_offset
                    FROM rag_retrieval_occurrences ro
                    JOIN rag_child_chunks c ON c.tenant_id = ro.tenant_id AND c.id = ro.child_id
                    WHERE ro.tenant_id = $1
                      AND ro.child_id = $2::uuid
                      AND ($3::uuid IS NULL OR ro.occurrence_id = $3::uuid)
                      AND ($4::uuid IS NULL OR ro.document_id = $4::uuid)
                      AND (
                        $5::text IS NULL
                        OR EXISTS (
                          SELECT 1 FROM rag_documents d
                          WHERE d.tenant_id = ro.tenant_id
                            AND d.id = ro.document_id
                            AND d.collection = $5
                        )
                        OR EXISTS (
                          SELECT 1 FROM rag_document_collections dc
                          WHERE dc.tenant_id = ro.tenant_id
                            AND dc.document_id = ro.document_id
                            AND dc.collection = $5
                        )
                      )
                      AND ($6::uuid IS NULL OR ro.parent_id = $6::uuid OR ro.child_id = $6::uuid)
                    ORDER BY ro.document_id, ro.index_in_document, ro.occurrence_id NULLS LAST
                    LIMIT 51
                    """,
                    tenant_id,
                    lookup_chunk_id,
                    occurrence_id,
                    document_id,
                    collection,
                    chunk_id if evidence_chunk_id else None,
                )
                if not rows:
                    return None
                truncated_occurrences = len(rows) > 50
                payload = _row_to_dict(rows[0])
                occurrences = [_occurrence_from_scoped_row(row) for row in rows[:50]]
                if not occurrence_id and len(occurrences) > 1:
                    payload["occurrence_id"] = None
                    payload["parent_id"] = None
                    payload["page"] = None
                    payload["source_uri"] = None
                    payload["source_uris"] = []
                    if len({str(item.get("document_id")) for item in occurrences}) > 1:
                        payload["document_id"] = None
                    payload["metadata"] = {}
                    payload["ambiguous_occurrences"] = True
                else:
                    payload["document_id"] = payload.get("occurrence_document_id") or payload.get(
                        "document_id"
                    )
                    payload["parent_id"] = payload.get("occurrence_parent_id") or payload.get(
                        "parent_id"
                    )
                    payload["page"] = payload.get("occurrence_page") or payload.get("page")
                payload["chunk_id"] = chunk_id
                payload["evidence_chunk_id"] = lookup_chunk_id
                payload["occurrences"] = occurrences
                payload["warnings"] = (
                    [
                        {
                            "code": "occurrences_truncated",
                            "message": "chunk reference matched more than 50 occurrences",
                            "returned": 50,
                        }
                    ]
                    if truncated_occurrences
                    else []
                )
            else:
                row = await conn.fetchrow(
                    f"""
                    SELECT c.id AS chunk_id, c.document_id, c.parent_id, c.text, c.page, c.modality,
                           c.metadata, {"c.image_data," if include_image else "NULL::bytea AS image_data,"}
                           d.title, d.file_name, d.collection, d.source_uri,
                           ARRAY(
                             SELECT ds.canonical_source FROM rag_document_sources ds
                             WHERE ds.tenant_id=c.tenant_id AND ds.document_id=c.document_id
                             ORDER BY ds.source_id
                           ) AS source_uris
                    FROM rag_child_chunks c
                    LEFT JOIN rag_documents d ON d.id = c.document_id AND d.tenant_id = c.tenant_id
                    WHERE c.tenant_id = $1 AND c.id = $2::uuid
                    """,
                    tenant_id,
                    lookup_chunk_id,
                )
                if row is None:
                    return None
                payload = _row_to_dict(row)
                payload["evidence_chunk_id"] = lookup_chunk_id if evidence_chunk_id else None
                occurrences = await conn.fetch(
                    "SELECT id AS occurrence_id,document_id,parent_id,page,start_char_offset,end_char_offset FROM rag_chunk_occurrences WHERE tenant_id=$1 AND chunk_id=$2::uuid ORDER BY document_id,index_in_document LIMIT 51",
                    tenant_id,
                    lookup_chunk_id,
                )
                payload["occurrences"] = [_row_to_dict(item) for item in occurrences[:50]]
                payload["warnings"] = (
                    [
                        {
                            "code": "occurrences_truncated",
                            "message": "chunk reference matched more than 50 occurrences",
                            "returned": 50,
                        }
                    ]
                    if len(occurrences) > 50
                    else []
                )
            evidence_rows = await conn.fetch(
                """
                SELECT e.evidence_id, e.document_id, e.chunk_id, e.page_start, e.page_end,
                       e.char_start, e.char_end, e.occurrence_id, e.metadata
                FROM rag_evidence_links e
                WHERE e.tenant_id = $1
                  AND e.chunk_id = $2::uuid
                  AND ($3::uuid IS NULL OR e.occurrence_id = $3::uuid)
                  AND ($4::uuid IS NULL OR e.document_id = $4::uuid)
                  AND (
                    $5::text IS NULL
                    OR EXISTS (
                      SELECT 1 FROM rag_documents d
                      WHERE d.tenant_id = e.tenant_id
                        AND d.id = e.document_id
                        AND d.collection = $5
                    )
                    OR EXISTS (
                      SELECT 1 FROM rag_document_collections dc
                      WHERE dc.tenant_id = e.tenant_id
                        AND dc.document_id = e.document_id
                        AND dc.collection = $5
                    )
                  )
                  AND ($6::uuid IS NULL OR EXISTS (
                    SELECT 1 FROM rag_retrieval_occurrences ro
                    WHERE ro.tenant_id = e.tenant_id AND ro.child_id = e.chunk_id
                      AND ro.document_id = e.document_id
                      AND (e.occurrence_id IS NULL OR ro.occurrence_id = e.occurrence_id)
                      AND (ro.parent_id = $6::uuid OR ro.child_id = $6::uuid)
                  ))
                ORDER BY e.evidence_id
                LIMIT 20
                """,
                tenant_id,
                lookup_chunk_id,
                occurrence_id,
                document_id,
                collection,
                chunk_id if evidence_chunk_id else None,
            )
        payload["provenance"] = {"evidence": [_row_to_dict(row) for row in evidence_rows]}
        return payload

    async def _call_chunk_reader(
        self,
        tenant_id: str,
        chunk_id: str,
        *,
        evidence_chunk_id: str | None,
        occurrence_id: str | None,
        document_id: str | None,
        collection: str | None,
        include_image: bool,
        scoped: bool,
    ) -> Mapping[str, Any] | None:
        if self._chunk_reader is None:
            return None
        kwargs = {
            "evidence_chunk_id": evidence_chunk_id,
            "occurrence_id": occurrence_id,
            "document_id": document_id,
            "collection": collection,
            "include_image": include_image,
        }
        if _callable_accepts_kwargs(self._chunk_reader, kwargs):
            return await self._chunk_reader(tenant_id, chunk_id, **kwargs)
        if scoped or include_image:
            raise ValueError("chunk_reader must accept scoped chunk lookup arguments")
        return await self._chunk_reader(tenant_id, chunk_id)

    async def _read_graph_neighbors(
        self, tenant_id: str, entity_id: str, depth: int, max_edges: int
    ) -> JsonDict:
        if self.pool is None:
            return {
                "nodes": [],
                "edges": [],
                "truncated": False,
                "warnings": [
                    {"code": "graph_store_unavailable", "message": "No graph store seam configured"}
                ],
            }
        graph_store = SQLGraphStoreAdapter(
            self._content_pool(tenant_id),
            max_depth_cap=self._caps.max_graph_depth,
            max_path_cap=self._caps.max_graph_edges,
        )
        edges = await graph_store.neighborhood(
            entity_id,
            tenant_id=tenant_id,
            radius=depth,
            limit=max_edges + 1,
            filters={"tenant_id": tenant_id},
        )
        return self._graph_payload_from_edges(edges, max_edges=max_edges)

    def _graph_payload_from_reader(self, value: Mapping[str, Any] | Sequence[Any]) -> JsonDict:
        if isinstance(value, Mapping):
            return dict(value)
        return self._graph_payload_from_edges(value, max_edges=len(value))

    def _graph_payload_from_edges(self, edges_value: Sequence[Any], *, max_edges: int) -> JsonDict:
        edge_items = list(edges_value)
        nodes: dict[str, JsonDict] = {}
        edges: list[JsonDict] = []
        for item in edge_items[:max_edges]:
            edge = _graph_edge_payload(item)
            source_id = str(edge["source"])
            target_id = str(edge["target"])
            nodes.setdefault(source_id, {"id": source_id, "name": source_id})
            nodes.setdefault(target_id, {"id": target_id, "name": target_id})
            edges.append(edge)
        return {
            "nodes": list(nodes.values()),
            "edges": edges,
            "truncated": len(edge_items) > max_edges,
        }

    async def _read_provenance(self, tenant_id: str, arguments: ToolArgs) -> JsonDict:
        trace_id = _str_arg(arguments, "trace_id")
        chunk_id = _str_arg(arguments, "chunk_id")
        citation_id = _str_arg(arguments, "citation_id")
        checks: list[JsonDict] = []
        warnings: list[JsonDict] = []
        if self.pool is None:
            return {"status": "unavailable", "checks": checks, "warnings": warnings}
        async with self._content_pool(tenant_id).acquire() as conn:
            if trace_id:
                trace = await conn.fetchrow(
                    "SELECT trace_id FROM rag_query_traces WHERE tenant_id = $1 AND trace_id = $2",
                    tenant_id,
                    trace_id,
                )
                checks.append({"kind": "trace", "id": trace_id, "present": trace is not None})
            if chunk_id:
                chunk = await conn.fetchrow(
                    "SELECT id FROM rag_child_chunks WHERE tenant_id = $1 AND id = $2",
                    tenant_id,
                    chunk_id,
                )
                checks.append({"kind": "chunk", "id": chunk_id, "present": chunk is not None})
            if citation_id:
                citation = await conn.fetchrow(
                    "SELECT citation_id,occurrence_id FROM rag_answer_citations WHERE tenant_id=$1 AND citation_id=$2",
                    tenant_id,
                    citation_id,
                )
                checks.append(
                    {"kind": "citation", "id": citation_id, "present": citation is not None}
                )
        present = [bool(check.get("present")) for check in checks]
        return {
            "status": "consistent" if present and all(present) else "missing",
            "checks": checks,
            "warnings": warnings,
        }

    async def _read_eval_gates(self, tenant_id: str, gate_name: str | None) -> JsonDict:
        if self.pool is None:
            return {"gates": [], "computed_at": _now_iso(), "warnings": []}
        sql_filter = "AND name = $2" if gate_name else ""
        params: tuple[Any, ...] = (tenant_id, gate_name) if gate_name else (tenant_id,)
        async with self._content_pool(tenant_id).acquire() as conn:
            rows = await conn.fetch(
                f"""
                SELECT gate_id, name, status, required_for, latest_run_id, metrics, metadata, updated_at
                FROM rag_eval_gates
                WHERE tenant_id = $1 {sql_filter}
                ORDER BY name
                """,
                *params,
            )
        return {
            "gates": [_row_to_dict(row) for row in rows],
            "computed_at": _now_iso(),
            "warnings": [],
        }

    async def _read_ingestion_status(
        self, tenant_id: str, job_id: str | None, document_id: str | None
    ) -> JsonDict:
        if self.pool is None:
            return {"jobs": [], "documents": [], "warnings": []}
        async with self._content_pool(tenant_id).acquire() as conn:
            if job_id:
                job_rows = await conn.fetch(
                    """
                    SELECT job_id, workflow_name, status, active_step, completed_steps, payload,
                           metadata, error, created_at, updated_at
                    FROM rag_workflow_jobs
                    WHERE tenant_id = $1 AND job_id = $2
                    ORDER BY updated_at DESC
                    """,
                    tenant_id,
                    job_id,
                )
            else:
                job_rows = await conn.fetch(
                    """
                    SELECT job_id, workflow_name, status, active_step, completed_steps, payload,
                           metadata, error, created_at, updated_at
                    FROM rag_workflow_jobs
                    WHERE tenant_id = $1 AND workflow_name LIKE '%ingestion%'
                    ORDER BY updated_at DESC
                    LIMIT 50
                    """,
                    tenant_id,
                )
            doc_rows: Sequence[Any] = []
            if document_id:
                doc_rows = await conn.fetch(
                    """
                    SELECT id AS document_id, file_name, title, collection, ingestion_status,
                           metadata, created_at, updated_at
                    FROM rag_documents
                    WHERE tenant_id = $1 AND id = $2
                    """,
                    tenant_id,
                    document_id,
                )
        return {
            "jobs": [_row_to_dict(row) for row in job_rows],
            "documents": [_row_to_dict(row) for row in doc_rows],
            "warnings": [],
        }

    def _search_result_payload(self, result: SearchResult) -> JsonDict:
        metadata = self._safe_metadata(result.metadata)
        evidence_chunk_id = metadata.get("evidence_chunk_id")
        scores: JsonDict = {
            "final": result.final_score,
            "rrf": result.rrf_score,
            "lexical": result.lexical_score,
            "semantic": result.semantic_score,
            "graph": result.graph_score,
            "rerank": result.rerank_score,
        }
        return {
            "chunk_id": str(result.chunk_id),
            "evidence_chunk_id": _safe_str(evidence_chunk_id) or None,
            "document_id": str(result.document_id) if result.document_id else None,
            "occurrence_id": str(result.occurrence_id) if result.occurrence_id else None,
            "parent_id": _safe_str(metadata.get("parent_id")) or None,
            "score": float(result.final_score),
            "final_score": result.final_score,
            "rrf_score": result.rrf_score,
            "lexical_score": result.lexical_score,
            "semantic_score": result.semantic_score,
            "graph_score": result.graph_score,
            "rerank_score": result.rerank_score,
            "scores": scores,
            "source_channel": result.source_channel.value,
            "modality": result.modality.value,
            "image_available": bool(result.image_data),
            "document_content": _truncate_utf8(result.text, self._caps.max_chunk_bytes),
            "metadata": metadata,
        }

    def _chunk_payload(self, chunk: Mapping[str, Any], *, max_bytes: int) -> JsonDict:
        chunk_id = _safe_str(chunk.get("chunk_id") or chunk.get("id"))
        text = _safe_str(chunk.get("document_content") or chunk.get("text"))
        return {
            "chunk_id": chunk_id,
            "evidence_chunk_id": _safe_str(chunk.get("evidence_chunk_id")) or None,
            "document_id": _safe_str(chunk.get("document_id")) or None,
            "occurrence_id": _safe_str(chunk.get("occurrence_id")) or None,
            "parent_id": _safe_str(chunk.get("parent_id")) or None,
            "page": chunk.get("page"),
            "modality": _safe_str(chunk.get("modality")) or None,
            "source_uri": _safe_str(chunk.get("source_uri")) or None,
            "source_uris": [_safe_str(item) for item in _coerce_list(chunk.get("source_uris"))],
            "occurrences": _json_list(chunk.get("occurrences")),
            "document_content": _truncate_utf8(text, max_bytes),
            "metadata": self._safe_metadata(_json_dict(chunk.get("metadata"))),
            "provenance": self._safe_metadata(_json_dict(chunk.get("provenance"))),
        }

    def _chunk_image_payload(
        self,
        chunk: Mapping[str, Any],
        *,
        stored_image_bytes: bytes,
        delivered_image: ImageArtifact,
    ) -> JsonDict:
        metadata = self._safe_metadata(_json_dict(chunk.get("metadata")))
        delivery_metadata = delivered_image.metadata()
        return {
            "chunk_id": _safe_str(chunk.get("chunk_id") or chunk.get("id")),
            "evidence_chunk_id": _safe_str(chunk.get("evidence_chunk_id")) or None,
            "document_id": _safe_str(chunk.get("document_id")) or None,
            "occurrence_id": _safe_str(chunk.get("occurrence_id")) or None,
            "parent_id": _safe_str(chunk.get("parent_id")) or None,
            "page": chunk.get("page"),
            "source_uri": chunk.get("source_uri"),
            "source_uris": _coerce_list(chunk.get("source_uris")),
            "occurrences": _json_list(chunk.get("occurrences")),
            "mime_type": _image_mime_type(delivered_image.data, delivery_metadata),
            "image_base64": base64.b64encode(delivered_image.data).decode("ascii"),
            "bytes": delivered_image.byte_count,
            "stored_bytes": len(stored_image_bytes),
            "stored_image_sha256": _sha256_hex(stored_image_bytes),
            "delivered_image_sha256": delivered_image.artifact_sha256,
            "delivery_transform": {
                "version": delivered_image.transform_version,
                "source_format": delivered_image.source_format,
                "encoded_format": delivered_image.encoded_format,
                "width": delivered_image.width,
                "height": delivered_image.height,
                "normalized": delivered_image.normalized,
                "source_sha256": delivered_image.original_sha256,
            },
            "metadata": metadata,
            "provenance": self._safe_metadata(_json_dict(chunk.get("provenance"))),
        }

    def _safe_metadata(self, value: Mapping[str, Any]) -> JsonDict:
        redacted = _redact_value(dict(value))
        if isinstance(redacted, dict):
            for key in (
                "query_trace",
                "trace",
                "providers",
                "provider",
                "raw_trace",
                "provider_internal_trace",
            ):
                redacted.pop(key, None)
            return redacted
        return {}

    def _cap_response(self, payload: JsonDict) -> JsonDict | None:
        size = len(json.dumps(payload, default=str, sort_keys=True).encode("utf-8"))
        if size <= self._caps.max_response_bytes:
            return None
        return self._error(
            "response_too_large",
            "MCP response exceeded configured byte cap",
            status=413,
            details={"max_response_bytes": self._caps.max_response_bytes},
        )

    def _item_error(self, item_id: str, code: str, message: str) -> JsonDict:
        return {"chunk_id": item_id, "error": {"code": code, "message": message, "status": 404}}

    def _error(
        self, code: str, message: str, *, status: int, details: Mapping[str, Any] | None = None
    ) -> JsonDict:
        error: JsonDict = {
            "code": code,
            "message": _redact_error_message(message),
            "status": status,
        }
        if details:
            error["details"] = _redact_value(dict(details))
        return {"error": error}

    def _bounded_int(
        self, name: str, value: Any, *, default: int, cap: int
    ) -> tuple[int, list[JsonDict]]:
        if value is None:
            return max(1, min(default, cap)), []
        try:
            parsed = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("integer cap argument is invalid") from exc
        if parsed < 1:
            raise ValueError("integer cap argument must be >= 1")
        if parsed > cap:
            return cap, [
                {"code": "cap_clipped", "field": name, "requested": parsed, "effective": cap}
            ]
        return parsed, []


def create_mcp_adapter(
    *,
    config: RAGConfig | None = None,
    pool: asyncpg.Pool | None = None,
    policy_service: TenantPolicyService | None = None,
) -> MCPReadOnlyAdapter:
    """Create the default read-only MCP adapter without starting a server."""

    return MCPReadOnlyAdapter(config=config, pool=pool, policy_service=policy_service)


def _get_mcp_limits(config: RAGConfig) -> MCPContractCapsProtocol:
    get_limits = _mcp_contract.get_mcp_limits
    return cast(MCPContractCapsProtocol, get_limits(config))


def _required_str(arguments: ToolArgs, name: str) -> str:
    value = _str_arg(arguments, name)
    if not value:
        raise ValueError(f"{name} is required")
    return value


def _str_arg(arguments: ToolArgs, name: str) -> str | None:
    value = arguments.get(name)
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _required_sequence(arguments: ToolArgs, name: str) -> Sequence[Any]:
    value = arguments.get(name)
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be a non-empty array")
    if not value:
        raise ValueError(f"{name} must be a non-empty array")
    return value


def _default_claim_tenant(claims: MCPSessionClaims, fallback: str) -> str:
    if len(claims.allowed_tenant_ids) == 1 and claims.allowed_tenant_ids[0] != "*":
        return claims.allowed_tenant_ids[0]
    return fallback


def _truncate_utf8(text: str, max_bytes: int) -> str:
    encoded = text.encode("utf-8")[: max(0, max_bytes)]
    return encoded.decode("utf-8", errors="ignore")


def _redact_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        result: JsonDict = {}
        for key, item in value.items():
            key_text = str(key)
            if _is_sensitive_key(key_text):
                result[key_text] = "<redacted>"
            elif key_text == "image_base64":
                result[key_text] = item
            else:
                result[key_text] = _redact_value(item)
        return result
    if isinstance(value, list):
        return [_redact_value(item) for item in value]
    if isinstance(value, tuple):
        return [_redact_value(item) for item in value]
    if isinstance(value, str):
        return _redact_string(value)
    return value


def _is_sensitive_key(key: str) -> bool:
    lowered = key.lower()
    return any(
        marker in lowered
        for marker in (
            "api_key",
            "apikey",
            "authorization",
            "bearer",
            "credential",
            "password",
            "secret",
            "token",
        )
    )


def _redact_string(value: str) -> str:
    if _looks_like_absolute_path(value):
        return posixpath.basename(value) or "<redacted-path>"
    if any(marker in value.lower() for marker in ("bearer ", "api_key=", "password=", "secret=")):
        return "<redacted>"
    return value


def _redact_error_message(message: str) -> str:
    return _redact_string(message).replace("\\", "/")


def _looks_like_absolute_path(value: str) -> bool:
    if value.startswith("/") and len(PurePosixPath(value).parts) > 2:
        return True
    return len(value) > 2 and value[1:3] == ":\\"


def _json_dict(value: Any) -> JsonDict:
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return dict(parsed) if isinstance(parsed, Mapping) else {}
    return {}


def _json_list(value: Any) -> list[JsonDict]:
    if not isinstance(value, list):
        return []
    return [dict(item) for item in value if isinstance(item, Mapping)]


def _safe_str(value: Any) -> str:
    return "" if value is None else str(_redact_value(str(value)))


def _row_to_dict(row: Any) -> JsonDict:
    if isinstance(row, Mapping):
        raw = dict(row)
    else:
        raw = {key: row[key] for key in row.keys()}
    return {key: _serialize_value(value) for key, value in raw.items()}


def _serialize_value(value: Any) -> Any:
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


def _graph_edge_payload(item: Any) -> JsonDict:
    if isinstance(item, GraphEdge):
        return {
            "id": item.edge_id,
            "source": item.source_id,
            "target": item.target_id,
            "type": item.relation_type,
            "confidence": item.confidence,
            "metadata": item.metadata,
        }
    if isinstance(item, Mapping):
        return {
            "id": str(item.get("edge_id") or item.get("id") or ""),
            "source": str(item.get("source_id") or item.get("source") or ""),
            "target": str(item.get("target_id") or item.get("target") or ""),
            "type": str(item.get("relation_type") or item.get("type") or "RELATED_TO"),
            "confidence": item.get("confidence"),
            "metadata": _json_dict(item.get("metadata")),
        }
    return {
        "id": str(getattr(item, "edge_id", None) or getattr(item, "id", "")),
        "source": str(getattr(item, "source_id", None) or getattr(item, "source", "")),
        "target": str(getattr(item, "target_id", None) or getattr(item, "target", "")),
        "type": str(getattr(item, "relation_type", None) or getattr(item, "type", "RELATED_TO")),
        "confidence": getattr(item, "confidence", None),
        "metadata": dict(getattr(item, "metadata", {}) or {}),
    }


def _required_fields_for_tool(tool_name: str) -> tuple[str, ...]:
    return {
        "thr_query": ("query",),
        "thr_get_chunk": ("chunk_id",),
        "thr_get_chunk_image": ("chunk_id",),
        "thr_multi_get": (),
        "thr_graph_neighbors": ("entity_id",),
        "thr_schema_validate": ("schema_name", "payload"),
        "thr_provenance_check": (),
        "thr_eval_gate_status": (),
        "thr_ingestion_status": (),
        "thr_health": (),
        "thr_metrics": (),
        "thr_export": (),
    }.get(tool_name, ())


def _chunk_refs(arguments: ToolArgs) -> list[JsonDict]:
    if "chunk_refs" in arguments:
        refs = _required_sequence(arguments, "chunk_refs")
        result: list[JsonDict] = []
        for index, ref in enumerate(refs):
            if not isinstance(ref, Mapping):
                raise ValueError(f"chunk_refs[{index}] must be an object")
            result.append(dict(ref))
        return result
    chunk_ids = [str(chunk_id) for chunk_id in _required_sequence(arguments, "chunk_ids")]
    return [{"chunk_id": chunk_id} for chunk_id in chunk_ids]


def _effective_image_byte_cap(caps: MCPContractCapsProtocol) -> int:
    response_bound = max(1, (caps.max_response_bytes - 4096) * 3 // 4)
    return min(caps.max_image_bytes, response_bound)


def _stored_image_artifact(image_bytes: bytes, chunk: Mapping[str, Any]) -> ImageArtifact:
    metadata = _json_dict(chunk.get("metadata"))
    source_format = _image_format_from_chunk(chunk)
    width = _int_metadata(metadata, "width")
    height = _int_metadata(metadata, "height")
    return ImageArtifact(
        data=image_bytes,
        source_format=source_format,
        encoded_format=_image_format_from_mime(_image_mime_type(image_bytes, metadata)),
        width=width,
        height=height,
        normalized=False,
        original_sha256=_sha256_hex(image_bytes),
        artifact_sha256=_sha256_hex(image_bytes),
    )


def _image_format_from_chunk(chunk: Mapping[str, Any]) -> str:
    metadata = _json_dict(chunk.get("metadata"))
    for key in ("encoded_format", "image_format"):
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            normalized = value.strip().upper()
            return "JPEG" if normalized == "JPG" else normalized
    return _image_format_from_mime(
        _image_mime_type(bytes(chunk.get("image_data") or b""), metadata)
    )


def _image_format_from_mime(mime_type: str) -> str:
    return {
        "image/png": "PNG",
        "image/jpeg": "JPEG",
        "image/webp": "WEBP",
        "image/gif": "GIF",
    }.get(mime_type, "UNKNOWN")


def _int_metadata(metadata: Mapping[str, Any], key: str) -> int:
    value = metadata.get(key)
    if value is None:
        return 0
    try:
        parsed = int(cast(Any, value))
    except (TypeError, ValueError):
        return 0
    return max(0, parsed)


def _sha256_hex(value: bytes) -> str:
    import hashlib

    return hashlib.sha256(value).hexdigest()


def _validate_uuid(value: str | None, field_name: str) -> None:
    if value is None:
        return
    try:
        UUID(str(value))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a valid UUID") from exc


def _callable_accepts_kwargs(callback: Callable[..., Any], kwargs: Mapping[str, Any]) -> bool:
    signature = inspect.signature(callback)
    parameters = signature.parameters.values()
    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters):
        return True
    names = set(signature.parameters)
    return all(name in names for name in kwargs)


def _occurrence_from_scoped_row(row: Any) -> JsonDict:
    item = _row_to_dict(row)
    return {
        "occurrence_id": item.get("occurrence_id"),
        "document_id": item.get("occurrence_document_id") or item.get("document_id"),
        "parent_id": item.get("occurrence_parent_id") or item.get("parent_id"),
        "page": item.get("occurrence_page") or item.get("page"),
        "start_char_offset": item.get("start_char_offset"),
        "end_char_offset": item.get("end_char_offset"),
        "source_uri": item.get("source_uri"),
        "collection": item.get("collection"),
        "metadata": _redact_value(_json_dict(item.get("metadata"))),
    }


def _coerce_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return []


def _image_mime_type(image_bytes: bytes, metadata: Mapping[str, Any]) -> str:
    for key in ("mime_type", "content_type", "image_mime_type"):
        value = metadata.get(key)
        if isinstance(value, str) and value.startswith("image/"):
            return value
    if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if image_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if image_bytes.startswith(b"RIFF") and image_bytes[8:12] == b"WEBP":
        return "image/webp"
    if image_bytes.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    return "application/octet-stream"


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()

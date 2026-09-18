# pyright: reportMissingImports=false

"""Dependency-free smoke for the read-only MCP adapter/contract surface."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Mapping
from typing import Any, Literal
from uuid import UUID

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.mcp_adapter import MCPReadOnlyAdapter, MCPSessionClaims
from triple_hybrid_rag.mcp_contract import APPROVED_MCP_TOOL_NAMES, get_mcp_transport_selection
from triple_hybrid_rag.retrieval.service import RetrievalServiceRequest
from triple_hybrid_rag.types import RetrievalResult, SearchChannel, SearchResult

FIXTURE_TENANT_ID = "mcp-fixture-tenant"
FIXTURE_DOC_ID = "mcp-doc-001"
FIXTURE_CHUNK_ID = "mcp-chunk-001"
FIXTURE_SECOND_CHUNK_ID = "mcp-chunk-002"
DENIED_TOOL_NAMES = (
    "thr_ingest_start",
    "thr_delete_document",
    "thr_provider_configure",
    "thr_admin_lifecycle",
    "thr_reindex",
)
SmokeMode = Literal["all", "disabled-default", "fixture-enabled"]


class SmokeError(RuntimeError):
    """Raised when an MCP smoke expectation fails."""


class FixtureRetrievalService:
    """Deterministic retrieval seam for adapter-level smoke coverage."""

    def __init__(self) -> None:
        self.requests: list[RetrievalServiceRequest] = []
        self.closed = False

    async def retrieve(self, request: RetrievalServiceRequest) -> RetrievalResult:
        self.requests.append(request)
        return RetrievalResult(
            query=request.query,
            results=[
                _search_result(
                    FIXTURE_CHUNK_ID,
                    "Fixture answer source text with no user corpus.",
                    SearchChannel.SEMANTIC,
                ),
                _search_result(
                    FIXTURE_SECOND_CHUNK_ID, "Second fixture chunk.", SearchChannel.LEXICAL
                ),
            ],
            metadata={
                "answer": "Fixture retrieval-only answer.",
                "answer_status": "retrieval_only",
                "trace_id": request.trace_id,
                "citations": [{"citation_id": "mcp-citation-001", "chunk_id": FIXTURE_CHUNK_ID}],
                "provider": {"api_key": "sk-fixture-secret"},
                "query_trace": {"Authorization": "Bearer fixture-token"},
            },
        )

    async def close(self) -> None:
        self.closed = True


async def run_smoke(mode: SmokeMode) -> dict[str, Any]:
    """Run the requested MCP smoke mode and return a redacted summary."""

    summary: dict[str, Any] = {"mode": mode, "checks": []}
    if mode in {"all", "disabled-default"}:
        summary["disabled_default"] = _run_disabled_default_smoke()
        summary["checks"].append("disabled-default")
    if mode in {"all", "fixture-enabled"}:
        summary["fixture_enabled"] = await _run_fixture_enabled_smoke()
        summary["checks"].append("fixture-enabled")
    return summary


def _run_disabled_default_smoke() -> dict[str, Any]:
    config = RAGConfig()
    selection = get_mcp_transport_selection(config)
    _expect(config.rag_mcp_enabled is False, "RAG_MCP_ENABLED must default false")
    _expect(selection.enabled is False, "default MCP selection must be disabled")
    _expect(selection.mounted is False, "default MCP selection must not mount HTTP/SSE")
    return {
        "enabled": selection.enabled,
        "transport": selection.transport,
        "mounted": selection.mounted,
        "reason": selection.reason,
    }


async def _run_fixture_enabled_smoke() -> dict[str, Any]:
    config = _fixture_config()
    selection = get_mcp_transport_selection(config)
    service = FixtureRetrievalService()
    adapter = MCPReadOnlyAdapter(
        config=config,
        retrieval_service_factory=lambda: service,
        chunk_reader=_chunk_reader,
        graph_reader=_graph_reader,
        provenance_reader=_provenance_reader,
        eval_reader=_eval_reader,
        ingestion_reader=_ingestion_reader,
    )
    claims = _claims()

    tool_names = APPROVED_MCP_TOOL_NAMES
    _expect(tool_names == _expected_tool_names(), "approved tool names changed")
    _expect(selection.enabled is True, "fixture MCP selection must be enabled")
    _expect(selection.transport == "stdio", "fixture smoke must remain stdio-first")
    _expect(selection.mounted is False, "stdio fixture smoke must not mount HTTP/SSE")

    denied_results: dict[str, str] = {}
    for tool_name in DENIED_TOOL_NAMES:
        payload = await adapter.call_tool(tool_name, {}, claims)
        denied_results[tool_name] = _error_code(payload)
        _expect(_error_code(payload) == "unknown_tool", f"{tool_name} must not be exposed")

    query_payload = await adapter.call_tool(
        "thr_query",
        {
            "tenant_id": FIXTURE_TENANT_ID,
            "query": "What does the MCP fixture contain?",
            "top_k": 50,
            "trace_id": "mcp-smoke-trace-001",
        },
        claims,
    )
    _expect("error" not in query_payload, "thr_query happy path failed")
    _expect(service.closed is True, "retrieval service was not closed")
    _expect(service.requests[0].tenant_id == FIXTURE_TENANT_ID, "query tenant mismatch")
    _expect(query_payload["caps"]["top_k"] == 2, "query top_k cap not applied")

    get_payload = await adapter.call_tool(
        "thr_get_chunk",
        {"tenant_id": FIXTURE_TENANT_ID, "chunk_id": FIXTURE_CHUNK_ID, "max_bytes": 999},
        claims,
    )
    _expect(get_payload["chunk_id"] == FIXTURE_CHUNK_ID, "thr_get_chunk did not return fixture")
    _expect(get_payload["caps"]["max_bytes"] == 24, "chunk byte cap not applied")

    multi_payload = await adapter.call_tool(
        "thr_multi_get",
        {
            "tenant_id": FIXTURE_TENANT_ID,
            "chunk_ids": [FIXTURE_CHUNK_ID, "missing-chunk", FIXTURE_SECOND_CHUNK_ID],
            "max_bytes_per_chunk": 12,
        },
        claims,
    )
    _expect(multi_payload["items"][1]["error"]["code"] == "not_found", "missing chunk failed")

    graph_payload = await adapter.call_tool(
        "thr_graph_neighbors",
        {"tenant_id": FIXTURE_TENANT_ID, "entity_id": "entity-alpha", "depth": 9},
        claims,
    )
    _expect(graph_payload["caps"]["depth"] == 1, "graph depth cap not applied")
    _expect(graph_payload["truncated"] is True, "graph cap truncation not reported")

    schema_valid = await adapter.call_tool(
        "thr_schema_validate",
        {"schema_name": "thr_query", "payload": {"query": "fixture"}},
        claims,
    )
    schema_invalid = await adapter.call_tool(
        "thr_schema_validate", {"schema_name": "thr_get_chunk", "payload": {}}, claims
    )
    _expect(schema_valid["valid"] is True, "schema happy path failed")
    _expect(schema_invalid["valid"] is False, "schema failure path failed")

    provenance_payload = await adapter.call_tool(
        "thr_provenance_check",
        {"tenant_id": FIXTURE_TENANT_ID, "chunk_id": FIXTURE_CHUNK_ID},
        claims,
    )
    eval_payload = await adapter.call_tool(
        "thr_eval_gate_status", {"tenant_id": FIXTURE_TENANT_ID}, claims
    )
    ingestion_payload = await adapter.call_tool(
        "thr_ingestion_status",
        {"tenant_id": FIXTURE_TENANT_ID, "document_id": FIXTURE_DOC_ID},
        claims,
    )
    _expect(provenance_payload["status"] == "consistent", "provenance status failed")
    _expect(eval_payload["gates"][0]["status"] == "passing", "eval gate status failed")
    _expect(ingestion_payload["documents"][0]["document_id"] == FIXTURE_DOC_ID, "ingestion failed")
    for name in ("thr_health", "thr_metrics"):
        payload = await adapter.call_tool(name, {"tenant_id": FIXTURE_TENANT_ID}, claims)
        _expect("error" not in payload, f"{name} failed")
    export_payload = await adapter.call_tool("thr_export", {"tenant_id": FIXTURE_TENANT_ID}, claims)
    _expect(
        _error_code(export_payload) == "storage_unavailable",
        "unconfigured export must fail explicitly",
    )

    denied_tenant_payload = await adapter.call_tool(
        "thr_get_chunk",
        {"tenant_id": "other-tenant", "chunk_id": FIXTURE_CHUNK_ID},
        claims,
    )
    _expect(
        _error_code(denied_tenant_payload) == "subject_tenant_not_allowed", "tenant deny failed"
    )
    _expect(FIXTURE_CHUNK_ID not in json.dumps(denied_tenant_payload), "denied tenant leaked chunk")

    combined = json.dumps(
        [
            query_payload,
            get_payload,
            multi_payload,
            graph_payload,
            provenance_payload,
            eval_payload,
            ingestion_payload,
        ],
        sort_keys=True,
    )
    for forbidden in (
        "/fixture/private",
        "sk-fixture-secret",
        "Bearer fixture-token",
        "provider_internal_trace",
    ):
        _expect(forbidden not in combined, f"redaction failed for {forbidden}")

    return {
        "enabled": selection.enabled,
        "transport": selection.transport,
        "mounted": selection.mounted,
        "tool_names": list(tool_names),
        "denied_tool_codes": denied_results,
        "happy_tools_executed": [name for name in tool_names if name != "thr_export"],
        "failure_paths": ["missing-chunk", "schema-invalid", "tenant-denied", "denylisted-tools"],
        "caps_observed": {
            "top_k": query_payload["caps"]["top_k"],
            "chunk_bytes": get_payload["caps"]["max_bytes"],
            "graph_depth": graph_payload["caps"]["depth"],
        },
        "redaction_checked": True,
    }


async def _chunk_reader(tenant_id: str, chunk_id: str) -> dict[str, Any] | None:
    _expect(tenant_id == FIXTURE_TENANT_ID, "chunk reader tenant mismatch")
    if chunk_id == "missing-chunk":
        return None
    text = {
        FIXTURE_CHUNK_ID: "Fixture chunk 001 text from deterministic smoke data.",
        FIXTURE_SECOND_CHUNK_ID: "Fixture chunk 002 text from deterministic smoke data.",
    }.get(chunk_id)
    if text is None:
        return None
    return {
        "chunk_id": chunk_id,
        "document_id": FIXTURE_DOC_ID,
        "text": text,
        "metadata": {
            "source_path": "/fixture/private/source.md",
            "api_key": "sk-fixture-secret",
            "provider_internal_trace": "omit-me",
        },
        "provenance": {"evidence": [{"evidence_id": "mcp-evidence-001"}]},
    }


async def _graph_reader(
    tenant_id: str, entity_id: str, depth: int, max_nodes: int, max_edges: int
) -> dict[str, Any]:
    _expect(tenant_id == FIXTURE_TENANT_ID, "graph reader tenant mismatch")
    _expect(entity_id == "entity-alpha", "graph entity mismatch")
    _expect(depth == 1, "graph depth was not capped before reader")
    return {
        "nodes": [{"id": "entity-alpha"}, {"id": "entity-beta"}, {"id": "entity-gamma"}],
        "edges": [{"id": "edge-1"}, {"id": "edge-2"}, {"id": "edge-3"}],
        "warnings": [{"secret_token": "raw-token"}],
    }


async def _provenance_reader(tenant_id: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
    _expect(tenant_id == FIXTURE_TENANT_ID, "provenance tenant mismatch")
    return {
        "status": "consistent",
        "checks": [{"kind": "chunk", "id": arguments.get("chunk_id"), "present": True}],
        "warnings": [],
    }


async def _eval_reader(tenant_id: str, gate_name: str | None) -> dict[str, Any]:
    _expect(tenant_id == FIXTURE_TENANT_ID, "eval tenant mismatch")
    return {
        "gates": [{"name": gate_name or "retrieval_quality", "status": "passing"}],
        "computed_at": "2026-05-06T00:00:00+00:00",
    }


async def _ingestion_reader(
    tenant_id: str, job_id: str | None, document_id: str | None
) -> dict[str, Any]:
    _expect(tenant_id == FIXTURE_TENANT_ID, "ingestion tenant mismatch")
    return {
        "jobs": [{"job_id": job_id or "mcp-job-001", "status": "completed"}],
        "documents": [{"document_id": document_id or FIXTURE_DOC_ID, "status": "completed"}],
    }


def _search_result(chunk_id: str, text: str, channel: SearchChannel) -> SearchResult:
    return SearchResult(
        chunk_id=UUID("11111111-3700-4000-8000-000000000001")
        if chunk_id == FIXTURE_CHUNK_ID
        else UUID("11111111-3700-4000-8000-000000000002"),
        document_id=UUID("11111111-3700-4000-8000-000000000010"),
        text=text,
        source_channel=channel,
        final_score=0.9,
        metadata={"source_path": "/fixture/private/source.md", "api_key": "sk-fixture-secret"},
    )


def _fixture_config() -> RAGConfig:
    return RAGConfig(
        default_tenant_id=FIXTURE_TENANT_ID,
        rag_mcp_enabled=True,
        rag_mcp_max_top_k=2,
        rag_mcp_max_chunk_bytes=24,
        rag_mcp_max_multi_get_count=3,
        rag_mcp_max_graph_depth=1,
        rag_mcp_max_graph_nodes=2,
        rag_mcp_max_graph_edges=2,
        rag_mcp_timeout_ms=1000,
        rag_mcp_max_response_bytes=20_000,
        rag_lexical_enabled=False,
        rag_semantic_enabled=False,
        rag_graph_enabled=True,
    )


def _claims() -> MCPSessionClaims:
    return MCPSessionClaims(
        subject_id="mcp-fixture-subject", allowed_tenant_ids=(FIXTURE_TENANT_ID,)
    )


def _expected_tool_names() -> tuple[str, ...]:
    return (
        "thr_query",
        "thr_get_chunk",
        "thr_get_chunk_image",
        "thr_multi_get",
        "thr_graph_neighbors",
        "thr_schema_validate",
        "thr_provenance_check",
        "thr_eval_gate_status",
        "thr_ingestion_status",
        "thr_health",
        "thr_metrics",
        "thr_export",
    )


def _error_code(payload: Mapping[str, Any]) -> str:
    error = payload.get("error")
    if isinstance(error, Mapping):
        return str(error.get("code"))
    return ""


def _expect(condition: bool, message: str) -> None:
    if not condition:
        raise SmokeError(message)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("all", "disabled-default", "fixture-enabled"),
        default="all",
        help="Smoke mode to execute.",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    try:
        summary = asyncio.run(run_smoke(args.mode))
    except SmokeError as exc:
        payload = {"status": "failed", "reason": str(exc)}
        print(json.dumps(payload, indent=2, sort_keys=True) if args.json else payload)
        return 1

    payload = {"status": "passed", **summary}
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"MCP smoke passed: {', '.join(payload['checks'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

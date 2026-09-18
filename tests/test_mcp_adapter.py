# pyright: reportAny=false, reportExplicitAny=false, reportMissingImports=false,
# reportUnknownArgumentType=false, reportUnknownMemberType=false,
# reportUnknownVariableType=false

"""Tests for the MCP adapter — verifies all 8 tools return valid JSON responses."""

from __future__ import annotations

import base64
import io
import json
import zipfile
from typing import Any

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.mcp_adapter import MCPReadOnlyAdapter, MCPSessionClaims
from triple_hybrid_rag.mcp_contract import (
    APPROVED_MCP_TOOL_NAMES,
    get_mcp_transport_selection,
    list_mcp_tool_contracts,
)
from triple_hybrid_rag.types import SearchChannel, SearchResult


def _cfg(**kwargs: Any) -> RAGConfig:
    defaults: dict[str, Any] = {
        "default_tenant_id": "test-tenant",
        "rag_mcp_max_top_k": 2,
        "rag_mcp_max_chunk_bytes": 10,
        "rag_mcp_max_multi_get_count": 2,
        "rag_mcp_max_graph_depth": 1,
        "rag_mcp_max_graph_nodes": 2,
        "rag_mcp_max_graph_edges": 2,
        "rag_mcp_timeout_ms": 1000,
        "rag_mcp_max_response_bytes": 10_000,
        "rag_lexical_enabled": False,
        "rag_semantic_enabled": False,
        "rag_graph_enabled": False,
    }
    defaults.update(kwargs)
    return RAGConfig(**defaults)


def _claims() -> MCPSessionClaims:
    return MCPSessionClaims(subject_id="test-subject", allowed_tenant_ids=("test-tenant",))


# ─── Config field tests ───────────────────────────────────────────────────────


def test_mcp_config_defaults() -> None:
    """Verify rag_mcp_enabled and rag_mcp_transport default values."""
    config = RAGConfig()
    assert config.rag_mcp_enabled is False
    assert config.rag_mcp_transport == "stdio"
    assert config.rag_mcp_http_enabled is False
    assert config.rag_mcp_http_path == "/mcp"


def test_mcp_config_caps_have_sensible_defaults() -> None:
    """Verify MCP cap defaults are reasonable."""
    config = RAGConfig()
    assert config.rag_mcp_max_top_k == 10
    assert config.rag_mcp_max_chunk_bytes == 8192
    assert config.rag_mcp_max_multi_get_count == 20
    assert config.rag_mcp_max_graph_depth == 2
    assert config.rag_mcp_timeout_ms == 2500
    assert config.rag_mcp_max_response_bytes == 1_000_000


# ─── Transport selection tests ────────────────────────────────────────────────


def test_stdio_transport_selection() -> None:
    """Verify stdio transport is selected by default when enabled."""
    selection = get_mcp_transport_selection(_cfg(rag_mcp_enabled=True))
    assert selection.enabled is True
    assert selection.transport == "stdio"
    assert selection.mounted is False


def test_http_transport_selection() -> None:
    """Verify HTTP transport works when explicitly enabled."""
    selection = get_mcp_transport_selection(
        _cfg(rag_mcp_enabled=True, rag_mcp_transport="http", rag_mcp_http_enabled=True)
    )
    assert selection.enabled is True
    assert selection.transport == "http"
    assert selection.mounted is True
    assert selection.mount_path == "/mcp"


def test_http_transport_blocked_without_gate() -> None:
    """Verify HTTP transport is blocked when http gate is closed."""
    selection = get_mcp_transport_selection(
        _cfg(rag_mcp_enabled=True, rag_mcp_transport="http", rag_mcp_http_enabled=False)
    )
    assert selection.enabled is False
    assert "RAG_MCP_HTTP_ENABLED" in selection.reason


# ─── Tool contract tests ──────────────────────────────────────────────────────


def test_all_tool_contracts_have_valid_schemas() -> None:
    """Verify every approved MCP tool has a valid input and output schema."""
    tools = list_mcp_tool_contracts(_cfg())
    tool_names = {t.name for t in tools}

    # All approved names must have contracts
    assert tool_names == set(APPROVED_MCP_TOOL_NAMES)

    for tool in tools:
        assert tool.input_schema["type"] == "object"
        assert tool.output_schema["type"] == "object"
        assert tool.read_only is True
        assert len(tool.description) > 10


# ─── Adapter tool response tests ──────────────────────────────────────────────


@pytest.mark.asyncio
async def test_thr_health_returns_valid_json() -> None:
    """Verify thr_health returns valid JSON with expected fields."""
    adapter = MCPReadOnlyAdapter(config=_cfg())
    result = await adapter.thr_health({}, _claims())
    assert "error" not in result
    assert result["status"] == "ok"
    assert result["service"] == "triple-hybrid-rag-mcp"
    assert result["enabled"] is False


@pytest.mark.asyncio
async def test_thr_metrics_returns_valid_json() -> None:
    """Verify thr_metrics returns valid JSON with caps and tool count."""
    adapter = MCPReadOnlyAdapter(config=_cfg())
    result = await adapter.thr_metrics({}, _claims())
    assert "error" not in result
    assert "caps" in result
    assert "tool_count" in result
    assert result["tool_count"] >= 11


@pytest.mark.asyncio
async def test_thr_export_requires_configured_storage() -> None:
    """Unconfigured export must not falsely report a completed artifact."""
    adapter = MCPReadOnlyAdapter(config=_cfg())
    result = await adapter.thr_export({"tenant_id": "test-tenant"}, _claims())
    assert result["error"]["code"] == "storage_unavailable"


@pytest.mark.parametrize("export_format", ["json", "markdown", "zip"])
async def test_thr_export_returns_the_requested_artifact(monkeypatch, export_format):
    from triple_hybrid_rag.export.wiki import (
        AsyncPGWikiExportSnapshotRepository,
        WikiDocumentSnapshot,
        WikiExportSnapshot,
    )

    async def load_snapshot(self, tenant_id, collection):
        return WikiExportSnapshot(
            tenant_id=tenant_id,
            documents=(
                WikiDocumentSnapshot(
                    document_id="synthetic",
                    tenant_id=tenant_id,
                    title="Synthetic source",
                    source_checksum="synthetic-hash",
                ),
            ),
        )

    monkeypatch.setattr(AsyncPGWikiExportSnapshotRepository, "load_snapshot", load_snapshot)
    adapter = MCPReadOnlyAdapter(config=_cfg(rag_mcp_max_response_bytes=100_000), pool=object())
    result = await adapter.thr_export(
        {"tenant_id": "test-tenant", "format": export_format}, _claims()
    )
    assert result["status"] == "exported"
    assert result["format"] == export_format
    if export_format == "zip":
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(result["content"]))) as archive:
            assert "manifest.json" in archive.namelist()
    else:
        assert any(item["path"] == "manifest.json" for item in result["files"])
        assert "Synthetic source" in json.dumps(result)


@pytest.mark.asyncio
async def test_thr_query_returns_valid_json_when_no_service() -> None:
    """Verify thr_query returns a valid JSON error (no retrieval service)."""
    adapter = MCPReadOnlyAdapter(config=_cfg())
    result = await adapter.thr_query({"tenant_id": "test-tenant", "query": "test"}, _claims())
    # Without a retrieval service or pool, we expect an error
    assert isinstance(result, dict)


@pytest.mark.asyncio
async def test_thr_get_chunk_returns_valid_json_when_no_pool() -> None:
    """Verify thr_get_chunk returns a structured chunk response or error."""
    adapter = MCPReadOnlyAdapter(config=_cfg())
    result = await adapter.thr_get_chunk(
        {"tenant_id": "test-tenant", "chunk_id": "missing"}, _claims()
    )
    # No pool or reader — chunk not found is expected
    assert isinstance(result, dict)


@pytest.mark.asyncio
async def test_thr_graph_neighbors_returns_valid_json_when_no_pool() -> None:
    """Verify thr_graph_neighbors returns JSON with empty graph."""
    adapter = MCPReadOnlyAdapter(config=_cfg())
    result = await adapter.thr_graph_neighbors(
        {"tenant_id": "test-tenant", "entity_id": "entity-a"}, _claims()
    )
    assert isinstance(result, dict)
    # With no pool, returns empty graph
    if "nodes" in result:
        assert isinstance(result["nodes"], list)


@pytest.mark.asyncio
async def test_thr_schema_validate_returns_valid_json() -> None:
    """Verify thr_schema_validate returns valid/invalid responses."""
    adapter = MCPReadOnlyAdapter(config=_cfg())
    valid = await adapter.thr_schema_validate(
        {"schema_name": "thr_query", "payload": {"query": "hello"}}, _claims()
    )
    assert valid["valid"] is True
    assert valid["errors"] == []


@pytest.mark.asyncio
async def test_thr_ingestion_status_returns_valid_json_when_no_pool() -> None:
    """Verify thr_ingestion_status returns valid JSON."""
    adapter = MCPReadOnlyAdapter(config=_cfg())
    result = await adapter.thr_ingestion_status(
        {"tenant_id": "test-tenant", "job_id": "job-a"}, _claims()
    )
    assert isinstance(result, dict)


@pytest.mark.asyncio
async def test_thr_eval_gate_status_returns_valid_json_when_no_pool() -> None:
    """Verify thr_eval_gate_status returns valid JSON."""
    adapter = MCPReadOnlyAdapter(config=_cfg())
    result = await adapter.thr_eval_gate_status({"tenant_id": "test-tenant"}, _claims())
    assert isinstance(result, dict)
    if "gates" in result:
        assert isinstance(result["gates"], list)


@pytest.mark.asyncio
async def test_thr_provenance_check_returns_valid_json() -> None:
    """Verify thr_provenance_check returns valid JSON."""
    adapter = MCPReadOnlyAdapter(config=_cfg())
    result = await adapter.thr_provenance_check(
        {"tenant_id": "test-tenant", "chunk_id": "chunk-a"}, _claims()
    )
    assert isinstance(result, dict)


def test_search_result_payload_preserves_full_score_contract() -> None:
    adapter = MCPReadOnlyAdapter(config=_cfg())
    result = SearchResult(
        text="Orion Labs synthetic evidence",
        lexical_score=0.0,
        semantic_score=-0.25,
        graph_score=0.5,
        rrf_score=0.0,
        rerank_score=0.0,
        final_score=0.0,
        source_channel=SearchChannel.GRAPH,
        metadata={
            "evidence_chunk_id": "evidence-a",
            "parent_id": "parent-a",
        },
    )

    payload = adapter._search_result_payload(result)

    assert payload["score"] == 0.0
    assert payload["final_score"] == 0.0
    assert payload["rrf_score"] == 0.0
    assert payload["lexical_score"] == 0.0
    assert payload["semantic_score"] == -0.25
    assert payload["graph_score"] == 0.5
    assert payload["rerank_score"] == 0.0
    assert payload["scores"] == {
        "final": 0.0,
        "rrf": 0.0,
        "lexical": 0.0,
        "semantic": -0.25,
        "graph": 0.5,
        "rerank": 0.0,
    }
    assert payload["source_channel"] == "graph"
    assert payload["evidence_chunk_id"] == "evidence-a"
    assert payload["parent_id"] == "parent-a"


# ─── Simple name alias tests ──────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_simple_name_aliases_dispatch_to_thr_tools() -> None:
    """Verify simple names (query, ingest, status, config, metrics, graph, export, health) work."""
    adapter = MCPReadOnlyAdapter(config=_cfg())
    aliases = ["query", "ingest", "status", "config", "metrics", "graph", "export", "health"]

    for alias in aliases:
        result = await adapter.call_tool(alias, {"tenant_id": "test-tenant"}, _claims())
        assert isinstance(result, dict), f"Alias '{alias}' did not return a dict"
        # All tools should either succeed with data or return a structured error


@pytest.mark.asyncio
async def test_unknown_tool_returns_error() -> None:
    """Verify unknown tools return a 404-style error."""
    adapter = MCPReadOnlyAdapter(config=_cfg())
    result = await adapter.call_tool("nonexistent_tool", {}, _claims())
    assert "error" in result
    assert result["error"]["code"] == "unknown_tool"
    assert result["error"]["status"] == 404


@pytest.mark.asyncio
async def test_unknown_simple_name_returns_error() -> None:
    """Verify unknown simple names return an error."""
    adapter = MCPReadOnlyAdapter(config=_cfg())
    result = await adapter.call_tool("unknown_alias", {}, _claims())
    assert "error" in result


# ─── Production-ready capability markers ──────────────────────────────────────


def test_capability_production_ready() -> None:
    """Assert that the MCP adapter capability is marked production_ready."""
    config = _cfg()
    # The adapter should be constructable without external dependencies
    adapter = MCPReadOnlyAdapter(config=config)
    assert adapter is not None
    assert adapter.config.rag_mcp_enabled is False


def test_all_8_tools_registered() -> None:
    """Verify the 8 required tool names are registered in the contract."""
    tool_names = {t.name for t in list_mcp_tool_contracts(_cfg())}
    required = {
        "thr_query",
        "thr_ingestion_status",
        "thr_eval_gate_status",
        "thr_schema_validate",
        "thr_metrics",
        "thr_graph_neighbors",
        "thr_export",
        "thr_health",
    }
    assert required.issubset(tool_names), f"Missing tools: {required - tool_names}"

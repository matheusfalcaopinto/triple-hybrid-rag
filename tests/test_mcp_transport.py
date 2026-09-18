"""Real SDK HTTP protocol tests without live providers or network calls."""

from __future__ import annotations

import json

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.mcp_adapter import MCPReadOnlyAdapter, MCPSessionClaims
from triple_hybrid_rag.mcp_contract import APPROVED_MCP_TOOL_NAMES
from triple_hybrid_rag.mcp_server import mount_http


def test_disabled_mcp_does_not_mount_or_import_sdk():
    app = FastAPI()
    count = len(app.routes)
    assert not mount_http(
        app, adapter_factory=None, resolve_claims=None, config=RAGConfig(_env_file=None)
    )
    assert len(app.routes) == count


def test_real_http_sdk_auth_tenant_and_read_only_contract():
    pytest.importorskip("mcp.server.streamable_http_manager")
    config = RAGConfig(
        _env_file=None, rag_mcp_enabled=True, rag_mcp_http_enabled=True, rag_mcp_transport="http"
    )
    app = FastAPI()

    async def factory():
        return MCPReadOnlyAdapter(config=config)

    async def claims(request):
        if request.cookies.get("test_session") != "synthetic":
            raise HTTPException(401, "Authentication required")
        return MCPSessionClaims(subject_id="verified-user", allowed_tenant_ids=("a",))

    mount_http(app, adapter_factory=factory, resolve_claims=claims, config=config)
    headers = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
    with TestClient(app) as client:
        endpoint = config.rag_mcp_http_path + "/"
        init = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "thr-tests", "version": "1"},
            },
        }
        assert client.post(endpoint, json=init, headers=headers).status_code == 401
        client.cookies.set("test_session", "synthetic")
        response = client.post(endpoint, json=init, headers=headers)
        assert response.status_code == 200, response.text
        assert response.json()["result"]["serverInfo"]["name"] == "triple-hybrid-rag"
        response = client.post(
            endpoint, json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, headers=headers
        )
        tools = response.json()["result"]["tools"]
        assert {tool["name"] for tool in tools} == set(APPROVED_MCP_TOOL_NAMES)
        assert all(tool["annotations"]["readOnlyHint"] for tool in tools)
        response = client.post(
            endpoint,
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "thr_get_chunk",
                    "arguments": {"tenant_id": "b", "chunk_id": "absent"},
                },
            },
            headers=headers,
        )
        result = json.loads(response.json()["result"]["content"][0]["text"])
        assert result["error"]["status"] == 403
        response = client.post(
            endpoint, json=init, headers={**headers, "Origin": "https://untrusted.invalid"}
        )
        assert response.status_code == 403

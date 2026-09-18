"""Optional official MCP transports for the existing read-only tool contracts."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from contextvars import ContextVar
from typing import Any

from triple_hybrid_rag.config import RAGConfig, get_settings
from triple_hybrid_rag.mcp_adapter import MCPReadOnlyAdapter, MCPSessionClaims
from triple_hybrid_rag.mcp_contract import list_mcp_tool_contracts

_CLAIMS: ContextVar[MCPSessionClaims | None] = ContextVar("thr_mcp_claims", default=None)
AdapterFactory = Callable[[], Awaitable[MCPReadOnlyAdapter]]


def create_server(adapter_factory: AdapterFactory, config: RAGConfig) -> Any:
    """Register only declared reads; request arguments never supply permissions."""
    if not config.rag_mcp_enabled:
        raise ValueError("MCP is disabled by rag_mcp_enabled")
    try:
        from mcp.server.lowlevel import Server
        from mcp.types import CallToolResult, ImageContent, TextContent, Tool, ToolAnnotations
    except ImportError as exc:
        raise RuntimeError("MCP transport requires triple-hybrid-rag[mcp]") from exc

    server = Server("triple-hybrid-rag")

    @server.list_tools()
    async def list_tools() -> list[Any]:
        return [
            Tool(
                name=tool.name,
                description=tool.description,
                inputSchema=tool.input_schema,
                annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False),
            )
            for tool in list_mcp_tool_contracts(config)
        ]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict[str, Any]) -> Any:
        claims = _CLAIMS.get()
        if claims is None:
            raise PermissionError("Authenticated MCP session claims are required")
        adapter = await adapter_factory()
        result = await adapter.call_tool(name, arguments, claims)
        return _format_call_tool_result(
            name,
            result,
            call_tool_result_cls=CallToolResult,
            text_content_cls=TextContent,
            image_content_cls=ImageContent,
        )

    return server


def _format_call_tool_result(
    name: str,
    result: dict[str, Any],
    *,
    call_tool_result_cls: type[Any],
    text_content_cls: type[Any],
    image_content_cls: type[Any],
) -> Any:
    if name == "thr_get_chunk_image" and "error" not in result:
        image_base64 = result.get("image_base64")
        mime_type = result.get("mime_type")
        metadata = {key: value for key, value in result.items() if key != "image_base64"}
        if isinstance(image_base64, str) and isinstance(mime_type, str):
            return call_tool_result_cls(
                content=[
                    text_content_cls(type="text", text=json.dumps(metadata, default=str)),
                    image_content_cls(type="image", data=image_base64, mimeType=mime_type),
                ],
                isError=False,
            )
    return call_tool_result_cls(
        content=[text_content_cls(type="text", text=json.dumps(result, default=str))],
        isError="error" in result,
    )


def mount_http(
    app: Any,
    *,
    adapter_factory: AdapterFactory,
    resolve_claims: Callable[[Any], Awaitable[MCPSessionClaims]],
    config: RAGConfig,
) -> bool:
    """Mount authenticated stateless HTTP with the parent application's lifespan."""
    if not (config.rag_mcp_enabled and config.rag_mcp_http_enabled):
        return False
    if config.rag_mcp_transport != "http":
        return False
    server = create_server(adapter_factory, config)
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
    from starlette.exceptions import HTTPException
    from starlette.requests import Request
    from starlette.responses import JSONResponse
    from starlette.routing import Mount

    manager = StreamableHTTPSessionManager(server, stateless=True, json_response=True)
    prior_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(application: Any):
        async with prior_lifespan(application) as state, manager.run():
            yield state

    async def transport(scope: Any, receive: Any, send: Any) -> None:
        request = Request(scope, receive)
        origin = request.headers.get("origin")
        if origin and origin.rstrip("/") != str(request.base_url).rstrip("/"):
            await JSONResponse({"detail": "Cross-origin MCP requests are denied"}, 403)(
                scope, receive, send
            )
            return
        try:
            claims = await resolve_claims(request)
        except HTTPException as exc:
            await JSONResponse({"detail": exc.detail}, exc.status_code)(scope, receive, send)
            return
        token = _CLAIMS.set(claims)
        try:
            await manager.handle_request(scope, receive, send)
        finally:
            _CLAIMS.reset(token)

    app.router.lifespan_context = lifespan
    app.router.routes.append(Mount(config.rag_mcp_http_path.rstrip("/"), app=transport))
    return True


async def serve_stdio(tenant_id: str) -> None:
    """Run for the local operator's explicitly selected tenant and configured role."""
    import asyncpg

    from triple_hybrid_rag.policy import TenantPolicyService
    from triple_hybrid_rag.tenant import TenantService

    try:
        from mcp.server.stdio import stdio_server
    except ImportError as exc:
        raise RuntimeError("MCP transport requires triple-hybrid-rag[mcp]") from exc

    config = get_settings()
    if config.rag_mcp_transport != "stdio":
        raise ValueError("Set rag_mcp_transport=stdio for this entrypoint")
    pool = await asyncpg.create_pool(str(config.database_url), min_size=1, max_size=5)
    try:
        policy = TenantPolicyService(tenant_service=TenantService(pool, config), config=config)

        async def adapter_factory() -> MCPReadOnlyAdapter:
            return MCPReadOnlyAdapter(config=config, pool=pool, policy_service=policy)

        server = create_server(adapter_factory, config)
        token = _CLAIMS.set(
            MCPSessionClaims(subject_id="local-operator", allowed_tenant_ids=(tenant_id,))
        )
        try:
            async with stdio_server() as (reader, writer):
                await server.run(reader, writer, server.create_initialization_options())
        finally:
            _CLAIMS.reset(token)
    finally:
        await pool.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="thr-mcp", description="Run read-only MCP over stdio")
    parser.add_argument("--tenant", required=True)
    args = parser.parse_args(argv)
    asyncio.run(serve_stdio(args.tenant))
    return 0

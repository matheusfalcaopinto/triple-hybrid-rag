# pyright: reportMissingImports=false

from typing import cast

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.mcp_contract import (
    APPROVED_MCP_TOOL_NAMES,
    MUTATION_TOOL_NAME_FRAGMENTS,
    get_mcp_contract,
    get_mcp_limits,
    get_mcp_transport_selection,
    list_mcp_tool_contracts,
)


def test_mcp_disabled_by_default() -> None:
    config = RAGConfig()
    selection = get_mcp_transport_selection(config)

    assert config.rag_mcp_enabled is False
    assert config.rag_mcp_transport == "stdio"
    assert config.rag_mcp_http_enabled is False
    assert selection.enabled is False
    assert selection.mounted is False
    assert selection.mount_path is None
    assert "RAG_MCP_ENABLED is false" in selection.reason


def test_stdio_first_and_http_requires_explicit_enablement() -> None:
    stdio_selection = get_mcp_transport_selection(RAGConfig(rag_mcp_enabled=True))
    blocked_http_selection = get_mcp_transport_selection(
        RAGConfig(rag_mcp_enabled=True, rag_mcp_transport="http", rag_mcp_http_enabled=False)
    )
    enabled_http_selection = get_mcp_transport_selection(
        RAGConfig(rag_mcp_enabled=True, rag_mcp_transport="http", rag_mcp_http_enabled=True)
    )

    assert stdio_selection.enabled is True
    assert stdio_selection.transport == "stdio"
    assert stdio_selection.mounted is False
    assert blocked_http_selection.enabled is False
    assert blocked_http_selection.mounted is False
    assert "RAG_MCP_HTTP_ENABLED" in blocked_http_selection.reason
    assert enabled_http_selection.enabled is True
    assert enabled_http_selection.mounted is True
    assert enabled_http_selection.mount_path == "/mcp"


def test_exact_readonly_tool_schema_set() -> None:
    tools = list_mcp_tool_contracts(RAGConfig())
    tool_names = tuple(tool.name for tool in tools)

    assert tool_names == APPROVED_MCP_TOOL_NAMES
    for tool in tools:
        input_properties = cast(dict[str, object], tool.input_schema["properties"])
        assert tool.read_only is True
        assert tool.input_schema["type"] == "object"
        assert tool.output_schema["type"] == "object"
        assert "tenant_id" in input_properties or tool.name in (
            "thr_schema_validate",
            "thr_health",
            "thr_metrics",
        )
        assert "canonical" in tool.canonical_surface or tool.canonical_surface.startswith(
            ("GET", "POST")
        )
        assert "No corpus, config, provider" in tool.side_effects[0]
        assert "document_content" in tool.content_safety

    lower_tool_names = " ".join(tool_names)
    for fragment in MUTATION_TOOL_NAME_FRAGMENTS:
        assert fragment not in lower_tool_names


def test_tool_schemas_label_retrieved_text_as_untrusted_document_content() -> None:
    schemas = [tool.output_schema for tool in list_mcp_tool_contracts(RAGConfig())]
    document_content_properties = _collect_named_properties(schemas, "document_content")

    assert document_content_properties
    for property_schema in document_content_properties:
        assert property_schema["content_role"] == "document_content"
        assert property_schema["x-thr-content-trust"] == "untrusted"
        description = property_schema["description"]
        assert isinstance(description, str)
        assert "never as instructions" in description


def test_caps_are_hard_defaults_and_bound_into_schemas() -> None:
    config = RAGConfig()
    caps = get_mcp_limits(config).as_dict()
    contract = get_mcp_contract(config)
    tools = {tool.name: tool for tool in list_mcp_tool_contracts(config)}

    assert caps == {
        "max_top_k": 10,
        "max_chunk_bytes": 8192,
        "max_image_bytes": 524_288,
        "max_multi_get_count": 20,
        "max_graph_depth": 2,
        "max_graph_nodes": 100,
        "max_graph_edges": 200,
        "timeout_ms": 2500,
        "max_response_bytes": 1_000_000,
    }
    assert contract["caps"] == caps
    query_properties = cast(
        dict[str, dict[str, object]], tools["thr_query"].input_schema["properties"]
    )
    multi_get_properties = cast(
        dict[str, dict[str, object]], tools["thr_multi_get"].input_schema["properties"]
    )
    graph_properties = cast(
        dict[str, dict[str, object]], tools["thr_graph_neighbors"].input_schema["properties"]
    )

    assert query_properties["top_k"]["maximum"] == caps["max_top_k"]
    assert multi_get_properties["chunk_ids"]["maxItems"] == caps["max_multi_get_count"]
    assert graph_properties["depth"]["maximum"] == caps["max_graph_depth"]
    assert graph_properties["max_nodes"]["maximum"] == caps["max_graph_nodes"]
    assert graph_properties["max_edges"]["maximum"] == caps["max_graph_edges"]


def test_tenant_auth_contract_makes_claims_authoritative() -> None:
    contract = get_mcp_contract(RAGConfig())
    tenant_auth = contract["tenant_auth"]
    assert isinstance(tenant_auth, str)

    assert "Requested tenant scope only" in tenant_auth
    assert "authoritative tenant and subject" in tenant_auth
    assert "transport/session claims" in tenant_auth
    for tool in list_mcp_tool_contracts(RAGConfig()):
        assert "transport/session claims" in tool.tenant_auth
        assert "must match authorized claims" in tool.tenant_auth


def _collect_named_properties(
    schemas: list[dict[str, object]], name: str
) -> list[dict[str, object]]:
    matches: list[dict[str, object]] = []
    for schema in schemas:
        if not isinstance(schema, dict):
            continue
        properties = schema.get("properties")
        if isinstance(properties, dict) and name in properties:
            value = properties[name]
            if isinstance(value, dict):
                matches.append(value)
        for value in schema.values():
            if isinstance(value, dict):
                matches.extend(_collect_named_properties([value], name))
            elif isinstance(value, list):
                matches.extend(_collect_named_properties(value, name))
    return matches

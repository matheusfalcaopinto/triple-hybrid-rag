from __future__ import annotations

from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

from triple_hybrid_rag.agents.tool_registry import ToolRegistry
from triple_hybrid_rag.api.agent_tools import (
    AuthorizedToolRegistryContext,
    build_agent_tools_router,
)


def _client(*, enabled: bool = True) -> TestClient:
    registry = ToolRegistry(agent_tool_assignments={"search": ("search",)})

    def no_execution(_: str) -> None:
        raise AssertionError("Discovery must never execute a handler")

    registry.register(
        name="search",
        description="Search the current tenant corpus",
        category="search",
        parameters_schema={
            "type": "object",
            "properties": {"input": {"type": "string"}},
            "required": ["input"],
        },
        handler=no_execution,
        metadata={"api_key": "must-not-be-serialized"},
    )
    registry.register(
        name="visual",
        description="Extract visual evidence",
        category="retrieval",
        parameters_schema={"type": "object"},
        handler=no_execution,
        metadata={"available": False, "unavailable_reason": "visual_provider_unavailable"},
    )

    async def authorize(request: Request, collection: str) -> AuthorizedToolRegistryContext:
        if request.headers.get("Authorization") != "Bearer test-member-a":
            raise HTTPException(status_code=401)
        tenant = request.headers.get("X-Tenant-ID", "tenant-a")
        if tenant != "tenant-a" or collection == "denied":
            raise HTTPException(status_code=403)
        return AuthorizedToolRegistryContext(tenant, "member-a", registry, enabled)

    app = FastAPI()
    app.include_router(build_agent_tools_router(authorize))
    return TestClient(app)


def test_tools_expose_real_schemas_and_availability_without_handler_or_secrets() -> None:
    response = _client().get("/v1/agents/tools", headers={"Authorization": "Bearer test-member-a"})
    assert response.status_code == 200
    assert response.json()["tenant_id"] == "tenant-a"
    search, visual = response.json()["tools"]
    assert search["schema"]["required"] == ["input"]
    assert search["available"] is True
    assert visual["available"] is False
    assert visual["unavailable_reason"] == "visual_provider_unavailable"
    assert "api_key" not in response.text and "must-not-be" not in response.text


def test_flag_off_and_agent_visibility_are_reflected_in_discovery() -> None:
    response = _client(enabled=False).get(
        "/v1/agents/tools?agent_id=search", headers={"Authorization": "Bearer test-member-a"}
    )
    assert len(response.json()["tools"]) == 1
    tool = response.json()["tools"][0]
    assert tool["policy"]["enabled"] is False
    assert tool["unavailable_reason"] == "agent_disabled"


def test_discovery_uses_authorized_tenant_and_collection() -> None:
    client = _client()
    assert client.get("/v1/agents/tools").status_code == 401
    headers = {"Authorization": "Bearer test-member-a", "X-Tenant-ID": "tenant-b"}
    assert client.get("/v1/agents/tools", headers=headers).status_code == 403
    headers["X-Tenant-ID"] = "tenant-a"
    assert client.get("/v1/agents/tools?collection=denied", headers=headers).status_code == 403
    assert client.get("/v1/agents/tools?collection=", headers=headers).status_code == 422

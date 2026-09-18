from __future__ import annotations

import importlib.util
import sys
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType
from typing import Any, cast

from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

from triple_hybrid_rag.agents.dual_platform import DualPlatformExecutor
from triple_hybrid_rag.api.dual_platform import (
    AuthorizedDualPlatformContext,
    build_dual_platform_router,
)
from triple_hybrid_rag.api.workforce import AuthorizedWorkforceContext
from triple_hybrid_rag.config import RAGConfig


def _config(enabled: bool = True) -> RAGConfig:
    return cast(
        RAGConfig,
        cast(Any, RAGConfig)(
            _env_file=None,
            rag_config_toml_path="",
            rag_agentic_rag_enabled=enabled,
        ),
    )


def _executor() -> DualPlatformExecutor:
    async def chat_handler(task: Any, context: Any) -> Mapping[str, Any]:
        context.log("chat dispatched")
        context.remember("seen_payload", task.payload)
        return {"output": f"chat:{task.objective}", "metadata": {"handler": "chat"}}

    async def ticket_handler(task: Any, context: Any) -> Mapping[str, Any]:
        context.log("ticket dispatched")
        context.remember("seen_payload", task.payload)
        return {"output": f"ticket:{task.objective}", "metadata": {"handler": "ticket"}}

    return DualPlatformExecutor({"chat": chat_handler, "ticket": ticket_handler})


def _client(
    *,
    executor: DualPlatformExecutor | None = None,
    enabled: bool = True,
    tenant_id: str = "tenant-a",
    subject_id: str = "subject-a",
) -> TestClient:
    app = FastAPI()

    def authorize(_request: Request) -> AuthorizedDualPlatformContext:
        return AuthorizedDualPlatformContext(
            config=_config(enabled),
            tenant_id=tenant_id,
            subject_id=subject_id,
            executor=executor,
        )

    app.include_router(build_dual_platform_router(authorize))
    return TestClient(app)


def test_request_metadata_cannot_override_authorized_runtime_dependencies() -> None:
    app = FastAPI()
    provider_factory = object()
    checkpoint_store = object()
    seen: dict[str, Any] = {}

    def executor_factory(**kwargs: Any) -> DualPlatformExecutor:
        seen.update(kwargs["metadata"])
        return _executor()

    def authorize(_request: Request) -> AuthorizedDualPlatformContext:
        return AuthorizedDualPlatformContext(
            config=_config(),
            tenant_id="tenant-a",
            subject_id="subject-a",
            executor_factory=executor_factory,
            metadata={
                "llm_provider_factory": provider_factory,
                "checkpoint_store": checkpoint_store,
            },
        )

    app.include_router(build_dual_platform_router(authorize))
    request_metadata = {
        "llm_provider_factory": "attacker-value",
        "checkpoint_store": "attacker-store",
        "capability_gate": {"pass": True},
    }
    response = TestClient(app).post(
        "/v1/agents/dual-platform/runs",
        json={
            "tasks": [{"task_id": "task-1", "platform": "chat", "objective": "test"}],
            "metadata": request_metadata,
        },
    )
    assert response.status_code == 201
    assert seen["llm_provider_factory"] is provider_factory
    assert seen["checkpoint_store"] is checkpoint_store
    assert "capability_gate" not in seen
    assert seen["request_metadata"] == request_metadata


def test_dual_platform_api_executes_registered_handlers_with_server_tenant() -> None:
    client = _client(executor=_executor(), tenant_id="tenant-server")

    response = client.post(
        "/v1/agents/dual-platform/runs",
        json={
            "metadata": {"request_id": "req-1"},
            "tasks": [
                {
                    "task_id": "task-chat",
                    "platform": "chat",
                    "objective": "summarize",
                    "payload": {"input": "alpha"},
                    "metadata": {"priority": "high"},
                },
                {
                    "task_id": "task-ticket",
                    "platform": "ticket",
                    "objective": "summarize",
                    "payload": {"input": "beta"},
                },
            ],
        },
    )

    assert response.status_code == 201, response.text
    payload = response.json()
    assert payload["tenant_id"] == "tenant-server"
    assert payload["subject_id"] == "subject-a"
    result = payload["result"]
    assert result["success"] is True
    assert [item["platform"] for item in result["results"]] == ["chat", "ticket"]
    assert [item["tenant_id"] for item in result["results"]] == [
        "tenant-server",
        "tenant-server",
    ]
    assert [item["output"] for item in result["results"]] == [
        "chat:summarize",
        "ticket:summarize",
    ]
    assert result["memory_entries"][0]["tenant_id"] == "tenant-server"
    assert result["log_entries"][0]["message"] == "chat dispatched"


def test_dual_platform_api_rejects_unknown_platform_and_missing_handlers() -> None:
    unknown = _client(executor=_executor()).post(
        "/v1/agents/dual-platform/runs",
        json={"tasks": [{"task_id": "task-1", "platform": "email", "objective": "send"}]},
    )
    assert unknown.status_code == 422
    assert unknown.json()["detail"]["reason"] == "unknown_platform"

    missing = _client().post(
        "/v1/agents/dual-platform/runs",
        json={"tasks": [{"task_id": "task-1", "platform": "email", "objective": "send"}]},
    )
    assert missing.status_code == 503
    assert missing.json()["detail"]["reason"] == "dual_platform_handlers_unavailable"


def test_dual_platform_api_rejects_client_tenant_and_disabled_runtime() -> None:
    client = _client(executor=_executor(), enabled=False)

    disabled = client.post(
        "/v1/agents/dual-platform/runs",
        json={"tasks": [{"task_id": "task-1", "platform": "chat", "objective": "send"}]},
    )
    assert disabled.status_code == 403
    assert disabled.json()["detail"] == {"reason": "agentic_runtime_disabled"}

    extra_tenant = _client(executor=_executor()).post(
        "/v1/agents/dual-platform/runs",
        json={
            "tasks": [
                {
                    "task_id": "task-1",
                    "platform": "chat",
                    "objective": "send",
                    "tenant_id": "tenant-b",
                }
            ]
        },
    )
    assert extra_tenant.status_code == 422
    assert "Extra inputs are not permitted" in extra_tenant.text


def test_dual_platform_api_lists_registered_platforms_without_execution() -> None:
    response = _client(executor=_executor()).get("/v1/agents/dual-platform/platforms")

    assert response.status_code == 200
    assert response.json()["platforms"] == ["chat", "ticket"]
    assert response.json()["enabled"] is True


def _load_dashboard_main() -> ModuleType:
    module_path = Path(__file__).resolve().parents[1] / "dashboard" / "backend" / "main.py"
    module_name = "dashboard_backend_dual_platform_under_test"
    sys.modules.pop(module_name, None)
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.app.state.allow_header_auth_fallback = True
    return module


def test_dashboard_main_mounts_dual_platform_openapi_and_authorizes_execution(
    monkeypatch: Any,
) -> None:
    dashboard_main = _load_dashboard_main()
    dashboard_main.app.state.dual_platform_executor = _executor()

    async def authorize_workforce(request: Request) -> AuthorizedWorkforceContext:
        if request.headers.get("Authorization") != "Bearer member-a":
            raise HTTPException(status_code=401)
        request.state.auth_user = type(
            "User",
            (),
            {
                "user_id": "subject-a",
                "roles": ("member",),
                "is_admin": False,
                "session_id": "session-a",
            },
        )()
        return AuthorizedWorkforceContext(
            config=_config(True),
            tenant_id="tenant-a",
            subject_id="subject-a",
            pool=object(),
            provider_metadata={"source": "test"},
        )

    monkeypatch.setattr(dashboard_main, "_authorize_workforce_request", authorize_workforce)
    dashboard_main.app.openapi_schema = None
    schema = dashboard_main.app.openapi()
    assert "/v1/agents/dual-platform/platforms" in schema["paths"]
    assert "/v1/agents/dual-platform/runs" in schema["paths"]

    client = TestClient(dashboard_main.app)
    assert client.get("/v1/agents/dual-platform/platforms").status_code == 401
    response = client.post(
        "/v1/agents/dual-platform/runs",
        headers={"Authorization": "Bearer member-a"},
        json={"tasks": [{"task_id": "task-1", "platform": "chat", "objective": "run"}]},
    )
    assert response.status_code == 201, response.text
    assert response.json()["tenant_id"] == "tenant-a"
    assert response.json()["result"]["results"][0]["output"] == "chat:run"


class FakePool:
    def acquire(self) -> None:
        return None


class FakeLLMProvider:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def generate(self, prompt: str, **_kwargs: Any) -> str:
        self.prompts.append(prompt)
        if "Observation:" in prompt:
            return "Final Answer: code review completed from tool evidence"
        return "Thought: inspect code\nAction: code_review\nAction Input: def ok():\n    return 1"


async def test_dashboard_default_dual_platform_executor_uses_workforce_runtime(
    monkeypatch: Any,
) -> None:
    dashboard_main = _load_dashboard_main()
    provider = FakeLLMProvider()

    async def authorize_workforce(request: Request) -> AuthorizedWorkforceContext:
        if request.headers.get("Authorization") != "Bearer member-a":
            raise HTTPException(status_code=401)
        request.state.auth_user = type(
            "User",
            (),
            {
                "user_id": "subject-a",
                "roles": ("member",),
                "is_admin": False,
                "session_id": "session-a",
            },
        )()
        return AuthorizedWorkforceContext(
            config=cast(
                RAGConfig,
                cast(Any, RAGConfig)(
                    _env_file=None,
                    rag_config_toml_path="",
                    rag_agentic_rag_enabled=True,
                    rag_agentic_rag_checkpointing_enabled=False,
                    rag_runtime_max_agent_steps=3,
                    rag_runtime_max_llm_calls=3,
                    rag_runtime_max_api_calls=3,
                    rag_runtime_max_latency_ms=5000,
                ),
            ),
            tenant_id="tenant-a",
            subject_id="subject-a",
            pool=FakePool(),
            collection="general",
            provider_metadata={"llm_provider_factory": lambda **_kwargs: provider},
        )

    monkeypatch.setattr(dashboard_main, "_authorize_workforce_request", authorize_workforce)
    response = TestClient(dashboard_main.app).post(
        "/v1/agents/dual-platform/runs",
        headers={"Authorization": "Bearer member-a"},
        json={
            "tasks": [
                {
                    "task_id": "task-code",
                    "platform": "code",
                    "objective": "Review code safely",
                    "payload": {"code": "def ok():\n    return 1"},
                }
            ]
        },
    )

    assert response.status_code == 201, response.text
    payload = response.json()
    result = payload["result"]
    item = result["results"][0]
    assert result["success"] is True
    assert item["platform"] == "code"
    assert item["tenant_id"] == "tenant-a"
    assert item["output"] == "code review completed from tool evidence"
    assert item["metadata"]["runtime_source"] == "dashboard_workforce_runtime"
    workforce = item["metadata"]["workforce_run"]
    assert workforce["metadata"]["llm_calls"] == 2
    assert workforce["metadata"]["tool_calls"] == 1
    assert workforce["results"][0]["tool_names"] == ["code_review"]
    assert result["memory_entries"][0]["key"] == "workforce_result"
    assert provider.prompts

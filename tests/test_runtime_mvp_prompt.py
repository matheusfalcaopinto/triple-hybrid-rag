from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from voice_agent import config
from voice_agent.context import CustomerContext, build_system_prompt_with_context
from voice_agent.runtime_profiles import BASELINE_PROFILE, load_runtime_profile
from voice_agent.tools import get_tool_handlers
from voice_agent.tools.policy import build_runtime_context
from voice_agent.tools.server import MCPToolsServer


def test_profile_routes_candidate_and_baseline_keeps_configured_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = config.Settings()
    monkeypatch.setattr(config, "RUNTIME_PROFILE", load_runtime_profile("mvp-core"))
    monkeypatch.setattr(settings, "runtime_profile_id", "mvp-core")

    expected_prompt = settings.prompts_dir / "runtime_mvp_core.md"
    assert settings.system_prompt_path == expected_prompt
    assert settings.get_system_prompt() == expected_prompt.read_text(encoding="utf-8")

    monkeypatch.setattr(config, "RUNTIME_PROFILE", BASELINE_PROFILE)
    monkeypatch.setattr(settings, "runtime_profile_id", "baseline")
    assert settings.system_prompt_path == settings.prompts_dir / settings.custom_prompt_file


def test_required_behavior_context_and_stable_prefix_are_preserved() -> None:
    base_prompt = Path("prompts/runtime_mvp_core.md").read_text(encoding="utf-8")
    customer = CustomerContext(
        customer_id="cust-42",
        name="Pessoa",
        facts=[{"fact_type": "preference", "fact_value": "retorno breve"}],
        last_call_summary="Aguardava confirmação",
        pending_tasks=[{"title": "Retornar", "due_date": "2026-09-26"}],
    )

    prompt = build_system_prompt_with_context(
        base_prompt,
        customer_context=customer,
        service_timezone="Asia/Kolkata",
    )

    assert prompt.startswith(base_prompt)
    assert prompt.index("[CUSTOMER CONTEXT]") < prompt.index(
        "[CONTEXTO OPERACIONAL DO ATENDIMENTO]"
    ) < prompt.index("[POLÍTICA OBRIGATÓRIA DE IDIOMA]")
    assert all(
        value in prompt
        for value in (
            "cust-42", "Pessoa", "retorno breve", "Aguardava confirmação", "Retornar",
            "Asia/Kolkata",
        )
    )


async def test_unavailable_capability_and_uncertain_write_cannot_be_claimed_as_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = MCPToolsServer()
    context = build_runtime_context(allowlist=("get_current_time",))

    assert "create_task" not in {tool["name"] for tool in server.list_tools(context)}
    denied = await server.call_tool_async(
        "create_task",
        {"customer_id": "cust-42", "description": "Retornar"},
        context,
    )
    assert denied["success"] is False
    assert denied["effect_status"] == "not_started"

    class UncertainServer:
        def list_tools(
            self, _context: Any = None, *, required_names: tuple[str, ...] | None = None,
        ) -> list[dict[str, Any]]:
            assert required_names is None
            return [{"name": "create_task", "description": "create_task", "parameters": {}}]

        async def call_tool_async(
            self, *_args: Any, **_kwargs: Any,
        ) -> dict[str, object]:
            return {
                "success": False,
                "error": "tool_execution_uncertain",
                "uncertain": True,
                "retryable": False,
                "operation_status": "uncertain",
                "effect_status": "unknown",
                "attempt_id": "attempt-1",
            }

    monkeypatch.setattr("voice_agent.tools.get_mcp_server", lambda: UncertainServer())
    handler = get_tool_handlers(allowlist=["create_task"])["create_task"]

    class Params:
        arguments: dict[str, object] = {}
        tool_call_id: str = "write-1"
        result: dict[str, object] = {}

        async def result_callback(self, result: dict[str, object]) -> None:
            self.result = result

    params = Params()
    await handler(params)
    assert params.result["uncertain"] is True
    assert params.result["retryable"] is False
    assert params.result["operation_status"] == "uncertain"

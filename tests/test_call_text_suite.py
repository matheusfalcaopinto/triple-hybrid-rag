from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

call_text_suite = importlib.import_module("call_text_suite")
REAL_TEXT_SUITE_AGENT = call_text_suite.TextSuiteAgent


class _FakeSettings:
    openai_model = "fake-model"
    openai_base_url = "https://example.invalid/v1"
    openai_api_key = "secret-key"
    openai_max_output_tokens = 321
    llm_thinking_enabled = False
    llm_service_tier = "auto"
    custom_prompt_file = "PROMPT_FAKE.md"
    system_prompt_path = Path("prompts/PROMPT_FAKE.md")
    timezone = "America/Sao_Paulo"

    def get_system_prompt(self) -> str:
        return "base prompt"


class _FakeServer:
    def __init__(self) -> None:
        self.tools = {
            "calculate": {"description": "calc", "parameters": {"type": "object"}},
            "get_current_time": {"description": "time", "parameters": {"type": "object"}},
            "format_date": {"description": "date", "parameters": {"type": "object"}},
            "add_customer_fact": {
                "description": "add fact",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "customer_id": {"type": "string"},
                        "fact_type": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["customer_id", "fact_type", "content"],
                },
            },
            "create_task": {
                "description": "create task",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "customer_id": {"type": "string"},
                        "description": {"type": "string"},
                    },
                    "required": ["customer_id", "description"],
                },
            },
            "get_customer_facts": {"description": "facts", "parameters": {"type": "object"}},
            "get_pending_tasks": {"description": "tasks", "parameters": {"type": "object"}},
        }


class _FakeClient:
    created: list["_FakeClient"] = []
    fail_after_creates = False

    def __init__(self, agent: Any, state: Any) -> None:
        self.agent = agent
        self.state = state
        self.closed = False
        _FakeClient.created.append(self)

    async def close(self) -> None:
        self.closed = True


class _FakeAgent:
    created: list["_FakeAgent"] = []

    def __init__(self, case_id: str, state: Any, *, crm_fixture: bool = False) -> None:
        self.case_id = case_id
        self.state = state
        self.crm_fixture = crm_fixture
        self.call_sid = f"fake-{len(self.created):03d}"
        self.events: list[dict[str, Any]] = []
        self.messages = [{"role": "system", "content": "base prompt"}]
        self.tools = [
            {"type": "function", "function": {"name": "calculate", "parameters": {}}},
            {"type": "function", "function": {"name": "get_customer_facts", "parameters": {}}},
            {"type": "function", "function": {"name": "get_pending_tasks", "parameters": {}}},
        ]
        self._closed = False
        self._openai_model = "fake-model"
        self._completion_options = {"max_completion_tokens": 321}
        self.read_fault = False
        self.uncertain_next_task = False
        self.uncertain_latched = False
        self.created.append(self)

    async def initialize(self) -> None:
        if self.crm_fixture:
            exposed = {tool["function"]["name"] for tool in self.tools}
            for name in call_text_suite.FIXTURE_EXTENSION_TOOLS:
                if name not in exposed:
                    self.tools.append(
                        {
                            "type": "function",
                            "function": {
                                "name": name,
                                "parameters": call_text_suite.get_mcp_server().tools[name][
                                    "parameters"
                                ],
                            },
                        }
                    )
        call_text_suite._save(
            self.state.output_dir / f"{self.call_sid}-profile.json",
            {
                "case_id": self.case_id,
                "model": self._openai_model,
                "completion_options": self._completion_options,
                "fixture_catalog_extension": [
                    name
                    for name in call_text_suite.FIXTURE_EXTENSION_TOOLS
                    if name in {tool["function"]["name"] for tool in self.tools}
                ]
                if self.crm_fixture
                else [],
                "tools": [tool["function"]["name"] for tool in self.tools],
                "caller_phone": "",
                "prefetch_customer_context": False,
            },
        )

    async def chat(self, text: str) -> str:
        if self.state.request_count >= call_text_suite.MAX_REQUESTS:
            raise call_text_suite.BudgetExceeded("text_suite_budget_exhausted")
        self.state.request_count += 1
        if self.state.request_count == 1:
            manifest = json.loads((self.state.output_dir / "manifest.json").read_text())
            assert manifest["created_before_provider_requests"] is True
        if self.crm_fixture and "Registre no meu cadastro" in text:
            await self._add_fact("preference", "prefiro contato depois das quinze horas")
        if self.crm_fixture and "jardinagem" in text:
            await self._add_fact("personal", "gosto de jardinagem")
        if self.crm_fixture and "Crie uma tarefa" in text and self.state.fixture_path is not None:
            fixture = json.loads(self.state.fixture_path.read_text())
            fixture["tasks"].append(
                {
                    "task_id": "task-1",
                    "customer_id": self.state.customer_id,
                    "description": "retorno âmbar de teste",
                }
            )
            call_text_suite._save(self.state.fixture_path, fixture)
            self.events.append({"tool_name": "create_task", "effect_created": True})
        return f"resposta para {self.case_id}: {text[:12]}"

    async def _add_fact(self, fact_type: str, content: str) -> None:
        if self.state.fixture_path is None:
            return
        fixture = json.loads(self.state.fixture_path.read_text())
        fixture["facts"].append(
            {
                "fact_id": f"fact-{len(fixture['facts']) + 1}",
                "customer_id": self.state.customer_id,
                "fact_type": fact_type,
                "content": content,
            }
        )
        call_text_suite._save(self.state.fixture_path, fixture)
        self.events.append({"tool_name": "add_customer_fact", "effect_created": True})

    async def aclose(self) -> None:
        self._closed = True


@pytest.fixture(autouse=True)
def _fake_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    _FakeAgent.created.clear()
    _FakeClient.created.clear()
    monkeypatch.setattr(call_text_suite, "SETTINGS", _FakeSettings())
    monkeypatch.setattr(call_text_suite, "get_mcp_server", lambda: _FakeServer())
    monkeypatch.setattr(call_text_suite, "TextSuiteAgent", _FakeAgent)


def test_run_suite_refuses_to_overwrite_existing_directory(tmp_path: Path) -> None:
    output_dir = tmp_path / "existing"
    output_dir.mkdir()
    marker = output_dir / "marker.txt"
    marker.write_text("keep", encoding="utf-8")

    assert call_text_suite.run_suite(output_dir) == 2
    assert marker.read_text(encoding="utf-8") == "keep"
    assert not (output_dir / "manifest.json").exists()


def test_run_suite_writes_manifest_before_turns_and_isolates_fixtures(tmp_path: Path) -> None:
    output_dir = tmp_path / "suite"

    assert call_text_suite.run_suite(output_dir) == 0

    manifest = json.loads((output_dir / "manifest.json").read_text())
    execution = json.loads((output_dir / "execution.json").read_text())
    t_fixture = json.loads((output_dir / "fixture-final.json").read_text())
    g_fixture = json.loads((output_dir / "fixture-after-global-complete-request.json").read_text())

    assert manifest["limits"]["max_requests"] == 40
    assert manifest["limits"]["max_seconds"] == 300.0
    assert manifest["limits"]["request_timeout_seconds"] == 60.0
    assert manifest["no_caller_phone"] is True
    assert manifest["no_prefetch"] is True
    assert manifest["semantic_review_required"] is True
    assert "registered_tool_catalog" in manifest
    assert "run_local" in manifest["fingerprints"]
    assert "llm_config" in manifest["fingerprints"]
    assert execution["status"] == "completed"
    assert execution["completion_is_not_semantic_approval"] is True
    assert execution["manual_semantic_review_required"] is True
    assert len(t_fixture["facts"]) >= 2
    assert t_fixture["customer"]["id"] != g_fixture["customer"]["id"]
    assert g_fixture["facts"] == []


def test_budget_abort_records_nonzero_execution_and_closes_agents(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_dir = tmp_path / "budget"
    monkeypatch.setattr(call_text_suite, "MAX_REQUESTS", 2)

    assert call_text_suite.run_suite(output_dir) == 1

    execution = json.loads((output_dir / "execution.json").read_text())
    assert execution["status"] == "stopped_on_error"
    assert execution["error_type"] == "BudgetExceeded"
    assert execution["llm_requests"] == 2
    assert _FakeAgent.created
    assert all(agent._closed for agent in _FakeAgent.created)


def test_redaction_preserves_token_controls_and_usage(tmp_path: Path) -> None:
    path = tmp_path / "payload.json"

    call_text_suite._save(
        path,
        {
            "api_key": "secret",
            "max_tokens": 4096,
            "max_output_tokens": 4096,
            "usage": {
                "prompt_tokens": 11,
                "completion_tokens": 22,
                "total_tokens": 33,
                "cache_tokens": 44,
            },
        },
    )

    payload = json.loads(path.read_text())
    assert payload["api_key"] == "<redacted>"
    assert payload["max_tokens"] == 4096
    assert payload["max_output_tokens"] == 4096
    assert payload["usage"] == {
        "prompt_tokens": 11,
        "completion_tokens": 22,
        "total_tokens": 33,
        "cache_tokens": 44,
    }


def test_cleanup_error_forces_nonzero_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_dir = tmp_path / "cleanup"
    original_aclose = _FakeAgent.aclose

    async def fail_first_close(self: _FakeAgent) -> None:
        if self is _FakeAgent.created[-1]:
            raise RuntimeError("close failed")
        await original_aclose(self)

    monkeypatch.setattr(_FakeAgent, "aclose", fail_first_close)

    assert call_text_suite.run_suite(output_dir) == 1

    execution = json.loads((output_dir / "execution.json").read_text())
    cleanup = json.loads((output_dir / "cleanup-errors.json").read_text())
    assert execution["status"] == "stopped_on_error"
    assert execution["error_type"] == "SuiteAbort"
    assert cleanup["errors"] == ["RuntimeError"]
    assert "error" not in execution


@pytest.mark.asyncio
async def test_real_suite_agent_closes_capture_client_when_initialization_later_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class BrokenAgent(REAL_TEXT_SUITE_AGENT):
        async def initialize(self) -> None:
            await super().initialize()
            raise RuntimeError("after_capture_client")

    state = call_text_suite.SuiteState(output_dir=tmp_path, started=0.0)
    monkeypatch.setattr(call_text_suite, "CaptureClient", _FakeClient)
    monkeypatch.setattr(
        call_text_suite.PipecatChatAgent, "initialize", lambda self: _base_init(self)
    )

    agent = BrokenAgent("T", state)
    with pytest.raises(RuntimeError, match="after_capture_client"):
        await agent.initialize()

    assert _FakeClient.created
    await agent.aclose()
    assert _FakeClient.created[-1].closed is True


async def _base_init(agent: Any) -> None:
    agent.customer_context = None
    agent.caller_phone = ""
    agent.client = _FakeClient(agent, agent.state)
    agent.messages = [{"role": "system", "content": "base prompt"}]
    agent.tools = [{"type": "function", "function": {"name": "calculate", "parameters": {}}}]
    agent._openai_model = "fake-model"
    agent._completion_options = {"max_completion_tokens": 321}
    agent._initialized = True

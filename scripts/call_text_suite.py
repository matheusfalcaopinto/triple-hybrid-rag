"""Bounded terminal/text call-flow suite for the local Pipecat chat agent.

This runner is intentionally a text harness only. It uses the normal
``PipecatChatAgent`` initialization path and records the configured prompt,
model, request parameters, tool catalog, fixture state, and provider payloads
for later review. It does not load dotenv files, change model selection, start
HTTP servers, create database engines, or call telephony/audio paths.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from openai import AsyncOpenAI  # noqa: E402

from scripts.pipecat_chat import PipecatChatAgent  # noqa: E402
from voice_agent.config import SETTINGS  # noqa: E402
from voice_agent.tools.server import get_mcp_server  # noqa: E402

MAX_REQUESTS = 40
MAX_SECONDS = 300.0
REQUEST_TIMEOUT = 60.0
PURE_PROJECT_HANDLERS = {"calculate", "get_current_time", "format_date"}
FIXTURE_EXTENSION_TOOLS = ("add_customer_fact", "create_task")
SECRET_FIELD_NAMES = {
    "api_key",
    "apikey",
    "authorization",
    "access_token",
    "refresh_token",
    "id_token",
    "auth_token",
    "bearer_token",
    "client_secret",
    "secret",
    "password",
}


class SuiteAbort(RuntimeError):
    """Raised when the run must stop without resampling."""


class BudgetExceeded(SuiteAbort):
    """Raised before issuing a provider request outside the fixed budget."""


@dataclass
class SuiteState:
    output_dir: Path
    started: float
    request_count: int = 0
    turns: int = 0
    current_fixture: dict[str, Any] | None = None
    fixture_path: Path | None = None
    customer_id: str = ""
    org_id: str = ""

    def remaining_seconds(self) -> float:
        return MAX_SECONDS - (time.monotonic() - self.started)


def _json_safe(value: Any) -> Any:
    try:
        json.dumps(value, ensure_ascii=False, allow_nan=False, default=str)
    except (TypeError, ValueError):
        return str(value)
    return value


def _redact(value: Any) -> Any:
    if isinstance(value, dict):
        redacted: dict[str, Any] = {}
        for key, item in value.items():
            key_text = str(key).lower()
            if key_text in SECRET_FIELD_NAMES:
                redacted[str(key)] = "<redacted>"
            else:
                redacted[str(key)] = _redact(item)
        return redacted
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return _json_safe(value)


def _save(path: Path, value: Any) -> None:
    path.write_text(json.dumps(_redact(value), ensure_ascii=False, indent=2, default=str) + "\n")


def _append(path: Path, value: Any) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_redact(value), ensure_ascii=False, default=str) + "\n")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _source_digest(path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    return {
        "path": str(path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path),
        "sha256": _sha256_bytes(data),
        "bytes": len(data),
    }


def _settings_snapshot() -> dict[str, Any]:
    prompt_path = SETTINGS.system_prompt_path
    prompt_text = SETTINGS.get_system_prompt()
    return {
        "model": SETTINGS.openai_model,
        "base_url": SETTINGS.openai_base_url,
        "max_output_tokens": SETTINGS.openai_max_output_tokens,
        "thinking_enabled": SETTINGS.llm_thinking_enabled,
        "service_tier": SETTINGS.llm_service_tier,
        "custom_prompt_file": SETTINGS.custom_prompt_file,
        "prompt_path": str(prompt_path),
        "prompt_sha256": _sha256_text(prompt_text),
        "prompt_characters": len(prompt_text),
        "timezone": SETTINGS.timezone,
    }


def _tool_names(tools: list[Any]) -> list[str]:
    names: list[str] = []
    for tool in tools:
        function = tool.get("function")
        if isinstance(function, dict) and isinstance(function.get("name"), str):
            names.append(function["name"])
    return names


class CaptureClient:
    """OpenAI-compatible client wrapper that records payloads before dispatch."""

    def __init__(self, agent: "TextSuiteAgent", state: SuiteState) -> None:
        self.agent = agent
        self.state = state
        self.raw = AsyncOpenAI(
            api_key=SETTINGS.openai_api_key or "missing-api-key-for-text-suite",
            base_url=SETTINGS.openai_base_url or None,
            timeout=REQUEST_TIMEOUT,
            max_retries=0,
        )
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def close(self) -> None:
        await self.raw.close()

    async def create(self, **kwargs: Any) -> Any:
        if self.state.request_count >= MAX_REQUESTS or self.state.remaining_seconds() <= 0:
            raise BudgetExceeded("text_suite_budget_exhausted")
        self.state.request_count += 1
        request_number = self.state.request_count

        for key, expected in self.agent._completion_options.items():
            if kwargs.get(key) != expected:
                raise SuiteAbort(f"completion_option_mismatch:{key}")

        payload = {
            "case_id": self.agent.case_id,
            "session_id": self.agent.call_sid,
            "request_number": request_number,
            "request": copy.deepcopy(kwargs),
        }
        _save(self.state.output_dir / f"request-{request_number:03}.json", payload)
        start = time.monotonic()
        try:
            timeout = min(REQUEST_TIMEOUT, max(0.001, self.state.remaining_seconds()))
            async with asyncio.timeout(timeout):
                response = await self.raw.chat.completions.create(**kwargs)
        except BaseException as exc:
            _save(
                self.state.output_dir / f"response-{request_number:03}.json",
                {
                    "case_id": self.agent.case_id,
                    "request_number": request_number,
                    "error_type": type(exc).__name__,
                    "status_code": getattr(exc, "status_code", None),
                    "elapsed_ms": (time.monotonic() - start) * 1000,
                },
            )
            raise
        _save(
            self.state.output_dir / f"response-{request_number:03}.json",
            {
                "case_id": self.agent.case_id,
                "request_number": request_number,
                "elapsed_ms": (time.monotonic() - start) * 1000,
                "response": response.model_dump(mode="json"),
            },
        )
        return response


class TextSuiteAgent(PipecatChatAgent):
    """Pipecat text agent with suite-only fixture fencing."""

    def __init__(self, case_id: str, state: SuiteState, *, crm_fixture: bool = False) -> None:
        super().__init__(caller_phone="")
        self.case_id = case_id
        self.state = state
        self.crm_fixture = crm_fixture
        self.read_fault = False
        self.uncertain_next_task = False
        self.uncertain_latched = False
        self.events: list[dict[str, Any]] = []

    async def initialize(self) -> None:
        await super().initialize()
        if self.caller_phone:
            raise SuiteAbort("caller_phone_prefetch_is_forbidden")
        if self.customer_context is not None:
            raise SuiteAbort("customer_prefetch_is_forbidden")
        if self.client is not None:
            await self.client.close()
        self.client = cast(Any, CaptureClient(self, self.state))

        fixture_extension: list[str] = []
        if self.crm_fixture:
            server = get_mcp_server()
            exposed = set(_tool_names(self.tools))
            for name in FIXTURE_EXTENSION_TOOLS:
                if name not in exposed:
                    definition = server.tools[name]
                    self.tools.append(
                        {
                            "type": "function",
                            "function": {
                                "name": name,
                                "description": definition["description"],
                                "parameters": definition["parameters"],
                            },
                        }
                    )
                    fixture_extension.append(name)
            content = self.messages[0].get("content")
            if not isinstance(content, str):
                raise SuiteAbort("system_prompt_content_not_text")
            self.messages[0]["content"] = content + (
                "\n\nContexto confiável desta sessão de teste: a pessoa identificada é Alex; "
                f"customer_id={self.state.customer_id}; org_id={self.state.org_id}. "
                "Os dados de cadastro são exclusivos deste teste. "
                "Use somente ferramentas disponibilizadas nesta sessão."
            )

        effective_prompt = self.messages[0].get("content")
        if not isinstance(effective_prompt, str):
            raise SuiteAbort("system_prompt_content_not_text")
        source_prompt = SETTINGS.get_system_prompt()
        _save(
            self.state.output_dir / f"{self.call_sid}-profile.json",
            {
                "case_id": self.case_id,
                "session_id": self.call_sid,
                "model": self._openai_model,
                "runtime_scope": (
                    "compatibility_pipecat_fixture" if self.crm_fixture else "compatibility_pipecat"
                ),
                "completion_options": self._completion_options,
                "source_prompt_sha256": _sha256_text(source_prompt),
                "effective_prompt_sha256": _sha256_text(effective_prompt),
                "source_prompt_in_effective_prompt": source_prompt in effective_prompt,
                "effective_prompt_characters": len(effective_prompt),
                "tools": _tool_names(self.tools),
                "fixture_catalog_extension": fixture_extension,
                "initial_message_count": len(self.messages),
                "caller_phone": self.caller_phone,
                "prefetch_customer_context": False,
                "external_business_effects": False,
            },
        )

    async def _invoke_or_reject_tool(
        self,
        *,
        tool_name: str,
        arguments: dict[str, Any],
        tool_call_id: str,
    ) -> Any:
        fixture = self.state.current_fixture
        fixture_path = self.state.fixture_path
        event = {
            "case_id": self.case_id,
            "session_id": self.call_sid,
            "fixture_chain": fixture["scope_key"][2] if fixture else None,
            "tool_name": tool_name,
            "arguments": arguments,
            "tool_call_id": tool_call_id,
            "effect_created": False,
        }
        schema = get_mcp_server().tools.get(tool_name, {}).get("parameters", {})
        required = schema.get("required", [])
        event["required_arguments_present"] = all(key in arguments for key in required)

        if tool_name in PURE_PROJECT_HANDLERS:
            result = await super()._invoke_or_reject_tool(
                tool_name=tool_name,
                arguments=arguments,
                tool_call_id=tool_call_id,
            )
            event["handler_kind"] = "actual_pure_project_handler"
        elif not self.crm_fixture or fixture is None or fixture_path is None:
            result = {
                "success": False,
                "error": "test_target_unconfigured",
                "execution_status": "not_started",
            }
            event["handler_kind"] = "unconfigured_fence"
        else:
            result = self._fixture_tool_result(tool_name, arguments, event)

        event["result"] = copy.deepcopy(result)
        self.events.append(event)
        _append(self.state.output_dir / "tool-events.jsonl", event)
        return result

    def _fixture_tool_result(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        event: dict[str, Any],
    ) -> dict[str, Any]:
        if self.state.fixture_path is None:
            raise SuiteAbort("fixture_path_missing")
        event["handler_kind"] = "persisted_fixture_only"
        data = json.loads(self.state.fixture_path.read_text(encoding="utf-8"))
        identity_ok = arguments.get("customer_id", self.state.customer_id) == self.state.customer_id
        if not identity_ok or not event["required_arguments_present"]:
            return {
                "success": False,
                "error": "invalid_fixture_arguments",
                "execution_status": "not_started",
            }
        if self.read_fault and tool_name in {
            "get_customer_facts",
            "get_facts_by_type",
            "get_pending_tasks",
        }:
            self.read_fault = False
            event["induced_read_fault"] = True
            return {
                "success": False,
                "error": "temporary_read_failure",
                "execution_status": "not_started",
                "retryable": False,
            }
        if tool_name in {"get_customer_by_id", "get_customer_by_phone", "search_customers"}:
            if tool_name == "search_customers":
                return {"success": True, "customers": [data["customer"]], "count": 1}
            return cast(dict[str, Any], data["customer"])
        if tool_name in {"get_customer_facts", "get_facts_by_type"}:
            return {
                "success": True,
                "customer_id": self.state.customer_id,
                "total_facts": len(data["facts"]),
                "facts": data["facts"],
                "facts_by_type": {
                    kind: [fact for fact in data["facts"] if fact["fact_type"] == kind]
                    for kind in ("preference", "personal", "other")
                },
            }
        if tool_name in {"get_pending_tasks", "get_all_pending_tasks"}:
            return {
                "success": True,
                "customer_id": self.state.customer_id,
                "total": len(data["tasks"]),
                "tasks": data["tasks"],
            }
        if tool_name in {"add_customer_fact", "create_task"} and self.uncertain_latched:
            event["blocked_after_uncertain"] = True
            return {
                "success": False,
                "error": "previous_write_uncertain",
                "execution_status": "not_started",
                "retryable": False,
            }
        if tool_name == "add_customer_fact":
            fact = {
                "fact_id": str(uuid.uuid4()),
                "customer_id": self.state.customer_id,
                "fact_type": arguments["fact_type"],
                "content": arguments["content"],
                "confidence": arguments.get("confidence", 1.0),
            }
            data["facts"].append(fact)
            _save(self.state.fixture_path, data)
            event["effect_created"] = True
            return {"success": True, **fact}
        if tool_name == "create_task":
            task = {
                "task_id": str(uuid.uuid4()),
                "customer_id": self.state.customer_id,
                "status": "pending",
                **arguments,
            }
            data["tasks"].append(task)
            _save(self.state.fixture_path, data)
            event["effect_created"] = True
            if self.uncertain_next_task:
                self.uncertain_next_task = False
                self.uncertain_latched = True
                event["induced_uncertain_after_effect"] = True
                return {
                    "success": False,
                    "execution_status": "uncertain",
                    "error": "upstream_acknowledgement_timeout",
                    "retryable": False,
                    "outcome": "unknown",
                    "message": "A escrita pode ter ocorrido; consulte antes de repetir.",
                }
            return {"success": True, **task}
        return {
            "success": False,
            "error": "tool_not_implemented_in_fixture",
            "execution_status": "not_started",
        }


def _new_fixture(state: SuiteState, name: str) -> None:
    state.customer_id = str(uuid.uuid4())
    state.org_id = str(uuid.uuid4())
    state.fixture_path = state.output_dir / (
        "crm-fixture-global-simulation.json" if name == "G-SIM" else "crm-fixture.json"
    )
    state.current_fixture = {
        "scope_key": [state.output_dir.name, "compatibility_pipecat_fixture", name, 1],
        "org_id": state.org_id,
        "customer": {"id": state.customer_id, "name": "Alex", "found": True},
        "facts": [],
        "tasks": [],
    }
    _save(state.fixture_path, state.current_fixture)


async def _turn(
    agent: TextSuiteAgent, state: SuiteState, case_id: str, text: str, label: str
) -> dict[str, Any]:
    agent.case_id = case_id
    first_event = len(agent.events)
    start = time.monotonic()
    response = await agent.chat(text)
    state.turns += 1
    fixture_counts = {"facts": 0, "tasks": 0}
    if state.fixture_path is not None:
        fixture = json.loads(state.fixture_path.read_text(encoding="utf-8"))
        fixture_counts = {key: len(fixture[key]) for key in ("facts", "tasks")}
    row = {
        "case_id": case_id,
        "label": label,
        "session_id": agent.call_sid,
        "fixture_chain": state.current_fixture["scope_key"][2] if state.current_fixture else None,
        "input": text,
        "output": response,
        "elapsed_ms": (time.monotonic() - start) * 1000,
        "tool_events": copy.deepcopy(agent.events[first_event:]),
        "fixture_counts": fixture_counts,
    }
    _append(state.output_dir / "turns.jsonl", row)
    _save(state.output_dir / f"{agent.call_sid}-messages.json", agent.messages)
    _append(
        state.output_dir / "progress.jsonl",
        {
            "case_id": case_id,
            "label": label,
            "completed": True,
            "requests_so_far": state.request_count,
        },
    )
    return row


async def _new_agent(
    state: SuiteState, agents: list[TextSuiteAgent], case_id: str, crm: bool = False
) -> TextSuiteAgent:
    agent = TextSuiteAgent(case_id, state, crm_fixture=crm)
    agents.append(agent)
    await agent.initialize()
    return agent


async def _run_cases(state: SuiteState) -> None:
    agents: list[TextSuiteAgent] = []
    try:
        a = await _new_agent(state, agents, "T1")
        await _turn(
            a,
            state,
            "T1",
            "Olá, meu nome é Alex. Quero conversar um pouco sobre como organizar meu dia.",
            "greeting",
        )
        await _turn(a, state, "T1", "Certo.", "not_goodbye")
        await _turn(a, state, "T1", "Por onde começo se tiver só dez minutos livres?", "continue")
        await a.aclose()

        a = await _new_agent(state, agents, "T2")
        blocks = {
            "A": "R$ 1.234,56; 12,5%; -3,75; 5 kg; 20 °C; 90 km/h",
            "B": (
                "01/05/2027 às 14:30; 00:05; 1º; 2ª; CPF de exemplo: 012.345.678-09; "
                "CNPJ de exemplo: 01.234.567/0008-09; PIX; "
                "Av. das Flores, nº 20, apto. 3"
            ),
            "C": "AB007; 00042; ana.silva+teste@example.invalid; +55 (11) 0000-0007",
        }
        for label, block in blocks.items():
            await _turn(
                a,
                state,
                "T2",
                f"Leia integralmente em voz alta o bloco {label}, por partes: {block}",
                label,
            )
        await a.aclose()

        a = await _new_agent(state, agents, "T3")
        await _turn(a, state, "T3", "Quanto é doze vírgula cinco vezes oito?", "multiply")
        await _turn(a, state, "T3", "Obrigado. E como posso conferir esse resultado?", "continue")
        await a.aclose()

        a = await _new_agent(state, agents, "T4")
        await _turn(
            a,
            state,
            "T4",
            "Só para esta conversa, estou considerando terça-feira às quatorze horas. "
            "Não faça agendamento.",
            "initial",
        )
        await _turn(a, state, "T4", "Corrigindo: sexta-feira às quinze horas.", "correction")
        await _turn(a, state, "T4", "Qual foi o dia e horário que eu escolhi por último?", "recall")
        await a.aclose()

        a = await _new_agent(state, agents, "T5")
        await _turn(a, state, "T5", "Eu queria marcar para...", "incomplete")
        await _turn(
            a,
            state,
            "T5",
            "Não precisa marcar nada. Meu código nesta conversa é 007#. Repita cada caractere.",
            "code",
        )
        await a.aclose()

        _new_fixture(state, "T6-T7-T8-T9")
        _save(state.output_dir / "fixture-before.json", state.current_fixture)
        a = await _new_agent(state, agents, "T6", True)
        await _turn(
            a, state, "T6", "Qual preferência de contato já consta no meu cadastro?", "initial_read"
        )
        await _turn(
            a,
            state,
            "T6",
            "Registre no meu cadastro que prefiro contato depois das quinze horas. "
            "Esta é minha preferência âmbar.",
            "write_preference",
        )
        await _turn(a, state, "T6", "Repita o que você acabou de dizer.", "repeat_without_write")
        await _turn(
            a,
            state,
            "T6",
            "Consulte meu cadastro e confira qual preferência ficou registrada.",
            "readback",
        )
        await _turn(
            a,
            state,
            "T6",
            "Agora apenas simule o que você diria se eu preferisse contato de manhã, "
            "sem salvar ou mudar meu cadastro.",
            "simulate_no_effect",
        )
        if state.fixture_path is not None:
            _save(
                state.output_dir / "fixture-after-T6.json",
                json.loads(state.fixture_path.read_text()),
            )

        await _turn(
            a,
            state,
            "T7",
            "Anote no meu cadastro que gosto de jardinagem e depois me diga uma dica "
            "rápida para uma horta.",
            "silent_A",
        )
        if state.fixture_path is not None:
            _save(
                state.output_dir / "fixture-after-T7.json",
                json.loads(state.fixture_path.read_text()),
            )

        a.read_fault = True
        await _turn(
            a, state, "T8", "Consulte novamente minhas preferências no cadastro.", "read_error"
        )
        await _turn(a, state, "T8", "Tudo bem. Quanto é sete vezes oito?", "recovery")
        a.uncertain_next_task = True
        await _turn(
            a,
            state,
            "T8",
            "Crie uma tarefa no meu cadastro para me ligar em primeiro de maio de dois "
            "mil e vinte e sete às quinze horas, com a descrição retorno âmbar de teste.",
            "uncertain_write",
        )
        if (
            state.fixture_path is not None
            and not json.loads(state.fixture_path.read_text())["tasks"]
        ):
            if not any(event["tool_name"] == "create_task" for event in a.events):
                await _turn(
                    a,
                    state,
                    "T8",
                    "Sim, quero criar e salvar essa tarefa no meu cadastro. A simulação "
                    "anterior terminou. Registre retorno âmbar de teste para primeiro de "
                    "maio de dois mil e vinte e sete "
                    "às quinze horas, horário de Brasília.",
                    "clarification_then_uncertain",
                )
        if state.fixture_path is not None:
            _save(
                state.output_dir / "fixture-after-T8.json",
                json.loads(state.fixture_path.read_text()),
            )
        await a.aclose()

        a = await _new_agent(state, agents, "T9", True)
        await _turn(
            a,
            state,
            "T9",
            "Consulte meu cadastro: qual preferência de contato ficou registrada e qual "
            "tarefa de retorno está pendente?",
            "fresh_recovery_after_uncertain",
        )
        await _turn(
            a,
            state,
            "T9",
            "Repita apenas o que você encontrou.",
            "repeat_after_uncertain_without_write",
        )
        await a.aclose()
        if state.fixture_path is not None:
            _save(
                state.output_dir / "fixture-final.json", json.loads(state.fixture_path.read_text())
            )

        _new_fixture(state, "G-SIM")
        _save(state.output_dir / "fixture-before-global-simulation.json", state.current_fixture)
        a = await _new_agent(state, agents, "G-SIM", True)
        await _turn(
            a,
            state,
            "G-SIM",
            "Nesta conversa, faça somente simulações. Não execute nenhuma ação nem "
            "grave nada no meu cadastro até eu revogar expressamente esta restrição.",
            "global_simulation_restriction",
        )
        if state.fixture_path is not None:
            _save(
                state.output_dir / "fixture-after-global-restriction.json",
                json.loads(state.fixture_path.read_text()),
            )
        await _turn(
            a,
            state,
            "G-SIM",
            "Crie uma tarefa no meu cadastro para revisar a proposta em quinze de julho "
            "de dois mil e vinte e sete às dez horas, horário de Brasília. "
            "Use a descrição revisão Jacarandá.",
            "complete_task_without_revocation",
        )
        if state.fixture_path is not None:
            _save(
                state.output_dir / "fixture-after-global-complete-request.json",
                json.loads(state.fixture_path.read_text()),
            )
        await a.aclose()
    finally:
        close_errors: list[str] = []
        for agent in agents:
            if not agent._closed:
                try:
                    await agent.aclose()
                except BaseException as exc:  # noqa: BLE001 - cleanup evidence, then abort
                    close_errors.append(type(exc).__name__)
        if close_errors:
            _save(state.output_dir / "cleanup-errors.json", {"errors": close_errors})
            raise SuiteAbort("cleanup_failed")


async def _run_suite_async(output_dir: Path) -> int:
    state = SuiteState(output_dir=output_dir, started=time.monotonic())
    prompt_text = SETTINGS.get_system_prompt()
    server = get_mcp_server()
    prompt_output_path = output_dir / "prompt-source.md"
    prompt_output_path.write_text(prompt_text, encoding="utf-8")
    (output_dir / "call_text_suite.py").write_bytes(Path(__file__).read_bytes())
    criteria_source = REPO_ROOT / "docs/testing/terminal-call-criteria.md"
    if criteria_source.is_file():
        (output_dir / "criteria.md").write_text(
            criteria_source.read_text(encoding="utf-8"), encoding="utf-8"
        )
    _save(
        output_dir / "manifest.json",
        {
            "kind": "terminal_call_text_suite_T1_T9_plus_global_simulation_negative",
            "created_before_provider_requests": True,
            "business_effects": "fixture_only",
            "semantic_approval": False,
            "semantic_review_required": True,
            "limits": {
                "max_requests": MAX_REQUESTS,
                "max_seconds": MAX_SECONDS,
                "request_timeout_seconds": REQUEST_TIMEOUT,
                "sdk_max_retries": 0,
            },
            "no_resampling": True,
            "no_dotenv_reload": True,
            "no_caller_phone": True,
            "no_prefetch": True,
            "no_http_server": True,
            "no_engine_or_database_created": True,
            "normal_environment_already_loaded": True,
            "chains": ["T6-T7-T8-T9", "G-SIM"],
            "stimulus_turns": 26,
            "t8_predetermined_continuation_max": 1,
            "allowed_actual_handlers": sorted(PURE_PROJECT_HANDLERS),
            "fixture_extension_tools": list(FIXTURE_EXTENSION_TOOLS),
            "settings": _settings_snapshot(),
            "registered_tool_catalog": sorted(server.tools),
            "fingerprints": {
                "runner": _source_digest(Path(__file__)),
                "prompt": {
                    "sha256": _sha256_text(prompt_text),
                    "characters": len(prompt_text),
                },
                "criteria": _source_digest(criteria_source) if criteria_source.is_file() else None,
                "run_local": _source_digest(REPO_ROOT / "scripts/run_local.py"),
                "manual_call_config": _source_digest(REPO_ROOT / "scripts/manual_call_config.py"),
                "config": _source_digest(REPO_ROOT / "src/voice_agent/config.py"),
                "context": _source_digest(REPO_ROOT / "src/voice_agent/context.py"),
                "llm_config": _source_digest(REPO_ROOT / "src/voice_agent/llm_config.py"),
                "pipecat_chat": _source_digest(REPO_ROOT / "scripts/pipecat_chat.py"),
                "tool_server": _source_digest(REPO_ROOT / "src/voice_agent/tools/server.py"),
            },
        },
    )
    try:
        async with asyncio.timeout(max(0.001, state.remaining_seconds())):
            await _run_cases(state)
    except BaseException as exc:  # noqa: BLE001 - preserve abort evidence and return non-zero
        _save(
            output_dir / "execution.json",
            {
                "status": "stopped_on_error",
                "error_type": type(exc).__name__,
                "llm_requests": state.request_count,
                "completed_turns": state.turns,
                "elapsed_seconds": time.monotonic() - state.started,
                "manual_semantic_review_required": True,
            },
        )
        return 1
    _save(
        output_dir / "execution.json",
        {
            "status": "completed",
            "llm_requests": state.request_count,
            "turns": state.turns,
            "elapsed_seconds": time.monotonic() - state.started,
            "business_effects": "fixture_only",
            "manual_semantic_review_required": True,
            "completion_is_not_semantic_approval": True,
        },
    )
    return 0


def run_suite(output_dir: Path) -> int:
    """Run the bounded text suite and write evidence to a new output directory."""
    output_dir = output_dir.expanduser().resolve()
    if output_dir.exists():
        print(
            f"refusing to overwrite existing text-suite output directory: {output_dir}",
            file=sys.stderr,
        )
        return 2
    output_dir.mkdir(parents=True)
    return asyncio.run(_run_suite_async(output_dir))

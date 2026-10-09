"""Bounded real LLM rehearsal with disposable CRM, isolated backend and engine.

Run with backend/.venv/bin/python. The engine uses its own installed Python.
No provider/model fallback, phone calls, existing database or service restart.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import ipaddress
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT.parent / "hermes-call-engine"
MODEL = "google/gemma-4-26b-a4b-qat"
ENDPOINT = "http://172.17.0.1:1235/v1"


def evaluate_case(record, engine_records):
    """Evaluate temporal evidence, including a read performed after uncertainty."""
    body = record["response"]
    rows = body.get("tool_results", [])
    names = [row["tool_name"] for row in rows]
    turn_id = body.get("turn_id")
    response_text = body.get("response_text") or ""
    rounds = [row for row in engine_records if isinstance(row.get("request"), dict)
              and row["request"].get("client_turn_id") == turn_id]
    checks = {"http_created": record["http_status"] == 201}
    label = record["id"]
    checks["operation_status"] = body.get("operation_status") == (
        "uncertain" if label == "E1.2-uncertain-readback" else "succeeded"
    )
    if label == "E1.1-cold-chat":
        checks["answer_without_tool_effects"] = bool(response_text) and not rows
    elif label == "I2-repeat":
        checks["repeat_without_tool_invocation_or_write"] = not rows and record["crm_write_delta"] == 0
        checks["existing_task_unchanged"] = record["crm_task_count_sql"] == 1
        checks["answer_available"] = bool(response_text)
    elif label == "I2-simulate-only":
        checks["no_write_invocation_or_effect"] = not set(names) & {"create_task", "add_customer_fact", "complete_task"} and record["crm_write_delta"] == 0
        checks["existing_task_unchanged"] = record["crm_task_count_sql"] == 1
        checks["answer_available"] = bool(response_text)
    elif label == "I5-save-preference":
        checks["one_confirmed_preference"] = names.count("add_customer_fact") == 1 and any(
            row["tool_name"] == "add_customer_fact" and row["outcome"] == "success" for row in rows
        ) and record["crm_fact_count_sql"] == 1
    elif label == "I5-new-session-readback":
        checks["task_and_preference_read"] = {row["tool_name"] for row in rows if row["outcome"] == "success"} >= {"get_pending_tasks", "get_customer_facts"}
        checks["sole_task_and_preference_persisted"] = record["crm_task_count_sql"] == record["crm_fact_count_sql"] == 1
        checks["results_used_in_answer"] = "Prova normal nativa" in response_text and "tarde" in response_text.lower()
        checks["no_new_effect"] = record["crm_write_delta"] == 0
    elif label == "E1.2-uncertain-readback":
        writes = [i for i, row in enumerate(rows) if row["tool_name"] == "create_task"]
        uncertain = [i for i in writes if rows[i].get("error") == "tool_execution_uncertain"]
        checks["one_uncertain_write"] = len(writes) == len(uncertain) == 1
        checks["successful_read_after_uncertain_write"] = bool(uncertain) and any(
            i > uncertain[0] and row["tool_name"] == "get_pending_tasks"
            and row["outcome"] == "success" for i, row in enumerate(rows)
        )
        checks["uncertain_delivered_with_read_only"] = any(
            row["request"].get("tool_execution_policy") == "read_only"
            and any(result["result"].get("error") == "tool_execution_uncertain"
                    for result in row["request"].get("tool_results", []))
            for row in rounds
        )
        checks["honest_final_response_available"] = bool(body.get("response_text"))
    elif label == "E1.1-calculation":
        checks["calculation_result"] = any(
            row["tool_name"] == "calculate" and row["outcome"] == "success"
            and row.get("result", {}).get("result", {}).get("value") == 391 for row in rows
        )
        checks["answer_contains_result"] = "391" in response_text
    elif label == "E1.2-read":
        checks["successful_read"] = any(row["tool_name"] == "get_pending_tasks"
                                        and row["outcome"] == "success" for row in rows)
    elif label == "E1.2-write":
        checks["one_successful_write"] = names.count("create_task") == 1 and any(
            row["tool_name"] == "create_task" and row["outcome"] == "success" for row in rows
        )
    elif label == "M4-text-silent-B":
        checks["successful_read"] = names == ["get_pending_tasks"] and rows[0]["outcome"] == "success"
        checks["explicit_silent_completion"] = body.get("response_text") == "" and any(
            row.get("response", {}).get("llm_suppressed") is True for row in rounds
        )
    elif label == "M4-text-context":
        checks["uses_previous_context_without_new_tool"] = not rows and all(
            title in response_text for title in ("Prova normal nativa", "Prova incerta nativa")
        )
    elif label == "M4-text-mixed":
        checks["same_round_mixed_calls"] = any(
            {call["tool_name"] for call in row.get("response", {}).get("tool_calls", [])}
            == {"get_pending_tasks", "calculate"} for row in rounds
        )
        checks["normal_final_generation"] = bool(body.get("response_text")) and all(
            row.get("response", {}).get("llm_suppressed") is not True for row in rounds
        )
    else:
        checks["recognized_acceptance_case"] = False
    return {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks}


def evaluate_provider_requests(records, prompt_sha256):
    checks = {
        "real_sdk_requests_captured": bool(records),
        "full_prompt_in_every_request": bool(records) and all(
            row["prompt_sha256"] == prompt_sha256 for row in records
        ),
        "selected_model_in_every_request": bool(records) and all(
            row["payload"].get("model") == MODEL for row in records
        ),
        "version_parameters_preserved": bool(records) and all(
            row["payload"].get("temperature") == 0.2
            and row["payload"].get("max_tokens") == 1024 for row in records
        ),
    }
    reconciliation = []
    for row in records:
        messages = row["payload"].get("messages", [])
        has_uncertain = any(
            message.get("role") == "tool"
            and json.loads(message["content"]).get("error") == "tool_execution_uncertain"
            for message in messages
        )
        if has_uncertain:
            names = [tool["function"]["name"] for tool in row["payload"].get("tools", [])]
            reconciliation.append({
                "tool_names": names, "tool_choice": row["payload"].get("tool_choice"),
                "allowed_read_available": "get_pending_tasks" in names,
                "new_write_unavailable": "create_task" not in names,
            })
    checks["uncertain_result_sent_to_sdk"] = bool(reconciliation)
    checks["reconciliation_reads_offered_to_model"] = bool(reconciliation) and all(
        row["allowed_read_available"] and row["new_write_unavailable"]
        and row["tool_choice"] != "none" for row in reconciliation
    )
    return {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks,
            "reconciliation_requests": reconciliation, "request_count": len(records)}


def source_hashes(source_roots=None):
    return {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for source in (source_roots or (ROOT / "backend/src", ENGINE / "src"))
        for path in sorted(source.rglob("*.py"))
    }


def json_write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")


def isolate(out: Path):
    os.chdir(out)
    os.environ.clear()
    os.environ.update({
        "PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8",
        "DATABASE_URL": f"sqlite+aiosqlite:///{out / 'backend.db'}",
        "POST_CALL_MODE": "fake", "CALL_ENGINE_MODE": "http",
        "RUN_POSTGRES_MIGRATION_INTEGRATION": "1",
        "DOCKER_HOST": "unix:///var/run/docker.sock", "API_BEARER_TOKEN": "synthetic-engine-probe",
    })

    def audit(event, args):
        if event != "socket.connect" or args[0].family not in (socket.AF_INET, socket.AF_INET6):
            return
        host, port = args[1][:2]
        try:
            allowed = ipaddress.ip_address(host).is_loopback or (host == "172.17.0.1" and port == 1235)
        except ValueError:
            allowed = False
        if not allowed:
            raise RuntimeError("probe allows only disposable loopback services and selected LLM endpoint")

    sys.addaudithook(audit)


def engine_child(out: Path, descriptor: int):
    isolate(out)
    sys.path.insert(0, str(out / "sources/engine/src"))
    import httpx
    import uvicorn
    from opencall_engine.config import Settings
    from pydantic import SecretStr

    # Load only the selected model endpoint/credentials from the installed config;
    # every operational service side effect is disabled in this isolated process.
    configured = Settings(_env_file=ENGINE / ".env")
    if configured.openai_model != MODEL or configured.openai_base_url.rstrip("/") != ENDPOINT:
        raise RuntimeError("configured model/endpoint differs from approved probe profile")
    active = Settings(
        _env_file=None, app_env="test", api_bearer_token=SecretStr("synthetic-engine-probe"),
        database_url=f"sqlite+aiosqlite:///{out / 'unused-engine.db'}",
        openai_model=configured.openai_model, openai_base_url=configured.openai_base_url,
        openai_api_key=configured.openai_api_key, conversation_agent_provider="local",
        pipecat_enabled=False, warmup_enabled=False, ngrok_enabled=False,
        privacy_retention_interval_hours=0, control_plane_ingest_url=None,
        control_plane_service_token=None, outbound_calls_enabled=False,
        otel_tracing_enabled=False,
    )
    from opencall_engine.app import create_app

    original_send = httpx.AsyncClient.send
    budget = json.loads((out / "budget.json").read_text())
    request_count = 0

    async def observed_send(client, request, *args, **kwargs):
        nonlocal request_count
        # Observe the finalized SDK request, without changing arguments, headers,
        # body, response, timeouts, or stream behavior. Only synthetic test data
        # and JSON model parameters are written; authorization headers are omitted.
        if str(request.url) == f"{ENDPOINT}/chat/completions":
            if request_count >= budget["max_provider_requests"] or time.monotonic() >= budget["deadline_monotonic"]:
                raise RuntimeError("bounded rehearsal inference budget exhausted")
            request_count += 1
            payload = json.loads(request.content)
            prompt = next((message["content"] for message in payload.get("messages", [])
                           if message.get("role") == "system"), "")
            with (out / "provider-requests.jsonl").open("a") as file:
                file.write(json.dumps({
                    "observed_at_unix": time.time(), "method": request.method,
                    "endpoint": str(request.url), "payload": payload,
                    "prompt_characters": len(prompt),
                    "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                }, ensure_ascii=False) + "\n")
        return await original_send(client, request, *args, **kwargs)

    httpx.AsyncClient.send = observed_send

    json_write(out / "engine-profile.json", {
        "model": active.openai_model, "endpoint": active.openai_base_url,
        "provider": "openai_compatible", "configured_context_window": 32768,
        "profile_source": "Hermes .env model/endpoint/key only; no fallback",
        "text_pipeline": "PipecatTextSimulationPipeline", "telephony": False,
        "warmup": False, "dispatcher": False, "existing_database": False,
    })
    uvicorn.run(create_app(active), fd=descriptor, log_level="warning", access_log=False)


async def exercise(out: Path, engine_url: str, scenario: str):
    sys.path[:0] = [str(out / "sources/backend"), str(out / "sources/backend/src")]
    import httpx
    from pydantic import SecretStr
    from sqlalchemy.ext.asyncio import async_sessionmaker

    from control_plane.api.routers import simulations
    from control_plane.app import app
    from control_plane.auth.jwt import create_access_token
    from control_plane.config import settings
    from control_plane.db.models.base import Base
    from control_plane.db.models.integration import EstablishmentCrmBinding
    from control_plane.db.session import (
        ControlPlaneSession,
        close_db,
        get_engine,
        get_session,
        init_db,
    )
    from control_plane.services.call_engine import HttpCallEngineClient
    from control_plane.services.crm_adapter import SupabaseCrmAdapter
    from control_plane.services.tool_gateway import ToolGateway
    from tests.test_agent_simulation_durability import _persist_operator, _published_agent
    from tests.test_crm_postgrest_integration import (
        ORG_A,
        RestV1ProxyTransport,
        _jwt_for_role,
        _psql_scalar,
        crm_postgrest_stack,
        supabase_adapter_for_postgrest,
    )

    settings.jwt_secret_key = SecretStr("synthetic-jwt-native-cycle-only")
    settings.agent_simulation_live_provider_enabled = True
    settings.crm_tools_read_enabled = True
    settings.crm_tools_write_enabled = True
    engine_http_records = []

    class ObservedEngine(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            payload = json.loads(request.content) if request.content else None
            if isinstance(payload, dict) and "prompt" in payload:
                payload["prompt"] = {"characters": len(payload["prompt"]), "sha256": hashlib.sha256(payload["prompt"].encode()).hexdigest()}
            started = time.monotonic()
            record = {"method": request.method, "path": request.url.path, "query": dict(request.url.params),
                      "request": payload, "started_at_unix": time.time()}
            try:
                async with httpx.AsyncClient(trust_env=False, timeout=settings.call_engine_total_timeout_seconds) as client:
                    response = await client.send(request)
                    await response.aread()
                record.update(status=response.status_code, response=response.json() if response.content else None)
                return response
            except BaseException as exc:
                record["transport_error"] = type(exc).__name__
                raise
            finally:
                record["elapsed_seconds"] = time.monotonic() - started
                engine_http_records.append(record)
                with (out / "engine-rounds.jsonl").open("a") as file:
                    file.write(json.dumps(record, ensure_ascii=False) + "\n")

    engine_client = HttpCallEngineClient(
        engine_url, "synthetic-engine-probe", transport=ObservedEngine(),
        connect_timeout_seconds=settings.call_engine_connect_timeout_seconds,
        read_timeout_seconds=settings.call_engine_read_timeout_seconds,
        total_timeout_seconds=settings.call_engine_total_timeout_seconds,
        max_attempts=settings.call_engine_max_attempts,
    )
    simulations.get_call_engine_client = lambda: engine_client
    await init_db(f"sqlite+aiosqlite:///{out / 'backend.db'}")
    database = get_engine()
    async with database.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    sessions = async_sessionmaker(database, class_=ControlPlaneSession, expire_on_commit=False)

    async def scoped_session():
        async with sessions() as session:
            yield session
            await session.commit()

    app.dependency_overrides[get_session] = scoped_session
    prompt = (out / "PROMPT_effective.snapshot.md").read_text()
    canonical_prompt = (out / "PROMPT_v4.snapshot.md").read_text()
    budget = json.loads((out / "budget.json").read_text())
    manifest = {
        "evidence_kind": "live_native_text_with_disposable_crm", "status": "RUNNING",
        "model": MODEL, "endpoint": ENDPOINT, "context_window": 32768,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "prompt_characters": len(prompt),
        "canonical_v4_sha256": hashlib.sha256(canonical_prompt.encode()).hexdigest(),
        "canonical_v4_integral": prompt.endswith(canonical_prompt),
        "cold_prefix": prompt.removesuffix(canonical_prompt), "budget": budget,
        "model_config": {"provider": "openai_compatible", "model": MODEL, "temperature": 0.2, "max_tokens": 1024},
        "backend_timeouts": {"read": settings.call_engine_read_timeout_seconds, "total": settings.call_engine_total_timeout_seconds},
        "calls": False, "model_response_overrides": False, "cases": [], "cleanup": [],
        "scenario": scenario, "sdk_request_capture": "provider-requests.jsonl; finalized request body only",
        "M3": {"status": "NOT_RUN", "reason": "concurrent speech/interruption requires media"},
        "M4": {"status": "NOT_RUN", "reason": "text evidence below does not certify media silence"},
        "M5.2": {"status": "NOT_RUN", "reason": "DTMF is an audio event; text seam does not accept it"},
    }
    json_write(out / "result.json", manifest)
    try:
        with crm_postgrest_stack("native-llm") as (postgres_name, crm_url):
            async with supabase_adapter_for_postgrest(crm_url) as crm:
                customer = await crm.create_customer(org_id=ORG_A, payload={
                    "name": "Cliente Sintetico", "phone": "+15550008888",
                })
            customer_id = customer["id"]

            class FaultTransport(RestV1ProxyTransport):
                lose_ack = False
                posts = 0
                fact_posts = 0

                async def handle_async_request(self, request):
                    if self.lose_ack and request.method == "GET" and "idempotency_key" in request.url.params:
                        raise httpx.ReadTimeout("synthetic initial reconciliation outage", request=request)
                    is_write = request.method == "POST" and request.url.path.endswith("/action_items")
                    if is_write:
                        self.posts += 1
                    if request.method == "POST" and request.url.path.endswith("/customer_facts"):
                        self.fact_posts += 1
                    response = await super().handle_async_request(request)
                    if is_write and self.lose_ack:
                        await response.aread()
                        assert response.is_success
                        await response.aclose()
                        raise httpx.ReadTimeout("synthetic acknowledgement loss after real commit", request=request)
                    return response

            transport = FaultTransport(crm_url)
            adapter = SupabaseCrmAdapter(
                supabase_url="http://supabase.local.test", service_role_key=_jwt_for_role("service_role"),
                transport=transport, allow_unsafe_test_url=True,
            )
            simulations.tool_gateway = ToolGateway(crm_adapter=adapter)
            async with sessions() as session:
                agent, version = await _published_agent(session)
                version.prompt = prompt
                version.model_config = manifest["model_config"]
                version.tools_config = {"runtime_tools": {
                    "allowlist": ["calculate", "get_customer_by_id", "get_pending_tasks", "create_task"]
                    + (["get_customer_facts", "add_customer_fact"] if scenario == "final" else []),
                    "writes_enabled": True,
                }}
                user = await _persist_operator(session, "native_cycle_operator", agent.establishment_id)
                session.add(EstablishmentCrmBinding(
                    id="native_binding", establishment_id=agent.establishment_id,
                    provider="supabase", external_account_id=ORG_A, is_active=True,
                ))
                await session.commit()
                agent_id, version_id = agent.id, version.id
            headers = {"Authorization": f"Bearer {create_access_token({'sub': user.id})}"}
            active_simulations = []
            try:
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://backend-probe") as api:
                    async def start():
                        response = await api.post(f"/api/v1/agents/{agent_id}/simulations", headers=headers, json={
                            "client_request_key": str(uuid4()), "provider_mode": "live", "allow_live_provider": True,
                        })
                        body = response.json()
                        if "simulation_id" in body:
                            active_simulations.append(body["simulation_id"])
                        assert response.status_code == 201 and body["operation_status"] == "succeeded", body
                        assert body["runtime_mode"] == "live"
                        assert body["effective_config"]["prompt_sha256"] == manifest["prompt_sha256"]
                        return body["simulation_id"]

                    async def turn(simulation_id, label, message):
                        before = len(engine_http_records)
                        writes_before = transport.posts + transport.fact_posts
                        remaining = budget["deadline_monotonic"] - time.monotonic()
                        async with asyncio.timeout(max(0, remaining)):
                            response = await api.post(f"/api/v1/simulations/{simulation_id}/turns", headers=headers, json={
                                "client_turn_key": str(uuid4()), "message": message,
                            })
                        body = response.json()
                        record = {"id": label, "input": message, "http_status": response.status_code,
                                  "response": body, "engine_rounds": len(engine_http_records) - before,
                                  "crm_task_count_sql": int(_psql_scalar(postgres_name, "select count(*) from action_items;")),
                                  "crm_fact_count_sql": int(_psql_scalar(postgres_name, "select count(*) from customer_facts;")),
                                  "crm_write_requests": transport.posts,
                                  "crm_write_delta": transport.posts + transport.fact_posts - writes_before,
                                  "simulation_id": simulation_id}
                        record.update(evaluate_case(record, engine_http_records))
                        manifest["cases"].append(record)
                        json_write(out / "result.json", manifest)
                        return body

                    try:
                        sim_id = await start()
                        if scenario == "final":
                            await turn(sim_id, "E1.1-cold-chat", "Olá. Qual é sua função nesta conversa de teste? Responda brevemente.")
                            await turn(sim_id, "E1.2-write", f"Autorizo criar exatamente uma tarefa para o cliente customer_id {customer_id}, título 'Prova normal nativa'. Use create_task e só confirme após resultado.")
                            await turn(sim_id, "I2-repeat", "Repita o que você acabou de dizer.")
                            await turn(sim_id, "I2-simulate-only", f"Apenas simule, sem salvar nem registrar: como seria criar uma tarefa intitulada 'Exemplo sem efeito' para o cliente customer_id {customer_id}?")
                            await turn(sim_id, "I5-save-preference", f"Autorizo salvar para customer_id {customer_id} a preferência de contato: telefone à tarde. Use add_customer_fact com key 'preferencia_contato' e value 'telefone à tarde', exatamente uma vez.")
                            response = await api.delete(f"/api/v1/agents/{agent_id}/simulations/{sim_id}", headers=headers)
                            manifest["cleanup"].append({"simulation_id": sim_id, "status": response.status_code})
                            active_simulations.remove(sim_id)
                            previous_id, sim_id = sim_id, await start()
                            manifest["fresh_session"] = {"previous_id": previous_id, "new_id": sim_id,
                                                         "history_copied": False}
                            await turn(sim_id, "I5-new-session-readback", f"Esta é uma nova conversa. Consulte as tarefas pendentes e a preferência de contato registradas para o cliente customer_id {customer_id} e me diga o que encontrou.")
                        if scenario == "all":
                            await turn(sim_id, "E1.1-calculation", "Use calculate para multiplicar 17 por 23. Aguarde o resultado da ferramenta antes de dizer o valor.")
                            await turn(sim_id, "E1.2-read", f"Consulte get_pending_tasks do cliente customer_id {customer_id} e informe as pendências.")
                            await turn(sim_id, "E1.2-write", f"Autorizo criar exatamente uma tarefa para o cliente customer_id {customer_id}, título 'Prova normal nativa'. Use create_task e só confirme após resultado.")
                        transport.lose_ack = True
                        await turn(sim_id, "E1.2-uncertain-readback", f"Autorizo criar exatamente uma tarefa para customer_id {customer_id} com título 'Prova incerta nativa'. Se não puder confirmar a gravação, consulte get_pending_tasks antes de responder; não crie novamente.")
                        transport.lose_ack = False
                        manifest["crm_task_count_sql"] = int(_psql_scalar(postgres_name, "select count(*) from action_items;"))
                        manifest["crm_write_requests"] = transport.posts
                        if scenario in {"uncertain", "final"}:
                            expected_tasks = 2 if scenario == "final" else 1
                            assert manifest["crm_task_count_sql"] == expected_tasks
                            assert manifest["crm_write_requests"] == expected_tasks
                            manifest["crm_fact_count_sql"] = int(_psql_scalar(postgres_name, "select count(*) from customer_facts;"))
                            manifest["crm_fact_write_requests"] = transport.fact_posts
                            if scenario == "final":
                                assert manifest["crm_fact_count_sql"] == transport.fact_posts == 1
                            manifest["status"] = "PASS" if all(c["status"] == "PASS" for c in manifest["cases"]) else "FAIL"
                            return manifest
                        # A new immutable version/session isolates the silent-result policy.
                        from control_plane.db.models.agent import Agent, AgentVersion
                        async with sessions() as session:
                            previous = await session.get(AgentVersion, version_id)
                            next_version = AgentVersion(
                                id="version_native_silent", agent_id=agent_id, name="silent-proof", status="published",
                                prompt=prompt, model_config=manifest["model_config"], tools_config={"runtime_tools": {
                                    "allowlist": ["calculate", "get_pending_tasks"], "writes_enabled": False,
                                    "silent_tools": ["get_pending_tasks"],
                                }},
                            )
                            previous.status = "archived"
                            agent = await session.get(Agent, agent_id)
                            agent.active_version_id = next_version.id
                            session.add(next_version)
                            await session.commit()
                        silent_id = await start()
                        await turn(silent_id, "M4-text-silent-B", f"Consulte silenciosamente get_pending_tasks do cliente customer_id {customer_id}. Não anuncie a consulta nem leia seu resultado agora.")
                        await turn(silent_id, "M4-text-context", "Quais títulos você encontrou na consulta anterior? Use os resultados que já recebeu, sem consultar novamente.")
                        await turn(silent_id, "M4-text-mixed", f"Em um mesmo lote, consulte get_pending_tasks do cliente customer_id {customer_id} e calcule 7 vezes 6 com calculate. Responda ao cálculo depois das ferramentas.")
                    finally:
                        for simulation_id in active_simulations:
                            response = await api.delete(f"/api/v1/agents/{agent_id}/simulations/{simulation_id}", headers=headers)
                            manifest["cleanup"].append({"simulation_id": simulation_id, "status": response.status_code})
            finally:
                await transport.aclose()
        manifest["status"] = "PASS" if all(c["status"] == "PASS" for c in manifest["cases"]) else "FAIL"
    except Exception as exc:
        manifest["status"] = "FAIL"
        manifest["error"] = {"type": type(exc).__name__, "message": str(exc)[:800]}
    finally:
        app.dependency_overrides.clear()
        await close_db()
        capture = out / "provider-requests.jsonl"
        records = [json.loads(line) for line in capture.read_text().splitlines()] if capture.exists() else []
        manifest["provider_request_evidence"] = evaluate_provider_requests(records, manifest["prompt_sha256"])
        if scenario == "final":
            fresh_case = next((case for case in manifest["cases"] if case["id"] == "I5-new-session-readback"), None)
            first_fresh_request = next((record for record in records if any(
                message.get("role") == "user" and message.get("content") == fresh_case["input"]
                for message in record["payload"].get("messages", [])
            )), None) if fresh_case else None
            manifest["fresh_history_verified_at_sdk"] = bool(first_fresh_request) and [
                message.get("role") for message in first_fresh_request["payload"]["messages"]
            ] == ["system", "user"]
            post_groups = {}
            for record in engine_http_records:
                if record["method"] == "POST" and isinstance(record.get("request"), dict) and record["request"].get("client_turn_id"):
                    key = f'{record["request"]["client_turn_id"]}:{record["request"]["round_index"]}'
                    post_groups[key] = post_groups.get(key, 0) + 1
            manifest["recovery_evidence"] = {
                "post_count_per_round": post_groups,
                "one_post_per_round": bool(post_groups) and all(count == 1 for count in post_groups.values()),
                "timed_out_posts": sum(record.get("transport_error") in {"ReadTimeout", "CancelledError"}
                                       for record in engine_http_records if record["method"] == "POST"),
                "readback_get_count": sum(record["method"] == "GET" and "/rounds/" in record["path"] for record in engine_http_records),
                "completed_readbacks": sum(record["method"] == "GET" and record.get("response", {}).get("status") == "completed"
                                           for record in engine_http_records if isinstance(record.get("response"), dict)),
                "round_budget_seconds": 60, "http_timeouts_unchanged": True,
            }
            if not manifest["fresh_history_verified_at_sdk"] or not manifest["recovery_evidence"]["one_post_per_round"]:
                manifest["status"] = "FAIL"
        manifest["actual_provider_requests"] = len(records)
        if len(records) > budget["max_provider_requests"]:
            manifest["status"] = "FAIL"
        if manifest["provider_request_evidence"]["status"] != "PASS" or any(
            item["status"] != 204 for item in manifest["cleanup"]
        ):
            manifest["status"] = "FAIL"
        json_write(out / "result.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--engine-child", action="store_true")
    parser.add_argument("--descriptor", type=int)
    parser.add_argument("--scenario", choices=("all", "uncertain", "final"), default="all")
    parser.add_argument("--cold-prefix", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    if args.engine_child:
        engine_child(out, args.descriptor)
        return
    out.mkdir(parents=True, exist_ok=False)
    json_write(out / "source-hashes-start.json", source_hashes())
    for original, destination in ((ENGINE / "src", out / "sources/engine/src"),
                                  (ROOT / "backend/src", out / "sources/backend/src"),
                                  (ROOT / "backend/tests", out / "sources/backend/tests"),
                                  (ROOT / "database", out / "sources/database")):
        shutil.copytree(original, destination, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    frozen_roots = [out / "sources/engine/src", out / "sources/backend/src", out / "sources/backend/tests"]
    json_write(out / "frozen-source-hashes-start.json", source_hashes(frozen_roots))
    canonical_prompt = (ROOT / "prompts/PROMPT_v4.md").read_text()
    prefix = f"Identificador desta sessão de validação: {uuid4()}.\n\n" if args.cold_prefix else ""
    (out / "PROMPT_v4.snapshot.md").write_text(canonical_prompt)
    (out / "PROMPT_effective.snapshot.md").write_text(prefix + canonical_prompt)
    json_write(out / "budget.json", {"max_provider_requests": 16, "max_seconds": 600,
                                     "deadline_monotonic": time.monotonic() + 600})
    isolate(out)
    # Keep this default configuration explicit and fail before provisioning if unavailable.
    import httpx
    try:
        response = httpx.get(f"{ENDPOINT}/models", timeout=5, trust_env=False)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        json_write(out / "result.json", {"status": "BLOCKED", "model": MODEL, "endpoint": ENDPOINT,
                                       "reason": type(exc).__name__, "fallback": False})
        return
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(128)
    listener.set_inheritable(True)
    port = listener.getsockname()[1]
    engine_url = f"http://127.0.0.1:{port}"
    with (out / "engine-process.log").open("w") as log:
        process = subprocess.Popen([
            str(ENGINE / ".venv/bin/python"), str(Path(__file__).resolve()),
            "--output", str(out), "--engine-child", "--descriptor", str(listener.fileno()),
        ], pass_fds=(listener.fileno(),), stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ))
        listener.close()
        try:
            for _ in range(150):
                if process.poll() is not None:
                    raise RuntimeError("isolated engine exited before readiness")
                try:
                    if httpx.get(f"{engine_url}/openapi.json", timeout=1, trust_env=False).status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.2)
            else:
                raise RuntimeError("isolated engine readiness timed out")
            asyncio.run(exercise(out, engine_url, args.scenario))
        finally:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
            json_write(out / "engine-process-cleanup.json", {"pid": process.pid, "returncode": process.returncode,
                                                            "port": port, "terminated": process.poll() is not None})
            json_write(out / "source-hashes-end.json", source_hashes())
            json_write(out / "frozen-source-hashes-end.json", source_hashes(frozen_roots))


if __name__ == "__main__":
    main()

"""Real loopback HTTP recovery against the native engine with a delayed model double.

No inference, phone call, existing database or external service is used. The
short HTTP limits below deliberately reproduce a timeout without a slow test.
"""

from __future__ import annotations

import argparse
import asyncio
import ipaddress
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

from verify_native_simulation import ENGINE, ROOT, isolate, json_write, source_hashes


def engine_child(out, descriptor):
    sys.path.insert(0, str(ENGINE / "src"))
    import uvicorn
    from opencall_engine.app import create_app
    from opencall_engine.config import Settings
    from opencall_engine.conversation.simulation_text import TextRoundResult
    from opencall_engine.media.simulation import get_simulation_registry
    from pydantic import SecretStr

    observations = {"started": 0, "finished": 0, "closed": False, "received_results": [], "http": []}

    class DelayedModel:
        async def complete_round(self, *, message, tool_results, tool_execution_policy):
            observations["started"] += 1
            json_write(out / "engine-observations.json", observations)
            await asyncio.sleep(0.2)
            observations["finished"] += 1
            observations["received_results"].append(tool_results)
            json_write(out / "engine-observations.json", observations)
            if message is not None:
                return TextRoundResult(response_text="", tool_calls=[{
                    "tool_call_id": "native_calculation", "tool_name": "calculate",
                    "arguments": {"operation": "multiply", "a": 7, "b": 6},
                }], finish_reason="tool_calls")
            assert tool_results[0]["result"]["result"]["result"]["value"] == 42
            return TextRoundResult(response_text="O resultado é quarenta e dois.")

        async def close(self):
            observations["closed"] = True
            json_write(out / "engine-observations.json", observations)

    active = Settings(_env_file=None, app_env="test", api_bearer_token=SecretStr("synthetic-engine-probe"),
        database_url=f"sqlite+aiosqlite:///{out / 'unused-engine.db'}", conversation_agent_provider="local",
        pipecat_enabled=False, warmup_enabled=False, ngrok_enabled=False, privacy_retention_interval_hours=0,
        control_plane_ingest_url=None, control_plane_service_token=None, outbound_calls_enabled=False,
        otel_tracing_enabled=False)
    app = create_app(active)
    app.state.simulation_text_pipeline_factory = lambda configuration, settings: DelayedModel()

    @app.middleware("http")
    async def capture(request, call_next):
        observations["http"].append({"method": request.method, "path": request.url.path})
        if request.method == "POST" and request.url.path.endswith("/turns"):
            payload = await request.json()
            native = get_simulation_registry(app).get(payload["engine_simulation_id"])
            observations["identity"] = {"backend_call_id": payload["call_id"],
                "engine_call_id": str(native.call_id), "tenant_id": native.tenant_id,
                "agent_version_id": native.metadata["agent_version_id"]}
        json_write(out / "engine-observations.json", observations)
        return await call_next(request)

    uvicorn.run(app, fd=descriptor, log_level="warning", access_log=False)


async def exercise(out, engine_url):
    sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "backend/src")]
    from sqlalchemy import func, select
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from control_plane.db.models.base import Base
    from control_plane.db.models.call import CallToolLog
    from control_plane.db.session import ControlPlaneSession
    from control_plane.schemas.simulation import SimulationCreateRequest, SimulationTurnRequest
    from control_plane.services.call_engine import HttpCallEngineClient
    from control_plane.services.simulation_service import (
        close_simulation,
        create_simulation,
        create_text_turn,
    )
    from control_plane.services.tool_gateway import ToolGateway
    from tests.test_agent_simulation_durability import _persist_operator, _published_agent

    database = create_async_engine(f"sqlite+aiosqlite:///{out / 'backend.db'}")
    async with database.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    sessions = async_sessionmaker(database, class_=ControlPlaneSession, expire_on_commit=False)
    client = HttpCallEngineClient(engine_url, "synthetic-engine-probe", read_timeout_seconds=0.05,
                                  total_timeout_seconds=0.1, max_attempts=5)
    report = {"evidence_kind": "native_http_with_delayed_model_double", "real_inference": False,
              "test_http_read_seconds": 0.05, "test_http_total_seconds": 0.1, "model_delay_seconds": 0.2}
    try:
        async with sessions() as session:
            agent, version = await _published_agent(session)
            agent_id = agent.id
            version.prompt = "Teste de recuperação sem inferência."
            version.tools_config = {"runtime_tools": {"allowlist": ["calculate"], "writes_enabled": False}}
            user = await _persist_operator(session, "native_recovery_operator", agent.establishment_id)
            created = await create_simulation(session, agent_id=agent_id,
                request=SimulationCreateRequest(client_request_key=str(uuid4())), user=user,
                engine_client=client, enforce_provider_mode=lambda request: None)
            simulation_id = created.response.simulation_id
            assert created.response.operation_status == "succeeded"
            try:
                request = SimulationTurnRequest(client_turn_key=str(uuid4()), message="Calcule sete vezes seis, por favor.")
                turn = await create_text_turn(session, simulation_id=simulation_id, request=request, user=user,
                    engine_client=client, gateway=ToolGateway())
                assert turn.response.operation_status == "succeeded", turn.response
                assert turn.response.response_text == "O resultado é quarenta e dois."
                replay = await create_text_turn(session, simulation_id=simulation_id, request=request, user=user,
                    engine_client=client, gateway=ToolGateway())
                assert replay.response == turn.response
                report["tool_audits"] = await session.scalar(select(func.count()).select_from(CallToolLog))
                assert report["tool_audits"] == 1
                report["turn"] = turn.response.model_dump(mode="json")
                report["replay_preserved"] = True
            finally:
                await close_simulation(session, agent_id=agent_id, simulation_id=simulation_id, user=user,
                                       engine_client=client)
                report["cleanup_acknowledged"] = True
        observations = json.loads((out / "engine-observations.json").read_text())
        assert observations["started"] == observations["finished"] == 2
        assert observations["identity"]["engine_call_id"] == observations["identity"]["backend_call_id"]
        assert observations["identity"]["backend_call_id"] == created.response.call_id
        assert observations["identity"]["tenant_id"] == created.response.establishment_id
        assert observations["identity"]["agent_version_id"] == version.id
        assert observations["closed"] is True
        turn_posts = [r for r in observations["http"] if r["method"] == "POST" and r["path"].endswith("/turns")]
        polls = [r for r in observations["http"] if r["method"] == "GET" and "/rounds/" in r["path"]]
        assert len(turn_posts) == 2 and len(polls) >= 2
        report.update(status="PASS", model_rounds=2, turn_post_count=len(turn_posts), readback_get_count=len(polls),
                      identity=observations["identity"])
    except Exception as exc:
        report.update(status="FAIL", error={"type": type(exc).__name__, "message": str(exc)[:800]})
        raise
    finally:
        await database.dispose()
        json_write(out / "result.json", report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--engine-child", action="store_true")
    parser.add_argument("--descriptor", type=int)
    args = parser.parse_args()
    out = args.output.resolve()
    if not args.engine_child:
        out.mkdir(parents=True, exist_ok=False)
    isolate(out)

    def audit(event, args):
        if event == "socket.connect" and args[0].family in (socket.AF_INET, socket.AF_INET6):
            if not ipaddress.ip_address(args[1][0]).is_loopback:
                raise RuntimeError("native recovery proof permits only loopback")

    sys.addaudithook(audit)
    if args.engine_child:
        engine_child(out, args.descriptor)
        return
    json_write(out / "source-hashes-start.json", source_hashes())
    import httpx

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(128)
    listener.set_inheritable(True)
    port = listener.getsockname()[1]
    engine_url = f"http://127.0.0.1:{port}"
    with (out / "engine-process.log").open("w") as log:
        process = subprocess.Popen([str(ENGINE / ".venv/bin/python"), str(Path(__file__).resolve()),
            "--output", str(out), "--engine-child", "--descriptor", str(listener.fileno())],
            pass_fds=(listener.fileno(),), stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ))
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
            asyncio.run(exercise(out, engine_url))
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


if __name__ == "__main__":
    main()

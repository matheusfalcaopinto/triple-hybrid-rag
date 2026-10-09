"""Run inside the deployed backend container, via verify-restart.sh.

Creates one explicitly fake call in the migrated demo tenant. Output contains
only record IDs and checks; credentials are read from settings and never printed.
This verifies durable state, not the engine's in-memory conversation sessions.
"""

import asyncio
import json
import sys
from datetime import UTC, datetime
from uuid import uuid4

import httpx
from control_plane.config import settings
from control_plane.events.broker import EventBroker
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

TENANT = "demo_est_aurora"
SIMULATION = "sim_2627225c5c26"
TURN = "stn_6d0e1a687bbe"
CHECK = "initialization"


def require(condition, label):
    global CHECK
    CHECK = label
    if not condition:
        raise AssertionError(label)


async def verify():
    global CHECK
    mode = sys.argv[1]
    require(mode in {"before", "after"}, "supported phase")
    report = json.loads(sys.argv[2]) if mode == "after" else {"checks": []}
    require(settings.call_engine_mode == "http", "HTTP engine configured")
    require(
        settings.call_engine_base_url == "http://call-engine:8000",
        "migration Docker engine address",
    )
    require(
        "@control-db:5432/control_plane" in settings.database_url,
        "migration Docker product database",
    )
    require(settings.redis_url == "redis://redis:6379/0", "shared Docker Redis")
    require(not settings.campaign_dialer_enabled, "automatic campaign dialing disabled")

    broker = EventBroker(settings.redis_url)
    redis = Redis.from_url(settings.redis_url, decode_responses=True)
    database = create_async_engine(settings.database_url)
    try:
        async with (
            httpx.AsyncClient(base_url="http://127.0.0.1:8000", trust_env=False, timeout=30) as api,
            httpx.AsyncClient(
                base_url=settings.call_engine_base_url, trust_env=False, timeout=30
            ) as engine,
        ):
            CHECK = "demo login"
            login = await api.post(
                "/api/v1/auth/login",
                json={
                    "email": "admin@demo.opencall.example.com",
                    "password": "DemoVoiceAgent#2026",
                },
            )
            require(login.status_code == 200, "demo login")
            user_headers = {"Authorization": "Bearer " + login.json()["access_token"]}
            engine_headers = {
                "Authorization": "Bearer " + settings.call_engine_service_bearer_token,
                "X-OpenCall-Contract-Version": "1",
            }

            if mode == "before":
                CHECK = "subscribe to shared Redis events"
                queue = await broker.subscribe(TENANT, "calls")
                run_id = uuid4().hex
                CHECK = "create explicit fake call"
                response = await api.post(
                    "/api/v1/calls/outbound",
                    params={"establishment_id": TENANT},
                    headers={**user_headers, "Idempotency-Key": "server-restart-" + run_id},
                    json={
                        "provider": "fake",
                        "channel": "pstn",
                        "to_e164": "+5511999990101",
                        "from_e164": "+551140420260",
                        "agent_id": "demo_agent_lia",
                        "agent_version_id": "demo_agent_lia_v1",
                    },
                )
                require(response.status_code == 201, "new fake call created")
                call = response.json()
                require(
                    call["provider"] == "fake" and call["provider_call_sid"] is None,
                    "fake provider without external call SID",
                )
                require(call["outbound_dispatch_status"] == "dispatched", "engine dispatch")
                report.update(
                    {key: call[key] for key in ("call_id", "engine_call_id", "product_call_id")}
                )
                report["redis_key"] = "voice-agent-migration:restart:" + run_id
                CHECK = "automatic engine callback through Redis across processes"
                async with asyncio.timeout(30):
                    while True:
                        event = await queue.get()
                        if (
                            event.get("data", {}).get("engine_call_id") == call["engine_call_id"]
                            and event.get("type") == "call.created"
                        ):
                            break
                report["checks"].append("automatic call.created callback and shared Redis delivery")
                await redis.set(report["redis_key"], "persistent", ex=86400)
            else:
                require(report.get("status") == "awaiting restart", "valid before report")
                require(
                    str(report.get("redis_key", "")).startswith("voice-agent-migration:restart:"),
                    "verification Redis key namespace",
                )
                CHECK = "Redis AOF persistence"
                require(
                    await redis.get(report["redis_key"]) == "persistent",
                    "Redis key survived restart",
                )
                report["checks"].append("Redis AOF survived container restart")

            cid, eid = report["call_id"], report["engine_call_id"]
            CHECK = "service authorization"
            for client, path in ((api, "/api/v1/auth/me"), (engine, f"/v1/calls/{eid}")):
                require(
                    (await client.get(path)).status_code in (401, 403),
                    "unauthenticated access rejected",
                )
            CHECK = "durable product and engine call readback"
            product = await api.get(f"/api/v1/calls/{cid}", headers=user_headers)
            remote = await engine.get(f"/v1/calls/{eid}", headers=engine_headers)
            require(product.status_code == remote.status_code == 200, "call in both databases")
            for response in (product, remote):
                require(
                    response.json()["provider"] == "fake"
                    and response.json()["provider_call_sid"] is None,
                    "persisted call remains fake without external SID",
                )
            require(product.json()["engine_call_id"] == eid, "product engine reference")
            require(
                remote.json()["product_call_id"] == report["product_call_id"],
                "engine product reference",
            )
            events = await engine.get(
                f"/v1/calls/{eid}/events", headers=engine_headers, params={"after_sequence": 0}
            )
            require(events.status_code == 200, "engine event readback")
            require(
                any(e["event_type"] == "call.created" for e in events.json()["items"]),
                "engine call.created persisted",
            )
            CHECK = "backend event projection"
            async with database.connect() as connection:
                rows = (
                    await connection.execute(
                        text(
                            "SELECT event_type, projection_status FROM call_engine_event_inbox "
                            "WHERE engine_call_id=:eid"
                        ),
                        {"eid": eid},
                    )
                ).all()
                require(
                    any(
                        r.event_type == "call.created" and r.projection_status == "projected"
                        for r in rows
                    ),
                    "callback projected into backend",
                )
                revision = (
                    await connection.execute(text("SELECT version_num FROM alembic_version"))
                ).scalar_one()
                require(revision == "4d5e6f7a8b9c", "backend migration head")

            CHECK = "migrated UI simulation history"
            history = await api.get(
                f"/api/v1/agents/demo_agent_lia/simulations/{SIMULATION}/turns",
                headers=user_headers,
            )
            require(history.status_code == 200, "simulation history available")
            require(
                any(t["turn_id"] == TURN for t in history.json()["items"]),
                "server browser smoke turn persisted",
            )
            for name, client in (("backend", api), ("engine", engine)):
                for path in ("/healthz", "/readyz"):
                    CHECK = name + path
                    require((await client.get(path)).status_code == 200, CHECK)
            report["checks"].append(mode + ": auth, calls, events, UI history and readiness passed")
            if mode == "after":
                await redis.delete(report["redis_key"])
            report["status"] = "passed" if mode == "after" else "awaiting restart"
            report[mode + "_at"] = datetime.now(UTC).isoformat()
            print(json.dumps(report, indent=2))
    finally:
        await broker.stop()
        await redis.aclose()
        await database.dispose()


if __name__ == "__main__":
    try:
        asyncio.run(verify())
    except Exception as error:
        # Exception bodies can contain connection URLs or provider responses.
        print(
            json.dumps({"status": "failed", "check": CHECK, "error_type": type(error).__name__}),
            file=sys.stderr,
        )
        sys.exit(1)

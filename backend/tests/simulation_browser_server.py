"""Isolated real-API browser fixture; never installed as an application entrypoint.

The browser harness owns migration/seeding and the temporary SQLite directory.
Only the engine adapter is replaced. Product authentication, authorization,
transactions, simulator routes and gateway audit reads remain real.
"""

from __future__ import annotations

import asyncio
import os
import secrets
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, ConfigDict
from sqlalchemy import func, select
from sqlalchemy.engine import make_url

from control_plane.config import settings
from control_plane.db.models.call import CallToolLog
from control_plane.db.models.simulation import AgentSimulation, AgentSimulationTurn
from control_plane.db.session import get_session_factory
from control_plane.services import call_engine
from control_plane.services.call_engine import (
    AgentSimulationResult,
    CallEngineError,
    FakeCallEngineClient,
    SimulateTextTurnCommand,
    SimulationTurnResult,
    StartAgentSimulationCommand,
)


class Controls(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    hold_create: bool = False
    hold_turn: bool = False
    fail_turn: bool = False


class CountingFakeEngine(FakeCallEngineClient):
    """Count executions rather than only requests or rendered UI messages."""

    def __init__(self) -> None:
        self.create_dispatches = 0
        self.turn_dispatches = 0
        self.create_gate = asyncio.Event()
        self.turn_gate = asyncio.Event()
        self.create_gate.set()
        self.turn_gate.set()
        self.fail_turn = False

    def configure(self, controls: Controls) -> None:
        self.fail_turn = controls.fail_turn
        for hold, gate in (
            (controls.hold_create, self.create_gate),
            (controls.hold_turn, self.turn_gate),
        ):
            if hold:
                gate.clear()
            else:
                gate.set()

    async def start_agent_simulation(
        self, command: StartAgentSimulationCommand, *, idempotency_key: str
    ) -> AgentSimulationResult:
        self.create_dispatches += 1
        result = await super().start_agent_simulation(command, idempotency_key=idempotency_key)
        await asyncio.wait_for(self.create_gate.wait(), timeout=30)
        return result

    async def simulate_text_turn(
        self, command: SimulateTextTurnCommand, *, idempotency_key: str
    ) -> SimulationTurnResult:
        self.turn_dispatches += 1
        result = await super().simulate_text_turn(command, idempotency_key=idempotency_key)
        await asyncio.wait_for(self.turn_gate.wait(), timeout=30)
        if self.fail_turn:
            raise CallEngineError("Synthetic reply loss after fake engine execution")
        return result


def _require_isolated_fixture() -> str:
    if os.environ.get("SIMULATION_BROWSER_FIXTURE") != "1":
        raise RuntimeError("Explicit isolated simulator browser fixture opt-in is required")
    fixture_dir = Path(os.environ.get("SIMULATION_BROWSER_FIXTURE_DIR", "")).resolve()
    temp_root = Path(os.environ.get("TMPDIR", "/tmp")).resolve()
    database = make_url(settings.database_url)
    database_path = Path(database.database or "").resolve()
    if (
        database.drivername != "sqlite+aiosqlite"
        or not fixture_dir.name.startswith("opencall-simulation-")
        or not fixture_dir.is_relative_to(temp_root)
        or fixture_dir == temp_root
        or database_path.parent != fixture_dir
        or not database_path.is_file()
    ):
        raise RuntimeError("Fixture needs a migrated SQLite file in its owned temporary directory")
    if (
        not settings.is_development
        or settings.call_engine_mode != "fake"
        or settings.agent_simulation_live_provider_enabled
        or settings.crm_tools_read_enabled
        or settings.crm_tools_write_enabled
        or settings.operator_handoff_enabled
        or settings.campaign_dialer_enabled
        or settings.redis_url
    ):
        raise RuntimeError("Fixture requires development/fake mode with live effects and Redis off")
    token = os.environ.get("SIMULATION_BROWSER_CONTROL_TOKEN", "")
    if len(token) < 32:
        raise RuntimeError("Fixture control token must have at least 32 characters")
    return token


def create_app() -> FastAPI:
    """Uvicorn --factory target, guarded before creating the product application."""
    token = _require_isolated_fixture()
    engine = CountingFakeEngine()
    # Install before importing routes/services so their usual accessor remains
    # the injection seam. Also replace the route seam if imported by test tooling.
    call_engine.get_call_engine_client = lambda: engine
    from control_plane.api.routers import simulations
    from control_plane.app import create_app as create_product_app

    setattr(simulations, "get_call_engine_client", lambda: engine)
    app = create_product_app()

    async def authorize_control(
        request: Request,
        supplied: Annotated[str | None, Header(alias="X-Simulation-Test-Control")] = None,
    ) -> None:
        if (
            request.client is None
            or request.client.host not in {"127.0.0.1", "::1"}
            or not secrets.compare_digest(supplied or "", token)
        ):
            raise HTTPException(status_code=403, detail="Test control denied")

    @app.post("/__simulation_test/control", dependencies=[Depends(authorize_control)])
    async def control(controls: Controls) -> dict[str, bool]:
        engine.configure(controls)
        return {"configured": True}

    @app.get("/__simulation_test/state", dependencies=[Depends(authorize_control)])
    async def state() -> dict[str, int]:
        async with get_session_factory()() as session:
            audits = await session.scalar(select(func.count()).select_from(CallToolLog))
            successes = await session.scalar(
                select(func.count()).select_from(CallToolLog).where(CallToolLog.outcome == "success")
            )
            simulations_count = await session.scalar(
                select(func.count()).select_from(AgentSimulation)
            )
            turns = await session.scalar(select(func.count()).select_from(AgentSimulationTurn))
        return {
            "create_dispatches": engine.create_dispatches,
            "turn_dispatches": engine.turn_dispatches,
            "tool_audits": int(audits or 0),
            "successful_tool_audits": int(successes or 0),
            "simulations": int(simulations_count or 0),
            "turns": int(turns or 0),
        }

    return app

"""Safety boundaries for the opt-in real API browser harness."""

from pathlib import Path

import pytest

from control_plane.config import settings
from control_plane.services.call_engine import CallEngineError, SimulateTextTurnCommand
from tests.simulation_browser_server import (
    Controls,
    CountingFakeEngine,
    _require_isolated_fixture,
)


def test_browser_fixture_requires_explicit_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SIMULATION_BROWSER_FIXTURE", raising=False)
    with pytest.raises(RuntimeError, match="opt-in"):
        _require_isolated_fixture()


@pytest.fixture
def isolated_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    fixture = tmp_path / "opencall-simulation-safety-test"
    fixture.mkdir()
    database = fixture / "test.db"
    database.touch()
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("SIMULATION_BROWSER_FIXTURE", "1")
    monkeypatch.setenv("SIMULATION_BROWSER_FIXTURE_DIR", str(fixture))
    monkeypatch.setenv("SIMULATION_BROWSER_CONTROL_TOKEN", "fixture-only-token-" + "x" * 32)
    monkeypatch.setattr(settings, "database_url", f"sqlite+aiosqlite:///{database}")
    monkeypatch.setattr(settings, "app_env", "development")
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    monkeypatch.setattr(settings, "redis_url", None)
    for name in (
        "agent_simulation_live_provider_enabled",
        "crm_tools_read_enabled",
        "crm_tools_write_enabled",
        "operator_handoff_enabled",
        "campaign_dialer_enabled",
    ):
        monkeypatch.setattr(settings, name, False)
    return fixture


def test_browser_fixture_accepts_only_owned_sqlite(
    isolated_fixture: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _require_isolated_fixture().startswith("fixture-only-token-")
    monkeypatch.setattr(settings, "database_url", "postgresql+asyncpg://localhost/existing")
    with pytest.raises(RuntimeError, match="owned temporary directory"):
        _require_isolated_fixture()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("crm_tools_write_enabled", True),
        ("agent_simulation_live_provider_enabled", True),
        ("redis_url", "redis://localhost:6379/0"),
    ],
)
def test_browser_fixture_rejects_live_effects(
    isolated_fixture: Path, monkeypatch: pytest.MonkeyPatch, name: str, value: object
) -> None:
    monkeypatch.setattr(settings, name, value)
    with pytest.raises(RuntimeError, match="live effects and Redis off"):
        _require_isolated_fixture()


async def test_fake_engine_counts_execution_even_when_reply_is_lost() -> None:
    engine = CountingFakeEngine()
    engine.configure(Controls(fail_turn=True))
    with pytest.raises(CallEngineError, match="after fake engine execution"):
        await engine.simulate_text_turn(
            SimulateTextTurnCommand(
                simulation_id="fixture-simulation",
                engine_simulation_id="fixture-engine",
                call_id="fixture-call",
                tenant_id="fixture-tenant",
                message="fixture message",
                trace_id="fixture-trace",
                tool_results=[],
            ),
            idempotency_key="fixture-key",
        )
    assert engine.turn_dispatches == 1

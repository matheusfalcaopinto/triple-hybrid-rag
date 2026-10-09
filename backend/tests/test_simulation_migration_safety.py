"""Disposable SQLite/offline checks for recovery-preserving migration rollback."""

import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from control_plane.demo.seed import seed_demo_database

BACKEND_ROOT = Path(__file__).resolve().parents[1]
REVISION = "4d5e6f7a8b9c"
PREVIOUS_REVISION = "3c4d5e6f7a8b"


def _alembic(database_url: str, *arguments: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "DATABASE_URL": database_url}
    return subprocess.run(
        [sys.executable, "-m", "alembic", *arguments], cwd=BACKEND_ROOT,
        env=env, text=True, capture_output=True, check=False, timeout=30,
    )


async def _seed_migrated_database(path: Path) -> str:
    url = f"sqlite+aiosqlite:///{path}"
    migrated = _alembic(url, "upgrade", REVISION)
    assert migrated.returncode == 0, migrated.stderr
    engine = create_async_engine(url)
    try:
        async with async_sessionmaker(engine, expire_on_commit=False)() as session:
            await seed_demo_database(session)
            await session.commit()
    finally:
        await engine.dispose()
    return url


@pytest.mark.parametrize("recovery_record", ["null_response", "keyed_turn"])
async def test_downgrade_refuses_to_discard_recovery_state_before_any_schema_change(
    tmp_path: Path, recovery_record: str,
) -> None:
    path = tmp_path / "migration-safety.db"
    url = await _seed_migrated_database(path)
    with sqlite3.connect(path) as connection:
        if recovery_record == "null_response":
            connection.execute(
                "UPDATE agent_simulation_turns SET response_text=NULL, operation_status='uncertain'"
            )
        else:
            connection.execute(
                "UPDATE agent_simulation_turns SET client_turn_key_hash=?, request_hash=?, "
                "owner_token=?, deadline_at='2026-09-08 00:00:00'",
                ("1" * 64, "2" * 64, "11111111-1111-4111-8111-111111111111"),
            )
        connection.commit()
        before = connection.execute(
            "SELECT type,name,sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
    downgrade = _alembic(url, "downgrade", PREVIOUS_REVISION)
    assert downgrade.returncode != 0, "Downgrade silently discarded durable recovery identities"
    assert "recovery records must be preserved" in downgrade.stderr
    with sqlite3.connect(path) as connection:
        after = connection.execute(
            "SELECT type,name,sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        assert after == before
        assert connection.execute("SELECT version_num FROM alembic_version").fetchone() == (REVISION,)


async def test_legacy_only_downgrade_and_upgrade_preserve_history(tmp_path: Path) -> None:
    path = tmp_path / "legacy-roundtrip.db"
    url = await _seed_migrated_database(path)
    with sqlite3.connect(path) as connection:
        before = connection.execute(
            "SELECT id,input_text,response_text,tool_results FROM agent_simulation_turns ORDER BY id"
        ).fetchall()
    downgraded = _alembic(url, "downgrade", PREVIOUS_REVISION)
    assert downgraded.returncode == 0, downgraded.stderr
    upgraded = _alembic(url, "upgrade", REVISION)
    assert upgraded.returncode == 0, upgraded.stderr
    with sqlite3.connect(path) as connection:
        assert connection.execute(
            "SELECT id,input_text,response_text,tool_results FROM agent_simulation_turns ORDER BY id"
        ).fetchall() == before
        assert connection.execute(
            "SELECT execution_state,next_turn_sequence FROM agent_simulations"
        ).fetchall() == [("legacy", 2)]
        assert connection.execute("SELECT sequence FROM agent_simulation_turns").fetchall() == [(1,)]


def test_postgres_offline_downgrade_emits_recovery_guard_before_drop() -> None:
    result = _alembic(
        "postgresql+asyncpg://postgres:postgres@localhost:5432/control_plane",
        "downgrade", f"{REVISION}:{PREVIOUS_REVISION}", "--sql",
    )
    assert result.returncode == 0, result.stderr
    assert "recovery records must be preserved" in result.stdout
    assert result.stdout.index("LOCK TABLE agent_simulations, agent_simulation_turns") < result.stdout.index("RAISE EXCEPTION")
    assert result.stdout.index("RAISE EXCEPTION") < result.stdout.index("DROP INDEX")

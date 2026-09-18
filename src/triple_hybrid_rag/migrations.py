"""Explicit, checksummed PostgreSQL migrations. Never called by application startup."""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any

import asyncpg

_NAME = re.compile(r"V([0-9]{3,})__([a-z0-9_]+)\.sql$")
_LOCK = 7468726
BASELINE_HISTORY_MARKER = (
    "-- Baseline migration history (generated from immutable migration checksums)."
)
_HISTORY_TABLE_SQL = """CREATE TABLE IF NOT EXISTS rag_schema_migrations (
    version INTEGER PRIMARY KEY, name TEXT NOT NULL,
    checksum TEXT NOT NULL, applied_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    applied_by TEXT NOT NULL DEFAULT current_user
);"""


class MigrationError(RuntimeError):
    """Unsafe migration history or requested operation."""


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    sql: str
    checksum: str


def database_resources() -> Any:
    checkout = Path(__file__).resolve().parents[2] / "database"
    return checkout if checkout.is_dir() else files("triple_hybrid_rag").joinpath("database")


def discover_migrations(directory: Any = None) -> list[Migration]:
    directory = directory or database_resources().joinpath("migrations")
    result = []
    for path in directory.iterdir():
        match = _NAME.fullmatch(path.name)
        if not match:
            if path.name.endswith(".sql"):
                raise MigrationError(f"Invalid migration filename: {path.name}")
            continue
        sql = path.read_text(encoding="utf-8")
        result.append(
            Migration(int(match[1]), path.name, sql, hashlib.sha256(sql.encode()).hexdigest())
        )
    result.sort(key=lambda migration: migration.version)
    if [m.version for m in result] != list(range(1, len(result) + 1)):
        raise MigrationError("Migration versions must be unique and contiguous from V001")
    return result


def baseline_history_sql(migrations: list[Migration]) -> str:
    """History appended only to the full fresh-install schema, never to upgrades.

    The baseline already contains every migration's resulting schema. Recording
    that fact prevents replaying historical view definitions over newer columns.
    Checksums remain the exact immutable migration file bytes.
    """
    values = []
    for migration in migrations:
        if not _NAME.fullmatch(migration.name) or not re.fullmatch(
            "[a-f0-9]{64}", migration.checksum
        ):
            raise MigrationError("Invalid baseline migration identity")
        values.append(f"({migration.version}, '{migration.name}', '{migration.checksum}')")
    if not values:
        raise MigrationError("A baseline requires migration history")
    return (
        BASELINE_HISTORY_MARKER
        + "\n"
        + _HISTORY_TABLE_SQL
        + "\n"
        + "INSERT INTO rag_schema_migrations(version, name, checksum) VALUES\n"
        + ",\n".join(values)
        + "\nON CONFLICT (version) DO NOTHING;\n"
        + "DO $$ BEGIN\n"
        + " IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'thr_runtime') THEN\n"
        + "   GRANT SELECT ON TABLE rag_schema_migrations TO thr_runtime;\n"
        + " END IF;\nEND $$;\n"
    )


async def migration_status(connection: Any, migrations: list[Migration]) -> list[dict[str, Any]]:
    exists = await connection.fetchval("SELECT to_regclass('public.rag_schema_migrations')")
    rows = (
        await connection.fetch(
            "SELECT version, name, checksum FROM rag_schema_migrations ORDER BY version"
        )
        if exists
        else []
    )
    known = {m.version: m for m in migrations}
    applied = {}
    for row in rows:
        version = row["version"]
        if version not in known:
            raise MigrationError(
                f"Database contains unknown migration V{version:03d}; use a compatible release"
            )
        if row["checksum"] != known[version].checksum or row["name"] != known[version].name:
            raise MigrationError(
                f"Migration V{version:03d} checksum/name changed after application"
            )
        applied[version] = row
    if sorted(applied) != list(range(1, len(applied) + 1)):
        raise MigrationError("Applied migration history contains a gap")
    return [
        {**{k: v for k, v in asdict(m).items() if k != "sql"}, "applied": m.version in applied}
        for m in migrations
    ]


async def apply_migrations(
    connection: Any, migrations: list[Migration], *, target: int | None = None
) -> list[dict[str, Any]]:
    """Serialize runners and commit each complete migration with its history row."""
    target = len(migrations) if target is None else target
    if target < 0 or target > len(migrations):
        raise MigrationError("Target must be an available migration version")
    # A session lock spans per-migration transactions and releases on disconnect.
    await connection.execute("SELECT pg_advisory_lock($1)", _LOCK)
    try:
        status = await migration_status(connection, migrations)
        current = sum(row["applied"] for row in status)
        if target < current:
            raise MigrationError(
                "Destructive DOWN is unsupported; use a compatible release and disable incompatible writes"
            )
        async with connection.transaction():
            await connection.execute(_HISTORY_TABLE_SQL)
        for migration in migrations:
            if current < migration.version <= target:
                async with connection.transaction():
                    await connection.execute(migration.sql)
                    await connection.execute(
                        "INSERT INTO rag_schema_migrations(version, name, checksum) VALUES ($1,$2,$3)",
                        migration.version,
                        migration.name,
                        migration.checksum,
                    )
        return await migration_status(connection, migrations)
    finally:
        await connection.execute("SELECT pg_advisory_unlock($1)", _LOCK)


async def run_migrations(
    dsn: str, *, apply: bool = False, target: int | None = None
) -> list[dict[str, Any]]:
    migrations = discover_migrations()
    connection = await asyncpg.connect(dsn, command_timeout=60)
    try:
        if apply:
            return await apply_migrations(connection, migrations, target=target)
        return await migration_status(connection, migrations)
    finally:
        await connection.close()

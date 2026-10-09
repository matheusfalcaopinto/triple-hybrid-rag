"""Migration behavior tests."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
POSTGRES_SQL_URL = "postgresql+asyncpg://postgres:postgres@localhost:5432/control_plane"


def test_alembic_upgrade_head_offline_sql_preserves_legacy_whatsapp_conversion() -> None:
    env = os.environ.copy()
    env["DATABASE_URL"] = POSTGRES_SQL_URL

    result = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head", "--sql"],
        cwd=BACKEND_ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "ALTER TYPE call_provider ADD VALUE IF NOT EXISTS 'fake'" in result.stdout
    assert "ALTER TYPE phone_provider ADD VALUE IF NOT EXISTS 'fake'" in result.stdout
    assert "uq_establishment_users_establishment_user" in result.stdout
    assert "duplicate establishment_users rows must be resolved" in result.stdout
    assert "SELECT 1 FROM pg_type" not in result.stdout
    assert (
        "UPDATE calls SET channel = 'whatsapp', provider = 'meta' "
        "WHERE provider::text = 'whatsapp'"
    ) in result.stdout
    assert (
        "UPDATE phone_numbers SET channel = 'whatsapp', provider = 'meta' "
        "WHERE provider::text = 'whatsapp'"
    ) in result.stdout


def _docker(
    *args: str,
    input_text: str | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        ["docker", *args],
        input=input_text,
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    if check and result.returncode != 0:
        command = " ".join(("docker", *args))
        raise AssertionError(
            f"{command} failed with exit {result.returncode}\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )
    return result


def _require_postgres_migration_integration() -> None:
    if os.getenv("RUN_POSTGRES_MIGRATION_INTEGRATION") != "1":
        pytest.skip(
            "set RUN_POSTGRES_MIGRATION_INTEGRATION=1 to run Docker PostgreSQL migration tests"
        )
    _docker("version")


def _cleanup_postgres_container(container_name: str) -> None:
    """Remove this fixture's generated container and its anonymous volumes."""
    primary_failure = sys.exc_info()[1]
    cleanup_error: str | None = None
    cleanup_cause: Exception | None = None
    try:
        result = _docker("rm", "-f", "--volumes", container_name, check=False)
        if result.returncode != 0:
            cleanup_error = result.stderr or result.stdout or f"exit code {result.returncode}"
    except Exception as exc:
        cleanup_error = repr(exc)
        cleanup_cause = exc
    if cleanup_error is None:
        return
    message = f"failed to remove postgres container {container_name}: {cleanup_error}"
    if primary_failure is not None:
        primary_failure.add_note(message)
    else:
        raise RuntimeError(message) from cleanup_cause


def _start_postgres(name_prefix: str) -> tuple[str, str]:
    container_name = f"voice-agent-v5-{name_prefix}-pg-{os.getpid()}-{uuid4().hex[:8]}"
    try:
        _docker(
            "run",
            "-d",
            "--name",
            container_name,
            "-e",
            "POSTGRES_PASSWORD=postgres",
            "-e",
            "POSTGRES_DB=control_plane",
            "-p",
            "127.0.0.1::5432",
            "--pull",
            "never",
            "postgres:16-alpine",
        )
        port = _docker("port", container_name, "5432/tcp").stdout.rsplit(":", maxsplit=1)[-1]
        port = port.strip()
        for _attempt in range(100):
            ready = subprocess.run(
                [
                    "docker",
                    "exec",
                    container_name,
                    "psql",
                    "-v",
                    "ON_ERROR_STOP=1",
                    "-At",
                    "-U",
                    "postgres",
                    "-d",
                    "control_plane",
                    "-c",
                    "select 1;",
                ],
                text=True,
                capture_output=True,
                timeout=5,
                check=False,
            )
            if ready.returncode == 0 and ready.stdout.strip() == "1":
                return container_name, port
            time.sleep(0.2)
        logs = _docker("logs", container_name).stdout
        raise AssertionError(f"postgres container {container_name} did not become ready:\n{logs}")
    except BaseException:
        _cleanup_postgres_container(container_name)
        raise


def _alembic(
    *args: str,
    database_url: str | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["DATABASE_URL"] = database_url or POSTGRES_SQL_URL
    return subprocess.run(
        [sys.executable, "-m", "alembic", *args],
        cwd=BACKEND_ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=60,
        check=check,
    )


def _psql(container_name: str, sql: str) -> str:
    return _docker(
        "exec",
        "-i",
        container_name,
        "psql",
        "-v",
        "ON_ERROR_STOP=1",
        "-At",
        "-U",
        "postgres",
        "-d",
        "control_plane",
        input_text=sql,
    ).stdout


def _psql_result(container_name: str, sql: str) -> subprocess.CompletedProcess[str]:
    return _docker(
        "exec",
        "-i",
        container_name,
        "psql",
        "-v",
        "ON_ERROR_STOP=1",
        "-At",
        "-U",
        "postgres",
        "-d",
        "control_plane",
        input_text=sql,
        check=False,
    )


@pytest.mark.integration
def test_postgresql_offline_sql_applies_to_fresh_database() -> None:
    _require_postgres_migration_integration()
    sql = _alembic("upgrade", "head", "--sql").stdout
    container_name, _port = _start_postgres("offline-sql")

    try:
        _psql(container_name, sql)
        assert "4d5e6f7a8b9c" in _psql(container_name, "select version_num from alembic_version;")
        assert "uq_whatsapp_permissions_establishment_phone_provider" in _psql(
            container_name,
            (
                "select conname from pg_constraint "
                "where conname = 'uq_whatsapp_permissions_establishment_phone_provider';"
            ),
        )
        assert "uq_establishment_users_establishment_user" in _psql(
            container_name,
            (
                "select conname from pg_constraint "
                "where conname = 'uq_establishment_users_establishment_user';"
            ),
        )
    finally:
        _cleanup_postgres_container(container_name)


@pytest.mark.integration
def test_postgresql_membership_uniqueness_migration_rejects_historical_duplicates() -> None:
    _require_postgres_migration_integration()
    container_name, port = _start_postgres("membership-duplicate-migration")
    database_url = f"postgresql+asyncpg://postgres:postgres@127.0.0.1:{port}/control_plane"

    try:
        _alembic("upgrade", "2b3c4d5e6f7a", database_url=database_url)
        _psql(
            container_name,
            "\n".join(
                (
                    (
                        "INSERT INTO establishments "
                        "(id, name, timezone, locale, is_active, created_at, updated_at) "
                        "VALUES ('est_duplicate_history', 'Duplicate History', "
                        "'UTC', 'en', true, now(), now());"
                    ),
                    (
                        "INSERT INTO users "
                        "(id, email, hashed_password, display_name, is_active, is_superuser, "
                        "created_at, updated_at) "
                        "VALUES ('user_duplicate_history', 'duplicate-history@example.com', "
                        "'hash', 'Duplicate History', true, false, now(), now());"
                    ),
                    (
                        "INSERT INTO establishment_users "
                        "(id, establishment_id, user_id, role, created_at, updated_at) "
                        "VALUES "
                        "('member_duplicate_history_one', 'est_duplicate_history', "
                        "'user_duplicate_history', 'viewer', now(), now()), "
                        "('member_duplicate_history_two', 'est_duplicate_history', "
                        "'user_duplicate_history', 'operator', now(), now());"
                    ),
                )
            ),
        )

        result = _alembic("upgrade", "head", database_url=database_url, check=False)

        assert result.returncode != 0
        combined_output = f"{result.stdout}\n{result.stderr}"
        assert "duplicate establishment_users rows must be resolved" in combined_output
        assert _psql(
            container_name,
            (
                "SELECT COUNT(*) FROM establishment_users "
                "WHERE establishment_id = 'est_duplicate_history' "
                "AND user_id = 'user_duplicate_history';"
            ),
        ).strip() == "2"
        assert _psql(container_name, "SELECT version_num FROM alembic_version;").strip() == (
            "2b3c4d5e6f7a"
        )
    finally:
        _cleanup_postgres_container(container_name)


@pytest.mark.integration
def test_postgresql_membership_uniqueness_constraint_rejects_duplicate_insert() -> None:
    _require_postgres_migration_integration()
    container_name, port = _start_postgres("membership-duplicate-insert")
    database_url = f"postgresql+asyncpg://postgres:postgres@127.0.0.1:{port}/control_plane"

    try:
        _alembic("upgrade", "head", database_url=database_url)
        _psql(
            container_name,
            "\n".join(
                (
                    (
                        "INSERT INTO establishments "
                        "(id, name, timezone, locale, is_active, created_at, updated_at) "
                        "VALUES ('est_duplicate_insert', 'Duplicate Insert', "
                        "'UTC', 'en', true, now(), now());"
                    ),
                    (
                        "INSERT INTO users "
                        "(id, email, hashed_password, display_name, is_active, is_superuser, "
                        "created_at, updated_at) "
                        "VALUES ('user_duplicate_insert', 'duplicate-insert@example.com', "
                        "'hash', 'Duplicate Insert', true, false, now(), now());"
                    ),
                    (
                        "INSERT INTO establishment_users "
                        "(id, establishment_id, user_id, role, created_at, updated_at) "
                        "VALUES ('member_duplicate_insert_one', 'est_duplicate_insert', "
                        "'user_duplicate_insert', 'viewer', now(), now());"
                    ),
                )
            ),
        )

        result = _psql_result(
            container_name,
            (
                "INSERT INTO establishment_users "
                "(id, establishment_id, user_id, role, created_at, updated_at) "
                "VALUES ('member_duplicate_insert_two', 'est_duplicate_insert', "
                "'user_duplicate_insert', 'operator', now(), now());"
            ),
        )

        assert result.returncode != 0
        assert "uq_establishment_users_establishment_user" in result.stderr
        assert _psql(
            container_name,
            (
                "SELECT COUNT(*) FROM establishment_users "
                "WHERE establishment_id = 'est_duplicate_insert' "
                "AND user_id = 'user_duplicate_insert';"
            ),
        ).strip() == "1"
    finally:
        _cleanup_postgres_container(container_name)


@pytest.mark.integration
def test_postgresql_migration_converts_legacy_whatsapp_provider_rows() -> None:
    _require_postgres_migration_integration()
    container_name, port = _start_postgres("legacy-whatsapp")
    database_url = f"postgresql+asyncpg://postgres:postgres@127.0.0.1:{port}/control_plane"

    try:
        _alembic("upgrade", "c4d5e6f7a8b9", database_url=database_url)
        _psql(
            container_name,
            "\n".join(
                (
                    "ALTER TYPE call_provider ADD VALUE IF NOT EXISTS 'whatsapp';",
                    "ALTER TYPE phone_provider ADD VALUE IF NOT EXISTS 'whatsapp';",
                    (
                        "INSERT INTO establishments "
                        "(id, name, timezone, locale, is_active, created_at, updated_at) "
                        "VALUES ('est_legacy', 'Legacy', 'UTC', 'en', true, now(), now());"
                    ),
                    (
                        "INSERT INTO calls "
                        "(id, establishment_id, provider, direction, from_e164, to_e164, "
                        "status, created_at, updated_at, projected_sequence, "
                        "transcript_status, recording_status, post_call_status) "
                        "VALUES ('call_legacy', 'est_legacy', 'whatsapp', 'inbound', "
                        "'+15550000001', '+15550000002', 'completed', now(), now(), 0, "
                        "'pending', 'pending', 'pending');"
                    ),
                    (
                        "INSERT INTO phone_numbers "
                        "(id, establishment_id, e164, provider, is_active, created_at, "
                        "updated_at) VALUES ('phone_legacy', 'est_legacy', "
                        "'+15550000002', 'whatsapp', true, now(), now());"
                    ),
                )
            ),
        )
        _alembic("upgrade", "head", database_url=database_url)

        assert "meta|whatsapp" in _psql(
            container_name,
            "select provider::text, channel from calls where id = 'call_legacy';",
        )
        assert "meta|whatsapp" in _psql(
            container_name,
            "select provider::text, channel from phone_numbers where id = 'phone_legacy';",
        )
    finally:
        _cleanup_postgres_container(container_name)

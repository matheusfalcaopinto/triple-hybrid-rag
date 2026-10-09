"""SQLite regressions for establishment membership uniqueness migration."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
PRE_UNIQUENESS_REVISION = "2b3c4d5e6f7a"
UNIQUENESS_REVISION = "3c4d5e6f7a8b"


def _database_url(path: Path) -> str:
    return f"sqlite+aiosqlite:///{path}"


def _alembic(*args: str, database_path: Path, check: bool = True) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["DATABASE_URL"] = _database_url(database_path)
    return subprocess.run(
        [sys.executable, "-m", "alembic", *args],
        cwd=BACKEND_ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=60,
        check=check,
    )


def _db_path(tmp_path: Path, name: str) -> Path:
    return tmp_path / f"{name}.db"


def _seed_memberships(database_path: Path, *, duplicate: bool = False) -> None:
    with sqlite3.connect(database_path) as connection:
        connection.executescript(
            """
            INSERT INTO establishments
                (id, name, timezone, locale, is_active, created_at, updated_at)
            VALUES
                ('est_migration', 'Migration Clinic', 'UTC', 'en', 1, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP),
                ('est_other', 'Other Clinic', 'UTC', 'en', 1, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP);

            INSERT INTO users
                (id, email, hashed_password, display_name, is_active, is_superuser,
                 default_establishment_id, created_at, updated_at)
            VALUES
                ('user_migration', 'migration@example.com', 'hash', 'Migration User', 1, 0,
                 'est_migration', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP),
                ('user_other', 'other@example.com', 'hash', 'Other User', 1, 0,
                 'est_other', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP);

            INSERT INTO establishment_users
                (id, establishment_id, user_id, role, created_at, updated_at)
            VALUES
                ('member_migration', 'est_migration', 'user_migration', 'admin',
                 CURRENT_TIMESTAMP, CURRENT_TIMESTAMP),
                ('member_other', 'est_other', 'user_migration', 'viewer',
                 CURRENT_TIMESTAMP, CURRENT_TIMESTAMP);
            """
        )
        if duplicate:
            connection.execute(
                """
                INSERT INTO establishment_users
                    (id, establishment_id, user_id, role, created_at, updated_at)
                VALUES
                    ('member_duplicate', 'est_migration', 'user_migration', 'operator',
                     CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
                """
            )


def _rows(database_path: Path, table: str) -> list[tuple[object, ...]]:
    with sqlite3.connect(database_path) as connection:
        return connection.execute(f"SELECT * FROM {table} ORDER BY id").fetchall()


def _alembic_version(database_path: Path) -> str:
    with sqlite3.connect(database_path) as connection:
        row = connection.execute("SELECT version_num FROM alembic_version").fetchone()
        assert row is not None
        return str(row[0])


def _unique_index_column_tuples(database_path: Path) -> set[tuple[str, ...]]:
    with sqlite3.connect(database_path) as connection:
        indexes = connection.execute("PRAGMA index_list('establishment_users')").fetchall()
        column_tuples: set[tuple[str, ...]] = set()
        for index in indexes:
            if not index[2]:
                continue
            index_name = index[1]
            columns = connection.execute(f"PRAGMA index_info('{index_name}')").fetchall()
            column_tuples.add(tuple(str(column[2]) for column in columns))
        return column_tuples


def _insert_duplicate_membership(database_path: Path, membership_id: str) -> None:
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            INSERT INTO establishment_users
                (id, establishment_id, user_id, role, created_at, updated_at)
            VALUES
                (?, 'est_migration', 'user_migration', 'operator',
                 CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
            """,
            (membership_id,),
        )


def test_sqlite_membership_uniqueness_upgrade_and_downgrade_preserve_rows(
    tmp_path: Path,
) -> None:
    database_path = _db_path(tmp_path, "preserve")
    _alembic("upgrade", PRE_UNIQUENESS_REVISION, database_path=database_path)
    _seed_memberships(database_path)
    before_users = _rows(database_path, "users")
    before_establishments = _rows(database_path, "establishments")
    before_memberships = _rows(database_path, "establishment_users")

    _alembic("upgrade", UNIQUENESS_REVISION, database_path=database_path)

    assert _rows(database_path, "users") == before_users
    assert _rows(database_path, "establishments") == before_establishments
    assert _rows(database_path, "establishment_users") == before_memberships
    assert ("establishment_id", "user_id") in _unique_index_column_tuples(database_path)
    try:
        _insert_duplicate_membership(database_path, "member_upgrade_duplicate")
    except sqlite3.IntegrityError:
        pass
    else:
        raise AssertionError("duplicate membership insert unexpectedly succeeded")

    _alembic("downgrade", PRE_UNIQUENESS_REVISION, database_path=database_path)

    assert _rows(database_path, "users") == before_users
    assert _rows(database_path, "establishments") == before_establishments
    assert _rows(database_path, "establishment_users") == before_memberships
    assert ("establishment_id", "user_id") not in _unique_index_column_tuples(database_path)
    _insert_duplicate_membership(database_path, "member_downgrade_duplicate")
    assert len(_rows(database_path, "establishment_users")) == len(before_memberships) + 1


def test_sqlite_membership_uniqueness_upgrade_rejects_duplicates_without_deleting_rows(
    tmp_path: Path,
) -> None:
    database_path = _db_path(tmp_path, "duplicate")
    _alembic("upgrade", PRE_UNIQUENESS_REVISION, database_path=database_path)
    _seed_memberships(database_path, duplicate=True)
    before_users = _rows(database_path, "users")
    before_establishments = _rows(database_path, "establishments")
    before_memberships = _rows(database_path, "establishment_users")
    before_version = _alembic_version(database_path)

    result = _alembic("upgrade", UNIQUENESS_REVISION, database_path=database_path, check=False)

    assert result.returncode != 0
    assert "duplicate establishment_users rows must be resolved" in result.stderr
    assert _alembic_version(database_path) == before_version == PRE_UNIQUENESS_REVISION
    assert _rows(database_path, "users") == before_users
    assert _rows(database_path, "establishments") == before_establishments
    assert _rows(database_path, "establishment_users") == before_memberships

from __future__ import annotations

import hashlib
import os
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import pytest

from triple_hybrid_rag.migrations import (
    Migration,
    apply_migrations,
    database_resources,
    discover_migrations,
    migration_status,
)

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]

_TARGET_DEFAULTS = (
    ("public", "rag_documents", "created_at"),
    ("public", "rag_documents", "updated_at"),
    ("public", "rag_parent_chunks", "created_at"),
    ("public", "rag_child_chunks", "created_at"),
    ("public", "rag_entities", "created_at"),
    ("public", "rag_relations", "created_at"),
    ("public", "rag_entity_mentions", "created_at"),
    ("public", "rag_llm_provider_profiles", "created_at"),
    ("public", "rag_llm_provider_profiles", "updated_at"),
    ("public", "rag_evidence_links", "created_at"),
    ("public", "rag_candidate_facts", "created_at"),
    ("public", "rag_candidate_facts", "updated_at"),
    ("public", "rag_claims", "created_at"),
    ("public", "rag_claims", "updated_at"),
    ("public", "rag_claim_chains", "created_at"),
    ("public", "rag_claim_links", "created_at"),
    ("public", "rag_answer_citations", "created_at"),
    ("public", "rag_audit_events", "created_at"),
    ("public", "rag_query_traces", "created_at"),
)


def _require_live_env(name: str) -> str:
    if os.getenv("THR_R33_TIMESTAMP_DEFAULTS_LIVE") != "1":
        pytest.skip("set THR_R33_TIMESTAMP_DEFAULTS_LIVE=1 to run live R33 migration proof")
    value = os.getenv(name)
    if not value:
        pytest.fail(f"{name} is required when THR_R33_TIMESTAMP_DEFAULTS_LIVE=1")
    return value


def _validate_admin_dsn() -> str:
    dsn = _require_live_env("THR_R33_TIMESTAMP_ADMIN_DSN")
    parts = urlsplit(dsn)
    if parts.scheme not in {"postgres", "postgresql"}:
        pytest.fail("admin DSN must be postgresql/postgres")
    if parts.hostname != "127.0.0.1" or parts.port != 55439:
        pytest.fail("admin DSN must target 127.0.0.1:55439")
    if parts.path.lstrip("/") != "postgres":
        pytest.fail("admin DSN must target the postgres maintenance database")
    if parts.query or parts.fragment:
        pytest.fail("admin DSN must not include query or fragment")
    return dsn


def _validate_runtime_template_dsn() -> str:
    dsn = _require_live_env("THR_R33_TIMESTAMP_RUNTIME_DSN")
    parts = urlsplit(dsn)
    if parts.scheme not in {"postgres", "postgresql"}:
        pytest.fail("runtime DSN must be postgresql/postgres")
    if parts.hostname != "127.0.0.1" or parts.port != 55439:
        pytest.fail("runtime DSN must target 127.0.0.1:55439")
    if parts.path.lstrip("/") != "thr_completion":
        pytest.fail("runtime DSN template must be the existing thr_completion login")
    if parts.query or parts.fragment:
        pytest.fail("runtime DSN must not include query or fragment")
    return dsn


def _dsn_for_database(template_dsn: str, database: str) -> str:
    parts = urlsplit(template_dsn)
    return urlunsplit(parts._replace(path=f"/{database}", query="", fragment=""))


def _quote_ident(value: str) -> str:
    if not value.startswith("thr_r33_"):
        raise AssertionError(f"refusing unowned database name: {value}")
    uuid.UUID(value.removeprefix("thr_r33_"))
    return '"' + value.replace('"', '""') + '"'


@asynccontextmanager
async def _scratch_databases() -> AsyncIterator[tuple[dict[str, Any], dict[str, Any]]]:
    import asyncpg

    admin_dsn = _validate_admin_dsn()
    runtime_template = _validate_runtime_template_dsn()
    admin = await asyncpg.connect(admin_dsn, command_timeout=30)
    created: list[str] = []
    connections: list[Any] = []
    try:
        scratch: dict[str, dict[str, Any]] = {}
        for label in ("upgrade", "fresh"):
            database = f"thr_r33_{uuid.uuid4().hex}"
            await admin.execute(f"CREATE DATABASE {_quote_ident(database)}")
            created.append(database)
            conn = await asyncpg.connect(_dsn_for_database(admin_dsn, database), command_timeout=30)
            connections.append(conn)
            scratch[label] = {
                "database": database,
                "conn": conn,
                "admin_dsn": _dsn_for_database(admin_dsn, database),
                "runtime_dsn": _dsn_for_database(runtime_template, database),
            }
        yield scratch["upgrade"], scratch["fresh"]
    finally:
        cleanup_errors: list[BaseException] = []
        try:
            for conn in connections:
                try:
                    await conn.close()
                except BaseException as exc:
                    cleanup_errors.append(exc)
            for database in reversed(created):
                try:
                    await admin.execute(f"DROP DATABASE {_quote_ident(database)} WITH (FORCE)")
                    assert not await admin.fetchval(
                        "SELECT EXISTS(SELECT 1 FROM pg_database WHERE datname=$1)", database
                    )
                except BaseException as exc:
                    cleanup_errors.append(exc)
        finally:
            try:
                await admin.close()
            except BaseException as exc:
                cleanup_errors.append(exc)
        if cleanup_errors:
            raise BaseExceptionGroup("R33 scratch cleanup failed", cleanup_errors)


async def _schema(conn: Any) -> list[tuple[Any, ...]]:
    rows = await conn.fetch(
        """
        SELECT table_schema, table_name, column_name, data_type, is_nullable, column_default
        FROM information_schema.columns
        WHERE table_schema IN ('public', 'thr_langgraph')
          AND table_name <> 'rag_schema_migrations'
        ORDER BY table_schema, table_name, ordinal_position
        """
    )
    return [tuple(row) for row in rows]


async def _migration_history(conn: Any) -> list[tuple[int, str, str]]:
    rows = await conn.fetch(
        "SELECT version, name, checksum FROM rag_schema_migrations ORDER BY version"
    )
    return [(int(row["version"]), str(row["name"]), str(row["checksum"])) for row in rows]


async def _target_defaults(conn: Any) -> dict[tuple[str, str, str], str]:
    values = ",".join(
        f"('{schema}','{table}','{column}')" for schema, table, column in _TARGET_DEFAULTS
    )
    rows = await conn.fetch(
        f"""
        WITH target(table_schema, table_name, column_name) AS (VALUES {values})
        SELECT c.table_schema, c.table_name, c.column_name, c.data_type, c.column_default
        FROM information_schema.columns c
        JOIN target t USING (table_schema, table_name, column_name)
        ORDER BY c.table_schema, c.table_name, c.column_name
        """
    )
    defaults: dict[tuple[str, str, str], str] = {}
    for row in rows:
        assert row["data_type"] == "timestamp with time zone"
        defaults[(str(row["table_schema"]), str(row["table_name"]), str(row["column_name"]))] = str(
            row["column_default"]
        )
    return defaults


async def _function_body(conn: Any) -> str:
    return str(
        await conn.fetchval("SELECT pg_get_functiondef('update_updated_at_column'::regproc)")
    )


async def _trigger_tables(conn: Any) -> set[str]:
    rows = await conn.fetch(
        """
        SELECT event_object_table
        FROM information_schema.triggers
        WHERE trigger_name IN (
            'update_rag_documents_updated_at',
            'update_rag_users_updated_at',
            'update_rag_tenants_updated_at'
        )
        ORDER BY event_object_table
        """
    )
    return {str(row["event_object_table"]) for row in rows}


def _assert_current_timestamp_defaults(defaults: dict[tuple[str, str, str], str]) -> None:
    assert set(defaults) == set(_TARGET_DEFAULTS)
    for key, default in defaults.items():
        normalized = default.lower()
        assert "timezone" not in normalized, (key, default)
        assert "current_timestamp" in normalized or "now()" in normalized, (key, default)


def _assert_near_current(value: datetime, before: datetime, after: datetime) -> None:
    assert value.tzinfo is not None
    instant = value.astimezone(UTC)
    assert before - timedelta(seconds=2) <= instant <= after + timedelta(seconds=2)


async def _assert_runtime_role_limited(conn: Any) -> None:
    unsafe = await conn.fetchval(
        """
        SELECT rolsuper OR rolbypassrls OR rolcreatedb OR rolcreaterole OR rolreplication
        FROM pg_roles WHERE rolname = current_user
        """
    )
    assert unsafe is False


async def _runtime_connect(runtime_dsn: str, *, timezone: str) -> Any:
    import asyncpg

    conn = await asyncpg.connect(
        runtime_dsn,
        command_timeout=10,
        server_settings={"timezone": timezone},
    )
    try:
        await _assert_runtime_role_limited(conn)
        assert await conn.fetchval("SHOW timezone") == timezone
    except BaseException:
        await conn.close()
        raise
    return conn


async def _insert_document_default_runtime(
    conn: Any, tenant_id: str
) -> tuple[uuid.UUID, datetime, datetime]:
    document_id = uuid.uuid4()
    async with conn.transaction():
        await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
        await conn.execute(
            """
            INSERT INTO rag_documents(id, tenant_id, hash_sha256, file_name, collection)
            VALUES($1, $2, $3, 'r33.md', 'general')
            """,
            document_id,
            tenant_id,
            f"hash-{document_id}",
        )
        row = await conn.fetchrow(
            "SELECT created_at, updated_at FROM rag_documents WHERE id = $1", document_id
        )
    assert row is not None
    return document_id, row["created_at"], row["updated_at"]


async def _assert_runtime_tenant_denial(conn: Any, tenant_a: str, tenant_b: str) -> None:
    async with conn.transaction():
        await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_b)
        assert (
            await conn.fetchval(
                "SELECT count(*)::int FROM rag_documents WHERE tenant_id = $1", tenant_a
            )
            == 0
        )
    async with conn.transaction():
        await conn.execute("SELECT set_config('app.tenant_id', '', true)")
        assert (
            await conn.fetchval(
                "SELECT count(*)::int FROM rag_documents WHERE tenant_id = $1", tenant_a
            )
            == 0
        )
    assert await conn.fetchval("SELECT nullif(current_setting('app.tenant_id', true), '')") is None


async def _historical_provenance_hash(conn: Any, document_id: uuid.UUID) -> str:
    # Normalize JSON timestamp rendering without changing the caller's timezone.
    async with conn.transaction():
        await conn.execute("SELECT set_config('TimeZone', 'UTC', true)")
        rows = await conn.fetch(
            """
            SELECT 'document' AS kind, to_jsonb(d)::text AS payload
            FROM rag_documents d WHERE id = $1
            UNION ALL
            SELECT 'evidence' AS kind, to_jsonb(e)::text AS payload
            FROM rag_evidence_links e WHERE document_id = $1
            UNION ALL
            SELECT 'citation' AS kind, to_jsonb(c)::text AS payload
            FROM rag_answer_citations c
            WHERE evidence_id IN (SELECT id FROM rag_evidence_links WHERE document_id = $1)
            ORDER BY kind, payload
            """,
            document_id,
        )
    assert len(rows) == 3
    payload = "\n".join(f"{row['kind']}:{row['payload']}" for row in rows)
    return hashlib.sha256(payload.encode()).hexdigest()


async def _seed_legacy_provenance(conn: Any) -> uuid.UUID:
    document_id = uuid.uuid4()
    evidence_id = uuid.uuid4()
    citation_id = uuid.uuid4()
    await conn.execute(
        """
        INSERT INTO rag_documents(id,tenant_id,hash_sha256,file_name,collection)
        VALUES($1,'r33-seeded','legacy-r33','legacy.md','old')
        """,
        document_id,
    )
    await conn.execute(
        "INSERT INTO rag_evidence_links(id,tenant_id,document_id,checksum) VALUES($1,'r33-seeded',$2,'evidence-r33')",
        evidence_id,
        document_id,
    )
    await conn.execute(
        """
        INSERT INTO rag_answer_citations(id,tenant_id,evidence_id,citation_label,query_trace_id)
        VALUES($1,'r33-seeded',$2,'legacy-label','legacy-trace')
        """,
        citation_id,
        evidence_id,
    )
    return document_id


async def _exercise_identity_triggers_admin(conn: Any, *, timezone: str) -> None:
    await conn.execute(f"SET TIME ZONE '{timezone}'")
    user_id = uuid.uuid4()
    tenant_id = f"r33-identity-{uuid.uuid4()}"
    await conn.execute(
        """
        INSERT INTO rag_users(id, email, password_hash, display_name)
        VALUES($1, $2, 'synthetic', 'R33 user')
        """,
        user_id,
        f"r33-{user_id}@example.invalid",
    )
    await conn.execute(
        """
        INSERT INTO rag_tenants(id, display_name, created_by_user_id)
        VALUES($1, 'R33 tenant', $2)
        """,
        tenant_id,
        user_id,
    )
    before_user = datetime.now(UTC)
    await conn.execute("UPDATE rag_users SET display_name='R33 updated' WHERE id=$1", user_id)
    after_user = datetime.now(UTC)
    before_tenant = datetime.now(UTC)
    await conn.execute("UPDATE rag_tenants SET display_name='R33 updated' WHERE id=$1", tenant_id)
    after_tenant = datetime.now(UTC)
    user_updated = await conn.fetchval("SELECT updated_at FROM rag_users WHERE id=$1", user_id)
    tenant_updated = await conn.fetchval(
        "SELECT updated_at FROM rag_tenants WHERE id=$1", tenant_id
    )
    _assert_near_current(user_updated, before_user, after_user)
    _assert_near_current(tenant_updated, before_tenant, after_tenant)


async def _assert_default_and_trigger_runtime(
    runtime_dsn: str, *, timezone: str, tenant_a: str, tenant_b: str
) -> None:
    conn = await _runtime_connect(runtime_dsn, timezone=timezone)
    try:
        before = datetime.now(UTC)
        document_id, created_at, updated_at = await _insert_document_default_runtime(conn, tenant_a)
        after = datetime.now(UTC)
        _assert_near_current(created_at, before, after)
        _assert_near_current(updated_at, before, after)
        before_trigger = datetime.now(UTC)
        async with conn.transaction():
            await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_a)
            await conn.execute(
                "UPDATE rag_documents SET title = 'triggered' WHERE id = $1", document_id
            )
            triggered_at = await conn.fetchval(
                "SELECT updated_at FROM rag_documents WHERE id = $1", document_id
            )
        after_trigger = datetime.now(UTC)
        _assert_near_current(triggered_at, before_trigger, after_trigger)
        await _assert_runtime_tenant_denial(conn, tenant_a, tenant_b)
    finally:
        await conn.close()


@pytest.mark.asyncio
async def test_timestamp_default_migration_fresh_upgrade_and_timezone_behavior() -> None:
    _ = _validate_admin_dsn()
    _ = _validate_runtime_template_dsn()
    migrations = discover_migrations()
    assert migrations[-1].version == 16
    assert migrations[-1].name == "V016__timestamp_defaults_use_timestamptz.sql"
    assert (
        migrations[0].checksum == "48596790d41f678fa16f4b4282c84b18466b551bc4cc835ad51ce2df14c23793"
    )
    assert (
        migrations[14].checksum
        == "22903d03172b7831542655a542241add69f995825ce50f279bad449ccb130445"
    )

    async with _scratch_databases() as (upgrade_db, fresh_db):
        upgrade = upgrade_db["conn"]
        fresh = fresh_db["conn"]
        await apply_migrations(upgrade, migrations, target=15)
        await upgrade.execute("SET TIME ZONE 'America/Sao_Paulo'")
        before_old = datetime.now(UTC)
        seeded_document_id = await _seed_legacy_provenance(upgrade)
        old_row = await upgrade.fetchrow(
            "SELECT created_at, updated_at FROM rag_documents WHERE id=$1", seeded_document_id
        )
        after_old = datetime.now(UTC)
        assert old_row is not None
        assert old_row["created_at"].astimezone(UTC) > after_old + timedelta(hours=2)
        assert old_row["updated_at"].astimezone(UTC) > before_old + timedelta(hours=2)
        before_hash = await _historical_provenance_hash(upgrade, seeded_document_id)
        before_trigger = datetime.now(UTC)
        await upgrade.execute(
            "UPDATE rag_documents SET title='v15 trigger' WHERE id=$1", seeded_document_id
        )
        after_trigger = datetime.now(UTC)
        shifted_trigger = await upgrade.fetchval(
            "SELECT updated_at FROM rag_documents WHERE id=$1", seeded_document_id
        )
        assert shifted_trigger.astimezone(UTC) > after_trigger + timedelta(hours=2)
        assert shifted_trigger.astimezone(UTC) > before_trigger + timedelta(hours=2)
        before_hash_after_trigger = await _historical_provenance_hash(upgrade, seeded_document_id)

        await apply_migrations(upgrade, migrations)
        assert (
            await _historical_provenance_hash(upgrade, seeded_document_id)
            == before_hash_after_trigger
        )
        assert all(row["applied"] for row in await apply_migrations(upgrade, migrations))

        await fresh.execute(database_resources().joinpath("schema.sql").read_text())
        assert await _schema(upgrade) == await _schema(fresh)
        assert await _migration_history(upgrade) == await _migration_history(fresh)
        assert before_hash != before_hash_after_trigger
        assert {version for version, _name, _checksum in await _migration_history(upgrade)} == set(
            range(1, 17)
        )
        _assert_current_timestamp_defaults(await _target_defaults(upgrade))
        assert await _target_defaults(upgrade) == await _target_defaults(fresh)
        upgrade_function = (await _function_body(upgrade)).lower()
        fresh_function = (await _function_body(fresh)).lower()
        assert upgrade_function == fresh_function
        assert "timezone" not in upgrade_function
        assert "new.updated_at = current_timestamp" in upgrade_function
        assert await _trigger_tables(upgrade) == {"rag_documents", "rag_tenants", "rag_users"}
        assert await _trigger_tables(fresh) == {"rag_documents", "rag_tenants", "rag_users"}

        for database in (upgrade_db, fresh_db):
            for session_timezone in ("UTC", "America/Sao_Paulo"):
                await _assert_default_and_trigger_runtime(
                    database["runtime_dsn"],
                    timezone=session_timezone,
                    tenant_a=f"r33-runtime-a-{uuid.uuid4()}",
                    tenant_b=f"r33-runtime-b-{uuid.uuid4()}",
                )
                await _exercise_identity_triggers_admin(database["conn"], timezone=session_timezone)


@pytest.mark.asyncio
async def test_timestamp_default_migration_runner_reapply_failure_and_runtime_role() -> None:
    _ = _validate_admin_dsn()
    _ = _validate_runtime_template_dsn()
    migrations = discover_migrations()
    assert migrations[-1].version == 16
    async with _scratch_databases() as (upgrade_db, _fresh_db):
        conn = upgrade_db["conn"]
        await apply_migrations(conn, migrations)
        runtime_conn = await _runtime_connect(upgrade_db["runtime_dsn"], timezone="UTC")
        await runtime_conn.close()
        assert all(row["applied"] for row in await apply_migrations(conn, migrations))
        version = len(migrations) + 1
        broken_sql = "ALTER TABLE rag_documents ALTER COLUMN title SET DEFAULT 'r33'; SELECT 1/0;"
        broken = Migration(
            version,
            f"V{version:03d}__r33_failure.sql",
            broken_sql,
            hashlib.sha256(broken_sql.encode()).hexdigest(),
        )
        with pytest.raises(Exception, match="division by zero"):
            await apply_migrations(conn, [*migrations, broken])
        assert await conn.fetchval("SELECT max(version) FROM rag_schema_migrations") == 16
        assert (
            await conn.fetchval(
                """
            SELECT column_default
            FROM information_schema.columns
            WHERE table_schema='public' AND table_name='rag_documents' AND column_name='title'
            """
            )
            is None
        )
        repaired_sql = "ALTER TABLE rag_documents ALTER COLUMN title SET DEFAULT 'r33';"
        repaired = replace(
            broken, sql=repaired_sql, checksum=hashlib.sha256(repaired_sql.encode()).hexdigest()
        )
        assert all(row["applied"] for row in await apply_migrations(conn, [*migrations, repaired]))
        assert (await migration_status(conn, [*migrations, repaired]))[-1]["applied"] is True

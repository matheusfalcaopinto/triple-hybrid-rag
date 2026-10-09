"""CRM destination idempotency constraints match PostgREST conflict targets."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from tests.test_migrations import (
    _docker,
    _psql,
    _psql_result,
    _require_postgres_migration_integration,
    _start_postgres,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_SQL = REPO_ROOT / "database" / "schema.sql"
OLD_IDEMPOTENCY_MIGRATION = (
    REPO_ROOT / "database" / "migrations" / "20260824_add_crm_tool_idempotency.sql"
)
FIX_IDEMPOTENCY_MIGRATION = (
    REPO_ROOT
    / "database"
    / "migrations"
    / "20260907_fix_crm_tool_idempotency_conflict_targets.sql"
)

ORG_A = "00000000-0000-4000-8000-000000000001"
ORG_B = "00000000-0000-4000-8000-000000000002"
CUSTOMER_A = "00000000-0000-4000-8000-000000000101"
CUSTOMER_B = "00000000-0000-4000-8000-000000000102"


@contextmanager
def _postgres_database(name_prefix: str) -> Iterator[str]:
    _require_postgres_migration_integration()
    container_name, _port = _start_postgres(name_prefix)
    owned_volumes: list[str] = []
    try:
        container = json.loads(_docker("inspect", container_name).stdout)[0]
        owned_volumes = [
            mount["Name"] for mount in container["Mounts"] if mount["Type"] == "volume"
        ]
        yield container_name
    finally:
        _docker("rm", "-f", "--volumes", container_name)
        for volume in owned_volumes:
            removed = _docker("volume", "inspect", volume, check=False)
            assert removed.returncode != 0 and "no such volume" in removed.stderr.lower(), (
                "disposable PostgreSQL data volume was not removed",
                volume,
                removed.stderr,
            )


def _apply_sql_file(container_name: str, path: Path) -> None:
    _psql(container_name, path.read_text(encoding="utf-8"))


def _apply_fresh_schema(container_name: str) -> None:
    auth_stub = "\n".join(
        (
            "create schema if not exists auth;",
            "create table if not exists auth.users (id uuid primary key);",
            (
                "create or replace function auth.uid() returns uuid "
                "language sql stable as 'select null::uuid';"
            ),
        )
    )
    _psql(container_name, f"{auth_stub}\n{SCHEMA_SQL.read_text(encoding='utf-8')}")


def _create_legacy_crm_tables(container_name: str) -> None:
    _psql(
        container_name,
        """
        create extension if not exists "uuid-ossp";
        create table customer_facts (
          id uuid primary key default uuid_generate_v4(),
          org_id uuid not null,
          customer_id uuid not null,
          fact_type text,
          content text not null
        );
        create table action_items (
          id uuid primary key default uuid_generate_v4(),
          org_id uuid not null,
          customer_id uuid not null,
          description text not null,
          status text default 'pending'
        );
        """,
    )
    _apply_sql_file(container_name, OLD_IDEMPOTENCY_MIGRATION)


def _seed_fresh_crm(container_name: str) -> None:
    _psql(
        container_name,
        f"""
        insert into organizations(id, name, slug)
        values ('{ORG_A}', 'Org A', 'org-a'), ('{ORG_B}', 'Org B', 'org-b');
        insert into customers(id, org_id, phone)
        values
          ('{CUSTOMER_A}', '{ORG_A}', '+15550000001'),
          ('{CUSTOMER_B}', '{ORG_B}', '+15550000002');
        """,
    )


def _assert_postgrest_conflict_target_rejects_partial_index(
    container_name: str,
    insert_sql: str,
) -> None:
    result = _psql_result(
        container_name,
        insert_sql,
    )

    assert result.returncode != 0
    assert "there is no unique or exclusion constraint matching" in result.stderr


def _exercise_fact_idempotency(container_name: str) -> None:
    _psql(
        container_name,
        f"""
        insert into customer_facts(org_id, customer_id, fact_type, content, idempotency_key)
        values ('{ORG_A}', '{CUSTOMER_A}', 'pref', 'AM', 'fact-key')
        on conflict (org_id, idempotency_key) do nothing;
        insert into customer_facts(org_id, customer_id, fact_type, content, idempotency_key)
        values ('{ORG_A}', '{CUSTOMER_A}', 'pref', 'PM', 'fact-key')
        on conflict (org_id, idempotency_key) do nothing;
        insert into customer_facts(org_id, customer_id, fact_type, content, idempotency_key)
        values ('{ORG_B}', '{CUSTOMER_B}', 'pref', 'PM', 'fact-key')
        on conflict (org_id, idempotency_key) do nothing;
        insert into customer_facts(org_id, customer_id, fact_type, content)
        values
          ('{ORG_A}', '{CUSTOMER_A}', 'manual', 'one'),
          ('{ORG_A}', '{CUSTOMER_A}', 'manual', 'two');
        """,
    )
    assert _psql(
        container_name,
        "select count(*) from customer_facts where idempotency_key = 'fact-key';",
    ).strip() == "2"
    assert _psql(
        container_name,
        (
            "select count(*) from customer_facts "
            f"where org_id = '{ORG_A}' and idempotency_key is null;"
        ),
    ).strip() == "2"


def _exercise_task_idempotency(container_name: str) -> None:
    _psql(
        container_name,
        f"""
        insert into action_items(org_id, customer_id, description, idempotency_key)
        values ('{ORG_A}', '{CUSTOMER_A}', 'Call back', 'task-key')
        on conflict (org_id, idempotency_key) do nothing;
        insert into action_items(org_id, customer_id, description, idempotency_key)
        values ('{ORG_A}', '{CUSTOMER_A}', 'Call again', 'task-key')
        on conflict (org_id, idempotency_key) do nothing;
        insert into action_items(org_id, customer_id, description, idempotency_key)
        values ('{ORG_B}', '{CUSTOMER_B}', 'Call back', 'task-key')
        on conflict (org_id, idempotency_key) do nothing;
        insert into action_items(org_id, customer_id, description)
        values
          ('{ORG_A}', '{CUSTOMER_A}', 'manual one'),
          ('{ORG_A}', '{CUSTOMER_A}', 'manual two');
        """,
    )
    assert _psql(
        container_name,
        "select count(*) from action_items where idempotency_key = 'task-key';",
    ).strip() == "2"
    assert _psql(
        container_name,
        (
            "select count(*) from action_items "
            f"where org_id = '{ORG_A}' and idempotency_key is null;"
        ),
    ).strip() == "2"


@pytest.mark.parametrize(
    "insert_sql",
    [
        f"""
        insert into customer_facts(org_id, customer_id, fact_type, content, idempotency_key)
        values ('{ORG_A}', '{CUSTOMER_A}', 'pref', 'AM', 'same-key')
        on conflict (org_id, idempotency_key) do nothing;
        """,
        f"""
        insert into action_items(org_id, customer_id, description, idempotency_key)
        values ('{ORG_A}', '{CUSTOMER_A}', 'Call back', 'same-key')
        on conflict (org_id, idempotency_key) do nothing;
        """,
    ],
)
def test_historical_partial_indexes_do_not_support_postgrest_conflict_target(
    insert_sql: str,
) -> None:
    with _postgres_database("crm-idempotency-red") as container_name:
        _create_legacy_crm_tables(container_name)

        _assert_postgrest_conflict_target_rejects_partial_index(container_name, insert_sql)


def test_crm_idempotency_migration_preserves_legacy_indexes() -> None:
    with _postgres_database("crm-idempotency-upgrade") as container_name:
        _create_legacy_crm_tables(container_name)
        _psql(
            container_name,
            f"""
            insert into customer_facts(org_id, customer_id, fact_type, content, idempotency_key)
            values ('{ORG_A}', '{CUSTOMER_A}', 'legacy', 'kept', 'existing-key');
            insert into customer_facts(org_id, customer_id, fact_type, content)
            values
              ('{ORG_A}', '{CUSTOMER_A}', 'manual', 'one'),
              ('{ORG_A}', '{CUSTOMER_A}', 'manual', 'two');
            """,
        )

        _apply_sql_file(container_name, FIX_IDEMPOTENCY_MIGRATION)
        _apply_sql_file(container_name, FIX_IDEMPOTENCY_MIGRATION)

        indexes = _psql(
            container_name,
            (
                "select indexname from pg_indexes "
                "where tablename in ('customer_facts', 'action_items') "
                "order by indexname;"
            ),
        )
        assert "customer_facts_org_idempotency_key_unique" in indexes
        assert "customer_facts_org_idempotency_key_full_unique" in indexes
        assert "action_items_org_idempotency_key_unique" in indexes
        assert "action_items_org_idempotency_key_full_unique" in indexes
        assert _psql(
            container_name,
            "select content from customer_facts where idempotency_key = 'existing-key';",
        ).strip() == "kept"
        assert _psql(
            container_name,
            "select count(*) from customer_facts where idempotency_key is null;",
        ).strip() == "2"


def test_crm_idempotency_migration_supports_postgrest_conflict_target() -> None:
    with _postgres_database("crm-idempotency-green") as container_name:
        _create_legacy_crm_tables(container_name)
        _apply_sql_file(container_name, FIX_IDEMPOTENCY_MIGRATION)

        _exercise_fact_idempotency(container_name)
        _exercise_task_idempotency(container_name)


def test_fresh_schema_supports_postgrest_conflict_target() -> None:
    with _postgres_database("crm-idempotency-fresh") as container_name:
        _apply_fresh_schema(container_name)
        _seed_fresh_crm(container_name)

        _exercise_fact_idempotency(container_name)
        _exercise_task_idempotency(container_name)

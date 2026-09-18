from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import pytest

from triple_hybrid_rag import cli
from triple_hybrid_rag.auth import bootstrap as bootstrap_module
from triple_hybrid_rag.auth.bootstrap import (
    AdminBootstrapRequest,
    bootstrap_admin_user,
    resolve_identity_database_url,
)


class FakeTransaction:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *_exc: object) -> None:
        return None


@dataclass
class FakeIdentityConnection:
    users: list[dict[str, Any]]
    tenants: dict[str, dict[str, Any]]
    memberships: dict[tuple[str, str], str]
    statements: list[tuple[str, tuple[Any, ...]]]

    def transaction(self, *, isolation: str) -> FakeTransaction:
        assert isolation == "serializable"
        return FakeTransaction()

    async def fetchval(self, query: str, *args: Any) -> int:
        self.statements.append((query, args))
        if query == "SELECT COUNT(*) FROM rag_users":
            return len(self.users)
        if query == "SELECT COUNT(*) FROM rag_users WHERE is_admin = TRUE":
            return sum(1 for user in self.users if user["is_admin"])
        raise AssertionError(f"unexpected fetchval query: {query}")

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        self.statements.append((query, args))
        if query.startswith("SELECT id, email FROM rag_users"):
            email = str(args[0]).lower()
            return next((user for user in self.users if user["email"].lower() == email), None)
        if query.startswith("INSERT INTO rag_users"):
            email, password_hash, display_name = args
            user = {
                "id": "00000000-0000-0000-0000-000000000001",
                "email": email,
                "password_hash": password_hash,
                "display_name": display_name,
                "is_admin": True,
            }
            self.users.append(user)
            return {"id": user["id"], "email": user["email"]}
        raise AssertionError(f"unexpected fetchrow query: {query}")

    async def execute(self, query: str, *args: Any) -> str:
        self.statements.append((query, args))
        if query.startswith("SELECT pg_advisory_xact_lock"):
            return "SELECT 1"
        if query.startswith("INSERT INTO rag_tenants"):
            tenant_id, display_name, created_by_user_id = args
            self.tenants[str(tenant_id)] = {
                "id": tenant_id,
                "display_name": display_name,
                "created_by_user_id": created_by_user_id,
            }
            return "INSERT 0 1"
        if query.startswith("INSERT INTO rag_user_tenant_memberships"):
            user_id, tenant_id = args
            self.memberships[(str(user_id), str(tenant_id))] = "owner"
            return "INSERT 0 1"
        raise AssertionError(f"unexpected execute query: {query}")


@pytest.fixture(autouse=True)
def stable_hash(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(bootstrap_module, "hash_password", lambda _password: "bcrypt-redacted")
    yield


@pytest.mark.asyncio
async def test_bootstrap_creates_first_admin_and_owner_membership() -> None:
    conn = FakeIdentityConnection(users=[], tenants={}, memberships={}, statements=[])

    result = await bootstrap_admin_user(
        conn,
        AdminBootstrapRequest(
            email="Admin@Example.COM",
            password="strong-password",
            display_name="Root Admin",
            tenant_id="tenant-a",
            tenant_display_name="Tenant A",
        ),
    )

    assert result.created is True
    assert result.reason == "created_first_admin"
    assert result.email == "admin@example.com"
    assert conn.users == [
        {
            "id": "00000000-0000-0000-0000-000000000001",
            "email": "admin@example.com",
            "password_hash": "bcrypt-redacted",
            "display_name": "Root Admin",
            "is_admin": True,
        }
    ]
    assert conn.tenants["tenant-a"]["display_name"] == "Tenant A"
    assert conn.memberships[("00000000-0000-0000-0000-000000000001", "tenant-a")] == "owner"
    assert not any("strong-password" in repr(statement) for statement in conn.statements)


@pytest.mark.asyncio
async def test_bootstrap_is_idempotent_and_preserves_existing_users() -> None:
    existing = {
        "id": "00000000-0000-0000-0000-000000000099",
        "email": "existing@example.com",
        "password_hash": "kept",
        "display_name": "Existing",
        "is_admin": False,
    }
    conn = FakeIdentityConnection(
        users=[existing.copy()], tenants={}, memberships={}, statements=[]
    )

    result = await bootstrap_admin_user(
        conn,
        AdminBootstrapRequest(
            email="new-admin@example.com",
            password="strong-password",
            tenant_id="tenant-a",
        ),
    )

    assert result.created is False
    assert result.reason == "users_exist"
    assert result.user_id is None
    assert conn.users == [existing]
    assert conn.tenants == {}
    assert conn.memberships == {}
    assert not any(query.startswith("INSERT INTO rag_users") for query, _args in conn.statements)


@pytest.mark.asyncio
async def test_bootstrap_conflict_path_does_not_abort_transaction() -> None:
    existing = {
        "id": "00000000-0000-0000-0000-000000000123",
        "email": "admin@example.com",
        "password_hash": "kept",
        "display_name": "Existing Admin",
        "is_admin": True,
    }

    class ConflictIdentityConnection(FakeIdentityConnection):
        async def fetchval(self, query: str, *args: Any) -> int:
            self.statements.append((query, args))
            if query == "SELECT COUNT(*) FROM rag_users":
                return 0
            if query == "SELECT COUNT(*) FROM rag_users WHERE is_admin = TRUE":
                return 0
            raise AssertionError(f"unexpected fetchval query: {query}")

        async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
            self.statements.append((query, args))
            if query.startswith("INSERT INTO rag_users"):
                return None
            if query.startswith("SELECT id, email FROM rag_users"):
                return existing
            raise AssertionError(f"unexpected fetchrow query: {query}")

    conn = ConflictIdentityConnection(users=[], tenants={}, memberships={}, statements=[])

    result = await bootstrap_admin_user(
        conn,
        AdminBootstrapRequest(
            email="admin@example.com",
            password="strong-password",
            tenant_id="tenant-a",
        ),
    )

    assert result.created is False
    assert result.reason == "users_exist"
    assert result.user_id == existing["id"]
    assert not conn.tenants
    assert not conn.memberships
    insert_statements = [
        query for query, _args in conn.statements if query.startswith("INSERT INTO rag_users")
    ]
    assert insert_statements
    assert "ON CONFLICT (email) DO NOTHING" in insert_statements[0]


def test_identity_dsn_resolution_never_falls_back_to_content_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key in (
        "THR_AUTH_DATABASE_URL",
        "THR_IDENTITY_DATABASE_URL",
        "RAG_AUTH_DATABASE_URL",
        "AUTH_DATABASE_URL",
    ):
        monkeypatch.delenv(key, raising=False)

    config = argparse.Namespace(
        auth_database_url="",
        database_url="postgresql://content-user:secret@localhost:54332/rag_db",
    )

    assert resolve_identity_database_url(config) == ""


def test_cli_admin_bootstrap_reads_password_from_stdin_without_argument(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = cli._build_parser()
    args = parser.parse_args(
        [
            "admin-bootstrap",
            "--email",
            "admin@example.com",
            "--tenant",
            "tenant-a",
            "--password-stdin",
            "--json",
        ]
    )
    assert not hasattr(args, "password")

    async def fake_bootstrap_from_dsn(dsn: str, request: AdminBootstrapRequest) -> Any:
        assert dsn == "postgresql://identity-admin:redacted@localhost/thr"
        assert request.password == "stdin-secret-123"
        return bootstrap_module.AdminBootstrapResult(
            created=True,
            reason="created_first_admin",
            email=request.email,
            user_id="00000000-0000-0000-0000-000000000001",
            tenant_id=request.tenant_id,
            existing_user_count=0,
            existing_admin_count=0,
        )

    monkeypatch.setattr(cli.sys, "stdin", _StringReader("stdin-secret-123\n"))
    monkeypatch.setattr(
        "triple_hybrid_rag.auth.bootstrap.resolve_identity_database_url",
        lambda: "postgresql://identity-admin:redacted@localhost/thr",
    )
    monkeypatch.setattr(
        "triple_hybrid_rag.auth.bootstrap.bootstrap_admin_user_from_dsn",
        fake_bootstrap_from_dsn,
    )

    import asyncio

    asyncio.run(cli._run_admin_bootstrap(args))

    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == "admin-bootstrap"
    assert payload["created"] is True
    assert "stdin-secret" not in json.dumps(payload)


class _StringReader:
    def __init__(self, value: str) -> None:
        self._value = value

    def readline(self) -> str:
        return self._value

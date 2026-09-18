from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast
from urllib.parse import parse_qs, urlsplit

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.session_backends import (
    SessionBackendConfigurationError,
    SessionRecord,
    SessionStoreProtocol,
    SQLiteSessionStore,
    SupabaseSessionStore,
    create_session_store,
)


async def test_sqlite_session_store_persists_across_restart_and_scopes_by_tenant(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "sessions.sqlite3"
    expires_at = datetime.now(UTC) + timedelta(hours=1)
    store = SQLiteSessionStore(db_path)
    tenant_a = SessionRecord(
        session_id="shared-session",
        tenant_id="tenant-a",
        subject_id="subject-a",
        state={"query": "refund"},
        metadata={"source": "test"},
        expires_at=expires_at,
    )
    tenant_b = SessionRecord(
        session_id="shared-session",
        tenant_id="tenant-b",
        subject_id="subject-b",
        state={"query": "pricing"},
    )

    await store.create(tenant_a)
    await store.create(tenant_b)
    await store.close()

    restarted = SQLiteSessionStore(db_path)
    loaded_a = await restarted.get("tenant-a", "shared-session")
    loaded_b = await restarted.get("tenant-b", "shared-session")

    assert isinstance(restarted, SessionStoreProtocol)
    assert loaded_a == tenant_a
    assert loaded_b == tenant_b

    updated = await restarted.update(
        "tenant-a",
        "shared-session",
        state={"query": "updated"},
        metadata={"source": "restart"},
        last_trace_id="trace-1",
    )

    assert updated is not None
    assert updated.state == {"query": "updated"}
    assert updated.metadata == {"source": "restart"}
    assert updated.last_trace_id == "trace-1"
    assert await restarted.list("tenant-a", {"subject_id": "subject-a"}) == [updated]
    assert await restarted.list("tenant-b", {"subject_id": "subject-a"}) == []
    assert await restarted.delete("tenant-b", "shared-session") is True
    assert await restarted.get("tenant-b", "shared-session") is None
    assert await restarted.get("tenant-a", "shared-session") == updated


async def test_sqlite_session_store_propagates_errors_and_expires_due(tmp_path: Path) -> None:
    store = SQLiteSessionStore(tmp_path / "sessions.sqlite3")
    now = datetime.now(UTC)
    expired = SessionRecord(
        session_id="expired",
        tenant_id="tenant-a",
        subject_id="subject-a",
        expires_at=now - timedelta(seconds=1),
    )
    active = SessionRecord(
        session_id="active",
        tenant_id="tenant-a",
        subject_id="subject-a",
        expires_at=now + timedelta(seconds=60),
    )

    await store.create(expired)
    await store.create(active)

    with pytest.raises(Exception, match="UNIQUE|constraint"):
        await store.create(active)
    with pytest.raises(ValueError, match="Unsupported session update fields"):
        await store.update("tenant-a", "active", forbidden=True)

    assert await store.expire_due(now=now) == 1
    assert await store.get("tenant-a", "expired") is None
    assert await store.get("tenant-a", "active") == active


def test_create_session_store_fails_closed_when_persistence_is_required() -> None:
    config = RAGConfig(**cast(Any, {"_env_file": None, "rag_session_state_backend": "memory"}))

    with pytest.raises(SessionBackendConfigurationError, match="Persistent session storage"):
        create_session_store(config)

    assert create_session_store(config, persist_required=False) is None


def test_create_session_store_builds_sqlite_backend_from_config(tmp_path: Path) -> None:
    config = RAGConfig(
        **cast(
            Any,
            {
                "_env_file": None,
                "rag_session_state_backend": "sqlite",
                "rag_session_state_sqlite_path": str(tmp_path / "configured.sqlite3"),
            },
        )
    )

    store = create_session_store(config)

    assert isinstance(store, SQLiteSessionStore)
    assert store.database_path == tmp_path / "configured.sqlite3"


def test_supabase_session_store_requires_explicit_credentials() -> None:
    store = SupabaseSessionStore(url="", key="")

    with pytest.raises(
        SessionBackendConfigurationError,
        match="rag_session_state_supabase_url",
    ):
        store._get_client()


async def test_supabase_session_store_uses_tenant_filters_for_sdk_crud() -> None:
    client = _FakeSupabaseClient()
    store = SupabaseSessionStore(client=client)
    record = SessionRecord(
        session_id="session-1",
        tenant_id="tenant-a",
        subject_id="subject-a",
        state={"step": "draft"},
    )

    await store.create(record)
    assert await store.get("tenant-b", "session-1") is None
    loaded = await store.get("tenant-a", "session-1")
    updated = await store.update("tenant-a", "session-1", state={"step": "final"})
    listed = await store.list("tenant-a", {"subject_id": "subject-a"})

    assert loaded == record
    assert updated is not None
    assert updated.state == {"step": "final"}
    assert listed == [updated]
    assert await store.delete("tenant-b", "session-1") is False
    assert await store.delete("tenant-a", "session-1") is True
    assert client.filters_for("delete")[-1] == [
        ("tenant_id", "tenant-a"),
        ("session_id", "session-1"),
    ]


async def test_supabase_session_store_uses_installed_sdk_with_local_http_fixture() -> None:
    pytest.importorskip("supabase")
    server, state, base_url = _start_supabase_fixture()
    try:
        store = SupabaseSessionStore(url=base_url, key="synthetic-key")
        now = datetime.now(UTC)
        expired = SessionRecord(
            session_id="expired",
            tenant_id="tenant-a",
            subject_id="subject-expired",
            expires_at=now - timedelta(seconds=1),
        )
        active = SessionRecord(
            session_id="session-1",
            tenant_id="tenant-a",
            subject_id="subject-a",
            state={"step": "draft"},
            expires_at=now + timedelta(seconds=60),
        )

        await store.create(expired)
        await store.create(active)
        assert await store.get("tenant-b", "session-1") is None
        loaded = await store.get("tenant-a", "session-1")
        updated = await store.update("tenant-a", "session-1", state={"step": "final"})
        listed = await store.list("tenant-a", {"subject_id": "subject-a"})

        assert loaded == active
        assert updated is not None
        assert updated.state == {"step": "final"}
        assert listed == [updated]
        assert await store.expire_due(now=now) == 1
        assert await store.get("tenant-a", "expired") is None
        assert await store.delete("tenant-b", "session-1") is False
        assert await store.delete("tenant-a", "session-1") is True
        get_filters = state.filters_for("GET", "rag_session_state")
        assert _only_filters(get_filters[0], "tenant_id", "session_id", "limit") == {
            "tenant_id": ["eq.tenant-b"],
            "session_id": ["eq.session-1"],
            "limit": ["1"],
        }
        assert _only_filters(get_filters[1], "tenant_id", "session_id", "limit") == {
            "tenant_id": ["eq.tenant-a"],
            "session_id": ["eq.session-1"],
            "limit": ["1"],
        }
        assert state.filters_for("PATCH", "rag_session_state")[-1]["tenant_id"] == ["eq.tenant-a"]
        assert state.filters_for("DELETE", "rag_session_state")[-2]["tenant_id"] == ["eq.tenant-b"]
        assert state.filters_for("DELETE", "rag_session_state")[-1]["session_id"] == [
            "eq.session-1"
        ]
        assert any(
            filters.get("expires_at") == [f"lte.{now.isoformat()}"]
            for filters in state.filters_for("DELETE", "rag_session_state")
        )

        state.force_error = True
        with pytest.raises(Exception, match="synthetic failure"):
            await store.get("tenant-a", "missing")
    finally:
        server.shutdown()
        server.server_close()


@dataclass
class _FakeResponse:
    data: Any


class _FakeSupabaseClient:
    def __init__(self) -> None:
        self.rows: dict[tuple[str, str], dict[str, Any]] = {}
        self.operations: list[_FakeQuery] = []

    def table(self, table_name: str) -> _FakeQuery:
        query = _FakeQuery(self, table_name)
        self.operations.append(query)
        return query

    def filters_for(self, action: str) -> list[list[tuple[str, Any]]]:
        return [query.filters for query in self.operations if query.action == action]


class _FakeQuery:
    def __init__(self, client: _FakeSupabaseClient, table_name: str) -> None:
        self.client = client
        self.table_name = table_name
        self.action = "select"
        self.payload: dict[str, Any] | None = None
        self.filters: list[tuple[str, Any]] = []

    def insert(self, payload: dict[str, Any]) -> _FakeQuery:
        self.action = "insert"
        self.payload = payload
        return self

    def select(self, *_columns: str) -> _FakeQuery:
        return self

    def update(self, payload: dict[str, Any]) -> _FakeQuery:
        self.action = "update"
        self.payload = payload
        return self

    def delete(self) -> _FakeQuery:
        self.action = "delete"
        return self

    def eq(self, column: str, value: Any) -> _FakeQuery:
        self.filters.append((column, value))
        return self

    def limit(self, _count: int) -> _FakeQuery:
        return self

    def execute(self) -> _FakeResponse:
        if self.action == "insert":
            assert self.payload is not None
            key = (self.payload["tenant_id"], self.payload["session_id"])
            self.client.rows[key] = dict(self.payload)
            return _FakeResponse([dict(self.payload)])

        rows = [row for key, row in self.client.rows.items() if self._matches(key, row)]
        if self.action == "update":
            assert self.payload is not None
            for row in rows:
                row.update(self.payload)
            return _FakeResponse([dict(row) for row in rows])
        if self.action == "delete":
            for row in rows:
                key = (row["tenant_id"], row["session_id"])
                del self.client.rows[key]
            return _FakeResponse([dict(row) for row in rows])
        return _FakeResponse([dict(row) for row in rows])

    def _matches(self, key: tuple[str, str], row: dict[str, Any]) -> bool:
        return all(row.get(column) == value for column, value in self.filters)


class _SupabaseFixtureState:
    def __init__(self) -> None:
        self.rows: dict[tuple[str, str], dict[str, Any]] = {}
        self.requests: list[dict[str, Any]] = []
        self.force_error = False

    def filters_for(self, method: str, table: str) -> list[dict[str, list[str]]]:
        return [
            request["query"]
            for request in self.requests
            if request["method"] == method and request["table"] == table
        ]


class _SupabaseFixtureHandler(BaseHTTPRequestHandler):
    state: _SupabaseFixtureState

    def log_message(self, _format: str, *_args: Any) -> None:
        return None

    def do_GET(self) -> None:
        self._handle("GET")

    def do_POST(self) -> None:
        self._handle("POST")

    def do_PATCH(self) -> None:
        self._handle("PATCH")

    def do_DELETE(self) -> None:
        self._handle("DELETE")

    def _handle(self, method: str) -> None:
        parsed = urlsplit(self.path)
        parts = parsed.path.strip("/").split("/")
        table = parts[-1] if len(parts) >= 3 and parts[:2] == ["rest", "v1"] else ""
        query = parse_qs(parsed.query)
        self.state.requests.append({"method": method, "table": table, "query": query})
        if self.state.force_error:
            self._send_json(
                500,
                {
                    "message": "synthetic failure",
                    "code": "PGRST000",
                    "details": "local fixture forced error",
                    "hint": None,
                },
            )
            return
        if table != "rag_session_state":
            self._send_json(404, {"message": "unknown table"})
            return

        payload = self._read_json_body()
        if method == "POST":
            row = dict(payload)
            self.state.rows[(row["tenant_id"], row["session_id"])] = row
            self._send_json(201, [row])
            return

        rows = [row for row in self.state.rows.values() if _fixture_row_matches(row, query)]
        if method == "PATCH":
            updated = []
            for row in rows:
                row.update(payload)
                updated.append(dict(row))
            self._send_json(200, updated)
            return
        if method == "DELETE":
            deleted = [dict(row) for row in rows]
            for row in rows:
                del self.state.rows[(row["tenant_id"], row["session_id"])]
            self._send_json(200, deleted)
            return
        self._send_json(200, [dict(row) for row in rows])

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("content-length", "0"))
        if length == 0:
            return {}
        decoded = json.loads(self.rfile.read(length))
        assert isinstance(decoded, dict)
        return decoded

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _start_supabase_fixture() -> tuple[ThreadingHTTPServer, _SupabaseFixtureState, str]:
    state = _SupabaseFixtureState()

    class Handler(_SupabaseFixtureHandler):
        pass

    Handler.state = state
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = cast(tuple[str, int], server.server_address)
    return server, state, f"http://{host}:{port}"


def _fixture_row_matches(row: dict[str, Any], query: dict[str, list[str]]) -> bool:
    for column, filters in query.items():
        if column == "select":
            continue
        for raw_filter in filters:
            operator, _, raw_value = raw_filter.partition(".")
            value = row.get(column)
            if operator == "eq" and str(value) != raw_value:
                return False
            if operator == "lte" and (value is None or str(value) > raw_value):
                return False
    return True


def _only_filters(
    query: dict[str, list[str]],
    *columns: str,
) -> dict[str, list[str]]:
    return {column: query[column] for column in columns}

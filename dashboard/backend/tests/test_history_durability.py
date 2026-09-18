"""Query history durability contract tests for configured database storage."""

from __future__ import annotations

import json
import logging
import sys
from contextlib import AbstractAsyncContextManager
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
TESTS_ROOT = Path(__file__).resolve().parent
if str(TESTS_ROOT) not in sys.path:
    sys.path.insert(0, str(TESTS_ROOT))

from test_api_contracts import TENANT_HEADERS, _load_dashboard_main  # noqa: E402

SECRET_ERROR = "db password=secret-value"


class _Acquire(AbstractAsyncContextManager[Any]):
    def __init__(self, connection: _HistoryConnection) -> None:
        self.connection = connection

    async def __aenter__(self) -> _HistoryConnection:
        return self.connection

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None


class _HistoryPool:
    def __init__(self, connection: _HistoryConnection) -> None:
        self.connection = connection

    def acquire(self) -> _Acquire:
        return _Acquire(self.connection)


class _HistoryConnection:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []
        self.execute_calls: list[tuple[str, tuple[Any, ...]]] = []
        self.fetch_calls: list[tuple[str, tuple[Any, ...]]] = []
        self.fail_execute = False
        self.fail_fetch = False

    async def execute(self, query: str, *args: Any) -> str:
        self.execute_calls.append((query, args))
        if self.fail_execute:
            raise RuntimeError(SECRET_ERROR)
        normalized = " ".join(query.lower().split())
        if normalized.startswith("insert into rag_query_traces"):
            self.rows.append(
                {
                    "id": args[0],
                    "trace_id": args[1],
                    "tenant_id": args[2],
                    "user_id": args[3],
                    "query_text": args[4],
                    "collection": args[5],
                    "top_k": args[6],
                    "results_json": json.loads(cast(str, args[7])),
                    "provider_metadata": json.loads(cast(str, args[8])),
                    "created_at": args[9],
                }
            )
            return "INSERT 0 1"
        if normalized.startswith("delete from rag_query_traces where id = $1 and tenant_id = $2"):
            entry_id, tenant_id = str(args[0]), str(args[1])
            before = len(self.rows)
            self.rows = [
                row
                for row in self.rows
                if not (str(row["id"]) == entry_id and str(row["tenant_id"]) == tenant_id)
            ]
            return f"DELETE {before - len(self.rows)}"
        if normalized.startswith("delete from rag_query_traces where tenant_id = $1"):
            tenant_id = str(args[0])
            before = len(self.rows)
            self.rows = [row for row in self.rows if str(row["tenant_id"]) != tenant_id]
            return f"DELETE {before - len(self.rows)}"
        if normalized.startswith("delete from rag_query_traces where id = $1"):
            entry_id = str(args[0])
            before = len(self.rows)
            self.rows = [row for row in self.rows if str(row["id"]) != entry_id]
            return f"DELETE {before - len(self.rows)}"
        msg = f"unexpected execute query: {query}"
        raise AssertionError(msg)

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        self.fetch_calls.append((query, args))
        if self.fail_fetch:
            raise RuntimeError(SECRET_ERROR)
        normalized = " ".join(query.lower().split())
        if "from rag_query_traces" not in normalized:
            msg = f"unexpected fetch query: {query}"
            raise AssertionError(msg)
        rows = list(self.rows)
        if "where tenant_id = $1" in normalized:
            tenant_id = str(args[0])
            rows = [row for row in rows if str(row["tenant_id"]) == tenant_id]
            limit = int(args[1])
        else:
            limit = int(args[0])
        rows.sort(key=lambda row: row["created_at"], reverse=True)
        return rows[:limit]


def _configured_history_app() -> tuple[ModuleType, TestClient, _HistoryConnection]:
    main = _load_dashboard_main()
    typed_main = cast(Any, main)
    connection = _HistoryConnection()
    pool = _HistoryPool(connection)
    store = typed_main.QueryHistoryStore(pool=pool)
    typed_main._db_pool = pool
    typed_main._query_history_store = store
    typed_main.query_history = store._records
    typed_main.app.state.allow_header_auth_fallback = True
    return main, TestClient(typed_main.app), connection


def _assert_redacted_503(response_text: str, caplog: pytest.LogCaptureFixture) -> None:
    assert "secret-value" not in response_text
    assert "password" not in response_text.lower()
    log_text = caplog.text
    assert "secret-value" not in log_text
    assert "password" not in log_text.lower()


@pytest.mark.asyncio
async def test_configured_db_add_persists_results_count_metadata_without_memory_duplicate() -> None:
    main = _load_dashboard_main()
    typed_main = cast(Any, main)
    connection = _HistoryConnection()
    store = typed_main.QueryHistoryStore(pool=_HistoryPool(connection))

    record = await store.add(
        tenant_id="tenant-a",
        query_text="durable count",
        results_count=7,
        results_json={"results": [{"id": "r1"}]},
        provider_metadata={"provider": "fake"},
    )

    assert record["results_count"] == 7
    assert store._records == []
    assert connection.rows[0]["provider_metadata"] == {
        "provider": "fake",
        "history_results_count": 7,
    }


@pytest.mark.asyncio
async def test_configured_db_history_read_round_trips_metadata_and_legacy_counts() -> None:
    main = _load_dashboard_main()
    typed_main = cast(Any, main)
    connection = _HistoryConnection()
    now = datetime(2026, 9, 11, 12, 0, tzinfo=UTC)
    connection.rows.extend(
        [
            {
                "id": "metadata-count",
                "trace_id": "trace-1",
                "tenant_id": "tenant-a",
                "user_id": None,
                "query_text": "metadata count wins",
                "collection": None,
                "top_k": None,
                "results_json": {"results": [{"id": "ignored"}]},
                "provider_metadata": {"history_results_count": 4},
                "created_at": now,
            },
            {
                "id": "legacy-count",
                "trace_id": "trace-2",
                "tenant_id": "tenant-a",
                "user_id": None,
                "query_text": "legacy results length",
                "collection": None,
                "top_k": None,
                "results_json": {"results": [{}, {}, {}]},
                "provider_metadata": {},
                "created_at": now.replace(minute=1),
            },
            {
                "id": "no-count",
                "trace_id": "trace-3",
                "tenant_id": "tenant-a",
                "user_id": None,
                "query_text": "no count",
                "collection": None,
                "top_k": None,
                "results_json": {},
                "provider_metadata": {},
                "created_at": now.replace(minute=2),
            },
        ]
    )
    store = typed_main.QueryHistoryStore(pool=_HistoryPool(connection))

    history = await store.get_history(tenant_id="tenant-a")

    assert [entry["id"] for entry in history["entries"]] == [
        "no-count",
        "legacy-count",
        "metadata-count",
    ]
    assert [entry["results_count"] for entry in history["entries"]] == [0, 3, 4]
    assert connection.fetch_calls
    query, args = connection.fetch_calls[0]
    assert "WHERE tenant_id = $1" in query
    assert args[:2] == ("tenant-a", 50)


def test_get_history_db_failure_returns_generic_503_without_memory_fallback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    main, client, connection = _configured_history_app()
    cast(Any, main).query_history.append(
        {
            "id": "memory-only",
            "tenant_id": "tenant-a",
            "query": "must not leak fallback",
            "results_count": 99,
            "timestamp": "2026-09-11T00:00:00+00:00",
        }
    )
    connection.fail_fetch = True

    with caplog.at_level(logging.WARNING):
        response = client.get("/v1/history", headers=TENANT_HEADERS)

    assert response.status_code == 503
    assert "memory-only" not in response.text
    _assert_redacted_503(response.text, caplog)


def test_post_history_db_failure_returns_generic_503_and_does_not_mutate_memory(
    caplog: pytest.LogCaptureFixture,
) -> None:
    main, client, connection = _configured_history_app()
    typed_main = cast(Any, main)
    typed_main.query_history.append(
        {
            "id": "00000000-0000-4000-8000-000000000091",
            "tenant_id": "tenant-a",
            "query": "existing",
            "results_count": 1,
            "timestamp": "2026-09-11T00:00:00+00:00",
        }
    )
    before = list(typed_main.query_history)
    connection.fail_execute = True

    with caplog.at_level(logging.WARNING):
        response = client.post(
            "/v1/history",
            headers=TENANT_HEADERS,
            json={"query": "write should fail", "results_count": 3},
        )

    assert response.status_code == 503
    assert typed_main.query_history == before
    _assert_redacted_503(response.text, caplog)


def test_clear_history_db_failure_returns_generic_503_and_does_not_mutate_memory(
    caplog: pytest.LogCaptureFixture,
) -> None:
    main, client, connection = _configured_history_app()
    typed_main = cast(Any, main)
    typed_main.query_history.append(
        {
            "id": "00000000-0000-4000-8000-000000000091",
            "tenant_id": "tenant-a",
            "query": "existing",
            "results_count": 1,
            "timestamp": "2026-09-11T00:00:00+00:00",
        }
    )
    before = list(typed_main.query_history)
    connection.fail_execute = True

    with caplog.at_level(logging.WARNING):
        response = client.delete("/v1/history", headers=TENANT_HEADERS)

    assert response.status_code == 503
    assert typed_main.query_history == before
    _assert_redacted_503(response.text, caplog)


def test_delete_history_db_failure_cannot_claim_success_or_mutate_memory(
    caplog: pytest.LogCaptureFixture,
) -> None:
    main, client, connection = _configured_history_app()
    typed_main = cast(Any, main)
    typed_main.query_history.append(
        {
            "id": "00000000-0000-4000-8000-000000000091",
            "tenant_id": "tenant-a",
            "query": "existing",
            "results_count": 1,
            "timestamp": "2026-09-11T00:00:00+00:00",
        }
    )
    before = list(typed_main.query_history)
    connection.fail_execute = True

    with caplog.at_level(logging.WARNING):
        response = client.delete(
            "/v1/history/00000000-0000-4000-8000-000000000091", headers=TENANT_HEADERS
        )

    assert response.status_code == 503
    assert typed_main.query_history == before
    _assert_redacted_503(response.text, caplog)


def test_delete_missing_history_entry_preserves_404_and_tenant_predicate() -> None:
    _main, client, connection = _configured_history_app()

    response = client.delete(
        "/v1/history/00000000-0000-4000-8000-000000000092", headers=TENANT_HEADERS
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "History entry not found"
    assert connection.execute_calls
    query, args = connection.execute_calls[0]
    assert "WHERE id = $1 AND tenant_id = $2" in query
    assert args == ("00000000-0000-4000-8000-000000000092", "tenant-a")


def test_malformed_history_identifier_is_rejected_before_storage() -> None:
    _main, client, connection = _configured_history_app()
    response = client.delete("/v1/history/not-a-uuid", headers=TENANT_HEADERS)
    assert response.status_code == 422
    assert connection.execute_calls == []


@pytest.mark.asyncio
async def test_memory_history_reuses_explicit_trace_but_preserves_manual_entries() -> None:
    main = cast(Any, _load_dashboard_main())
    store = main.QueryHistoryStore()
    first = await store.add(
        tenant_id="tenant-a", query_text="alpha", results_count=3, trace_id="shared"
    )
    replay = await store.add(
        tenant_id="tenant-a", query_text="changed", results_count=4, trace_id="shared"
    )
    other = await store.add(
        tenant_id="tenant-b", query_text="beta", results_count=2, trace_id="shared"
    )
    for _ in range(2):
        await store.add(tenant_id="tenant-a", query_text="manual", results_count=0)
    assert replay == first
    assert first["id"] != other["id"]
    history = await store.get_history(tenant_id="tenant-a")
    assert history["total"] == 3
    assert [row["query"] for row in history["entries"]] == ["manual", "manual", "alpha"]

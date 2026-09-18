from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import sys
from pathlib import Path
from urllib.parse import urlparse
from uuid import NAMESPACE_URL, uuid4, uuid5

import pytest

asyncpg = pytest.importorskip("asyncpg")
from triple_hybrid_rag.tenant import ConnectionBoundPool, TenantScopedPool  # noqa: E402

RUN = "THR_QUERY_TRACE_PERSISTENCE_RUN_LIVE"
DSN = "THR_QUERY_TRACE_PERSISTENCE_PG_DSN"
EXPECTED_DB = "THR_QUERY_TRACE_PERSISTENCE_EXPECTED_DATABASE"


def _dsn() -> str:
    if os.getenv(RUN) != "1":
        pytest.skip(f"set {RUN}=1")
    dsn, expected = os.getenv(DSN, ""), os.getenv(EXPECTED_DB, "")
    assert dsn and expected, f"{RUN}=1 requires {DSN} and {EXPECTED_DB}"
    try:
        parsed, port = urlparse(dsn), urlparse(dsn).port
    except ValueError as exc:
        raise AssertionError(f"{DSN} must be valid PostgreSQL") from exc
    assert parsed.scheme in {"postgres", "postgresql"}
    assert parsed.hostname == "127.0.0.1" and port == 55439
    assert not parsed.query and not parsed.fragment
    assert parsed.path.lstrip("/") == expected
    return dsn


def _main():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "dashboard_query_trace_live", root / "dashboard/backend/main.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _payload(trace: str, query: str, stage: str, doc: str) -> dict[str, object]:
    return {
        "trace_id": trace,
        "query": query,
        "query_trace": {"steps": [{"stage": stage}]},
        "citations": [{"document_id": doc, "occurrence_id": f"occ-{doc}"}],
    }


def _json(value: object) -> object:
    return json.loads(value) if isinstance(value, str) else value


async def _rows(conn: object, tenant: str, trace: str):
    async with TenantScopedPool(ConnectionBoundPool(conn), tenant).acquire() as scoped:
        return await scoped.fetch(
            """
            SELECT id, query_text, results_json, provider_metadata
            FROM rag_query_traces
            WHERE tenant_id=$1 AND trace_id=$2
            ORDER BY id
            """,
            tenant,
            trace,
        )


@pytest.mark.asyncio
async def test_live_pg_query_trace_helper_idempotent_scoped_rollback_only() -> None:
    dsn, main = _dsn(), _main()
    raw = await asyncio.wait_for(
        asyncpg.create_pool(dsn, min_size=1, max_size=2, command_timeout=5, timeout=5), 10
    )
    tenant_a = f"trace-a-{uuid4().hex}"
    tenant_b = f"trace-b-{uuid4().hex}"
    trace = f"trace-shared-{uuid4().hex}"
    try:
        async with raw.acquire() as conn:
            assert await conn.fetchval("SELECT current_database()") == os.environ[EXPECTED_DB]
            role = await conn.fetchrow(
                "SELECT rolsuper, rolbypassrls FROM pg_roles WHERE rolname=current_user"
            )
            assert role and not role["rolsuper"] and not role["rolbypassrls"]
            with pytest.raises(RuntimeError, match="rollback synthetic trace writes"):
                async with conn.transaction():
                    bound = ConnectionBoundPool(conn)
                    await main._persist_query_trace(
                        TenantScopedPool(bound, tenant_a),
                        tenant_a,
                        _payload(trace, "alpha", "retrieve", "doc-a"),
                    )
                    await main._persist_query_trace(
                        TenantScopedPool(bound, tenant_a),
                        tenant_a,
                        _payload(trace, "alpha updated", "answer", "doc-a"),
                    )
                    await main._persist_query_trace(
                        TenantScopedPool(bound, tenant_b),
                        tenant_b,
                        _payload(trace, "beta", "retrieve", "doc-b"),
                    )
                    rows_a, rows_b = (
                        await _rows(conn, tenant_a, trace),
                        await _rows(conn, tenant_b, trace),
                    )
                    expected_a = uuid5(
                        NAMESPACE_URL,
                        json.dumps(["triple-hybrid-rag:query-trace", tenant_a, trace]),
                    )
                    expected_b = uuid5(
                        NAMESPACE_URL,
                        json.dumps(["triple-hybrid-rag:query-trace", tenant_b, trace]),
                    )
                    assert len(rows_a) == len(rows_b) == 1
                    assert rows_a[0]["id"] == expected_a and rows_b[0]["id"] == expected_b
                    assert rows_a[0]["query_text"] == "alpha"
                    assert _json(rows_a[0]["results_json"])["steps"] == [{"stage": "retrieve"}]
                    assert _json(rows_a[0]["provider_metadata"])["citations"] == [
                        {"document_id": "doc-a", "occurrence_id": "occ-doc-a"}
                    ]
                    await conn.execute("SELECT set_config('app.tenant_id', '', true)")
                    assert (
                        await conn.fetch(
                            "SELECT id FROM rag_query_traces WHERE tenant_id=$1", tenant_a
                        )
                        == []
                    )
                    await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_b)
                    assert (
                        await conn.fetch(
                            "SELECT id FROM rag_query_traces WHERE tenant_id=$1", tenant_a
                        )
                        == []
                    )
                    assert (
                        len(
                            await conn.fetch(
                                "SELECT id FROM rag_query_traces WHERE tenant_id=$1", tenant_b
                            )
                        )
                        == 1
                    )
                    raise RuntimeError("rollback synthetic trace writes")
            assert await _rows(conn, tenant_a, trace) == []
            assert await _rows(conn, tenant_b, trace) == []
    finally:
        await raw.close()


@pytest.mark.asyncio
async def test_live_pg_canonical_trace_and_history_share_one_record() -> None:
    dsn, main = _dsn(), _main()
    conn = await asyncpg.connect(dsn, timeout=5, command_timeout=5)
    tenant, trace = f"trace-history-{uuid4().hex}", f"history-{uuid4().hex}"
    try:
        assert await conn.fetchval("SELECT current_database()") == os.environ[EXPECTED_DB]
        role = await conn.fetchrow(
            "SELECT rolsuper, rolbypassrls FROM pg_roles WHERE rolname=current_user"
        )
        assert role and not role["rolsuper"] and not role["rolbypassrls"]
        with pytest.raises(RuntimeError, match="rollback synthetic history writes"):
            async with conn.transaction():
                pool = TenantScopedPool(ConnectionBoundPool(conn), tenant)
                payload = {**_payload(trace, "alpha", "retrieve", "doc-a"), "total_results": 3}
                await main._persist_query_trace(pool, tenant, payload)
                store = main.QueryHistoryStore(pool=pool)
                for _ in range(2):
                    await store.add(
                        tenant_id=tenant, query_text="alpha", results_count=3, trace_id=trace
                    )
                history = await store.get_history(tenant_id=tenant)
                assert len(history["entries"]) == 1
                entry = history["entries"][0]
                assert entry["trace_id"] == trace
                assert entry["results_count"] == 3
                assert entry["provider_metadata"]["citations"] == payload["citations"]
                assert entry["results_json"]["steps"] == [{"stage": "retrieve"}]
                raise RuntimeError("rollback synthetic history writes")
        assert await _rows(conn, tenant, trace) == []
    finally:
        await conn.close()

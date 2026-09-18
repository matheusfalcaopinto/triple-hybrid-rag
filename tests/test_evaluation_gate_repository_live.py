"""Env-gated live PostgreSQL checks for tenant-scoped eval gate persistence."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from typing import cast

import asyncpg
import pytest

from triple_hybrid_rag.evaluation.harness import EvalGateRecord, persist_eval_gate_record
from triple_hybrid_rag.governance.eval_gates import _eval_gate_rows

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]

_DEFAULT_DSN = "postgresql://postgres:thr_synthetic_validation_only@127.0.0.1:55439/thr_completion"
_TEST_MARKER = "eval_gate_repository_live"
_TENANTS = ("eval-gate-tenant-a", "eval-gate-tenant-b")
_GATE_ID = "eval.hyde.retrieval_quality.live_repository_contract"
_COMPLETED_AT = cast(str, datetime(2026, 9, 7, tzinfo=UTC))


def _live_dsn() -> str:
    if os.environ.get("THR_RUN_LIVE_EVAL_GATE_REPOSITORY") != "1":
        pytest.skip(
            "set THR_RUN_LIVE_EVAL_GATE_REPOSITORY=1 to run live eval gate repository checks"
        )
    return os.environ.get("THR_EVAL_GATE_DATABASE_URL", _DEFAULT_DSN)


@pytest.mark.asyncio
async def test_eval_gate_repository_persists_tenant_scoped_records_in_real_postgres() -> None:
    conn = await asyncpg.connect(_live_dsn(), timeout=5)
    run_ids: list[str] = []
    try:
        missing = [
            table
            for table in ("rag_eval_runs", "rag_eval_gates")
            if await conn.fetchval("SELECT to_regclass($1)", table) is None
        ]
        if missing:
            pytest.skip(
                f"live database has not applied eval gate schema tables: {', '.join(missing)}"
            )

        for tenant_id in _TENANTS:
            record = EvalGateRecord(
                gate_id=_GATE_ID,
                status="passing",
                suite="live_repository_contract",
                completed_at=_COMPLETED_AT,
                metrics={"ndcg@5": 1.0, "mrr": 1.0, "recall@10": 1.0, "pass": True},
                metadata={
                    "tenant_id": tenant_id,
                    "capability_id": "hyde",
                    "test_marker": _TEST_MARKER,
                    "validation_tier": "live_postgres_repository_contract",
                    "real_provider_validation": False,
                    "promotion_eligible": False,
                },
            )
            run_ids.append(
                await persist_eval_gate_record(
                    conn,
                    record,
                    tenant_id=tenant_id,
                    required_for=("hyde",),
                )
            )

        assert len(set(run_ids)) == 2
        run_rows = []
        gate_rows = []
        for tenant_id in _TENANTS:
            await conn.execute("SELECT set_config('app.tenant_id', $1, false)", tenant_id)
            run_rows.extend(
                await conn.fetch(
                    """
                    SELECT tenant_id, run_id, metadata->>'test_marker' AS test_marker
                    FROM rag_eval_runs
                    WHERE tenant_id = $1 AND run_id = ANY($2::text[])
                    ORDER BY tenant_id
                    """,
                    tenant_id,
                    run_ids,
                )
            )
            gate_rows.extend(
                await conn.fetch(
                    """
                    SELECT tenant_id, gate_id, latest_run_id, required_for,
                           metadata->>'test_marker' AS test_marker
                    FROM rag_eval_gates
                    WHERE tenant_id = $1 AND gate_id = $2
                    ORDER BY tenant_id
                    """,
                    tenant_id,
                    _GATE_ID,
                )
            )

        assert [(row["tenant_id"], row["run_id"], row["test_marker"]) for row in run_rows] == [
            (_TENANTS[0], run_ids[0], _TEST_MARKER),
            (_TENANTS[1], run_ids[1], _TEST_MARKER),
        ]
        assert [row["latest_run_id"] for row in gate_rows] == run_ids
        assert all(row["gate_id"] == _GATE_ID for row in gate_rows)
        assert all(row["required_for"] == ["hyde"] for row in gate_rows)
        assert all(row["test_marker"] == _TEST_MARKER for row in gate_rows)
    finally:
        for tenant_id in _TENANTS:
            await conn.execute("SELECT set_config('app.tenant_id', $1, false)", tenant_id)
            await conn.execute(
                "DELETE FROM rag_eval_gates WHERE tenant_id = $1 AND gate_id = $2",
                tenant_id,
                _GATE_ID,
            )
            if run_ids:
                await conn.execute(
                    "DELETE FROM rag_eval_runs WHERE tenant_id = $1 AND run_id = ANY($2::text[])",
                    tenant_id,
                    run_ids,
                )
        await conn.close()


@pytest.mark.asyncio
async def test_eval_gate_governance_reader_uses_current_v002_columns() -> None:
    conn = await asyncpg.connect(_live_dsn(), timeout=5)
    run_ids: list[str] = []
    tenant_id = "eval-gate-governance-reader"
    gate_id = f"{_GATE_ID}.governance_reader"
    try:
        missing = [
            table
            for table in ("rag_eval_runs", "rag_eval_gates")
            if await conn.fetchval("SELECT to_regclass($1)", table) is None
        ]
        if missing:
            pytest.skip(
                f"live database has not applied eval gate schema tables: {', '.join(missing)}"
            )

        record = EvalGateRecord(
            gate_id=gate_id,
            status="passing",
            suite="live_governance_reader_contract",
            completed_at=_COMPLETED_AT,
            metrics={"ndcg@5": 1.0, "mrr": 1.0, "recall@10": 1.0, "pass": True},
            metadata={
                "tenant_id": tenant_id,
                "capability_id": "hyde",
                "test_marker": _TEST_MARKER,
                "validation_tier": "live_postgres_governance_reader_contract",
                "real_provider_validation": False,
                "promotion_eligible": False,
            },
        )
        run_ids.append(
            await persist_eval_gate_record(
                conn,
                record,
                tenant_id=tenant_id,
                required_for=("hyde",),
            )
        )

        await conn.execute("SELECT set_config('app.tenant_id', $1, false)", tenant_id)
        rows = await _eval_gate_rows(conn, tenant_id)
        row = next(item for item in rows if item["gate_id"] == gate_id)

        assert row["latest_run_id"] == run_ids[0]
        assert row["last_run"] is not None
        assert row["last_run"]["suite"] == "live_governance_reader_contract"
        assert row["last_run"]["status"] == "passing"
        assert row["last_run"]["metrics"]["pass"] is True
        assert row["last_run"]["started_at"]
        assert row["last_run"]["completed_at"]
    finally:
        await conn.execute("SELECT set_config('app.tenant_id', $1, false)", tenant_id)
        await conn.execute(
            "DELETE FROM rag_eval_gates WHERE tenant_id = $1 AND gate_id = $2",
            tenant_id,
            gate_id,
        )
        if run_ids:
            await conn.execute(
                "DELETE FROM rag_eval_runs WHERE tenant_id = $1 AND run_id = ANY($2::text[])",
                tenant_id,
                run_ids,
            )
        await conn.close()

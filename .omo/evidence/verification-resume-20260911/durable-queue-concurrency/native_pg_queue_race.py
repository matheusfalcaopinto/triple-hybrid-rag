#!/usr/bin/env python3
from __future__ import annotations

import ast
import asyncio
import hashlib
import json
import os
import secrets
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import asyncpg

from triple_hybrid_rag.graph.durable_queue import PostgresGraphWriteQueue
from triple_hybrid_rag.graph.write_queue import GraphWriteOperation

BASE = Path('/mnt/nvme1tb/.thr-completion-resume-20260911')
LAUNCHER = BASE / 'backend_source_20260911_entry.py'
OUT = Path('.sisyphus/evidence/verification-resume-20260911/durable-queue-concurrency/native_pg_queue_race_result.json')


def load_launcher_env() -> dict[str, str]:
    tree = ast.parse(LAUNCHER.read_text(encoding='utf-8'), filename=str(LAUNCHER))
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(target, ast.Name) and target.id == 'env' for target in node.targets):
            continue
        if not isinstance(node.value, ast.Dict):
            continue
        values: dict[str, str] = {}
        for key_node, value_node in zip(node.value.keys, node.value.values, strict=True):
            if key_node is None:
                continue
            key = ast.literal_eval(key_node)
            if key in {'DATABASE_URL', 'AUTH_DATABASE_URL'}:
                values[str(key)] = str(ast.literal_eval(value_node))
        if {'DATABASE_URL', 'AUTH_DATABASE_URL'} <= values.keys():
            return values
    raise RuntimeError('DATABASE_URL/AUTH_DATABASE_URL not found')


def dsn_label(dsn: str) -> str:
    return hashlib.sha256(dsn.encode()).hexdigest()[:16]


class HoldAfterInsertConnection:
    def __init__(self, conn: Any, insert_seen: asyncio.Event, release_commit: asyncio.Event) -> None:
        self._conn = conn
        self._insert_seen = insert_seen
        self._release_commit = release_commit

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)

    def transaction(self, *args: Any, **kwargs: Any) -> Any:
        return HoldTransaction(self._conn.transaction(*args, **kwargs), self._release_commit)

    async def fetchrow(self, query: str, *args: Any, **kwargs: Any) -> Any:
        row = await self._conn.fetchrow(query, *args, **kwargs)
        if 'INSERT INTO graph_write_queue' in query:
            self._insert_seen.set()
        return row


class HoldTransaction:
    def __init__(self, tx: Any, release_commit: asyncio.Event) -> None:
        self._tx = tx
        self._release_commit = release_commit

    async def __aenter__(self) -> Any:
        return await self._tx.__aenter__()

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        if exc_type is None:
            await self._release_commit.wait()
        return await self._tx.__aexit__(exc_type, exc, tb)


class OneHeldAcquire:
    def __init__(self, acquire_cm: Any, insert_seen: asyncio.Event, release_commit: asyncio.Event) -> None:
        self._acquire_cm = acquire_cm
        self._insert_seen = insert_seen
        self._release_commit = release_commit
        self._conn: Any = None

    async def __aenter__(self) -> HoldAfterInsertConnection:
        self._conn = await self._acquire_cm.__aenter__()
        return HoldAfterInsertConnection(self._conn, self._insert_seen, self._release_commit)

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        return await self._acquire_cm.__aexit__(exc_type, exc, tb)


class OneHeldPool:
    def __init__(self, raw_pool: Any, insert_seen: asyncio.Event, release_commit: asyncio.Event) -> None:
        self._raw_pool = raw_pool
        self._insert_seen = insert_seen
        self._release_commit = release_commit
        self._used = False

    def acquire(self, **kwargs: Any) -> Any:
        cm = self._raw_pool.acquire(**kwargs)
        if not self._used:
            self._used = True
            return OneHeldAcquire(cm, self._insert_seen, self._release_commit)
        return cm


class CountingHandler:
    def __init__(self) -> None:
        self.effects: list[str] = []

    async def __call__(self, operation: GraphWriteOperation, conn: Any) -> dict[str, str]:
        self.effects.append(operation.operation_id)
        return {'operation_id': operation.operation_id}


def operation(tenant: str, op_id: str, *, entity: str = 'same') -> GraphWriteOperation:
    return GraphWriteOperation(
        tenant_id=tenant,
        topic_id='verifier-topic',
        entity_id=entity,
        operation_type='upsert_relation',
        payload={'op': op_id},
        metadata={'source': 'verifier-native-pg-race'},
        operation_id=op_id,
        created_at=datetime(2026, 9, 11, tzinfo=UTC),
    )


async def provision(identity_dsn: str, tenant: str) -> None:
    conn = await asyncpg.connect(identity_dsn)
    try:
        await conn.execute(
            """
            INSERT INTO rag_tenants (id, display_name, config, is_active)
            VALUES ($1, $2, '{}'::jsonb, true)
            ON CONFLICT (id) DO NOTHING
            """,
            tenant,
            f'Verifier Queue Tenant {tenant}',
        )
    finally:
        await conn.close()


async def cleanup(identity_dsn: str, tenant: str) -> None:
    conn = await asyncpg.connect(identity_dsn)
    try:
        await conn.execute('DELETE FROM rag_tenants WHERE id = $1', tenant)
    finally:
        await conn.close()


async def fetch_rows(runtime_pool: Any, tenant: str) -> list[dict[str, Any]]:
    async with runtime_pool.acquire() as conn:
        await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant)
        rows = await conn.fetch(
            """
            SELECT operation_id, sequence_id, status, owner_id, attempts, result
            FROM graph_write_queue
            WHERE tenant_id = $1
            ORDER BY sequence_id
            """,
            tenant,
        )
    return [dict(row) for row in rows]


async def main() -> int:
    env = load_launcher_env()
    runtime_dsn = env['DATABASE_URL']
    identity_dsn = env['AUTH_DATABASE_URL']
    tenant = 'verifier-queue-' + datetime.now(UTC).strftime('%Y%m%d%H%M%S') + '-' + secrets.token_hex(3)
    result: dict[str, Any] = {
        'tenant_id': tenant,
        'runtime_dsn_label': dsn_label(runtime_dsn),
        'identity_dsn_label': dsn_label(identity_dsn),
        'status': 'started',
    }
    runtime_pool = None
    try:
        await provision(identity_dsn, tenant)
        runtime_pool = await asyncpg.create_pool(runtime_dsn, min_size=1, max_size=4)
        insert_seen = asyncio.Event()
        release_commit = asyncio.Event()
        held_pool = OneHeldPool(runtime_pool, insert_seen, release_commit)
        held_queue = PostgresGraphWriteQueue(held_pool, lease_seconds=5, poll_interval_seconds=0.01)
        normal_queue = PostgresGraphWriteQueue(runtime_pool, lease_seconds=5, poll_interval_seconds=0.01)

        task_a = asyncio.create_task(held_queue.enqueue(operation(tenant, 'a-lower-held')))
        await asyncio.wait_for(insert_seen.wait(), timeout=5)

        entry_b = await asyncio.wait_for(normal_queue.enqueue(operation(tenant, 'b-higher-commits-first')), timeout=5)
        claim_b = await asyncio.wait_for(normal_queue.claim(tenant, owner_id='verifier-worker-b'), timeout=5)
        if claim_b is None:
            raise AssertionError('expected claim while lower sequence insert remained uncommitted')
        handler = CountingHandler()
        apply_b = await asyncio.wait_for(normal_queue.apply(claim_b, handler), timeout=5)

        release_commit.set()
        entry_a = await asyncio.wait_for(task_a, timeout=5)
        claim_a = await asyncio.wait_for(normal_queue.claim(tenant, owner_id='verifier-worker-a'), timeout=5)
        if claim_a is None:
            raise AssertionError('expected lower sequence claim after commit')
        apply_a = await asyncio.wait_for(normal_queue.apply(claim_a, handler), timeout=5)
        rows = await fetch_rows(runtime_pool, tenant)
        result.update(
            status='reproduced_bad_order' if handler.effects == ['b-higher-commits-first', 'a-lower-held'] else 'not_reproduced',
            sequence_order=[entry_a.operation_id, entry_b.operation_id],
            sequence_ids={entry_a.operation_id: entry_a.sequence_id, entry_b.operation_id: entry_b.sequence_id},
            first_claim=claim_b.operation_id,
            second_claim=claim_a.operation_id,
            effects=handler.effects,
            apply_reasons=[apply_b.reason, apply_a.reason],
            rows=rows,
        )
    except Exception as exc:
        result.update(status='error', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        if runtime_pool is not None:
            await runtime_pool.close()
        try:
            await cleanup(identity_dsn, tenant)
            result['cleanup'] = 'deleted_own_synthetic_tenant'
        except Exception as exc:  # cleanup failure should be reported but not hide repro
            result['cleanup'] = f'failed:{type(exc).__name__}'
        OUT.write_text(json.dumps(result, indent=2, sort_keys=True, default=str) + '\n')
        print(json.dumps({k: result.get(k) for k in ('status', 'first_claim', 'second_claim', 'effects', 'cleanup')}, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(asyncio.run(main()))

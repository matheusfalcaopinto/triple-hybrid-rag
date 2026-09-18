#!/usr/bin/env python3
from __future__ import annotations

import ast
import asyncio
import hashlib
import json
import secrets
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlunsplit

import asyncpg

from triple_hybrid_rag.graph import durable_queue as dq
from triple_hybrid_rag.graph.durable_queue import PostgresGraphWriteQueue
from triple_hybrid_rag.graph.write_queue import GraphWriteOperation, GraphWriteQueueError

BOOTSTRAP = Path('/mnt/nvme1tb/.thr-completion-resume-20260911/scripts/bootstrap_isolated_pg.py')
TARGET_DB = 'thr_completion_graph_queue_draft'
OUT = Path('.sisyphus/evidence/verification-resume-20260911/durable-queue-concurrency/native_pg_queue_race_and_lock_candidate_result.json')
DURABLE_QUEUE_SOURCE = Path('src/triple_hybrid_rag/graph/durable_queue.py')


def load_pg_env() -> dict[str, Any]:
    names = {
        'HOST', 'PORT', 'RUNTIME_ROLE', 'RUNTIME_PASSWORD', 'IDENTITY_ROLE', 'IDENTITY_PASSWORD'
    }
    values: dict[str, Any] = {}
    tree = ast.parse(BOOTSTRAP.read_text(encoding='utf-8'), filename=str(BOOTSTRAP))
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name) and target.id in names:
            values[target.id] = ast.literal_eval(node.value)
    missing = names - values.keys()
    if missing:
        raise RuntimeError(f'missing bootstrap constants: {sorted(missing)}')
    return values


def make_dsn(values: dict[str, Any], role: str, password_key: str, database: str) -> str:
    host = values['HOST']
    port = values['PORT']
    user = values[role]
    password = values[password_key]
    return urlunsplit(('postgresql', f'{quote(user)}:{quote(password)}@{host}:{port}', '/' + database, '', ''))


def dsn_label(dsn: str) -> str:
    return hashlib.sha256(dsn.encode()).hexdigest()[:16]


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


class LockedEnqueueQueue(PostgresGraphWriteQueue):
    async def enqueue(self, operation: GraphWriteOperation) -> Any:
        self._ensure_enabled()
        dq._validate_operation(operation)
        payload_json = dq._canonical_json(operation.payload, field_name='payload')
        metadata_json = dq._canonical_json(operation.metadata, field_name='metadata')
        payload_hash = dq.operation_payload_hash(operation)
        async with self._tenant_pool(operation.tenant_id).acquire() as conn:
            await conn.execute(
                'SELECT pg_advisory_xact_lock($1::bigint)',
                dq._advisory_lock_key(operation.tenant_id, operation.topic_id, operation.entity_id),
            )
            existing = await conn.fetchrow(
                '''
                SELECT * FROM graph_write_queue
                WHERE tenant_id = $1 AND operation_id = $2
                ''',
                operation.tenant_id,
                operation.operation_id,
            )
            if existing is not None:
                if dq._row_value(existing, 'payload_hash') != payload_hash:
                    raise GraphWriteQueueError('graph write operation_id payload conflict')
                return dq._entry_from_row(existing)
            row = await conn.fetchrow(
                '''
                INSERT INTO graph_write_queue (
                    tenant_id, operation_id, topic_id, entity_id, scope_key,
                    operation_type, payload, metadata, payload_hash, status,
                    attempts, created_at, updated_at
                ) VALUES (
                    $1, $2, $3, $4, $5, $6, $7::jsonb, $8::jsonb, $9,
                    'pending', 0, COALESCE($10::timestamptz, now()), now()
                )
                ON CONFLICT (tenant_id, operation_id) DO NOTHING
                RETURNING *
                ''',
                operation.tenant_id,
                operation.operation_id,
                operation.topic_id,
                operation.entity_id,
                dq._scope_key(operation),
                operation.operation_type,
                payload_json,
                metadata_json,
                payload_hash,
                dq._aware_utc(operation.created_at),
            )
            if row is not None:
                return dq._entry_from_row(row)
            raced = await conn.fetchrow(
                '''
                SELECT * FROM graph_write_queue
                WHERE tenant_id = $1 AND operation_id = $2
                ''',
                operation.tenant_id,
                operation.operation_id,
            )
            if raced is None:
                raise GraphWriteQueueError('graph write operation was not persisted')
            if dq._row_value(raced, 'payload_hash') != payload_hash:
                raise GraphWriteQueueError('graph write operation_id payload conflict')
            return dq._entry_from_row(raced)


def operation(tenant: str, op_id: str, *, entity: str = 'same', payload_extra: dict[str, Any] | None = None) -> GraphWriteOperation:
    payload = {'op': op_id}
    if payload_extra:
        payload.update(payload_extra)
    return GraphWriteOperation(
        tenant_id=tenant,
        topic_id='verifier-topic',
        entity_id=entity,
        operation_type='upsert_relation',
        payload=payload,
        metadata={'source': 'verifier-native-pg-race'},
        operation_id=op_id,
        created_at=datetime(2026, 9, 11, tzinfo=UTC),
    )


async def provision(identity_dsn: str, tenant: str) -> None:
    conn = await asyncpg.connect(identity_dsn)
    try:
        await conn.execute(
            '''
            INSERT INTO rag_tenants (id, display_name, config, is_active)
            VALUES ($1, $2, '{}'::jsonb, true)
            ON CONFLICT (id) DO NOTHING
            ''',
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
        async with conn.transaction():
            await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant)
            rows = await conn.fetch(
            '''
            SELECT operation_id, sequence_id, status, owner_id, attempts, result
            FROM graph_write_queue
            WHERE tenant_id = $1
            ORDER BY sequence_id
            ''',
                tenant,
            )
    return [dict(row) for row in rows]


async def reset_rows(runtime_pool: Any, tenant: str) -> None:
    async with runtime_pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant)
            await conn.execute('DELETE FROM graph_write_queue WHERE tenant_id = $1', tenant)


async def run_current_unlocked(runtime_pool: Any, tenant: str) -> dict[str, Any]:
    await reset_rows(runtime_pool, tenant)
    insert_seen = asyncio.Event()
    release_commit = asyncio.Event()
    held_queue = PostgresGraphWriteQueue(OneHeldPool(runtime_pool, insert_seen, release_commit), lease_seconds=5, poll_interval_seconds=0.01)
    normal_queue = PostgresGraphWriteQueue(runtime_pool, lease_seconds=5, poll_interval_seconds=0.01)
    task_a = asyncio.create_task(held_queue.enqueue(operation(tenant, 'current-a-lower-held')))
    await asyncio.wait_for(insert_seen.wait(), timeout=5)
    b_completed_before_release = False
    entry_b = await asyncio.wait_for(normal_queue.enqueue(operation(tenant, 'current-b-higher-commits-first')), timeout=5)
    b_completed_before_release = True
    claim_b = await asyncio.wait_for(normal_queue.claim(tenant, owner_id='verifier-current-b'), timeout=5)
    if claim_b is None:
        raise AssertionError('expected higher sequence claim while lower sequence insert remained uncommitted')
    handler = CountingHandler()
    apply_b = await asyncio.wait_for(normal_queue.apply(claim_b, handler), timeout=5)
    release_commit.set()
    entry_a = await asyncio.wait_for(task_a, timeout=5)
    claim_a = await asyncio.wait_for(normal_queue.claim(tenant, owner_id='verifier-current-a'), timeout=5)
    if claim_a is None:
        raise AssertionError('expected lower sequence claim after commit')
    apply_a = await asyncio.wait_for(normal_queue.apply(claim_a, handler), timeout=5)
    rows = await fetch_rows(runtime_pool, tenant)
    return {
        'status': 'reproduced_bad_order' if handler.effects == ['current-b-higher-commits-first', 'current-a-lower-held'] else 'not_reproduced',
        'b_completed_before_a_commit': b_completed_before_release,
        'sequence_ids': {row['operation_id']: row['sequence_id'] for row in rows if row['operation_id'] in {entry_a.operation_id, entry_b.operation_id}},
        'claims': [claim_b.operation_id, claim_a.operation_id],
        'effects': handler.effects,
        'apply_reasons': [apply_b.reason, apply_a.reason],
        'rows': rows,
    }


async def run_locked_candidate(runtime_dsn: str, tenant: str) -> dict[str, Any]:
    runtime_pool = await asyncpg.create_pool(runtime_dsn, min_size=1, max_size=6)
    try:
        await reset_rows(runtime_pool, tenant)
        insert_seen = asyncio.Event()
        release_commit = asyncio.Event()
        held_queue = LockedEnqueueQueue(OneHeldPool(runtime_pool, insert_seen, release_commit), lease_seconds=5, poll_interval_seconds=0.01)
        normal_queue = LockedEnqueueQueue(runtime_pool, lease_seconds=5, poll_interval_seconds=0.01)
        task_a = asyncio.create_task(held_queue.enqueue(operation(tenant, 'locked-a-lower-held')))
        await asyncio.wait_for(insert_seen.wait(), timeout=5)
        task_b = asyncio.create_task(normal_queue.enqueue(operation(tenant, 'locked-b-waits-for-a', entity='same')))
        await asyncio.sleep(0.25)
        b_done_while_a_held = task_b.done()
        entry_c = await asyncio.wait_for(normal_queue.enqueue(operation(tenant, 'locked-c-unrelated-progress', entity='other')), timeout=5)
        c_done_while_a_held = True
        release_commit.set()
        entry_a = await asyncio.wait_for(task_a, timeout=5)
        entry_b = await asyncio.wait_for(task_b, timeout=5)
        handler = CountingHandler()
        claim_a = await asyncio.wait_for(normal_queue.claim(tenant, owner_id='verifier-locked-a'), timeout=5)
        if claim_a is None:
            raise AssertionError('expected first locked claim')
        apply_a = await asyncio.wait_for(normal_queue.apply(claim_a, handler), timeout=5)
        claim_b_before_c = await asyncio.wait_for(normal_queue.claim(tenant, owner_id='verifier-locked-b', operation_id='locked-b-waits-for-a'), timeout=5)
        if claim_b_before_c is None:
            raise AssertionError('expected same-scope B claim after A completed')
        apply_b = await asyncio.wait_for(normal_queue.apply(claim_b_before_c, handler), timeout=5)
        rows_after_fifo = await fetch_rows(runtime_pool, tenant)
        return {
            'status': 'candidate_blocks_same_scope_and_preserves_fifo'
            if (not b_done_while_a_held and c_done_while_a_held and handler.effects[:2] == ['locked-a-lower-held', 'locked-b-waits-for-a'])
            else 'candidate_unexpected',
            'b_done_while_a_held': b_done_while_a_held,
            'c_done_while_a_held': c_done_while_a_held,
            'sequence_ids': {row['operation_id']: row['sequence_id'] for row in rows_after_fifo if row['operation_id'] in {entry_a.operation_id, entry_b.operation_id, entry_c.operation_id}},
            'claims': [claim_a.operation_id, claim_b_before_c.operation_id],
            'effects': handler.effects,
            'apply_reasons': [apply_a.reason, apply_b.reason],
            'rows': rows_after_fifo,
        }
    finally:
        await runtime_pool.close()


async def run_maxpool1_and_retry(runtime_dsn: str, tenant: str) -> dict[str, Any]:
    runtime_pool = await asyncpg.create_pool(runtime_dsn, min_size=1, max_size=1)
    try:
        await reset_rows(runtime_pool, tenant)
        queue = LockedEnqueueQueue(runtime_pool, lease_seconds=5, poll_interval_seconds=0.01)
        first = await asyncio.wait_for(queue.enqueue(operation(tenant, 'retry-same-id', entity='retry')), timeout=5)
        replay = await asyncio.wait_for(queue.enqueue(operation(tenant, 'retry-same-id', entity='retry')), timeout=5)
        conflict = None
        try:
            await asyncio.wait_for(queue.enqueue(operation(tenant, 'retry-same-id', entity='retry', payload_extra={'changed': True})), timeout=5)
        except Exception as exc:  # expected conflict path
            conflict = type(exc).__name__ + ': ' + str(exc)
        x = await asyncio.wait_for(queue.enqueue(operation(tenant, 'maxpool1-x', entity='maxpool')), timeout=5)
        y = await asyncio.wait_for(queue.enqueue(operation(tenant, 'maxpool1-y', entity='maxpool')), timeout=5)
        handler = CountingHandler()
        claim_x = await asyncio.wait_for(queue.claim(tenant, owner_id='verifier-maxpool1-x', operation_id='maxpool1-x'), timeout=5)
        if claim_x is None:
            raise AssertionError('expected maxpool1 x claim')
        await asyncio.wait_for(queue.apply(claim_x, handler), timeout=5)
        claim_y = await asyncio.wait_for(queue.claim(tenant, owner_id='verifier-maxpool1-y', operation_id='maxpool1-y'), timeout=5)
        if claim_y is None:
            raise AssertionError('expected maxpool1 y claim')
        await asyncio.wait_for(queue.apply(claim_y, handler), timeout=5)
        rows = await fetch_rows(runtime_pool, tenant)
        return {
            'status': 'candidate_retry_and_maxpool1_pass'
            if first.created_at == replay.created_at and first.operation.operation_id == replay.operation.operation_id and conflict and handler.effects == ['maxpool1-x', 'maxpool1-y']
            else 'candidate_retry_or_maxpool1_unexpected',
            'same_id_sequence_replayed': first.created_at == replay.created_at and first.operation.operation_id == replay.operation.operation_id,
            'conflict_error': conflict,
            'maxpool1_sequence_ids': {row['operation_id']: row['sequence_id'] for row in rows if row['operation_id'] in {x.operation_id, y.operation_id}},
            'maxpool1_effects': handler.effects,
            'rows': rows,
        }
    finally:
        await runtime_pool.close()


async def main() -> int:
    env = load_pg_env()
    runtime_dsn = make_dsn(env, 'RUNTIME_ROLE', 'RUNTIME_PASSWORD', TARGET_DB)
    identity_dsn = make_dsn(env, 'IDENTITY_ROLE', 'IDENTITY_PASSWORD', TARGET_DB)
    tenant = 'verifier-queue-' + datetime.now(UTC).strftime('%Y%m%d%H%M%S') + '-' + secrets.token_hex(3)
    result: dict[str, Any] = {
        'created_at_utc': datetime.now(UTC).replace(microsecond=0).isoformat().replace('+00:00', 'Z'),
        'database': TARGET_DB,
        'tenant_id': tenant,
        'runtime_dsn_label': dsn_label(runtime_dsn),
        'identity_dsn_label': dsn_label(identity_dsn),
        'durable_queue_source_sha256': file_sha(DURABLE_QUEUE_SOURCE),
        'status': 'started',
    }
    runtime_pool = None
    try:
        await provision(identity_dsn, tenant)
        runtime_pool = await asyncpg.create_pool(runtime_dsn, min_size=1, max_size=6)
        result['schema_ready'] = bool(await runtime_pool.fetchval("SELECT to_regclass('public.graph_write_queue') IS NOT NULL"))
        result['current_unlocked'] = await run_current_unlocked(runtime_pool, tenant)
        result['locked_candidate'] = await run_locked_candidate(runtime_dsn, tenant)
        result['candidate_retry_maxpool1'] = await run_maxpool1_and_retry(runtime_dsn, tenant)
        result['status'] = 'pass' if (
            result['current_unlocked']['status'] == 'reproduced_bad_order'
            and result['locked_candidate']['status'] == 'candidate_blocks_same_scope_and_preserves_fifo'
            and result['candidate_retry_maxpool1']['status'] == 'candidate_retry_and_maxpool1_pass'
        ) else 'unexpected'
    except Exception as exc:
        result.update(status='error', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        if runtime_pool is not None:
            await runtime_pool.close()
        try:
            await cleanup(identity_dsn, tenant)
            result['cleanup'] = 'deleted_own_synthetic_tenant'
        except Exception as exc:
            result['cleanup'] = f'failed:{type(exc).__name__}'
        OUT.write_text(json.dumps(result, indent=2, sort_keys=True, default=str) + '\n', encoding='utf-8')
        print(json.dumps({
            'status': result.get('status'),
            'current_unlocked': (result.get('current_unlocked') or {}).get('status'),
            'locked_candidate': (result.get('locked_candidate') or {}).get('status'),
            'candidate_retry_maxpool1': (result.get('candidate_retry_maxpool1') or {}).get('status'),
            'cleanup': result.get('cleanup'),
        }, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(asyncio.run(main()))

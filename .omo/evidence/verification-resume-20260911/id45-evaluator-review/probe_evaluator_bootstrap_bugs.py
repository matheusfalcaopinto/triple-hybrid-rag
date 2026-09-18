#!/usr/bin/env python3
from __future__ import annotations

import ast
import asyncio
import hashlib
import json
import sys
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlunsplit
from uuid import uuid4

import asyncpg

CANDIDATE = Path('/mnt/nvme1tb/.thr-completion-resume-20260911/id45-next-wave/draft/evaluation/candidate/src')
BOOTSTRAP = Path('/mnt/nvme1tb/.thr-completion-resume-20260911/scripts/bootstrap_isolated_pg.py')
DB = 'thr_completion_graph_queue_draft'
OUT = Path('.sisyphus/evidence/verification-resume-20260911/id45-evaluator-review/probe_evaluator_bootstrap_bugs_result.json')

sys.path.insert(0, str(CANDIDATE))

from triple_hybrid_rag.config import RAGConfig  # noqa: E402
from triple_hybrid_rag.evaluation.graph_write_runtime import (  # noqa: E402
    CAPABILITY_ID,
    GraphWriteRuntimeEvalContext,
    _ensure_runtime_overrides_current,
    ensure_graph_write_evaluation_bootstrap_allowed,
)


def load_pg_env() -> dict[str, Any]:
    names = {'HOST','PORT','RUNTIME_ROLE','RUNTIME_PASSWORD','IDENTITY_ROLE','IDENTITY_PASSWORD'}
    values = {}
    for node in ast.parse(BOOTSTRAP.read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in names:
            values[node.targets[0].id] = ast.literal_eval(node.value)
    return values


def dsn(values: dict[str, Any], user_key: str, pw_key: str) -> str:
    return urlunsplit(('postgresql', f'{quote(values[user_key])}:{quote(values[pw_key])}@{values["HOST"]}:{values["PORT"]}', '/' + DB, '', ''))


async def provision(identity_dsn: str, runtime_dsn: str) -> tuple[str, str, str]:
    suffix = uuid4().hex[:12]
    tenant_a = f'verifier-eval-a-{suffix}'
    tenant_b = f'verifier-eval-b-{suffix}'
    entity_id = str(uuid4())
    doc_id = str(uuid4())
    idconn = await asyncpg.connect(identity_dsn)
    try:
        await idconn.executemany(
            "INSERT INTO rag_tenants (id, display_name, config, is_active) VALUES ($1, $2, '{}'::jsonb, true)",
            [(tenant_a, 'Verifier Eval A'), (tenant_b, 'Verifier Eval B')],
        )
    finally:
        await idconn.close()
    rconn = await asyncpg.connect(runtime_dsn)
    try:
        async with rconn.transaction():
            await rconn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_a)
            await rconn.execute(
                "INSERT INTO rag_documents (id, tenant_id, hash_sha256, file_name, collection, ingestion_status, metadata) VALUES ($1::uuid, $2, $3, $4, 'general', 'completed', '{}'::jsonb)",
                doc_id,
                tenant_a,
                'a' * 64,
                'verifier.md',
            )
            await rconn.execute(
                "INSERT INTO rag_entities (id, tenant_id, document_id, entity_type, name, canonical_name, metadata) VALUES ($1::uuid, $2, $3::uuid, 'concept', 'initial', 'initial', '{}'::jsonb)",
                entity_id,
                tenant_a,
                doc_id,
            )
    finally:
        await rconn.close()
    return tenant_a, tenant_b, entity_id


async def cleanup(identity_dsn: str, *tenants: str) -> dict[str, int]:
    conn = await asyncpg.connect(identity_dsn)
    try:
        for tenant in tenants:
            await conn.execute('DELETE FROM rag_tenants WHERE id=$1', tenant)
        counts = {}
        for tenant in tenants:
            counts[tenant] = await conn.fetchval('SELECT count(*) FROM rag_tenants WHERE id=$1', tenant)
        return counts
    finally:
        await conn.close()


async def main() -> None:
    values = load_pg_env()
    runtime = dsn(values, 'RUNTIME_ROLE', 'RUNTIME_PASSWORD')
    identity = dsn(values, 'IDENTITY_ROLE', 'IDENTITY_PASSWORD')
    result: dict[str, Any] = {
        'candidate_graph_write_runtime_sha256': hashlib.sha256((CANDIDATE/'triple_hybrid_rag/evaluation/graph_write_runtime.py').read_bytes()).hexdigest(),
        'database': DB,
    }
    tenant_a = tenant_b = ''
    try:
        tenant_a, tenant_b, entity_id = await provision(identity, runtime)
        pool = await asyncpg.create_pool(runtime, min_size=1, max_size=2)
        try:
            context = GraphWriteRuntimeEvalContext(
                capability_id=CAPABILITY_ID,
                config=RAGConfig(_env_file=None, rag_graph_write_queue_enabled=True, rag_feature_rollback_enabled=False),  # type: ignore[call-arg]
                pool=pool,
                tenant_a=tenant_a,
                tenant_b=tenant_b,
                fixture_entity_id=entity_id,
                fixture_document_id=None,
                operation_prefix='verifier-eval-' + uuid4().hex[:8],
                permitted_fixture_tenants=(tenant_a, tenant_b),
                trusted_evaluation_bootstrap=True,
            )
            try:
                await ensure_graph_write_evaluation_bootstrap_allowed(context)
                result['bootstrap_valid_fixture'] = {'status': 'unexpected_pass'}
            except Exception as exc:
                result['bootstrap_valid_fixture'] = {'status': 'failed', 'error_type': type(exc).__name__, 'error': str(exc)}

            released_conn = await pool.acquire()
            await pool.release(released_conn)
            try:
                await _ensure_runtime_overrides_current(context, conn=released_conn, allowed_tenants=frozenset((tenant_a, tenant_b)))
                result['released_connection_override_check'] = {'status': 'unexpected_pass'}
            except Exception as exc:
                result['released_connection_override_check'] = {'status': 'failed', 'error_type': type(exc).__name__, 'error': str(exc).split('\n')[0]}
        finally:
            await pool.close()
    finally:
        if tenant_a or tenant_b:
            result['cleanup_counts'] = await cleanup(identity, tenant_a, tenant_b)
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True, default=str)+'\n')
    print(json.dumps({k: result.get(k) for k in ('bootstrap_valid_fixture', 'released_connection_override_check', 'cleanup_counts')}, sort_keys=True))

if __name__ == '__main__':
    asyncio.run(main())

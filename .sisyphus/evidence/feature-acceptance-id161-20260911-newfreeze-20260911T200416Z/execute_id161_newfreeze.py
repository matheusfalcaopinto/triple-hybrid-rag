from __future__ import annotations

import asyncio
import ast
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import asyncpg

REPO = Path('/mnt/nvme1tb/repos/triple-hybrid-rag')
BASE = Path('/mnt/nvme1tb/.thr-completion-resume-20260911')
EVIDENCE = Path(__file__).resolve().parent
RUNNER = EVIDENCE / 'run_id161_strategy_acceptance.py'
FIXTURE = BASE / 'fixtures/real-flow-credentials.json'
LAUNCHER = BASE / 'backend_source_20260911_entry.py'
FREEZE = BASE / 'native-loop/freeze-phase-c.json'
TENANT_A = 'resume-a-resume-51d768ac8845'
TENANT_B = 'resume-b-resume-51d768ac8845'
CAPABILITY_ID = 'pluggable_strategy_pattern'
GATE_ID = f'feature-acceptance.{CAPABILITY_ID}'
CODE_FREEZE_HASH = 'b464103926dabcbd6c801015f39b4ab5b73d5b28bfdd1a4b2b34ef3f72e818ea'
SCHEMA_FREEZE_HASH = 'abcb6f126eac002de583ad23943e272c042b6ca4ffbe15d458eab92d3afaed34'


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _eval_ast(node: ast.AST, names: dict[str, Any]) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in names:
            return names[node.id]
        raise ValueError(f'unhandled name {node.id}')
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'str' and len(node.args) == 1:
        return str(_eval_ast(node.args[0], names))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return _eval_ast(node.left, names) / _eval_ast(node.right, names)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'Path' and len(node.args) == 1:
        return Path(_eval_ast(node.args[0], names))
    raise ValueError(f'unhandled AST expression: {ast.dump(node, include_attributes=False)}')


def _launcher_env() -> tuple[dict[str, str], str, dict[str, Any]]:
    tree = ast.parse(LAUNCHER.read_text())
    names: dict[str, Any] = {}
    env: dict[str, str] = {}
    database_candidates: list[str] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
            try:
                names[name] = _eval_ast(stmt.value, names)
            except Exception:
                pass
        dict_node = None
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id == 'env'
            and isinstance(stmt.value, ast.Dict)
        ):
            dict_node = stmt.value
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            call = stmt.value
            if isinstance(call.func, ast.Attribute) and call.func.attr == 'update' and call.args and isinstance(call.args[0], ast.Dict):
                dict_node = call.args[0]
        if dict_node is not None:
            for key_node, val_node in zip(dict_node.keys, dict_node.values):
                if key_node is None:
                    continue
                key = _eval_ast(key_node, names)
                try:
                    val = _eval_ast(val_node, names)
                except Exception:
                    continue
                if isinstance(key, str) and isinstance(val, (str, int, float, bool, Path)):
                    text = str(val)
                    env[key] = text
                    if key == 'DATABASE_URL':
                        database_candidates.append(text)
    if not database_candidates and 'DATABASE_URL' in env:
        database_candidates.append(env['DATABASE_URL'])
    selected = None
    for candidate in database_candidates:
        if ':55439' in candidate and '/thr_completion' in candidate and 'agent_id152' not in candidate:
            selected = candidate
            break
    if selected is None:
        for candidate in database_candidates:
            if '/thr_completion' in candidate and 'agent_id152' not in candidate:
                selected = candidate
                break
    if selected is None:
        raise RuntimeError('launcher main DATABASE_URL not found')
    env['DATABASE_URL'] = selected
    env['RAG_STRATEGY'] = 'alpha'
    env['THR_ACCEPTANCE_DB_URL'] = selected
    # Keep acceptance publication bound to the main runtime DB even if launcher also defines agent DB.
    env.pop('THR_AGENT_DATABASE_URL', None)
    summary = {
        'launcher': str(LAUNCHER),
        'database_url_source': 'backend_source_20260911_entry.py:DATABASE_URL',
        'database_url_fingerprint': hashlib.sha256(selected.encode()).hexdigest(),
        'database_url_redacted': selected.split('@')[-1] if '@' in selected else selected.replace(selected.split(':', 1)[0], '<scheme>', 1),
        'database_url_is_main_thr_completion_55439': ':55439' in selected and '/thr_completion' in selected and 'agent_id152' not in selected,
        'rag_strategy': env['RAG_STRATEGY'],
        'thr_agent_database_url_removed_for_acceptance': True,
    }
    return env, selected, summary


def _run(name: str, cmd: list[str], env: dict[str, str], *, expect: int | None = 0) -> dict[str, Any]:
    started = datetime.now(timezone.utc).isoformat()
    proc = subprocess.run(cmd, cwd=REPO, env={**os.environ, **env}, text=True, capture_output=True, timeout=300)
    result = {
        'name': name,
        'command': cmd,
        'started_at': started,
        'completed_at': datetime.now(timezone.utc).isoformat(),
        'returncode': proc.returncode,
        'stdout_path': str(EVIDENCE / f'{name}.stdout.txt'),
        'stderr_path': str(EVIDENCE / f'{name}.stderr.txt'),
    }
    (EVIDENCE / f'{name}.stdout.txt').write_text(proc.stdout)
    (EVIDENCE / f'{name}.stderr.txt').write_text(proc.stderr)
    if expect is not None and proc.returncode != expect:
        (EVIDENCE / 'failed-command.json').write_text(json.dumps(result, indent=2, sort_keys=True))
        raise RuntimeError(f'{name} returned {proc.returncode}, expected {expect}')
    return result


def _normalize_manifest() -> dict[str, Any]:
    draft = EVIDENCE / 'manifest.draft.json'
    if not draft.exists():
        raise RuntimeError('runner did not create manifest.draft.json')
    data = json.loads(draft.read_text())
    data.pop('draft_status', None)
    data['evidence_path'] = str(EVIDENCE / 'manifest.json')
    data.setdefault('freeze', {})
    data['freeze'].update({
        'code_hash': CODE_FREEZE_HASH,
        'schema_hash': SCHEMA_FREEZE_HASH,
        'freeze_path': str(FREEZE),
        'newfreeze_at': '2026-09-11',
    })
    (EVIDENCE / 'manifest.json').write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')
    return data


def _tamper_manifest() -> Path:
    tamper_root = EVIDENCE / 'tamper-negative'
    tamper_root.mkdir()
    for item in EVIDENCE.iterdir():
        if item.name == 'tamper-negative':
            continue
        target = tamper_root / item.name
        if item.is_dir():
            if item.name == 'artifacts':
                shutil.copytree(item, target)
        elif item.name == 'manifest.json':
            shutil.copy2(item, target)
    artifact = tamper_root / 'artifacts' / 'valid_input.json'
    payload = json.loads(artifact.read_text())
    payload.setdefault('tamper_marker', 'hash-mismatch-after-newfreeze')
    artifact.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    return tamper_root


async def _db_readback(dsn: str, tenant_a_run_id: str | None) -> dict[str, Any]:
    conn = await asyncpg.connect(dsn)
    try:
        async def tenant_payload(tenant: str) -> dict[str, Any]:
            tx = conn.transaction()
            await tx.start()
            try:
                await conn.execute('SELECT set_config($1, $2, true)', 'app.tenant_id', tenant)
                gate = await conn.fetchrow(
                    """
                    SELECT tenant_id, gate_id, name, status, required_for, latest_run_id, metrics, metadata, created_at, updated_at
                    FROM rag_eval_gates
                    WHERE tenant_id = $1 AND gate_id = $2
                    """,
                    tenant,
                    GATE_ID,
                )
                runs = await conn.fetch(
                    """
                    SELECT tenant_id, run_id, suite_name, status, evidence_path, metrics, metadata, created_at
                    FROM rag_eval_runs
                    WHERE tenant_id = $1 AND suite_name = 'feature_acceptance_import'
                    ORDER BY created_at DESC
                    LIMIT 5
                    """,
                    tenant,
                )
                exact_run = None
                if tenant_a_run_id:
                    exact_run = await conn.fetchrow(
                        """
                        SELECT tenant_id, run_id, suite_name, status, evidence_path, metrics, metadata, created_at
                        FROM rag_eval_runs
                        WHERE tenant_id = $1 AND run_id = $2
                        """,
                        tenant,
                        tenant_a_run_id,
                    )
                return {
                    'gate': dict(gate) if gate else None,
                    'recent_runs': [dict(r) for r in runs],
                    'exact_tenant_a_run_visible': dict(exact_run) if exact_run else None,
                }
            finally:
                await tx.rollback()
        return {
            'gate_id': GATE_ID,
            'tenant_a': await tenant_payload(TENANT_A),
            'tenant_b': await tenant_payload(TENANT_B),
        }
    finally:
        await conn.close()


async def _loader_readback(dsn: str) -> dict[str, Any]:
    from triple_hybrid_rag.evaluation.feature_acceptance import load_feature_acceptance_payload
    from triple_hybrid_rag.config import RAGConfig

    cfg = RAGConfig(_env_file=None, database_url=dsn)
    out: dict[str, Any] = {}
    for tenant in (TENANT_A, TENANT_B):
        conn = await asyncpg.connect(dsn)
        try:
            tx = conn.transaction()
            await tx.start()
            try:
                await conn.execute('SELECT set_config($1, $2, true)', 'app.tenant_id', tenant)
                try:
                    payload = await load_feature_acceptance_payload(
                        config=cfg,
                        tenant_id=tenant,
                        capability_id=CAPABILITY_ID,
                        connection=conn,
                    )
                    out[tenant] = {
                        'status': payload.get('status'),
                        'latest_run_id': payload.get('latest_run_id'),
                        'last_run_status': (payload.get('last_run') or {}).get('status'),
                    }
                except Exception as exc:
                    out[tenant] = {'error_type': type(exc).__name__, 'error': str(exc)}
            finally:
                await tx.rollback()
        finally:
            await conn.close()
    return out


async def main() -> int:
    env, dsn, binding = _launcher_env()
    freeze_payload = json.loads(FREEZE.read_text()) if FREEZE.exists() else None
    report: dict[str, Any] = {
        'started_at': datetime.now(timezone.utc).isoformat(),
        'task': 'feature_acceptance_id161_newfreeze_publish',
        'evidence_dir': str(EVIDENCE),
        'source_freeze': {'code_hash': CODE_FREEZE_HASH, 'schema_hash': SCHEMA_FREEZE_HASH, 'freeze_file': str(FREEZE), 'freeze_file_payload': freeze_payload},
        'runtime_binding': binding,
        'files': {
            'runner_sha256': _sha256(RUNNER),
            'feature_acceptance_docs_sha256': _sha256(REPO / 'docs/FEATURE_ACCEPTANCE.md'),
            'feature_acceptance_import_sha256': _sha256(REPO / 'src/triple_hybrid_rag/evaluation/feature_acceptance_import.py'),
            'gate_binding_sha256': _sha256(REPO / 'src/triple_hybrid_rag/evaluation/gate_binding.py'),
            'schema_sha256': _sha256(REPO / 'database/schema.sql'),
        },
        'full166_not_complete': True,
        'commands': [],
    }
    (EVIDENCE / 'execution-start.json').write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + '\n')
    report['commands'].append(_run('case_runner', [
        'uv', 'run', '--no-sync', 'python', str(RUNNER),
        '--artifact-root', str(EVIDENCE),
        '--tenant-id', TENANT_A,
        '--tenant-b', TENANT_B,
        '--fixture-json', str(FIXTURE),
    ], env))
    manifest = _normalize_manifest()
    report['manifest'] = {
        'path': str(EVIDENCE / 'manifest.json'),
        'draft_path': str(EVIDENCE / 'manifest.draft.json'),
        'run_id': manifest.get('run_id'),
        'tenant_id': manifest.get('tenant_id'),
        'capability_id': manifest.get('feature', {}).get('capability_id'),
        'observed_binding': manifest.get('observed_binding'),
        'metrics': manifest.get('metrics'),
    }
    report['commands'].append(_run('validate_tenant_a', [
        'uv', 'run', '--no-sync', 'thr', 'eval',
        '--acceptance-manifest', str(EVIDENCE / 'manifest.json'),
        '--artifact-root', str(EVIDENCE),
        '--tenant', TENANT_A,
        '--json',
        '--output', str(EVIDENCE / 'import-validation.json'),
    ], env))
    report['commands'].append(_run('publish_tenant_a', [
        'uv', 'run', '--no-sync', 'thr', 'eval',
        '--acceptance-manifest', str(EVIDENCE / 'manifest.json'),
        '--artifact-root', str(EVIDENCE),
        '--tenant', TENANT_A,
        '--json',
        '--persist-acceptance',
        '--output', str(EVIDENCE / 'publish-result.json'),
    ], env))
    report['commands'].append(_run('tenant_b_negative_import', [
        'uv', 'run', '--no-sync', 'thr', 'eval',
        '--acceptance-manifest', str(EVIDENCE / 'manifest.json'),
        '--artifact-root', str(EVIDENCE),
        '--tenant', TENANT_B,
        '--json',
        '--output', str(EVIDENCE / 'tenant-b-negative-import.json'),
    ], env, expect=None))
    tamper_root = _tamper_manifest()
    report['commands'].append(_run('tamper_negative_validate', [
        'uv', 'run', '--no-sync', 'thr', 'eval',
        '--acceptance-manifest', str(tamper_root / 'manifest.json'),
        '--artifact-root', str(tamper_root),
        '--tenant', TENANT_A,
        '--json',
        '--output', str(EVIDENCE / 'tamper-negative-result.json'),
    ], env, expect=None))
    publish_result = json.loads((EVIDENCE / 'publish-result.json').read_text())
    run_id = publish_result.get('run_id') or manifest.get('run_id')
    report['publication'] = publish_result
    report['negative_results'] = {
        'tenant_b_negative_returncode': report['commands'][-2]['returncode'],
        'tamper_negative_returncode': report['commands'][-1]['returncode'],
        'tenant_b_negative_expected_failed': report['commands'][-2]['returncode'] != 0,
        'tamper_negative_expected_failed': report['commands'][-1]['returncode'] != 0,
    }
    if report['commands'][-2]['returncode'] == 0:
        raise RuntimeError('tenant B negative import unexpectedly passed')
    if report['commands'][-1]['returncode'] == 0:
        raise RuntimeError('tamper negative validation unexpectedly passed')
    report['db_readback'] = await _db_readback(dsn, run_id)
    report['loader_readback'] = await _loader_readback(dsn)
    tenant_a_gate = report['db_readback']['tenant_a']['gate'] or {}
    tenant_b = report['db_readback']['tenant_b']
    report['assertions'] = {
        'tenant_a_latest_run_id_matches_publication': tenant_a_gate.get('latest_run_id') == run_id,
        'tenant_a_gate_status_passing': tenant_a_gate.get('status') == 'passing',
        'tenant_b_does_not_see_tenant_a_gate_run': tenant_b.get('exact_tenant_a_run_visible') is None,
        'tenant_b_gate_not_tenant_a_latest': not tenant_b.get('gate') or tenant_b['gate'].get('latest_run_id') != run_id,
        'tenant_b_negative_import_failed': report['negative_results']['tenant_b_negative_expected_failed'],
        'tamper_negative_failed': report['negative_results']['tamper_negative_expected_failed'],
        'binding_uses_main_database_url': binding['database_url_is_main_thr_completion_55439'],
        'rag_strategy_alpha': binding['rag_strategy'] == 'alpha',
    }
    failed = [k for k, v in report['assertions'].items() if not v]
    report['completed_at'] = datetime.now(timezone.utc).isoformat()
    report['status'] = 'pass' if not failed else 'fail'
    report['failed_assertions'] = failed
    (EVIDENCE / 'execution-report.json').write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + '\n')
    print(json.dumps({
        'status': report['status'],
        'evidence_dir': str(EVIDENCE),
        'run_id': run_id,
        'tenant_a_gate_status': tenant_a_gate.get('status'),
        'tenant_a_latest_run_id': tenant_a_gate.get('latest_run_id'),
        'tenant_b_negative_returncode': report['negative_results']['tenant_b_negative_returncode'],
        'tamper_negative_returncode': report['negative_results']['tamper_negative_returncode'],
        'failed_assertions': failed,
    }, indent=2, sort_keys=True))
    return 0 if not failed else 2


if __name__ == '__main__':
    raise SystemExit(asyncio.run(main()))

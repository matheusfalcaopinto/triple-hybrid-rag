#!/usr/bin/env python3
"""Prepared ID161 acceptance executor. Run only after explicit root NEWFREEZE."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

ENTRY = Path('/mnt/nvme1tb/.thr-completion-resume-20260911/backend_source_20260911_entry.py')
FIXTURE = Path('/mnt/nvme1tb/.thr-completion-resume-20260911/fixtures/real-flow-credentials.json')
TENANT_A = 'resume-a-resume-51d768ac8845'
TENANT_B = 'resume-b-resume-51d768ac8845'
UV_CACHE_DIR = '/mnt/nvme1tb/.thr-completion-tmp-20260907/uv-cache'


def load_agent_dsn() -> str:
    tree = ast.parse(ENTRY.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict):
            for k, v in zip(node.value.keys, node.value.values):
                try:
                    key = ast.literal_eval(k)
                except Exception:
                    continue
                if key == 'THR_AGENT_DATABASE_URL':
                    return ast.literal_eval(v)
    raise RuntimeError('THR_AGENT_DATABASE_URL not found')


def run(cmd: list[str], *, env: dict[str, str], stdout: Path, stderr: Path) -> int:
    with stdout.open('w', encoding='utf-8') as out, stderr.open('w', encoding='utf-8') as err:
        proc = subprocess.run(cmd, cwd=Path.cwd(), env=env, text=True, stdout=out, stderr=err)
    return proc.returncode


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    run_dir = Path(__file__).resolve().parent
    env = os.environ.copy()
    dsn = load_agent_dsn()
    env.update({
        'RAG_STRATEGY': 'alpha',
        'DATABASE_URL': dsn,
        'THR_ACCEPTANCE_DB_URL': dsn,
        'UV_CACHE_DIR': UV_CACHE_DIR,
    })
    runner = run_dir / 'run_id161_strategy_acceptance.py'
    commands = {
        'runner': [
            'uv', 'run', '--no-sync', 'python', str(runner),
            '--artifact-root', str(run_dir),
            '--tenant-id', TENANT_A,
            '--tenant-b', TENANT_B,
            '--fixture-json', str(FIXTURE),
        ],
        'validate': [
            'uv', 'run', '--no-sync', 'thr', 'eval',
            '--acceptance-manifest', str(run_dir / 'manifest.json'),
            '--artifact-root', str(run_dir),
            '--tenant', TENANT_A,
            '--json',
            '--output', str(run_dir / 'import-validation.json'),
        ],
        'publish': [
            'uv', 'run', '--no-sync', 'thr', 'eval',
            '--acceptance-manifest', str(run_dir / 'manifest.json'),
            '--artifact-root', str(run_dir),
            '--tenant', TENANT_A,
            '--persist-acceptance',
            '--json',
            '--output', str(run_dir / 'publish-result.json'),
        ],
    }
    results: dict[str, object] = {'status': 'started_after_newfreeze', 'commands': {}}
    rc = run(commands['runner'], env=env, stdout=run_dir / 'runner.stdout', stderr=run_dir / 'runner.stderr')
    results['commands']['runner'] = {'returncode': rc}
    if rc != 0:
        (run_dir / 'execution-summary.json').write_text(json.dumps(results, indent=2) + '\n')
        return rc
    draft = run_dir / 'manifest.draft.json'
    manifest = run_dir / 'manifest.json'
    if draft.exists():
        data = json.loads(draft.read_text(encoding='utf-8'))
        data.pop('draft_status', None)
        data['evidence_path'] = str(manifest)
        manifest.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    rc = run(commands['validate'], env=env, stdout=run_dir / 'validate.stdout', stderr=run_dir / 'validate.stderr')
    results['commands']['validate'] = {'returncode': rc}
    if rc != 0:
        (run_dir / 'execution-summary.json').write_text(json.dumps(results, indent=2) + '\n')
        return rc
    rc = run(commands['publish'], env=env, stdout=run_dir / 'publish.stdout', stderr=run_dir / 'publish.stderr')
    results['commands']['publish'] = {'returncode': rc}
    if rc != 0:
        (run_dir / 'execution-summary.json').write_text(json.dumps(results, indent=2) + '\n')
        return rc
    tamper_root = run_dir / 'tamper-negative'
    if tamper_root.exists():
        shutil.rmtree(tamper_root)
    shutil.copytree(run_dir, tamper_root, ignore=shutil.ignore_patterns('tamper-negative'))
    tampered = tamper_root / 'artifacts' / 'valid_input.json'
    payload = json.loads(tampered.read_text(encoding='utf-8'))
    payload['checks'][0]['observed'] = {'tampered': True}
    tampered.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    rc = run([
        'uv', 'run', '--no-sync', 'thr', 'eval',
        '--acceptance-manifest', str(tamper_root / 'manifest.json'),
        '--artifact-root', str(tamper_root),
        '--tenant', TENANT_A,
        '--json',
        '--output', str(tamper_root / 'tamper-validation.json'),
    ], env=env, stdout=tamper_root / 'tamper.stdout', stderr=tamper_root / 'tamper.stderr')
    results['commands']['tamper_negative'] = {'returncode': rc, 'expected_nonzero': True}
    results['artifacts'] = {
        'manifest_sha256': sha(manifest),
        'validation_sha256': sha(run_dir / 'import-validation.json'),
        'publish_sha256': sha(run_dir / 'publish-result.json'),
    }
    results['passed'] = all(v.get('returncode') == 0 for k, v in results['commands'].items() if k != 'tamper_negative') and rc != 0
    (run_dir / 'execution-summary.json').write_text(json.dumps(results, indent=2, sort_keys=True) + '\n')
    return 0 if results['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())

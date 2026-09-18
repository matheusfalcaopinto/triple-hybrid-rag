#!/usr/bin/env python3
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse, urlunparse

REPO = Path('/mnt/nvme1tb/repos/triple-hybrid-rag')
BASE = Path('/mnt/nvme1tb/.thr-completion-resume-20260911')
EVIDENCE = REPO / '.sisyphus/evidence/verification-resume-20260911/final-phase-b'
LAUNCHER = BASE / 'backend_source_20260911_entry.py'
FREEZE = BASE / 'freeze-phase-c2.json'
CREDENTIALS = BASE / 'fixtures/real-flow-credentials.json'
RUNNER = EVIDENCE / 'run_final_phase_b_verification.sh'
TOP_LOG = EVIDENCE / 'phase-c-runner-top-redacted.log'
SUMMARY = EVIDENCE / 'phase-c-runner-summary.json'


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
    raise RuntimeError('DATABASE_URL/AUTH_DATABASE_URL not found in launcher env assignment')


def redact_dsn(value: str) -> str:
    try:
        parsed = urlparse(value)
    except Exception:
        return '<unparseable-dsn>'
    if parsed.password is None:
        return value
    username = parsed.username or ''
    host = parsed.hostname or ''
    if parsed.port is not None:
        host = f'{host}:{parsed.port}'
    return urlunparse((parsed.scheme, f'{username}:<redacted>@{host}', parsed.path, '', '', ''))


def redact_text(text: str, secrets: list[str]) -> str:
    redacted = text
    for secret in secrets:
        if secret:
            redacted = redacted.replace(secret, '<redacted-secret>')
    redacted = re.sub(r'postgresql://[^\s\'\"]+', 'postgresql://<redacted-dsn>', redacted)
    return redacted


def main() -> int:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    freeze = json.loads(FREEZE.read_text(encoding='utf-8'))
    launcher_env = load_launcher_env()
    credentials = json.loads(CREDENTIALS.read_text(encoding='utf-8'))
    for key in ('email', 'password', 'tenant_a', 'tenant_b', 'user_id'):
        if not credentials.get(key):
            raise RuntimeError(f'missing credential key {key}')
    env = dict(os.environ)
    env.update(
        THR_WHEEL_TEST_DATABASE_URL=launcher_env['DATABASE_URL'],
        THR_WHEEL_TEST_IDENTITY_DATABASE_URL=launcher_env['AUTH_DATABASE_URL'],
        THR_WHEEL_TEST_CREDENTIALS_PATH=str(CREDENTIALS),
        THR_WHEEL_TEST_TENANT_A_DOCUMENT_BEACON='a.md',
        THR_WHEEL_TEST_TENANT_B_DOCUMENT_BEACON='b.md',
        EXPECTED_CODE_REVISION=freeze['code_revision'],
        EXPECTED_SCHEMA_REVISION=freeze['schema_revision'],
        RUN_FRONTEND_CHECKS=env.get('RUN_FRONTEND_CHECKS', '0'),
        RUN_FRONTEND_BUILD=env.get('RUN_FRONTEND_BUILD', '0'),
    )
    secrets = [launcher_env['DATABASE_URL'], launcher_env['AUTH_DATABASE_URL'], credentials.get('password', '')]
    start = datetime.now(timezone.utc)
    proc = subprocess.run([str(RUNNER)], cwd=REPO, env=env, text=True, capture_output=True)
    end = datetime.now(timezone.utc)
    TOP_LOG.write_text(redact_text('STDOUT:\n' + proc.stdout + '\nSTDERR:\n' + proc.stderr, secrets), encoding='utf-8')
    SUMMARY.write_text(json.dumps({
        'started_at': start.isoformat(),
        'finished_at': end.isoformat(),
        'returncode': proc.returncode,
        'launcher': str(LAUNCHER),
        'freeze': str(FREEZE),
        'code_revision': freeze['code_revision'],
        'schema_revision': freeze['schema_revision'],
        'database_url_redacted': redact_dsn(launcher_env['DATABASE_URL']),
        'identity_database_url_redacted': redact_dsn(launcher_env['AUTH_DATABASE_URL']),
        'credential_fixture': str(CREDENTIALS),
        'tenant_a': credentials['tenant_a'],
        'tenant_b': credentials['tenant_b'],
        'tenant_a_beacon': 'a.md',
        'tenant_b_beacon': 'b.md',
        'top_log': str(TOP_LOG),
    }, indent=2, sort_keys=True), encoding='utf-8')
    print(json.dumps({'returncode': proc.returncode, 'top_log': str(TOP_LOG), 'summary': str(SUMMARY)}, sort_keys=True))
    return proc.returncode


if __name__ == '__main__':
    raise SystemExit(main())

#!/usr/bin/env bash
set -euo pipefail

# Package-resume verifier stage. Run only after root announces the next freeze.
# It intentionally does not rerun all-safe/dashboard by default. It records those
# as C2 broad evidence and then verifies current-freeze package/live behavior.

REPO=/mnt/nvme1tb/repos/triple-hybrid-rag
EVIDENCE="$REPO/.sisyphus/evidence/verification-resume-20260911/final-phase-b/package-resume"
UV_CACHE_DIR="${UV_CACHE_DIR:-/mnt/nvme1tb/.thr-completion-tmp-20260907/uv-cache}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
RUN_DIR="$EVIDENCE/run-$TS"
OUTSIDE="/mnt/nvme1tb/.thr-completion-resume-20260911/package-resume-$TS"
RUN_TARGETED_FRONTEND="${RUN_TARGETED_FRONTEND:-1}"
RUN_TARGETED_HTMX="${RUN_TARGETED_HTMX:-1}"
RUN_WHEEL_LIVE="${RUN_WHEEL_LIVE:-1}"
FREEZE_PATH="${FREEZE_PATH:-}"
export UV_CACHE_DIR

require_env() {
  local name="$1"
  if [[ -z "${!name:-}" ]]; then
    echo "$name is required" >&2
    exit 2
  fi
}

sha_file() {
  sha256sum "$1" | awk '{print $1}'
}

assert_log() {
  local src="$1" expected_sha="$2" pattern="$3" dest="$4"
  if [[ ! -f "$src" ]]; then
    echo "missing reusable evidence log: $src" >&2
    exit 2
  fi
  local actual
  actual="$(sha_file "$src")"
  if [[ "$actual" != "$expected_sha" ]]; then
    echo "hash mismatch for $src: got $actual expected $expected_sha" >&2
    exit 2
  fi
  if ! grep -Fq "$pattern" "$src"; then
    echo "pattern not found in $src: $pattern" >&2
    exit 2
  fi
  cp "$src" "$dest"
}

for name in EXPECTED_CODE_REVISION EXPECTED_SCHEMA_REVISION FREEZE_PATH; do
  require_env "$name"
done

if [[ "$RUN_WHEEL_LIVE" = "1" ]]; then
  for name in \
    THR_WHEEL_TEST_DATABASE_URL \
    THR_WHEEL_TEST_IDENTITY_DATABASE_URL \
    THR_WHEEL_TEST_CREDENTIALS_PATH \
    THR_WHEEL_TEST_TENANT_A_DOCUMENT_BEACON \
    THR_WHEEL_TEST_TENANT_B_DOCUMENT_BEACON; do
    require_env "$name"
  done
  if [[ ! -f "$THR_WHEEL_TEST_CREDENTIALS_PATH" ]]; then
    echo "THR_WHEEL_TEST_CREDENTIALS_PATH does not point to a file" >&2
    exit 2
  fi
fi

cd "$REPO"
mkdir -p "$RUN_DIR/wheelhouse" "$OUTSIDE"

python3 - <<'PY' "$FREEZE_PATH" "$EXPECTED_CODE_REVISION" "$EXPECTED_SCHEMA_REVISION" > "$RUN_DIR/freeze-assert.json"
import json, sys
from pathlib import Path
path=Path(sys.argv[1]).resolve(strict=True)
expected_code=sys.argv[2]
expected_schema=sys.argv[3]
payload=json.loads(path.read_text())
assert payload.get('code_revision') == expected_code, payload
assert payload.get('schema_revision') == expected_schema, payload
print(json.dumps({'freeze_path': str(path), 'code_revision': expected_code, 'schema_revision': expected_schema}, sort_keys=True))
PY

python3 - <<'PY' > "$RUN_DIR/reused-c2-broad-evidence.json"
import hashlib, json
from pathlib import Path
items = {
  'c2_all_safe': ('.sisyphus/evidence/verification-resume-20260911/final-phase-b/all-safe-final.log', '9c646129b7f3aca6c55cf6478ec367140a808e26003bee8c939c75254d205709', '3479 passed, 30 skipped, 339 deselected in 110.67s'),
  'c2_dashboard': ('.sisyphus/evidence/verification-resume-20260911/final-phase-b/dashboard-final.log', 'c29f4d37bfe78a1962572facbb5a4e2176e2b03be7676f184d8c10943e403d5a', '465 passed, 16 skipped in 69.18s'),
  'c2_security_marker': ('.sisyphus/evidence/verification-resume-20260911/final-phase-b/security-marker-final.log', 'ffb424906d31f29e27e04cf52e08e5b53a276711294ae89cd988afc3fe1c2dd5', '64 passed, 2 skipped, 4263 deselected in 6.31s'),
  'c2_openapi_export': ('.sisyphus/evidence/verification-resume-20260911/final-phase-b/openapi-export-check-final.log', '202b3b00f23ff4251010afb18b2e18b7f426e775336fa4d19c5918553692e2af', 'OpenAPI v1 contract check passed'),
}
out = {
  'binding': 'previous broad evidence only',
  'bound_freeze': {'name': 'C2', 'code_revision': 'cd8630c4fb5bf7a1f273900eadd8d66d1cc2bc83559519312927558504028ea4', 'schema_revision': 'abcb6f126eac002de583ad23943e272c042b6ca4ffbe15d458eab92d3afaed34'},
  'warning': 'These logs are not current-freeze broad-suite proof if EXPECTED_CODE_REVISION differs from C2.',
  'items': {},
}
for key, (rel, sha, pattern) in items.items():
    p=Path(rel)
    text=p.read_text(errors='replace')
    actual=hashlib.sha256(p.read_bytes()).hexdigest()
    assert actual == sha, (key, actual, sha)
    assert pattern in text, (key, pattern)
    out['items'][key]={'path': rel, 'sha256': actual, 'required_pattern': pattern}
print(json.dumps(out, sort_keys=True, indent=2))
PY

assert_log /mnt/nvme1tb/.thr-completion-resume-20260911/logs/htmx-template-compat-before.log \
  0d58db43122a737fd4fd4b1ce8b8752a1b76a999b38c1083205fee5a04c50bdf \
  '3 failed, 10 deselected in 0.75s' \
  "$RUN_DIR/htmx-template-compat-before.log"
assert_log /mnt/nvme1tb/.thr-completion-resume-20260911/logs/htmx-template-compat-after.log \
  b7819626b9e8c2283fdc2a47754064f012f265920c0c5bf7005751698bbc8186 \
  '13 passed in 1.17s' \
  "$RUN_DIR/htmx-template-compat-after.log"

uv run --no-sync python - <<'PY' > "$RUN_DIR/source-feature-summary.json"
import json
from triple_hybrid_rag.evaluation.gate_binding import code_revision, schema_revision
from triple_hybrid_rag.capabilities import feature_completion_records
records=feature_completion_records()
summary={'code_revision': code_revision(), 'schema_revision': schema_revision(), 'feature_records': len(records), 'validation_states': {}, 'records': {}}
for record in records:
    summary['validation_states'][str(record.get('validation_state'))]=summary['validation_states'].get(str(record.get('validation_state')),0)+1
    key=str(record['feature_id'])
    summary['records'][key]={
        'capability_id': record.get('capability_id'),
        'ledger_capability_id': record.get('ledger_capability_id'),
        'declared_interfaces': record.get('declared_interfaces', []),
        'actual_module_evidence': record.get('actual_module_evidence', []),
        'interface_evidence': record.get('interface_evidence', []),
        'missing_interfaces': record.get('missing_interfaces', []),
        'flag': record.get('flag'),
        'dependencies': record.get('dependencies', []),
        'runtime_dependencies': record.get('runtime_dependencies', []),
        'requires_durable_restart': record.get('requires_durable_restart'),
        'storage_impact': record.get('storage_impact', {}),
        'validation_state': record.get('validation_state'),
        'verified_evidence_count': len(record.get('verified_evidence', [])),
    }
print(json.dumps(summary, sort_keys=True, indent=2))
PY
python3 - <<'PY' "$RUN_DIR/source-feature-summary.json" "$EXPECTED_CODE_REVISION" "$EXPECTED_SCHEMA_REVISION"
import json, sys
payload=json.load(open(sys.argv[1]))
assert payload['code_revision'] == sys.argv[2], payload['code_revision']
assert payload['schema_revision'] == sys.argv[3], payload['schema_revision']
assert payload['feature_records'] == 166, payload['feature_records']
PY
uv run --no-sync python scripts/generate_feature_matrix.py --check > "$RUN_DIR/feature-matrix-check.log" 2>&1

if [[ "$RUN_TARGETED_HTMX" = "1" ]]; then
  uv run --no-sync pytest --block-network \
    dashboard/backend/tests/test_task_12_runtime_surfaces.py \
    dashboard/backend/tests/test_workflow_controls_mount.py \
    -q > "$RUN_DIR/targeted-htmx-backend.log" 2>&1
fi

if [[ "$RUN_TARGETED_FRONTEND" = "1" ]]; then
  (
    cd dashboard/frontend
    npm run lint > "$RUN_DIR/frontend-targeted-lint.log" 2>&1
    npm run test -- src/viteProxy.test.ts src/components/HTMXDashboard.test.tsx src/context/AuthContext.test.tsx src/context/TenantContext.test.tsx src/App.test.tsx > "$RUN_DIR/frontend-targeted-tests.log" 2>&1
    npm run build > "$RUN_DIR/frontend-build.log" 2>&1
  )
fi

find dashboard/frontend/dist -type f -print0 | sort -z | xargs -0 sha256sum > "$RUN_DIR/frontend-dist.sha256"
find dashboard/frontend/dist -type f -printf '%P\t%s\t%TY-%Tm-%TdT%TH:%TM:%TS\n' | sort > "$RUN_DIR/frontend-dist.tsv"

cp "$RUN_DIR/source-feature-summary.json" "$OUTSIDE/expected-feature-summary.json"
uv build --wheel --out-dir "$RUN_DIR/wheelhouse" > "$RUN_DIR/wheel-build.log" 2>&1
WHEEL_PATH="$(ls -1 "$RUN_DIR"/wheelhouse/*.whl | head -n 1)"
sha256sum "$WHEEL_PATH" > "$RUN_DIR/wheel.sha256"
stat -c '%n\t%s\t%y' "$WHEEL_PATH" > "$RUN_DIR/wheel.stat"
uv venv "$OUTSIDE/venv" > "$RUN_DIR/outside-venv-create.log" 2>&1
uv pip install --python "$OUTSIDE/venv/bin/python" "$WHEEL_PATH" > "$RUN_DIR/outside-install.log" 2>&1
printf '%s\n' "$WHEEL_PATH" > "$RUN_DIR/wheel-path.txt"
printf '%s\n' "$OUTSIDE/venv" > "$RUN_DIR/outside-venv-path.txt"

if [[ "$RUN_WHEEL_LIVE" = "1" ]]; then
  THR_WHEEL_TEST_PATH="$WHEEL_PATH" \
  THR_WHEEL_TEST_DATABASE_URL="$THR_WHEEL_TEST_DATABASE_URL" \
  THR_WHEEL_TEST_IDENTITY_DATABASE_URL="$THR_WHEEL_TEST_IDENTITY_DATABASE_URL" \
  THR_WHEEL_TEST_CREDENTIALS_PATH="$THR_WHEEL_TEST_CREDENTIALS_PATH" \
  THR_WHEEL_TEST_TENANT_A_DOCUMENT_BEACON="$THR_WHEEL_TEST_TENANT_A_DOCUMENT_BEACON" \
  THR_WHEEL_TEST_TENANT_B_DOCUMENT_BEACON="$THR_WHEEL_TEST_TENANT_B_DOCUMENT_BEACON" \
  THR_EXPECTED_CODE_REVISION="$EXPECTED_CODE_REVISION" \
  THR_EXPECTED_SCHEMA_REVISION="$EXPECTED_SCHEMA_REVISION" \
  uv run --no-sync pytest --block-network -rA tests/test_installed_wheel_live.py -q > "$RUN_DIR/installed-wheel-live.log" 2>&1
  if grep -Eiq '(^|[[:space:]])skipped|SKIPPED' "$RUN_DIR/installed-wheel-live.log"; then
    echo 'installed wheel live test skipped; refusing false pass' >&2
    exit 1
  fi
fi

(
  cd "$OUTSIDE"
  env -i \
    PATH="$PATH" \
    UV_CACHE_DIR="$UV_CACHE_DIR" \
    DATABASE_URL="${THR_WHEEL_TEST_DATABASE_URL:-postgresql://invalid/unused}" \
    RAG_CONFIG_TOML_PATH="$OUTSIDE/absent.toml" \
    THR_DASHBOARD_DOCUMENT_STORAGE_DIR="$OUTSIDE/documents" \
    RAG_MCP_ENABLED="false" \
    EXPECTED_CODE_REVISION="$EXPECTED_CODE_REVISION" \
    EXPECTED_SCHEMA_REVISION="$EXPECTED_SCHEMA_REVISION" \
    EXPECTED_FEATURE_SUMMARY_PATH="$OUTSIDE/expected-feature-summary.json" \
    "$OUTSIDE/venv/bin/python" - <<'PY'
import json, os
from pathlib import Path
import triple_hybrid_rag
import dashboard
from triple_hybrid_rag.capabilities import feature_completion_records
from triple_hybrid_rag.evaluation import gate_binding
from triple_hybrid_rag.evaluation.gate_binding import code_revision, schema_revision
from triple_hybrid_rag.tool_validator import discover_repository_tool_schemas, validate_tool_schemas
module = Path(triple_hybrid_rag.__file__).resolve()
dashboard_module = Path(dashboard.__file__).resolve()
assert 'site-packages' in module.parts, module
assert 'site-packages' in dashboard_module.parts, dashboard_module
assert not str(module).startswith('/mnt/nvme1tb/repos/triple-hybrid-rag/'), module
assert not str(dashboard_module).startswith('/mnt/nvme1tb/repos/triple-hybrid-rag/'), dashboard_module
runtime_digests = gate_binding._runtime_file_digests(module.parents[0])
assert runtime_digests, 'installed library runtime digests are empty'
assert any(item['path'].startswith('triple_hybrid_rag/') and item['path'].endswith('.py') for item in runtime_digests)
dashboard_root = gate_binding._dashboard_resource_root()
required_dashboard = [
    ('backend/main.py', dashboard_root / 'backend' / 'main.py'),
    ('htmx/routes.py', dashboard_root / 'htmx' / 'routes.py'),
    ('htmx/static/htmx.min.js', dashboard_root / 'htmx' / 'static' / 'htmx.min.js'),
    ('htmx/static/search.js', dashboard_root / 'htmx' / 'static' / 'search.js'),
    ('frontend/dist/index.html', dashboard_root / 'frontend' / 'dist' / 'index.html'),
]
missing = [name for name, path in required_dashboard if not path.is_file()]
assert not missing, missing
dashboard_digest_paths = {item['path'] for item in gate_binding._dashboard_resource_digests()}
for expected_path in ('dashboard/backend/main.py', 'dashboard/htmx/routes.py', 'dashboard/htmx/static/htmx.min.js', 'dashboard/htmx/static/search.js', 'dashboard/frontend/dist/index.html'):
    assert expected_path in dashboard_digest_paths, expected_path
assert any(path.startswith('dashboard/frontend/src/') for path in dashboard_digest_paths)
installed_code = code_revision()
installed_schema = schema_revision()
assert installed_code == os.environ['EXPECTED_CODE_REVISION'], (installed_code, os.environ['EXPECTED_CODE_REVISION'])
assert installed_schema == os.environ['EXPECTED_SCHEMA_REVISION'], (installed_schema, os.environ['EXPECTED_SCHEMA_REVISION'])
expected = json.loads(Path(os.environ['EXPECTED_FEATURE_SUMMARY_PATH']).read_text())
records = feature_completion_records()
assert len(records) == expected['feature_records']
installed_summary = {'validation_states': {}, 'records': {}}
for record in records:
    installed_summary['validation_states'][str(record.get('validation_state'))]=installed_summary['validation_states'].get(str(record.get('validation_state')),0)+1
    key=str(record['feature_id'])
    item={
        'capability_id': record.get('capability_id'),
        'ledger_capability_id': record.get('ledger_capability_id'),
        'declared_interfaces': record.get('declared_interfaces', []),
        'actual_module_evidence': record.get('actual_module_evidence', []),
        'interface_evidence': record.get('interface_evidence', []),
        'missing_interfaces': record.get('missing_interfaces', []),
        'flag': record.get('flag'),
        'dependencies': record.get('dependencies', []),
        'runtime_dependencies': record.get('runtime_dependencies', []),
        'requires_durable_restart': record.get('requires_durable_restart'),
        'storage_impact': record.get('storage_impact', {}),
        'validation_state': record.get('validation_state'),
        'verified_evidence_count': len(record.get('verified_evidence', [])),
    }
    assert item['actual_module_evidence'], key
    assert item['verified_evidence_count'] > 0, key
    assert item['missing_interfaces'] == [], key
    if item['declared_interfaces']:
        assert item['interface_evidence'], key
    installed_summary['records'][key]=item
assert installed_summary['validation_states'] == expected['validation_states']
semantic_fields = (
    'capability_id',
    'ledger_capability_id',
    'declared_interfaces',
    'interface_evidence',
    'missing_interfaces',
    'flag',
    'dependencies',
    'runtime_dependencies',
    'requires_durable_restart',
    'storage_impact',
    'validation_state',
)
def _is_packaged_evidence(path: str) -> bool:
    parts = tuple(Path(path).parts)
    if 'tests' in parts or path.startswith('draft/'):
        return False
    return (
        path.startswith('src/triple_hybrid_rag/')
        or path.startswith('dashboard/')
        or path.startswith('skills/')
    )
for key, installed_item in installed_summary['records'].items():
    expected_item = expected['records'][key]
    for field in semantic_fields:
        assert installed_item[field] == expected_item[field], (key, field, installed_item[field], expected_item[field])
    expected_packaged_evidence = [
        path for path in expected_item['actual_module_evidence'] if _is_packaged_evidence(path)
    ]
    assert installed_item['actual_module_evidence'] == expected_packaged_evidence, (
        key,
        installed_item['actual_module_evidence'],
        expected_packaged_evidence,
    )
    assert installed_item['verified_evidence_count'] == len(expected_packaged_evidence), (
        key,
        installed_item['verified_evidence_count'],
        len(expected_packaged_evidence),
    )
candidates=discover_repository_tool_schemas(module.parents[0])
validation=validate_tool_schemas(candidates)
assert validation.valid, [error.format() for error in validation.errors]
assert validation.checked_count == 33, validation.checked_count
unique_tool_names = {candidate.name for candidate in candidates}
assert len(unique_tool_names) == 11, sorted(unique_tool_names)
print(json.dumps({'module': str(module), 'dashboard_module': str(dashboard_module), 'code_revision': installed_code, 'schema_revision': installed_schema, 'runtime_digest_count': len(runtime_digests), 'dashboard_digest_count': len(dashboard_digest_paths), 'feature_records': len(records), 'validation_states': installed_summary['validation_states'], 'tool_schema_checked_count': validation.checked_count, 'tool_schema_tool_count': len(unique_tool_names)}, sort_keys=True))
PY
) > "$RUN_DIR/installed-inventory-tool-schema-revision.log" 2>&1

(
  cd "$OUTSIDE"
  env -i PATH="$PATH" RAG_CONFIG_TOML_PATH="$OUTSIDE/absent.toml" "$OUTSIDE/venv/bin/thr" --help > "$RUN_DIR/entrypoint-thr-help.log" 2>&1
  env -i PATH="$PATH" RAG_CONFIG_TOML_PATH="$OUTSIDE/absent.toml" "$OUTSIDE/venv/bin/thr-dashboard" --help > "$RUN_DIR/entrypoint-thr-dashboard-help.log" 2>&1
  env -i PATH="$PATH" RAG_CONFIG_TOML_PATH="$OUTSIDE/absent.toml" "$OUTSIDE/venv/bin/thr-mcp" --help > "$RUN_DIR/entrypoint-thr-mcp-help.log" 2>&1
  env -i PATH="$PATH" RAG_CONFIG_TOML_PATH="$OUTSIDE/absent.toml" "$OUTSIDE/venv/bin/thr" lint --json > "$RUN_DIR/installed-thr-lint-json.log" 2>&1
)
python3 - <<'PY' "$RUN_DIR/installed-thr-lint-json.log" > "$RUN_DIR/installed-thr-lint-json-assert.log"
import json, sys
from pathlib import Path
text = Path(sys.argv[1]).read_text()
start = text.find('{')
assert start >= 0, text
payload = json.loads(text[start:])
assert payload.get('status') == 'pass', payload
metadata = payload.get('metadata', {})
assert metadata.get('tool_schema_checked_count') == 33, metadata
assert not payload.get('findings'), payload.get('findings')
print(json.dumps({'status': payload.get('status'), 'tool_schema_checked_count': metadata.get('tool_schema_checked_count'), 'finding_count': len(payload.get('findings', []))}, sort_keys=True))
PY

NEG="$OUTSIDE/negative-code-revision-copy"
mkdir -p "$NEG"
(
  cd "$OUTSIDE"
  env -i PATH="$PATH" "$OUTSIDE/venv/bin/python" - <<'PY' "$NEG" > "$RUN_DIR/mutation-negative-copy.log"
import os, shutil, subprocess, sys
from pathlib import Path
neg = Path(sys.argv[1]).resolve()
import triple_hybrid_rag, dashboard
src_pkg = Path(triple_hybrid_rag.__file__).resolve().parent
src_dashboard = Path(dashboard.__file__).resolve().parent
copy_pkg = neg / 'triple_hybrid_rag'
copy_dashboard = neg / 'dashboard'
shutil.copytree(src_pkg, copy_pkg)
shutil.copytree(src_dashboard, copy_dashboard)
assert (copy_pkg / 'database' / 'schema.sql').is_file()
assert (copy_dashboard / 'backend' / 'main.py').is_file()
assert (copy_dashboard / 'htmx' / 'static' / 'htmx.min.js').is_file()
assert (copy_dashboard / 'htmx' / 'static' / 'search.js').is_file()
assert (copy_dashboard / 'frontend' / 'dist' / 'index.html').is_file()
env=dict(os.environ)
env['PYTHONPATH']=str(neg)
env['RAG_CONFIG_TOML_PATH']=str(neg / 'absent.toml')
script='''from pathlib import Path\nimport triple_hybrid_rag\nfrom triple_hybrid_rag.evaluation import gate_binding\nfrom triple_hybrid_rag.evaluation.gate_binding import code_revision\nmodule=Path(triple_hybrid_rag.__file__).resolve()\nassert str(module).startswith(r"'''+str(neg)+'''"), module\nassert gate_binding._runtime_file_digests(module.parents[0])\nprint(code_revision())'''
before=subprocess.check_output([sys.executable,'-c',script], env=env, text=True).strip().splitlines()[-1]
target=copy_pkg / 'runtime.py'
if not target.exists():
    target=copy_pkg / 'config.py'
target.write_text(target.read_text(encoding='utf-8') + '\n# verifier mutation-negative probe\n', encoding='utf-8')
after=subprocess.check_output([sys.executable,'-c',script], env=env, text=True).strip().splitlines()[-1]
print('copy_pkg', copy_pkg)
print('copy_dashboard', copy_dashboard)
print('mutated', target)
print('before', before)
print('after', after)
print('changed', before != after)
if before == after:
    raise SystemExit(1)
PY
)

find "$RUN_DIR" -maxdepth 2 -type f -printf '%P\t%s\t%TY-%Tm-%TdT%TH:%TM:%TS\n' | sort > "$RUN_DIR/evidence-manifest.tsv"
find "$RUN_DIR" -maxdepth 2 -type f -print0 | sort -z | xargs -0 sha256sum > "$RUN_DIR/evidence-sha256.log"
printf '%s\n' "$RUN_DIR" > "$EVIDENCE/latest-run-dir.txt"

#!/usr/bin/env bash
set -euo pipefail

# Run only after root announces NEWFREEZE and regenerates the feature matrix.
# Required for installed live test: export THR_WHEEL_TEST_DATABASE_URL, THR_WHEEL_TEST_IDENTITY_DATABASE_URL, THR_WHEEL_TEST_CREDENTIALS_PATH, THR_WHEEL_TEST_TENANT_A_DOCUMENT_BEACON, and THR_WHEEL_TEST_TENANT_B_DOCUMENT_BEACON.
# Required guard: export EXPECTED_CODE_REVISION and EXPECTED_SCHEMA_REVISION to root's announced NEWFREEZE values.
# Frontend checks are OFF by default because root runs lint/test/build immediately before NEWFREEZE.
# Set RUN_FRONTEND_CHECKS=1 only if those root logs are stale or a post-freeze frontend rerun is explicitly required.
# Set RUN_FRONTEND_BUILD=1 only if a post-freeze build is explicitly required; the script then asserts dist hashes do not change.

REPO=/mnt/nvme1tb/repos/triple-hybrid-rag
EVIDENCE="$REPO/.sisyphus/evidence/verification-resume-20260911/final-phase-b"
UV_CACHE_DIR=/mnt/nvme1tb/.thr-completion-tmp-20260907/uv-cache
TS="$(date -u +%Y%m%dT%H%M%SZ)"
WHEEL_RUN="$EVIDENCE/wheel-$TS"
OUTSIDE="/mnt/nvme1tb/.thr-completion-resume-20260911/wheel-final-phase-b-$TS"
RUN_FRONTEND_CHECKS="${RUN_FRONTEND_CHECKS:-0}"
RUN_FRONTEND_BUILD="${RUN_FRONTEND_BUILD:-0}"
ROOT_FRONTEND_LINT_LOG="${ROOT_FRONTEND_LINT_LOG:-/mnt/nvme1tb/.thr-completion-resume-20260911/logs/frontend-phase-c-final-lint.log}"
ROOT_FRONTEND_LINT_SHA256="${ROOT_FRONTEND_LINT_SHA256:-0d4695f4da2780a75fa8d28ae5fabe88093b7de3774417c514e2ecd90774e01f}"
ROOT_FRONTEND_TEST_LOG="${ROOT_FRONTEND_TEST_LOG:-/mnt/nvme1tb/.thr-completion-resume-20260911/logs/frontend-phase-c-final-test.log}"
ROOT_FRONTEND_TEST_SHA256="${ROOT_FRONTEND_TEST_SHA256:-04a73561dbd393749e7903f3af832ddd5c5e1a3b1b051a581f1db3e3197036ba}"
ROOT_FRONTEND_BUILD_LOG="${ROOT_FRONTEND_BUILD_LOG:-/mnt/nvme1tb/.thr-completion-resume-20260911/logs/frontend-phase-c-final-build.log}"
ROOT_FRONTEND_BUILD_SHA256="${ROOT_FRONTEND_BUILD_SHA256:-8eb005589125fbfe207d0007f499f864443f6c65e940ed38a3644b96537db27e}"
export UV_CACHE_DIR

copy_verified_log() {
  local src="$1"
  local expected_sha="$2"
  local dest="$3"
  if [[ ! -f "$src" ]]; then
    echo "expected reusable log missing: $src" >&2
    exit 2
  fi
  local actual_sha
  actual_sha="$(sha256sum "$src" | awk '{print $1}')"
  if [[ "$actual_sha" != "$expected_sha" ]]; then
    echo "reusable log hash mismatch for $src: got $actual_sha expected $expected_sha" >&2
    exit 2
  fi
  cp "$src" "$dest"
}
cd "$REPO"
mkdir -p "$EVIDENCE" "$WHEEL_RUN/wheelhouse" "$OUTSIDE"

for required_env in \
  THR_WHEEL_TEST_DATABASE_URL \
  THR_WHEEL_TEST_IDENTITY_DATABASE_URL \
  THR_WHEEL_TEST_CREDENTIALS_PATH \
  THR_WHEEL_TEST_TENANT_A_DOCUMENT_BEACON \
  THR_WHEEL_TEST_TENANT_B_DOCUMENT_BEACON \
  EXPECTED_CODE_REVISION \
  EXPECTED_SCHEMA_REVISION; do
  if [[ -z "${!required_env:-}" ]]; then
    echo "$required_env is required before final phase-B verification" >&2
    exit 2
  fi
done
if [[ ! -f "$THR_WHEEL_TEST_CREDENTIALS_PATH" ]]; then
  echo "THR_WHEEL_TEST_CREDENTIALS_PATH does not point to a file: $THR_WHEEL_TEST_CREDENTIALS_PATH" >&2
  exit 2
fi

python3 - <<'PY' > "$EVIDENCE/source-freeze-stat.log"
from pathlib import Path
from datetime import datetime, timezone
paths=[
 'src/triple_hybrid_rag/evaluation/gate_binding.py','src/triple_hybrid_rag/capabilities.py',
 'src/triple_hybrid_rag/infrastructure/ipc.py','src/triple_hybrid_rag/workflows.py',
 'src/triple_hybrid_rag/api/workflows.py','dashboard/backend/main.py',
 'dashboard/backend/auth_middleware.py','dashboard/backend/tests/test_current_auth_session.py',
 'dashboard/frontend/src/context/AuthContext.tsx','dashboard/frontend/src/context/AuthContext.test.tsx',
 'dashboard/frontend/src/context/TenantContext.tsx','dashboard/frontend/src/context/TenantContext.test.tsx',
 'dashboard/frontend/src/components/AutonomousLoopPanel.tsx','dashboard/frontend/src/components/ConfigPanel.tsx',
 'dashboard/frontend/src/components/AnalyticsPanel.tsx','dashboard/frontend/src/components/AdminModelSetup.tsx',
 'dashboard/frontend/e2e/interface-audit.spec.ts','dashboard/htmx/routes.py',
 'dashboard/htmx/templates/search.html','dashboard/htmx/templates/results.html',
 'dashboard/htmx/static/htmx.min.js','dashboard/htmx/static/search.js',
 'src/triple_hybrid_rag/resources/feature_implementation_matrix.json','docs/FEATURE_IMPLEMENTATION_MATRIX.md',
 'tests/test_temporal_submission_identity.py','tests/test_temporal_workflows.py','tests/test_temporal_worker_sdk.py',
 'scripts/export_openapi.py','tests/test_api_contract_drift.py',
 'dashboard/backend/tests/test_workflow_controls_mount.py','dashboard/backend/tests/test_workforce_api.py',
]
# Include optional final temporal live-claim/adapter tests if present in the moving tree.
for candidate in ('tests/test_temporal_adapter_merge.py', 'tests/test_temporal_claim_merge.py', 'tests/test_temporal_workflow_claim_merge.py'):
    if Path(candidate).exists():
        paths.append(candidate)
print('path\tmtime_utc\tsize\texists')
for rel in paths:
    p=Path(rel)
    if p.exists():
        st=p.stat(); print(f'{rel}\t{datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat()}\t{st.st_size}\t1')
    else:
        print(f'{rel}\t\t\t0')
PY

uv run --no-sync python - <<'PY' > "$EVIDENCE/source-before-frontend-checks.json"
import json
from triple_hybrid_rag.evaluation.gate_binding import code_revision, schema_revision
from triple_hybrid_rag.capabilities import feature_completion_records
records=feature_completion_records()
summary={
    'code_revision': code_revision(),
    'schema_revision': schema_revision(),
    'feature_records': len(records),
    'validation_states': {},
    'records': {},
}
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

uv run --no-sync python scripts/generate_feature_matrix.py --check > "$EVIDENCE/feature-matrix-check-final.log" 2>&1

if [[ "$RUN_FRONTEND_CHECKS" = "1" ]]; then
  (
    cd dashboard/frontend
    npm run lint > "$EVIDENCE/frontend-npm-lint-final.log" 2>&1
    npm run test > "$EVIDENCE/frontend-npm-test-final.log" 2>&1
  )
else
  copy_verified_log "$ROOT_FRONTEND_LINT_LOG" "$ROOT_FRONTEND_LINT_SHA256" "$EVIDENCE/frontend-npm-lint-final.log"
  copy_verified_log "$ROOT_FRONTEND_TEST_LOG" "$ROOT_FRONTEND_TEST_SHA256" "$EVIDENCE/frontend-npm-test-final.log"
fi

find dashboard/frontend/dist -type f -printf '%P\t%s\t%TY-%Tm-%TdT%TH:%TM:%TS\n' | sort > "$EVIDENCE/frontend-dist-before-optional-build.tsv"
find dashboard/frontend/dist -type f -print0 | sort -z | xargs -0 sha256sum > "$EVIDENCE/frontend-dist-before-optional-build.sha256"
if [[ "$RUN_FRONTEND_BUILD" = "1" ]]; then
  (cd dashboard/frontend && npm run build > "$EVIDENCE/frontend-npm-build-final.log" 2>&1)
  find dashboard/frontend/dist -type f -printf '%P\t%s\t%TY-%Tm-%TdT%TH:%TM:%TS\n' | sort > "$EVIDENCE/frontend-dist-after-optional-build.tsv"
  find dashboard/frontend/dist -type f -print0 | sort -z | xargs -0 sha256sum > "$EVIDENCE/frontend-dist-after-optional-build.sha256"
  cmp "$EVIDENCE/frontend-dist-before-optional-build.sha256" "$EVIDENCE/frontend-dist-after-optional-build.sha256"
else
  copy_verified_log "$ROOT_FRONTEND_BUILD_LOG" "$ROOT_FRONTEND_BUILD_SHA256" "$EVIDENCE/frontend-npm-build-final.log"
  cp "$EVIDENCE/frontend-dist-before-optional-build.tsv" "$EVIDENCE/frontend-dist-after-optional-build.tsv"
  cp "$EVIDENCE/frontend-dist-before-optional-build.sha256" "$EVIDENCE/frontend-dist-after-optional-build.sha256"
fi

uv run --no-sync python - <<'PY' > "$EVIDENCE/source-after-frontend-checks.json"
import json
from triple_hybrid_rag.evaluation.gate_binding import code_revision, schema_revision
from triple_hybrid_rag.capabilities import feature_completion_records
records=feature_completion_records()
summary={
    'code_revision': code_revision(),
    'schema_revision': schema_revision(),
    'feature_records': len(records),
    'validation_states': {},
    'records': {},
}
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

cmp "$EVIDENCE/source-before-frontend-checks.json" "$EVIDENCE/source-after-frontend-checks.json"
SOURCE_CODE_REVISION="$(python3 - <<'PY' "$EVIDENCE/source-after-frontend-checks.json"
import json, sys
print(json.load(open(sys.argv[1]))['code_revision'])
PY
)"
SOURCE_SCHEMA_REVISION="$(python3 - <<'PY' "$EVIDENCE/source-after-frontend-checks.json"
import json, sys
print(json.load(open(sys.argv[1]))['schema_revision'])
PY
)"
test "$SOURCE_CODE_REVISION" = "$EXPECTED_CODE_REVISION"
test "$SOURCE_SCHEMA_REVISION" = "$EXPECTED_SCHEMA_REVISION"
export EXPECTED_CODE_REVISION EXPECTED_SCHEMA_REVISION
cp "$EVIDENCE/source-after-frontend-checks.json" "$OUTSIDE/expected-feature-summary.json"

uv run --no-sync ruff check src dashboard/backend dashboard/htmx scripts tests --exclude tests/fixtures/codebase_sample/python_app/src/sample_app/broken.py > "$EVIDENCE/ruff-check-final.log" 2>&1
uv run --no-sync ruff format --check src dashboard/backend dashboard/htmx scripts tests --exclude tests/fixtures/codebase_sample/python_app/src/sample_app/broken.py > "$EVIDENCE/ruff-format-final.log" 2>&1
uv run --no-sync mypy src dashboard/backend dashboard/htmx tests/test_ipc.py tests/test_packaged_feature_inventory.py tests/test_tool_validator.py tests/test_capability_registry.py tests/test_evaluation_harness.py tests/test_orchestration_api.py tests/test_installed_wheel_live.py tests/test_temporal_workflows.py tests/test_temporal_submission_identity.py tests/test_temporal_worker_sdk.py tests/test_api_contract_drift.py > "$EVIDENCE/mypy-final.log" 2>&1
uv run --no-sync pytest --block-network -m security tests dashboard/backend/tests -q > "$EVIDENCE/security-marker-final.log" 2>&1
uv run --no-sync python scripts/export_openapi.py --check > "$EVIDENCE/openapi-export-check-final.log" 2>&1
uv run --no-sync pytest --block-network tests/test_api_contract_drift.py dashboard/backend/tests/test_workflow_controls_mount.py dashboard/backend/tests/test_workforce_api.py::test_workforce_openapi_exposes_v1_contract -q > "$EVIDENCE/openapi-contract-tests-final.log" 2>&1

uv run --no-sync pytest --block-network tests/test_ipc.py tests/test_packaged_feature_inventory.py tests/test_feature_inventory_cache.py tests/test_tool_validator.py tests/test_capability_registry.py tests/test_evaluation_harness.py tests/test_orchestration_api.py tests/test_temporal_workflows.py tests/test_temporal_submission_identity.py tests/test_temporal_worker_sdk.py dashboard/backend/tests/test_orchestration_readiness_gate.py -q > "$EVIDENCE/focused-source-final.log" 2>&1
uv run --no-sync python scripts/run_test_group.py --group all-safe --block-network > "$EVIDENCE/all-safe-final.log" 2>&1
uv run --no-sync python scripts/run_test_group.py --group dashboard --block-network > "$EVIDENCE/dashboard-final.log" 2>&1

uv build --wheel --out-dir "$WHEEL_RUN/wheelhouse" > "$WHEEL_RUN/build.log" 2>&1
WHEEL_PATH="$(ls -1 "$WHEEL_RUN"/wheelhouse/*.whl | head -n 1)"
sha256sum "$WHEEL_PATH" > "$WHEEL_RUN/wheel.sha256"
stat -c '%n\t%s\t%y' "$WHEEL_PATH" > "$WHEEL_RUN/wheel.stat"
uv venv "$OUTSIDE/venv" > "$WHEEL_RUN/outside-venv-create.log" 2>&1
uv pip install --python "$OUTSIDE/venv/bin/python" "$WHEEL_PATH" > "$WHEEL_RUN/outside-install.log" 2>&1

echo "$WHEEL_PATH" > "$WHEEL_RUN/wheel-path.txt"
echo "$OUTSIDE/venv" > "$WHEEL_RUN/outside-venv-path.txt"

THR_WHEEL_TEST_PATH="$WHEEL_PATH" \
THR_WHEEL_TEST_DATABASE_URL="$THR_WHEEL_TEST_DATABASE_URL" \
THR_WHEEL_TEST_IDENTITY_DATABASE_URL="$THR_WHEEL_TEST_IDENTITY_DATABASE_URL" \
THR_WHEEL_TEST_CREDENTIALS_PATH="$THR_WHEEL_TEST_CREDENTIALS_PATH" \
THR_WHEEL_TEST_TENANT_A_DOCUMENT_BEACON="$THR_WHEEL_TEST_TENANT_A_DOCUMENT_BEACON" \
THR_WHEEL_TEST_TENANT_B_DOCUMENT_BEACON="$THR_WHEEL_TEST_TENANT_B_DOCUMENT_BEACON" \
THR_EXPECTED_CODE_REVISION="$EXPECTED_CODE_REVISION" \
THR_EXPECTED_SCHEMA_REVISION="$EXPECTED_SCHEMA_REVISION" \
uv run --no-sync pytest --block-network -rA tests/test_installed_wheel_live.py -q > "$EVIDENCE/installed-wheel-live-final.log" 2>&1
if grep -Eiq '(^|[[:space:]])skipped|SKIPPED' "$EVIDENCE/installed-wheel-live-final.log"; then
  echo 'installed wheel live test skipped; refusing false pass' >&2
  exit 1
fi

(
  cd "$OUTSIDE"
  env -i \
    PATH="$PATH" \
    UV_CACHE_DIR="$UV_CACHE_DIR" \
    DATABASE_URL="$THR_WHEEL_TEST_DATABASE_URL" \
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
from triple_hybrid_rag.evaluation.tool_validator import validate_registered_tool_schemas

module = Path(triple_hybrid_rag.__file__).resolve()
dashboard_module = Path(dashboard.__file__).resolve()
cwd = Path.cwd().resolve()
assert 'site-packages' in module.parts, module
assert 'site-packages' in dashboard_module.parts, dashboard_module
assert not str(module).startswith('/mnt/nvme1tb/repos/triple-hybrid-rag/'), module
assert not str(dashboard_module).startswith('/mnt/nvme1tb/repos/triple-hybrid-rag/'), dashboard_module
assert cwd == Path(os.environ['EXPECTED_FEATURE_SUMMARY_PATH']).resolve().parents[0], cwd

runtime_digests = gate_binding._runtime_file_digests(module.parents[0])
assert runtime_digests, 'installed library runtime digests are empty'
assert any(item['path'].startswith('triple_hybrid_rag/') and item['path'].endswith('.py') for item in runtime_digests)

dashboard_root = gate_binding._dashboard_resource_root()
required_dashboard = [
    ('backend/main.py', dashboard_root.joinpath('backend', 'main.py')),
    ('htmx/routes.py', dashboard_root.joinpath('htmx', 'routes.py')),
    ('htmx/static/htmx.min.js', dashboard_root.joinpath('htmx', 'static', 'htmx.min.js')),
    ('htmx/static/search.js', dashboard_root.joinpath('htmx', 'static', 'search.js')),
    ('frontend/dist/index.html', dashboard_root.joinpath('frontend', 'dist', 'index.html')),
]
missing_dashboard = [name for name, path in required_dashboard if not path.is_file()]
assert not missing_dashboard, missing_dashboard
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
assert installed_summary['records'] == expected['records']
validation=validate_registered_tool_schemas()
assert validation.valid, validation.findings
assert validation.checked_count == 33, validation.checked_count
assert len(validation.tools) == 11, len(validation.tools)
print(json.dumps({
    'cwd': str(cwd),
    'module': str(module),
    'dashboard_module': str(dashboard_module),
    'code_revision': installed_code,
    'schema_revision': installed_schema,
    'runtime_digest_count': len(runtime_digests),
    'dashboard_digest_count': len(dashboard_digest_paths),
    'feature_records': len(records),
    'validation_states': installed_summary['validation_states'],
    'tool_schema_checked_count': validation.checked_count,
    'tool_schema_tool_count': len(validation.tools),
}, sort_keys=True))
PY
) > "$WHEEL_RUN/installed-inventory-tool-schema-revision.log" 2>&1

(
  cd "$OUTSIDE"
  env -i PATH="$PATH" RAG_CONFIG_TOML_PATH="$OUTSIDE/absent.toml" "$OUTSIDE/venv/bin/thr" --help > "$WHEEL_RUN/entrypoint-thr-help.log" 2>&1
  env -i PATH="$PATH" RAG_CONFIG_TOML_PATH="$OUTSIDE/absent.toml" "$OUTSIDE/venv/bin/thr-dashboard" --help > "$WHEEL_RUN/entrypoint-thr-dashboard-help.log" 2>&1
  env -i PATH="$PATH" RAG_CONFIG_TOML_PATH="$OUTSIDE/absent.toml" "$OUTSIDE/venv/bin/thr-mcp" --help > "$WHEEL_RUN/entrypoint-thr-mcp-help.log" 2>&1
  env -i PATH="$PATH" RAG_CONFIG_TOML_PATH="$OUTSIDE/absent.toml" "$OUTSIDE/venv/bin/thr" lint --json > "$WHEEL_RUN/installed-thr-lint-json.log" 2>&1
)
python3 - <<'PY' "$WHEEL_RUN/installed-thr-lint-json.log" > "$WHEEL_RUN/installed-thr-lint-json-assert.log"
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
  env -i PATH="$PATH" "$OUTSIDE/venv/bin/python" - <<'PY' "$NEG" > "$WHEEL_RUN/mutation-negative-copy.log"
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

find "$EVIDENCE" -maxdepth 2 -type f -printf '%P\t%s\t%TY-%Tm-%TdT%TH:%TM:%TS\n' | sort > "$EVIDENCE/final-evidence-manifest.tsv"
find "$EVIDENCE" -maxdepth 2 -type f -print0 | sort -z | xargs -0 sha256sum > "$EVIDENCE/final-evidence-sha256.log"

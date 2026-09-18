#!/usr/bin/env bash
set -euo pipefail

# Reproducible outside-checkout wheel verification for Triple-Hybrid RAG.
# Intended to run only after API churn stabilizes. It builds a local wheel,
# checks packaged dashboard/runtime resources, and executes the installed wheel
# from a temporary cwd without PYTHONPATH checkout imports.
#
# Required:
#   THR_WHEEL_TEST_DATABASE_URL=postgresql://... synthetic test database
# Optional:
#   THR_EXPECTED_SCHEMA_REVISION=<64-char digest>
#   THR_EXPECTED_CODE_REVISION=<64-char digest>
#   THR_KEEP_WHEEL_PROOF=1

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
ARTIFACT_ROOT="${THR_WHEEL_PROOF_DIR:-$(mktemp -d -t thr-wheel-proof-XXXXXX)}"
DIST_DIR="$ARTIFACT_ROOT/dist"
RUN_DIR="$ARTIFACT_ROOT/outside-checkout"
LOG_DIR="$ARTIFACT_ROOT/logs"

if [[ -z "${THR_WHEEL_TEST_DATABASE_URL:-}" ]]; then
  echo "THR_WHEEL_TEST_DATABASE_URL is required and must point at a synthetic database" >&2
  exit 2
fi

mkdir -p "$DIST_DIR" "$RUN_DIR" "$LOG_DIR"

cleanup() {
  if [[ "${THR_KEEP_WHEEL_PROOF:-}" != "1" ]]; then
    rm -rf "$ARTIFACT_ROOT"
  else
    echo "Kept wheel proof artifacts at: $ARTIFACT_ROOT" >&2
  fi
}
trap cleanup EXIT

cd "$REPO_ROOT"

echo "[1/5] Build wheel into isolated artifact dir"
uv build --wheel --out-dir "$DIST_DIR" 2>&1 | tee "$LOG_DIR/uv-build-wheel.log"

WHEEL_PATH="$(find "$DIST_DIR" -maxdepth 1 -name '*.whl' -type f | sort | tail -n 1)"
if [[ -z "$WHEEL_PATH" ]]; then
  echo "No wheel produced under $DIST_DIR" >&2
  exit 1
fi

echo "[2/5] Verify wheel archive contains declared dashboard/backend runtime modules and packaged resources"
THR_WHEEL_TEST_PATH="$WHEEL_PATH" \
THR_WHEEL_TEST_DATABASE_URL="$THR_WHEEL_TEST_DATABASE_URL" \
uv run --no-sync pytest tests/test_installed_wheel_live.py -q 2>&1 | tee "$LOG_DIR/pytest-installed-wheel-live.log"

echo "[3/5] Run installed wheel from outside checkout without PYTHONPATH"
(
  cd "$RUN_DIR"
  env -u PYTHONPATH \
    DATABASE_URL="$THR_WHEEL_TEST_DATABASE_URL" \
    RAG_CONFIG_TOML_PATH="$RUN_DIR/absent.toml" \
    THR_DASHBOARD_DOCUMENT_STORAGE_DIR="$RUN_DIR/documents" \
    RAG_MCP_ENABLED=false \
    THR_EXPECTED_SCHEMA_REVISION="${THR_EXPECTED_SCHEMA_REVISION:-}" \
    THR_EXPECTED_CODE_REVISION="${THR_EXPECTED_CODE_REVISION:-}" \
    uv run --no-project --isolated --python 3.12 --with "$WHEEL_PATH" python - <<'PY'
import json
import os
import sys
from pathlib import Path

import triple_hybrid_rag
from starlette.testclient import TestClient
from triple_hybrid_rag.agent_skill import read_agent_skill
from triple_hybrid_rag.capabilities import feature_completion_records
from triple_hybrid_rag.dashboard_server import create_app
from triple_hybrid_rag.evaluation.gate_binding import code_revision, schema_revision
from triple_hybrid_rag.migrations import database_resources, discover_migrations

module_path = Path(triple_hybrid_rag.__file__).resolve()
assert "site-packages" in str(module_path), str(module_path)
assert str(Path.cwd()) not in str(module_path), str(module_path)
assert read_agent_skill().startswith("---\nname: triple-hybrid-rag\n")
assert database_resources().joinpath("schema.sql").is_file()
assert len(discover_migrations()) >= 11

app = create_app()
with TestClient(app) as client:
    ui = client.get("/")
    assert ui.status_code == 200, ui.text[:200]
    assert "text/html" in ui.headers.get("content-type", "")
    assert client.get("/api/auth/me").status_code == 401
    schema = client.get("/openapi.json").json()
    assert "/v1/query" in schema["paths"]
    assert "/api/auth/login" in schema["paths"]

schema_fp = schema_revision()
code_fp = code_revision()
expected_schema = os.environ.get("THR_EXPECTED_SCHEMA_REVISION")
expected_code = os.environ.get("THR_EXPECTED_CODE_REVISION")
if expected_schema:
    assert schema_fp == expected_schema, (schema_fp, expected_schema)
if expected_code:
    assert code_fp == expected_code, (code_fp, expected_code)

print(json.dumps({
    "installed_outside_checkout": True,
    "module_path": str(module_path),
    "feature_count": len(feature_completion_records()),
    "migration_count": len(discover_migrations()),
    "ui_http_status": ui.status_code,
    "schema_revision": schema_fp,
    "code_revision": code_fp,
}, sort_keys=True))
PY
) 2>&1 | tee "$LOG_DIR/installed-wheel-outside-checkout.log"

echo "[4/5] Verify console entry points import from installed wheel"
(
  cd "$RUN_DIR"
  env -u PYTHONPATH \
    DATABASE_URL="$THR_WHEEL_TEST_DATABASE_URL" \
    RAG_CONFIG_TOML_PATH="$RUN_DIR/absent.toml" \
    RAG_MCP_ENABLED=false \
    uv run --no-project --isolated --python 3.12 --with "$WHEEL_PATH" python - <<'PY'
import importlib.metadata as metadata
scripts = metadata.entry_points(group="console_scripts")
required = {
    "thr": "triple_hybrid_rag.cli:main",
    "thr-dashboard": "triple_hybrid_rag.dev:main",
    "thr-mcp": "triple_hybrid_rag.mcp_server:main",
}
actual = {script.name: script.value for script in scripts if script.name in required}
assert actual == required, actual
print(actual)
PY
) 2>&1 | tee "$LOG_DIR/installed-entrypoints.log"

echo "[5/5] Done"
echo "Wheel: $WHEEL_PATH"
echo "Logs: $LOG_DIR"

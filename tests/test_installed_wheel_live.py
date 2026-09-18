"""Explicit isolated-wheel validation; no checkout imports or infrastructure bootstrap."""

from __future__ import annotations

import json
import os
import re
import subprocess
import zipfile
from pathlib import Path
from urllib.parse import urlparse

import pytest

from triple_hybrid_rag.evaluation.gate_binding import code_revision, schema_revision

pytestmark = [pytest.mark.integration, pytest.mark.slow]

_SECRET_ENV_NAMES = (
    "THR_WHEEL_TEST_DATABASE_URL",
    "THR_WHEEL_TEST_IDENTITY_DATABASE_URL",
)
_EXPECTED_DATABASE_ENV_NAME = "THR_WHEEL_TEST_EXPECTED_DATABASE"
_REQUIRED_LIVE_ENV_NAMES = (
    "THR_WHEEL_TEST_PATH",
    "THR_WHEEL_TEST_DATABASE_URL",
    "THR_WHEEL_TEST_IDENTITY_DATABASE_URL",
    _EXPECTED_DATABASE_ENV_NAME,
    "THR_WHEEL_TEST_CREDENTIALS_PATH",
    "THR_WHEEL_TEST_TENANT_A_DOCUMENT_BEACON",
    "THR_WHEEL_TEST_TENANT_B_DOCUMENT_BEACON",
)
_LOOPBACK_DSN_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def _wheel_live_opted_in() -> bool:
    return bool(os.environ.get("THR_WHEEL_TEST_PATH", "").strip())


def _required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if value:
        return value
    message = f"{name} is required for installed-wheel live validation"
    if _wheel_live_opted_in():
        pytest.fail(message)
    pytest.skip(message)


def _assert_loopback_expected_database_dsn(
    *, name: str, value: str, expected_database: str
) -> None:
    try:
        parsed = urlparse(value)
        hostname = parsed.hostname
        _ = parsed.port
    except ValueError:
        pytest.fail(f"{name} must be a valid PostgreSQL DSN")
    database = parsed.path.lstrip("/")
    if parsed.scheme not in {"postgresql", "postgres"}:
        pytest.fail(f"{name} must be a PostgreSQL DSN")
    if parsed.query:
        pytest.fail(f"{name} must not include query parameters")
    if hostname not in _LOOPBACK_DSN_HOSTS:
        pytest.fail(f"{name} must target loopback host for installed-wheel live validation")
    if database != expected_database:
        pytest.fail(f"{name} must target expected database {expected_database!r}")


def _required_live_env_values() -> dict[str, str]:
    env_values = {name: _required_env(name) for name in _REQUIRED_LIVE_ENV_NAMES}
    expected_database = env_values[_EXPECTED_DATABASE_ENV_NAME]
    if not expected_database.strip():
        pytest.fail(f"{_EXPECTED_DATABASE_ENV_NAME} must be non-empty")
    _assert_loopback_expected_database_dsn(
        name="THR_WHEEL_TEST_DATABASE_URL",
        value=env_values["THR_WHEEL_TEST_DATABASE_URL"],
        expected_database=expected_database,
    )
    _assert_loopback_expected_database_dsn(
        name="THR_WHEEL_TEST_IDENTITY_DATABASE_URL",
        value=env_values["THR_WHEEL_TEST_IDENTITY_DATABASE_URL"],
        expected_database=expected_database,
    )
    return env_values


def _redact_output(value: str) -> str:
    redacted = value
    for name in _SECRET_ENV_NAMES:
        secret = os.environ.get(name)
        if secret:
            redacted = redacted.replace(secret, f"<{name}:redacted>")
    redacted = re.sub(
        r"postgresql://([^:/@]+):([^@]+)@",
        r"postgresql://\1:<redacted>@",
        redacted,
    )
    return redacted


def _run_installed_python(
    *, wheel: Path, script: str, cwd: Path, env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "uv",
            "run",
            "--no-project",
            "--isolated",
            "--python",
            "3.12",
            "--with",
            str(wheel),
            "python",
            "-c",
            script,
        ],
        cwd=cwd,
        env=env,
        text=True,
        capture_output=True,
        timeout=120,
    )


def test_wheel_live_env_skips_when_wheel_path_is_not_configured(monkeypatch):
    monkeypatch.delenv("THR_WHEEL_TEST_PATH", raising=False)
    monkeypatch.delenv("THR_WHEEL_TEST_DATABASE_URL", raising=False)

    with pytest.raises(pytest.skip.Exception):
        _required_env("THR_WHEEL_TEST_DATABASE_URL")


def test_wheel_live_env_fails_when_wheel_opt_in_lacks_required_value(monkeypatch):
    monkeypatch.setenv("THR_WHEEL_TEST_PATH", "/tmp/fake-wheel.whl")
    monkeypatch.delenv("THR_WHEEL_TEST_DATABASE_URL", raising=False)

    with pytest.raises(pytest.fail.Exception):
        _required_env("THR_WHEEL_TEST_DATABASE_URL")


@pytest.mark.parametrize(
    "dsn,message",
    [
        ("postgresql://user:secret@db.example.invalid:5432/thr_wheel_test", "loopback host"),
        ("postgresql://user:secret@127.0.0.1:5432/wrong_db", "expected database"),
        ("mysql://user:secret@127.0.0.1:5432/thr_wheel_test", "PostgreSQL DSN"),
        (
            "postgresql://user:secret@127.0.0.1:5432/thr_wheel_test?host=db.example.invalid",
            "query parameters",
        ),
        ("postgresql://user:secret@[::1/thr_wheel_test", "valid PostgreSQL DSN"),
        ("postgresql://user:secret@127.0.0.1:notaport/thr_wheel_test", "valid PostgreSQL DSN"),
    ],
)
def test_wheel_live_dsn_guard_rejects_unsafe_targets_without_printing_secret(
    dsn: str, message: str
) -> None:
    with pytest.raises(pytest.fail.Exception) as exc_info:
        _assert_loopback_expected_database_dsn(
            name="THR_WHEEL_TEST_DATABASE_URL",
            value=dsn,
            expected_database="thr_wheel_test",
        )

    error = str(exc_info.value)
    assert message in error
    assert "secret" not in error


def test_wheel_live_dsn_guard_accepts_loopback_same_expected_database() -> None:
    for dsn in (
        "postgresql://user:secret@127.0.0.1:5432/thr_wheel_test",
        "postgres://user:secret@localhost:55439/thr_wheel_test",
    ):
        _assert_loopback_expected_database_dsn(
            name="THR_WHEEL_TEST_DATABASE_URL",
            value=dsn,
            expected_database="thr_wheel_test",
        )


def test_wheel_live_required_env_values_guard_runtime_and_identity_dsns(monkeypatch) -> None:
    values = {
        "THR_WHEEL_TEST_PATH": "/tmp/fake-wheel.whl",
        "THR_WHEEL_TEST_DATABASE_URL": "postgresql://runtime:secret@127.0.0.1:55439/thr_wheel_test",
        "THR_WHEEL_TEST_IDENTITY_DATABASE_URL": "postgresql://identity:secret@localhost:55439/thr_wheel_test",
        "THR_WHEEL_TEST_EXPECTED_DATABASE": "thr_wheel_test",
        "THR_WHEEL_TEST_CREDENTIALS_PATH": "/tmp/credentials.json",
        "THR_WHEEL_TEST_TENANT_A_DOCUMENT_BEACON": "beacon-a",
        "THR_WHEEL_TEST_TENANT_B_DOCUMENT_BEACON": "beacon-b",
    }
    for name, value in values.items():
        monkeypatch.setenv(name, value)

    assert _required_live_env_values() == values


def test_wheel_live_required_env_values_rejects_identity_database_mismatch(monkeypatch) -> None:
    values = {
        "THR_WHEEL_TEST_PATH": "/tmp/fake-wheel.whl",
        "THR_WHEEL_TEST_DATABASE_URL": "postgresql://runtime:secret@127.0.0.1:55439/thr_wheel_test",
        "THR_WHEEL_TEST_IDENTITY_DATABASE_URL": "postgresql://identity:secret@127.0.0.1:55439/other_db",
        "THR_WHEEL_TEST_EXPECTED_DATABASE": "thr_wheel_test",
        "THR_WHEEL_TEST_CREDENTIALS_PATH": "/tmp/credentials.json",
        "THR_WHEEL_TEST_TENANT_A_DOCUMENT_BEACON": "beacon-a",
        "THR_WHEEL_TEST_TENANT_B_DOCUMENT_BEACON": "beacon-b",
    }
    for name, value in values.items():
        monkeypatch.setenv(name, value)

    with pytest.raises(pytest.fail.Exception) as exc_info:
        _required_live_env_values()

    error = str(exc_info.value)
    assert "THR_WHEEL_TEST_IDENTITY_DATABASE_URL" in error
    assert "expected database" in error
    assert "secret" not in error


def test_wheel_contains_top_level_dashboard_backend_runtime_modules():
    wheel_path = os.environ.get("THR_WHEEL_TEST_PATH")
    if not wheel_path:
        pytest.skip("THR_WHEEL_TEST_PATH is required")
    wheel = Path(wheel_path).resolve(strict=True)
    backend_dir = Path("dashboard/backend")
    expected = sorted(f"{backend_dir.as_posix()}/{path.name}" for path in backend_dir.glob("*.py"))
    with zipfile.ZipFile(wheel) as archive:
        packaged = set(archive.namelist())
    missing = [name for name in expected if name not in packaged]
    assert not missing


def test_installed_operations_e2e_status_reports_missing_runner_script(tmp_path):
    wheel = Path(_required_env("THR_WHEEL_TEST_PATH")).resolve(strict=True)
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    script = r"""
import json
import subprocess
import sys
from pathlib import Path

import triple_hybrid_rag

module = str(Path(triple_hybrid_rag.__file__).resolve())
assert 'site-packages' in module, module
thr = Path(sys.executable).with_name('thr')
assert thr.is_file(), 'installed thr console script is unavailable'
result = subprocess.run(
    [thr, 'operations', 'e2e-status', '--group', 'ci', '--block-network'],
    text=True,
    capture_output=True,
    timeout=30,
)
assert result.returncode == 0, result.stderr + '\n' + result.stdout
payload = json.loads(result.stdout.strip().splitlines()[-1])
missing_paths = payload.get('missing_paths') or []
assert payload['command'] == 'e2e-status'
assert payload['status'] == 'pending'
assert payload['execution_state'] == 'not_run'
assert payload['executes_tests'] is False
assert payload['runner_ready'] is False
assert payload['executable_available'] is False
assert payload['available_groups'] == []
assert payload['test_paths'] == []
assert payload['pytest_command'] == []
assert payload['marker_expression'] == ''
assert len(missing_paths) == 1
assert missing_paths[0].endswith('scripts/run_test_group.py')
assert payload['dependency_unavailable'] == {
    'name': 'run_test_group',
    'path': missing_paths[0],
    'reason': 'scripts/run_test_group.py is not packaged with this installation',
}
assert 'traceback' not in json.dumps(payload).lower()
print(json.dumps({'installed_outside_checkout': True, 'operations_e2e_status': payload['status'],
                  'runner_ready': payload['runner_ready'], 'missing_runner_suffix': missing_paths[0].split('site-packages')[-1]}))
"""
    result = _run_installed_python(wheel=wheel, script=script, cwd=tmp_path, env=env)
    assert result.returncode == 0, _redact_output(result.stderr + "\n" + result.stdout)
    proof = json.loads(result.stdout.strip().splitlines()[-1])
    assert proof["installed_outside_checkout"]
    assert proof["operations_e2e_status"] == "pending"
    assert proof["runner_ready"] is False
    assert proof["missing_runner_suffix"].endswith("scripts/run_test_group.py")


def test_installed_dashboard_and_resources(tmp_path):
    env_values = _required_live_env_values()
    wheel = Path(env_values["THR_WHEEL_TEST_PATH"]).resolve(strict=True)
    credentials_path = Path(env_values["THR_WHEEL_TEST_CREDENTIALS_PATH"]).resolve(strict=True)
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.update(
        DATABASE_URL=env_values["THR_WHEEL_TEST_DATABASE_URL"],
        RAG_DATABASE_URL=env_values["THR_WHEEL_TEST_DATABASE_URL"],
        THR_AUTH_DATABASE_URL=env_values["THR_WHEEL_TEST_IDENTITY_DATABASE_URL"],
        RAG_CONFIG_TOML_PATH=str(tmp_path / "absent.toml"),
        THR_DASHBOARD_DOCUMENT_STORAGE_DIR=str(tmp_path / "documents"),
        RAG_MCP_ENABLED="false",
        THR_DASHBOARD_INGESTION_RECOVERY_TENANTS="",
        THR_WHEEL_TEST_CREDENTIALS_PATH=str(credentials_path),
        THR_WHEEL_TEST_TENANT_A_DOCUMENT_BEACON=env_values[
            "THR_WHEEL_TEST_TENANT_A_DOCUMENT_BEACON"
        ],
        THR_WHEEL_TEST_TENANT_B_DOCUMENT_BEACON=env_values[
            "THR_WHEEL_TEST_TENANT_B_DOCUMENT_BEACON"
        ],
    )
    env.setdefault("THR_EXPECTED_CODE_REVISION", code_revision())
    env.setdefault("THR_EXPECTED_SCHEMA_REVISION", schema_revision())
    script = r"""
import hashlib
import json
import os
import uuid
from pathlib import Path

import triple_hybrid_rag
from starlette.testclient import TestClient
from triple_hybrid_rag.agent_skill import read_agent_skill
from triple_hybrid_rag.capabilities import feature_completion_records
from triple_hybrid_rag.dashboard_server import create_app
from triple_hybrid_rag.evaluation import gate_binding
from triple_hybrid_rag.evaluation.gate_binding import code_revision, schema_revision
from triple_hybrid_rag.migrations import discover_migrations

module = str(Path(triple_hybrid_rag.__file__).resolve())
assert 'site-packages' in module, module
assert read_agent_skill().startswith('---\nname: triple-hybrid-rag\n')
credentials = json.loads(Path(os.environ['THR_WHEEL_TEST_CREDENTIALS_PATH']).read_text(encoding='utf-8'))
for key in ('email', 'password', 'tenant_a', 'tenant_b', 'user_id'):
    assert credentials.get(key), f'missing credential fixture key: {key}'
tenant_a = credentials['tenant_a']
tenant_b = credentials['tenant_b']
beacon_a = os.environ['THR_WHEEL_TEST_TENANT_A_DOCUMENT_BEACON']
beacon_b = os.environ['THR_WHEEL_TEST_TENANT_B_DOCUMENT_BEACON']
assert tenant_a != tenant_b
runtime_digests = gate_binding._runtime_file_digests(Path(triple_hybrid_rag.__file__).resolve().parent)
assert runtime_digests

app = create_app()
with TestClient(app) as client:
    ui = client.get('/')
    assert ui.status_code == 200 and 'text/html' in ui.headers['content-type']
    assert client.get('/api/auth/me').status_code == 401
    htmx_page = client.get(f'/htmx/?tenant_id={tenant_a}')
    htmx_asset = client.get('/htmx/static/htmx.min.js')
    search_asset = client.get('/htmx/static/search.js')
    assert htmx_page.status_code == 200
    assert 'src="/htmx/static/htmx.min.js"' in htmx_page.text
    assert 'src="/htmx/static/search.js"' in htmx_page.text
    assert htmx_asset.status_code == 200
    assert 'javascript' in htmx_asset.headers.get('content-type', '')
    assert hashlib.sha256(htmx_asset.content).hexdigest() == 'b3bdcf5c741897a53648b1207fff0469a0d61901429ba1f6e88f98ebd84e669e'
    assert search_asset.status_code == 200
    assert 'javascript' in search_asset.headers.get('content-type', '')
    assert b'htmx:beforeSwap' in search_asset.content

    login = client.post('/api/auth/login', json={'email': credentials['email'], 'password': credentials['password']})
    assert login.status_code == 200, login.text
    login_body = login.json()
    assert login_body['user']['email'] == credentials['email']
    tenant_ids = {item['id'] for item in login_body['tenants']}
    assert {tenant_a, tenant_b}.issubset(tenant_ids)

    me = client.get('/api/auth/me')
    assert me.status_code == 200, me.text
    assert me.json()['email'] == credentials['email']

    def fetch_document_routes(tenant_id):
        headers = {'X-Tenant-ID': tenant_id}
        v1 = client.get('/v1/documents', headers=headers)
        database = client.get('/api/database/documents?limit=200', headers=headers)
        assert v1.status_code == 200, v1.text
        assert database.status_code == 200, database.text
        v1_documents = v1.json()['documents']
        database_documents = database.json()['documents']
        v1_ids = {item['id'] for item in v1_documents}
        database_ids = {item['id'] for item in database_documents}
        assert v1_ids == database_ids
        assert len(v1_documents) == len(database_documents)
        v1_chunk_counts = {item['id']: item['chunk_count'] for item in v1_documents}
        database_chunk_counts = {item['id']: item['chunk_count'] for item in database_documents}
        assert v1_chunk_counts == database_chunk_counts
        return {'v1': v1_documents, 'database': database_documents, 'ids': v1_ids}

    docs_a = fetch_document_routes(tenant_a)
    docs_b = fetch_document_routes(tenant_b)
    documents_a = docs_a['v1']
    documents_b = docs_b['v1']
    assert any(beacon_a in json.dumps(item, sort_keys=True) for item in docs_a['v1']), docs_a
    assert any(beacon_a in json.dumps(item, sort_keys=True) for item in docs_a['database']), docs_a
    assert any(beacon_b in json.dumps(item, sort_keys=True) for item in docs_b['v1']), docs_b
    assert any(beacon_b in json.dumps(item, sort_keys=True) for item in docs_b['database']), docs_b
    assert not any(item.get('tenant_id') == tenant_a for item in documents_b), documents_b
    assert not any(beacon_a in json.dumps(item, sort_keys=True) for item in documents_b), documents_b
    assert not any(item.get('tenant_id') == tenant_b for item in documents_a), documents_a
    assert docs_a['ids'].isdisjoint(docs_b['ids'])

    current_before = client.get('/api/session/current')
    assert current_before.status_code == 200, current_before.text
    current_before_body = current_before.json()['session']
    assert current_before_body['metadata']['persistence'] == 'database'
    selected_b = client.patch('/api/session/current', json={'state': {'current_tenant': tenant_b}})
    assert selected_b.status_code == 200, selected_b.text
    assert selected_b.json()['session']['state']['current_tenant'] == tenant_b
    current_after = client.get('/api/session/current')
    assert current_after.status_code == 200, current_after.text
    assert current_after.json()['session']['state']['current_tenant'] == tenant_b
    unowned = client.patch(
        '/api/session/current',
        json={'state': {'current_tenant': f'unowned-{uuid.uuid4().hex}'}},
    )
    assert unowned.status_code == 403, unowned.text

    session_id = f"wheel-live-{uuid.uuid4().hex}"
    session_payload = {
        'session_id': session_id,
        'tenant_id': tenant_a,
        'subject_id': credentials['email'],
        'state': {'proof': 'installed-wheel-real-pg'},
        'metadata': {'source': 'tests/test_installed_wheel_live.py'},
    }
    created = client.post('/api/sessions', json=session_payload, headers={'X-Tenant-ID': tenant_a})
    assert created.status_code == 201, created.text
    created_session = created.json()['session']
    assert created_session['tenant_id'] == tenant_a
    assert created_session['metadata']['persistence'] == 'database'
    assert created_session['metadata']['persistence_degraded'] is False
    fetched_a = client.get(f'/api/sessions/{session_id}', headers={'X-Tenant-ID': tenant_a})
    assert fetched_a.status_code == 200, fetched_a.text
    assert fetched_a.json()['session']['state']['proof'] == 'installed-wheel-real-pg'
    fetched_b = client.get(f'/api/sessions/{session_id}', headers={'X-Tenant-ID': tenant_b})
    assert fetched_b.status_code == 404, fetched_b.text

    current_cookie = client.cookies.get('thr_session_id')
    assert current_cookie
    logout = client.post('/api/auth/logout')
    assert logout.status_code == 200, logout.text
    assert logout.json() == {'status': 'logged_out'}
    revoked_cookie_headers = {'Cookie': f'thr_session_id={current_cookie}'}
    me_after_logout = client.get('/api/auth/me', headers=revoked_cookie_headers)
    current_after_logout = client.get('/api/session/current', headers=revoked_cookie_headers)
    assert me_after_logout.status_code == 401, me_after_logout.text
    assert current_after_logout.status_code == 401, current_after_logout.text

schema_fp = schema_revision()
code_fp = code_revision()
assert len(schema_fp) == 64
assert len(code_fp) == 64
assert schema_fp == os.environ['THR_EXPECTED_SCHEMA_REVISION']
assert code_fp == os.environ['THR_EXPECTED_CODE_REVISION']
print(json.dumps({'installed_outside_checkout': True, 'migration_count': len(discover_migrations()),
                  'feature_count': len(feature_completion_records()), 'ui_http_status': ui.status_code,
                  'authenticated_tenant_count': len(tenant_ids), 'tenant_a_document_count': len(documents_a),
                  'tenant_b_document_count': len(documents_b), 'session_persistence': created_session['metadata']['persistence'],
                  'logout_status': logout.status_code, 'revoked_me_status': me_after_logout.status_code,
                  'revoked_current_status': current_after_logout.status_code,
                  'htmx_sha256': hashlib.sha256(htmx_asset.content).hexdigest(),
                  'search_asset_bytes': len(search_asset.content), 'runtime_digest_count': len(runtime_digests),
                  'schema_revision': schema_fp, 'code_revision': code_fp}))
"""
    result = _run_installed_python(wheel=wheel, script=script, cwd=tmp_path, env=env)
    assert result.returncode == 0, _redact_output(result.stderr + "\n" + result.stdout)
    proof = json.loads(result.stdout.strip().splitlines()[-1])
    assert proof["installed_outside_checkout"]
    assert proof["feature_count"] == 166
    assert proof["migration_count"] >= 11
    assert proof["authenticated_tenant_count"] >= 2
    assert proof["tenant_a_document_count"] >= 1
    assert proof["tenant_b_document_count"] >= 1
    assert proof["session_persistence"] == "database"
    assert proof["logout_status"] == 200
    assert proof["revoked_me_status"] == 401
    assert proof["revoked_current_status"] == 401
    assert (
        proof["htmx_sha256"] == "b3bdcf5c741897a53648b1207fff0469a0d61901429ba1f6e88f98ebd84e669e"
    )
    assert proof["search_asset_bytes"] > 0
    assert proof["runtime_digest_count"] > 0
    assert len(proof["schema_revision"]) == 64
    assert len(proof["code_revision"]) == 64


def test_installed_dashboard_invalid_database_url_fails_public_api_checks(tmp_path):
    wheel = Path(_required_env("THR_WHEEL_TEST_PATH")).resolve(strict=True)
    credentials_path = Path(_required_env("THR_WHEEL_TEST_CREDENTIALS_PATH")).resolve(strict=True)
    invalid_dsn = "postgresql://thr_invalid:redacted@127.0.0.1:1/thr_invalid"
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.update(
        DATABASE_URL=invalid_dsn,
        RAG_DATABASE_URL=invalid_dsn,
        THR_AUTH_DATABASE_URL=invalid_dsn,
        RAG_CONFIG_TOML_PATH=str(tmp_path / "absent.toml"),
        THR_DASHBOARD_DOCUMENT_STORAGE_DIR=str(tmp_path / "documents"),
        RAG_MCP_ENABLED="false",
        THR_DASHBOARD_INGESTION_RECOVERY_TENANTS="",
        THR_WHEEL_TEST_CREDENTIALS_PATH=str(credentials_path),
    )
    script = r"""
import json
import os
from pathlib import Path

import triple_hybrid_rag
from starlette.testclient import TestClient
from triple_hybrid_rag.dashboard_server import create_app

module = str(Path(triple_hybrid_rag.__file__).resolve())
assert 'site-packages' in module, module
credentials = json.loads(Path(os.environ['THR_WHEEL_TEST_CREDENTIALS_PATH']).read_text(encoding='utf-8'))
app = create_app()
with TestClient(app, raise_server_exceptions=False) as client:
    ui = client.get('/')
    login = client.post('/api/auth/login', json={'email': credentials['email'], 'password': credentials['password']})
    api_documents = client.get('/api/database/documents', headers={'Cookie': 'thr_session_id=invalid-session', 'X-Tenant-ID': credentials['tenant_a']})
    v1_documents = client.get('/v1/documents', headers={'Cookie': 'thr_session_id=invalid-session', 'X-Tenant-ID': credentials['tenant_a']})
assert ui.status_code == 200
assert login.status_code == 503, login.text
assert api_documents.status_code == 503, api_documents.text
assert v1_documents.status_code == 503, v1_documents.text
print(json.dumps({'installed_outside_checkout': True, 'ui_http_status': ui.status_code,
                  'login_status': login.status_code, 'api_documents_status': api_documents.status_code,
                  'v1_documents_status': v1_documents.status_code}))
"""
    result = _run_installed_python(wheel=wheel, script=script, cwd=tmp_path, env=env)
    assert result.returncode == 0, _redact_output(result.stderr + "\n" + result.stdout)
    proof = json.loads(result.stdout.strip().splitlines()[-1])
    assert proof == {
        "installed_outside_checkout": True,
        "ui_http_status": 200,
        "login_status": 503,
        "api_documents_status": 503,
        "v1_documents_status": 503,
    }

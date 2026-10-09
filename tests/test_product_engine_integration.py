import json
import os
import shutil
import socket
import subprocess
import sys
import time
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = ROOT / "backend"
DEFAULT_ENGINE_ROOT = ROOT.parent / "hermes-call-engine"

POSTGRES_IMAGE = "postgres:16-alpine"
ENGINE_TOKEN = "product-engine-integration-token"
RUNTIME_TOKEN = "product-runtime-integration-token"
DEMO_EMAIL = "admin@demo.opencall.example.com"
DEMO_PASSWORD = "DemoVoiceAgent#2026"
DEMO_ESTABLISHMENT_ID = "demo_est_aurora"
DEMO_AGENT_ID = "demo_agent_lia"
DEMO_AGENT_VERSION_ID = "demo_agent_lia_v1"


@dataclass(frozen=True)
class _Stack:
    product_base_url: str
    engine_base_url: str


@dataclass(frozen=True)
class _Harness:
    stack: _Stack
    product_db_url: str
    engine_db_url: str
    backend_python: Path
    product_env_overrides: dict[str, str]


def test_product_outbound_reaches_real_engine_fake_provider(tmp_path: Path) -> None:
    """Opt-in product-to-engine HTTP smoke with only loopback and fake/local providers.

    The normal root suite skips this test. When opted in, it launches the product
    control-plane and sibling OpenCall Engine as real uvicorn processes, backed by
    isolated Postgres databases in one owned, pre-cached local Postgres container.
    """

    with _running_integration_harness(tmp_path) as harness:
        stack = harness.stack

        _wait_json(stack.engine_base_url + "/healthz", expected_status=200)
        engine_ready = _wait_json(stack.engine_base_url + "/readyz", expected_status=200)
        assert engine_ready["status"] == "ready"

        _wait_json(stack.product_base_url + "/healthz", expected_status=200)
        product_ready = _wait_json(stack.product_base_url + "/readyz", expected_status=200)
        assert product_ready == {"status": "ready", "issues": []}

        _assert_engine_auth_rejects(stack.engine_base_url)
        _assert_product_auth_rejects(stack.product_base_url)

        token = _login_product(stack.product_base_url)
        first = _start_product_outbound_fake(stack.product_base_url, token)
        assert first["provider"] == "fake"
        assert first["channel"] == "pstn"
        assert first["provider_call_sid"] is None
        assert first["outbound_dispatch_status"] == "dispatched"

        second = _start_product_outbound_fake(
            stack.product_base_url,
            token,
            expected_status=200,
        )
        assert second == first

        engine_call_id = first["engine_call_id"]
        assert isinstance(engine_call_id, str) and engine_call_id

        engine_resource = _get_json(
            f"{stack.engine_base_url}/v1/calls/{engine_call_id}",
            headers={
                "Authorization": f"Bearer {ENGINE_TOKEN}",
                "X-OpenCall-Contract-Version": "1",
            },
        )
        assert engine_resource["provider"] == "fake"
        assert engine_resource["provider_call_sid"] is None
        assert engine_resource["product_call_id"] == first["product_call_id"]
        assert engine_resource["metadata"]["provider"] == "fake"
        assert engine_resource["metadata"]["channel"] == "pstn"

        engine_events = _get_json(
            f"{stack.engine_base_url}/v1/calls/{engine_call_id}/events",
            headers={"Authorization": f"Bearer {ENGINE_TOKEN}"},
            params={"after_sequence": 0},
        )
        assert len(engine_events["items"]) == 1
        created_event = engine_events["items"][0]
        assert created_event["event_type"] == "call.created"
        assert created_event["provider"] == "fake"

        ingest = _post_json(
            stack.product_base_url + "/api/v1/ingest/call-events",
            headers={"Authorization": f"Bearer {ENGINE_TOKEN}"},
            payload=created_event,
            expected_status=202,
        )
        assert ingest["engine_call_id"] == engine_call_id
        assert ingest["projected_events"] in {0, 1}

        replay = _post_json(
            f"{stack.product_base_url}/api/v1/ingest/call-events/{engine_call_id}/replay",
            headers={"Authorization": f"Bearer {ENGINE_TOKEN}"},
            payload={},
            expected_status=202,
        )
        assert replay["status"] == "replayed"
        assert replay["engine_call_id"] == engine_call_id

        product_after_replay = _get_json(
            f"{stack.product_base_url}/api/v1/calls/{first['call_id']}",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert product_after_replay["engine_call_id"] == engine_call_id
        assert product_after_replay["provider"] == "fake"
        assert product_after_replay["channel"] == "pstn"
        assert product_after_replay["outbound_dispatch_status"] == "dispatched"


def test_campaign_worker_tick_reaches_real_engine_fake_provider(tmp_path: Path) -> None:
    campaign_phones = ["+5511999990201", "+5511999990202", "+5511999990203"]
    cancel_phone = "+5511999990204"
    lead_source = f"product_engine_campaign_{uuid4().hex[:12]}"
    cancel_source = f"product_engine_cancel_{uuid4().hex[:12]}"
    env_overrides = _campaign_env_overrides([*campaign_phones, cancel_phone])

    with _running_integration_harness(tmp_path, product_env_overrides=env_overrides) as harness:
        stack = harness.stack
        _wait_json(stack.engine_base_url + "/readyz", expected_status=200)
        _wait_json(stack.product_base_url + "/readyz", expected_status=200)
        token = _login_product(stack.product_base_url)

        for index, phone in enumerate(campaign_phones, start=1):
            _create_lead(
                stack.product_base_url,
                token,
                phone=phone,
                source=lead_source,
                index=index,
            )
        leads = _list_leads(stack.product_base_url, token, lead_source)
        assert {lead["phone_e164"] for lead in leads["items"]} == set(campaign_phones)

        campaign = _create_campaign(stack.product_base_url, token, lead_source)
        campaign_id = str(campaign["id"])
        assert campaign["status"] == "created"
        assert campaign["provider"] == "fake"
        assert campaign["channel"] == "pstn"

        started = _campaign_action(stack.product_base_url, token, campaign_id, "start")
        assert started["status"] == "running"
        assert started["total_leads"] == len(campaign_phones)

        paused = _campaign_action(stack.product_base_url, token, campaign_id, "pause")
        assert paused["status"] == "paused"
        paused_tick = _run_campaign_tick(harness, tmp_path)
        assert paused_tick["dispatched"] == 0
        assert _campaign_call_rows(harness, tmp_path, campaign_id) == []

        resumed = _campaign_action(stack.product_base_url, token, campaign_id, "resume")
        assert resumed["status"] == "running"
        first_tick = _run_campaign_tick(harness, tmp_path)
        assert first_tick["leased"] == 1
        assert first_tick["dispatched"] == 1
        first_call = _single_new_call(harness, tmp_path, campaign_id, expected_count=1)
        assert first_call["status"] == "queued"
        assert first_call["outbound_dispatch_status"] == "dispatched"

        concurrent_tick = _run_campaign_tick(harness, tmp_path)
        assert concurrent_tick["leased"] == 0
        assert concurrent_tick["dispatched"] == 0
        assert len(_campaign_call_rows(harness, tmp_path, campaign_id)) == 1

        _end_and_project_engine_call(stack, token, first_call)
        second_tick = _run_campaign_tick(harness, tmp_path)
        assert second_tick["leased"] == 1
        assert second_tick["dispatched"] == 1
        second_call = _single_new_call(harness, tmp_path, campaign_id, expected_count=2)
        assert second_call["id"] != first_call["id"]

        _end_and_project_engine_call(stack, token, second_call)
        rate_tick = _run_campaign_tick(harness, tmp_path)
        assert rate_tick["leased"] == 0
        assert rate_tick["dispatched"] == 0
        assert len(_campaign_call_rows(harness, tmp_path, campaign_id)) == 2

        cancelled = _campaign_action(stack.product_base_url, token, campaign_id, "cancel")
        assert cancelled["status"] == "cancelled"
        statuses = _campaign_enrollment_statuses(harness, tmp_path, campaign_id)
        assert statuses == ["skipped", "skipped", "skipped"]
        post_cancel_tick = _run_campaign_tick(harness, tmp_path)
        assert post_cancel_tick["leased"] == 0
        assert post_cancel_tick["dispatched"] == 0
        assert len(_campaign_call_rows(harness, tmp_path, campaign_id)) == 2

        _create_lead(
            stack.product_base_url,
            token,
            phone=cancel_phone,
            source=cancel_source,
            index=1,
        )
        cancel_campaign = _create_campaign(stack.product_base_url, token, cancel_source)
        cancel_campaign_id = str(cancel_campaign["id"])
        _campaign_action(stack.product_base_url, token, cancel_campaign_id, "start")
        active_tick = _run_campaign_tick(harness, tmp_path)
        assert active_tick["dispatched"] == 1
        active_call = _single_new_call(harness, tmp_path, cancel_campaign_id, expected_count=1)

        _campaign_action(stack.product_base_url, token, cancel_campaign_id, "cancel")
        product_active = _get_json(
            f"{stack.product_base_url}/api/v1/calls/{active_call['id']}",
            headers={"Authorization": f"Bearer {token}"},
        )
        engine_active = _engine_call_resource(stack, str(active_call["engine_call_id"]))
        assert product_active["status"] == "queued"
        assert engine_active["status"] in {"created", "dialing"}
        active_cancel_tick = _run_campaign_tick(harness, tmp_path)
        assert active_cancel_tick["leased"] == 0
        assert active_cancel_tick["dispatched"] == 0
        assert len(_campaign_call_rows(harness, tmp_path, cancel_campaign_id)) == 1


def test_opted_in_missing_python_executable_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    missing_python = ROOT / ".missing-product-engine-integration-python"
    monkeypatch.setenv("OPENCALL_PYTHON", str(missing_python))

    with pytest.raises(pytest.fail.Exception, match="OPENCALL_PYTHON executable not found"):
        _executable_from_env("OPENCALL_PYTHON", DEFAULT_ENGINE_ROOT / ".venv/bin/python")


def test_opted_in_missing_cached_postgres_image_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: "/usr/bin/docker" if name == "docker" else None,
    )

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=args[0], returncode=1, stdout="", stderr="missing")

    monkeypatch.setattr(subprocess, "run", fake_run)

    with pytest.raises(pytest.fail.Exception, match="postgres:16-alpine is not cached locally"):
        _require_cached_postgres_image()


def test_partial_process_startup_stops_first_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_process = _FakeProcess()
    popen_calls = 0

    def fake_popen(*args: object, **kwargs: object) -> _FakeProcess:
        nonlocal popen_calls
        popen_calls += 1
        if popen_calls == 1:
            return first_process
        raise OSError("second process failed")

    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    with pytest.raises(OSError, match="second process failed"):
        with _processes(
            tmp_path=tmp_path,
            engine_root=DEFAULT_ENGINE_ROOT,
            engine_python=Path("/usr/bin/python3"),
            backend_python=Path("/usr/bin/python3"),
            product_port=12345,
            engine_port=12346,
            product_db_url="postgresql+asyncpg://postgres:pw@127.0.0.1:1/product",
            engine_db_url="postgresql+asyncpg://postgres:pw@127.0.0.1:1/engine",
        ):
            pass

    assert first_process.terminated
    assert first_process.communicated


def test_postgres_readiness_requires_final_tcp_sql_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cleaned: list[str] = []
    tcp_probes: list[list[str]] = []
    module = sys.modules[__name__]
    monkeypatch.setattr(module, "_run_checked", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "_cleanup_postgres_container", cleaned.append)
    monkeypatch.setattr(time, "sleep", lambda delay: None)

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        # The image's temporary socket-only server can report pg_isready success.
        if "psql" not in command:
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
        assert command[command.index("-h") + 1] == "127.0.0.1"
        assert "SELECT 1" in command
        tcp_probes.append(command)
        if len(tcp_probes) == 1:
            return subprocess.CompletedProcess(command, 1, stdout="", stderr="starting")
        output = "1\n" if len(tcp_probes) == 3 else ""
        return subprocess.CompletedProcess(command, 0, stdout=output, stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    with _postgres_container() as postgres:
        assert len(tcp_probes) == 3
        assert cleaned == []
    assert cleaned == [postgres.container_name]


def test_postgres_readiness_retries_transient_probe_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cleaned: list[str] = []
    probe_count = 0
    module = sys.modules[__name__]
    monkeypatch.setattr(module, "_run_checked", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "_cleanup_postgres_container", cleaned.append)
    monkeypatch.setattr(time, "sleep", lambda delay: None)

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        nonlocal probe_count
        probe_count += 1
        if probe_count == 1:
            raise subprocess.TimeoutExpired(command, timeout=5)
        return subprocess.CompletedProcess(command, 0, stdout="1\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    with _postgres_container() as postgres:
        assert probe_count == 2
    assert cleaned == [postgres.container_name]


def test_postgres_readiness_timeout_is_bounded_and_cleans_owned_container(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cleaned: list[str] = []
    elapsed = 0.0
    probe_count = 0
    module = sys.modules[__name__]
    monkeypatch.setattr(module, "_run_checked", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "_cleanup_postgres_container", cleaned.append)
    monkeypatch.setattr(time, "monotonic", lambda: elapsed)

    def fake_sleep(delay: float) -> None:
        nonlocal elapsed
        elapsed += delay

    def fake_run(
        command: list[str], *, timeout: float, **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        nonlocal elapsed, probe_count
        assert 0 < timeout <= 5
        elapsed += timeout
        probe_count += 1
        raise subprocess.TimeoutExpired(command, timeout=timeout)

    monkeypatch.setattr(time, "sleep", fake_sleep)
    monkeypatch.setattr(subprocess, "run", fake_run)

    with pytest.raises(pytest.fail.Exception, match="postgres container did not become ready"):
        with _postgres_container():
            pytest.fail("unready PostgreSQL must not be yielded")

    assert elapsed == 45
    assert 1 < probe_count <= 9
    assert len(cleaned) == 1
    assert cleaned[0].startswith("product-engine-it-pg-")


class _FakeProcess:
    terminated = False
    communicated = False
    killed = False

    def poll(self) -> None:
        return None

    def terminate(self) -> None:
        self.terminated = True

    def communicate(self, timeout: int) -> tuple[str, str]:
        self.communicated = True
        return "", ""

    def kill(self) -> None:
        self.killed = True


@contextmanager
def _running_integration_harness(
    tmp_path: Path,
    *,
    product_env_overrides: dict[str, str] | None = None,
) -> Iterator[_Harness]:
    if os.environ.get("RUN_PRODUCT_ENGINE_INTEGRATION") != "1":
        pytest.skip("set RUN_PRODUCT_ENGINE_INTEGRATION=1 to run product-engine integration")

    engine_root = _engine_root()
    engine_python = _executable_from_env("OPENCALL_PYTHON", engine_root / ".venv/bin/python")
    backend_python = _executable_from_env("BACKEND_PYTHON", BACKEND_ROOT / ".venv/bin/python")
    _require_cached_postgres_image()

    product_port = _unused_loopback_port()
    engine_port = _unused_loopback_port()
    overrides = dict(product_env_overrides or {})

    with _postgres_container() as postgres:
        product_db = f"product_{uuid4().hex}"
        engine_db = f"engine_{uuid4().hex}"
        _create_database(postgres.container_name, product_db)
        _create_database(postgres.container_name, engine_db)

        product_db_url = postgres.database_url(product_db)
        engine_db_url = postgres.database_url(engine_db)
        engine_base_url = f"http://127.0.0.1:{engine_port}"
        product_base_url = f"http://127.0.0.1:{product_port}"

        _run_migration(
            python=engine_python,
            cwd=tmp_path,
            repo_root=engine_root,
            module_path=engine_root / "src",
            database_url=engine_db_url,
            script_location=engine_root / "alembic",
        )
        _run_migration(
            python=backend_python,
            cwd=tmp_path,
            repo_root=BACKEND_ROOT,
            module_path=BACKEND_ROOT / "src",
            database_url=product_db_url,
            script_location=BACKEND_ROOT / "src/control_plane/migrations",
        )
        _seed_product_demo(
            python=backend_python,
            tmp_path=tmp_path,
            database_url=product_db_url,
        )

        with _processes(
            tmp_path=tmp_path,
            engine_root=engine_root,
            engine_python=engine_python,
            backend_python=backend_python,
            product_port=product_port,
            engine_port=engine_port,
            product_db_url=product_db_url,
            engine_db_url=engine_db_url,
            product_env_overrides=overrides,
        ) as stack:
            assert stack == _Stack(
                product_base_url=product_base_url,
                engine_base_url=engine_base_url,
            )
            yield _Harness(
                stack=stack,
                product_db_url=product_db_url,
                engine_db_url=engine_db_url,
                backend_python=backend_python,
                product_env_overrides=overrides,
            )


@dataclass(frozen=True)
class _Postgres:
    container_name: str
    port: int
    password: str

    def database_url(self, database: str) -> str:
        return f"postgresql+asyncpg://postgres:{self.password}@127.0.0.1:{self.port}/{database}"


def _engine_root() -> Path:
    return Path(os.environ.get("OPENCALL_ROOT", str(DEFAULT_ENGINE_ROOT))).resolve()


def _executable_from_env(env_name: str, default: Path) -> Path:
    path = Path(os.environ.get(env_name, str(default))).expanduser()
    if not path.is_absolute():
        path = (ROOT / path).absolute()
    if not path.is_file() or not os.access(path, os.X_OK):
        pytest.fail(f"{env_name or default.name} executable not found: {path}")
    return path


def _require_cached_postgres_image() -> None:
    if shutil.which("docker") is None:
        pytest.fail("docker CLI is required for the opt-in integration test")
    result = subprocess.run(
        ["docker", "image", "inspect", POSTGRES_IMAGE],
        text=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        timeout=10,
        check=False,
    )
    if result.returncode != 0:
        pytest.fail(f"{POSTGRES_IMAGE} is not cached locally; refusing to pull images")


def _unused_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _run_checked(
    args: list[str],
    *,
    cwd: Path,
    env: dict[str, str] | None = None,
    timeout: int = 60,
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        args,
        cwd=cwd,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        check=False,
    )
    if result.returncode != 0:
        pytest.fail(
            "command failed\n"
            f"args={args!r}\n"
            f"stdout={result.stdout[-4000:]}\n"
            f"stderr={result.stderr[-4000:]}"
        )
    return result


def _base_env(*, module_path: Path, database_url: str) -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": str(module_path),
        "PYTHONUNBUFFERED": "1",
        "APP_ENV": "development",
        "DATABASE_URL": database_url,
        "API_BEARER_TOKEN": ENGINE_TOKEN,
        "CALL_ENGINE_SERVICE_BEARER_TOKEN": ENGINE_TOKEN,
        "RUNTIME_SERVICE_BEARER_TOKEN": RUNTIME_TOKEN,
        "SECRET_KEY": "product-engine-integration-secret-key-0001",
        "JWT_SECRET_KEY": "product-engine-integration-jwt-secret-0001",
        "CORS_ORIGINS": "http://127.0.0.1",
        "REDIS_URL": "",
        "POST_CALL_MODE": "disabled",
        "OPENAI_API_KEY": "",
        "TWILIO_ACCOUNT_SID": "",
        "TWILIO_AUTH_TOKEN": "",
        "TWILIO_FROM_NUMBER": "",
        "SUPABASE_URL": "",
        "SUPABASE_SERVICE_ROLE_KEY": "",
    }


def _engine_env(*, engine_root: Path, database_url: str, port: int) -> dict[str, str]:
    env = _base_env(module_path=engine_root / "src", database_url=database_url)
    env.update(
        {
            "APP_ENV": "test",
            "API_BEARER_TOKEN": ENGINE_TOKEN,
            "PUBLIC_BASE_URL": f"http://127.0.0.1:{port}",
            "HTTP_HOST": "127.0.0.1",
            "HTTP_PORT": str(port),
            "CONVERSATION_AGENT_PROVIDER": "local",
            "PIPECAT_ENABLED": "false",
            "WARMUP_ENABLED": "false",
            "NGROK_ENABLED": "false",
            "OUTBOUND_CALLS_ENABLED": "true",
            "EMERGENCY_KILL_SWITCH_ENABLED": "false",
            "ABUSE_LIVE_CALL_APPROVAL_REQUIRED": "false",
            "ABUSE_LIVE_CALL_APPROVED": "false",
            "ABUSE_RATE_LIMIT_PER_MINUTE": "0",
            "ABUSE_MAX_CONCURRENT_OUTBOUND_CALLS": "0",
            "ABUSE_DESTINATION_ALLOWLIST": "[]",
            "ABUSE_DESTINATION_DENYLIST": "[]",
            "META_WHATSAPP_CALLING_ENABLED": "false",
            "RECORDING_ENABLED": "false",
            "AUTO_DOWNLOAD_RECORDINGS": "false",
            "RUNTIME_TOOLS_ENABLED": "false",
            "CONTROL_PLANE_INGEST_URL": "",
            "CONTROL_PLANE_SERVICE_TOKEN": "",
            "CONTROL_PLANE_TOOL_GATEWAY_BASE_URL": "",
            "CONTROL_PLANE_TOOL_GATEWAY_TOKEN": "",
            "PRIVACY_RETENTION_INTERVAL_HOURS": "0",
            "PROMETHEUS_METRICS_ENABLED": "false",
            "OTEL_TRACING_ENABLED": "false",
        }
    )
    return env


def _product_env(
    *,
    database_url: str,
    engine_base_url: str,
    port: int,
    overrides: dict[str, str] | None = None,
) -> dict[str, str]:
    env = _base_env(module_path=BACKEND_ROOT / "src", database_url=database_url)
    env.update(
        {
            "HOST": "127.0.0.1",
            "PORT": str(port),
            "CALL_ENGINE_MODE": "http",
            "CALL_ENGINE_BASE_URL": engine_base_url,
            "CALL_ENGINE_SERVICE_BEARER_TOKEN": ENGINE_TOKEN,
            "RUNTIME_SERVICE_BEARER_TOKEN": RUNTIME_TOKEN,
            "POST_CALL_MODE": "disabled",
            "LEGACY_TWILIO_WEBHOOKS_ENABLED": "false",
            "TWILIO_VALIDATE_SIGNATURE": "true",
            "TWILIO_SIGNATURE_BYPASS": "false",
            "CRM_TOOLS_READ_ENABLED": "false",
            "CRM_TOOLS_WRITE_ENABLED": "false",
            "TOOL_GATEWAY_SERVICE_TOKEN": "",
            "CAMPAIGN_DIALER_ENABLED": "false",
            "CAMPAIGN_LIVE_APPROVED": "false",
            "OPERATOR_HANDOFF_ENABLED": "false",
            "WHATSAPP_PERMISSION_REQUESTS_ENABLED": "false",
        }
    )
    if overrides:
        env.update(overrides)
    return env


def _run_migration(
    *,
    python: Path,
    cwd: Path,
    repo_root: Path,
    module_path: Path,
    database_url: str,
    script_location: Path,
) -> None:
    script = (
        "from alembic import command\n"
        "from alembic.config import Config\n"
        f"config = Config({str(repo_root / 'alembic.ini')!r})\n"
        f"config.set_main_option('script_location', {str(script_location)!r})\n"
        "command.upgrade(config, 'head')\n"
    )
    env = _base_env(module_path=module_path, database_url=database_url)
    _run_checked([str(python), "-c", script], cwd=cwd, env=env, timeout=120)


def _seed_product_demo(*, python: Path, tmp_path: Path, database_url: str) -> None:
    env = _product_env(
        database_url=database_url,
        engine_base_url="http://127.0.0.1:1",
        port=1,
    )
    _run_checked(
        [
            str(python),
            "-m",
            "control_plane.demo.cli",
            "seed",
            "--database-url",
            database_url,
        ],
        cwd=tmp_path,
        env=env,
        timeout=120,
    )


@contextmanager
def _postgres_container() -> Iterator[_Postgres]:
    port = _unused_loopback_port()
    name = f"product-engine-it-pg-{uuid4().hex[:12]}"
    password = f"pg_{uuid4().hex}"
    try:
        _run_checked(
            [
                "docker",
                "run",
                "-d",
                "--name",
                name,
                "-e",
                "POSTGRES_USER=postgres",
                "-e",
                f"POSTGRES_PASSWORD={password}",
                "-e",
                "POSTGRES_DB=postgres",
                "-p",
                f"127.0.0.1:{port}:5432",
                "--pull",
                "never",
                POSTGRES_IMAGE,
            ],
            cwd=ROOT,
            timeout=30,
        )
        deadline = time.monotonic() + 45
        last_error = "no readiness response"
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                pytest.fail(f"postgres container did not become ready: {last_error}")
            try:
                # The image first starts a temporary socket-only server. Require
                # SQL over TCP so initialization shutdown cannot race database creation.
                ready = subprocess.run(
                    [
                        "docker", "exec", "-e", f"PGPASSWORD={password}", name,
                        "psql", "-h", "127.0.0.1", "-U", "postgres", "-d", "postgres",
                        "-v", "ON_ERROR_STOP=1", "-At", "-c", "SELECT 1",
                    ],
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=min(5, remaining),
                    check=False,
                )
            except subprocess.TimeoutExpired:
                last_error = "TCP SQL readiness probe timed out"
            else:
                if ready.returncode == 0 and ready.stdout.strip() == "1":
                    break
                last_error = ready.stderr.strip() or "TCP SQL probe did not return 1"
            time.sleep(min(0.5, max(0, deadline - time.monotonic())))
        yield _Postgres(container_name=name, port=port, password=password)
    finally:
        _cleanup_postgres_container(name)


def _cleanup_postgres_container(name: str) -> None:
    cleanup_error: str | None = None
    try:
        result = subprocess.run(
            ["docker", "rm", "-f", "-v", name],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=20,
            check=False,
        )
        if result.returncode != 0:
            cleanup_error = result.stderr or result.stdout or f"exit code {result.returncode}"
    except Exception as exc:
        cleanup_error = repr(exc)
    if cleanup_error is None:
        return

    message = f"failed to remove postgres container {name}: {cleanup_error}"
    if sys.exc_info()[0] is None:
        pytest.fail(message)
    warnings.warn(message, ResourceWarning, stacklevel=2)


def _create_database(container_name: str, database: str) -> None:
    _run_checked(
        [
            "docker",
            "exec",
            container_name,
            "psql",
            "-U",
            "postgres",
            "-d",
            "postgres",
            "-v",
            "ON_ERROR_STOP=1",
            "-c",
            f'CREATE DATABASE "{database}"',
        ],
        cwd=ROOT,
        timeout=20,
    )


@contextmanager
def _processes(
    *,
    tmp_path: Path,
    engine_root: Path,
    engine_python: Path,
    backend_python: Path,
    product_port: int,
    engine_port: int,
    product_db_url: str,
    engine_db_url: str,
    product_env_overrides: dict[str, str] | None = None,
) -> Iterator[_Stack]:
    engine_base_url = f"http://127.0.0.1:{engine_port}"
    product_base_url = f"http://127.0.0.1:{product_port}"
    processes: list[subprocess.Popen[str]] = []
    log_files = []
    try:
        engine_log = (tmp_path / "opencall-engine.log").open("w", encoding="utf-8")
        log_files.append(engine_log)
        processes.append(
            subprocess.Popen(
                [
                    str(engine_python),
                    "-m",
                    "uvicorn",
                    "--app-dir",
                    str(engine_root / "src"),
                    "opencall_engine.app:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(engine_port),
                ],
                cwd=tmp_path,
                env=_engine_env(
                    engine_root=engine_root,
                    database_url=engine_db_url,
                    port=engine_port,
                ),
                stdout=engine_log,
                stderr=subprocess.STDOUT,
                text=True,
            )
        )
        product_log = (tmp_path / "control-plane.log").open("w", encoding="utf-8")
        log_files.append(product_log)
        processes.append(
            subprocess.Popen(
                [
                    str(backend_python),
                    "-m",
                    "uvicorn",
                    "--app-dir",
                    str(BACKEND_ROOT / "src"),
                    "control_plane.app:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(product_port),
                ],
                cwd=tmp_path,
                env=_product_env(
                    database_url=product_db_url,
                    engine_base_url=engine_base_url,
                    port=product_port,
                    overrides=product_env_overrides,
                ),
                stdout=product_log,
                stderr=subprocess.STDOUT,
                text=True,
            )
        )
        yield _Stack(product_base_url=product_base_url, engine_base_url=engine_base_url)
    finally:
        for process in reversed(processes):
            _stop_process(process)
        for log_file in log_files:
            log_file.close()


def _stop_process(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.communicate(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate(timeout=10)


def _wait_json(
    url: str,
    *,
    expected_status: int,
    timeout_seconds: float = 45.0,
) -> dict[str, object]:
    deadline = time.monotonic() + timeout_seconds
    last_error = ""
    while time.monotonic() < deadline:
        try:
            with httpx.Client(timeout=2.0, trust_env=False) as client:
                response = client.get(url)
            if response.status_code == expected_status:
                return dict(response.json())
            last_error = f"HTTP {response.status_code}: {response.text[:500]}"
        except Exception as exc:
            last_error = repr(exc)
        time.sleep(0.5)
    pytest.fail(f"{url} did not return HTTP {expected_status}: {last_error}")


def _assert_engine_auth_rejects(engine_base_url: str) -> None:
    with httpx.Client(timeout=5.0, trust_env=False) as client:
        response = client.get(f"{engine_base_url}/v1/calls/{uuid4()}")
    assert response.status_code == 401


def _assert_product_auth_rejects(product_base_url: str) -> None:
    with httpx.Client(timeout=5.0, trust_env=False) as client:
        response = client.get(f"{product_base_url}/api/v1/auth/me")
    assert response.status_code == 401


def _login_product(product_base_url: str) -> str:
    body = _post_json(
        product_base_url + "/api/v1/auth/login",
        headers={},
        payload={"email": DEMO_EMAIL, "password": DEMO_PASSWORD},
        expected_status=200,
    )
    token = body["access_token"]
    assert isinstance(token, str) and token
    return token


def _start_product_outbound_fake(
    product_base_url: str,
    token: str,
    *,
    expected_status: int = 201,
) -> dict[str, object]:
    return _post_json(
        product_base_url + f"/api/v1/calls/outbound?establishment_id={DEMO_ESTABLISHMENT_ID}",
        headers={
            "Authorization": f"Bearer {token}",
            "Idempotency-Key": "product-engine-integration-key",
        },
        payload={
            "provider": "fake",
            "channel": "pstn",
            "to_e164": "+5511999990101",
            "from_e164": "+551140420260",
            "agent_id": DEMO_AGENT_ID,
            "agent_version_id": DEMO_AGENT_VERSION_ID,
        },
        expected_status=expected_status,
    )


def _campaign_env_overrides(destinations: list[str]) -> dict[str, str]:
    return {
        "CAMPAIGN_DIALER_ENABLED": "true",
        "CAMPAIGN_LIVE_APPROVED": "true",
        "CAMPAIGN_ESTABLISHMENT_ALLOWLIST": DEMO_ESTABLISHMENT_ID,
        "CAMPAIGN_DESTINATION_ALLOWLIST": ",".join(destinations),
    }


def _campaign_schedule(now: datetime | None = None) -> dict[str, object]:
    # Keep the test comfortably away from the API's minute-precision midnight gap.
    now = (now or datetime.now(UTC)).astimezone(UTC)
    return {
        "timezone": "UTC" if 6 <= now.hour < 18 else "Etc/GMT+12",
        "days": ["mon", "tue", "wed", "thu", "fri", "sat", "sun"],
        "start": "00:00",
        "end": "23:59",
    }


def test_campaign_fixture_schedule_stays_away_from_midnight() -> None:
    for hour in range(24):
        now = datetime(2026, 9, 5, hour, 59, 59, tzinfo=UTC)
        schedule = _campaign_schedule(now)
        local_time = now.astimezone(ZoneInfo(str(schedule["timezone"])))
        assert 6 <= local_time.hour < 18


def _create_lead(
    product_base_url: str,
    token: str,
    *,
    phone: str,
    source: str,
    index: int,
) -> dict[str, object]:
    return _post_json(
        product_base_url + f"/api/v1/leads?establishment_id={DEMO_ESTABLISHMENT_ID}",
        headers={"Authorization": f"Bearer {token}"},
        payload={
            "phone_e164": phone,
            "name": f"Integration Lead {index}",
            "source": source,
            "custom_fields": {"marketing_consent": True, "call_permission": True},
            "notes": "Owned product-engine integration fixture lead.",
        },
        expected_status=201,
    )


def _list_leads(product_base_url: str, token: str, source: str) -> dict[str, object]:
    return _get_json(
        product_base_url + "/api/v1/leads",
        headers={"Authorization": f"Bearer {token}"},
        params={"establishment_id": DEMO_ESTABLISHMENT_ID, "source": source, "limit": 20},
    )


def _create_campaign(product_base_url: str, token: str, lead_source: str) -> dict[str, object]:
    return _post_json(
        product_base_url + f"/api/v1/campaigns?establishment_id={DEMO_ESTABLISHMENT_ID}",
        headers={"Authorization": f"Bearer {token}"},
        payload={
            "name": f"Product Engine Integration {lead_source}",
            "agent_id": DEMO_AGENT_ID,
            "agent_version_id": DEMO_AGENT_VERSION_ID,
            "provider": "fake",
            "channel": "pstn",
            "from_e164": "+551140420260",
            "lead_filter": {"source": lead_source},
            "pace": {"calls_per_minute": 2, "max_concurrent": 1},
            "schedule": _campaign_schedule(),
        },
        expected_status=201,
    )


def _campaign_action(
    product_base_url: str,
    token: str,
    campaign_id: str,
    action: str,
) -> dict[str, object]:
    return _post_json(
        f"{product_base_url}/api/v1/campaigns/{campaign_id}/{action}",
        headers={"Authorization": f"Bearer {token}"},
        payload={},
        expected_status=200,
    )


def _run_campaign_tick(harness: _Harness, tmp_path: Path) -> dict[str, int]:
    script = (
        "import asyncio, json\n"
        "from control_plane.db.session import close_db, init_db, session_context\n"
        "from control_plane.services.campaign_service import campaign_service\n"
        "async def main():\n"
        "    await init_db()\n"
        "    try:\n"
        "        async with session_context() as session:\n"
        "            result = await campaign_service.process_due_campaigns(session)\n"
        "            print(json.dumps(result.__dict__, sort_keys=True))\n"
        "    finally:\n"
        "        await close_db()\n"
        "asyncio.run(main())\n"
    )
    result = _run_checked(
        [str(harness.backend_python), "-c", script],
        cwd=tmp_path,
        env=_product_env(
            database_url=harness.product_db_url,
            engine_base_url=harness.stack.engine_base_url,
            port=1,
            overrides=harness.product_env_overrides,
        ),
        timeout=60,
    )
    payload = _last_json_stdout(result.stdout)
    return {key: int(value) for key, value in payload.items()}


def _product_query(
    harness: _Harness,
    tmp_path: Path,
    sql: str,
    params: dict[str, object],
) -> list[dict[str, object]]:
    script = (
        "import asyncio, json, os\n"
        "from sqlalchemy import text\n"
        "from control_plane.db.session import close_db, get_engine, init_db\n"
        "async def main():\n"
        "    await init_db()\n"
        "    try:\n"
        "        async with get_engine().begin() as conn:\n"
        "            result = await conn.execute(text(os.environ['INTEGRATION_SQL']), "
        "json.loads(os.environ['INTEGRATION_SQL_PARAMS']))\n"
        "            rows = [dict(row) for row in result.mappings().all()]\n"
        "            print(json.dumps(rows, default=str))\n"
        "    finally:\n"
        "        await close_db()\n"
        "asyncio.run(main())\n"
    )
    env = _product_env(
        database_url=harness.product_db_url,
        engine_base_url=harness.stack.engine_base_url,
        port=1,
        overrides=harness.product_env_overrides,
    )
    env["INTEGRATION_SQL"] = sql
    env["INTEGRATION_SQL_PARAMS"] = json.dumps(params)
    result = _run_checked([str(harness.backend_python), "-c", script], cwd=tmp_path, env=env)
    rows = _last_json_stdout(result.stdout)
    assert isinstance(rows, list)
    return rows


def _campaign_call_rows(
    harness: _Harness,
    tmp_path: Path,
    campaign_id: str,
) -> list[dict[str, object]]:
    return _product_query(
        harness,
        tmp_path,
        """
        SELECT id, product_call_id, engine_call_id, provider, channel, status,
               outbound_dispatch_status
        FROM calls
        WHERE campaign_id = :campaign_id
        ORDER BY created_at ASC, id ASC
        """,
        {"campaign_id": campaign_id},
    )


def _campaign_enrollment_statuses(
    harness: _Harness,
    tmp_path: Path,
    campaign_id: str,
) -> list[str]:
    rows = _product_query(
        harness,
        tmp_path,
        """
        SELECT status
        FROM campaign_enrollments
        WHERE campaign_id = :campaign_id
        ORDER BY created_at ASC, id ASC
        """,
        {"campaign_id": campaign_id},
    )
    return [str(row["status"]) for row in rows]


def _single_new_call(
    harness: _Harness,
    tmp_path: Path,
    campaign_id: str,
    *,
    expected_count: int,
) -> dict[str, object]:
    rows = _campaign_call_rows(harness, tmp_path, campaign_id)
    assert len(rows) == expected_count
    call = rows[-1]
    assert call["provider"] == "fake"
    assert call["channel"] == "pstn"
    assert isinstance(call["product_call_id"], str) and call["product_call_id"]
    assert isinstance(call["engine_call_id"], str) and call["engine_call_id"]
    return call


def _end_and_project_engine_call(
    stack: _Stack,
    token: str,
    call: dict[str, object],
) -> dict[str, object]:
    engine_call_id = str(call["engine_call_id"])
    resource = _engine_call_resource(stack, engine_call_id)
    end_result = _post_json(
        f"{stack.engine_base_url}/v1/calls/{engine_call_id}/end",
        headers={
            "Authorization": f"Bearer {ENGINE_TOKEN}",
            "Idempotency-Key": str(uuid4()),
        },
        payload={
            "schema_version": 1,
            "product_call_id": str(resource["product_call_id"]),
            "tenant_id": DEMO_ESTABLISHMENT_ID,
            "trace_id": str(resource["trace_id"]),
            "reason": "agent_request",
            "metadata": {"source": "product_engine_integration"},
        },
        expected_status=200,
    )
    assert end_result["status"] == "canceled"

    page = _get_json(
        f"{stack.engine_base_url}/v1/calls/{engine_call_id}/events",
        headers={"Authorization": f"Bearer {ENGINE_TOKEN}"},
        params={"after_sequence": 0},
    )
    events = page["items"]
    assert isinstance(events, list)
    assert [event["event_type"] for event in events] == ["call.created", "call.ended"]
    for event in events:
        _post_json(
            stack.product_base_url + "/api/v1/ingest/call-events",
            headers={"Authorization": f"Bearer {ENGINE_TOKEN}"},
            payload=event,
            expected_status=202,
        )
    replay = _post_json(
        f"{stack.product_base_url}/api/v1/ingest/call-events/{engine_call_id}/replay",
        headers={"Authorization": f"Bearer {ENGINE_TOKEN}"},
        payload={},
        expected_status=202,
    )
    assert replay["engine_call_id"] == engine_call_id

    product_call = _get_json(
        f"{stack.product_base_url}/api/v1/calls/{call['id']}",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert product_call["status"] == "cancelled"
    return product_call


def _engine_call_resource(stack: _Stack, engine_call_id: str) -> dict[str, object]:
    return _get_json(
        f"{stack.engine_base_url}/v1/calls/{engine_call_id}",
        headers={
            "Authorization": f"Bearer {ENGINE_TOKEN}",
            "X-OpenCall-Contract-Version": "1",
        },
    )


def _last_json_stdout(stdout: str) -> dict[str, object] | list[dict[str, object]]:
    for line in reversed(stdout.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        return json.loads(stripped)
    pytest.fail("command did not emit JSON")


def _get_json(
    url: str,
    *,
    headers: dict[str, str],
    params: dict[str, object] | None = None,
) -> dict[str, object]:
    with httpx.Client(timeout=10.0, trust_env=False) as client:
        response = client.get(url, headers=headers, params=params)
    assert response.status_code == 200, response.text
    return dict(response.json())


def _post_json(
    url: str,
    *,
    headers: dict[str, str],
    payload: dict[str, object],
    expected_status: int,
) -> dict[str, object]:
    with httpx.Client(timeout=15.0, trust_env=False) as client:
        response = client.post(url, headers=headers, json=payload)
    assert response.status_code == expected_status, response.text
    value = response.json()
    assert isinstance(value, dict)
    return value

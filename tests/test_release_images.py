from __future__ import annotations

import os
import shutil
import socket
import subprocess
import time
import tomllib
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.request import urlopen
from uuid import uuid4

import pytest

ROOT = Path(__file__).resolve().parents[1]
FRONTEND_ROOT = ROOT / "frontend" / "frontend-mookup"
POISONED_API_BASE = "https://poisoned-release-env.invalid"
POISONED_ENV_MARKER = "root-env-marker-should-not-ship"
POISONED_NESTED_MARKER = "nested-env-marker-should-not-ship"
POSTGRES_IMAGE = "postgres:16-alpine"

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("RUN_RELEASE_IMAGE_INTEGRATION") != "1",
        reason="set RUN_RELEASE_IMAGE_INTEGRATION=1 to run Docker release image integration",
    ),
]


def _docker(*args: str, check: bool = True, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        ["docker", *args],
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if check and result.returncode != 0:
        command = " ".join(("docker", *args))
        raise AssertionError(
            f"{command} failed with exit {result.returncode}\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )
    return result


def _copy_frontend_release_fixture(destination: Path) -> None:
    files = [
        ".dockerignore",
        "Dockerfile",
        "index.html",
        "nginx.conf",
        "package-lock.json",
        "package.json",
        "tsconfig.json",
        "vite.config.ts",
    ]
    for relative_path in files:
        source = FRONTEND_ROOT / relative_path
        target = destination / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

    for directory in ["public", "src"]:
        shutil.copytree(
            FRONTEND_ROOT / directory, destination / directory,
            ignore=shutil.ignore_patterns(".env", ".env.*", "node_modules", "__pycache__"),
        )

    (destination / ".env.production").write_text(
        f"VITE_API_BASE_URL={POISONED_API_BASE}\n",
        encoding="utf-8",
    )
    (destination / "src" / ".env").write_text(
        f"VITE_NESTED_POISON={POISONED_NESTED_MARKER}\n",
        encoding="utf-8",
    )
    # Vite copies public files verbatim: unlike an unimported source file, this
    # sentinel would actually ship if Docker's nested exclusions stopped working.
    (destination / "public" / ".env").write_text(
        f"PUBLIC_NESTED_POISON={POISONED_NESTED_MARKER}\n", encoding="utf-8",
    )


def _copy_python_release_fixture(
    destination: Path,
    *,
    source_root: Path,
    include_runtime_assets: bool,
) -> None:
    files = [".dockerignore", "Dockerfile", "pyproject.toml", "uv.lock", "README.md"]
    if source_root.name == "backend":
        files.append("alembic.ini")

    for relative_path in files:
        source = source_root / relative_path
        target = destination / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

    shutil.copytree(
        source_root / "src",
        destination / "src",
        ignore=shutil.ignore_patterns(".env", ".env.*", "__pycache__"),
    )
    if include_runtime_assets:
        for directory in ["prompts", "audio_assets"]:
            shutil.copytree(
                source_root / directory,
                destination / directory,
                ignore=shutil.ignore_patterns(".env", ".env.*", "__pycache__"),
            )

    (destination / ".env").write_text(f"POISONED_ENV={POISONED_ENV_MARKER}\n", encoding="utf-8")
    (destination / "src" / ".env").write_text(
        f"NESTED_POISON={POISONED_NESTED_MARKER}\n", encoding="utf-8"
    )
    package_name = "control_plane" if source_root.name == "backend" else "voice_agent"
    package_env_dir = destination / "src" / package_name
    (package_env_dir / ".env").write_text(
        f"PACKAGE_POISON={POISONED_NESTED_MARKER}\n", encoding="utf-8"
    )


@contextmanager
def _release_image(build_context: Path, image_scope: str) -> Iterator[str]:
    image_name = f"voice-agent-v5-release-{image_scope}-test:{os.getpid()}-{uuid4().hex[:8]}"
    try:
        _docker("build", "--pull=false", "-t", image_name, str(build_context), timeout=300)
        yield image_name
    finally:
        _docker("image", "rm", "-f", image_name, check=False)


@contextmanager
def _release_container(image_name: str) -> Iterator[int]:
    container_name = f"voice-agent-v5-release-frontend-{os.getpid()}-{uuid4().hex[:8]}"
    try:
        result = _docker(
            "run",
            "-d",
            "--name",
            container_name,
            "--add-host",
            "control-plane:127.0.0.1",
            "-p",
            "127.0.0.1::80",
            "--pull",
            "never",
            image_name,
            timeout=60,
        )
        assert result.stdout.strip(), result.stderr
        port_result = _docker("port", container_name, "80/tcp", timeout=30)
        port = int(port_result.stdout.rsplit(":", maxsplit=1)[-1].strip())
        yield port
    finally:
        _docker("rm", "-f", container_name, check=False, timeout=30)


def _wait_for_healthz(port: int) -> str:
    deadline = time.monotonic() + 20
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=1) as response:
                body = response.read().decode("utf-8")
                if response.status == 200:
                    return body
        except Exception as exc:
            last_error = exc
        time.sleep(0.25)
    raise AssertionError(f"release frontend container did not become healthy: {last_error}")


def _assert_built_assets_do_not_include_poisoned_env(image_name: str) -> None:
    poison_probe = _docker(
        "run",
        "--rm",
        "--pull",
        "never",
        image_name,
        "sh",
        "-c",
        (
            "test -d /usr/share/nginx/html/assets || exit 1; "
            "if grep -R "
            f"{POISONED_API_BASE!r} /usr/share/nginx/html; then exit 1; fi; "
            "if grep -R "
            f"{POISONED_NESTED_MARKER!r} /usr/share/nginx/html; then exit 1; fi"
        ),
        check=False,
        timeout=60,
    )
    assert poison_probe.returncode == 0, poison_probe.stdout + poison_probe.stderr

    contract_probe = _docker(
        "run",
        "--rm",
        "--pull",
        "never",
        image_name,
        "sh",
        "-c",
        (
            "grep -R 'window.location.origin' /usr/share/nginx/html/assets >/dev/null "
            "&& grep -R '/api/' /usr/share/nginx/html/assets >/dev/null"
        ),
        timeout=60,
    )
    assert contract_probe.returncode == 0


def _assert_image_files_do_not_include_poisoned_env(image_name: str, *paths: str) -> None:
    path_args = " ".join(paths)
    poison_probe = _docker(
        "run",
        "--rm",
        "--pull",
        "never",
        image_name,
        "sh",
        "-c",
        (
            f"for path in {path_args}; do test -e \"$path\" || exit 1; done; "
            f"if grep -R -I -- {POISONED_ENV_MARKER!r} {path_args}; then exit 1; fi; "
            f"if grep -R -I -- {POISONED_NESTED_MARKER!r} {path_args}; then exit 1; fi; "
            "exit 0"
        ),
        check=False,
        timeout=60,
    )
    assert poison_probe.returncode == 0, poison_probe.stdout + poison_probe.stderr


def _lock_versions(lock_path: Path, package_names: set[str]) -> dict[str, str]:
    lock = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    versions: dict[str, str] = {}
    for package in lock["package"]:
        name = package["name"]
        if name in package_names:
            versions[name] = package["version"]
    missing = package_names - versions.keys()
    assert not missing, f"missing packages in {lock_path}: {sorted(missing)}"
    return versions


def _assert_installed_distributions_match_lock(
    image_name: str,
    *,
    lock_path: Path,
    package_names: set[str],
) -> None:
    expected = _lock_versions(lock_path, package_names)
    script = (
        "import importlib.metadata as m\n"
        f"expected = {expected!r}\n"
        "actual = {name: m.version(name) for name in expected}\n"
        "if actual != expected:\n"
        "    raise SystemExit(f'lock mismatch: expected {expected!r}, got {actual!r}')\n"
        "print(actual)\n"
    )
    _docker("run", "--rm", "--pull", "never", image_name, "python", "-c", script, timeout=60)


def _assert_distribution_absent(image_name: str, distribution_name: str) -> None:
    script = (
        "import importlib.metadata as m\n"
        f"name = {distribution_name!r}\n"
        "try:\n"
        "    version = m.version(name)\n"
        "except m.PackageNotFoundError:\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit(f'{name} unexpectedly installed as {version}')\n"
    )
    _docker("run", "--rm", "--pull", "never", image_name, "python", "-c", script, timeout=60)


def _assert_container_runs_as_non_root(image_name: str) -> None:
    result = _docker("run", "--rm", "--pull", "never", image_name, "id", "-u", timeout=30)
    assert result.stdout.strip() not in {"", "0"}


def _assert_python_entrypoint(image_name: str, command: str) -> None:
    result = _docker("image", "inspect", image_name, "--format", "{{json .Config.Cmd}}", timeout=30)
    assert result.stdout.strip() == command


def _unused_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextmanager
def _postgres_container() -> Iterator[str]:
    port = _unused_loopback_port()
    container_name = f"voice-agent-v5-release-pg-{os.getpid()}-{uuid4().hex[:8]}"
    password = f"pg_{uuid4().hex}"
    try:
        _docker(
            "run",
            "-d",
            "--name",
            container_name,
            "-e",
            "POSTGRES_USER=postgres",
            "-e",
            f"POSTGRES_PASSWORD={password}",
            "-e",
            "POSTGRES_DB=control_plane_release_image",
            "-p",
            f"127.0.0.1:{port}:5432",
            "--pull",
            "never",
            POSTGRES_IMAGE,
            timeout=30,
        )
        deadline = time.monotonic() + 45
        last_error = "no readiness response"
        while time.monotonic() < deadline:
            ready = _docker(
                "exec",
                "-e",
                f"PGPASSWORD={password}",
                container_name,
                "psql",
                "-h",
                "127.0.0.1",
                "-U",
                "postgres",
                "-d",
                "control_plane_release_image",
                "-v",
                "ON_ERROR_STOP=1",
                "-At",
                "-c",
                "SELECT 1",
                check=False,
                timeout=5,
            )
            if ready.returncode == 0 and ready.stdout.strip() == "1":
                yield (
                    "postgresql+asyncpg://postgres:"
                    f"{password}@host.docker.internal:{port}/control_plane_release_image"
                )
                return
            last_error = ready.stderr.strip() or ready.stdout.strip() or last_error
            time.sleep(0.5)
        raise AssertionError(f"Postgres release-image container did not become ready: {last_error}")
    finally:
        _docker("rm", "-f", container_name, check=False, timeout=30)


@contextmanager
def _running_python_container(
    image_name: str,
    image_scope: str,
    *,
    env: dict[str, str],
    network: str | None = None,
) -> Iterator[str]:
    container_name = f"voice-agent-v5-release-{image_scope}-{os.getpid()}-{uuid4().hex[:8]}"
    command = ["run", "-d", "--name", container_name, "--pull", "never"]
    if network:
        command.extend(["--network", network])
    else:
        command.extend(["--add-host", "host.docker.internal:host-gateway"])
    for key, value in env.items():
        command.extend(["-e", f"{key}={value}"])
    command.append(image_name)
    try:
        result = _docker(*command, timeout=60)
        assert result.stdout.strip(), result.stderr
        yield container_name
    finally:
        _docker("rm", "-f", container_name, check=False, timeout=30)


def _wait_for_container_healthz(container_name: str) -> str:
    deadline = time.monotonic() + 30
    last_error = ""
    probe = (
        "import urllib.request\n"
        "with urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=1) as response:\n"
        "    print(response.status)\n"
        "    print(response.read().decode('utf-8'))\n"
    )
    while time.monotonic() < deadline:
        result = _docker(
            "exec",
            container_name,
            "python",
            "-c",
            probe,
            check=False,
            timeout=5,
        )
        if result.returncode == 0 and result.stdout.startswith("200\n"):
            return result.stdout
        last_error = result.stderr or result.stdout
        time.sleep(0.5)
    logs = _docker("logs", container_name, check=False, timeout=30)
    raise AssertionError(
        f"release container {container_name} did not serve /healthz: {last_error}\n"
        f"logs:\n{logs.stdout}\n{logs.stderr}"
    )


def test_release_frontend_image_excludes_env_poison_and_serves_healthz(tmp_path: Path) -> None:
    _docker("version", timeout=30)
    build_context = tmp_path / "frontend-release-context"
    build_context.mkdir()
    _copy_frontend_release_fixture(build_context)

    with _release_image(build_context, "frontend") as image_name:
        _assert_built_assets_do_not_include_poisoned_env(image_name)
        with _release_container(image_name) as port:
            assert _wait_for_healthz(port) == "healthy\n"


def test_release_root_python_image_uses_locked_runtime_and_boots_without_network(
    tmp_path: Path,
) -> None:
    _docker("version", timeout=30)
    build_context = tmp_path / "root-release-context"
    build_context.mkdir()
    _copy_python_release_fixture(build_context, source_root=ROOT, include_runtime_assets=True)

    with _release_image(build_context, "root") as image_name:
        _assert_image_files_do_not_include_poisoned_env(image_name, "/app", "/opt/venv")
        _assert_installed_distributions_match_lock(
            image_name,
            lock_path=ROOT / "uv.lock",
            package_names={
                "fastapi",
                "pipecat-ai",
                "python-dotenv",
                "uvicorn",
                "voice-agent-pipecat",
            },
        )
        for dev_distribution in ["mypy", "pytest", "ruff"]:
            _assert_distribution_absent(image_name, dev_distribution)
        _assert_container_runs_as_non_root(image_name)
        _assert_python_entrypoint(
            image_name,
            '["uvicorn","voice_agent.app:app","--host","0.0.0.0","--port","8000"]',
        )
        with _running_python_container(
            image_name,
            "root",
            network="none",
            env={
                "APP_ENV": "development",
                "EAGER_TOOL_LOADING": "false",
                "GREETING_AUDIO_ENABLED": "false",
                "OPENAI_API_KEY": "",
                "CARTESIA_API_KEY": "",
                "SUPABASE_URL": "",
                "SERVICE_ROLE_KEY": "",
            },
        ) as container_name:
            health = _wait_for_container_healthz(container_name)
            assert '"status":"ok"' in health


def test_release_backend_python_image_uses_locked_runtime_and_boots_healthz(
    tmp_path: Path,
) -> None:
    _docker("version", timeout=30)
    build_context = tmp_path / "backend-release-context"
    build_context.mkdir()
    _copy_python_release_fixture(
        build_context,
        source_root=ROOT / "backend",
        include_runtime_assets=False,
    )

    with _release_image(build_context, "backend") as image_name:
        _assert_image_files_do_not_include_poisoned_env(image_name, "/app", "/opt/venv")
        _assert_installed_distributions_match_lock(
            image_name,
            lock_path=ROOT / "backend" / "uv.lock",
            package_names={
                "asyncpg",
                "control-plane",
                "fastapi",
                "sqlalchemy",
                "uvicorn",
            },
        )
        for dev_distribution in ["mypy", "pytest", "ruff"]:
            _assert_distribution_absent(image_name, dev_distribution)
        _assert_container_runs_as_non_root(image_name)
        _assert_python_entrypoint(
            image_name,
            '["uvicorn","control_plane.app:app","--host","0.0.0.0","--port","8000"]',
        )
        with _postgres_container() as database_url:
            with _running_python_container(
                image_name,
                "backend",
                env={
                    "APP_ENV": "development",
                    "DATABASE_URL": database_url,
                    "CALL_ENGINE_MODE": "disabled",
                    "OPENAI_API_KEY": "",
                    "TWILIO_AUTH_TOKEN": "",
                },
            ) as container_name:
                health = _wait_for_container_healthz(container_name)
                assert '"status":"healthy"' in health

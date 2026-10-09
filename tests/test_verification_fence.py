"""Verify the release fence actually invokes every declared static check."""

import json
import os
import shlex
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FENCE = ROOT / "scripts" / "verify_p0_p1.sh"


def test_verification_script_has_valid_shell_syntax() -> None:
    subprocess.run(["bash", "-n", str(FENCE)], check=True)


def test_make_type_checks_all_root_production_python_and_propagates_failure(tmp_path: Path) -> None:
    calls = tmp_path / "calls.log"
    python_stub = tmp_path / "python"
    python_stub.write_text(
        '#!/usr/bin/env bash\n'
        'printf "%s\\n" "$*" >> "$CHECK_LOG"\n'
        'exit 37\n',
        encoding="utf-8",
    )
    python_stub.chmod(0o755)
    result = subprocess.run(
        ["make", "--no-print-directory", "type", f"PYTHON={python_stub}"],
        cwd=ROOT,
        env={"PATH": os.environ["PATH"], "CHECK_LOG": str(calls)},
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode != 0
    assert calls.read_text().splitlines() == ["-m mypy src scripts tool_tests"]


def test_static_fence_runs_all_checks_and_propagates_failure(tmp_path: Path) -> None:
    calls = tmp_path / "checks.log"
    python_stub = tmp_path / "python"
    python_stub.write_text(
        '#!/usr/bin/env bash\n'
        'printf "%s:%s\\n" "$PWD" "$*" >> "$CHECK_LOG"\n'
        '[[ "$PWD" == */backend || "$*" != "-m mypy src scripts tool_tests" ]]\n',
        encoding="utf-8",
    )
    python_stub.chmod(0o755)
    result = subprocess.run(
        ["bash", str(FENCE), "static"],
        env={
            **os.environ,
            "VOICE_AGENT_PYTHON": str(python_stub),
            "BACKEND_PYTHON": str(python_stub),
            "CHECK_LOG": str(calls),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert calls.read_text(encoding="utf-8").splitlines() == [
        f"{ROOT}:-m ruff check src tests tool_tests scripts",
        f"{ROOT}:-m mypy src scripts tool_tests",
        f"{ROOT / 'backend'}:-m ruff check .",
        f"{ROOT / 'backend'}:-m mypy src",
    ]


def test_release_inputs_target_invokes_release_input_preflight(tmp_path: Path) -> None:
    calls = tmp_path / "checks.log"
    python_stub = tmp_path / "python"
    python_stub.write_text(
        '#!/usr/bin/env bash\nprintf "%s:%s\\n" "$PWD" "$*" >> "$CHECK_LOG"\n',
        encoding="utf-8",
    )
    python_stub.chmod(0o755)

    subprocess.run(
        ["bash", str(FENCE), "release-inputs"],
        env={
            **os.environ,
            "VOICE_AGENT_PYTHON": str(python_stub),
            "CHECK_LOG": str(calls),
        },
        check=True,
    )

    assert calls.read_text(encoding="utf-8").splitlines() == [
        f"{ROOT}:scripts/release_inputs.py",
    ]


def test_release_input_preflight_failure_stops_all_before_downstream_checks(
    tmp_path: Path,
) -> None:
    calls = tmp_path / "checks.log"
    python_stub = tmp_path / "python"
    python_stub.write_text(
        '#!/usr/bin/env bash\n'
        'printf "%s:%s\\n" "$PWD" "$*" >> "$CHECK_LOG"\n'
        '[[ "$*" != "scripts/release_inputs.py" ]]\n',
        encoding="utf-8",
    )
    python_stub.chmod(0o755)
    npm_stub = tmp_path / "npm"
    npm_stub.write_text(
        '#!/usr/bin/env bash\nprintf "npm:%s\\n" "$*" >> "$CHECK_LOG"\n',
        encoding="utf-8",
    )
    npm_stub.chmod(0o755)

    result = subprocess.run(
        ["bash", str(FENCE), "all"],
        env={
            **os.environ,
            "VOICE_AGENT_PYTHON": str(python_stub),
            "BACKEND_PYTHON": str(python_stub),
            "OPENCALL_ROOT": str(tmp_path),
            "OPENCALL_PYTHON": str(python_stub),
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "CHECK_LOG": str(calls),
        },
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    assert calls.read_text(encoding="utf-8").splitlines() == [
        f"{ROOT}:scripts/release_inputs.py",
    ]


def test_release_images_target_invokes_docker_gated_image_check(tmp_path: Path) -> None:
    calls = tmp_path / "checks.log"
    python_stub = tmp_path / "python"
    python_stub.write_text(
        '#!/usr/bin/env bash\n'
        'printf "python:%s|%s\\n" "$*" "${RUN_RELEASE_IMAGE_INTEGRATION:-}" >> "$CHECK_LOG"\n',
        encoding="utf-8",
    )
    python_stub.chmod(0o755)
    docker_stub = tmp_path / "docker"
    docker_stub.write_text(
        '#!/usr/bin/env bash\nprintf "docker:%s\\n" "$*" >> "$CHECK_LOG"\n',
        encoding="utf-8",
    )
    docker_stub.chmod(0o755)

    subprocess.run(
        ["bash", str(FENCE), "release-images"],
        env={
            **os.environ,
            "VOICE_AGENT_PYTHON": str(python_stub),
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "CHECK_LOG": str(calls),
        },
        check=True,
    )

    assert calls.read_text(encoding="utf-8").splitlines() == [
        "docker:info",
        "python:-m pytest tests/test_release_images.py -q|1",
    ]


def test_release_images_target_propagates_docker_info_failure(tmp_path: Path) -> None:
    calls = tmp_path / "checks.log"
    python_stub = tmp_path / "python"
    python_stub.write_text(
        '#!/usr/bin/env bash\nprintf "python:%s\\n" "$*" >> "$CHECK_LOG"\n',
        encoding="utf-8",
    )
    python_stub.chmod(0o755)
    docker_stub = tmp_path / "docker"
    docker_stub.write_text(
        '#!/usr/bin/env bash\nprintf "docker:%s\\n" "$*" >> "$CHECK_LOG"\nexit 1\n',
        encoding="utf-8",
    )
    docker_stub.chmod(0o755)

    result = subprocess.run(
        ["bash", str(FENCE), "release-images"],
        env={
            **os.environ,
            "VOICE_AGENT_PYTHON": str(python_stub),
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "CHECK_LOG": str(calls),
        },
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    assert calls.read_text(encoding="utf-8").splitlines() == ["docker:info"]


def test_all_fence_runs_release_images_after_integration(tmp_path: Path) -> None:
    calls = tmp_path / "checks.log"
    python_stub = tmp_path / "python"
    python_stub.write_text(
        '#!/usr/bin/env bash\n'
        'printf "python:%s|%s|%s|%s|%s|%s\\n" "$*" '
        '"${RUN_FRONTEND_PROXY_INTEGRATION:-}" '
        '"${RUN_POSTGRES_MIGRATION_INTEGRATION:-}" '
        '"${RUN_REDIS_BROKER_INTEGRATION:-}" '
        '"${RUN_PRODUCT_ENGINE_INTEGRATION:-}" '
        '"${RUN_RELEASE_IMAGE_INTEGRATION:-}" >> "$CHECK_LOG"\n',
        encoding="utf-8",
    )
    python_stub.chmod(0o755)
    npm_stub = tmp_path / "npm"
    npm_stub.write_text(
        '#!/usr/bin/env bash\nprintf "npm:%s\\n" "$*" >> "$CHECK_LOG"\n',
        encoding="utf-8",
    )
    npm_stub.chmod(0o755)
    docker_stub = tmp_path / "docker"
    docker_stub.write_text(
        '#!/usr/bin/env bash\nprintf "docker:%s\\n" "$*" >> "$CHECK_LOG"\n',
        encoding="utf-8",
    )
    docker_stub.chmod(0o755)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)

    subprocess.run(
        ["bash", str(FENCE), "all"],
        env={
            **os.environ,
            "VOICE_AGENT_PYTHON": str(python_stub),
            "BACKEND_PYTHON": str(python_stub),
            "OPENCALL_ROOT": str(tmp_path),
            "OPENCALL_PYTHON": str(python_stub),
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "CHECK_LOG": str(calls),
        },
        check=True,
    )

    lines = calls.read_text(encoding="utf-8").splitlines()
    assert lines[-2:] == [
        "docker:info",
        "python:-m pytest tests/test_release_images.py -q|||||1",
    ]
    assert lines.index(
        "python:-m pytest tests/test_release_images.py -q|||||1"
    ) > lines.index(
        "python:-m pytest tests/test_events.py tests/test_api_keys.py "
        "tests/test_login_security.py -q|||1||"
    )


def test_frontend_fence_runs_all_tests_not_only_static_sse(tmp_path: Path) -> None:
    calls = tmp_path / "checks.log"
    npm_stub = tmp_path / "npm"
    npm_stub.write_text(
        '#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "$CHECK_LOG"\n',
        encoding="utf-8",
    )
    npm_stub.chmod(0o755)
    subprocess.run(
        ["bash", str(FENCE), "frontend"],
        env={
            **os.environ,
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "CHECK_LOG": str(calls),
        },
        check=True,
    )
    assert calls.read_text(encoding="utf-8").splitlines() == [
        "test", "exec tsc -- --noEmit", "run build",
    ]


def test_frontend_package_serializes_test_files_for_repeatable_browser_order() -> None:
    package = json.loads(
        (ROOT / "frontend/frontend-mookup/package.json").read_text(encoding="utf-8")
    )
    assert package["scripts"]["test"] == "node --test --test-concurrency=1 tests/*.test.mjs"


def test_integration_fence_opts_into_all_docker_checks(tmp_path: Path) -> None:
    calls = tmp_path / "checks.log"
    python_stub = tmp_path / "python"
    python_stub.write_text(
        '#!/usr/bin/env bash\n'
        'printf "%s|%s|%s|%s|%s\\n" "$*" "${RUN_FRONTEND_PROXY_INTEGRATION:-}" '
        '"${RUN_POSTGRES_MIGRATION_INTEGRATION:-}" '
        '"${RUN_REDIS_BROKER_INTEGRATION:-}" '
        '"${RUN_PRODUCT_ENGINE_INTEGRATION:-}" >> "$CHECK_LOG"\n',
        encoding="utf-8",
    )
    python_stub.chmod(0o755)
    docker_stub = tmp_path / "docker"
    docker_stub.write_text('#!/usr/bin/env bash\nexit 0\n', encoding="utf-8")
    docker_stub.chmod(0o755)
    subprocess.run(
        ["bash", str(FENCE), "integration"],
        env={
            **os.environ,
            "VOICE_AGENT_PYTHON": str(python_stub),
            "BACKEND_PYTHON": str(python_stub),
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "CHECK_LOG": str(calls),
        },
        check=True,
    )
    command_lines = calls.read_text(encoding="utf-8").splitlines()
    assert command_lines == [
        "-m pytest tests/test_frontend_proxy_integration.py -q|1|||",
        "-m pytest tests/test_product_engine_integration.py "
        "tests/test_product_engine_cleanup.py -q||||1",
        "-m pytest tests/test_migrations.py tests/test_postgres_cleanup.py "
        "tests/test_campaign_postgres.py "
        "tests/test_campaign_enrollment_postgres.py "
        "tests/test_agent_versions_postgres.py tests/test_outbound_reconciliation_postgres.py "
        "tests/test_session_transactions_postgres.py tests/test_tool_gateway_postgres.py "
        "tests/test_agent_simulations_postgres.py "
        "tests/test_crm_write_uncertainty.py tests/test_crm_destination_idempotency.py "
        "tests/test_crm_postgrest_integration.py "
        "tests/test_handoff_fallback_durability.py "
        "tests/test_handoff_claim_durability.py "
        "tests/test_handoff_media_authorization.py "
        "tests/test_simulation_voice_authorization.py "
        "tests/test_call_policy_ownership_postgres.py "
        "tests/test_handoff_idempotency_postgres.py "
        "tests/test_account_postgres.py "
        "tests/test_reports_postgres.py -q||1||",
        "-m pytest tests/test_events.py tests/test_api_keys.py "
        "tests/test_login_security.py -q|||1|",
    ]
    postgres_command = next(
        line.split("|")[0] for line in command_lines if line.split("|")[2] == "1"
    )
    assert "tests/test_handoff_fallback_durability.py" in shlex.split(postgres_command)
    assert "tests/test_handoff_claim_durability.py" in shlex.split(postgres_command)
    assert "tests/test_handoff_media_authorization.py" in shlex.split(postgres_command)
    assert "tests/test_simulation_voice_authorization.py" in shlex.split(postgres_command)
    included_postgres_suites = {
        argument for argument in shlex.split(postgres_command)
        if argument.startswith("tests/") and argument.endswith("_postgres.py")
    }
    existing_postgres_suites = {
        f"tests/{path.name}" for path in (ROOT / "backend/tests").glob("test_*_postgres.py")
    }
    assert included_postgres_suites == existing_postgres_suites


def test_backend_cleanup_failure_stops_the_integration_gate(tmp_path: Path) -> None:
    calls = tmp_path / "checks.log"
    python_stub = tmp_path / "python"
    python_stub.write_text(
        '#!/usr/bin/env bash\n'
        'printf "%s\\n" "$*" >> "$CHECK_LOG"\n'
        'for arg in "$@"; do\n'
        '  if [[ "$arg" == tests/test_postgres_cleanup.py ]]; then exit 37; fi\n'
        'done\n',
        encoding="utf-8",
    )
    python_stub.chmod(0o755)
    docker_stub = tmp_path / "docker"
    docker_stub.write_text('#!/usr/bin/env bash\nexit 0\n', encoding="utf-8")
    docker_stub.chmod(0o755)
    result = subprocess.run(
        ["bash", str(FENCE), "integration"],
        env={
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "VOICE_AGENT_PYTHON": str(python_stub),
            "BACKEND_PYTHON": str(python_stub),
            "CHECK_LOG": str(calls),
        },
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 37
    command_lines = calls.read_text(encoding="utf-8").splitlines()
    assert len(command_lines) == 3
    assert "tests/test_postgres_cleanup.py" in shlex.split(command_lines[-1])

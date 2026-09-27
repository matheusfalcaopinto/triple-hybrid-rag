from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest
import test_product_engine_integration as product_engine

OWNED_NAME = "product-engine-it-pg-owned-cleanup-test"


def test_cleanup_postgres_container_removes_exact_owned_container_and_volumes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[list[str], dict[str, object]]] = []

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, stdout=OWNED_NAME, stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    product_engine._cleanup_postgres_container(OWNED_NAME)

    assert calls == [
        (
            ["docker", "rm", "-f", "-v", OWNED_NAME],
            {
                "stdout": subprocess.PIPE,
                "stderr": subprocess.PIPE,
                "text": True,
                "timeout": 20,
                "check": False,
            },
        )
    ]


@pytest.mark.parametrize(
    "failure",
    [
        subprocess.CompletedProcess(
            ["docker", "rm", "-f", "-v", OWNED_NAME],
            42,
            stdout="",
            stderr="remove denied",
        ),
        subprocess.TimeoutExpired(["docker", "rm", "-f", "-v", OWNED_NAME], timeout=20),
        OSError("docker unavailable"),
    ],
    ids=["returncode", "timeout", "oserror"],
)
def test_cleanup_postgres_container_fails_test_when_no_exception_is_active(
    monkeypatch: pytest.MonkeyPatch,
    failure: subprocess.CompletedProcess[str] | BaseException,
) -> None:
    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if isinstance(failure, BaseException):
            raise failure
        return failure

    monkeypatch.setattr(subprocess, "run", fake_run)

    with pytest.raises(
        pytest.fail.Exception,
        match=f"failed to remove postgres container {OWNED_NAME}",
    ):
        product_engine._cleanup_postgres_container(OWNED_NAME)


@pytest.mark.parametrize(
    "failure",
    [
        subprocess.CompletedProcess(
            ["docker", "rm", "-f", "-v", OWNED_NAME],
            42,
            stdout="",
            stderr="remove denied",
        ),
        subprocess.TimeoutExpired(["docker", "rm", "-f", "-v", OWNED_NAME], timeout=20),
        OSError("docker unavailable"),
    ],
    ids=["returncode", "timeout", "oserror"],
)
def test_cleanup_postgres_container_warns_and_preserves_active_exception(
    monkeypatch: pytest.MonkeyPatch,
    failure: subprocess.CompletedProcess[str] | BaseException,
) -> None:
    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if isinstance(failure, BaseException):
            raise failure
        return failure

    monkeypatch.setattr(subprocess, "run", fake_run)

    with pytest.raises(RuntimeError, match="body failed"):
        try:
            raise RuntimeError("body failed")
        except RuntimeError:
            with pytest.warns(
                ResourceWarning,
                match=f"failed to remove postgres container {OWNED_NAME}",
            ):
                product_engine._cleanup_postgres_container(OWNED_NAME)
            raise


@pytest.mark.parametrize(
    ("path", "expected_error"),
    [
        ("normal", None),
        ("body_failure", RuntimeError),
        ("startup_failure", OSError),
    ],
)
def test_postgres_context_invokes_real_cleanup_for_every_exit_path(
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    expected_error: type[BaseException] | None,
) -> None:
    docker_run_names: list[str] = []
    cleanup_commands: list[list[str]] = []

    def fake_run_checked(command: list[str], **kwargs: object) -> None:
        docker_run_names.append(command[command.index("--name") + 1])
        if path == "startup_failure":
            raise OSError("docker run failed")

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if command[:3] == ["docker", "rm", "-f"]:
            cleanup_commands.append(command)
            return subprocess.CompletedProcess(command, 0, stdout=command[-1], stderr="")
        return subprocess.CompletedProcess(command, 0, stdout="1\n", stderr="")

    monkeypatch.setattr(product_engine, "_run_checked", fake_run_checked)
    monkeypatch.setattr(subprocess, "run", fake_run)

    def exercise() -> None:
        with product_engine._postgres_container() as postgres:
            assert postgres.container_name == docker_run_names[0]
            if path == "body_failure":
                raise RuntimeError("body failed")

    if expected_error is None:
        exercise()
    else:
        with pytest.raises(expected_error):
            exercise()

    assert len(docker_run_names) == 1
    assert cleanup_commands == [["docker", "rm", "-f", "-v", docker_run_names[0]]]


@pytest.mark.parametrize("cleanup_exit_code", [0, 37])
def test_integration_gate_runs_cleanup_proof_and_propagates_failure(
    tmp_path: Path, cleanup_exit_code: int,
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    call_log = tmp_path / "commands.log"
    stub = """#!/bin/bash
printf '%s|%s|%s\\n' "${0##*/}" "${RUN_PRODUCT_ENGINE_INTEGRATION:-}" "$*" >> "$VERIFY_CALL_LOG"
if [[ "${0##*/}" == voice-python && "${RUN_PRODUCT_ENGINE_INTEGRATION:-}" == 1 ]]; then
    for arg in "$@"; do
        if [[ "$arg" == tests/test_product_engine_cleanup.py ]]; then
            exit "$CLEANUP_EXIT_CODE"
        fi
    done
fi
exit 0
"""
    for name in ("docker", "voice-python", "backend-python", "engine-python"):
        executable = bin_dir / name
        executable.write_text(stub, encoding="utf-8")
        executable.chmod(0o700)

    result = subprocess.run(
        ["/bin/bash", str(product_engine.ROOT / "scripts/verify_p0_p1.sh"), "integration"],
        cwd=tmp_path,
        env={
            "PATH": f"{bin_dir}:/usr/bin:/bin",
            "VOICE_AGENT_PYTHON": str(bin_dir / "voice-python"),
            "BACKEND_PYTHON": str(bin_dir / "backend-python"),
            "OPENCALL_PYTHON": str(bin_dir / "engine-python"),
            "OPENCALL_ROOT": str(tmp_path / "engine"),
            "VERIFY_CALL_LOG": str(call_log),
            "CLEANUP_EXIT_CODE": str(cleanup_exit_code),
        },
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    calls = call_log.read_text(encoding="utf-8").splitlines()
    assert [call for call in calls if call.startswith("voice-python|1|")] == [
        "voice-python|1|-m pytest tests/test_product_engine_integration.py "
        "tests/test_product_engine_cleanup.py -q"
    ]
    assert result.returncode == cleanup_exit_code, result.stderr
    backend_calls = [call for call in calls if call.startswith("backend-python|")]
    assert len(backend_calls) == (2 if cleanup_exit_code == 0 else 0)


@pytest.mark.parametrize("exit_path", ["normal", "body_exception"])
def test_real_postgres_container_cleanup_removes_container_and_anonymous_volume(
    record_property: Callable[[str, object], None],
    exit_path: str,
) -> None:
    if os.environ.get("RUN_PRODUCT_ENGINE_INTEGRATION") != "1":
        pytest.skip("set RUN_PRODUCT_ENGINE_INTEGRATION=1 to run real Docker cleanup proof")
    product_engine._require_cached_postgres_image()

    container_name = ""
    volume_names: list[str] = []

    def exercise() -> None:
        nonlocal container_name, volume_names
        with product_engine._postgres_container() as postgres:
            inspect = _docker_json(["docker", "inspect", postgres.container_name])
            assert len(inspect) == 1
            inspected_container = inspect[0]
            mounts = _required_dict_list(inspected_container, "Mounts")
            container_id = _required_str(inspected_container, "Id")
            container_name = postgres.container_name
            volume_names = [
                _required_str(mount, "Name")
                for mount in mounts
                if mount.get("Type") == "volume"
            ]
            pgdata_volumes = [
                mount
                for mount in mounts
                if mount.get("Type") == "volume"
                and mount.get("Destination") == "/var/lib/postgresql/data"
            ]
            assert len(pgdata_volumes) == 1
            resource_record = {
                "container_id": container_id,
                "container_name": container_name,
                "exit_path": exit_path,
                "volume_names": volume_names,
                "pgdata_mount": pgdata_volumes[0],
            }
            record_property(
                "postgres_cleanup_resources",
                json.dumps(resource_record, sort_keys=True),
            )
            if exit_path == "body_exception":
                raise RuntimeError("body failed")

    if exit_path == "normal":
        exercise()
    else:
        with pytest.raises(RuntimeError, match="body failed"):
            exercise()

    assert container_name
    assert volume_names
    assert _docker_json(
        [
            "docker",
            "ps",
            "-a",
            "--filter",
            f"name=^{container_name}$",
            "--format",
            "{{json .}}",
        ]
    ) == []
    for volume_name in volume_names:
        assert _docker_json(
            [
                "docker",
                "volume",
                "ls",
                "--filter",
                f"name=^{volume_name}$",
                "--format",
                "{{json .}}",
            ]
        ) == []


def _docker_json(command: list[str]) -> list[dict[str, object]]:
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    if command[:2] == ["docker", "inspect"]:
        decoded = json.loads(result.stdout)
        assert isinstance(decoded, list)
        return [_required_dict(item) for item in decoded]
    return [_required_dict(json.loads(line)) for line in lines]


def _required_dict(value: object) -> dict[str, object]:
    assert isinstance(value, dict)
    return cast(dict[str, object], value)


def _required_dict_list(mapping: dict[str, object], key: str) -> list[dict[str, object]]:
    value = mapping.get(key)
    assert isinstance(value, list)
    return [_required_dict(item) for item in value]


def _required_str(mapping: dict[str, object], key: str) -> str:
    value = mapping.get(key)
    assert isinstance(value, str)
    return value

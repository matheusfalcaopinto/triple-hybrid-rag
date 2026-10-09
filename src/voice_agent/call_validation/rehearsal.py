"""Bounded autonomous rehearsal, explicitly separate from telephone acceptance.

Every layer runs once in a fresh process. Provider substitutions used by the
composed layer cannot affect a running voice server. A failed/missing layer is
never promoted to PASS, and a rehearsal cannot spend the human call budget.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
from urllib.parse import quote, quote_plus

MAX_LLM_REQUESTS = 60
MAX_SECONDS = 600
LLM_ENV_FIELDS = {
    "LLM_API_KEY": "openai_api_key",
    "LLM_MODEL": "openai_model",
    "LLM_BASE_URL": "openai_base_url",
    "LLM_MAX_OUTPUT_TOKENS": "openai_max_output_tokens",
    "LLM_THINKING_ENABLED": "llm_thinking_enabled",
    "LLM_SERVICE_TIER": "llm_service_tier",
}
LLM_ENV_ALIASES = (
    "OPENAI_API_KEY",
    "OPENAI_MODEL",
    "OPENAI_BASE_URL",
    "OPENAI_MAX_OUTPUT_TOKENS",
    "LLM_DEEPSEEK_THINKING_ENABLED",
    "DEEPSEEK_THINKING_ENABLED",
)
DETERMINISTIC_TESTS = (
    "tests/test_call_interaction.py",
    "tests/test_dtmf_pipeline.py",
    "tests/test_call_continuation.py",
    "tests/test_call_suite_store.py",
    "tests/test_call_suite_dispatch.py",
    "tests/test_idle_cancellation.py",
    "tests/test_tool_timeout_uncertainty.py",
    "tests/test_call_suite_post_call.py",
    "tests/test_call_suite_transport.py",
    "tests/test_call_suite_watchdog.py",
    "tests/test_context_timezone.py",
    "tests/test_tool_call_input_preservation.py",
    "tests/test_cartesia_stt.py",
    "tests/test_llm_empty_response.py",
    "tests/test_call_lifecycle.py",
    "tests/test_media_session.py",
)
COMPOSED_CONTRACT_TESTS = (
    "tests/test_call_controls_composed.py",
    "tests/test_call_tools_composed.py",
    "tests/test_call_suite_watchdog_composed.py",
)


class RehearsalBudgetExceeded(RuntimeError):
    """No request may be sent after this exception."""


class RehearsalBudget:
    """SQLite reservations survive worker crashes and count BEFORE requests."""

    def __init__(self, path: Path, *, create: bool = False) -> None:
        self.path = path
        if not create and not path.is_file():
            raise FileNotFoundError(path)
        if create:
            with sqlite3.connect(path) as connection:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS rehearsal_budget "
                    "(id INTEGER PRIMARY KEY CHECK (id = 1), started REAL, requests INTEGER)"
                )
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS rehearsal_llm_requests "
                    "(id INTEGER PRIMARY KEY, layer TEXT, reserved REAL)"
                )
                if connection.execute("SELECT 1 FROM rehearsal_budget").fetchone():
                    raise FileExistsError("rehearsal already started; budget cannot reset")
                connection.execute(
                    "INSERT INTO rehearsal_budget VALUES (1, ?, 0)",
                    (time.monotonic(),),
                )

    def remaining_seconds(self) -> float:
        with sqlite3.connect(self.path) as connection:
            started, _ = connection.execute(
                "SELECT started, requests FROM rehearsal_budget WHERE id = 1"
            ).fetchone()
        elapsed = time.monotonic() - started
        return max(0.0, MAX_SECONDS - elapsed) if elapsed >= 0 else 0.0

    def reserve_llm_request(self, layer: str) -> int:
        with sqlite3.connect(self.path, timeout=5) as connection:
            connection.execute("BEGIN IMMEDIATE")
            started, requests = connection.execute(
                "SELECT started, requests FROM rehearsal_budget WHERE id = 1"
            ).fetchone()
            elapsed = time.monotonic() - started
            if requests >= MAX_LLM_REQUESTS or not 0 <= elapsed < MAX_SECONDS:
                raise RehearsalBudgetExceeded("rehearsal_budget_exhausted")
            request_id = int(requests) + 1
            connection.execute(
                "UPDATE rehearsal_budget SET requests = ? WHERE id = 1",
                (request_id,),
            )
            connection.execute(
                "INSERT INTO rehearsal_llm_requests VALUES (?, ?, ?)",
                (request_id, layer, time.monotonic()),
            )
            return request_id

    def snapshot(self) -> dict[str, Any]:
        with sqlite3.connect(self.path) as connection:
            started, requests = connection.execute(
                "SELECT started, requests FROM rehearsal_budget WHERE id = 1"
            ).fetchone()
        return {
            "max_llm_requests": MAX_LLM_REQUESTS,
            "reserved_llm_requests": requests,
            "max_seconds": MAX_SECONDS,
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "reserved_before_dispatch": True,
        }


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")


def _junit_result(path: Path, exit_code: int) -> dict[str, Any]:
    if not path.is_file():
        return {"status": "INCONCLUSIVE", "reason": "missing_junit_receipt"}
    try:
        root = ET.parse(path).getroot()
        cases = list(root.iter("testcase"))
    except (ET.ParseError, OSError):
        return {"status": "INCONCLUSIVE", "reason": "invalid_junit_receipt"}
    failures = sum(bool(list(case.iter("failure"))) for case in cases)
    errors = sum(bool(list(case.iter("error"))) for case in cases)
    skipped = sum(bool(list(case.iter("skipped"))) for case in cases)
    passed = exit_code == 0 and bool(cases) and not (failures or errors or skipped)
    return {
        "status": "PASS" if passed else "FAIL",
        "tests": len(cases),
        "failures": failures,
        "errors": errors,
        "skipped": skipped,
        "junit": str(path),
        "returncode": exit_code,
        "proof": "isolated deterministic assertions; no provider or phone proof",
    }


def _worker_secret_values(env: dict[str, str]) -> tuple[str, ...]:
    from voice_agent.config import Settings

    values = {
        value
        for source in (Settings().model_dump(), env)
        for name, value in source.items()
        if isinstance(value, str)
        and value
        and name.lower().endswith(("key", "token", "secret", "password"))
    }
    return tuple(sorted(values, key=len, reverse=True))


def _redact_worker_output(output: bytes | str | None, secrets: tuple[str, ...]) -> str:
    text = output.decode("utf-8", errors="replace") if isinstance(output, bytes) else output or ""
    variants = {
        encoded
        for value in secrets
        for encoded in (value, quote(value, safe=""), quote_plus(value))
    }
    for value in sorted(variants, key=len, reverse=True):
        text = text.replace(value, "<redacted>")
    return text


def _prepend_pythonpath(env: dict[str, str], src: Path) -> None:
    current = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{src}:{current}" if current else str(src)


def _selected_llm_environment() -> dict[str, str]:
    from voice_agent.config import Settings

    settings = Settings()
    values = settings.model_dump()
    result: dict[str, str] = {}
    for env_name, field_name in LLM_ENV_FIELDS.items():
        value = values.get(field_name)
        if isinstance(value, bool):
            result[env_name] = "true" if value else "false"
        elif value is not None:
            result[env_name] = str(value)
    return result


def _apply_selected_llm_environment(env: dict[str, str]) -> None:
    for name in LLM_ENV_ALIASES:
        env.pop(name, None)
    env.update(_selected_llm_environment())


def _run_worker(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    output: Path,
    timeout: float,
) -> subprocess.CompletedProcess[str]:
    secrets = _worker_secret_values(env)
    # Capture both file descriptors in memory. Provider DEBUG output can include
    # credentials even before application logging is configured. Never hand the
    # child a persistent log descriptor, including on a timeout or failed run.
    try:
        result = subprocess.run(
            command,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        sanitized = _redact_worker_output(exc.output, secrets)
        output.write_text(sanitized, encoding="utf-8")
        raise subprocess.TimeoutExpired(command, timeout, output=sanitized) from None
    sanitized = _redact_worker_output(result.stdout, secrets)
    output.write_text(sanitized, encoding="utf-8")
    return subprocess.CompletedProcess(command, result.returncode, stdout=sanitized)


def execute_rehearsal(suite: Any, *, enable_providers: bool = False) -> dict[str, Any]:
    """Run each layer exactly once; never mark phone cases or all gates PASS.

    ``suite`` exposes ``repo_root`` and ``run_dir`` (the CLI's SuiteRun).
    Network is used only by the providers worker when explicitly enabled here.
    Calling this twice for the same run is an error, not an implicit retry.
    """
    from .rehearsal_pipeline import PROVIDER_CASES

    repo_root, run_dir = Path(suite.repo_root), Path(suite.run_dir)
    root = run_dir / "rehearsal"
    root.mkdir(parents=False, exist_ok=False)
    budget = RehearsalBudget(Path(suite.db_path), create=True)
    python = repo_root / ".venv/bin/python"
    executable = str(python if python.is_file() else Path(sys.executable))
    layers: dict[str, dict[str, Any]] = {}
    missing = [name for name in DETERMINISTIC_TESTS if not (repo_root / name).is_file()]
    _write_json(
        root / "plan.json",
        {
            "created_before_execution": True,
            "layers": ["deterministic", "composed", "providers"],
            "tests": DETERMINISTIC_TESTS,
            "composed_contract_tests": COMPOSED_CONTRACT_TESTS,
            "provider_cases": PROVIDER_CASES,
            "network_enabled": enable_providers,
            "phone_calls": 0,
            "budget": budget.snapshot(),
            "no_scenario_retries": True,
        },
    )
    env = dict(os.environ)
    _prepend_pythonpath(env, repo_root / "src")
    env["PYTHONUNBUFFERED"] = "1"
    _apply_selected_llm_environment(env)
    deterministic_env = {
        key: value
        for key, value in env.items()
        if not key.endswith(("API_KEY", "AUTH_TOKEN", "ACCESS_TOKEN", "PASSWORD"))
    }
    deterministic_env["VOICE_AGENT_SETTINGS_ENV_FILE"] = "__rehearsal_no_provider_credentials__"
    # The composed contracts instantiate an OpenAI SDK client before replacing
    # its inference boundary. A synthetic value satisfies constructor validation
    # without making any real credential available to these test processes.
    deterministic_env["OPENAI_API_KEY"] = "offline-rehearsal-constructor-only"
    if missing:
        layers["deterministic"] = {"status": "BLOCKED", "missing_tests": missing}
    else:
        junit = root / "deterministic.xml"
        command = [executable, "-m", "pytest", "-q", *DETERMINISTIC_TESTS, f"--junitxml={junit}"]
        with (root / "deterministic.log").open("w") as output:
            try:
                result = subprocess.run(
                    command,
                    cwd=repo_root,
                    env=deterministic_env,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    timeout=min(180.0, budget.remaining_seconds()),
                    check=False,
                )
                layers["deterministic"] = _junit_result(junit, result.returncode)
            except subprocess.TimeoutExpired:
                layers["deterministic"] = {"status": "FAIL", "reason": "test_timeout"}
    contracts: dict[str, Any] = {"status": "NOT_RUN"}
    contracts_junit = root / "composed-contracts.xml"
    if all((repo_root / name).is_file() for name in COMPOSED_CONTRACT_TESTS):
        command = [
            executable,
            "-m",
            "pytest",
            "-q",
            *COMPOSED_CONTRACT_TESTS,
            f"--junitxml={contracts_junit}",
        ]
        with (root / "composed-contracts.log").open("w") as output:
            try:
                result = subprocess.run(
                    command,
                    cwd=repo_root,
                    env=deterministic_env,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    timeout=min(180.0, budget.remaining_seconds()),
                    check=False,
                )
                contracts = _junit_result(contracts_junit, result.returncode)
                contracts["proof"] = "real composed pipeline assertions; controlled providers"
            except subprocess.TimeoutExpired:
                contracts = {"status": "FAIL", "reason": "composed_contract_timeout"}
    else:
        contracts = {"status": "BLOCKED", "reason": "missing_composed_contract_tests"}
    for layer in ("composed", "providers"):
        if layer == "providers" and not enable_providers:
            layers[layer] = {"status": "NOT_RUN", "reason": "providers_disabled"}
            continue
        if layer == "providers" and any(
            layers.get(required, {}).get("status") != "PASS"
            for required in ("deterministic", "composed")
        ):
            layers[layer] = {"status": "BLOCKED", "reason": "prerequisite_layers_not_passed"}
            continue
        if budget.remaining_seconds() <= 0:
            layers[layer] = {"status": "BLOCKED", "reason": "rehearsal_budget_exhausted"}
            continue
        destination = root / layer
        destination.mkdir()
        command = [
            executable,
            "-m",
            __name__,
            "--worker",
            layer,
            "--output",
            str(destination),
            "--budget",
            str(budget.path),
        ]
        try:
            worker_result = _run_worker(
                command,
                cwd=repo_root,
                env=env,
                output=destination / "worker.log",
                timeout=budget.remaining_seconds(),
            )
            receipt = destination / "result.json"
            payload = json.loads(receipt.read_text()) if receipt.is_file() else {}
            if not payload or worker_result.returncode != 0:
                payload = {
                    **payload,
                    "status": "FAIL",
                    "returncode": worker_result.returncode,
                    "reason": payload.get("reason", "worker_receipt_missing_or_failed"),
                }
            if layer == "composed":
                payload["contracts"] = contracts
                if contracts.get("status") != "PASS":
                    payload["flow_status"] = payload.get("status")
                    payload["status"] = "FAIL"
                    payload["reason"] = "composed_contracts_not_passed"
            layers[layer] = payload
        except subprocess.TimeoutExpired:
            layers[layer] = {"status": "FAIL", "reason": "rehearsal_budget_exhausted"}
        except (OSError, ValueError):
            layers[layer] = {"status": "INCONCLUSIVE", "reason": "invalid_worker_receipt"}
    statuses = {value.get("status") for value in layers.values()}
    status = "PASS" if statuses == {"PASS"} else "FAIL" if "FAIL" in statuses else "INCONCLUSIVE"
    summary = {
        "status": status,
        "layers": layers,
        "budget": budget.snapshot(),
        "phone_calls": 0,
        "phone_acceptance": "NOT_RUN",
        "ready_for_calls": False,
        "executed": True,
        "scope": "autonomous rehearsal components; full gate decisions require all receipts",
    }
    _write_json(root / "result.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=("composed", "providers"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", type=Path, required=True)
    args = parser.parse_args()
    import asyncio

    from .rehearsal_pipeline import run_pipeline_rehearsal

    try:
        result = asyncio.run(
            run_pipeline_rehearsal(
                args.output,
                RehearsalBudget(args.budget),
                providers=args.worker == "providers",
            )
        )
    except Exception as exc:
        # Never persist exception text: provider errors can contain credential URLs.
        result = {"status": "FAIL", "reason": type(exc).__name__}
    _write_json(args.output / "result.json", result)
    return 0 if result.get("status") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

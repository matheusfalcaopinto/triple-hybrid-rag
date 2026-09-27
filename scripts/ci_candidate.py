#!/usr/bin/env python3
"""No-publish candidate CI preflight guard.

This module validates immutable checkout inputs and builds a deliberately small
environment for the existing verification fence. Passing these checks is only a
preflight condition; it is not release or hosted-CI certification.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Never

_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_REPOSITORY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_STABLE_VERSION_RE = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+$")

_PRODUCT_FILES = (
    "pyproject.toml",
    "uv.lock",
    "backend/pyproject.toml",
    "backend/uv.lock",
    "frontend/frontend-mookup/package.json",
    "frontend/frontend-mookup/package-lock.json",
    "scripts/verify_p0_p1.sh",
)
_ENGINE_FILES = ("pyproject.toml", "uv.lock")
_DOTENV_ALLOWLIST = {".env.example", ".env.sample", ".env.template"}
_PROPAGATED_ENV_KEYS = {"PATH", "HOME", "USER", "LANG", "LC_ALL", "TMPDIR"}
_REQUIRED_EXECUTABLES = (
    "VOICE_AGENT_PYTHON",
    "BACKEND_PYTHON",
    "OPENCALL_PYTHON",
    "CHROME_EXECUTABLE_PATH",
)


def validate_inputs(env: Mapping[str, str]) -> None:
    """Validate manual dispatch grammar before any checkout or install step."""

    repository = env.get("CI_ENGINE_REPOSITORY", "")
    if not _REPOSITORY_RE.fullmatch(repository):
        raise ValueError("invalid engine repository; expected strict owner/repo")

    engine_sha = env.get("CI_ENGINE_SHA", "")
    if not _SHA_RE.fullmatch(engine_sha):
        raise ValueError("invalid engine commit; expected lowercase 40-character SHA")

    playwright_version = env.get("CI_PLAYWRIGHT_VERSION", "")
    if not _STABLE_VERSION_RE.fullmatch(playwright_version):
        raise ValueError("invalid Playwright version; expected stable N.N.N")


def validate_snapshot(root: Path, engine: Path, env: Mapping[str, str]) -> None:
    """Validate immutable product and engine checkouts before running gates."""

    validate_inputs(env)
    product_sha = env.get("CI_PRODUCT_SHA", "")
    if not _SHA_RE.fullmatch(product_sha):
        raise ValueError("invalid product commit; expected lowercase 40-character SHA")

    product_root = _resolve_dir(root, "product")
    engine_root = _resolve_dir(engine, "engine")
    _validate_independent_roots(product_root, engine_root)

    _validate_git_checkout(product_root, product_sha, "product")
    _validate_git_checkout(engine_root, env["CI_ENGINE_SHA"], "engine")
    _validate_tracked_files(product_root, _PRODUCT_FILES, "product")
    _validate_tracked_files(engine_root, _ENGINE_FILES, "engine")
    _validate_no_dotenv_files(product_root, "product")
    _validate_no_dotenv_files(product_root / "backend", "backend")
    _validate_no_dotenv_files(product_root / "frontend/frontend-mookup", "frontend")
    _validate_no_dotenv_files(engine_root, "engine")


def candidate_environment(root: Path, engine: Path, env: Mapping[str, str]) -> dict[str, str]:
    """Return the stripped environment used for the existing verification fence."""

    validate_inputs(env)
    product_root = _resolve_dir(root, "product")
    engine_root = _resolve_dir(engine, "engine")
    _validate_independent_roots(product_root, engine_root)

    sanitized = {key: env[key] for key in _PROPAGATED_ENV_KEYS if key in env}
    if "UV_EXECUTABLE" in env:
        uv_executable = _required_executable(env["UV_EXECUTABLE"], "UV_EXECUTABLE")
        sanitized["UV_EXECUTABLE"] = str(uv_executable)

    for key in _REQUIRED_EXECUTABLES:
        value = env.get(key)
        if value is None:
            raise ValueError(f"missing runtime path: {key}")
        sanitized[key] = str(_required_executable(value, key))

    playwright_module = _required_playwright_module(env.get("PLAYWRIGHT_MODULE_PATH"))
    sanitized["PLAYWRIGHT_MODULE_PATH"] = str(playwright_module)
    sanitized["OPENCALL_ROOT"] = str(engine_root)

    sanitized.update(
        {
            "CI": "true",
            "PYTHONDONTWRITEBYTECODE": "1",
            "CONVERSATION_AGENT_PROVIDER": "local",
            "PIPECAT_ENABLED": "false",
            "NGROK_ENABLED": "false",
            "UV_PYTHON_DOWNLOADS": "never",
            "RYUK_CONTAINER_IMAGE": "testcontainers/ryuk:0.8.1",
        }
    )
    return sanitized


def main(argv: Sequence[str] | None = None) -> int:
    try:
        parser = _CandidateParser(description="Validate and run no-publish candidate CI.")
        parser.add_argument("phase", choices=("inputs", "snapshot", "run"))
        parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
        parser.add_argument("--engine-root", type=Path, default=None)
        args = parser.parse_args(argv)

        env = os.environ
        if args.phase == "inputs":
            validate_inputs(env)
            print("candidate input preflight passed; this is not certification")
            return 0

        engine_root = args.engine_root
        if engine_root is None:
            opencall_root = env.get("OPENCALL_ROOT")
            if not opencall_root:
                raise ValueError("missing engine root")
            engine_root = Path(opencall_root)

        validate_snapshot(args.root, engine_root, env)
        if args.phase == "snapshot":
            print("candidate snapshot preflight passed; this is not certification")
            return 0

        gate_env = candidate_environment(args.root, engine_root, env)
        product_root = _resolve_dir(args.root, "product")
        try:
            result = subprocess.run(
                ["bash", str(product_root / "scripts/verify_p0_p1.sh"), "all"],
                cwd=product_root,
                env=gate_env,
                check=False,
            )
        except OSError as exc:
            raise ValueError("verification gate failed to start") from exc
        if result.returncode < 0:
            return 128 + abs(result.returncode)
        return result.returncode
    except ValueError as exc:
        print(f"candidate preflight error: {exc}", file=sys.stderr)
        return 1


class _CandidateParser(argparse.ArgumentParser):
    def error(self, _message: str) -> Never:
        raise ValueError("invalid command arguments")


def _resolve_dir(path: Path, label: str) -> Path:
    resolved = path.resolve()
    if not resolved.is_dir():
        raise ValueError(f"{label} checkout is not a directory")
    return resolved


def _validate_independent_roots(product_root: Path, engine_root: Path) -> None:
    if product_root == engine_root:
        raise ValueError("product and engine checkouts must be distinct")
    if product_root.is_relative_to(engine_root) or engine_root.is_relative_to(product_root):
        raise ValueError("product and engine checkouts must not be nested")


def _validate_git_checkout(root: Path, expected_sha: str, label: str) -> None:
    top_level = _git(root, "rev-parse", "--show-toplevel", label=label)
    if Path(top_level).resolve() != root:
        raise ValueError(f"{label} checkout git top-level mismatch")

    head = _git(root, "rev-parse", "HEAD", label=label)
    if head != expected_sha:
        raise ValueError(f"{label} checkout HEAD does not match expected commit")

    status = _git(root, "status", "--porcelain=v1", "--untracked-files=normal", label=label)
    if status:
        raise ValueError(f"{label} checkout must be clean")


def _validate_tracked_files(root: Path, files: Sequence[str], label: str) -> None:
    for relative in files:
        target = root / relative
        if not target.is_file():
            raise ValueError(f"{label} checkout missing required file")
        _git(root, "ls-files", "--error-unmatch", "--", relative, label=label)


def _validate_no_dotenv_files(root: Path, label: str) -> None:
    if not root.is_dir():
        raise ValueError(f"{label} checkout is not a directory")
    for child in root.iterdir():
        if child.name.startswith(".env") and child.name not in _DOTENV_ALLOWLIST:
            raise ValueError(f"{label} checkout contains forbidden dotenv file")


def _required_executable(value: str, label: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        raise ValueError(f"{label} must be an absolute executable path")
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(f"{label} must be an executable file")
    return path


def _required_playwright_module(value: str | None) -> Path:
    if value is None:
        raise ValueError("missing runtime path: PLAYWRIGHT_MODULE_PATH")
    path = Path(value)
    if not path.is_absolute():
        raise ValueError("PLAYWRIGHT_MODULE_PATH must be an absolute directory")
    if not path.is_dir() or not (path / "index.mjs").is_file():
        raise ValueError("PLAYWRIGHT_MODULE_PATH must contain index.mjs")
    return path


def _git(root: Path, *args: str, label: str) -> str:
    git_env = {
        key: os.environ[key]
        for key in ("PATH", "HOME", "USER", "LANG", "LC_ALL")
        if key in os.environ
    }
    git_env["GIT_CONFIG_NOSYSTEM"] = "1"
    git_env["GIT_CONFIG_GLOBAL"] = "/dev/null"
    try:
        result = subprocess.run(
            ["git", "-C", str(root), *args],
            check=False,
            capture_output=True,
            env=git_env,
            text=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"{label} git query timed out") from exc
    except OSError as exc:
        raise ValueError(f"{label} git query failed to start") from exc

    if result.returncode != 0:
        raise ValueError(f"{label} git query failed")
    return result.stdout.strip()


if __name__ == "__main__":
    raise SystemExit(main())

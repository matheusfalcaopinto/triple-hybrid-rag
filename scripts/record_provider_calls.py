#!/usr/bin/env python3
"""Safe helper for intentionally recording provider HTTP calls.

Defaults to a no-network replay posture. Recording modes must be explicit,
and the command prints the exact pytest invocation before running it.
"""

from __future__ import annotations

import argparse
import importlib.util
import shlex
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, cast

DEFAULT_TEST_TARGETS: tuple[str, ...] = ("tests/test_vcr*.py", "tests/cassettes")
RECORD_MODES: tuple[str, ...] = ("none", "once", "rewrite")
CHECK_SUCCESS_MESSAGE = (
    "VCR cassette policy check passed: local config is loadable and redactions are wired."
)


class _CassettePolicyModule(Protocol):
    DEFAULT_CASSETTE_DIR: Path

    def build_vcr_config(self, cassette_dir: Path | None = None) -> dict[str, object]: ...


class _ParsedArgs(Protocol):
    check: bool
    record_mode: str
    run: bool
    allow_live_network: bool
    test_targets: list[str] | None
    pytest_args: list[str]


def build_pytest_command(
    record_mode: str,
    test_targets: Sequence[str],
    extra_pytest_args: Sequence[str],
    *,
    block_network: bool,
) -> list[str]:
    """Build a safe pytest command for recording or replaying provider calls."""

    command = ["uv", "run", "pytest", f"--record-mode={record_mode}"]
    if block_network:
        command.append("--block-network")
    command.extend(test_targets)
    command.extend(extra_pytest_args)
    return command


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare or run pytest-recording provider cassette commands safely.",
        epilog=(
            "Replay safely with --record-mode=none --block-network. "
            "Use once/rewrite only when you intentionally want to refresh cassettes."
        ),
    )
    _ = parser.add_argument(
        "--check",
        action="store_true",
        help="Validate local cassette policy/config without running pytest.",
    )
    _ = parser.add_argument(
        "--record-mode",
        choices=RECORD_MODES,
        default="none",
        help="VCR record mode to use (default: none).",
    )
    _ = parser.add_argument(
        "--run",
        action="store_true",
        help="Execute the generated pytest command instead of printing it.",
    )
    _ = parser.add_argument(
        "--allow-live-network",
        action="store_true",
        help="Allow live network access when record-mode is once or rewrite.",
    )
    _ = parser.add_argument(
        "--test-target",
        dest="test_targets",
        action="append",
        help="Additional pytest target to include (repeatable).",
    )
    _ = parser.add_argument(
        "pytest_args",
        nargs=argparse.REMAINDER,
        help="Additional arguments forwarded to pytest after --.",
    )
    return parser


def _normalize_extra_args(pytest_args: Sequence[str]) -> list[str]:
    if pytest_args[:1] == ["--"]:
        return list(pytest_args[1:])
    return list(pytest_args)


def _load_cassette_policy() -> _CassettePolicyModule:
    module_path = Path(__file__).resolve().parents[1] / "tests" / "cassettes" / "cassette_policy.py"
    spec = importlib.util.spec_from_file_location(
        "record_provider_calls_cassette_policy", module_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load cassette policy from {module_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return cast(_CassettePolicyModule, cast(object, module))


def _validate_cassette_policy() -> list[str]:
    policy = _load_cassette_policy()
    config = policy.build_vcr_config()

    problems: list[str] = []
    if (
        policy.DEFAULT_CASSETTE_DIR.name != "cassettes"
        or policy.DEFAULT_CASSETTE_DIR.parent.name != "tests"
    ):
        problems.append(f"cassette directory is not repo-local: {policy.DEFAULT_CASSETTE_DIR}")

    expected_filters = {
        "filter_headers": ["authorization", "cookie", "set-cookie"],
        "filter_query_parameters": ["api_key", "token", "password"],
        "filter_post_data_parameters": ["password", "secret", "client_secret"],
    }
    for config_key, expected_values in expected_filters.items():
        value = config.get(config_key)
        if not isinstance(value, list):
            problems.append(f"{config_key} is missing or not a list")
            continue

        value_list = cast(list[object], value)
        normalized_value = {str(item).lower() for item in value_list}
        for expected_value in expected_values:
            if expected_value not in normalized_value:
                problems.append(f"{config_key} missing {expected_value}")

    for hook_name in ("before_record_request", "before_record_response"):
        hook = config.get(hook_name)
        if not callable(hook):
            problems.append(f"{hook_name} is missing or not callable")

    return problems


def _run_check() -> int:
    problems = _validate_cassette_policy()
    if problems:
        print("VCR cassette policy check failed:")
        for problem in problems:
            print(f"- {problem}")
        return 1

    print(CHECK_SUCCESS_MESSAGE)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    parsed = cast(_ParsedArgs, cast(object, parser.parse_args(argv)))

    if parsed.check:
        return _run_check()

    test_targets = tuple(parsed.test_targets or DEFAULT_TEST_TARGETS)
    extra_args = _normalize_extra_args(parsed.pytest_args)
    block_network = parsed.record_mode == "none"
    command = build_pytest_command(
        parsed.record_mode,
        test_targets,
        extra_args,
        block_network=block_network,
    )

    if parsed.record_mode in {"once", "rewrite"} and not parsed.allow_live_network:
        print(shlex.join(command))
        print("Live recording requires --allow-live-network and intentional API credentials.")
        print("Use --record-mode=none --block-network for safe replay runs.")
        return 0

    if not parsed.run:
        print(shlex.join(command))
        return 0

    completed = subprocess.run(command, check=False)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

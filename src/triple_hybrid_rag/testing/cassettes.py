"""Packaged cassette policy validation and safe pytest command construction."""

from __future__ import annotations

import argparse
import glob
import importlib.util
import shlex
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

DEFAULT_TEST_TARGETS: tuple[str, ...] = ("tests/test_vcr*.py", "tests/cassettes")
RECORD_MODES: tuple[str, ...] = ("none", "once", "rewrite")
NETWORK_FLAG_NAMES: tuple[str, ...] = ("--block-network", "--allow-network", "--disable-socket")
CHECK_SUCCESS_MESSAGE = (
    "VCR cassette policy check passed: local config is loadable and redactions are wired."
)


class CassettePolicyModule(Protocol):
    DEFAULT_CASSETTE_DIR: Path

    def build_vcr_config(self, cassette_dir: Path | None = None) -> dict[str, object]: ...


@dataclass(frozen=True)
class CassettePolicyCheckResult:
    passed: bool
    problems: tuple[str, ...]

    def diagnostics(self) -> str:
        if self.passed:
            return CHECK_SUCCESS_MESSAGE
        return "VCR cassette policy check failed:\n" + "\n".join(
            f"- {problem}" for problem in self.problems
        )


def build_pytest_command(
    record_mode: str,
    test_targets: Sequence[str],
    extra_pytest_args: Sequence[str],
    *,
    block_network: bool,
) -> list[str]:
    """Build a safe pytest command for provider cassette replay or recording."""

    if record_mode not in RECORD_MODES:
        allowed = ", ".join(RECORD_MODES)
        raise ValueError(f"record_mode must be one of: {allowed}")
    validate_extra_pytest_args(extra_pytest_args)
    command = [sys.executable, "-m", "pytest", f"--record-mode={record_mode}"]
    if block_network:
        command.append("--block-network")
    command.extend(str(target) for target in test_targets)
    command.extend(str(arg) for arg in extra_pytest_args)
    return command


def validate_extra_pytest_args(pytest_args: Sequence[str]) -> None:
    """Reject pytest args that would override cassette safety controls."""

    args = list(pytest_args)
    for index, arg in enumerate(args):
        if arg == "--record-mode" or arg.startswith("--record-mode="):
            raise ValueError("extra pytest args must not override --record-mode")
        if arg in NETWORK_FLAG_NAMES or any(
            arg.startswith(f"{name}=") for name in NETWORK_FLAG_NAMES
        ):
            raise ValueError("extra pytest args must not override cassette network flags")
        if arg == "-o" and index + 1 < len(args):
            option = args[index + 1]
            if "record_mode" in option or "socket" in option or "network" in option:
                raise ValueError("extra pytest -o args must not override cassette safety controls")


def resolve_test_targets(
    test_targets: Sequence[str],
    *,
    cwd: Path | None = None,
) -> tuple[str, ...]:
    """Resolve globs and require explicit existing pytest targets."""

    root = (cwd or Path.cwd()).resolve()
    resolved: list[str] = []
    for raw_target in test_targets:
        target = str(raw_target)
        if _contains_glob(target):
            matches = sorted(glob.glob(str(root / target)))
            if not matches:
                raise FileNotFoundError(f"test target glob matched no files: {target}")
            resolved.extend(_display_path(Path(match), root) for match in matches)
            continue
        target_path = Path(target)
        if not target_path.is_absolute():
            target_path = root / target_path
        if not target_path.exists():
            raise FileNotFoundError(f"test target does not exist: {target}")
        resolved.append(_display_path(target_path, root))
    return tuple(dict.fromkeys(resolved))


def _contains_glob(target: str) -> bool:
    return any(character in target for character in "*?[")


def _display_path(path: Path, root: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return resolved.as_posix()


def default_cassette_policy_path() -> Path:
    """Return the repository-local cassette policy path when running from a checkout."""

    return Path.cwd() / "tests" / "cassettes" / "cassette_policy.py"


def load_cassette_policy(policy_path: Path | None = None) -> CassettePolicyModule:
    """Load an explicit cassette policy module without importing from tests as a package."""

    module_path = (policy_path or default_cassette_policy_path()).expanduser().resolve()
    if not module_path.is_file():
        raise FileNotFoundError(f"cassette policy file not found: {module_path}")
    spec = importlib.util.spec_from_file_location("triple_hybrid_rag_cassette_policy", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load cassette policy from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return cast(CassettePolicyModule, cast(object, module))


def validate_cassette_policy(
    *, policy_path: Path | None = None, cassette_dir: Path | None = None
) -> CassettePolicyCheckResult:
    """Validate VCR policy redaction hooks and safe repository-local cassette config."""

    problems: list[str] = []
    try:
        policy = load_cassette_policy(policy_path)
        config = policy.build_vcr_config(cassette_dir=cassette_dir)
    except Exception as exc:
        return CassettePolicyCheckResult(False, (str(exc),))

    default_dir = getattr(policy, "DEFAULT_CASSETTE_DIR", None)
    if not isinstance(default_dir, Path):
        problems.append("DEFAULT_CASSETTE_DIR is missing or not a pathlib.Path")
    elif default_dir.name != "cassettes" or default_dir.parent.name != "tests":
        problems.append(f"cassette directory is not repo-local: {default_dir}")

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
        normalized_value = {str(item).lower() for item in cast(list[object], value)}
        for expected_value in expected_values:
            if expected_value not in normalized_value:
                problems.append(f"{config_key} missing {expected_value}")

    for hook_name in ("before_record_request", "before_record_response"):
        hook = config.get(hook_name)
        if not callable(hook):
            problems.append(f"{hook_name} is missing or not callable")

    _validate_redaction_behavior(config, problems)
    return CassettePolicyCheckResult(not problems, tuple(problems))


def _validate_redaction_behavior(config: Mapping[str, object], problems: list[str]) -> None:
    before_request = config.get("before_record_request")
    before_response = config.get("before_record_response")
    if not callable(before_request) or not callable(before_response):
        return

    class _Request:
        uri = "https://example.test/search?api_key=secret-token&q=ok"
        headers = {"authorization": "Bearer secret-token", "x-other": "token=secret-token"}
        body = b'{"client_secret":"secret-token","prompt":"hello"}'

    try:
        redacted_request = before_request(_Request())
        redacted_response = before_response(
            {"body": {"string": b'{"token":"secret-token","answer":"ok"}'}}
        )
    except Exception as exc:
        problems.append(f"redaction hooks raised during validation: {exc}")
        return

    rendered = f"{getattr(redacted_request, 'uri', '')} {getattr(redacted_request, 'headers', {})} {getattr(redacted_request, 'body', b'')} {redacted_response}"
    if "secret-token" in rendered:
        problems.append("redaction hooks did not scrub a synthetic secret token")


def normalize_extra_args(pytest_args: Sequence[str]) -> list[str]:
    if list(pytest_args[:1]) == ["--"]:
        return list(pytest_args[1:])
    return list(pytest_args)


def add_cassette_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--check", action="store_true", help="Validate cassette policy only.")
    parser.add_argument("--record-mode", choices=RECORD_MODES, default="none")
    parser.add_argument("--run", action="store_true", help="Execute pytest instead of printing it.")
    parser.add_argument(
        "--allow-live-network",
        action="store_true",
        help="Allow live network access when record-mode is once or rewrite.",
    )
    parser.add_argument("--policy-path", type=Path, default=None)
    parser.add_argument("--cassette-dir", type=Path, default=None)
    parser.add_argument("--test-target", dest="test_targets", action="append")
    parser.add_argument("pytest_args", nargs=argparse.REMAINDER)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare or run pytest-recording provider cassette commands safely.",
        epilog=(
            "Replay safely with --record-mode=none --block-network. "
            "Use once/rewrite only when you intentionally want to refresh cassettes."
        ),
    )
    add_cassette_arguments(parser)
    return parser


def run_cassette_command(argv: Sequence[str] | argparse.Namespace | None = None) -> int:
    parsed = argv if isinstance(argv, argparse.Namespace) else build_parser().parse_args(argv)
    if parsed.check:
        result = validate_cassette_policy(
            policy_path=parsed.policy_path,
            cassette_dir=parsed.cassette_dir,
        )
        print(result.diagnostics())
        return 0 if result.passed else 1

    test_targets = resolve_test_targets(tuple(parsed.test_targets or DEFAULT_TEST_TARGETS))
    extra_args = normalize_extra_args(parsed.pytest_args)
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

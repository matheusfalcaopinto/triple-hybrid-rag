"""Run curated pytest groups for Triple-Hybrid-RAG."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import cast

REPO_ROOT = Path(__file__).resolve().parents[1]
TESTS_ROOT = REPO_ROOT / "tests"
DASHBOARD_TESTS_ROOT = REPO_ROOT / "dashboard" / "backend" / "tests"

GROUP_EXPRESSIONS: dict[str, str] = {
    "unit": "not (contract or integration or e2e or security or slow or requires_docker or requires_api_key or requires_gpu or requires_browser)",
    "contract": "contract",
    "integration": "integration",
    "dashboard": "contract or integration",
    "all-safe": "not (security or slow or requires_docker or requires_api_key or requires_gpu or requires_browser)",
    "ci": "not (security or slow or requires_docker or requires_api_key or requires_gpu or requires_browser)",
}

GROUP_PATHS: dict[str, tuple[Path, ...]] = {
    "unit": (TESTS_ROOT,),
    "contract": (TESTS_ROOT,),
    "integration": (TESTS_ROOT,),
    "dashboard": (DASHBOARD_TESTS_ROOT,),
    "all-safe": (TESTS_ROOT,),
    "ci": (TESTS_ROOT,),
}


def pytest_expression_for_group(group: str) -> str:
    try:
        return GROUP_EXPRESSIONS[group]
    except KeyError as error:
        available_groups = ", ".join(sorted(GROUP_EXPRESSIONS))
        raise ValueError(
            f"Unknown test group: {group}. Available groups: {available_groups}"
        ) from error


def build_pytest_command(group: str, *, block_network: bool = False) -> list[str]:
    test_paths = GROUP_PATHS[group]
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-m",
        pytest_expression_for_group(group),
        *[str(path) for path in test_paths],
    ]
    if block_network:
        command.append("--block-network")
    return command


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument(
        "--group",
        required=True,
        choices=sorted(GROUP_EXPRESSIONS),
        help="Test group to run",
    )
    _ = parser.add_argument(
        "--block-network",
        action="store_true",
        help="Block socket and DNS access while running the selected group",
    )
    args = parser.parse_args()
    group = cast(str, args.group)
    block_network = cast(bool, args.block_network)

    completed = subprocess.run(
        build_pytest_command(group, block_network=block_network),
        cwd=REPO_ROOT,
        check=False,
    )
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())

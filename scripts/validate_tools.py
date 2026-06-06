# pyright: reportMissingImports=false
"""Validate repository tool schemas against provider API expectations."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass
class CliArgs:
    """Parsed command-line arguments."""

    check: bool = False
    repo_root: Path | None = None


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _ensure_src_on_path(repo_root: Path) -> None:
    src_path = str(repo_root / "src")
    if src_path not in sys.path:
        sys.path.insert(0, src_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--check", action="store_true", help="Validate tool schemas")
    _ = parser.add_argument("--repo-root", type=Path, help="Repository root to validate")
    args = CliArgs()
    _ = parser.parse_args(namespace=args)

    repo_root = args.repo_root if args.repo_root is not None else _repo_root()
    _ensure_src_on_path(repo_root)

    from triple_hybrid_rag.tool_validator import (  # noqa: PLC0415
        discover_repository_tool_schemas,
        validate_tool_schemas,
    )

    candidates = discover_repository_tool_schemas(repo_root)
    report = validate_tool_schemas(candidates)
    if report.errors:
        for error in report.errors:
            print(error.format(), file=sys.stderr)
        return 1

    if args.check:
        print(f"{report.checked_count} tool schemas validated")
    else:
        print(f"Tool schemas are valid: {repo_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

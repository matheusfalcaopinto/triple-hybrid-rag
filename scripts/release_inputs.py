"""Check local release inputs without installing, resolving or contacting a registry.

This checks Python lock freshness and npm's direct manifest/lock agreement. npm ci
in the image build still owns complete npm graph/install validation. Git tracking,
immutable image/engine inputs and deployed gates are separate release requirements.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

LOCKS = ("uv.lock", "backend/uv.lock", "frontend/frontend-mookup/package-lock.json")
MANIFESTS = ("pyproject.toml", "backend/pyproject.toml", "frontend/frontend-mookup/package.json")


def validate_files(root: Path) -> None:
    for relative in (*LOCKS, *MANIFESTS):
        if not (root / relative).is_file():
            raise ValueError(f"Missing release input: {relative}")
    for relative in LOCKS:
        result = subprocess.run(
            ["git", "check-ignore", "--no-index", "--quiet", "--", relative],
            cwd=root, capture_output=True, timeout=30, check=False,
        )
        if result.returncode == 0:
            raise ValueError(f"Release input is ignored by Git: {relative}")
        if result.returncode != 1:
            raise ValueError("Cannot inspect Git ignore rules; run inside the candidate checkout.")


def validate_npm_manifest(root: Path) -> None:
    frontend = root / "frontend/frontend-mookup"
    try:
        package = json.loads((frontend / "package.json").read_text(encoding="utf-8"))
        lock = json.loads((frontend / "package-lock.json").read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeError) as error:
        raise ValueError("Frontend package manifest or lock contains invalid JSON.") from error
    if not isinstance(package, dict) or not isinstance(lock, dict):
        raise ValueError("Frontend package manifest and lock must be JSON objects.")
    packages = lock.get("packages")
    if lock.get("lockfileVersion") != 3 or not isinstance(packages, dict):
        raise ValueError("Frontend requires the existing npm lockfileVersion 3 format.")
    locked_package = packages.get("")
    if not isinstance(locked_package, dict):
        raise ValueError("Frontend lock is missing its root package metadata.")
    for field in ("dependencies", "devDependencies", "optionalDependencies", "peerDependencies"):
        declared = package.get(field, {})
        locked = locked_package.get(field, {})
        if not isinstance(declared, dict) or declared != locked:
            raise ValueError(f"Frontend package.json/package-lock.json disagree on {field}.")


def validate_python_locks(root: Path, uv: str) -> None:
    for relative in (".", "backend"):
        result = subprocess.run(
            [uv, "lock", "--check", "--offline"],
            cwd=root / relative, capture_output=True, timeout=60, check=False,
        )
        if result.returncode:
            # Resolver diagnostics may contain private index URLs. Keep the ordinary
            # gate output actionable without echoing registry configuration.
            raise ValueError(
                f"Python lock validation failed for {relative} (uv exit {result.returncode}). "
                "Inspect with uv lock --check --offline in that directory."
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--uv", default=os.environ.get("UV_EXECUTABLE", "uv"))
    args = parser.parse_args()
    try:
        root = args.root.resolve()
        validate_files(root)
        validate_npm_manifest(root)
        validate_python_locks(root, args.uv)
    except (ValueError, OSError, subprocess.TimeoutExpired) as error:
        print(f"Release input check failed: {error}", file=sys.stderr)
        return 1
    print("Python locks are current; npm direct manifest specifications agree.")
    print("Local input check only; not a release certification or proof of a committed snapshot.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

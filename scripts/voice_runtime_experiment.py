#!/usr/bin/env python3
"""Thin entrypoint for the runtime experiment CLI.

This script is intentionally small: it only sets up the import path and
delegates to ``voice_agent.runtime_experiments.cli``. It never performs
provider I/O on its own.
"""

from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from voice_agent.runtime_experiments.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())

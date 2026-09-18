from __future__ import annotations

import importlib.util
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

BUILDER_PATH = Path(
    "/mnt/nvme1tb/.thr-completion-resume-20260911/id45-next-wave/draft/build_overlay.py"
)
_OVERLAY_ROOT: Path | None = None


def _build_overlay() -> Path:
    destination = Path(tempfile.mkdtemp(prefix="thr-id45-release-overlay-")) / "overlay"
    spec = importlib.util.spec_from_file_location("id45_release_overlay_builder", BUILDER_PATH)
    assert spec is not None and spec.loader is not None
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    builder.assemble(destination)
    return destination


def pytest_sessionstart(session: pytest.Session) -> None:
    global _OVERLAY_ROOT
    _OVERLAY_ROOT = _build_overlay()
    sys.path.insert(0, str(_OVERLAY_ROOT / "src"))


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    if _OVERLAY_ROOT is not None:
        shutil.rmtree(_OVERLAY_ROOT.parent, ignore_errors=True)

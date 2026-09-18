"""Serve the packaged dashboard against an explicitly configured database."""

from __future__ import annotations

import os
import sys
from importlib import import_module
from importlib.resources import files
from pathlib import Path
from typing import Any


def _load_dashboard_module() -> Any:
    """Keep editable backend imports aligned with the selected library checkout."""
    source_parent = Path(__file__).resolve().parents[1]
    checkout = source_parent.parent
    expected = checkout / "dashboard/backend/main.py"
    if source_parent.name == "src" and expected.is_file():
        loaded = sys.modules.get("dashboard.backend.main")
        if loaded is not None and Path(str(loaded.__file__)).resolve() != expected.resolve():
            raise RuntimeError("A different dashboard build is already loaded; restart the server")
        dashboard_package = sys.modules.get("dashboard")
        if dashboard_package is not None:
            paths = {Path(path).resolve() for path in getattr(dashboard_package, "__path__", ())}
            if (checkout / "dashboard").resolve() not in paths:
                raise RuntimeError(
                    "A different dashboard package is already loaded; restart the server"
                )
        # Editable library imports can coexist with an older wheel's forced-included
        # dashboard. Resolve the sibling source package before site-packages.
        sys.path.insert(0, str(checkout))
    return import_module("dashboard.backend.main")


def create_app() -> Any:
    """Load the API and prebuilt UI without npm, Compose, or startup migrations."""
    state_root = Path(os.getenv("XDG_DATA_HOME", str(Path.home() / ".local/share")))
    os.environ.setdefault(
        "THR_DASHBOARD_DOCUMENT_STORAGE_DIR",
        str(state_root / "triple-hybrid-rag" / "documents"),
    )
    from starlette.staticfiles import StaticFiles

    app = _load_dashboard_module().app

    static_dir = files("dashboard").joinpath("frontend/dist")
    if not static_dir.joinpath("index.html").is_file():
        raise RuntimeError("Packaged dashboard assets missing; build the frontend before the wheel")
    if not any(getattr(route, "name", None) == "dashboard-ui" for route in app.routes):
        app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="dashboard-ui")
    return app


def serve(
    *,
    host: str = "127.0.0.1",
    port: int = 8009,
    ssl_certfile: Path | None = None,
    ssl_keyfile: Path | None = None,
) -> None:
    """Start a single local API/UI process; schema changes remain explicit."""
    import uvicorn

    if bool(ssl_certfile) != bool(ssl_keyfile):
        raise ValueError("A TLS certificate and private key must be supplied together")
    for path in (ssl_certfile, ssl_keyfile):
        if path is not None and not path.is_file():
            raise FileNotFoundError(f"TLS file does not exist: {path}")
    uvicorn.run(
        create_app(),
        host=host,
        port=port,
        ssl_certfile=str(ssl_certfile) if ssl_certfile else None,
        ssl_keyfile=str(ssl_keyfile) if ssl_keyfile else None,
    )

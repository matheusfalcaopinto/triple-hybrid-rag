"""Development process runner for the dashboard.

Starts the FastAPI backend and Vite frontend together so local development only
needs one command.
"""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIR = PROJECT_ROOT / "dashboard" / "frontend"
POSTGRES_HEALTH_TIMEOUT_SECONDS = 60


def _build_parser() -> argparse.ArgumentParser:
    """Build the dashboard development runner parser.

    Returns:
        Parser for the ``thr-dashboard`` compatibility entrypoint.
    """

    parser = argparse.ArgumentParser(
        prog="thr-dashboard",
        description="Start the Triple-Hybrid-RAG dashboard backend and frontend.",
    )
    parser.add_argument(
        "--print-command",
        action="store_true",
        help="Print the equivalent backend/frontend start commands without running services.",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Serve the prebuilt UI and API without starting infrastructure",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host for the packaged server")
    parser.add_argument("--port", default=8009, type=int, help="Port for the packaged server")
    parser.add_argument("--ssl-certfile", type=Path, help="PEM certificate for the packaged server")
    parser.add_argument("--ssl-keyfile", type=Path, help="PEM private key for the packaged server")
    return parser


def _print_start_commands() -> None:
    """Print actionable dashboard start commands without starting services."""

    print("Dashboard start commands:")
    print("  Backend: uv run python -m dashboard.backend.main")
    print("  Frontend: cd dashboard/frontend && npm run dev")
    print("  Combined: uv run thr-dashboard")
    print("  Packaged: thr-dashboard --serve --host 127.0.0.1 --port 8009")


def _ensure_command_exists(command: str) -> None:
    """Raise a clear error when a required executable is missing.

    Args:
        command: Executable name to find on PATH.

    Raises:
        RuntimeError: If the executable cannot be found.
    """
    if shutil.which(command) is None:
        raise RuntimeError(f"Required command not found on PATH: {command}")


def _install_frontend_dependencies() -> None:
    """Install npm dependencies when node_modules is missing.

    Raises:
        subprocess.CalledProcessError: If npm install fails.
    """
    node_modules = FRONTEND_DIR / "node_modules"
    if node_modules.exists():
        return

    print("📦 Installing frontend dependencies with npm install...")
    _ = subprocess.run(["npm", "install"], cwd=FRONTEND_DIR, check=True)


def _start_infrastructure() -> None:
    """Start required Docker Compose infrastructure for the dashboard.

    Raises:
        RuntimeError: If Docker is not installed.
        subprocess.CalledProcessError: If Docker Compose fails.
    """
    _ensure_command_exists("docker")
    print("🐘 Starting PostgreSQL with Docker Compose...")
    _ = subprocess.run(
        ["docker", "compose", "up", "-d", "postgres"],
        cwd=PROJECT_ROOT,
        check=True,
    )


def _wait_for_postgres() -> None:
    """Wait until the Compose PostgreSQL service accepts connections.

    Raises:
        RuntimeError: If PostgreSQL does not become healthy in time.
    """
    print("⏳ Waiting for PostgreSQL to accept connections...")
    deadline = time.monotonic() + POSTGRES_HEALTH_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        result = subprocess.run(
            [
                "docker",
                "compose",
                "exec",
                "-T",
                "postgres",
                "pg_isready",
                "-U",
                "postgres",
                "-d",
                "rag_db",
            ],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            print("✅ PostgreSQL is ready")
            return
        time.sleep(1)

    raise RuntimeError(
        f"PostgreSQL did not become ready within {POSTGRES_HEALTH_TIMEOUT_SECONDS} seconds"
    )


def _start_process(name: str, command: list[str], cwd: Path) -> subprocess.Popen[str]:
    """Start a child process in its own process group.

    Args:
        name: Friendly name used in console output.
        command: Command and arguments to execute.
        cwd: Working directory for the child process.

    Returns:
        The started process handle.
    """
    print(f"▶️  Starting {name}: {' '.join(command)}")
    return subprocess.Popen(command, cwd=cwd, start_new_session=True, text=True)


def _stop_process(name: str, process: subprocess.Popen[str]) -> None:
    """Terminate a child process and its process group gracefully.

    Args:
        name: Friendly name used in console output.
        process: Process to stop.
    """
    if process.poll() is not None:
        return

    print(f"🛑 Stopping {name}...")
    try:
        os.killpg(process.pid, signal.SIGTERM)
        _ = process.wait(timeout=10)
    except ProcessLookupError:
        return
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        _ = process.wait()


def _wait_for_processes(processes: dict[str, subprocess.Popen[str]]) -> int:
    """Wait until one process exits, then return its exit code.

    Args:
        processes: Mapping of friendly process names to handles.

    Returns:
        Exit code from the first process that exits.
    """
    while True:
        for name, process in processes.items():
            return_code = process.poll()
            if return_code is not None:
                print(f"⚠️  {name} exited with code {return_code}")
                return return_code
        time.sleep(0.5)


def main(argv: list[str] | None = None) -> int:
    """Run the dashboard backend and frontend with one command.

    Args:
        argv: Optional command-line arguments for tests and adapters.

    Returns:
        Process exit code.
    """
    args = _build_parser().parse_args(argv)
    if args.print_command:
        _print_start_commands()
        return 0

    if args.serve or not (FRONTEND_DIR / "package.json").is_file():
        from triple_hybrid_rag.dashboard_server import serve

        if bool(args.ssl_certfile) != bool(args.ssl_keyfile):
            raise ValueError("Both --ssl-certfile and --ssl-keyfile are required for TLS")
        if args.ssl_certfile:
            serve(
                host=args.host,
                port=args.port,
                ssl_certfile=args.ssl_certfile,
                ssl_keyfile=args.ssl_keyfile,
            )
        else:
            serve(host=args.host, port=args.port)
        return 0

    if args.ssl_certfile or args.ssl_keyfile:
        raise ValueError("Use --serve with --ssl-certfile and --ssl-keyfile")

    processes: dict[str, subprocess.Popen[str]] = {}
    try:
        _ensure_command_exists("npm")
        _start_infrastructure()
        _wait_for_postgres()
        _install_frontend_dependencies()

        backend = _start_process(
            "backend",
            [sys.executable, "-m", "dashboard.backend.main"],
            PROJECT_ROOT,
        )
        processes["backend"] = backend
        frontend = _start_process("frontend", ["npm", "run", "dev"], FRONTEND_DIR)
        processes["frontend"] = frontend

        print("\n✅ Dashboard is starting")
        print("   Frontend: https://localhost:5173 or http://localhost:5173")
        print("   Backend:  https://localhost:8009 or http://localhost:8009")
        print("   Press Ctrl+C to stop both servers.\n")

        return _wait_for_processes(processes)
    except KeyboardInterrupt:
        print("\nReceived Ctrl+C, shutting down dashboard...")
        return 0
    finally:
        for process_name, child_process in processes.items():
            _stop_process(process_name, child_process)


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Any, cast

from fastapi.testclient import TestClient

from triple_hybrid_rag.infrastructure.docker_runtime import (
    ContainerSnapshot,
    DockerRuntimeManager,
    WorkerHealthLoop,
    WorkerRole,
    WorkerSpec,
    default_worker_specs,
    reset_docker_runtime_manager,
)

ADMIN_HEADERS = {
    "X-Subject-ID": "alice",
    "X-Subject-Roles": "admin",
}


def test_health_detects_running_worker() -> None:
    manager = DockerRuntimeManager(adapter=FakeDockerAdapter.running())

    runtime_status = manager.status()
    workers = {worker.role: worker for worker in runtime_status.workers}

    assert runtime_status.docker_available is True
    assert workers[WorkerRole.OCR].health.value == "healthy"
    assert workers[WorkerRole.OCR].accepting_new_work is True
    assert runtime_status.metadata["healthy_count"] == 3


def test_drain_stops_new_tasks_without_requiring_live_docker() -> None:
    adapter = FakeDockerAdapter.running()
    manager = DockerRuntimeManager(adapter=adapter)

    runtime_status = manager.drain(WorkerRole.EMBEDDING)
    workers = {worker.role: worker for worker in runtime_status.workers}

    assert adapter.drained == [WorkerRole.EMBEDDING]
    assert workers[WorkerRole.EMBEDDING].desired_accepting_new_work is False
    assert workers[WorkerRole.EMBEDDING].accepting_new_work is False
    assert workers[WorkerRole.OCR].accepting_new_work is True


def test_resume_restarts_and_reenables_workers() -> None:
    adapter = FakeDockerAdapter.running()
    manager = DockerRuntimeManager(adapter=adapter)
    manager.drain("web_fetch")

    runtime_status = manager.resume("web_fetch")
    workers = {worker.role: worker for worker in runtime_status.workers}

    assert adapter.resumed == [WorkerRole.WEB_FETCH]
    assert workers[WorkerRole.WEB_FETCH].desired_accepting_new_work is True
    assert workers[WorkerRole.WEB_FETCH].accepting_new_work is True


def test_health_loop_exposes_safe_local_metrics() -> None:
    manager = DockerRuntimeManager(adapter=FakeDockerAdapter.running())
    loop = WorkerHealthLoop(manager, interval_seconds=5.0)

    asyncio.run(loop.run_once())
    metrics = loop.metrics()

    assert metrics["runtime"] == "docker"
    assert metrics["worker_count"] == 3
    assert metrics["healthy_count"] == 3
    assert metrics["health_loop_running"] is False


def test_cli_workers_status_uses_injected_runtime_manager(monkeypatch: Any, capsys: Any) -> None:
    manager = DockerRuntimeManager(adapter=FakeDockerAdapter.running())
    reset_docker_runtime_manager(manager)
    monkeypatch.setattr(sys, "argv", ["thr", "workers", "status", "--json"])

    try:
        from triple_hybrid_rag import cli

        cli.main()
    finally:
        reset_docker_runtime_manager(None)

    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == "workers status"
    assert payload["docker_available"] is True
    assert {worker["role"] for worker in payload["workers"]} == {"ocr", "embedding", "web_fetch"}


def test_admin_workers_api_status_drain_and_resume(monkeypatch: Any) -> None:
    _install_dashboard_dependency_stubs()
    main = _load_dashboard_main()
    manager = DockerRuntimeManager(adapter=FakeDockerAdapter.running())
    monkeypatch.setattr(main, "get_docker_runtime_manager", lambda: manager)

    try:
        client = TestClient(main.app)
        status_response = client.get("/v1/admin/workers", headers=ADMIN_HEADERS)
        drain_response = client.post(
            "/v1/admin/workers/drain",
            json={"role": "ocr"},
            headers=ADMIN_HEADERS,
        )
        resume_response = client.post(
            "/v1/admin/workers/resume",
            json={"role": "ocr"},
            headers=ADMIN_HEADERS,
        )
    finally:
        main.app.dependency_overrides.clear()

    assert status_response.status_code == 200
    assert status_response.json()["workers_runtime"]["metadata"]["worker_count"] == 3
    assert drain_response.status_code == 200
    drained_workers = drain_response.json()["workers_runtime"]["workers"]
    assert next(worker for worker in drained_workers if worker["role"] == "ocr")[
        "accepting_new_work"
    ] is False
    assert resume_response.status_code == 200
    resumed_workers = resume_response.json()["workers_runtime"]["workers"]
    assert next(worker for worker in resumed_workers if worker["role"] == "ocr")[
        "accepting_new_work"
    ] is True


def test_admin_workers_api_requires_admin_role(monkeypatch: Any) -> None:
    _install_dashboard_dependency_stubs()
    main = _load_dashboard_main()
    monkeypatch.setattr(
        main,
        "get_docker_runtime_manager",
        lambda: DockerRuntimeManager(adapter=FakeDockerAdapter.running()),
    )

    try:
        response = TestClient(main.app).get("/v1/admin/workers", headers={"X-Subject-ID": "alice"})
    finally:
        main.app.dependency_overrides.clear()

    assert response.status_code == 403
    assert response.json()["detail"]["reason"] == "admin_role_required"


class FakeDockerAdapter:
    def __init__(self, snapshots: dict[WorkerRole, ContainerSnapshot]) -> None:
        self.snapshots = snapshots
        self.drained: list[WorkerRole] = []
        self.resumed: list[WorkerRole] = []

    @classmethod
    def running(cls) -> FakeDockerAdapter:
        return cls(
            {
                spec.role: ContainerSnapshot(
                    container_name=spec.container_name,
                    exists=True,
                    running=True,
                    state="running",
                    health="healthy",
                    image=spec.expected_image,
                )
                for spec in default_worker_specs()
            }
        )

    def inspect_workers(self, specs: Sequence[WorkerSpec]) -> dict[WorkerRole, ContainerSnapshot]:
        return {spec.role: self.snapshots[spec.role] for spec in specs}

    def drain_worker(self, spec: WorkerSpec) -> None:
        self.drained.append(spec.role)

    def resume_worker(self, spec: WorkerSpec) -> None:
        self.resumed.append(spec.role)
        self.snapshots[spec.role] = ContainerSnapshot(
            container_name=spec.container_name,
            exists=True,
            running=True,
            state="running",
            health="healthy",
            image=spec.expected_image,
        )


def _load_dashboard_main() -> ModuleType:
    module_path = Path(__file__).resolve().parents[1] / "dashboard" / "backend" / "main.py"
    spec = importlib.util.spec_from_file_location("dashboard_workers_under_test", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _install_dashboard_dependency_stubs() -> None:
    if "python_multipart" not in sys.modules:
        fake_python_multipart = ModuleType("python_multipart")
        fake_python_multipart_any = cast(Any, fake_python_multipart)
        fake_python_multipart_any.__version__ = "0.0.13"
        fake_python_multipart_any.__path__ = []
        sys.modules["python_multipart"] = fake_python_multipart
    if "python_multipart.multipart" not in sys.modules:
        fake_multipart = ModuleType("python_multipart.multipart")
        cast(Any, fake_multipart).parse_options_header = lambda value: (value, {})
        sys.modules["python_multipart.multipart"] = fake_multipart
    if "openai" not in sys.modules:
        fake_openai = ModuleType("openai")
        cast(Any, fake_openai).AsyncOpenAI = object
        cast(Any, fake_openai).APIStatusError = Exception
        sys.modules["openai"] = fake_openai
    if "tenacity" not in sys.modules:
        fake_tenacity = ModuleType("tenacity")
        fake_tenacity_any = cast(Any, fake_tenacity)
        fake_tenacity_any.AsyncRetrying = object
        fake_tenacity_any.retry = lambda *args, **kwargs: (lambda func: func)
        fake_tenacity_any.retry_if_exception_type = lambda *_args, **_kwargs: None
        fake_tenacity_any.stop_after_attempt = lambda *_args, **_kwargs: None
        fake_tenacity_any.wait_exponential = lambda *_args, **_kwargs: None
        sys.modules["tenacity"] = fake_tenacity

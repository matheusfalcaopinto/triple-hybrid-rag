from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.core.rate_limiter import RateLimiter, RateLimitPolicy
from triple_hybrid_rag.infrastructure.docker_runtime import (
    ContainerSnapshot,
    DockerRuntimeManager,
    DockerRuntimeOperationError,
    DockerUnavailableError,
    WorkerHealthLoop,
    WorkerRole,
    WorkerSpec,
    default_worker_specs,
    reset_docker_runtime_manager,
)
from triple_hybrid_rag.policy import TenantPolicyService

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


def test_paused_snapshot_after_manager_recreation_is_authoritative_drain_state() -> None:
    snapshots = FakeDockerAdapter.running().snapshots
    spec = next(spec for spec in default_worker_specs() if spec.role == WorkerRole.OCR)
    snapshots[WorkerRole.OCR] = ContainerSnapshot(
        container_name=spec.container_name,
        exists=True,
        running=True,
        state="paused",
        health="healthy",
        image=spec.expected_image,
    )
    manager = DockerRuntimeManager(adapter=FakeDockerAdapter(snapshots))

    workers = {worker.role: worker for worker in manager.status().workers}

    assert workers[WorkerRole.OCR].desired_accepting_new_work is False
    assert workers[WorkerRole.OCR].accepting_new_work is False


def test_drain_stops_new_tasks_without_requiring_live_docker() -> None:
    adapter = FakeDockerAdapter.running()
    manager = DockerRuntimeManager(adapter=adapter)

    runtime_status = manager.drain(WorkerRole.EMBEDDING)
    workers = {worker.role: worker for worker in runtime_status.workers}

    assert adapter.drained == [WorkerRole.EMBEDDING]
    assert workers[WorkerRole.EMBEDDING].desired_accepting_new_work is False
    assert workers[WorkerRole.EMBEDDING].accepting_new_work is False
    assert workers[WorkerRole.OCR].accepting_new_work is True


def test_drain_failure_does_not_mutate_desired_state_or_claim_success() -> None:
    adapter = FailingDockerAdapter.running(fail_drain={WorkerRole.EMBEDDING})
    manager = DockerRuntimeManager(adapter=adapter)

    try:
        manager.drain(WorkerRole.EMBEDDING)
    except DockerRuntimeOperationError as exc:
        assert exc.operation == "drain"
        assert exc.role == WorkerRole.EMBEDDING
    else:  # pragma: no cover - failure path is the regression
        raise AssertionError("drain failure was swallowed")

    workers = {worker.role: worker for worker in manager.status().workers}
    assert adapter.drained == [WorkerRole.EMBEDDING]
    assert workers[WorkerRole.EMBEDDING].desired_accepting_new_work is True
    assert workers[WorkerRole.EMBEDDING].accepting_new_work is True


def test_resume_failure_keeps_worker_drained_until_docker_succeeds() -> None:
    adapter = FailingDockerAdapter.running(fail_resume={WorkerRole.WEB_FETCH})
    manager = DockerRuntimeManager(adapter=adapter)
    manager.drain(WorkerRole.WEB_FETCH)

    with pytest.raises(DockerRuntimeOperationError) as error:
        manager.resume(WorkerRole.WEB_FETCH)

    assert error.value.operation == "resume"
    assert error.value.role == WorkerRole.WEB_FETCH
    workers = {worker.role: worker for worker in manager.status().workers}
    assert adapter.resumed == [WorkerRole.WEB_FETCH]
    assert workers[WorkerRole.WEB_FETCH].desired_accepting_new_work is False
    assert workers[WorkerRole.WEB_FETCH].accepting_new_work is False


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


def test_cli_workers_drain_failure_returns_safe_nonzero_error(
    monkeypatch: Any, capsys: Any
) -> None:
    adapter = FailingDockerAdapter.running(fail_drain={WorkerRole.OCR}, unavailable=True)
    manager = DockerRuntimeManager(adapter=adapter)
    reset_docker_runtime_manager(manager)
    monkeypatch.setattr(sys, "argv", ["thr", "workers", "drain", "--role", "ocr", "--json"])

    try:
        from triple_hybrid_rag import cli

        with pytest.raises(SystemExit) as exit_info:
            cli.main()
    finally:
        reset_docker_runtime_manager(None)

    assert exit_info.value.code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "command": "workers drain",
        "status": "failed",
        "error": {
            "reason": "docker_runtime_operation_failed",
            "operation": "drain",
            "role": "ocr",
            "retryable": True,
        },
    }
    assert "docker daemon unavailable" not in json.dumps(payload)


def test_cli_workers_resume_failure_returns_safe_nonzero_error(
    monkeypatch: Any, capsys: Any
) -> None:
    adapter = FailingDockerAdapter.running(fail_resume={WorkerRole.WEB_FETCH})
    manager = DockerRuntimeManager(adapter=adapter)
    manager.drain(WorkerRole.WEB_FETCH)
    reset_docker_runtime_manager(manager)
    monkeypatch.setattr(sys, "argv", ["thr", "workers", "resume", "--role", "web_fetch", "--json"])

    try:
        from triple_hybrid_rag import cli

        with pytest.raises(SystemExit) as exit_info:
            cli.main()
    finally:
        reset_docker_runtime_manager(None)

    assert exit_info.value.code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "command": "workers resume",
        "status": "failed",
        "error": {
            "reason": "docker_runtime_operation_failed",
            "operation": "resume",
            "role": "web_fetch",
            "retryable": False,
        },
    }


def test_legacy_admin_workers_api_returns_503_when_drain_operation_unproven(
    monkeypatch: Any,
) -> None:
    _install_dashboard_dependency_stubs()
    main = _load_dashboard_main()
    manager = DockerRuntimeManager(
        adapter=FailingDockerAdapter.running(fail_drain={WorkerRole.OCR}, unavailable=True)
    )
    monkeypatch.setattr(main, "get_docker_runtime_manager", lambda: manager)

    try:
        main.app.state.allow_header_auth_fallback = True
        response = TestClient(main.app).post(
            "/v1/admin/workers/drain",
            json={"role": "ocr"},
            headers=ADMIN_HEADERS,
        )
    finally:
        main.app.dependency_overrides.clear()
        main.app.state.allow_header_auth_fallback = False

    assert response.status_code == 503
    assert response.json()["detail"] == {
        "reason": "docker_runtime_operation_failed",
        "operation": "drain",
        "role": "ocr",
        "retryable": True,
    }
    assert "docker daemon unavailable" not in response.text


def test_legacy_admin_workers_api_returns_503_when_resume_operation_unproven(
    monkeypatch: Any,
) -> None:
    _install_dashboard_dependency_stubs()
    main = _load_dashboard_main()
    manager = DockerRuntimeManager(
        adapter=FailingDockerAdapter.running(fail_resume={WorkerRole.WEB_FETCH}, unavailable=True)
    )
    monkeypatch.setattr(main, "get_docker_runtime_manager", lambda: manager)

    try:
        main.app.state.allow_header_auth_fallback = True
        response = TestClient(main.app).post(
            "/v1/admin/workers/resume",
            json={"role": "web_fetch"},
            headers=ADMIN_HEADERS,
        )
    finally:
        main.app.dependency_overrides.clear()
        main.app.state.allow_header_auth_fallback = False

    assert response.status_code == 503
    assert response.json()["detail"] == {
        "reason": "docker_runtime_operation_failed",
        "operation": "resume",
        "role": "web_fetch",
        "retryable": True,
    }
    assert "docker daemon unavailable" not in response.text


@pytest.mark.parametrize(
    ("endpoint", "role"),
    [
        ("/v1/admin/workers/drain", "ocr"),
        ("/v1/admin/workers/resume", "ocr"),
    ],
)
def test_legacy_admin_workers_api_authorizes_before_control_operation(
    endpoint: str,
    role: str,
    monkeypatch: Any,
) -> None:
    _install_dashboard_dependency_stubs()
    main = _load_dashboard_main()
    adapter = FailingDockerAdapter.running(
        fail_drain={WorkerRole.OCR}, fail_resume={WorkerRole.OCR}, unavailable=True
    )
    manager = DockerRuntimeManager(adapter=adapter)
    monkeypatch.setattr(main, "get_docker_runtime_manager", lambda: manager)

    try:
        main.app.state.allow_header_auth_fallback = False
        response = TestClient(main.app).post(endpoint, json={"role": role})
    finally:
        main.app.dependency_overrides.clear()
        main.app.state.allow_header_auth_fallback = False

    assert response.status_code == 401
    assert adapter.drained == []
    assert adapter.resumed == []


def test_admin_workers_api_status_drain_and_resume(monkeypatch: Any) -> None:
    _install_dashboard_dependency_stubs()
    main = _load_dashboard_main()
    manager = DockerRuntimeManager(adapter=FakeDockerAdapter.running())
    monkeypatch.setattr(main, "get_docker_runtime_manager", lambda: manager)

    try:
        main.app.state.allow_header_auth_fallback = True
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
        main.app.state.allow_header_auth_fallback = False

    assert status_response.status_code == 200
    assert status_response.json()["workers_runtime"]["metadata"]["worker_count"] == 3
    assert drain_response.status_code == 200
    drained_workers = drain_response.json()["workers_runtime"]["workers"]
    assert (
        next(worker for worker in drained_workers if worker["role"] == "ocr")["accepting_new_work"]
        is False
    )
    assert resume_response.status_code == 200
    resumed_workers = resume_response.json()["workers_runtime"]["workers"]
    assert (
        next(worker for worker in resumed_workers if worker["role"] == "ocr")["accepting_new_work"]
        is True
    )


def test_admin_workers_api_requires_admin_role(monkeypatch: Any) -> None:
    _install_dashboard_dependency_stubs()
    main = _load_dashboard_main()
    monkeypatch.setattr(
        main,
        "get_docker_runtime_manager",
        lambda: DockerRuntimeManager(adapter=FakeDockerAdapter.running()),
    )

    try:
        main.app.state.allow_header_auth_fallback = True
        response = TestClient(main.app).get("/v1/admin/workers", headers={"X-Subject-ID": "alice"})
    finally:
        main.app.dependency_overrides.clear()
        main.app.state.allow_header_auth_fallback = False

    assert response.status_code == 403
    assert response.json()["detail"]["reason"] == "admin_role_required"


def test_docker_runtime_status_reports_unavailable_without_live_docker() -> None:
    manager = DockerRuntimeManager(adapter=UnavailableDockerAdapter())

    runtime_status = manager.status()

    assert runtime_status.docker_available is False
    assert runtime_status.metadata["docker_available"] is False
    assert {worker.health.value for worker in runtime_status.workers} == {"unavailable"}


def test_dashboard_v1_rate_limit_middleware_enforces_scoped_admin_requests(
    monkeypatch: Any,
) -> None:
    _install_dashboard_dependency_stubs()
    main = _load_dashboard_main()
    manager = DockerRuntimeManager(adapter=FakeDockerAdapter.running())
    monkeypatch.setattr(main, "get_docker_runtime_manager", lambda: manager)

    try:
        main.app.state.allow_header_auth_fallback = True
        main.app.state.rate_limiter = RateLimiter(
            default_policy=RateLimitPolicy(rpm_limit=1, tpm_limit=0, window_seconds=60)
        )
        client = TestClient(main.app)
        first = client.get("/v1/admin/docker/status", headers=ADMIN_HEADERS)
        second = client.get("/v1/admin/docker/status", headers=ADMIN_HEADERS)
        isolated = client.get(
            "/v1/admin/docker/status",
            headers={**ADMIN_HEADERS, "X-Subject-ID": "bob"},
        )
    finally:
        main.app.dependency_overrides.clear()
        main.app.state.allow_header_auth_fallback = False
        main.app.state.rate_limiter = None

    assert first.status_code == 200
    assert first.headers["X-RateLimit-Limit"] == "1"
    assert second.status_code == 429
    assert "X-Request-ID" in second.headers
    assert second.headers["X-Content-Type-Options"] == "nosniff"
    assert second.json()["detail"]["error"] == "rate_limit_exceeded"
    assert isolated.status_code == 200


def test_dashboard_v1_rate_limit_fails_closed_without_db_or_offline_fallback(
    monkeypatch: Any,
) -> None:
    _install_dashboard_dependency_stubs()
    main = _load_dashboard_main()
    monkeypatch.setattr(main, "_db_pool", None)
    monkeypatch.setattr(main, "_policy_service", None)

    try:
        main.app.state.allow_header_auth_fallback = False
        main.app.state.rate_limiter = None
        response = TestClient(main.app).get(
            "/v1/admin/docker/status",
            headers={**ADMIN_HEADERS, "Authorization": "Bearer synthetic-test-token"},
        )
    finally:
        main.app.dependency_overrides.clear()
        main.app.state.allow_header_auth_fallback = False
        main.app.state.rate_limiter = None

    assert response.status_code == 401
    assert response.json()["detail"] == "Not authenticated — missing session cookie"
    assert response.headers["X-Content-Type-Options"] == "nosniff"


def test_dashboard_v1_rate_limit_authenticates_before_limiter_initialization(
    monkeypatch: Any,
) -> None:
    _install_dashboard_dependency_stubs()
    main = _load_dashboard_main()
    monkeypatch.setattr(main, "_db_pool", None)
    monkeypatch.setattr(main, "_policy_service", None)

    try:
        main.app.state.allow_header_auth_fallback = False
        main.app.state.rate_limiter = None
        response = TestClient(main.app).get("/v1/admin/docker/status")
    finally:
        main.app.dependency_overrides.clear()
        main.app.state.allow_header_auth_fallback = False
        main.app.state.rate_limiter = None

    assert response.status_code == 401
    assert response.json()["detail"] == "Not authenticated"
    assert getattr(main.app.state, "rate_limiter", None) is None


def test_dashboard_v1_rate_limit_does_not_trust_policy_service_after_db_outage(
    monkeypatch: Any,
) -> None:
    _install_dashboard_dependency_stubs()
    main = _load_dashboard_main()
    config = cast(Any, RAGConfig)(_env_file=None)
    monkeypatch.setattr(main, "_db_pool", None)
    monkeypatch.setattr(
        main,
        "_policy_service",
        TenantPolicyService(config=config, tenant_configs={"tenant-a": {}}),
    )

    try:
        main.app.state.allow_header_auth_fallback = False
        main.app.state.rate_limiter = None
        response = TestClient(main.app).get(
            "/v1/admin/docker/status",
            headers={
                **ADMIN_HEADERS,
                "Authorization": "Bearer synthetic-test-token",
                "X-Tenant-ID": "tenant-a",
                "X-Subject-Tenants": "tenant-a",
            },
        )
    finally:
        main.app.dependency_overrides.clear()
        main.app.state.allow_header_auth_fallback = False
        main.app.state.rate_limiter = None

    assert response.status_code == 401
    assert response.json()["detail"] == "Not authenticated — missing session cookie"


def test_authenticated_request_fails_closed_when_rate_limit_storage_is_unavailable(
    monkeypatch: Any,
) -> None:
    _install_dashboard_dependency_stubs()
    main = _load_dashboard_main()
    monkeypatch.setattr(main, "_db_pool", None)
    monkeypatch.setattr(main, "_policy_service", None)

    async def authenticated_user(_request: Any) -> Any:
        return SimpleNamespace(user_id="member-a", tenant_id="tenant-a")

    async def verified_membership(tenant_id: str, user: Any) -> Any:
        assert tenant_id == "tenant-a"
        return user

    monkeypatch.setattr(main, "get_current_user", authenticated_user)
    monkeypatch.setattr(main, "verify_tenant_access", verified_membership)
    main.app.state.allow_header_auth_fallback = False
    main.app.state.rate_limiter = None
    response = TestClient(main.app).get(
        "/v1/admin/docker/status",
        headers={"Cookie": "thr_session_id=synthetic-session", "X-Tenant-ID": "tenant-a"},
    )
    assert response.status_code == 503
    assert response.json()["detail"]["reason"] == "rate_limit_unavailable"
    assert getattr(main.app.state, "rate_limiter", None) is None


def test_admin_docker_api_returns_503_when_control_operation_is_unproven() -> None:
    from fastapi import FastAPI

    from dashboard.backend.docker_runtime_api import build_docker_runtime_router

    async def require_admin(_request: Any) -> None:
        return None

    manager = DockerRuntimeManager(
        adapter=FailingDockerAdapter.running(fail_drain={WorkerRole.OCR}, unavailable=True)
    )
    app = FastAPI()
    app.include_router(
        build_docker_runtime_router(require_admin=require_admin, manager_factory=lambda: manager)
    )

    response = TestClient(app).post("/v1/admin/docker/drain", json={"role": "ocr"})

    assert response.status_code == 503
    assert response.json()["detail"] == {
        "reason": "docker_runtime_operation_failed",
        "operation": "drain",
        "role": "ocr",
        "retryable": True,
    }
    workers = {worker.role: worker for worker in manager.status().workers}
    assert workers[WorkerRole.OCR].desired_accepting_new_work is True


def test_admin_docker_api_status_drain_resume_and_role_allowlist(monkeypatch: Any) -> None:
    _install_dashboard_dependency_stubs()
    main = _load_dashboard_main()
    manager = DockerRuntimeManager(adapter=FakeDockerAdapter.running())
    monkeypatch.setattr(main, "get_docker_runtime_manager", lambda: manager)

    try:
        main.app.state.allow_header_auth_fallback = True
        client = TestClient(main.app)
        status_response = client.get("/v1/admin/docker/status", headers=ADMIN_HEADERS)
        invalid_response = client.post(
            "/v1/admin/docker/drain",
            json={"role": "postgres"},
            headers=ADMIN_HEADERS,
        )
        drain_response = client.post(
            "/v1/admin/docker/drain",
            json={"role": "web-fetch"},
            headers=ADMIN_HEADERS,
        )
        resume_response = client.post(
            "/v1/admin/docker/resume",
            json={"role": "web_fetch"},
            headers=ADMIN_HEADERS,
        )
    finally:
        main.app.dependency_overrides.clear()
        main.app.state.allow_header_auth_fallback = False

    assert status_response.status_code == 200
    status_payload = status_response.json()
    assert status_payload["managed"] is True
    assert status_payload["allowed_operations"] == ["status", "drain", "resume"]
    assert status_payload["managed_roles"] == ["embedding", "ocr", "web_fetch"]
    assert status_payload["docker_runtime"]["metadata"]["worker_count"] == 3
    assert invalid_response.status_code == 422
    assert drain_response.status_code == 200
    drained_workers = drain_response.json()["docker_runtime"]["workers"]
    assert (
        next(worker for worker in drained_workers if worker["role"] == "web_fetch")[
            "accepting_new_work"
        ]
        is False
    )
    assert resume_response.status_code == 200
    resumed_workers = resume_response.json()["docker_runtime"]["workers"]
    assert (
        next(worker for worker in resumed_workers if worker["role"] == "web_fetch")[
            "accepting_new_work"
        ]
        is True
    )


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


class FailingDockerAdapter(FakeDockerAdapter):
    def __init__(
        self,
        snapshots: dict[WorkerRole, ContainerSnapshot],
        *,
        fail_drain: set[WorkerRole] | None = None,
        fail_resume: set[WorkerRole] | None = None,
        unavailable: bool = False,
    ) -> None:
        super().__init__(snapshots)
        self.fail_drain = fail_drain or set()
        self.fail_resume = fail_resume or set()
        self.unavailable = unavailable

    @classmethod
    def running(
        cls,
        *,
        fail_drain: set[WorkerRole] | None = None,
        fail_resume: set[WorkerRole] | None = None,
        unavailable: bool = False,
    ) -> FailingDockerAdapter:
        adapter = FakeDockerAdapter.running()
        return cls(
            adapter.snapshots,
            fail_drain=fail_drain,
            fail_resume=fail_resume,
            unavailable=unavailable,
        )

    def drain_worker(self, spec: WorkerSpec) -> None:
        self.drained.append(spec.role)
        if spec.role in self.fail_drain:
            if self.unavailable:
                raise DockerUnavailableError("docker daemon unavailable")
            raise RuntimeError("synthetic drain failure")

    def resume_worker(self, spec: WorkerSpec) -> None:
        self.resumed.append(spec.role)
        if spec.role in self.fail_resume:
            if self.unavailable:
                raise DockerUnavailableError("docker daemon unavailable")
            raise RuntimeError("synthetic resume failure")
        super().resume_worker(spec)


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


class UnavailableDockerAdapter:
    def inspect_workers(self, specs: Sequence[WorkerSpec]) -> dict[WorkerRole, ContainerSnapshot]:
        from triple_hybrid_rag.infrastructure.docker_runtime import DockerUnavailableError

        raise DockerUnavailableError("docker daemon unavailable")

    def drain_worker(self, spec: WorkerSpec) -> None:
        del spec

    def resume_worker(self, spec: WorkerSpec) -> None:
        del spec

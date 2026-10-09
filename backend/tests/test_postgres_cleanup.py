"""Regression tests for owned PostgreSQL fixture cleanup paths."""

from __future__ import annotations

import ast
import importlib
import inspect
import json
import os
import subprocess
import warnings
from collections.abc import Callable
from types import ModuleType, SimpleNamespace
from typing import Literal, cast

import pytest

from tests import test_migrations

OWNER_FIXTURES = (
    pytest.param("tests.test_account_postgres", "_account_database", id="account"),
    pytest.param("tests.test_agent_versions_postgres", "_agent_version_database", id="agent"),
    pytest.param("tests.test_outbound_reconciliation_postgres", "_call_database", id="call"),
    pytest.param("tests.test_reports_postgres", "_report_database", id="reports"),
    pytest.param("tests.test_campaign_postgres", "_campaign_database", id="campaign"),
    pytest.param(
        "tests.test_campaign_enrollment_postgres",
        "_campaign_enrollment_database",
        id="campaign-enrollment",
    ),
)

MIGRATION_FINALIZER_TESTS = (
    "test_postgresql_offline_sql_applies_to_fresh_database",
    "test_postgresql_membership_uniqueness_migration_rejects_historical_duplicates",
    "test_postgresql_membership_uniqueness_constraint_rejects_duplicate_insert",
    "test_postgresql_migration_converts_legacy_whatsapp_provider_rows",
)


def _cleanup_helper() -> Callable[[str], None]:
    return cast(Callable[[str], None], getattr(test_migrations, "_cleanup_postgres_container"))


def test_cleanup_postgres_container_removes_exact_name_and_volumes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[tuple[str, ...], bool]] = []

    def fake_docker(*args: str, check: bool = True) -> SimpleNamespace:
        calls.append((args, check))
        return SimpleNamespace(returncode=0, stdout="removed\n", stderr="")

    monkeypatch.setattr(test_migrations, "_docker", fake_docker)

    _cleanup_helper()("owned-pg")

    assert calls == [(("rm", "-f", "--volumes", "owned-pg"), False)]


@pytest.mark.parametrize(
    ("result", "detail"),
    (
        (SimpleNamespace(returncode=1, stdout="", stderr="permission denied"), "permission denied"),
        (
            SimpleNamespace(returncode=125, stdout="container missing", stderr=""),
            "container missing",
        ),
        (SimpleNamespace(returncode=2, stdout="", stderr=""), "exit code 2"),
    ),
)
def test_cleanup_postgres_container_reports_nonzero_removal_after_success(
    monkeypatch: pytest.MonkeyPatch,
    result: SimpleNamespace,
    detail: str,
) -> None:
    def fake_docker(*args: str, check: bool = True) -> SimpleNamespace:
        assert args == ("rm", "-f", "--volumes", "owned-pg")
        assert check is False
        return result

    monkeypatch.setattr(test_migrations, "_docker", fake_docker)

    expected = f"failed to remove postgres container owned-pg: {detail}"
    with pytest.raises(RuntimeError, match=expected):
        _cleanup_helper()("owned-pg")


@pytest.mark.parametrize(
    "cleanup_error",
    (
        subprocess.TimeoutExpired(("docker", "rm"), 60),
        OSError("docker socket unavailable"),
    ),
)
def test_cleanup_postgres_container_reports_docker_exception_after_success(
    monkeypatch: pytest.MonkeyPatch,
    cleanup_error: Exception,
) -> None:
    def fake_docker(*args: str, check: bool = True) -> SimpleNamespace:
        assert args == ("rm", "-f", "--volumes", "owned-pg")
        assert check is False
        raise cleanup_error

    monkeypatch.setattr(test_migrations, "_docker", fake_docker)

    with pytest.raises(
        RuntimeError,
        match="failed to remove postgres container owned-pg",
    ) as raised:
        _cleanup_helper()("owned-pg")

    assert raised.value.__cause__ is cleanup_error


@pytest.mark.parametrize(
    "cleanup_result",
    (
        SimpleNamespace(returncode=1, stdout="", stderr="permission denied"),
        subprocess.TimeoutExpired(("docker", "rm"), 60),
        OSError("docker socket unavailable"),
    ),
)
@pytest.mark.parametrize("warning_policy", ("default", "ignore", "error"))
def test_cleanup_postgres_container_attaches_diagnostic_and_preserves_active_primary(
    monkeypatch: pytest.MonkeyPatch,
    cleanup_result: SimpleNamespace | Exception,
    warning_policy: Literal["default", "ignore", "error"],
) -> None:
    primary = ValueError("primary body failure")

    def fake_docker(*args: str, check: bool = True) -> SimpleNamespace:
        assert args == ("rm", "-f", "--volumes", "owned-pg")
        assert check is False
        if isinstance(cleanup_result, Exception):
            raise cleanup_result
        return cleanup_result

    monkeypatch.setattr(test_migrations, "_docker", fake_docker)

    with warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter(warning_policy, RuntimeWarning)
        with pytest.raises(ValueError) as raised:
            try:
                raise primary
            finally:
                _cleanup_helper()("owned-pg")

    assert raised.value is primary
    assert len(primary.__notes__) == 1
    assert "failed to remove postgres container owned-pg" in primary.__notes__[0]
    assert emitted == []


@pytest.mark.parametrize("failure_phase", ("run", "port"))
def test_start_postgres_cleanup_failure_preserves_startup_primary(
    monkeypatch: pytest.MonkeyPatch,
    failure_phase: str,
) -> None:
    generated_name = "voice-agent-v5-startup-cleanup-pg-4321-abcdef12"
    run_error = AssertionError("run failed after create")
    port_error = AssertionError("port lookup failed after create")
    cleanup_error = OSError("docker rm failed")
    commands: list[tuple[str, ...]] = []

    monkeypatch.setattr(os, "getpid", lambda: 4321)
    monkeypatch.setattr(test_migrations, "uuid4", lambda: SimpleNamespace(hex="abcdef123456"))

    def fake_docker(*args: str, check: bool = True) -> SimpleNamespace:
        commands.append(args)
        if args[:3] == ("run", "-d", "--name"):
            assert check is True
            assert generated_name in args
            if failure_phase == "run":
                raise run_error
            return SimpleNamespace(returncode=0, stdout="container-id\n", stderr="")
        if args == ("port", generated_name, "5432/tcp"):
            assert check is True
            if failure_phase == "port":
                raise port_error
            return SimpleNamespace(returncode=0, stdout="127.0.0.1:49153\n", stderr="")
        if args == ("rm", "-f", "--volumes", generated_name):
            assert check is False
            raise cleanup_error
        raise AssertionError(f"unexpected docker command: {args!r}")

    monkeypatch.setattr(test_migrations, "_docker", fake_docker)

    expected = run_error if failure_phase == "run" else port_error
    with pytest.raises(AssertionError) as raised:
        test_migrations._start_postgres("startup-cleanup")

    assert raised.value is expected
    assert len(expected.__notes__) == 1
    assert f"failed to remove postgres container {generated_name}" in expected.__notes__[0]
    assert ("rm", "-f", "--volumes", generated_name) in commands


class _FakeEngine:
    def __init__(
        self,
        events: list[str],
        cleanup_has_run: Callable[[], bool],
        dispose_error: BaseException | None = None,
    ) -> None:
        self._events = events
        self._cleanup_has_run = cleanup_has_run
        self._dispose_error = dispose_error

    async def dispose(self) -> None:
        assert not self._cleanup_has_run()
        self._events.append("dispose")
        if self._dispose_error is not None:
            raise self._dispose_error


async def _exercise_owner(
    monkeypatch: pytest.MonkeyPatch,
    module: ModuleType,
    fixture_name: str,
    *,
    failure_phase: str | None,
) -> list[str]:
    container_name = f"voice-agent-v5-{fixture_name}-container"
    database_url = "postgresql+asyncpg://postgres:postgres@127.0.0.1:55432/control_plane"
    events: list[str] = []
    sessions = object()
    construction_error = RuntimeError("engine construction failed")
    migration_error = RuntimeError("migration failed")
    body_error = RuntimeError("body failed")
    dispose_error = RuntimeError("dispose failed")

    def cleanup_has_run() -> bool:
        return "cleanup" in events

    engine = _FakeEngine(
        events,
        cleanup_has_run,
        dispose_error if failure_phase == "disposal" else None,
    )

    def fake_require() -> None:
        events.append("require")

    def fake_start(name_prefix: str) -> tuple[str, str]:
        assert name_prefix == "owner-cleanup"
        events.append("start")
        return container_name, "55432"

    def fake_create_async_engine(url: str) -> _FakeEngine:
        assert url == database_url
        events.append("engine")
        if failure_phase == "construction":
            raise construction_error
        return engine

    def fake_alembic(*args: str, database_url: str | None = None, check: bool = True) -> None:
        assert args == ("upgrade", "head")
        assert database_url == database_url_expected
        assert check is True
        events.append("alembic")
        if failure_phase == "migration":
            raise migration_error

    def fake_sessionmaker(db_engine: _FakeEngine, *, expire_on_commit: bool) -> object:
        assert db_engine is engine
        assert expire_on_commit is False
        events.append("sessionmaker")
        return sessions

    def fake_shared_docker(*args: str, check: bool = True) -> SimpleNamespace:
        assert args == ("rm", "-f", "--volumes", container_name)
        assert check is False
        events.append("cleanup")
        return SimpleNamespace(returncode=0, stdout="removed\n", stderr="")

    def fake_owner_docker(*args: str, check: bool = True) -> SimpleNamespace:
        raise AssertionError(f"{module.__name__} used its direct _docker import: {args!r}")

    database_url_expected = database_url
    monkeypatch.setattr(module, "_require_postgres_migration_integration", fake_require)
    monkeypatch.setattr(module, "_start_postgres", fake_start)
    monkeypatch.setattr(module, "create_async_engine", fake_create_async_engine)
    monkeypatch.setattr(module, "_alembic", fake_alembic)
    monkeypatch.setattr(module, "async_sessionmaker", fake_sessionmaker)
    monkeypatch.setattr(test_migrations, "_docker", fake_shared_docker)
    if hasattr(module, "_docker"):
        monkeypatch.setattr(module, "_docker", fake_owner_docker)

    manager = getattr(module, fixture_name)
    expected_error = None if failure_phase is None else {
        "construction": construction_error,
        "migration": migration_error,
        "body": body_error,
        "disposal": dispose_error,
    }[failure_phase]

    if expected_error is None:
        async with manager("owner-cleanup") as yielded_sessions:
            assert yielded_sessions is sessions
            events.append("body")
    else:
        with pytest.raises(type(expected_error)) as raised:
            async with manager("owner-cleanup") as yielded_sessions:
                assert yielded_sessions is sessions
                events.append("body")
                if failure_phase == "body":
                    raise body_error
        assert raised.value is expected_error

    return events


@pytest.mark.parametrize(("module_name", "fixture_name"), OWNER_FIXTURES)
@pytest.mark.parametrize("failure_phase", (None, "construction", "migration", "body", "disposal"))
async def test_owned_postgres_contexts_cleanup_across_lifecycle_failures(
    monkeypatch: pytest.MonkeyPatch,
    module_name: str,
    fixture_name: str,
    failure_phase: str | None,
) -> None:
    module = importlib.import_module(module_name)

    events = await _exercise_owner(
        monkeypatch,
        module,
        fixture_name,
        failure_phase=failure_phase,
    )

    assert events[-1] == "cleanup"
    if failure_phase == "construction":
        assert events == ["require", "start", "engine", "cleanup"]
    elif failure_phase == "migration":
        assert events == ["require", "start", "engine", "alembic", "dispose", "cleanup"]
    else:
        assert events == [
            "require",
            "start",
            "engine",
            "alembic",
            "sessionmaker",
            "body",
            "dispose",
            "cleanup",
        ]


def test_migration_postgres_finalizers_route_through_cleanup_helper() -> None:
    module_ast = ast.parse(inspect.getsource(test_migrations))
    function_nodes = {
        node.name: node for node in module_ast.body if isinstance(node, ast.FunctionDef)
    }

    for function_name in MIGRATION_FINALIZER_TESTS:
        function_node = function_nodes[function_name]
        finalizers = [
            node.finalbody
            for node in ast.walk(function_node)
            if isinstance(node, ast.Try) and node.finalbody
        ]
        assert len(finalizers) == 1
        assert any(
            isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Call)
            and isinstance(statement.value.func, ast.Name)
            and statement.value.func.id == "_cleanup_postgres_container"
            and len(statement.value.args) == 1
            and isinstance(statement.value.args[0], ast.Name)
            and statement.value.args[0].id == "container_name"
            for statement in finalizers[0]
        ), function_name


@pytest.mark.integration
@pytest.mark.parametrize("exit_path", ("normal", "body_exception", "startup_exception"))
def test_real_postgres_cleanup_removes_owned_container_and_anonymous_volumes(
    monkeypatch: pytest.MonkeyPatch,
    record_property: Callable[[str, object], None],
    exit_path: str,
) -> None:
    """Opt-in cached-image proof; capture ownership before any injected failure."""
    test_migrations._require_postgres_migration_integration()
    real_docker = test_migrations._docker
    image = real_docker("image", "inspect", "postgres:16-alpine")
    assert image.returncode == 0
    owned_name = ""
    owned_id = ""
    owned_volumes: list[str] = []
    primary = RuntimeError(f"synthetic {exit_path}")

    def observed_docker(
        *args: str, input_text: str | None = None, check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        nonlocal owned_name, owned_id, owned_volumes
        if args[0] == "port" and exit_path == "startup_exception":
            assert owned_name and args[1] == owned_name
            raise primary
        result = real_docker(*args, input_text=input_text, check=check)
        if args[0] == "run":
            owned_name = args[args.index("--name") + 1]
            assert owned_name.startswith("voice-agent-v5-cleanup-proof-pg-")
            inspected = json.loads(real_docker("inspect", owned_name).stdout)
            assert isinstance(inspected, list) and len(inspected) == 1
            container = inspected[0]
            owned_id = container["Id"]
            assert isinstance(owned_id, str) and len(owned_id) == 64
            mounts = container["Mounts"]
            assert len(mounts) == 1
            mount = mounts[0]
            assert mount["Type"] == "volume"
            assert mount["Destination"] == "/var/lib/postgresql/data"
            volume_name = mount["Name"]
            assert isinstance(volume_name, str) and len(volume_name) == 64
            owned_volumes = [volume_name]
            record_property("postgres_cleanup_resources", json.dumps({
                "container_id": owned_id,
                "container_name": owned_name,
                "exit_path": exit_path,
                "volume_names": owned_volumes,
                "pgdata_mount": mount,
            }, sort_keys=True))
        return result

    monkeypatch.setattr(test_migrations, "_docker", observed_docker)

    def exercise() -> None:
        container_name, _port = test_migrations._start_postgres("cleanup-proof")
        try:
            assert container_name == owned_name
            if exit_path == "body_exception":
                raise primary
        finally:
            test_migrations._cleanup_postgres_container(container_name)

    if exit_path == "normal":
        exercise()
    else:
        with pytest.raises(RuntimeError) as raised:
            exercise()
        assert raised.value is primary

    assert owned_name and owned_id and owned_volumes
    for selector in (f"id={owned_id}", f"name=^{owned_name}$"):
        remaining = real_docker("ps", "-a", "--filter", selector, "--format", "{{.ID}}")
        assert remaining.stdout.strip() == "", remaining.stdout
    for volume in owned_volumes:
        remaining = real_docker(
            "volume", "ls", "--filter", f"name=^{volume}$", "--format", "{{.Name}}",
        )
        assert remaining.stdout.strip() == "", remaining.stdout

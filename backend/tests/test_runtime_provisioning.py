"""Platform-owned runtime provisioning and legacy-state quarantine regressions."""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from httpx import AsyncClient
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.api.routers import runtimes
from control_plane.auth.jwt import create_access_token
from control_plane.db.models.establishment import Establishment, PhoneNumber
from control_plane.db.models.runtime import Runtime
from control_plane.db.models.user import EstablishmentUser, User
from control_plane.services import runtime_manager as manager_module
from control_plane.services.twilio_router import twilio_router
from control_plane.workers import worker as worker_module


@pytest.fixture
def provisioner(monkeypatch: pytest.MonkeyPatch):
    configuration = SimpleNamespace(
        runtime_image="approved/runtime@sha256:" + "a" * 64,
        runtime_environment={"OPENAI_API_KEY": SecretStr("inert-provider-value")},
        runtime_internal_port=8000,
        runtime_service_bearer_token="inert-runtime-value",
        runtime_network="test-runtime-network",
        runtime_port_start=18000,
        runtime_port_end=18999,
    )
    monkeypatch.setattr(manager_module, "settings", configuration)
    calls: list[dict] = []
    inspections: list[bool] = []

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(id="container-test")

    def list_containers(**kwargs):
        inspections.append(True)
        return []

    manager = manager_module.RuntimeManager()
    manager._client = SimpleNamespace(
        containers=SimpleNamespace(create=create, list=list_containers),
    )
    monkeypatch.setattr(runtimes, "runtime_manager", manager)
    return SimpleNamespace(
        manager=manager, configuration=configuration, calls=calls, inspections=inspections,
    )


async def actor(session: AsyncSession, *, superuser: bool) -> dict[str, str]:
    session.add(Establishment(id="est_provision", name="Provisioning tenant"))
    session.add(User(
        id="runtime_actor", email="runtime-actor@example.com", hashed_password="hash",
        display_name="Runtime Actor", is_active=True, is_superuser=superuser,
    ))
    if not superuser:
        session.add(EstablishmentUser(
            id="runtime_membership", user_id="runtime_actor",
            establishment_id="est_provision", role="admin",
        ))
    await session.flush()
    return {"Authorization": f"Bearer {create_access_token(data={'sub': 'runtime_actor'})}"}


def runtime_record(provisioner, **overrides) -> Runtime:
    values = {
        "id": "rt_provision", "establishment_id": "est_provision",
        "container_name": "agent_rt_est_provision", "container_id": "container-test",
        "image_tag": provisioner.configuration.runtime_image, "host_port": 18000,
        "base_url": "http://127.0.0.1:18000", "status": "running", "env_config": None,
    }
    return Runtime(**(values | overrides))


@pytest.mark.asyncio
async def test_tenant_admin_cannot_provision_runtime(client: AsyncClient, db_session, provisioner):
    headers = await actor(db_session, superuser=False)
    response = await client.post(
        "/api/v1/establishments/est_provision/runtime", json={}, headers=headers,
    )
    assert response.status_code == 403
    assert provisioner.calls == provisioner.inspections == []


@pytest.mark.asyncio
async def test_platform_provisions_server_profile_without_membership(
    client: AsyncClient, db_session, provisioner,
):
    headers = await actor(db_session, superuser=True)
    response = await client.post(
        "/api/v1/establishments/est_provision/runtime", json={}, headers=headers,
    )
    assert response.status_code == 201, response.text
    assert provisioner.calls[0]["image"] == provisioner.configuration.runtime_image
    assert provisioner.calls[0]["environment"] == {
        "OPENAI_API_KEY": "inert-provider-value", "ESTABLISHMENT_ID": "est_provision",
        "APP_PORT": "8000", "SERVICE_API_BEARER_TOKEN": "inert-runtime-value",
    }
    stored = await db_session.get(Runtime, response.json()["id"])
    assert stored.env_config is None
    assert "inert-" not in response.text
    duplicate = await client.post(
        "/api/v1/establishments/est_provision/runtime", json={}, headers=headers,
    )
    assert duplicate.status_code == 409
    assert len(provisioner.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [
    {"image": "unapproved/image:latest"},
    {"env": {"SERVICE_API_BEARER_TOKEN": "attacker"}},
    {"env": {"establishment_id": "foreign"}},
    {"env": {"PYTHONPATH": "/untrusted"}},
    {"Image": "unapproved/image:latest"},
    {"environment": {"APP_PORT": "9000"}},
])
async def test_public_runtime_contract_rejects_overrides(
    client: AsyncClient, db_session, provisioner, payload,
):
    headers = await actor(db_session, superuser=True)
    response = await client.post(
        "/api/v1/establishments/est_provision/runtime", json=payload, headers=headers,
    )
    assert response.status_code == 422
    assert provisioner.calls == provisioner.inspections == []


@pytest.mark.asyncio
async def test_missing_tenant_fails_before_docker(client: AsyncClient, db_session, provisioner):
    headers = await actor(db_session, superuser=True)
    response = await client.post(
        "/api/v1/establishments/est_missing/runtime", json={}, headers=headers,
    )
    assert response.status_code == 404
    assert provisioner.calls == provisioner.inspections == []


@pytest.mark.asyncio
@pytest.mark.parametrize("overrides", [
    {"image": "unapproved/image:latest"}, {"env": {"APP_PORT": "9000"}},
])
async def test_shared_creation_boundary_has_no_caller_profile_override(provisioner, overrides):
    with pytest.raises(TypeError):
        await provisioner.manager.create_runtime("est_provision", **overrides)
    assert provisioner.calls == provisioner.inspections == []


@pytest.mark.asyncio
@pytest.mark.parametrize("key", [
    "ESTABLISHMENT_ID", "establishment_id", "APP_PORT", "app_port",
    "SERVICE_API_BEARER_TOKEN", "Service_Api_Bearer_Token", "RUNTIME_SERVICE_BEARER_TOKEN",
])
async def test_server_profile_cannot_replace_reserved_identity_or_credentials(provisioner, key):
    provisioner.configuration.runtime_environment[key] = SecretStr("inert-override")
    with pytest.raises(ValueError, match="reserved"):
        await provisioner.manager.create_runtime("est_provision")
    assert provisioner.calls == provisioner.inspections == []


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["start", "restart", "drain", "resume", "status"])
@pytest.mark.parametrize("unsafe", [
    {"image_tag": "unapproved/image:latest"},
    {"env_config": {"SERVICE_API_BEARER_TOKEN": "old-unsafe-value"}},
    {"env_config": {"PYTHONPATH": "/legacy-untrusted"}},
    {"env_config": []},
    {"env_config": ""},
    {"env_config": 0},
    {"env_config": False},
    {"base_url": "http://untrusted.example"},
    {"base_url": "http://127.0.0.1:18000@untrusted.example"},
    {"base_url": "http://127.0.0.1:18000/../control"},
    {"host_port": 0},
    {"host_port": 5000, "base_url": "http://127.0.0.1:5000"},
    {"container_name": "unrelated-container"},
])
async def test_legacy_unsafe_runtime_cannot_reach_active_control(
    client: AsyncClient, db_session, provisioner, monkeypatch, operation, unsafe,
):
    headers = await actor(db_session, superuser=False)
    db_session.add(runtime_record(provisioner, **unsafe))
    await db_session.flush()
    operations = []
    for name in (
        "start_runtime", "restart_runtime", "drain_runtime", "resume_runtime",
        "get_container_status", "check_runtime_health", "get_runtime_info",
    ):
        function = AsyncMock(return_value={"status": "running", "ready": True})
        monkeypatch.setattr(provisioner.manager, name, function)
        operations.append(function)
    request = client.get if operation == "status" else client.post
    response = await request(f"/api/v1/runtimes/rt_provision/{operation}", headers=headers)
    assert response.status_code == 409, response.text
    assert all(function.await_count == 0 for function in operations)


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["start", "restart", "drain", "resume"])
async def test_governed_runtime_remains_controllable_by_tenant_admin(
    client: AsyncClient, db_session, provisioner, monkeypatch, operation,
):
    headers = await actor(db_session, superuser=False)
    db_session.add(runtime_record(provisioner))
    await db_session.flush()
    control = AsyncMock(return_value={"status": "running", "success": True})
    monkeypatch.setattr(provisioner.manager, f"{operation}_runtime", control)
    response = await client.post(f"/api/v1/runtimes/rt_provision/{operation}", headers=headers)
    assert response.status_code == 200, response.text
    control.assert_awaited_once()


@pytest.mark.asyncio
async def test_unsafe_runtime_can_still_be_stopped(
    client: AsyncClient, db_session, provisioner, monkeypatch,
):
    headers = await actor(db_session, superuser=False)
    db_session.add(runtime_record(provisioner, image_tag="unapproved/image:latest"))
    await db_session.flush()
    stop = AsyncMock(return_value={"status": "stopped"})
    monkeypatch.setattr(provisioner.manager, "stop_runtime", stop)
    response = await client.post("/api/v1/runtimes/rt_provision/stop", headers=headers)
    assert response.status_code == 200, response.text
    stop.assert_awaited_once_with("agent_rt_est_provision")


@pytest.mark.asyncio
async def test_worker_quarantines_unsafe_runtime_without_polling(db_session, provisioner, monkeypatch):
    record = runtime_record(provisioner, env_config={"PYTHONPATH": "/untrusted"})
    db_session.add(record)
    await db_session.flush()
    worker = worker_module.Worker()
    worker.running = True

    @asynccontextmanager
    async def session_context():
        yield db_session

    async def stop_loop(_interval):
        worker.running = False

    health = AsyncMock(return_value={"ready": True})
    container_status = AsyncMock(return_value={"status": "running"})
    monkeypatch.setattr(provisioner.manager, "check_runtime_health", health)
    monkeypatch.setattr(provisioner.manager, "get_container_status", container_status)
    monkeypatch.setattr(worker_module, "runtime_manager", provisioner.manager)
    monkeypatch.setattr(worker_module, "session_context", session_context)
    monkeypatch.setattr(worker_module, "asyncio", SimpleNamespace(sleep=stop_loop))

    await worker._runtime_health_loop()

    assert record.status == "error"
    assert record.is_ready is False
    health.assert_not_awaited()
    container_status.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["drain", "resume"])
@pytest.mark.parametrize("result", [
    {"success": False, "status_code": 403},
    {"success": False, "error": "connect timeout"},
    {}, {"success": "true"}, {"success": 1},
])
async def test_failed_runtime_control_preserves_persisted_state(
    client, db_session, provisioner, monkeypatch, operation, result,
):
    headers = await actor(db_session, superuser=False)
    original_status = "running" if operation == "drain" else "draining"
    record = runtime_record(provisioner, status=original_status, is_ready=True)
    db_session.add(record)
    await db_session.flush()
    control = AsyncMock(return_value=result)
    monkeypatch.setattr(provisioner.manager, f"{operation}_runtime", control)
    response = await client.post(f"/api/v1/runtimes/rt_provision/{operation}", headers=headers)
    assert response.status_code == 502, response.text
    await db_session.refresh(record)
    assert record.status == original_status
    assert record.is_ready is True
    control.assert_awaited_once()


@pytest.mark.asyncio
async def test_stop_cannot_target_an_unrelated_container(
    client, db_session, provisioner, monkeypatch,
):
    headers = await actor(db_session, superuser=False)
    db_session.add(runtime_record(provisioner, container_name="unrelated-container"))
    await db_session.flush()
    stop = AsyncMock()
    monkeypatch.setattr(provisioner.manager, "stop_runtime", stop)
    response = await client.post("/api/v1/runtimes/rt_provision/stop", headers=headers)
    assert response.status_code == 409
    stop.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("unsafe", [False, True])
async def test_legacy_inbound_routing_requires_a_governed_runtime(
    db_session, provisioner, unsafe,
):
    await actor(db_session, superuser=False)
    db_session.add(PhoneNumber(
        id="phone_provision", establishment_id="est_provision", e164="+15550001002",
        provider="twilio", channel="pstn", is_active=True,
    ))
    db_session.add(runtime_record(
        provisioner, **({"base_url": "http://untrusted.example"} if unsafe else {}),
    ))
    await db_session.flush()
    response = await twilio_router.route_inbound_call(
        db_session, "+15550001002", "+15550001001", "CA_GOVERNANCE",
    )
    assert response["found"] is not unsafe
    assert "untrusted.example" not in response["twiml"]
    assert ("<Connect>" in response["twiml"]) is not unsafe


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["BAD=KEY", "BAD\u0000KEY", " APP_PORT"])
async def test_server_profile_rejects_malformed_environment_keys(provisioner, key):
    provisioner.configuration.runtime_environment[key] = SecretStr("inert-secret")
    with pytest.raises(ValueError):
        await provisioner.manager.create_runtime("est_provision")
    assert provisioner.calls == provisioner.inspections == []


@pytest.mark.asyncio
async def test_invalid_platform_profile_returns_no_secrets_or_docker_effects(
    client, db_session, provisioner,
):
    headers = await actor(db_session, superuser=True)
    provisioner.configuration.runtime_environment["app_port"] = SecretStr("inert-secret")
    response = await client.post(
        "/api/v1/establishments/est_provision/runtime", json={}, headers=headers,
    )
    assert response.status_code == 503
    assert "inert-secret" not in response.text
    assert provisioner.calls == provisioner.inspections == []


def test_platform_environment_loads_from_json_without_exposing_secrets(monkeypatch):
    from control_plane.config import Settings

    monkeypatch.setenv("RUNTIME_ENVIRONMENT", '{"OPENAI_API_KEY":"inert-profile-secret"}')
    configuration = Settings(_env_file=None)
    assert configuration.runtime_environment["OPENAI_API_KEY"].get_secret_value() == "inert-profile-secret"
    assert "inert-profile-secret" not in repr(configuration.runtime_environment)

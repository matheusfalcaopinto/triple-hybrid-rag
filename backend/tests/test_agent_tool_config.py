"""Agent version tool config must preserve runtime gateway policy."""

import pytest
import pytest_asyncio
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.auth.jwt import create_access_token
from control_plane.db.models.agent import Agent, AgentVersion
from control_plane.db.models.establishment import Establishment
from control_plane.db.models.user import EstablishmentUser, User
from control_plane.schemas.agent import ToolsConfig
from control_plane.services.tool_gateway import _schema_hashes, _tool_allowlist


@pytest_asyncio.fixture
async def agent_tool_config_headers(db_session: AsyncSession) -> dict[str, str]:
    establishment = Establishment(id="est_tool_config", name="Tool Config Clinic")
    user = User(
        id="user_tool_config_admin",
        email="tool-config-admin@example.com",
        hashed_password="unused",
        display_name="Tool Config Admin",
        is_active=True,
    )
    agent = Agent(
        id="agent_tool_config",
        establishment_id=establishment.id,
        name="Tool Config Agent",
    )
    db_session.add_all([establishment, user, agent])
    await db_session.flush()
    db_session.add(
        EstablishmentUser(
            id="membership_tool_config_admin",
            user_id=user.id,
            establishment_id=establishment.id,
            role="admin",
        )
    )
    await db_session.commit()
    token = create_access_token(data={"sub": user.id})
    return {"Authorization": f"Bearer {token}"}


@pytest.mark.asyncio
async def test_agent_version_round_trips_runtime_tool_policy(
    client: AsyncClient,
    agent_tool_config_headers: dict[str, str],
) -> None:
    response = await client.post(
        "/api/v1/agents/agent_tool_config/versions",
        headers=agent_tool_config_headers,
        json={
            "name": "locked-down",
            "prompt": "Only use explicitly enabled runtime tools.",
            "tools": {
                "runtime_tools": {
                    "allowlist": [],
                    "writes_enabled": True,
                    "schema_hashes": {
                        "get_customer_by_phone": "sha256:read",
                        "create_task": "sha256:write",
                    },
                }
            },
        },
    )

    assert response.status_code == 201, response.text
    created_config = response.json()["tools_config"]
    assert created_config["runtime_tools"]["allowlist"] == []
    assert created_config["runtime_tools"]["writes_enabled"] is True
    assert created_config["runtime_tools"]["schema_hashes"] == {
        "get_customer_by_phone": "sha256:read",
        "create_task": "sha256:write",
    }
    assert _tool_allowlist(created_config) == frozenset()
    assert _schema_hashes(created_config)["create_task"] == "sha256:write"

    list_response = await client.get(
        "/api/v1/agents/agent_tool_config/versions",
        headers=agent_tool_config_headers,
    )

    assert list_response.status_code == 200, list_response.text
    listed_config = list_response.json()[0]["tools_config"]
    assert listed_config["runtime_tools"] == created_config["runtime_tools"]
    assert _tool_allowlist(listed_config) == frozenset()


@pytest.mark.asyncio
async def test_default_agent_version_tool_config_has_no_top_level_nulls(
    client: AsyncClient,
    agent_tool_config_headers: dict[str, str],
) -> None:
    response = await client.post(
        "/api/v1/agents/agent_tool_config/versions",
        headers=agent_tool_config_headers,
        json={
            "name": "defaults",
            "prompt": "Use default runtime tool policy.",
        },
    )

    assert response.status_code == 201, response.text
    tools_config = response.json()["tools_config"]
    assert all(value is not None for value in tools_config.values())
    assert _tool_allowlist(tools_config) == _tool_allowlist({})


@pytest.mark.asyncio
async def test_persisted_legacy_flat_runtime_policy_reads_as_canonical_config(
    client: AsyncClient,
    db_session: AsyncSession,
    agent_tool_config_headers: dict[str, str],
) -> None:
    legacy_config = {
        "allowlist": [],
        "writes_enabled": True,
        "schema_hashes": {"create_task": "sha256:legacy-write"},
    }
    db_session.add(
        AgentVersion(
            id="version_legacy_flat_tools",
            agent_id="agent_tool_config",
            name="legacy-flat",
            status="draft",
            prompt="Persisted before runtime_tools existed.",
            model_config={},
            tools_config=legacy_config,
        )
    )
    await db_session.commit()

    response = await client.get(
        "/api/v1/agents/agent_tool_config/versions",
        headers=agent_tool_config_headers,
    )

    assert response.status_code == 200, response.text
    tools_config = response.json()[0]["tools_config"]
    assert tools_config["runtime_tools"] == {
        "allowlist": [],
        "writes_enabled": True,
        "schema_hashes": {"create_task": "sha256:legacy-write"},
        "silent_tools": [],
    }
    assert _tool_allowlist(tools_config) == _tool_allowlist(legacy_config)
    assert _schema_hashes(tools_config) == _schema_hashes(legacy_config)


@pytest.mark.asyncio
async def test_agent_version_normalizes_submitted_legacy_flat_runtime_policy(
    client: AsyncClient,
    agent_tool_config_headers: dict[str, str],
) -> None:
    response = await client.post(
        "/api/v1/agents/agent_tool_config/versions",
        headers=agent_tool_config_headers,
        json={
            "name": "legacy-flat-submit",
            "prompt": "Normalize legacy flat runtime policy.",
            "tools": {
                "allowlist": ["create_task"],
                "writes_enabled": True,
                "schema_hashes": {"create_task": "sha256:submitted-flat"},
            },
        },
    )

    assert response.status_code == 201, response.text
    tools_config = response.json()["tools_config"]
    assert tools_config["runtime_tools"] == {
        "allowlist": ["create_task"],
        "writes_enabled": True,
        "schema_hashes": {"create_task": "sha256:submitted-flat"},
        "silent_tools": [],
    }
    assert "allowlist" not in tools_config
    assert "writes_enabled" not in tools_config
    assert "schema_hashes" not in tools_config


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tools_payload", "config_path"),
    [
        (
            {"runtime_tools": {"allowlist": ["create_task"], "writes_enabled": "true"}},
            "runtime_tools",
        ),
        (
            {"runtime_tools": {"allowlist": ["create_task"], "writes_enabled": 1}},
            "runtime_tools",
        ),
        ({"allowlist": ["create_task"], "writes_enabled": "true"}, "runtime_tools"),
        ({"allowlist": ["create_task"], "writes_enabled": 1}, "runtime_tools"),
    ],
)
async def test_agent_version_rejects_coerced_runtime_write_policy(
    client: AsyncClient,
    agent_tool_config_headers: dict[str, str],
    tools_payload: dict[str, object],
    config_path: str,
) -> None:
    response = await client.post(
        "/api/v1/agents/agent_tool_config/versions",
        headers=agent_tool_config_headers,
        json={
            "name": "coerced-write-policy",
            "prompt": "Reject non-boolean write policy values.",
            "tools": tools_payload,
        },
    )

    assert response.status_code == 422
    assert config_path in response.text
    assert "writes_enabled" in response.text


@pytest.mark.parametrize(
    ("raw_config", "expected_allowlist", "expected_hashes"),
    [
        (
            {
                "runtime_tools": {
                    "allowlist": [],
                    "writes_enabled": False,
                    "schema_hashes": {"get_customer_by_phone": "sha256:nested-deny"},
                },
                "allowlist": ["create_task"],
                "writes_enabled": True,
                "schema_hashes": {"create_task": "sha256:flat-permissive"},
            },
            frozenset(),
            {"get_customer_by_phone": "sha256:nested-deny"},
        ),
        (
            {
                "runtime_tools": {
                    "allowlist": ["create_task"],
                    "writes_enabled": True,
                    "schema_hashes": {"create_task": "sha256:nested-write"},
                },
                "allowlist": [],
                "writes_enabled": False,
                "schema_hashes": {"get_customer_by_phone": "sha256:flat-deny"},
            },
            frozenset({"create_task"}),
            {"create_task": "sha256:nested-write"},
        ),
    ],
)
def test_mixed_runtime_policy_shapes_keep_nested_precedence(
    raw_config: dict[str, object],
    expected_allowlist: frozenset[str],
    expected_hashes: dict[str, str],
) -> None:
    tools_config = ToolsConfig.model_validate(raw_config).model_dump()

    assert _tool_allowlist(tools_config) == expected_allowlist
    assert _schema_hashes(tools_config) == expected_hashes
    assert "allowlist" not in tools_config
    assert "writes_enabled" not in tools_config
    assert "schema_hashes" not in tools_config


@pytest.mark.asyncio
async def test_agent_version_roundtrip_keeps_nested_policy_over_flat_policy(
    client: AsyncClient,
    agent_tool_config_headers: dict[str, str],
) -> None:
    response = await client.post(
        "/api/v1/agents/agent_tool_config/versions",
        headers=agent_tool_config_headers,
        json={
            "name": "mixed-policy",
            "prompt": "Prefer canonical runtime policy.",
            "tools": {
                "runtime_tools": {
                    "allowlist": [],
                    "writes_enabled": False,
                    "schema_hashes": {"get_customer_by_phone": "sha256:nested"},
                },
                "allowlist": ["create_task"],
                "writes_enabled": True,
                "schema_hashes": {"create_task": "sha256:flat"},
            },
        },
    )

    assert response.status_code == 201, response.text
    tools_config = response.json()["tools_config"]
    assert tools_config["runtime_tools"] == {
        "allowlist": [],
        "writes_enabled": False,
        "schema_hashes": {"get_customer_by_phone": "sha256:nested"},
        "silent_tools": [],
    }
    assert _tool_allowlist(tools_config) == frozenset()
    assert _schema_hashes(tools_config) == {"get_customer_by_phone": "sha256:nested"}
    assert "allowlist" not in tools_config
    assert "writes_enabled" not in tools_config
    assert "schema_hashes" not in tools_config


@pytest.mark.asyncio
async def test_agent_version_rejects_unknown_tool_config_keys(
    client: AsyncClient,
    agent_tool_config_headers: dict[str, str],
) -> None:
    response = await client.post(
        "/api/v1/agents/agent_tool_config/versions",
        headers=agent_tool_config_headers,
        json={
            "name": "typo",
            "prompt": "Reject misspelled security config.",
            "tools": {
                "runtime_toolz": {
                    "allowlist": ["create_task"],
                    "writes_enabled": True,
                }
            },
        },
    )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_agent_version_rejects_malformed_runtime_tool_policy(
    client: AsyncClient,
    agent_tool_config_headers: dict[str, str],
) -> None:
    response = await client.post(
        "/api/v1/agents/agent_tool_config/versions",
        headers=agent_tool_config_headers,
        json={
            "name": "malformed",
            "prompt": "Reject malformed runtime policy.",
            "tools": {
                "runtime_tools": {
                    "allowlist": "create_task",
                    "writes_enabled": True,
                }
            },
        },
    )

    assert response.status_code == 422

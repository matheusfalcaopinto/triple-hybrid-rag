"""Explicit per-version reasoning controls, persistence and engine receipt agreement."""

import hashlib
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker

from control_plane.auth.jwt import create_access_token
from control_plane.db.models.agent import Agent, AgentVersion
from control_plane.db.models.establishment import Establishment
from control_plane.db.models.user import EstablishmentUser, User
from control_plane.schemas.agent import ModelConfig
from control_plane.services.call_engine import AgentSimulationResult, CallEngineError
from control_plane.services.simulation_service import _sha256, _validate_effective_simulation_config


@pytest.mark.parametrize("value", ["none", "minimal", "low", "medium", "high", "xhigh"])
def test_explicit_reasoning_effort_serializes_without_rewriting_model_options(value):
    config = ModelConfig(
        provider="openai_compatible",
        model="chosen-model",
        temperature=0.2,
        max_tokens=1024,
        reasoning_effort=value,
    )
    assert config.model_dump(exclude_none=True) == {
        "provider": "openai_compatible",
        "model": "chosen-model",
        "temperature": 0.2,
        "max_tokens": 1024,
        "reasoning_effort": value,
    }


@pytest.mark.parametrize("raw", [{}, {"reasoning_effort": None}])
def test_absent_or_null_control_does_not_select_a_reasoning_mode(raw):
    config = ModelConfig(**raw)
    assert config.reasoning_effort is None
    assert config.model_dump(exclude_none=True) == {
        "provider": "openai",
        "model": "gpt-4.1-mini",
        "temperature": 0.7,
        "max_tokens": 1024,
    }


@pytest.mark.parametrize("value", ["off", "on", "NONE", "", False, 0, {}, []])
def test_invalid_reasoning_effort_is_rejected(value):
    with pytest.raises(ValidationError):
        ModelConfig(reasoning_effort=value)


@pytest.mark.parametrize("thinking", [True, False, {"type": "enabled"}, {"type": "disabled"}])
def test_thinking_retains_its_existing_contract_and_conflicting_control_is_rejected(thinking):
    config = ModelConfig(provider="deepseek", thinking=thinking)
    assert config.model_dump(exclude_none=True)["thinking"] == thinking
    assert "reasoning_effort" not in config.model_dump(exclude_none=True)
    with pytest.raises(ValidationError, match="mutually exclusive"):
        ModelConfig(provider="deepseek", thinking=thinking, reasoning_effort="none")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw",
    [{}, {"reasoning_effort": None}, {"reasoning_effort": "none"}, {"reasoning_effort": "high"}],
)
async def test_authorized_version_route_persists_only_explicit_control(
    client, db_session, test_engine, raw
):
    tenant = Establishment(id="reasoning-tenant", name="Reasoning fixture")
    user = User(
        id="reasoning-admin",
        email="reasoning@example.invalid",
        display_name="Fixture",
        hashed_password="unused",
        is_active=True,
        is_superuser=False,
    )
    db_session.add_all([tenant, user])
    await db_session.flush()
    db_session.add(
        EstablishmentUser(
            id="reasoning-member", user_id=user.id, establishment_id=tenant.id, role="admin"
        )
    )
    db_session.add(Agent(id="reasoning-agent", establishment_id=tenant.id, name="Fixture"))
    await db_session.commit()
    headers = {"Authorization": "Bearer " + create_access_token(data={"sub": user.id})}
    response = await client.post(
        "/api/v1/agents/reasoning-agent/versions",
        headers=headers,
        json={
            "name": "explicit-control",
            "prompt": "Only an offline persistence fixture.",
            "model": {
                "provider": "openai_compatible",
                "model": "chosen-model",
                "temperature": 0.2,
                "max_tokens": 1024,
                **raw,
            },
        },
    )
    assert response.status_code == 201, response.text
    await db_session.commit()
    # A new SQL session reads the committed JSON, independent of the response DTO.
    async with async_sessionmaker(test_engine)() as reader:
        stored = await reader.scalar(
            select(AgentVersion.model_config).where(AgentVersion.id == response.json()["id"])
        )
    expected = {key: value for key, value in raw.items() if value is not None}
    assert stored == {
        "provider": "openai_compatible",
        "model": "chosen-model",
        "temperature": 0.2,
        "max_tokens": 1024,
        **expected,
    }
    assert response.json()["llm_config"].get("reasoning_effort") == raw.get("reasoning_effort")


@pytest.mark.parametrize(
    "requested,acknowledged,accepted",
    [
        ({}, {}, True),
        ({"reasoning_effort": None}, {}, True),
        ({"reasoning_effort": "none"}, {"reasoning_effort": "none"}, True),
        ({"reasoning_effort": "high"}, {"reasoning_effort": "high"}, True),
        ({"reasoning_effort": "none"}, {}, False),
        ({"reasoning_effort": "none"}, {"reasoning_effort": None}, False),
        ({"reasoning_effort": "none"}, {"reasoning_effort": "low"}, False),
        ({}, {"reasoning_effort": "none"}, False),
        ({}, {"reasoning_effort": "high"}, False),
    ],
)
def test_live_receipt_cannot_omit_change_or_introduce_reasoning_control(
    requested, acknowledged, accepted
):
    common = {
        "provider": "openai_compatible",
        "model": "chosen-model",
        "temperature": 0.2,
        "max_tokens": 1024,
    }
    prompt, tools = "Prompt fixture", {"runtime_tools": {"allowlist": []}}
    effective_config = {
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "system_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "service_timezone": None,
        "tools_config_sha256": _sha256(tools),
        "model_config": {**common, **acknowledged},
    }
    effective_config["config_sha256"] = _sha256(effective_config)
    receipt = AgentSimulationResult(
        simulation_id="fixture",
        engine_simulation_id="engine-fixture",
        status="ready",
        trace_id="trace",
        created_at=datetime.now(UTC),
        runtime_mode="live",
        effective_config=effective_config,
    )
    if accepted:
        _validate_effective_simulation_config(
            receipt, "live", prompt, {**common, **requested}, tools
        )
    else:
        with pytest.raises(CallEngineError, match="reasoning_effort"):
            _validate_effective_simulation_config(
                receipt, "live", prompt, {**common, **requested}, tools
            )

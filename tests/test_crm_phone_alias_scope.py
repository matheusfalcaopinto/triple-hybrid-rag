from __future__ import annotations

import importlib
from dataclasses import dataclass
from unittest.mock import patch
from uuid import UUID

import pytest

from voice_agent.config import Settings
from voice_agent.tools._crm_scope import ResolvedCrmScope

ORG_A = "11111111-1111-4111-8111-111111111111"
PHONE = "+5511999990001"


@dataclass(frozen=True)
class PhoneAliasCase:
    name: str
    expected_error: str
    scope: object | None
    managed: bool = False


PHONE_ALIAS_CASES = (
    PhoneAliasCase("missing", "crm_scope_unconfigured", None),
    PhoneAliasCase(
        "invalid",
        "crm_scope_invalid",
        ResolvedCrmScope(org_id=UUID(ORG_A), source="forged"),  # type: ignore[arg-type]
    ),
    PhoneAliasCase(
        "managed",
        "crm_scope_unconfigured",
        ResolvedCrmScope(org_id=UUID(ORG_A)),
        managed=True,
    ),
)


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ESTABLISHMENT_ID", raising=False)
    monkeypatch.setenv("CRM_DEFAULT_ORG_ID", ORG_A)
    config_module = importlib.import_module("voice_agent.config")
    monkeypatch.setattr(config_module, "SETTINGS", Settings(_env_file=None))


def _apply_managed_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ESTABLISHMENT_ID", "managed-establishment")
    config_module = importlib.import_module("voice_agent.config")
    monkeypatch.setattr(config_module, "SETTINGS", Settings(_env_file=None))


@pytest.mark.parametrize("case", PHONE_ALIAS_CASES, ids=lambda case: case.name)
def test_update_customer_info_phone_alias_denies_bad_scope_before_lookup(
    monkeypatch: pytest.MonkeyPatch,
    case: PhoneAliasCase,
):
    if case.managed:
        _apply_managed_settings(monkeypatch)
    crm_customer = importlib.import_module("voice_agent.tools.crm_customer")

    with patch(
        "voice_agent.tools.crm_customer.get_supabase_client",
        side_effect=AssertionError("phone alias must reject bad scope before provider lookup"),
    ) as get_client:
        result = crm_customer.update_customer_info(
            phone=PHONE,
            name="Updated",
            _crm_scope=case.scope,
        )

    assert result == {"success": False, "error": case.expected_error}
    get_client.assert_not_called()


@pytest.mark.parametrize("case", PHONE_ALIAS_CASES, ids=lambda case: case.name)
def test_get_customer_facts_phone_alias_denies_bad_scope_before_lookup(
    monkeypatch: pytest.MonkeyPatch,
    case: PhoneAliasCase,
):
    if case.managed:
        _apply_managed_settings(monkeypatch)
    crm_facts = importlib.import_module("voice_agent.tools.crm_facts")

    with (
        patch(
            "voice_agent.tools.crm_customer.get_supabase_client",
            side_effect=AssertionError("phone alias must reject bad scope before provider lookup"),
        ) as customer_client,
        patch(
            "voice_agent.tools.crm_facts.get_supabase_client",
            side_effect=AssertionError("phone alias must reject bad scope before fact lookup"),
        ) as facts_client,
    ):
        result = crm_facts.get_customer_facts(phone=PHONE, _crm_scope=case.scope)

    assert result == {"success": False, "error": case.expected_error}
    customer_client.assert_not_called()
    facts_client.assert_not_called()


@pytest.mark.parametrize("case", PHONE_ALIAS_CASES, ids=lambda case: case.name)
def test_add_customer_fact_phone_alias_denies_bad_scope_before_lookup(
    monkeypatch: pytest.MonkeyPatch,
    case: PhoneAliasCase,
):
    if case.managed:
        _apply_managed_settings(monkeypatch)
    crm_facts = importlib.import_module("voice_agent.tools.crm_facts")

    with (
        patch(
            "voice_agent.tools.crm_customer.get_supabase_client",
            side_effect=AssertionError("phone alias must reject bad scope before provider lookup"),
        ) as customer_client,
        patch(
            "voice_agent.tools.crm_facts.get_supabase_client",
            side_effect=AssertionError("phone alias must reject bad scope before fact lookup"),
        ) as facts_client,
    ):
        result = crm_facts.add_customer_fact(
            phone=PHONE,
            fact_type="preference",
            content="Prefers morning calls",
            _crm_scope=case.scope,
        )

    assert result == {"success": False, "error": case.expected_error}
    customer_client.assert_not_called()
    facts_client.assert_not_called()

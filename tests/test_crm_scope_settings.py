from __future__ import annotations

from dataclasses import FrozenInstanceError
from uuid import UUID

import pytest

from voice_agent.config import Settings
from voice_agent.tools._crm_scope import (
    CrmScopeError,
    ResolvedCrmScope,
    require_crm_scope,
    resolve_standalone_crm_scope,
)

ORG_A = "11111111-1111-4111-8111-111111111111"
ORG_B = "22222222-2222-4222-8222-222222222222"


def test_process_env_default_org_resolves_immutable_standalone_scope(
    monkeypatch: pytest.MonkeyPatch,
):
    """Resolve CRM_DEFAULT_ORG_ID from process env into an immutable standalone scope."""
    monkeypatch.setenv("CRM_DEFAULT_ORG_ID", ORG_A)
    monkeypatch.delenv("ESTABLISHMENT_ID", raising=False)

    scope = resolve_standalone_crm_scope(Settings(_env_file=None))

    assert scope == ResolvedCrmScope(org_id=UUID(ORG_A), source="standalone_setting")
    with pytest.raises(FrozenInstanceError):
        scope.org_id = UUID(ORG_B)  # type: ignore[misc]


@pytest.mark.parametrize("value", [None, "", "   "])
def test_missing_or_blank_default_org_is_unconfigured(
    monkeypatch: pytest.MonkeyPatch,
    value: str | None,
):
    """Deny missing or blank CRM_DEFAULT_ORG_ID as unconfigured."""
    monkeypatch.delenv("ESTABLISHMENT_ID", raising=False)
    if value is None:
        monkeypatch.delenv("CRM_DEFAULT_ORG_ID", raising=False)
    else:
        monkeypatch.setenv("CRM_DEFAULT_ORG_ID", value)

    with pytest.raises(CrmScopeError) as exc_info:
        resolve_standalone_crm_scope(Settings(_env_file=None))

    assert exc_info.value.code == "crm_scope_unconfigured"


def test_malformed_default_org_is_invalid(monkeypatch: pytest.MonkeyPatch):
    """Deny malformed CRM_DEFAULT_ORG_ID as invalid."""
    monkeypatch.setenv("CRM_DEFAULT_ORG_ID", "not-a-uuid")
    monkeypatch.delenv("ESTABLISHMENT_ID", raising=False)

    with pytest.raises(CrmScopeError) as exc_info:
        resolve_standalone_crm_scope(Settings(_env_file=None))

    assert exc_info.value.code == "crm_scope_invalid"


@pytest.mark.parametrize("value", ["est-123", "", "   "])
def test_process_env_establishment_id_blocks_default_org(
    monkeypatch: pytest.MonkeyPatch,
    value: str,
):
    """Any configured ESTABLISHMENT_ID, including blank, denies standalone CRM."""
    monkeypatch.setenv("CRM_DEFAULT_ORG_ID", ORG_A)
    monkeypatch.setenv("ESTABLISHMENT_ID", value)

    with pytest.raises(CrmScopeError) as exc_info:
        resolve_standalone_crm_scope(Settings(_env_file=None))

    assert exc_info.value.code == "crm_scope_unconfigured"


@pytest.mark.parametrize("value", ["est-123", "", "   "])
def test_owned_env_file_establishment_id_blocks_default_org(tmp_path, monkeypatch, value: str):
    """Owned .env source must enforce the same managed containment as process env."""
    monkeypatch.delenv("CRM_DEFAULT_ORG_ID", raising=False)
    monkeypatch.delenv("ESTABLISHMENT_ID", raising=False)
    env_file = tmp_path / "crm.env"
    env_file.write_text(
        f"CRM_DEFAULT_ORG_ID={ORG_A}\nESTABLISHMENT_ID={value}\n",
        encoding="utf-8",
    )

    with pytest.raises(CrmScopeError) as exc_info:
        resolve_standalone_crm_scope(Settings(_env_file=env_file))

    assert exc_info.value.code == "crm_scope_unconfigured"


def test_require_scope_does_not_fallback_to_settings_when_scope_missing(
    monkeypatch: pytest.MonkeyPatch,
):
    """Explicit missing scope denies even when standalone default org is configured."""
    monkeypatch.setenv("CRM_DEFAULT_ORG_ID", ORG_A)
    monkeypatch.delenv("ESTABLISHMENT_ID", raising=False)

    with pytest.raises(CrmScopeError) as exc_info:
        require_crm_scope(None, Settings(_env_file=None))

    assert exc_info.value.code == "crm_scope_unconfigured"


@pytest.mark.parametrize("value", ["est-123", "", "   "])
def test_require_scope_denies_forged_standalone_scope_when_managed_env_present(
    monkeypatch: pytest.MonkeyPatch,
    value: str,
):
    """Managed containment defeats even a manually constructed standalone scope."""
    monkeypatch.setenv("CRM_DEFAULT_ORG_ID", ORG_A)
    monkeypatch.setenv("ESTABLISHMENT_ID", value)
    forged_scope = ResolvedCrmScope(org_id=UUID(ORG_A), source="standalone_setting")

    with pytest.raises(CrmScopeError) as exc_info:
        require_crm_scope(forged_scope, Settings(_env_file=None))

    assert exc_info.value.code == "crm_scope_unconfigured"

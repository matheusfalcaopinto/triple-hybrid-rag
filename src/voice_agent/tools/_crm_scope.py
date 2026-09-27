"""Private CRM organization scope for legacy root tools."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
from uuid import UUID

CRM_SCOPE_UNCONFIGURED = "crm_scope_unconfigured"
CRM_SCOPE_INVALID = "crm_scope_invalid"


@dataclass(frozen=True, slots=True)
class ResolvedCrmScope:
    """Trusted, immutable organization scope for standalone root CRM access."""

    org_id: UUID
    source: Literal["standalone_setting"] = "standalone_setting"


class CrmScopeError(Exception):
    """Stable CRM scope failure raised before any CRM query."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


def _settings_or_default(settings: object | None) -> object:
    if settings is not None:
        return settings
    from voice_agent.config import SETTINGS

    return SETTINGS


def _managed_establishment_is_present(settings: object) -> bool:
    return getattr(settings, "establishment_id", None) is not None


def resolve_standalone_crm_scope(settings: object | None = None) -> ResolvedCrmScope:
    """Resolve standalone CRM org authority from Settings only."""

    resolved_settings = _settings_or_default(settings)
    if _managed_establishment_is_present(resolved_settings):
        raise CrmScopeError(CRM_SCOPE_UNCONFIGURED)

    raw_org_id = getattr(resolved_settings, "crm_default_org_id", None)
    if raw_org_id is None or not str(raw_org_id).strip():
        raise CrmScopeError(CRM_SCOPE_UNCONFIGURED)

    try:
        org_id = UUID(str(raw_org_id).strip())
    except (TypeError, ValueError) as exc:
        raise CrmScopeError(CRM_SCOPE_INVALID) from exc

    return ResolvedCrmScope(org_id=org_id)


def require_crm_scope(
    scope: ResolvedCrmScope | None,
    settings: object | None = None,
) -> ResolvedCrmScope:
    """Validate an explicitly supplied private CRM carrier before CRM work."""

    resolved_settings = _settings_or_default(settings)
    if _managed_establishment_is_present(resolved_settings):
        raise CrmScopeError(CRM_SCOPE_UNCONFIGURED)

    if scope is None:
        raise CrmScopeError(CRM_SCOPE_UNCONFIGURED)
    if not isinstance(scope, ResolvedCrmScope):
        raise CrmScopeError(CRM_SCOPE_INVALID)
    if scope.source != "standalone_setting":
        raise CrmScopeError(CRM_SCOPE_INVALID)
    if not isinstance(scope.org_id, UUID):
        raise CrmScopeError(CRM_SCOPE_INVALID)

    return scope


def crm_scope_error_result(exc: CrmScopeError) -> dict[str, object]:
    return {"success": False, "error": exc.code}

"""Tests for central tenant/provider policy service."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.contracts import PolicyDecision, ProviderKind
from triple_hybrid_rag.policy import SubjectContext, TenantPolicyError, TenantPolicyService


@dataclass
class FakeTenant:
    config: dict[str, Any]


class FakeTenantService:
    def __init__(
        self, *, tenant: FakeTenant | None = None, error: ValueError | None = None
    ) -> None:
        self.tenant = tenant
        self.error = error
        self.calls: list[str] = []

    async def validate_tenant(self, tenant_id: str) -> Any:
        self.calls.append(tenant_id)
        if self.error is not None:
            raise self.error
        if self.tenant is None:
            raise ValueError(f"Tenant '{tenant_id}' not found")
        return self.tenant


def _service(*, tenant_config: dict[str, object] | None = None) -> TenantPolicyService:
    return TenantPolicyService(
        config=RAGConfig(default_tenant_id="default"),
        tenant_configs={"tenant-a": tenant_config or {}, "default": {}},
    )


def _subject(*tenant_ids: str) -> SubjectContext:
    return SubjectContext(subject_id="alice", allowed_tenant_ids=tuple(tenant_ids))


@pytest.mark.asyncio
async def test_sensitive_collection_requires_local_provider() -> None:
    """Sensitive collections deny remote providers unless explicitly allowed."""

    service = _service(
        tenant_config={"policy": {"sensitive_collections": ["payroll"]}},
    )
    context = await service.resolve_context(
        requested_tenant_id="tenant-a",
        subject=_subject("tenant-a"),
        collection="payroll",
    )

    decision = service.evaluate_provider(
        context=context,
        provider_name="jina",
        provider_kind=ProviderKind.EMBEDDING,
    )

    assert decision.decision == PolicyDecision.DENY
    assert decision.reason == "sensitive_external_provider_blocked"
    assert decision.constraints["store_namespace"] == "tenant:tenant-a:collection:payroll"


@pytest.mark.asyncio
async def test_sensitive_collection_allows_explicit_remote_provider_override() -> None:
    service = _service(
        tenant_config={
            "policy": {
                "sensitive_collections": ["payroll"],
                "allowed_remote_providers": {"payroll": ["jina"]},
            }
        },
    )
    context = await service.resolve_context(
        requested_tenant_id="tenant-a",
        subject=_subject("tenant-a"),
        collection="payroll",
    )

    decision = service.evaluate_provider(
        context=context,
        provider_name="jina",
        provider_kind=ProviderKind.EMBEDDING,
    )

    assert decision.decision == PolicyDecision.ALLOW
    assert decision.reason is None


@pytest.mark.asyncio
async def test_sensitive_collection_allows_local_provider() -> None:
    service = _service(
        tenant_config={"policy": {"sensitive_collections": ["payroll"]}},
    )
    context = await service.resolve_context(
        requested_tenant_id="tenant-a",
        subject=_subject("tenant-a"),
        collection="payroll",
    )

    decision = service.evaluate_provider(
        context=context,
        provider_name="local_vrag",
        provider_kind=ProviderKind.EMBEDDING,
    )

    assert decision.decision == PolicyDecision.ALLOW


@pytest.mark.asyncio
async def test_subject_must_be_allowed_for_requested_tenant() -> None:
    service = _service()

    with pytest.raises(TenantPolicyError) as exc_info:
        await service.resolve_context(
            requested_tenant_id="tenant-a",
            subject=_subject("tenant-b"),
            collection="general",
        )

    assert exc_info.value.reason == "subject_tenant_not_allowed"


@pytest.mark.asyncio
async def test_unauthorized_subject_is_denied_before_tenant_lookup() -> None:
    tenant_service = FakeTenantService(error=ValueError("should not be called"))
    service = TenantPolicyService(
        tenant_service=tenant_service,
        config=RAGConfig(default_tenant_id="default"),
    )

    with pytest.raises(TenantPolicyError) as exc_info:
        await service.resolve_context(
            requested_tenant_id="tenant-a",
            subject=_subject("tenant-b"),
            collection="general",
        )

    assert exc_info.value.reason == "subject_tenant_not_allowed"
    assert tenant_service.calls == []


@pytest.mark.asyncio
async def test_tenant_service_missing_tenant_becomes_policy_error() -> None:
    service = TenantPolicyService(
        tenant_service=FakeTenantService(error=ValueError("Tenant 'tenant-a' not found")),
        config=RAGConfig(default_tenant_id="default"),
    )

    with pytest.raises(TenantPolicyError) as exc_info:
        await service.resolve_context(
            requested_tenant_id="tenant-a",
            subject=_subject("tenant-a"),
            collection="general",
        )

    assert exc_info.value.reason == "tenant_not_found"
    assert exc_info.value.status_code == 404


@pytest.mark.asyncio
async def test_tenant_service_inactive_tenant_becomes_policy_error() -> None:
    service = TenantPolicyService(
        tenant_service=FakeTenantService(error=ValueError("Tenant 'tenant-a' is inactive")),
        config=RAGConfig(default_tenant_id="default"),
    )

    with pytest.raises(TenantPolicyError) as exc_info:
        await service.resolve_context(
            requested_tenant_id="tenant-a",
            subject=_subject("tenant-a"),
            collection="general",
        )

    assert exc_info.value.reason == "tenant_inactive"
    assert exc_info.value.status_code == 403


@pytest.mark.asyncio
async def test_tenant_service_config_is_used_when_validation_succeeds() -> None:
    service = TenantPolicyService(
        tenant_service=FakeTenantService(
            tenant=FakeTenant(config={"policy": {"sensitive_collections": ["payroll"]}}),
        ),
        config=RAGConfig(default_tenant_id="default"),
    )

    context = await service.resolve_context(
        requested_tenant_id="tenant-a",
        subject=_subject("tenant-a"),
        collection="payroll",
    )

    assert context.collection_policy.is_sensitive is True


def test_subject_headers_default_to_only_default_tenant() -> None:
    subject = SubjectContext.from_headers(
        subject_id=None,
        allowed_tenants=None,
        default_tenant_id="default",
    )

    assert subject.subject_id == "anonymous"
    assert subject.allowed_tenant_ids == ("default",)
    assert subject.can_access_tenant("default")
    assert not subject.can_access_tenant("tenant-a")

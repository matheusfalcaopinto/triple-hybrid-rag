"""Shared outbound dialing eligibility checks."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.config import settings
from control_plane.db.models.call import WhatsAppCallPermission
from control_plane.db.models.establishment import EstablishmentTelephonyPolicy
from control_plane.db.models.lead import Lead

WHATSAPP_PERMISSION_ACTIVE_STATUSES = {"granted"}


@dataclass(frozen=True)
class OutboundEligibility:
    """Result of tenant-scoped outbound dialing policy evaluation."""

    denial_reason: str | None = None
    lead: Lead | None = None
    lead_not_found: bool = False
    lead_phone_mismatch: bool = False

    @property
    def allowed(self) -> bool:
        return self.denial_reason is None and not self.lead_not_found and not self.lead_phone_mismatch


def _aware_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _lead_denial_reason(lead: Lead) -> str | None:
    if lead.status in {"do_not_call", "invalid"}:
        return f"lead_{lead.status}"
    custom_fields = lead.custom_fields or {}
    if custom_fields.get("do_not_call") is True:
        return "lead_do_not_call"
    if custom_fields.get("call_permission") is False:
        return "lead_call_permission_denied"
    if custom_fields.get("marketing_consent") is False:
        return "lead_marketing_consent_denied"
    return None


async def _has_active_whatsapp_permission(
    session: AsyncSession,
    *,
    establishment_id: str,
    phone_e164: str,
    provider: str,
    now: datetime,
) -> bool:
    permission = await session.scalar(
        select(WhatsAppCallPermission).where(
            WhatsAppCallPermission.establishment_id == establishment_id,
            WhatsAppCallPermission.phone_e164 == phone_e164,
            WhatsAppCallPermission.provider == provider,
            WhatsAppCallPermission.status.in_(WHATSAPP_PERMISSION_ACTIVE_STATUSES),
            WhatsAppCallPermission.revoked_at.is_(None),
            or_(
                WhatsAppCallPermission.expires_at.is_(None),
                WhatsAppCallPermission.expires_at > now,
            ),
        )
    )
    if permission is None:
        return False
    if permission.expires_at is not None and _aware_utc(permission.expires_at) <= now:
        return False
    return True


async def evaluate_outbound_eligibility(
    session: AsyncSession,
    *,
    establishment_id: str,
    to_e164: str,
    provider: str,
    channel: str,
    lead_id: str | None = None,
    enforce_campaign_allowlist: bool = False,
    now: datetime | None = None,
) -> OutboundEligibility:
    """Evaluate tenant-scoped outbound suppression before reservation or dispatch."""
    now = now or datetime.now(UTC)
    lead: Lead | None = None
    leads_to_check: list[Lead] = []
    if lead_id is not None:
        lead = await session.scalar(
            select(Lead)
            .where(
                Lead.id == lead_id,
                Lead.establishment_id == establishment_id,
            )
            .execution_options(populate_existing=True)
        )
        if lead is None:
            return OutboundEligibility(lead_not_found=True)
        if lead.phone_e164 != to_e164:
            return OutboundEligibility(lead=lead, lead_phone_mismatch=True)
    result = await session.execute(
        select(Lead)
        .where(
            Lead.establishment_id == establishment_id,
            Lead.phone_e164 == to_e164,
        )
        .order_by(Lead.id)
        .execution_options(populate_existing=True)
    )
    leads_to_check = list(result.scalars().all())

    for known_lead in leads_to_check:
        reason = _lead_denial_reason(known_lead)
        if reason is not None:
            return OutboundEligibility(denial_reason=reason, lead=lead)

    if enforce_campaign_allowlist and settings.campaign_allowed_destinations:
        if to_e164 not in settings.campaign_allowed_destinations:
            return OutboundEligibility(denial_reason="destination_not_allowlisted", lead=lead)

    if channel == "whatsapp":
        has_permission = await _has_active_whatsapp_permission(
            session,
            establishment_id=establishment_id,
            phone_e164=to_e164,
            provider=provider,
            now=now,
        )
        if not has_permission:
            return OutboundEligibility(
                denial_reason="whatsapp_call_permission_required",
                lead=lead,
            )

    policy = await session.scalar(
        select(EstablishmentTelephonyPolicy)
        .where(
            EstablishmentTelephonyPolicy.establishment_id == establishment_id
        )
        .execution_options(populate_existing=True)
    )
    if policy and policy.blacklist_e164 and to_e164 in policy.blacklist_e164:
        return OutboundEligibility(denial_reason="establishment_blacklist", lead=lead)

    return OutboundEligibility(lead=lead)

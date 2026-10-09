"""Launch capability registry."""

from dataclasses import asdict, dataclass
from typing import Literal

from fastapi import HTTPException, status

CapabilityState = Literal["production", "candidate", "unavailable"]


@dataclass(frozen=True)
class Capability:
    """Read-only product capability exposed by the first launch registry."""

    key: str
    state: CapabilityState
    reason: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


CAPABILITIES: dict[str, Capability] = {
    "twilio.voice.inbound": Capability(
        key="twilio.voice.inbound",
        state="candidate",
        reason="Code-complete locally; live Twilio inbound certification is still required.",
    ),
    "twilio.voice.outbound": Capability(
        key="twilio.voice.outbound",
        state="candidate",
        reason="Code-complete locally; live Twilio outbound certification is still required.",
    ),
    "twilio.whatsapp_calling.inbound": Capability(
        key="twilio.whatsapp_calling.inbound",
        state="candidate",
        reason=(
            "Twilio WhatsApp addressing and signed webhook paths are implemented; "
            "live WhatsApp Calling certification is pending."
        ),
    ),
    "twilio.whatsapp_calling.outbound": Capability(
        key="twilio.whatsapp_calling.outbound",
        state="candidate",
        reason=(
            "Permission-gated Twilio WhatsApp placement is implemented; provider approval "
            "and live media certification are pending."
        ),
    ),
    "meta.whatsapp_calling.inbound": Capability(
        key="meta.whatsapp_calling.inbound",
        state="candidate",
        reason=(
            "Signed Meta webhook and WebRTC media paths are implemented locally; live Meta "
            "certification is pending."
        ),
    ),
    "meta.whatsapp_calling.outbound": Capability(
        key="meta.whatsapp_calling.outbound",
        state="candidate",
        reason=(
            "Permission-gated Meta connect/WebRTC paths are implemented locally; business "
            "approval and live certification are pending."
        ),
    ),
    "calls.lifecycle_projection": Capability(
        key="calls.lifecycle_projection",
        state="candidate",
        reason="Fake/replay tests pass; integrated staging certification is still required.",
    ),
    "calls.artifacts.transcript": Capability(
        key="calls.artifacts.transcript",
        state="candidate",
        reason="Ingest and authorization pass locally; live artifact certification is pending.",
    ),
    "calls.artifacts.recording": Capability(
        key="calls.artifacts.recording",
        state="candidate",
        reason="Metadata/proxy paths pass locally; live recording certification is pending.",
    ),
    "crm.customer_lookup": Capability(
        key="crm.customer_lookup",
        state="candidate",
        reason=(
            "Tenant-scoped control-plane CRM lookup is implemented; staging certification is pending."
        ),
    ),
    "crm.runtime_tools.write": Capability(
        key="crm.runtime_tools.write",
        state="candidate",
        reason=(
            "Tenant-scoped audited CRM writes with local and destination idempotency are "
            "implemented; Supabase staging certification is pending."
        ),
    ),
    "knowledge.textual_lookup": Capability(
        key="knowledge.textual_lookup",
        state="candidate",
        reason=(
            "Tenant-scoped textual knowledge bridge is implemented; staging certification is pending."
        ),
    ),
    "handoff.live_transfer": Capability(
        key="handoff.live_transfer",
        state="candidate",
        reason="Call-engine handoff command is implemented; live provider certification is pending.",
    ),
    "handoff.browser_webrtc": Capability(
        key="handoff.browser_webrtc",
        state="candidate",
        reason=(
            "Browser WebRTC takeover, TURN credentials and operator controls are implemented; "
            "live browser/Twilio/Coturn certification is pending."
        ),
    ),
    "handoff.channel_fallback": Capability(
        key="handoff.channel_fallback",
        state="candidate",
        reason=(
            "PSTN cold transfer and WhatsApp CRM callback fallbacks are implemented with "
            "durable retries; live provider/CRM certification is pending."
        ),
    ),
    "campaigns.dialer": Capability(
        key="campaigns.dialer",
        state="candidate",
        reason="Durable campaign dialer is implemented; live pacing certification is pending.",
    ),
    "simulations.text": Capability(
        key="simulations.text",
        state="candidate",
        reason="Native ConversationAgent text simulation passes locally; staging certification is pending.",
    ),
    "simulations.voice_webrtc": Capability(
        key="simulations.voice_webrtc",
        state="candidate",
        reason=(
            "Native WebRTC voice simulation is implemented through OpenCall; authenticated "
            "browser/Coturn certification is pending."
        ),
    ),
    "product.api_keys": Capability(
        key="product.api_keys",
        state="candidate",
        reason=(
            "Hashed scoped API keys, revocation, rotation and rate limits pass locally; "
            "multi-instance Redis staging certification is pending."
        ),
    ),
    "reports.operational": Capability(
        key="reports.operational",
        state="candidate",
        reason="Tenant-scoped operational reports and exports pass locally; staging data certification is pending.",
    ),
    "integrations.email": Capability(
        key="integrations.email",
        state="unavailable",
        reason="Email adapters are not certified for the first launch.",
    ),
    "integrations.calendar": Capability(
        key="integrations.calendar",
        state="unavailable",
        reason="Calendar adapters are not certified for the first launch.",
    ),
    "integrations.whatsapp_messaging": Capability(
        key="integrations.whatsapp_messaging",
        state="unavailable",
        reason="Outbound WhatsApp messaging adapters are not certified for the first launch.",
    ),
    "auth.password_reset": Capability(
        key="auth.password_reset",
        state="unavailable",
        reason="Password reset email/token flow is not implemented for the first launch.",
    ),
    "mcp.external": Capability(
        key="mcp.external",
        state="unavailable",
        reason="External MCP execution is not certified for the first launch.",
    ),
}


def list_capabilities() -> list[dict[str, str]]:
    """Return capabilities in stable key order."""
    return [CAPABILITIES[key].to_dict() for key in sorted(CAPABILITIES)]


def get_capability(key: str) -> Capability:
    """Return a known capability."""
    return CAPABILITIES[key]


def capability_unavailable(key: str) -> HTTPException:
    """Build a stable 501 response for unavailable launch capabilities."""
    capability = get_capability(key)
    return HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail={
            "code": "capability_unavailable",
            "capability": capability.key,
            "state": capability.state,
            "reason": capability.reason,
        },
    )


def require_production_capability(key: str) -> None:
    """Raise unless dated certification has promoted a capability to production."""
    if get_capability(key).state == "unavailable":
        raise capability_unavailable(key)

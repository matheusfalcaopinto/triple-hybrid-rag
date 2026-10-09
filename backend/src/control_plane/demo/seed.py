"""Idempotent seed data for a controlled investor/demo smoke test."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, TypeVar

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.auth.jwt import get_password_hash
from control_plane.db.models import (
    Agent,
    AgentSimulation,
    AgentSimulationTurn,
    AgentVersion,
    ApiKey,
    Call,
    CallEvent,
    CallRecording,
    CallSummary,
    CallToolLog,
    CallTranscriptSegment,
    Campaign,
    CampaignAttempt,
    CampaignEnrollment,
    CampaignRun,
    Establishment,
    EstablishmentCrmBinding,
    EstablishmentTelephonyPolicy,
    EstablishmentUser,
    HandoffRequest,
    Integration,
    IntegrationConnection,
    Lead,
    OperatorSession,
    PhoneNumber,
    PostCallJob,
    Runtime,
    User,
    WhatsAppCallPermission,
)

DEMO_LOGIN = "admin@demo.opencall.example.com"
DEMO_PASSWORD = "DemoVoiceAgent#2026"

DEMO_ESTABLISHMENT_ID = "demo_est_aurora"
DEMO_ADMIN_USER_ID = "demo_user_admin"
DEMO_OPERATOR_USER_ID = "demo_user_operator"
DEMO_AGENT_ID = "demo_agent_lia"
DEMO_AGENT_VERSION_ID = "demo_agent_lia_v1"
DEMO_RUNTIME_ID = "demo_runtime_fake"
DEMO_PHONE_ID = "demo_phone_main"
DEMO_POLICY_ID = "demo_policy_main"
DEMO_INTEGRATION_ID = "demo_integration_crm"
DEMO_CONNECTION_ID = "demo_connection_crm"
DEMO_CRM_BINDING_ID = "demo_crm_binding"
DEMO_CAMPAIGN_ID = "demo_campaign_solar"
DEMO_CAMPAIGN_RUN_ID = "demo_campaign_run_01"
DEMO_SIM_CALL_ID = "demo_call_sim_01"
DEMO_SIMULATION_ID = "demo_sim_lia_01"
DEMO_EXTERNAL_CRM_ORG_ID = "11111111-1111-4111-8111-111111111111"

_Model = TypeVar("_Model")


@dataclass(frozen=True, slots=True)
class DemoSeedResult:
    """Stable identifiers returned after a seed/verify run."""

    establishment_id: str
    admin_user_id: str
    operator_user_id: str
    admin_email: str
    operator_email: str
    admin_password: str
    agent_id: str
    agent_version_id: str
    campaign_id: str
    crm_org_id: str


async def seed_demo_database(session: AsyncSession) -> DemoSeedResult:
    """Create or update the complete control-plane dataset for a demo smoke test."""
    now = datetime.now(UTC)

    establishment = await _upsert(
        session,
        Establishment,
        DEMO_ESTABLISHMENT_ID,
        name="Aurora Energia Solar",
        timezone="America/Sao_Paulo",
        locale="pt-BR",
        is_active=True,
        billing_plan="demo",
        billing_status="trial",
    )
    await _upsert(
        session,
        EstablishmentTelephonyPolicy,
        DEMO_POLICY_ID,
        establishment_id=establishment.id,
        handoff_e164="+5511999990100",
        max_call_duration_seconds=900,
        business_hours=[
            {"day": day, "start": "09:00", "end": "18:00"}
            for day in ("mon", "tue", "wed", "thu", "fri")
        ],
        blacklist_e164=[],
    )

    admin = await _upsert(
        session,
        User,
        DEMO_ADMIN_USER_ID,
        email=DEMO_LOGIN,
        hashed_password=get_password_hash(DEMO_PASSWORD),
        display_name="Admin Demo",
        is_active=True,
        is_superuser=False,
        default_establishment_id=establishment.id,
    )
    operator = await _upsert(
        session,
        User,
        DEMO_OPERATOR_USER_ID,
        email="operador@demo.opencall.example.com",
        hashed_password=get_password_hash(DEMO_PASSWORD),
        display_name="Operador Demo",
        is_active=True,
        is_superuser=False,
        default_establishment_id=establishment.id,
    )
    await _upsert(
        session,
        EstablishmentUser,
        "demo_member_admin",
        establishment_id=establishment.id,
        user_id=admin.id,
        role="admin",
    )
    await _upsert(
        session,
        EstablishmentUser,
        "demo_member_operator",
        establishment_id=establishment.id,
        user_id=operator.id,
        role="operator",
    )

    integration = await _upsert(
        session,
        Integration,
        DEMO_INTEGRATION_ID,
        type="demo_crm",
        name="CRM Demo Controlado",
        description="Conjunto sintetico para smoke test de ferramentas nativas.",
        icon_url=None,
        category="crm",
        auth_type="api_key",
        oauth_config=None,
        is_active=True,
    )
    await _upsert(
        session,
        IntegrationConnection,
        DEMO_CONNECTION_ID,
        establishment_id=establishment.id,
        integration_id=integration.id,
        display_name="CRM Aurora Demo",
        status="active",
        is_enabled=True,
        auth_data={"mode": "demo", "credential": "redacted"},
        access_token_encrypted=None,
        refresh_token_encrypted=None,
        token_expires_at=None,
        last_error=None,
        last_error_at=None,
        last_used_at=now - timedelta(hours=2),
    )
    await _upsert(
        session,
        EstablishmentCrmBinding,
        DEMO_CRM_BINDING_ID,
        establishment_id=establishment.id,
        provider="supabase_demo",
        external_account_id=DEMO_EXTERNAL_CRM_ORG_ID,
        display_name="Aurora Energia Solar CRM",
        selection_source="demo_seed",
        is_active=True,
        routes={"read": "supabase", "write": "supabase"},
        defaults={"language": "pt-BR", "timezone": "America/Sao_Paulo"},
        metadata_json={"dataset": "controlled-smoketest", "synthetic": True},
    )
    await _upsert(
        session,
        ApiKey,
        "demo_api_key_disabled",
        establishment_id=establishment.id,
        created_by_user_id=admin.id,
        name="Demo disabled API key placeholder",
        key_prefix="ocp_demo_dis",
        key_hash="demo-disabled-key-hash-not-a-secret",
        status="disabled",
        rate_limit_per_minute=30,
        scopes=["calls:read", "reports:read", "tools:execute"],
        last_used_at=None,
        expires_at=None,
        revoked_at=None,
    )

    agent = await _upsert(
        session,
        Agent,
        DEMO_AGENT_ID,
        establishment_id=establishment.id,
        name="Lia - Qualificacao Solar",
        description="Agente demo para qualificar leads solares, consultar CRM e acionar handoff.",
        is_active=True,
        active_version_id=None,
    )
    version = await _upsert(
        session,
        AgentVersion,
        DEMO_AGENT_VERSION_ID,
        agent_id=agent.id,
        name="demo-v1",
        status="published",
        prompt=_agent_prompt(),
        model_config={"provider": "openai", "model": "gpt-4.1-mini", "temperature": 0.35},
        tools_config={
            "crm_lookup": {"enabled": True},
            "crm_write": {"enabled": True},
            "handoff": {"enabled": True, "mode": "warm_browser"},
            "whatsapp_calling": {"enabled": True, "permission_required": True},
            "runtime_tools": {
                "allowlist": [
                    "get_customer_by_phone",
                    "get_customer_facts",
                    "get_pending_tasks",
                    "get_call_history",
                    "get_call_script",
                    "search_knowledge_base",
                    "add_customer_fact",
                    "create_task",
                ],
                "writes_enabled": True,
                "schema_hashes": {},
            },
        },
        published_at=now - timedelta(days=3),
        published_by_user_id=admin.id,
    )
    agent.active_version_id = version.id
    await session.flush()

    await _upsert(
        session,
        PhoneNumber,
        DEMO_PHONE_ID,
        establishment_id=establishment.id,
        e164="+551140420260",
        provider="fake",
        channel="pstn",
        routing_agent_id=agent.id,
        is_active=True,
        display_name="Linha Demo Aurora",
        provider_sid="PNDEMOAURORA",
    )
    await _upsert(
        session,
        Runtime,
        DEMO_RUNTIME_ID,
        establishment_id=establishment.id,
        container_name="voice-agent-demo-aurora",
        container_id="demo-container-not-running",
        image_tag="voice-agent-runtime:demo",
        host_port=18626,
        base_url="http://localhost:18626",
        status="running",
        is_ready=True,
        ready_issues=[],
        last_health_check_at=now - timedelta(minutes=5),
        agent_info={"mode": "demo", "agent_id": agent.id, "version_id": version.id},
        env_config={"CALL_ENGINE_MODE": "fake", "CRM_DATASET": "controlled-smoketest"},
    )

    leads = await _seed_leads(session, establishment.id, now)
    await _seed_campaign(session, establishment.id, agent.id, version.id, leads, now)
    calls = await _seed_calls(session, establishment.id, agent.id, version.id, leads, now)
    await _seed_campaign_enrollments(session, leads, now)
    await _seed_handoff_and_permissions(session, establishment.id, admin.id, operator.id, calls, now)
    await _seed_simulation(session, establishment.id, agent.id, version, admin.id, now)

    await session.flush()
    return _result()


async def verify_demo_database(session: AsyncSession) -> dict[str, Any]:
    """Return a compact readiness report for the demo dataset."""
    result = _result()
    checks = {
        "establishment": await _exists(session, Establishment, result.establishment_id),
        "admin_user": await _exists(session, User, DEMO_ADMIN_USER_ID),
        "published_agent_version": await _exists(session, AgentVersion, result.agent_version_id),
        "active_agent": await _agent_is_active(session),
        "crm_binding": await _exists(session, EstablishmentCrmBinding, DEMO_CRM_BINDING_ID),
        "campaign": await _exists(session, Campaign, result.campaign_id),
        "handoff_queue": await _count(session, HandoffRequest, result.establishment_id) >= 2,
        "whatsapp_permissions": (
            await _count(session, WhatsAppCallPermission, result.establishment_id) >= 2
        ),
        "reportable_calls": await _count(session, Call, result.establishment_id) >= 18,
        "simulation": await _exists(session, AgentSimulation, DEMO_SIMULATION_ID),
    }
    return {
        "ready": all(checks.values()),
        "checks": checks,
        "ids": {
            "establishment_id": result.establishment_id,
            "agent_id": result.agent_id,
            "agent_version_id": result.agent_version_id,
            "campaign_id": result.campaign_id,
            "crm_org_id": result.crm_org_id,
        },
        "login": {
            "email": result.admin_email,
            "operator_email": result.operator_email,
            "password": DEMO_PASSWORD,
        },
    }


async def _seed_leads(
    session: AsyncSession, establishment_id: str, now: datetime
) -> list[Lead]:
    specs = [
        ("demo_lead_01", "+5511987650001", "Marina Costa", "qualified", "850", "R$ 690"),
        ("demo_lead_02", "+5511987650002", "Rafael Lima", "contacted", "510", "R$ 430"),
        ("demo_lead_03", "+5511987650003", "Carla Nunes", "new", "1200", "R$ 980"),
        ("demo_lead_04", "+5511987650004", "Joao Batista", "converted", "730", "R$ 610"),
        ("demo_lead_05", "+5511987650005", "Patricia Alves", "not_interested", "390", "R$ 320"),
        ("demo_lead_06", "+5511987650006", "Eduardo Rocha", "new", "910", "R$ 760"),
        ("demo_lead_07", "+5511987650007", "Fernanda Melo", "qualified", "650", "R$ 540"),
        ("demo_lead_08", "+5511987650008", "Grupo Horizonte", "contacted", "2200", "R$ 1.900"),
        ("demo_lead_09", "+5511987650009", "Beatriz Araujo", "new", "480", "R$ 410"),
        ("demo_lead_10", "+5511987650010", "Lucas Pereira", "qualified", "1040", "R$ 870"),
        ("demo_lead_11", "+5511987650011", "Renata Gomes", "contacted", "560", "R$ 470"),
        ("demo_lead_12", "+5511987650012", "Condominio Vista", "new", "3100", "R$ 2.650"),
    ]
    leads: list[Lead] = []
    for index, (lead_id, phone, name, status, usage, bill) in enumerate(specs, start=1):
        contacted_at = now - timedelta(days=index) if status != "new" else None
        lead = await _upsert(
            session,
            Lead,
            lead_id,
            establishment_id=establishment_id,
            phone_e164=phone,
            name=name,
            email=f"lead{index}@demo.opencall.example.com",
            status=status,
            source="demo_smoketest",
            import_job_id="demo_import_2026_09",
            custom_fields={
                "segment": "solar_residential" if index != 8 else "solar_smb",
                "monthly_consumption_kwh": usage,
                "monthly_bill": bill,
                "city": "Sao Paulo",
                "interest": "economia na conta e financiamento",
            },
            notes="Lead sintetico para demonstracao controlada.",
            last_contacted_at=contacted_at,
            total_calls=1 if contacted_at else 0,
        )
        leads.append(lead)
    return leads


async def _seed_campaign(
    session: AsyncSession,
    establishment_id: str,
    agent_id: str,
    version_id: str,
    leads: list[Lead],
    now: datetime,
) -> None:
    await _upsert(
        session,
        Campaign,
        DEMO_CAMPAIGN_ID,
        establishment_id=establishment_id,
        name="Demo Solar - Leads Controlados",
        agent_id=agent_id,
        agent_version_id=version_id,
        provider="fake",
        channel="pstn",
        profile_id="demo-safe-dialer",
        from_e164="+551140420260",
        status="paused",
        lead_filter={"source": "demo_smoketest", "status": ["new", "contacted", "qualified"]},
        pace_config={"calls_per_minute": 1, "max_concurrent": 1},
        schedule={
            "timezone": "America/Sao_Paulo",
            "days": ["mon", "tue", "wed", "thu", "fri"],
            "start": "09:00",
            "end": "18:00",
        },
        total_leads=len(leads),
        leads_contacted=5,
        leads_completed=3,
        started_at=now - timedelta(days=4),
        completed_at=None,
    )
    await _upsert(
        session,
        CampaignRun,
        DEMO_CAMPAIGN_RUN_ID,
        campaign_id=DEMO_CAMPAIGN_ID,
        started_at=now - timedelta(days=2, hours=3),
        ended_at=now - timedelta(days=2, hours=2),
        status="paused",
        calls_made=8,
        calls_answered=6,
        error_message=None,
    )


async def _seed_campaign_enrollments(
    session: AsyncSession,
    leads: list[Lead],
    now: datetime,
) -> None:
    for index, lead in enumerate(leads, start=1):
        enrollment = await _upsert(
            session,
            CampaignEnrollment,
            f"demo_enroll_{index:02d}",
            campaign_id=DEMO_CAMPAIGN_ID,
            lead_id=lead.id,
            status="completed" if index <= 3 else "pending",
            attempts=1 if index <= 5 else 0,
            max_attempts=3,
            last_attempt_at=now - timedelta(days=index) if index <= 5 else None,
            next_attempt_at=now + timedelta(days=1) if index > 5 else None,
            locked_until=None,
            lease_owner=None,
            last_call_id=f"demo_call_twilio_{index:02d}" if index <= 5 else None,
            last_error=None,
        )
        if index <= 5:
            await _upsert(
                session,
                CampaignAttempt,
                f"demo_attempt_{index:02d}",
                campaign_id=DEMO_CAMPAIGN_ID,
                enrollment_id=enrollment.id,
                lead_id=lead.id,
                call_id=f"demo_call_twilio_{index:02d}",
                attempt_number=1,
                status="completed",
                provider="fake",
                channel="pstn",
                from_e164="+551140420260",
                to_e164=lead.phone_e164,
                lease_owner=None,
                locked_until=None,
                next_attempt_at=None,
                idempotency_key=f"demo-campaign:{DEMO_CAMPAIGN_ID}:{lead.id}:1",
                last_error=None,
            )


async def _seed_calls(
    session: AsyncSession,
    establishment_id: str,
    agent_id: str,
    version_id: str,
    leads: list[Lead],
    now: datetime,
) -> list[Call]:
    calls: list[Call] = []
    call_specs = (
        [("twilio", "pstn", "outbound") for _ in range(8)]
        + [("fake", "voice_simulation", "inbound") for _ in range(3)]
        + [("fake", "pstn", "inbound") for _ in range(4)]
        + [("meta", "whatsapp", "outbound") for _ in range(2)]
    )
    for index, (provider, channel, direction) in enumerate(call_specs, start=1):
        lead = leads[(index - 1) % len(leads)]
        call_id = _call_id(provider, index)
        started_at = now - timedelta(days=(index % 10), hours=index)
        answered_at = started_at + timedelta(seconds=8)
        ended_at = answered_at + timedelta(seconds=145 + index)
        status = "handoff" if index in {2, 3} else "completed"
        call = await _upsert(
            session,
            Call,
            call_id,
            establishment_id=establishment_id,
            agent_id=agent_id,
            agent_version_id=version_id,
            runtime_id=DEMO_RUNTIME_ID,
            product_call_id=f"prod_demo_{index:02d}",
            engine_call_id=f"engine_demo_{index:02d}",
            provider=provider,
            channel=channel,
            provider_call_sid=f"SIDDEMO{index:02d}",
            outbound_idempotency_key=f"demo-call-{index:02d}",
            outbound_request_fingerprint=f"fingerprint-{index:02d}",
            outbound_dispatch_status="sent" if direction == "outbound" else None,
            outbound_dispatch_error=None,
            outbound_dispatched_at=started_at if direction == "outbound" else None,
            direction=direction,
            from_e164="+551140420260" if direction == "outbound" else lead.phone_e164,
            to_e164=lead.phone_e164 if direction == "outbound" else "+551140420260",
            status=status,
            started_at=started_at,
            answered_at=answered_at,
            ended_at=ended_at,
            duration_seconds=int((ended_at - answered_at).total_seconds()),
            hangup_by="customer",
            final_status="qualified" if index % 3 == 0 else "completed",
            projected_sequence=4,
            sentiment_label="positive" if index % 3 else "neutral",
            sentiment_score=0.72 if index % 3 else 0.51,
            sentiment_computed_at=ended_at + timedelta(seconds=20),
            transcript_status="ready",
            recording_status="ready",
            post_call_status="completed",
            campaign_id=DEMO_CAMPAIGN_ID if provider == "twilio" else None,
            lead_id=lead.id,
        )
        calls.append(call)
        await _seed_call_artifacts(session, call, lead, index, started_at, ended_at)
        lead.last_call_id = call.id
        lead.total_calls = max(lead.total_calls, 1)
        if lead.last_contacted_at is None or lead.last_contacted_at < started_at:
            lead.last_contacted_at = started_at
    return calls


async def _seed_call_artifacts(
    session: AsyncSession,
    call: Call,
    lead: Lead,
    index: int,
    started_at: datetime,
    ended_at: datetime,
) -> None:
    events = [
        ("queued", started_at - timedelta(seconds=20)),
        ("started", started_at),
        ("answered", started_at + timedelta(seconds=8)),
        ("completed", ended_at),
    ]
    for sequence, (event_type, occurred_at) in enumerate(events, start=1):
        await _upsert(
            session,
            CallEvent,
            f"demo_evt_{index:02d}_{sequence}",
            call_id=call.id,
            event_type=event_type,
            occurred_at=occurred_at,
            idempotency_key=f"{call.id}:event:{event_type}:{sequence}",
            payload={"demo": True, "sequence": sequence},
        )
    transcript = [
        ("agent", "Oi, aqui e a Lia da Aurora Energia. Posso te fazer duas perguntas rapidas?"),
        (
            "customer",
            f"Pode sim. Eu sou {lead.name} e quero entender se energia solar faz sentido.",
        ),
        (
            "agent",
            "Pelo seu consumo estimado, consigo te mostrar uma simulacao e agendar avaliacao.",
        ),
    ]
    for sequence, (speaker, text) in enumerate(transcript, start=1):
        await _upsert(
            session,
            CallTranscriptSegment,
            f"demo_seg_{index:02d}_{sequence}",
            call_id=call.id,
            segment_id=f"seg-{index:02d}-{sequence}",
            speaker=speaker,
            text=text,
            started_at=started_at + timedelta(seconds=sequence * 20),
            ended_at=started_at + timedelta(seconds=sequence * 20 + 12),
            confidence=0.94,
            idempotency_key=f"{call.id}:segment:{sequence}",
        )
    await _upsert(
        session,
        CallSummary,
        f"demo_summary_{index:02d}",
        call_id=call.id,
        summary_text=f"{lead.name} demonstrou interesse em avaliar energia solar.",
        key_points=["interesse em economia", "aberto a simulacao", "contato valido"],
        action_items=["Enviar simulacao solar", "Agendar visita tecnica"],
        customer_intent="qualificacao_solar",
        resolution_status="qualified" if index % 3 == 0 else "follow_up",
        model_used="demo-summary",
    )
    await _upsert(
        session,
        PostCallJob,
        f"demo_post_call_{index:02d}",
        call_id=call.id,
        status="completed",
        mode="fake",
        attempts=1,
        max_attempts=3,
        next_attempt_at=None,
        locked_until=None,
        last_error=None,
        processed_at=ended_at + timedelta(seconds=30),
    )
    await _upsert(
        session,
        CallRecording,
        f"demo_recording_{index:02d}",
        call_id=call.id,
        engine_recording_id=f"demo-recording-{index:02d}",
        recording_url=f"https://demo.local/recordings/{call.id}.wav",
        storage_provider="demo",
        content_type="audio/wav",
        duration_seconds=call.duration_seconds,
        file_size_bytes=256000 + index,
    )
    tool_names = ["crm_lookup_customer", "crm_create_opportunity"] if index <= 6 else ["crm_lookup_customer"]
    for tool_index, tool_name in enumerate(tool_names, start=1):
        await _upsert(
            session,
            CallToolLog,
            f"demo_tool_{index:02d}_{tool_index}",
            call_id=call.id,
            tool_name=tool_name,
            invocation_id=f"inv-{index:02d}-{tool_index}",
            trace_id=f"trace-demo-{index:02d}",
            schema_hash=None,
            outcome="success",
            arguments={"phone": lead.phone_e164},
            result={"success": True, "demo": True},
            error=None,
            occurred_at=ended_at - timedelta(seconds=30 - tool_index),
            duration_ms=180 + index,
            idempotency_key=f"{call.id}:tool:{tool_name}:{tool_index}",
        )


async def _seed_handoff_and_permissions(
    session: AsyncSession,
    establishment_id: str,
    admin_user_id: str,
    operator_user_id: str,
    calls: list[Call],
    now: datetime,
) -> None:
    await _upsert(
        session,
        OperatorSession,
        "demo_operator_session",
        establishment_id=establishment_id,
        user_id=operator_user_id,
        status="available",
        display_name="Operador Demo",
        current_handoff_id=None,
        last_seen_at=now - timedelta(minutes=2),
    )
    await _upsert(
        session,
        HandoffRequest,
        "demo_handoff_claimed",
        establishment_id=establishment_id,
        call_id=calls[1].id,
        requested_by_user_id=admin_user_id,
        assigned_operator_user_id=operator_user_id,
        operator_session_id="demo_operator_session",
        idempotency_key="demo-handoff-claimed",
        lease_owner=None,
        locked_until=None,
        status="claimed",
        mode="warm_browser",
        fallback_mode="pstn",
        handoff_e164="+5511999990100",
        reason="Lead pediu especialista para proposta final.",
        engine_handoff_id="engine-handoff-demo-claimed",
        media_session_id="media-demo-claimed",
        signaling_url="wss://demo.local/handoffs/demo_handoff_claimed",
        fallback_status="skipped",
        fallback_attempts=0,
        fallback_result={"reason": "operator_claimed"},
        fallback_last_error=None,
        fallback_next_attempt_at=None,
        fallback_started_at=None,
        fallback_completed_at=None,
        trace_id="trace-handoff-claimed",
        expires_at=now + timedelta(minutes=15),
        claimed_at=now - timedelta(minutes=10),
        declined_at=None,
        cancelled_at=None,
        completed_at=None,
        failure_reason=None,
    )
    await _upsert(
        session,
        HandoffRequest,
        "demo_handoff_queued",
        establishment_id=establishment_id,
        call_id=calls[2].id,
        requested_by_user_id=admin_user_id,
        assigned_operator_user_id=None,
        operator_session_id=None,
        idempotency_key="demo-handoff-queued",
        lease_owner=None,
        locked_until=None,
        status="queued",
        mode="warm_browser",
        fallback_mode="pstn",
        handoff_e164="+5511999990100",
        reason="Cliente quer falar com humano antes de agendar vistoria.",
        engine_handoff_id="engine-handoff-demo-queued",
        media_session_id="media-demo-queued",
        signaling_url="wss://demo.local/handoffs/demo_handoff_queued",
        fallback_status="pending",
        fallback_attempts=0,
        fallback_result=None,
        fallback_last_error=None,
        fallback_next_attempt_at=now + timedelta(minutes=2),
        fallback_started_at=None,
        fallback_completed_at=None,
        trace_id="trace-handoff-queued",
        expires_at=now + timedelta(minutes=20),
        claimed_at=None,
        declined_at=None,
        cancelled_at=None,
        completed_at=None,
        failure_reason=None,
    )
    for index, (phone, status) in enumerate(
        [("+5511987650001", "granted"), ("+5511987650002", "requested")],
        start=1,
    ):
        await _upsert(
            session,
            WhatsAppCallPermission,
            f"demo_waba_perm_{index}",
            establishment_id=establishment_id,
            phone_e164=phone,
            status=status,
            provider="meta",
            source="demo_seed",
            provider_request_id=f"waba-demo-{index}",
            requested_by_user_id=admin_user_id,
            requested_at=now - timedelta(days=index),
            granted_at=now - timedelta(days=index, hours=-1) if status == "granted" else None,
            expires_at=now + timedelta(days=7) if status == "granted" else None,
            revoked_at=None,
            revocation_reason=None,
        )


async def _seed_simulation(
    session: AsyncSession,
    establishment_id: str,
    agent_id: str,
    version: AgentVersion,
    admin_user_id: str,
    now: datetime,
) -> None:
    simulation_call = await _upsert(
        session,
        Call,
        DEMO_SIM_CALL_ID,
        establishment_id=establishment_id,
        agent_id=agent_id,
        agent_version_id=version.id,
        runtime_id=DEMO_RUNTIME_ID,
        product_call_id="prod_demo_sim",
        engine_call_id="engine_demo_sim",
        provider="fake",
        channel="voice_simulation",
        provider_call_sid=None,
        outbound_idempotency_key="demo-simulation-call",
        outbound_request_fingerprint="simulation-fingerprint",
        outbound_dispatch_status=None,
        outbound_dispatch_error=None,
        outbound_dispatched_at=None,
        direction="inbound",
        from_e164="+5511987650099",
        to_e164="+551140420260",
        status="completed",
        started_at=now - timedelta(hours=1),
        answered_at=now - timedelta(hours=1) + timedelta(seconds=2),
        ended_at=now - timedelta(hours=1) + timedelta(minutes=3),
        duration_seconds=178,
        hangup_by="system",
        final_status="demo_completed",
        projected_sequence=3,
        sentiment_label="positive",
        sentiment_score=0.81,
        sentiment_computed_at=now - timedelta(minutes=50),
        transcript_status="ready",
        recording_status="not_recorded",
        post_call_status="completed",
        campaign_id=None,
        lead_id=None,
    )
    await _upsert(
        session,
        AgentSimulation,
        DEMO_SIMULATION_ID,
        establishment_id=establishment_id,
        agent_id=agent_id,
        agent_version_id=version.id,
        call_id=simulation_call.id,
        created_by_user_id=admin_user_id,
        engine_simulation_id="engine-sim-demo-01",
        voice_media_session_id="media-sim-demo-01",
        voice_signaling_url="wss://demo.local/simulations/demo_sim_lia_01",
        provider_mode="fake",
        status="completed",
        operation_status="succeeded",
        execution_state="legacy",
        next_turn_sequence=2,
        active_turn_id=None,
        voice_used=True,
        prompt_snapshot=version.prompt,
        model_config_snapshot=version.model_config,
        tools_config_snapshot=version.tools_config,
        metadata_json={"scenario": "investor-smoketest", "synthetic": True},
        last_turn_at=now - timedelta(minutes=55),
    )
    await _upsert(
        session,
        AgentSimulationTurn,
        "demo_sim_turn_01",
        simulation_id=DEMO_SIMULATION_ID,
        created_by_user_id=admin_user_id,
        sequence=1,
        operation_status="succeeded",
        role="user",
        input_text="Quero simular uma chamada para qualificar um lead solar.",
        response_text="Perfeito. Vou abrir com identificacao, confirmar interesse e consultar o CRM.",
        tool_results=[{"tool": "get_call_script", "success": True}],
        engine_turn_id="engine-turn-demo-01",
        trace_id="trace-sim-demo-01",
    )


async def _upsert(
    session: AsyncSession,
    model: type[_Model],
    row_id: str,
    **values: Any,
) -> _Model:
    row = await session.get(model, row_id)
    if row is None:
        row = model(id=row_id, **values)  # type: ignore[call-arg]
        session.add(row)
    else:
        for key, value in values.items():
            setattr(row, key, value)
    await session.flush()
    return row


async def _exists(session: AsyncSession, model: type[Any], row_id: str) -> bool:
    return await session.get(model, row_id) is not None


async def _count(session: AsyncSession, model: type[Any], establishment_id: str) -> int:
    statement = select(func.count()).select_from(model)
    if hasattr(model, "establishment_id"):
        statement = statement.where(model.establishment_id == establishment_id)
    return int(await session.scalar(statement) or 0)


async def _agent_is_active(session: AsyncSession) -> bool:
    agent = await session.get(Agent, DEMO_AGENT_ID)
    return bool(agent and agent.is_active and agent.active_version_id == DEMO_AGENT_VERSION_ID)


def _result() -> DemoSeedResult:
    return DemoSeedResult(
        establishment_id=DEMO_ESTABLISHMENT_ID,
        admin_user_id=DEMO_ADMIN_USER_ID,
        operator_user_id=DEMO_OPERATOR_USER_ID,
        admin_email=DEMO_LOGIN,
        operator_email="operador@demo.opencall.example.com",
        admin_password=DEMO_PASSWORD,
        agent_id=DEMO_AGENT_ID,
        agent_version_id=DEMO_AGENT_VERSION_ID,
        campaign_id=DEMO_CAMPAIGN_ID,
        crm_org_id=DEMO_EXTERNAL_CRM_ORG_ID,
    )


def _call_id(provider: str, index: int) -> str:
    if provider == "twilio":
        return f"demo_call_twilio_{index:02d}"
    if provider == "meta":
        return f"demo_call_meta_{index:02d}"
    return f"demo_call_fake_{index:02d}"


def _agent_prompt() -> str:
    return (
        "Voce e Lia, agente de voz da Aurora Energia Solar. "
        "Objetivo: qualificar interesse, confirmar dados basicos, consultar CRM quando houver "
        "telefone identificado, responder objecoes comuns sobre energia solar e acionar handoff "
        "humano quando o lead pedir proposta, negociacao ou atendimento especializado. "
        "Nunca prometa instalacao sem validacao tecnica."
    )

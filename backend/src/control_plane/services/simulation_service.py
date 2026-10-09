"""Durable control-plane simulation operations."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, cast
from uuid import UUID, uuid4, uuid5

from fastapi import HTTPException, status
from sqlalchemy import func, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql.elements import ColumnElement
from sqlalchemy.sql.selectable import Exists

from control_plane.config import settings
from control_plane.db.models.agent import Agent, AgentVersion
from control_plane.db.models.call import Call, CallToolLog
from control_plane.db.models.simulation import AgentSimulation, AgentSimulationTurn
from control_plane.db.models.user import EstablishmentUser, User
from control_plane.events.tickets import SimulationVoiceTicket
from control_plane.observability.metrics import metrics
from control_plane.schemas.agent import MAX_AGENT_PROMPT_CHARS
from control_plane.schemas.simulation import (
    SimulationCreateRequest,
    SimulationResponse,
    SimulationToolInvocation,
    SimulationToolResult,
    SimulationTurnHistoryResponse,
    SimulationTurnRequest,
    SimulationTurnResponse,
)
from control_plane.schemas.tools import ToolExecutionRequest
from control_plane.services.call_engine import (
    AgentSimulationResult,
    CallEngineClient,
    CallEngineError,
    SimulateTextTurnCommand,
    SimulationTurnResult,
    StartAgentSimulationCommand,
)
from control_plane.services.service_timezone import resolve_service_timezone
from control_plane.services.tool_gateway import ToolGateway, _schema_hashes

SIMULATION_NAMESPACE = UUID("e3c9a42f-3c9d-46de-92d3-5e923bd0d608")
SIMULATION_DEADLINE_SECONDS = 300
SIMULATION_MAX_MODEL_ROUNDS = 8
SIMULATION_MAX_TOOL_CALLS = 32
REDACTED_TOOL_KEYS = {
    "cpf",
    "document",
    "email",
    "phone",
    "phone_e164",
    "token",
    "authorization",
    "password",
    "secret",
}

_CREATE_LOCKS: dict[tuple[str, str, str, str], asyncio.Lock] = {}
_SIMULATION_LOCKS: dict[str, asyncio.Lock] = {}


class _FenceLostError(Exception):
    """The original operation no longer has authority for another effect."""


@dataclass(frozen=True)
class SimulationCreateResult:
    """Create/readback response plus HTTP status."""

    response: SimulationResponse
    status_code: int


@dataclass(frozen=True)
class SimulationTurnResultEnvelope:
    """Turn response plus HTTP status."""

    response: SimulationTurnResponse
    status_code: int


@dataclass(frozen=True)
class SimulationVoiceScope:
    """Current durable scope for browser simulation voice signaling."""

    establishment_id: str
    simulation_id: str
    engine_simulation_id: str
    media_session_id: str
    voice_signaling_url: str | None
    provider_mode: str


async def create_simulation(
    session: AsyncSession,
    *,
    agent_id: str,
    request: SimulationCreateRequest,
    user: User,
    engine_client: CallEngineClient,
    enforce_provider_mode: Any,
) -> SimulationCreateResult:
    """Reserve a simulation before starting the engine-side session."""
    agent = await _resolve_agent(session, agent_id)
    user_id = user.id
    tenant_id = agent.establishment_id
    resolved_agent_id = agent.id
    await _require_current_operator_access(session, user, tenant_id)
    key_hash = _key_hash(
        tenant_id=tenant_id,
        principal_id=user.id,
        operation="create",
        client_key=request.client_request_key,
    )

    async with _create_lock(tenant_id, user.id, resolved_agent_id, key_hash):
        existing = await _existing_simulation(
            session,
            establishment_id=tenant_id,
            user_id=user.id,
            agent_id=resolved_agent_id,
            key_hash=key_hash,
        )
        if existing is not None:
            existing_hash = _create_request_hash_for_simulation(existing, request)
            if existing.request_hash != existing_hash:
                raise _hash_conflict("simulation request key already exists with different payload")
            await _expire_pending_simulation(session, existing)
            metrics.record_simulation_operation("create", "replay")
            return SimulationCreateResult(
                response=_simulation_response(existing),
                status_code=_status_for_operation(existing.operation_status, replay=True),
            )

        enforce_provider_mode(request)
        version = await _resolve_active_version(session, agent)
        version_id = version.id
        prompt_snapshot = version.prompt
        if not prompt_snapshot or len(prompt_snapshot) > MAX_AGENT_PROMPT_CHARS:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={"code": "agent_prompt_too_large", "max_characters": MAX_AGENT_PROMPT_CHARS},
            )
        model_config_snapshot = version.model_config
        tools_config_snapshot = version.tools_config
        provider_mode = request.provider_mode
        service_timezone_snapshot = await resolve_service_timezone(session, tenant_id)
        metadata_json = {
            **(request.metadata or {}),
            "service_timezone": service_timezone_snapshot,
            "engine_receipt": None,
        }
        request_hash = _create_request_hash(
            establishment_id=tenant_id,
            user_id=user.id,
            agent_id=resolved_agent_id,
            version_id=version_id,
            request=request,
        )
        now = await _database_now(session)
        deadline_at = now + timedelta(seconds=SIMULATION_DEADLINE_SECONDS)
        owner_token = str(uuid4())
        simulation_id = f"sim_{uuid4().hex[:12]}"
        call_id = str(uuid4())
        trace_id = f"trace_{uuid5(SIMULATION_NAMESPACE, f'trace:{simulation_id}').hex}"
        call = Call(
            id=call_id,
            establishment_id=tenant_id,
            product_call_id=str(uuid5(SIMULATION_NAMESPACE, f"product:{simulation_id}")),
            engine_call_id=None,
            provider="fake",
            channel="voice_simulation",
            provider_call_sid=None,
            direction="inbound",
            from_e164="+10000000001",
            to_e164="+10000000002",
            agent_id=resolved_agent_id,
            agent_version_id=version_id,
            status="queued",
            started_at=None,
            answered_at=None,
            ended_at=None,
            transcript_status="pending",
            recording_status="pending",
            post_call_status="pending",
        )
        simulation = AgentSimulation(
            id=simulation_id,
            establishment_id=tenant_id,
            agent_id=resolved_agent_id,
            agent_version_id=version_id,
            call_id=call.id,
            created_by_user_id=user.id,
            engine_simulation_id=None,
            provider_mode=provider_mode,
            status="pending",
            prompt_snapshot=prompt_snapshot,
            model_config_snapshot=model_config_snapshot,
            tools_config_snapshot=tools_config_snapshot,
            metadata_json=metadata_json,
            last_turn_at=None,
            client_request_key_hash=key_hash,
            request_hash=request_hash,
            operation_status="pending",
            failure_code=None,
            owner_token=owner_token,
            deadline_at=deadline_at,
            dispatch_started_at=None,
            finished_at=None,
            execution_state="blocked",
            next_turn_sequence=1,
            active_turn_id=None,
            voice_used=False,
        )
        session.add_all([call, simulation])
        try:
            await session.commit()
        except IntegrityError:
            await session.rollback()
            winner = await _existing_simulation(
                session,
                establishment_id=tenant_id,
                user_id=user.id,
                agent_id=resolved_agent_id,
                key_hash=key_hash,
            )
            if winner is None:
                raise
            if winner.request_hash != request_hash:
                raise _hash_conflict("simulation request key already exists with different payload")
            metrics.record_simulation_operation("create", "replay")
            await _expire_pending_simulation(session, winner)
            return SimulationCreateResult(
                _simulation_response(winner), _status_for_operation(winner.operation_status, replay=True),
            )
        metrics.record_simulation_operation("create", "reserved")

    await session.execute(
        update(AgentSimulation)
        .where(
            AgentSimulation.id == simulation.id,
            AgentSimulation.operation_status == "pending",
            AgentSimulation.owner_token == owner_token,
        )
        .values(dispatch_started_at=datetime.now(UTC))
        .execution_options(synchronize_session=False)
    )
    await session.commit()
    effect_returned = False
    engine_result: AgentSimulationResult | None = None
    try:
        await _require_current_operator_access(session, user, tenant_id)
        await _ensure_owned(session, simulation_id, owner_token, deadline_at)
        engine_result = await engine_client.start_agent_simulation(
            StartAgentSimulationCommand(
                simulation_id=simulation_id,
                tenant_id=tenant_id,
                agent_id=resolved_agent_id,
                agent_version_id=version_id,
                call_id=call_id,
                trace_id=trace_id,
                prompt=prompt_snapshot,
                model_config=model_config_snapshot,
                tools_config=tools_config_snapshot,
                provider_mode=provider_mode,
                service_timezone=service_timezone_snapshot,
                metadata=metadata_json,
            ),
            idempotency_key=str(uuid5(SIMULATION_NAMESPACE, f"engine:{simulation_id}")),
        )
        effect_returned = True
        await session.refresh(simulation)
        if simulation.status in {"closing", "closed"}:
            await _close_late_engine_session(
                session, simulation=simulation, owner_token=owner_token, deadline_at=deadline_at,
                engine_id=engine_result.engine_simulation_id, engine_client=engine_client,
            )
            return SimulationCreateResult(
                _simulation_response(simulation),
                _status_for_operation(simulation.operation_status, replay=False),
            )
        _validate_effective_simulation_config(
            engine_result, provider_mode, prompt_snapshot, model_config_snapshot, tools_config_snapshot,
            service_timezone_snapshot,
        )
        await _require_current_operator_access(session, user_id, tenant_id)
        await session.refresh(simulation)
        await _mark_simulation_terminal(
            session, simulation, owner_token=owner_token, deadline_at=deadline_at,
            operation_status="succeeded", failure_code=None,
            engine_simulation_id=engine_result.engine_simulation_id, engine_status=engine_result.status,
            engine_receipt={
                "runtime_mode": engine_result.runtime_mode,
                "effective_config": engine_result.effective_config,
            },
        )
        if simulation.status in {"closing", "closed"}:
            await _close_late_engine_session(
                session, simulation=simulation, owner_token=owner_token, deadline_at=deadline_at,
                engine_id=engine_result.engine_simulation_id, engine_client=engine_client,
            )
    except asyncio.CancelledError:
        raise
    except _FenceLostError:
        await session.rollback()
        await session.refresh(simulation)
        await _expire_pending_simulation(session, simulation)
        metrics.record_simulation_operation("create", "stale_finalization")
        return SimulationCreateResult(
            _simulation_response(simulation), _status_for_operation(simulation.operation_status, replay=False),
        )
    except HTTPException:
        raise
    except Exception:
        await session.rollback()
        try:
            await _require_current_operator_access(session, user_id, tenant_id)
            await session.refresh(simulation)
            await _mark_simulation_terminal(
                session, simulation, owner_token=owner_token, deadline_at=deadline_at,
                operation_status="uncertain", failure_code=(
                    "final_commit_uncertain" if effect_returned else "engine_dispatch_uncertain"
                ), engine_simulation_id=(
                    engine_result.engine_simulation_id if engine_result else None
                ), engine_status=None,
            )
        except HTTPException:
            raise
        except Exception as exc:
            await session.rollback()
            await _force_simulation_uncertain(
                session, simulation_id=simulation_id, owner_token=owner_token,
                deadline_at=deadline_at, failure_code="final_commit_uncertain",
            )
            raise _persistence_unavailable(simulation_id) from exc
        metrics.record_simulation_operation("create", "uncertain")
        return SimulationCreateResult(
            _simulation_response(simulation), _status_for_operation(simulation.operation_status, replay=False),
        )

    if simulation.operation_status in {"succeeded", "uncertain"}:
        metrics.record_simulation_operation("create", simulation.operation_status)
    return SimulationCreateResult(
        _simulation_response(simulation), _status_for_operation(simulation.operation_status, replay=False),
    )


async def get_simulation_by_request_key(
    session: AsyncSession,
    *,
    agent_id: str,
    client_request_key: str,
    user: User,
) -> SimulationResponse:
    """Read the simulation reserved by a client create key."""
    agent = await _resolve_agent(session, agent_id)
    await _require_current_operator_access(session, user, agent.establishment_id)
    key_hash = _key_hash(
        tenant_id=agent.establishment_id,
        principal_id=user.id,
        operation="create",
        client_key=client_request_key,
    )
    simulation = await _existing_simulation(
        session,
        establishment_id=agent.establishment_id,
        user_id=user.id,
        agent_id=agent.id,
        key_hash=key_hash,
    )
    if simulation is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Simulation request not found")
    await _expire_pending_simulation(session, simulation)
    await _expire_active_turn(session, simulation)
    metrics.record_simulation_operation("create", "readback")
    return _simulation_response(simulation)


async def get_simulation_detail(
    session: AsyncSession,
    *,
    agent_id: str,
    simulation_id: str,
    user: User,
) -> SimulationResponse:
    """Read one authorized simulation by id."""
    simulation = await _load_simulation(session, simulation_id)
    if simulation.agent_id != agent_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Simulation not found")
    await _require_current_operator_access(session, user, simulation.establishment_id)
    await _expire_pending_simulation(session, simulation)
    await _expire_active_turn(session, simulation)
    metrics.record_simulation_operation("create", "readback")
    return _simulation_response(simulation)


async def create_text_turn(
    session: AsyncSession,
    *,
    simulation_id: str,
    request: SimulationTurnRequest,
    user: User,
    engine_client: CallEngineClient,
    gateway: ToolGateway,
) -> SimulationTurnResultEnvelope:
    """Reserve a turn before executing tools or engine text dispatch."""
    simulation = await _load_simulation(session, simulation_id)
    tenant_id = simulation.establishment_id
    user_id = user.id
    resolved_simulation_id = simulation.id
    await _require_current_operator_access(session, user, tenant_id)
    if request.execution_mode == "tool_diagnostic" and simulation.provider_mode != "fake":
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"code": "manual_tools_require_fake_diagnostic"},
        )
    key_hash = _key_hash(
        tenant_id=tenant_id,
        principal_id=user.id,
        operation="turn",
        client_key=request.client_turn_key,
    )

    async with _simulation_lock(resolved_simulation_id):
        simulation = await _lock_simulation_row(session, resolved_simulation_id)
        tenant_id = simulation.establishment_id
        call_id = simulation.call_id
        engine_simulation_id = simulation.engine_simulation_id
        await _expire_pending_simulation(session, simulation)
        existing = await _existing_turn(
            session,
            simulation_id=resolved_simulation_id,
            user_id=user.id,
            key_hash=key_hash,
        )
        if existing is not None:
            request_hash = _turn_request_hash_for_simulation(simulation, request, principal_id=user.id)
            if existing.request_hash != request_hash:
                raise _hash_conflict("simulation turn key already exists with different payload")
            await _expire_pending_turn(session, simulation, existing)
            metrics.record_simulation_operation("turn", "replay")
            return SimulationTurnResultEnvelope(
                response=await _turn_response(session, simulation, existing),
                status_code=_status_for_operation(existing.operation_status, replay=True),
            )
        _enforce_existing_simulation_new_effects(simulation)
        if simulation.operation_status == "pending":
            raise _simulation_blocked("simulation_pending", "Simulation creation is still pending")
        if simulation.operation_status == "uncertain" or simulation.execution_state == "blocked":
            raise _simulation_blocked("simulation_blocked", "Simulation is blocked by uncertain state")
        if simulation.execution_state == "legacy":
            raise _simulation_blocked("simulation_legacy_read_only", "Legacy simulation is read-only")
        if simulation.voice_used:
            raise _simulation_blocked("simulation_voice_used", "Voice-used simulations require a new text session")
        if simulation.active_turn_id:
            raise _simulation_blocked("simulation_turn_in_progress", "Simulation already has an active turn")
        if not engine_simulation_id:
            simulation.execution_state = "unavailable"
            await session.commit()
            raise _simulation_blocked("simulation_not_ready", "Simulation has no engine session")

        request_hash = _turn_request_hash_for_simulation(simulation, request, principal_id=user.id)
        owner_token = str(uuid4())
        now = await _database_now(session)
        deadline_at = now + timedelta(seconds=SIMULATION_DEADLINE_SECONDS)
        turn_id = f"stn_{uuid4().hex[:12]}"
        trace_id = f"trace_{uuid5(SIMULATION_NAMESPACE, f'turn:{resolved_simulation_id}:{turn_id}').hex}"
        manifest = _tool_manifest(request, call_id)
        turn = AgentSimulationTurn(
            id=turn_id,
            simulation_id=resolved_simulation_id,
            role="user",
            input_text=request.message,
            response_text=None,
            tool_results=[],
            engine_turn_id=None,
            trace_id=trace_id,
            created_by_user_id=user.id,
            client_turn_key_hash=key_hash,
            request_hash=request_hash,
            sequence=simulation.next_turn_sequence,
            operation_status="pending",
            failure_code=None,
            owner_token=owner_token,
            deadline_at=deadline_at,
            dispatch_started_at=None,
            finished_at=None,
            tool_manifest=manifest,
        )
        simulation.active_turn_id = turn.id
        simulation.next_turn_sequence += 1
        session.add(turn)
        try:
            await session.commit()
        except IntegrityError:
            await session.rollback()
            winner = await _existing_turn(
                session,
                simulation_id=resolved_simulation_id,
                user_id=user.id,
                key_hash=key_hash,
            )
            if winner is None:
                raise
            if winner.request_hash != request_hash:
                raise _hash_conflict("simulation turn key already exists with different payload")
            metrics.record_simulation_operation("turn", "replay")
            await session.refresh(simulation)
            await _expire_pending_turn(session, simulation, winner)
            return SimulationTurnResultEnvelope(
                await _turn_response(session, simulation, winner), _status_for_operation(winner.operation_status, replay=True),
            )
        metrics.record_simulation_operation("turn", "reserved")

    tool_results: list[SimulationToolResult] = []
    effect_returned = False
    uncertain_effect = False
    try:
        await session.execute(
            update(AgentSimulationTurn)
            .where(
                AgentSimulationTurn.id == turn.id,
                AgentSimulationTurn.operation_status == "pending",
                AgentSimulationTurn.owner_token == owner_token,
            )
            .values(dispatch_started_at=datetime.now(UTC))
            .execution_options(synchronize_session=False)
        )
        await session.commit()
        for ordinal, invocation in enumerate(request.tool_invocations):
            await _require_current_operator_access(session, user, tenant_id)
            await _ensure_owned(session, resolved_simulation_id, owner_token, deadline_at, turn_id)
            tool_response = await gateway.execute(
                session,
                ToolExecutionRequest(
                    call_id=call_id,
                    tool_name=invocation.tool_name,
                    arguments=invocation.arguments,
                    invocation_id=invocation.invocation_id,
                    trace_id=trace_id,
                    schema_hash=invocation.schema_hash,
                ),
            )
            # Gateway-local outcomes may only flush. Preserve their audit before
            # rechecking the fence, including when this worker lost ownership.
            await session.commit()
            await _require_current_operator_access(session, user, tenant_id)
            await _ensure_owned(session, resolved_simulation_id, owner_token, deadline_at, turn_id)
            result = SimulationToolResult(
                tool_name=tool_response.tool_name,
                outcome=tool_response.outcome,
                result=cast(dict[str, object] | None, _redact_tool_payload(tool_response.result)),
                error=tool_response.error,
                audit_id=tool_response.audit_id,
            )
            tool_results.append(result)
            manifest = _attach_manifest_audit(manifest, ordinal, tool_response.audit_id)
            await _save_tool_progress(
                session, simulation_id=resolved_simulation_id, turn_id=turn_id,
                owner_token=owner_token, deadline_at=deadline_at,
                tool_results=[item.model_dump() for item in tool_results], manifest=manifest,
            )
            await _require_current_operator_access(session, user, tenant_id)
            if tool_response.error == "tool_execution_uncertain" or (
                isinstance(tool_response.result, Mapping)
                and tool_response.result.get("uncertain") is True
            ):
                await session.refresh(simulation)
                await session.refresh(turn)
                await _mark_turn_terminal(
                    session,
                    simulation,
                    turn,
                    owner_token=owner_token,
                    deadline_at=deadline_at,
                    operation_status="uncertain",
                    failure_code="tool_execution_uncertain",
                    response_text=None,
                    engine_turn_id=None,
                )
                metrics.record_simulation_operation("turn", "uncertain")
                return SimulationTurnResultEnvelope(
                    await _turn_response(session, simulation, turn),
                    _status_for_operation(turn.operation_status, replay=False),
                )

        await _require_current_operator_access(session, user, tenant_id)
        await _ensure_owned(session, resolved_simulation_id, owner_token, deadline_at, turn_id)
        if request.execution_mode == "conversation":
            engine_result, uncertain_effect = await _run_model_tool_cycle(
                session, simulation=simulation, turn_id=turn_id, request=request,
                user_id=user_id, owner_token=owner_token, deadline_at=deadline_at,
                engine_client=engine_client, gateway=gateway, trace_id=trace_id,
            )
        else:
            engine_result = await engine_client.simulate_text_turn(
                SimulateTextTurnCommand(
                    simulation_id=resolved_simulation_id,
                    engine_simulation_id=engine_simulation_id,
                    call_id=call_id,
                    tenant_id=tenant_id,
                    message=request.message,
                    trace_id=trace_id,
                    tool_results=[result.model_dump() for result in tool_results],
                ),
                idempotency_key=str(uuid5(SIMULATION_NAMESPACE, f"turn:{resolved_simulation_id}:{turn_id}")),
            )
        effect_returned = True
        await _require_current_operator_access(session, user_id, tenant_id)
        await session.refresh(simulation)
        await session.refresh(turn)
        await _mark_turn_terminal(
            session, simulation, turn, owner_token=owner_token, deadline_at=deadline_at,
            operation_status="uncertain" if uncertain_effect else "succeeded",
            failure_code="tool_execution_uncertain" if uncertain_effect else None,
            response_text=engine_result.response_text, engine_turn_id=engine_result.engine_turn_id,
            finished_at=engine_result.created_at,
        )
    except asyncio.CancelledError:
        raise
    except _FenceLostError:
        await session.rollback()
        await session.refresh(simulation)
        await session.refresh(turn)
        await _expire_pending_turn(session, simulation, turn)
        metrics.record_simulation_operation("turn", "stale_finalization")
        return SimulationTurnResultEnvelope(
            await _turn_response(session, simulation, turn), _status_for_operation(turn.operation_status, replay=False),
        )
    except HTTPException:
        raise
    except Exception:
        await session.rollback()
        try:
            await _require_current_operator_access(session, user_id, tenant_id)
            await session.refresh(simulation)
            await session.refresh(turn)
            await _mark_turn_terminal(
                session, simulation, turn, owner_token=owner_token, deadline_at=deadline_at,
                operation_status="uncertain", failure_code=(
                    "final_commit_uncertain" if effect_returned else "engine_dispatch_uncertain"
                ), response_text=None, engine_turn_id=None,
            )
        except HTTPException:
            raise
        except Exception as exc:
            await session.rollback()
            await _force_turn_uncertain(
                session, simulation_id=resolved_simulation_id, turn_id=turn_id,
                owner_token=owner_token, deadline_at=deadline_at, tool_results=None,
                tool_manifest=None, failure_code="final_commit_uncertain",
            )
            raise _persistence_unavailable(resolved_simulation_id, turn_id) from exc
        metrics.record_simulation_operation("turn", "uncertain")
        return SimulationTurnResultEnvelope(
            await _turn_response(session, simulation, turn), _status_for_operation(turn.operation_status, replay=False),
        )

    if turn.operation_status in {"succeeded", "uncertain"}:
        metrics.record_simulation_operation("turn", turn.operation_status)
    return SimulationTurnResultEnvelope(
        await _turn_response(session, simulation, turn), _status_for_operation(turn.operation_status, replay=False),
    )


async def close_simulation(
    session: AsyncSession, *, agent_id: str, simulation_id: str,
    user: User, engine_client: CallEngineClient,
) -> None:
    """Block new effects durably before releasing the engine session; keep audit history."""
    async with _simulation_lock(simulation_id):
        simulation = await _lock_simulation_row(session, simulation_id)
        if simulation.agent_id != agent_id:
            raise HTTPException(status_code=404, detail="Simulation not found")
        await _require_current_operator_access(session, user, simulation.establishment_id)
        if simulation.status == "closed":
            return
        engine_id, tenant_id = simulation.engine_simulation_id, simulation.establishment_id
        simulation.status = "closing"
        simulation.execution_state = "unavailable"
        await session.commit()
    await _finish_simulation_close(
        session, simulation_id=simulation_id, engine_id=engine_id,
        tenant_id=tenant_id, engine_client=engine_client,
    )


def _voice_scope_filters(scope: SimulationVoiceScope) -> tuple[ColumnElement[bool], ...]:
    return (
        AgentSimulation.id == scope.simulation_id,
        AgentSimulation.establishment_id == scope.establishment_id,
        AgentSimulation.engine_simulation_id == scope.engine_simulation_id,
        AgentSimulation.voice_media_session_id == scope.media_session_id,
        AgentSimulation.voice_signaling_url == scope.voice_signaling_url,
        AgentSimulation.provider_mode == scope.provider_mode,
    )


async def close_simulation_from_engine(
    session: AsyncSession, *, scope: SimulationVoiceScope, engine_client: CallEngineClient,
) -> bool:
    """Project a trusted engine terminal receipt onto its captured durable identity.

    This is an internal lifecycle seam, not user admission. Authorization changes
    do not erase an already-bound engine's obligation to release its own session.
    """
    async with _simulation_lock(scope.simulation_id):
        retained = await session.execute(update(AgentSimulation).where(
            *_voice_scope_filters(scope), AgentSimulation.status != "closed",
        ).values(status="closing", execution_state="unavailable"))
        if _rowcount(retained) != 1:
            already_closed = await session.scalar(select(AgentSimulation.id).where(
                *_voice_scope_filters(scope), AgentSimulation.status == "closed",
            ))
            await session.rollback()
            return already_closed is not None
        await session.commit()
    await _finish_simulation_close(
        session, simulation_id=scope.simulation_id, engine_id=scope.engine_simulation_id,
        tenant_id=scope.establishment_id, engine_client=engine_client, voice_scope=scope,
    )
    return True


async def _finish_simulation_close(
    session: AsyncSession, *, simulation_id: str, engine_id: str | None,
    tenant_id: str, engine_client: CallEngineClient,
    voice_scope: SimulationVoiceScope | None = None,
) -> None:
    """Drain the captured engine, then acknowledge only that cleanup obligation."""
    try:
        if engine_id:
            await engine_client.close_agent_simulation(engine_id, tenant_id)
    except CallEngineError as exc:
        raise HTTPException(status_code=503, detail={
            "code": "simulation_cleanup_unavailable",
            "message": "Simulation is blocked; retry closing to release engine resources",
        }) from exc
    await session.execute(update(AgentSimulation).where(
        AgentSimulation.id == simulation_id,
        AgentSimulation.status == "closing",
        AgentSimulation.engine_simulation_id == engine_id,
        *(_voice_scope_filters(voice_scope) if voice_scope is not None else ()),
    ).values(status="closed", execution_state="unavailable"))
    await session.commit()


async def _close_late_engine_session(
    session: AsyncSession, *, simulation: AgentSimulation, owner_token: str,
    deadline_at: datetime, engine_id: str, engine_client: CallEngineClient,
) -> None:
    """A late create receipt must keep a durable, retryable cleanup obligation."""
    simulation_id, tenant_id = simulation.id, simulation.establishment_id
    retained = await session.execute(update(AgentSimulation).where(
        AgentSimulation.id == simulation_id,
        AgentSimulation.owner_token == owner_token,
        AgentSimulation.deadline_at == deadline_at,
        AgentSimulation.status.in_(("closing", "closed")),
        or_(AgentSimulation.engine_simulation_id.is_(None),
            AgentSimulation.engine_simulation_id == engine_id),
    ).values(
        engine_simulation_id=engine_id, status="closing", execution_state="unavailable",
    ).execution_options(synchronize_session=False))
    if _rowcount(retained) != 1:
        await session.rollback()
        raise _FenceLostError
    await session.commit()
    await session.refresh(simulation)
    await engine_client.close_agent_simulation(engine_id, tenant_id)
    await session.execute(update(AgentSimulation).where(
        AgentSimulation.id == simulation_id,
        AgentSimulation.engine_simulation_id == engine_id,
        AgentSimulation.status == "closing",
    ).values(status="closed", execution_state="unavailable"))
    await session.commit()
    await session.refresh(simulation)


def _validate_effective_simulation_config(
    result: AgentSimulationResult, provider_mode: str, prompt: str,
    model_config: dict[str, Any], tools_config: dict[str, Any],
    service_timezone: str | None = None,
) -> None:
    """A live session must acknowledge the actual prompt and version configuration."""
    if provider_mode != "live":
        return
    receipt = result.effective_config
    if result.runtime_mode != "live" or not isinstance(receipt, dict):
        raise CallEngineError("live simulation did not acknowledge a live runtime")
    if receipt.get("prompt_sha256") != hashlib.sha256(prompt.encode("utf-8")).hexdigest():
        raise CallEngineError("simulation prompt hash mismatch")
    if "service_timezone" not in receipt or receipt["service_timezone"] != service_timezone:
        raise CallEngineError("simulation service timezone mismatch")
    effective_hash = receipt.get("system_prompt_sha256")
    if not isinstance(effective_hash, str) or len(effective_hash) != 64 or any(
        character not in "0123456789abcdef" for character in effective_hash
    ):
        raise CallEngineError("simulation effective prompt hash is missing or invalid")
    if service_timezone is None and effective_hash != receipt["prompt_sha256"]:
        raise CallEngineError("simulation effective prompt hash mismatch")
    try:
        config_hash = _sha256({key: value for key, value in receipt.items() if key != "config_sha256"})
    except (TypeError, ValueError) as exc:
        raise CallEngineError("simulation configuration receipt is invalid") from exc
    if receipt.get("config_sha256") != config_hash:
        raise CallEngineError("simulation configuration receipt hash mismatch")
    if receipt.get("tools_config_sha256") != _sha256(tools_config):
        raise CallEngineError("simulation tool configuration hash mismatch")
    effective_model = receipt.get("model_config")
    if not isinstance(effective_model, dict):
        raise CallEngineError("simulation model configuration is missing")
    for key in ("provider", "model", "temperature", "max_tokens", "thinking"):
        if key in model_config and effective_model.get(key) != model_config[key]:
            raise CallEngineError(f"simulation model configuration mismatch: {key}")
    if effective_model.get("reasoning_effort") != model_config.get("reasoning_effort"):
        raise CallEngineError("simulation model configuration mismatch: reasoning_effort")


async def _run_model_tool_cycle(
    session: AsyncSession, *, simulation: AgentSimulation, turn_id: str,
    request: SimulationTurnRequest, user_id: str, owner_token: str,
    deadline_at: datetime, engine_client: CallEngineClient, gateway: ToolGateway,
    trace_id: str,
) -> tuple[SimulationTurnResult, bool]:
    """Run model-selected tools through the same durable, authorized gateway."""
    simulation_id, tenant_id, call_id = simulation.id, simulation.establishment_id, simulation.call_id
    engine_simulation_id = simulation.engine_simulation_id
    assert engine_simulation_id is not None
    pinned_hashes = _schema_hashes(simulation.tools_config_snapshot)
    runtime_tools = simulation.tools_config_snapshot.get("runtime_tools", {})
    silent_tools = set(runtime_tools.get("silent_tools", []))
    pending_results: list[dict[str, Any]] = []
    saved_results: list[dict[str, Any]] = []
    manifest: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    uncertain = False
    for round_index in range(SIMULATION_MAX_MODEL_ROUNDS):
        await _require_current_operator_access(session, user_id, tenant_id)
        await _ensure_owned(session, simulation_id, owner_token, deadline_at, turn_id)
        result = await engine_client.simulate_text_turn(
            SimulateTextTurnCommand(
                simulation_id=simulation_id, engine_simulation_id=engine_simulation_id,
                call_id=call_id, tenant_id=tenant_id,
                message=request.message if round_index == 0 else "", trace_id=trace_id,
                tool_results=pending_results, client_turn_id=turn_id, round_index=round_index,
                tool_execution_policy="read_only" if uncertain else "all",
                recovery_deadline_at=deadline_at,
            ),
            idempotency_key=str(uuid5(
                SIMULATION_NAMESPACE, f"turn:{simulation_id}:{turn_id}:round:{round_index}",
            )),
        )
        await _require_current_operator_access(session, user_id, tenant_id)
        await _ensure_owned(session, simulation_id, owner_token, deadline_at, turn_id)
        if not result.tool_calls:
            silent_completion = not uncertain and result.llm_suppressed and bool(pending_results) and all(
                item["result"]["tool_name"] in silent_tools
                and item["result"]["outcome"] == "success"
                and not item["result"]["error"]
                for item in pending_results
            )
            if result.llm_suppressed and not silent_completion:
                raise CallEngineError("simulation suppressed a non-silent tool result")
            if result.finish_reason != "stop" or (
                not result.response_text.strip() and not silent_completion
            ):
                raise CallEngineError("simulation model did not complete the turn")
            return result, uncertain
        if result.finish_reason != "tool_calls":
            raise CallEngineError("simulation model returned inconsistent tool calls")
        pending_results = []
        for call in result.tool_calls:
            if call.tool_call_id in seen_ids or len(seen_ids) >= SIMULATION_MAX_TOOL_CALLS:
                raise CallEngineError("simulation repeated a tool call id or exceeded tool limit")
            seen_ids.add(call.tool_call_id)
            invocation_id = f"{turn_id}:{hashlib.sha256(call.tool_call_id.encode()).hexdigest()[:40]}"
            schema_hash = pinned_hashes.get(call.tool_name)
            invocation = SimulationToolInvocation(
                tool_name=call.tool_name, arguments=call.arguments, invocation_id=invocation_id,
                schema_hash=schema_hash if isinstance(schema_hash, str) else None,
            )
            manifest.append({
                "ordinal": len(manifest), "source": "model", "tool_call_id": call.tool_call_id,
                "tool_name": invocation.tool_name, "invocation_id": invocation_id,
                "input_hash": _sha256({"tool_name": invocation.tool_name,
                                       "arguments": invocation.arguments,
                                       "schema_hash": invocation.schema_hash}),
                "audit_id": None,
                "audit_key": f"{call_id}:tool:{invocation.tool_name}:{invocation_id}",
            })
            await _save_tool_progress(
                session, simulation_id=simulation_id, turn_id=turn_id,
                owner_token=owner_token, deadline_at=deadline_at,
                tool_results=saved_results, manifest=manifest,
            )
            await _require_current_operator_access(session, user_id, tenant_id)
            await _ensure_owned(session, simulation_id, owner_token, deadline_at, turn_id)
            tool_request = ToolExecutionRequest(
                call_id=call_id, tool_name=invocation.tool_name, arguments=invocation.arguments,
                invocation_id=invocation_id, trace_id=trace_id, schema_hash=invocation.schema_hash,
            )
            if uncertain:
                tool_response = await gateway.execute(session, tool_request, read_only=True)
            else:
                tool_response = await gateway.execute(session, tool_request)
            await session.commit()
            await _require_current_operator_access(session, user_id, tenant_id)
            await _ensure_owned(session, simulation_id, owner_token, deadline_at, turn_id)
            envelope = {
                "tool_name": tool_response.tool_name, "outcome": tool_response.outcome,
                "result": tool_response.result, "error": tool_response.error,
                "audit_id": tool_response.audit_id,
            }
            pending_results.append({"tool_call_id": call.tool_call_id, "result": envelope})
            saved_results.append(SimulationToolResult(
                tool_name=tool_response.tool_name, outcome=tool_response.outcome,
                result=cast(dict[str, object] | None, _redact_tool_payload(tool_response.result)),
                error=tool_response.error, audit_id=tool_response.audit_id,
                tool_call_id=call.tool_call_id,
            ).model_dump())
            manifest[-1] = {**manifest[-1], "audit_id": tool_response.audit_id}
            await _save_tool_progress(
                session, simulation_id=simulation_id, turn_id=turn_id,
                owner_token=owner_token, deadline_at=deadline_at,
                tool_results=saved_results, manifest=manifest,
            )
            uncertain = uncertain or tool_response.error == "tool_execution_uncertain" or (
                isinstance(tool_response.result, Mapping)
                and tool_response.result.get("uncertain") is True
            )
    raise CallEngineError("simulation model exceeded round limit")


async def get_turn_by_request_key(
    session: AsyncSession,
    *,
    simulation_id: str,
    client_turn_key: str,
    user: User,
) -> SimulationTurnResponse:
    """Read one simulation turn by client key."""
    simulation = await _load_simulation(session, simulation_id)
    await _require_current_operator_access(session, user, simulation.establishment_id)
    key_hash = _key_hash(
        tenant_id=simulation.establishment_id,
        principal_id=user.id,
        operation="turn",
        client_key=client_turn_key,
    )
    turn = await _existing_turn(session, simulation_id=simulation.id, user_id=user.id, key_hash=key_hash)
    if turn is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Simulation turn request not found")
    await _expire_pending_turn(session, simulation, turn)
    metrics.record_simulation_operation("turn", "readback")
    return await _turn_response(session, simulation, turn)


async def get_turn_detail(
    session: AsyncSession,
    *,
    simulation_id: str,
    turn_id: str,
    user: User,
) -> SimulationTurnResponse:
    """Read one simulation turn by durable server id."""
    simulation = await _load_simulation(session, simulation_id)
    await _require_current_operator_access(session, user, simulation.establishment_id)
    turn = await session.scalar(
        select(AgentSimulationTurn).where(
            AgentSimulationTurn.id == turn_id,
            AgentSimulationTurn.simulation_id == simulation.id,
        )
    )
    if turn is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Simulation turn not found")
    await _expire_pending_turn(session, simulation, turn)
    metrics.record_simulation_operation("turn", "readback")
    return await _turn_response(session, simulation, turn)


async def list_turn_history(
    session: AsyncSession,
    *,
    agent_id: str,
    simulation_id: str,
    limit: int,
    cursor: str | None,
    user: User,
) -> SimulationTurnHistoryResponse:
    """Return ordered, simulation-scoped turn history."""
    simulation = await _load_simulation(session, simulation_id)
    if simulation.agent_id != agent_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Simulation not found")
    await _require_current_operator_access(session, user, simulation.establishment_id)
    limit = max(1, min(limit, 100))
    after_sequence: int | None = None
    after_id: str | None = None
    if cursor:
        cursor_simulation_id, after_sequence, after_id = _decode_cursor(cursor)
        if cursor_simulation_id != simulation.id:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={
                    "code": "invalid_cursor_scope",
                    "message": "Simulation history cursor does not match this simulation",
                },
            )
    statement = (
        select(AgentSimulationTurn)
        .where(AgentSimulationTurn.simulation_id == simulation.id)
        .order_by(AgentSimulationTurn.sequence, AgentSimulationTurn.id)
        .limit(limit + 1)
    )
    if after_sequence is not None and after_id is not None:
        statement = statement.where(
            (AgentSimulationTurn.sequence > after_sequence)
            | (
                (AgentSimulationTurn.sequence == after_sequence)
                & (AgentSimulationTurn.id > after_id)
            )
        )
    turns = list((await session.scalars(statement)).all())
    page = turns[:limit]
    next_cursor = None
    if len(turns) > limit and page:
        last = page[-1]
        next_cursor = f"{simulation.id}:{last.sequence or 0}:{last.id}"
    for turn in page:
        await _expire_pending_turn(session, simulation, turn)
    return SimulationTurnHistoryResponse(
        items=[await _turn_response(session, simulation, turn) for turn in page],
        next_cursor=next_cursor,
    )


async def claim_voice_use(session: AsyncSession, *, simulation: AgentSimulation, user: User) -> None:
    """Claim sticky voice use under the same admission state as text turns."""
    async with _simulation_lock(simulation.id):
        simulation = await _lock_simulation_row(session, simulation.id)
        await _require_current_operator_access(session, user, simulation.establishment_id)
        _enforce_existing_simulation_new_effects(simulation)
        if not simulation.engine_simulation_id:
            raise _simulation_blocked("simulation_not_ready", "Simulation has no engine session")
        if simulation.active_turn_id or simulation.operation_status in {"pending", "uncertain"}:
            raise _simulation_blocked("simulation_text_turn_in_progress", "Text turn blocks voice admission")
        if simulation.voice_used:
            raise _simulation_blocked("simulation_voice_used", "Voice has already been used")
        result = await session.execute(
            update(AgentSimulation)
            .where(
                AgentSimulation.id == simulation.id,
                AgentSimulation.active_turn_id.is_(None),
                AgentSimulation.voice_used.is_(False),
                AgentSimulation.operation_status == "succeeded",
                AgentSimulation.execution_state == "ready",
            )
            .values(voice_used=True)
            .execution_options(synchronize_session=False)
        )
        if _rowcount(result) != 1:
            await session.rollback()
            raise _simulation_blocked("simulation_voice_claim_conflict", "Voice admission conflicted")
        await session.commit()
        await session.refresh(simulation)


async def load_simulation_voice_scope(
    session: AsyncSession,
    ticket: SimulationVoiceTicket,
) -> SimulationVoiceScope | None:
    """Resolve current simulation voice scope and authorization in one database read."""
    simulation = await session.scalar(
        select(AgentSimulation).where(
            AgentSimulation.id == ticket.simulation_id,
            AgentSimulation.establishment_id == ticket.establishment_id,
            AgentSimulation.status.in_(("active", "ready")),
            AgentSimulation.operation_status == "succeeded",
            AgentSimulation.execution_state == "ready",
            AgentSimulation.voice_used.is_(True),
            AgentSimulation.active_turn_id.is_(None),
            AgentSimulation.engine_simulation_id.is_not(None),
            AgentSimulation.engine_simulation_id != "",
            AgentSimulation.voice_media_session_id.is_not(None),
            AgentSimulation.voice_media_session_id != "",
            AgentSimulation.voice_media_session_id == ticket.media_session_id,
            _current_operator_access_exists(ticket.user_id, ticket.establishment_id),
        )
    )
    if simulation is None:
        return None
    try:
        _enforce_existing_simulation_new_effects(simulation)
    except HTTPException:
        return None
    if simulation.engine_simulation_id is None or simulation.voice_media_session_id is None:
        return None
    return SimulationVoiceScope(
        establishment_id=simulation.establishment_id,
        simulation_id=simulation.id,
        engine_simulation_id=simulation.engine_simulation_id,
        media_session_id=simulation.voice_media_session_id,
        voice_signaling_url=simulation.voice_signaling_url,
        provider_mode=simulation.provider_mode,
    )


def _create_lock(establishment_id: str, user_id: str, agent_id: str, key_hash: str) -> asyncio.Lock:
    return _CREATE_LOCKS.setdefault((establishment_id, user_id, agent_id, key_hash), asyncio.Lock())


def _simulation_lock(simulation_id: str) -> asyncio.Lock:
    return _SIMULATION_LOCKS.setdefault(simulation_id, asyncio.Lock())


async def _resolve_agent(session: AsyncSession, agent_id: str) -> Agent:
    agent = await session.scalar(select(Agent).where(Agent.id == agent_id))
    if agent is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Agent not found")
    await session.refresh(agent)
    return agent


async def _resolve_active_version(session: AsyncSession, agent: Agent) -> AgentVersion:
    await session.refresh(agent)
    if not agent.is_active or not agent.active_version_id:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "agent_not_simulatable", "message": "Agent has no active version"},
        )
    version = await session.scalar(
        select(AgentVersion).where(
            AgentVersion.id == agent.active_version_id,
            AgentVersion.agent_id == agent.id,
        )
    )
    if version is None or version.status != "published":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "agent_version_not_published", "message": "Active version is not published"},
        )
    await session.refresh(version)
    return version


async def _require_current_operator_access(
    session: AsyncSession,
    user: User | str,
    establishment_id: str,
) -> None:
    user_id = user if isinstance(user, str) else user.id
    allowed = await session.scalar(select(_current_operator_access_exists(user_id, establishment_id)))
    if not allowed:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Operator access required")


def _current_operator_access_exists(user_id: str, establishment_id: str) -> Exists:
    membership_exists = (
        select(EstablishmentUser.id)
        .where(
            EstablishmentUser.user_id == user_id,
            EstablishmentUser.establishment_id == establishment_id,
            EstablishmentUser.role.in_(("admin", "operator")),
        )
        .exists()
    )
    return (
        select(User.id)
        .where(
            User.id == user_id,
            User.is_active.is_(True),
            or_(User.is_superuser.is_(True), membership_exists),
        )
        .exists()
    )


async def _existing_simulation(
    session: AsyncSession,
    *,
    establishment_id: str,
    user_id: str,
    agent_id: str,
    key_hash: str,
) -> AgentSimulation | None:
    return cast(
        AgentSimulation | None,
        await session.scalar(
        select(AgentSimulation).where(
            AgentSimulation.establishment_id == establishment_id,
            AgentSimulation.created_by_user_id == user_id,
            AgentSimulation.agent_id == agent_id,
            AgentSimulation.client_request_key_hash == key_hash,
        )
        ),
    )


async def _load_simulation(session: AsyncSession, simulation_id: str) -> AgentSimulation:
    simulation = await session.scalar(select(AgentSimulation).where(AgentSimulation.id == simulation_id))
    if simulation is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Simulation not found")
    return simulation


async def _lock_simulation_row(session: AsyncSession, simulation_id: str) -> AgentSimulation:
    statement = select(AgentSimulation).where(AgentSimulation.id == simulation_id)
    bind = session.get_bind()
    if bind.dialect.name != "sqlite":
        statement = statement.with_for_update()
    simulation = await session.scalar(statement.execution_options(populate_existing=True))
    if simulation is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Simulation not found")
    return simulation


async def _existing_turn(
    session: AsyncSession,
    *,
    simulation_id: str,
    user_id: str,
    key_hash: str,
) -> AgentSimulationTurn | None:
    return cast(
        AgentSimulationTurn | None,
        await session.scalar(
        select(AgentSimulationTurn).where(
            AgentSimulationTurn.simulation_id == simulation_id,
            AgentSimulationTurn.created_by_user_id == user_id,
            AgentSimulationTurn.client_turn_key_hash == key_hash,
        )
        ),
    )


async def _database_now(session: AsyncSession) -> datetime:
    """Use the database clock, not a possibly skewed application worker clock."""
    if session.get_bind().dialect.name == "postgresql":
        value = await session.scalar(select(func.clock_timestamp()))
    else:
        value = await session.scalar(select(func.strftime("%Y-%m-%d %H:%M:%f", "now")))
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    return _as_utc(cast(datetime, value))


def _database_clock(session: AsyncSession) -> ColumnElement[datetime]:
    """Evaluate deadline predicates at the database statement, including subsecond SQLite time."""
    if session.get_bind().dialect.name == "postgresql":
        return cast(ColumnElement[datetime], func.clock_timestamp())
    return cast(ColumnElement[datetime], func.strftime("%Y-%m-%d %H:%M:%f000", "now"))


async def _save_tool_progress(
    session: AsyncSession, *, simulation_id: str, turn_id: str, owner_token: str,
    deadline_at: datetime, tool_results: list[dict[str, Any]], manifest: list[dict[str, Any]],
) -> None:
    """An earlier check is insufficient: the audit-link write itself must be fenced."""
    # Submission locks parent before turn. Keep that order for every child write
    # which depends on the parent claim, without holding it across external I/O.
    await _lock_simulation_row(session, simulation_id)
    parent_owned = select(AgentSimulation.id).where(
        AgentSimulation.id == simulation_id, AgentSimulation.active_turn_id == turn_id,
        AgentSimulation.execution_state == "ready", AgentSimulation.voice_used.is_(False),
    ).exists()
    result = await session.execute(update(AgentSimulationTurn).where(
        AgentSimulationTurn.id == turn_id, AgentSimulationTurn.operation_status == "pending",
        AgentSimulationTurn.owner_token == owner_token,
        AgentSimulationTurn.deadline_at == deadline_at,
        AgentSimulationTurn.deadline_at > _database_clock(session), parent_owned,
    ).values(tool_results=tool_results, tool_manifest=manifest).execution_options(
        synchronize_session=False,
    ))
    if _rowcount(result) != 1:
        await session.rollback()
        raise _FenceLostError
    await session.commit()


async def _ensure_owned(
    session: AsyncSession,
    simulation_id: str,
    owner_token: str,
    deadline_at: datetime,
    turn_id: str | None = None,
) -> None:
    """Check the immutable reservation fence and close the transaction before I/O."""
    if turn_id is None:
        statement = select(AgentSimulation.id).where(
            AgentSimulation.id == simulation_id,
            AgentSimulation.operation_status == "pending",
            AgentSimulation.status != "closing",
            AgentSimulation.status != "closed",
            AgentSimulation.owner_token == owner_token,
            AgentSimulation.deadline_at == deadline_at,
            AgentSimulation.deadline_at > _database_clock(session),
        )
    else:
        statement = select(AgentSimulationTurn.id).join(
            AgentSimulation, AgentSimulation.id == AgentSimulationTurn.simulation_id,
        ).where(
            AgentSimulationTurn.id == turn_id,
            AgentSimulationTurn.operation_status == "pending",
            AgentSimulationTurn.owner_token == owner_token,
            AgentSimulationTurn.deadline_at == deadline_at,
            AgentSimulationTurn.deadline_at > _database_clock(session),
            AgentSimulation.id == simulation_id,
            AgentSimulation.active_turn_id == turn_id,
            AgentSimulation.operation_status == "succeeded",
            AgentSimulation.execution_state == "ready",
            AgentSimulation.voice_used.is_(False),
        )
    owned = await session.scalar(statement)
    await session.commit()
    if owned is None:
        raise _FenceLostError


async def _mark_simulation_terminal(
    session: AsyncSession,
    simulation: AgentSimulation,
    *,
    owner_token: str,
    deadline_at: datetime,
    operation_status: str,
    failure_code: str | None,
    engine_simulation_id: str | None,
    engine_status: str | None,
    engine_receipt: dict[str, object] | None = None,
) -> None:
    simulation_id = simulation.id
    now = await _database_now(session)
    result = await session.execute(
        update(AgentSimulation)
        .where(
            AgentSimulation.id == simulation.id,
            AgentSimulation.operation_status == "pending",
            AgentSimulation.owner_token == owner_token,
            AgentSimulation.deadline_at > _database_clock(session),
            AgentSimulation.deadline_at == deadline_at,
            AgentSimulation.status != "closing",
            AgentSimulation.status != "closed",
        )
        .values(
            engine_simulation_id=engine_simulation_id,
            status=engine_status or operation_status,
            operation_status=operation_status,
            failure_code=failure_code,
            execution_state="ready" if operation_status == "succeeded" else "blocked",
            finished_at=now,
            **({"metadata_json": {**(simulation.metadata_json or {}),
                                   "engine_receipt": engine_receipt}} if engine_receipt else {}),
        )
        .execution_options(synchronize_session=False)
    )
    if _rowcount(result) != 1:
        await session.rollback()
        await session.refresh(simulation)
        metrics.record_simulation_operation("create", "stale_finalization")
        return
    call_values: dict[str, object] = {
        "engine_call_id": engine_simulation_id,
        "updated_at": now,
    }
    if operation_status == "succeeded":
        call_values["status"] = "in_progress"
        call_values["started_at"] = now
    await session.execute(update(Call).where(Call.id == simulation.call_id).values(**call_values))
    try:
        await session.commit()
    except Exception:
        await session.rollback()
        await _force_simulation_uncertain(
            session, simulation_id=simulation_id, owner_token=owner_token,
            deadline_at=deadline_at, failure_code="final_commit_uncertain",
        )
    await session.refresh(simulation)


async def _mark_turn_terminal(
    session: AsyncSession,
    simulation: AgentSimulation,
    turn: AgentSimulationTurn,
    *,
    owner_token: str,
    deadline_at: datetime,
    operation_status: str,
    failure_code: str | None,
    response_text: str | None,
    engine_turn_id: str | None,
    finished_at: datetime | None = None,
) -> None:
    simulation_id, turn_id = simulation.id, turn.id
    saved_results = list(turn.tool_results or [])
    saved_manifest = [dict(entry) for entry in (turn.tool_manifest or [])]
    await _lock_simulation_row(session, simulation_id)
    database_now = await _database_now(session)
    now = finished_at or database_now
    clear_active = operation_status in {"succeeded", "failed"}
    result = await session.execute(
        update(AgentSimulationTurn)
        .where(
            AgentSimulationTurn.id == turn.id,
            AgentSimulationTurn.operation_status == "pending",
            AgentSimulationTurn.owner_token == owner_token,
            AgentSimulationTurn.deadline_at > _database_clock(session),
            AgentSimulationTurn.deadline_at == deadline_at,
        )
        .values(
            response_text=response_text,
            tool_results=turn.tool_results or [],
            tool_manifest=turn.tool_manifest,
            engine_turn_id=engine_turn_id,
            operation_status=operation_status,
            failure_code=failure_code,
            finished_at=now,
        )
        .execution_options(synchronize_session=False)
    )
    if _rowcount(result) != 1:
        await session.rollback()
        await session.refresh(simulation)
        await session.refresh(turn)
        metrics.record_simulation_operation("turn", "stale_finalization")
        return
    values: dict[str, object | None] = {
        "last_turn_at": now,
        "execution_state": "ready" if clear_active else "blocked",
    }
    if clear_active:
        values["active_turn_id"] = None
    parent = await session.execute(
        update(AgentSimulation)
        .where(
            AgentSimulation.id == simulation.id,
            AgentSimulation.active_turn_id == turn.id,
            AgentSimulation.operation_status == "succeeded",
            AgentSimulation.execution_state == "ready",
            AgentSimulation.voice_used.is_(False),
        )
        .values(**values)
        .execution_options(synchronize_session=False)
    )
    if _rowcount(parent) != 1:
        await session.rollback()
        await session.refresh(simulation)
        await session.refresh(turn)
        metrics.record_simulation_operation("turn", "stale_finalization")
        return
    try:
        await session.commit()
    except Exception:
        await session.rollback()
        await _force_turn_uncertain(
            session, simulation_id=simulation_id, turn_id=turn_id,
            owner_token=owner_token, deadline_at=deadline_at,
            tool_results=saved_results, tool_manifest=saved_manifest,
            failure_code="final_commit_uncertain",
        )
    await session.refresh(simulation)
    await session.refresh(turn)


async def _force_simulation_uncertain(
    session: AsyncSession,
    *,
    simulation_id: str,
    owner_token: str,
    deadline_at: datetime,
    failure_code: str,
) -> None:
    try:
        now = await _database_now(session)
        result = await session.execute(update(AgentSimulation).where(
            AgentSimulation.id == simulation_id,
            AgentSimulation.owner_token == owner_token,
            AgentSimulation.deadline_at == deadline_at,
            AgentSimulation.operation_status == "pending",
        ).values(
            operation_status="uncertain", failure_code=failure_code,
            execution_state="blocked", finished_at=now,
        ).execution_options(synchronize_session=False))
        if _rowcount(result) != 1:
            await session.rollback()
            return
        await session.commit()
    except Exception as exc:
        await session.rollback()
        raise _persistence_unavailable(simulation_id) from exc


async def _force_turn_uncertain(
    session: AsyncSession,
    *,
    simulation_id: str,
    turn_id: str,
    owner_token: str,
    deadline_at: datetime,
    tool_results: list[dict[str, Any]] | None,
    tool_manifest: list[dict[str, Any]] | None,
    failure_code: str,
) -> None:
    try:
        await _lock_simulation_row(session, simulation_id)
        now = await _database_now(session)
        values: dict[str, Any] = {
            "operation_status": "uncertain", "failure_code": failure_code, "finished_at": now,
        }
        if tool_results is not None:
            values["tool_results"] = tool_results
        if tool_manifest is not None:
            values["tool_manifest"] = tool_manifest
        result = await session.execute(update(AgentSimulationTurn).where(
            AgentSimulationTurn.id == turn_id,
            AgentSimulationTurn.owner_token == owner_token,
            AgentSimulationTurn.deadline_at == deadline_at,
            AgentSimulationTurn.operation_status == "pending",
        ).values(**values).execution_options(synchronize_session=False))
        parent = await session.execute(update(AgentSimulation).where(
            AgentSimulation.id == simulation_id,
            AgentSimulation.active_turn_id == turn_id,
        ).values(execution_state="blocked", last_turn_at=now).execution_options(
            synchronize_session=False,
        ))
        if _rowcount(result) != 1 or _rowcount(parent) != 1:
            await session.rollback()
            return
        await session.commit()
    except Exception as exc:
        await session.rollback()
        raise _persistence_unavailable(simulation_id, turn_id) from exc


def _persistence_unavailable(simulation_id: str, turn_id: str | None = None) -> HTTPException:
    identity = {"simulation_id": simulation_id}
    if turn_id is not None:
        identity["turn_id"] = turn_id
        identity["status_url"] = f"/api/v1/simulations/{simulation_id}/turns/{turn_id}"
    return HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail={
        "code": "simulation_finalization_uncertain",
        "message": "Operation persistence is unavailable; recover by identity without resubmitting",
        **identity,
    })


async def _expire_pending_simulation(session: AsyncSession, simulation: AgentSimulation) -> None:
    deadline = simulation.deadline_at
    if simulation.operation_status != "pending" or deadline is None:
        return
    now = await _database_now(session)
    if _as_utc(deadline) > now:
        return
    result = await session.execute(
        update(AgentSimulation)
        .where(
            AgentSimulation.id == simulation.id,
            AgentSimulation.operation_status == "pending",
            AgentSimulation.owner_token == simulation.owner_token,
            AgentSimulation.deadline_at == deadline,
            AgentSimulation.deadline_at <= _database_clock(session),
        )
        .values(
            operation_status="uncertain",
            failure_code="uncertain_expired",
            execution_state="blocked",
            finished_at=now,
        )
        .execution_options(synchronize_session=False)
    )
    await session.commit()
    await session.refresh(simulation)
    if _rowcount(result) == 1:
        metrics.record_simulation_operation("create", "uncertain")


async def _expire_pending_turn(
    session: AsyncSession,
    simulation: AgentSimulation,
    turn: AgentSimulationTurn,
) -> None:
    deadline = turn.deadline_at
    if turn.operation_status != "pending" or deadline is None:
        return
    now = await _database_now(session)
    if _as_utc(deadline) > now:
        return
    # GET recovery and POST replay must acquire the same parent-first order.
    # Do not refresh the turn: its original owner/deadline remain the CAS fence.
    await _lock_simulation_row(session, simulation.id)
    result = await session.execute(
        update(AgentSimulationTurn)
        .where(
            AgentSimulationTurn.id == turn.id,
            AgentSimulationTurn.operation_status == "pending",
            AgentSimulationTurn.owner_token == turn.owner_token,
            AgentSimulationTurn.deadline_at == deadline,
            AgentSimulationTurn.deadline_at <= _database_clock(session),
        )
        .values(
            operation_status="uncertain",
            failure_code="uncertain_expired",
            finished_at=now,
        )
        .execution_options(synchronize_session=False)
    )
    if _rowcount(result) == 1:
        parent = await session.execute(update(AgentSimulation).where(
            AgentSimulation.id == simulation.id,
            AgentSimulation.active_turn_id == turn.id,
        ).values(execution_state="blocked").execution_options(synchronize_session=False))
        if _rowcount(parent) == 1:
            await session.commit()
            metrics.record_simulation_operation("turn", "uncertain")
        else:
            await session.rollback()
    else:
        await session.rollback()
    await session.refresh(simulation)
    await session.refresh(turn)


async def _expire_active_turn(session: AsyncSession, simulation: AgentSimulation) -> None:
    if simulation.active_turn_id:
        turn = await session.get(AgentSimulationTurn, simulation.active_turn_id)
        if turn is not None and turn.simulation_id == simulation.id:
            await _expire_pending_turn(session, simulation, turn)


def _key_hash(*, tenant_id: str, principal_id: str, operation: str, client_key: str) -> str:
    return _sha256(
        {
            "tenant_id": tenant_id,
            "principal_id": principal_id,
            "operation": operation,
            "client_key": client_key,
        }
    )


def _create_request_hash_for_simulation(
    simulation: AgentSimulation,
    request: SimulationCreateRequest,
) -> str:
    return _create_request_hash(
        establishment_id=simulation.establishment_id,
        user_id=simulation.created_by_user_id or "",
        agent_id=simulation.agent_id,
        version_id=simulation.agent_version_id,
        request=request,
    )


def _create_request_hash(
    *,
    establishment_id: str,
    user_id: str,
    agent_id: str,
    version_id: str,
    request: SimulationCreateRequest,
) -> str:
    return _sha256(
        {
            "operation": "create",
            "tenant_id": establishment_id,
            "principal_id": user_id,
            "agent_id": agent_id,
            "agent_version_id": version_id,
            "provider_mode": request.provider_mode,
            "allow_live_provider": request.allow_live_provider,
            "metadata": request.metadata or {},
        }
    )


def _turn_request_hash_for_simulation(
    simulation: AgentSimulation,
    request: SimulationTurnRequest,
    *,
    principal_id: str | None = None,
) -> str:
    return _sha256(
        {
            "operation": "turn",
            "tenant_id": simulation.establishment_id,
            "principal_id": principal_id or simulation.created_by_user_id or "",
            "simulation_id": simulation.id,
            "agent_id": simulation.agent_id,
            "agent_version_id": simulation.agent_version_id,
            "message": request.message,
            "tool_invocations": [
                {
                    "tool_name": invocation.tool_name,
                    "arguments": invocation.arguments,
                    "invocation_id": invocation.invocation_id,
                    "schema_hash": invocation.schema_hash,
                }
                for invocation in request.tool_invocations
            ],
        }
    )


def _sha256(payload: Mapping[str, Any]) -> str:
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _tool_manifest(request: SimulationTurnRequest, call_id: str) -> list[dict[str, Any]]:
    return [
        {
            "ordinal": index,
            "source": "tool_diagnostic",
            "tool_name": invocation.tool_name,
            "invocation_id": invocation.invocation_id,
            "input_hash": _sha256({
                "tool_name": invocation.tool_name, "arguments": invocation.arguments,
                "schema_hash": invocation.schema_hash,
            }),
            "audit_id": None,
            "audit_key": f"{call_id}:tool:{invocation.tool_name}:{invocation.invocation_id}",
        }
        for index, invocation in enumerate(request.tool_invocations)
    ]


def _attach_manifest_audit(
    manifest: list[dict[str, Any]], ordinal: int, audit_id: str,
) -> list[dict[str, Any]]:
    return [
        {**entry, "audit_id": audit_id} if entry["ordinal"] == ordinal else dict(entry)
        for entry in manifest
    ]


def _simulation_response(simulation: AgentSimulation) -> SimulationResponse:
    receipt = (simulation.metadata_json or {}).get("engine_receipt") or {}
    return SimulationResponse(
        simulation_id=simulation.id,
        establishment_id=simulation.establishment_id,
        agent_id=simulation.agent_id,
        agent_version_id=simulation.agent_version_id,
        call_id=simulation.call_id,
        engine_simulation_id=simulation.engine_simulation_id,
        provider_mode=simulation.provider_mode,
        status=simulation.status,
        created_at=simulation.created_at,
        operation_status=_operation_status(simulation.operation_status),
        execution_state=_execution_state(simulation.execution_state),
        can_submit=simulation.operation_status == "succeeded"
        and simulation.execution_state == "ready"
        and not simulation.active_turn_id
        and not simulation.voice_used,
        status_url=f"/api/v1/agents/{simulation.agent_id}/simulations/{simulation.id}",
        history_url=f"/api/v1/agents/{simulation.agent_id}/simulations/{simulation.id}/turns",
        pinned_version=simulation.agent_version_id,
        error_code=simulation.failure_code,
        reserved_at=simulation.created_at,
        deadline_at=simulation.deadline_at,
        finished_at=simulation.finished_at,
        runtime_mode=receipt.get("runtime_mode"),
        effective_config=receipt.get("effective_config"),
    )


async def _turn_response(
    session: AsyncSession, simulation: AgentSimulation, turn: AgentSimulationTurn,
) -> SimulationTurnResponse:
    tool_results = [_coerce_tool_result(item) for item in (turn.tool_results or []) if isinstance(item, dict)]
    manifest = turn.tool_manifest or []
    if manifest:
        # Reconstruct from the canonical, call-scoped gateway key, never from a
        # caller-controlled audit id and never by invoking the gateway on GET.
        keys = {
            f"{simulation.call_id}:tool:{entry.get('tool_name')}:{entry.get('invocation_id')}"
            for entry in manifest
        }
        logs = (await session.scalars(select(CallToolLog).where(
            CallToolLog.call_id == simulation.call_id,
            CallToolLog.idempotency_key.in_(keys),
        ))).all()
        by_key = {log.idempotency_key: log for log in logs}
        by_audit = {result.audit_id: result for result in tool_results if result.audit_id}
        recovered = []
        for entry in manifest:
            key = f"{simulation.call_id}:tool:{entry.get('tool_name')}:{entry.get('invocation_id')}"
            audit = by_key.get(key)
            if audit is not None:
                uncertain = audit.outcome == "reserved" or audit.error == "tool_execution_uncertain"
                recovered.append(SimulationToolResult(
                    tool_name=audit.tool_name,
                    outcome="failure" if uncertain else audit.outcome,
                    result={"uncertain": True} if uncertain else cast(
                        dict[str, object] | None, _redact_tool_payload(audit.result),
                    ),
                    error="tool_execution_uncertain" if uncertain else audit.error,
                    audit_id=audit.id,
                    tool_call_id=entry.get("tool_call_id"),
                ))
            elif entry.get("audit_id") in by_audit:
                recovered.append(by_audit[entry["audit_id"]])
        # Legacy rows without manifests keep their historical projection.
        tool_results = recovered
    return SimulationTurnResponse(
        turn_id=turn.id,
        simulation_id=simulation.id,
        input_text=turn.input_text,
        engine_turn_id=turn.engine_turn_id,
        response_text=turn.response_text if turn.operation_status in {"succeeded", "uncertain"} else None,
        tool_results=tool_results,
        execution_mode="tool_diagnostic" if any(
            entry.get("source") != "model" for entry in manifest
        ) else "conversation",
        trace_id=turn.trace_id,
        created_at=turn.created_at,
        operation_status=_operation_status(turn.operation_status),
        execution_state=_execution_state(simulation.execution_state),
        can_submit=simulation.operation_status == "succeeded"
        and simulation.execution_state == "ready"
        and simulation.active_turn_id is None
        and not simulation.voice_used,
        status_url=f"/api/v1/simulations/{simulation.id}/turns/{turn.id}",
        history_url=f"/api/v1/agents/{simulation.agent_id}/simulations/{simulation.id}/turns",
        pinned_version=simulation.agent_version_id,
        sequence=turn.sequence,
        redacted_tool_outcomes=tool_results,
        error_code=turn.failure_code,
        reserved_at=turn.created_at,
        deadline_at=turn.deadline_at,
        finished_at=turn.finished_at,
    )


def _coerce_tool_result(item: dict[str, Any]) -> SimulationToolResult:
    if "tool_name" in item and "outcome" in item and "audit_id" in item:
        normalized = dict(item)
        normalized["result"] = cast(
            dict[str, object] | None,
            _redact_tool_payload(normalized.get("result")),
        )
        return SimulationToolResult(**normalized)
    return SimulationToolResult(
        tool_name=str(item.get("tool_name") or item.get("tool") or "legacy_tool"),
        outcome=str(item.get("outcome") or ("success" if item.get("success") is True else "legacy")),
        result=cast(
            dict[str, object],
            _redact_tool_payload(
                {key: value for key, value in item.items() if key not in {"tool_name", "tool", "outcome"}}
            ),
        ),
        error=str(item["error"]) if item.get("error") is not None else None,
        audit_id=str(item["audit_id"]) if item.get("audit_id") is not None else None,
    )


def _redact_tool_payload(value: object) -> object:
    if value is None:
        return None
    if isinstance(value, list):
        return [_redact_tool_payload(item) for item in value]
    if not isinstance(value, dict):
        return value
    redacted: dict[str, object] = {}
    for key, item in value.items():
        if key.lower() in REDACTED_TOOL_KEYS:
            redacted[key] = "[redacted]"
        else:
            redacted[key] = _redact_tool_payload(item)
    return redacted


def _rowcount(result: object) -> int:
    return int(getattr(result, "rowcount", 0) or 0)


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _operation_status(value: str) -> Literal["pending", "succeeded", "failed", "uncertain"]:
    if value in {"pending", "succeeded", "failed", "uncertain"}:
        return cast(Literal["pending", "succeeded", "failed", "uncertain"], value)
    return "uncertain"


def _execution_state(value: str) -> Literal["ready", "blocked", "unavailable", "legacy"]:
    if value in {"ready", "blocked", "unavailable", "legacy"}:
        return cast(Literal["ready", "blocked", "unavailable", "legacy"], value)
    return "legacy"


def _status_for_operation(operation_status: str, *, replay: bool) -> int:
    if operation_status == "pending":
        return status.HTTP_202_ACCEPTED
    return status.HTTP_200_OK if replay else status.HTTP_201_CREATED


def _hash_conflict(message: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail={"code": "simulation_replay_hash_conflict", "message": message},
    )


def _simulation_blocked(code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status.HTTP_409_CONFLICT, detail={"code": code, "message": message})


def _enforce_existing_simulation_new_effects(simulation: AgentSimulation) -> None:
    if simulation.status in {"closing", "closed"}:
        raise _simulation_blocked("simulation_closed", "Simulation has been closed")
    if simulation.provider_mode != "live":
        return
    if not bool(getattr(settings, "agent_simulation_live_provider_enabled", False)):
        raise _simulation_blocked("live_provider_disabled", "Live simulation provider is disabled")


def _decode_cursor(cursor: str) -> tuple[str, int, str]:
    try:
        simulation_id, sequence, turn_id = cursor.split(":", 2)
        return simulation_id, int(sequence), turn_id
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"code": "invalid_cursor", "message": "Invalid simulation history cursor"},
        ) from exc

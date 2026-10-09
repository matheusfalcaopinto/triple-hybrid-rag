"""Agent simulation routes."""

import asyncio
import json
from typing import Annotated
from uuid import UUID, uuid4, uuid5

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Path,
    Query,
    Response,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from control_plane.auth.deps import get_current_user
from control_plane.config import settings
from control_plane.db.models.agent import Agent, AgentVersion
from control_plane.db.models.simulation import AgentSimulation
from control_plane.db.models.user import User
from control_plane.db.session import get_session
from control_plane.events.tickets import SimulationVoiceTicket, simulation_voice_tickets
from control_plane.schemas.simulation import (
    SimulationCreateRequest,
    SimulationResponse,
    SimulationTurnHistoryResponse,
    SimulationTurnRequest,
    SimulationTurnResponse,
    SimulationVoiceTicketResponse,
)
from control_plane.services.call_engine import (
    CallEngineError,
    StartSimulationVoiceCommand,
    get_call_engine_client,
)
from control_plane.services.engine_signaling import (
    EngineSignalingConnection,
    engine_signaling_ws_url,
)
from control_plane.services.simulation_service import (
    SimulationVoiceScope,
    claim_voice_use,
    close_simulation,
    close_simulation_from_engine,
    create_simulation,
    create_text_turn,
    get_simulation_detail,
    get_turn_by_request_key,
    get_turn_detail,
    list_turn_history,
    load_simulation_voice_scope,
)
from control_plane.services.simulation_service import (
    get_simulation_by_request_key as service_get_simulation_by_request_key,
)
from control_plane.services.tool_gateway import tool_gateway
from control_plane.services.turn_credentials import build_turn_credentials

router = APIRouter()

SIMULATION_NAMESPACE = UUID("e3c9a42f-3c9d-46de-92d3-5e923bd0d608")
SIMULATION_VOICE_CHECK_INTERVAL_SECONDS = 1.0
SIMULATION_VOICE_CHECK_TIMEOUT_SECONDS = 5.0


@router.post(
    "/agents/{agent_id}/simulations",
    response_model=SimulationResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_agent_simulation(
    agent_id: Annotated[str, Path()],
    request: SimulationCreateRequest,
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
    response: Response = None,  # type: ignore[assignment]
) -> SimulationResponse:
    """Create a fake/default agent simulation pinned to the active published version."""
    result = await create_simulation(
        session,
        agent_id=agent_id,
        request=request,
        user=user,
        engine_client=get_call_engine_client(),
        enforce_provider_mode=_enforce_provider_mode,
    )
    if response is not None:
        response.status_code = result.status_code
    return result.response


@router.get(
    "/agents/{agent_id}/simulation-requests/{client_request_key}",
    response_model=SimulationResponse,
)
async def get_simulation_by_request_key(
    agent_id: Annotated[str, Path()],
    client_request_key: Annotated[str, Path()],
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
) -> SimulationResponse:
    """Read one simulation by browser replay key without redispatching."""
    return await service_get_simulation_by_request_key(
        session,
        agent_id=agent_id,
        client_request_key=client_request_key,
        user=user,
    )


@router.get("/agents/{agent_id}/simulations/{simulation_id}", response_model=SimulationResponse)
async def get_simulation(
    agent_id: Annotated[str, Path()],
    simulation_id: Annotated[str, Path()],
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
) -> SimulationResponse:
    """Read current simulation state."""
    return await get_simulation_detail(session, agent_id=agent_id, simulation_id=simulation_id, user=user)


@router.post("/simulations/{simulation_id}/turns", response_model=SimulationTurnResponse)
async def create_simulation_turn(
    simulation_id: Annotated[str, Path()],
    request: SimulationTurnRequest,
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
    response: Response = None,  # type: ignore[assignment]
) -> SimulationTurnResponse:
    """Submit one text turn using the pinned prompt and tool gateway semantics."""
    result = await create_text_turn(
        session,
        simulation_id=simulation_id,
        request=request,
        user=user,
        engine_client=get_call_engine_client(),
        gateway=tool_gateway,
    )
    if response is not None:
        response.status_code = result.status_code
    return result.response


@router.delete("/agents/{agent_id}/simulations/{simulation_id}", status_code=204)
async def close_agent_simulation(
    agent_id: Annotated[str, Path()],
    simulation_id: Annotated[str, Path()],
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
) -> Response:
    """Release simulation resources while preserving authorized history."""
    await close_simulation(
        session, agent_id=agent_id, simulation_id=simulation_id,
        user=user, engine_client=get_call_engine_client(),
    )
    return Response(status_code=204)


@router.get(
    "/simulations/{simulation_id}/turn-requests/{client_turn_key}",
    response_model=SimulationTurnResponse,
)
async def get_simulation_turn_by_request_key(
    simulation_id: Annotated[str, Path()],
    client_turn_key: Annotated[str, Path()],
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
) -> SimulationTurnResponse:
    """Read one turn by browser replay key without redispatching."""
    return await get_turn_by_request_key(
        session,
        simulation_id=simulation_id,
        client_turn_key=client_turn_key,
        user=user,
    )


@router.get("/simulations/{simulation_id}/turns/{turn_id}", response_model=SimulationTurnResponse)
async def get_simulation_turn(
    simulation_id: Annotated[str, Path()],
    turn_id: Annotated[str, Path()],
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
) -> SimulationTurnResponse:
    """Read one turn by durable server id."""
    return await get_turn_detail(
        session,
        simulation_id=simulation_id,
        turn_id=turn_id,
        user=user,
    )


@router.get(
    "/agents/{agent_id}/simulations/{simulation_id}/turns",
    response_model=SimulationTurnHistoryResponse,
)
async def get_simulation_turns(
    agent_id: Annotated[str, Path()],
    simulation_id: Annotated[str, Path()],
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    cursor: Annotated[str | None, Query()] = None,
) -> SimulationTurnHistoryResponse:
    """Return ordered turn history for a simulation."""
    return await list_turn_history(
        session,
        agent_id=agent_id,
        simulation_id=simulation_id,
        limit=limit,
        cursor=cursor,
        user=user,
    )


@router.post(
    "/simulations/{simulation_id}/voice-ticket", response_model=SimulationVoiceTicketResponse
)
async def create_simulation_voice_ticket(
    simulation_id: Annotated[str, Path()],
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
) -> SimulationVoiceTicketResponse:
    """Issue a one-time browser voice signaling ticket for a simulation."""
    simulation = await _load_simulation(session, simulation_id)
    await claim_voice_use(session, simulation=simulation, user=user)
    engine_simulation_id = simulation.engine_simulation_id
    if engine_simulation_id is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "simulation_not_ready", "message": "Simulation has no engine session"},
        )

    trace_id = f"trace_{uuid5(SIMULATION_NAMESPACE, f'voice:{simulation.id}:{uuid4().hex}').hex}"
    try:
        voice = await get_call_engine_client().start_simulation_voice(
            StartSimulationVoiceCommand(
                simulation_id=simulation.id,
                engine_simulation_id=engine_simulation_id,
                tenant_id=simulation.establishment_id,
                call_id=simulation.call_id,
                trace_id=trace_id,
                provider_mode=simulation.provider_mode,
            ),
            idempotency_key=str(uuid5(SIMULATION_NAMESPACE, f"voice:{simulation.id}:{trace_id}")),
        )
    except CallEngineError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "simulation_voice_failed", "message": str(exc)},
        ) from exc

    issued = simulation_voice_tickets.issue(
        establishment_id=simulation.establishment_id,
        simulation_id=simulation.id,
        user_id=user.id,
        media_session_id=voice.media_session_id,
    )
    simulation.voice_media_session_id = voice.media_session_id
    simulation.voice_signaling_url = voice.signaling_url
    await session.commit()
    return SimulationVoiceTicketResponse(
        simulation_id=simulation.id,
        ticket=issued.ticket,
        expires_at=issued.expires_at,
        signaling_url=f"/api/v1/simulations/{simulation.id}/voice/signaling",
        turn=voice.turn
        or build_turn_credentials(
            scope="simulation",
            subject_id=voice.media_session_id,
        ),
        media_session_id=voice.media_session_id,
    )


@router.websocket("/simulations/{simulation_id}/voice/signaling")
async def simulation_voice_signaling(
    websocket: WebSocket,
    simulation_id: str,
    session: Annotated[AsyncSession, Depends(get_session)],
    ticket: Annotated[str, Query()],
) -> None:
    """Validate a one-time voice ticket and proxy browser voice signaling to OpenCall."""
    await websocket.accept()
    try:
        establishment_id = await _load_simulation_voice_establishment(session, simulation_id)
    except Exception:
        await websocket.close(code=1011, reason="simulation voice authorization unavailable")
        return
    if establishment_id is None:
        await websocket.close(code=4404, reason="simulation not found")
        return
    sessions = async_sessionmaker(session.bind, expire_on_commit=False)
    try:
        voice_ticket = simulation_voice_tickets.consume(
            ticket=ticket,
            establishment_id=establishment_id,
            simulation_id=simulation_id,
        )
    except PermissionError:
        await websocket.close(code=4403, reason="simulation voice ticket scope mismatch")
        return
    except KeyError:
        await websocket.close(code=4401, reason="simulation voice ticket invalid or expired")
        return

    try:
        scope = await _load_current_simulation_voice_scope(sessions, voice_ticket)
        if scope is None:
            raise _SimulationVoiceRevokedError

        async def check_access() -> None:
            if await _load_current_simulation_voice_scope(sessions, voice_ticket) != scope:
                raise _SimulationVoiceRevokedError

        accepted_payload = {
            "type": "simulation.voice.accepted",
            "simulation_id": scope.simulation_id,
            "engine_simulation_id": scope.engine_simulation_id,
            "media_session_id": scope.media_session_id,
        }
        engine_ws_url = _simulation_voice_engine_ws_url(scope)
        if settings.call_engine_mode != "http":
            await websocket.send_json(accepted_payload)
            await _local_simulation_voice_contract(
                websocket,
                AgentSimulation(id=scope.simulation_id, establishment_id=scope.establishment_id),
                scope.media_session_id,
            )
            return
        if engine_ws_url is None:
            await websocket.send_json({
                "type": "error", "error": "simulation_voice_unavailable",
                "media_available": False, "simulation_id": scope.simulation_id,
            })
            await websocket.close(code=1011, reason="simulation voice unavailable")
            return

        headers = {
            "Authorization": f"Bearer {settings.call_engine_service_bearer_token}",
            "X-Simulation-Id": scope.simulation_id,
            "X-Engine-Simulation-Id": scope.engine_simulation_id,
            "X-Media-Session-Id": scope.media_session_id,
            "X-Tenant-Id": scope.establishment_id,
        }
        async with EngineSignalingConnection(
            engine_ws_url,
            additional_headers=headers,
            open_timeout=settings.call_engine_connect_timeout_seconds,
            close_timeout=settings.call_engine_connect_timeout_seconds,
        ) as engine_ws:
            await check_access()
            await websocket.send_json(accepted_payload)
            terminal_message: str | None = None

            async def browser_to_engine() -> None:
                while True:
                    message = await websocket.receive()
                    if message.get("type") == "websocket.disconnect":
                        await engine_ws.close()
                        return
                    await check_access()
                    if "text" in message:
                        await engine_ws.send(message["text"])
                    elif "bytes" in message:
                        await engine_ws.send(message["bytes"])

            async def engine_to_browser() -> None:
                nonlocal terminal_message
                engine_scope_confirmed = False
                async for message in engine_ws:
                    if isinstance(message, bytes):
                        await check_access()
                        await websocket.send_bytes(message)
                    else:
                        try:
                            event = json.loads(message)
                        except (ValueError, TypeError):
                            event = None
                        if isinstance(event, dict):
                            if event.get("type") == "ready":
                                engine_scope_confirmed = (
                                    event.get("engine_simulation_id") == scope.engine_simulation_id
                                    and event.get("media_session_id") == scope.media_session_id
                                )
                                if not engine_scope_confirmed:
                                    raise _SimulationVoiceRevokedError
                            terminal = event.get("state") == "ended" and (
                                event.get("type") == "ended" or (
                                    event.get("type") == "ack" and event.get("ack") == "hangup"
                                )
                            )
                            if terminal:
                                if not engine_scope_confirmed or any(
                                    key in event and event[key] != expected
                                    for key, expected in (
                                        ("simulation_id", scope.simulation_id),
                                        ("engine_simulation_id", scope.engine_simulation_id),
                                        ("media_session_id", scope.media_session_id),
                                        ("tenant_id", scope.establishment_id),
                                        ("establishment_id", scope.establishment_id),
                                    )
                                ):
                                    raise _SimulationVoiceRevokedError
                                terminal_message = message
                                return
                        await check_access()
                        await websocket.send_text(message)

            async def watch_access() -> None:
                while True:
                    await asyncio.sleep(SIMULATION_VOICE_CHECK_INTERVAL_SECONDS)
                    await check_access()

            tasks = {
                asyncio.create_task(browser_to_engine()),
                asyncio.create_task(engine_to_browser()),
                asyncio.create_task(watch_access()),
            }
            try:
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    task.result()
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                if terminal_message is not None:
                    # Once received, browser disconnect or request cancellation must
                    # not cancel the durable closing/drain obligation.
                    cleanup = asyncio.create_task(_close_terminal_voice(
                        sessions, scope, websocket, terminal_message,
                    ))
                    try:
                        await asyncio.shield(cleanup)
                    except asyncio.CancelledError:
                        await cleanup
                        raise
    except _SimulationVoiceRevokedError:
        await websocket.close(code=4403, reason="simulation voice access revoked")
        return
    except WebSocketDisconnect:
        return
    except Exception:
        await websocket.close(code=1011, reason="simulation voice signaling proxy failed")
        return


async def _close_terminal_voice(
    sessions: async_sessionmaker[AsyncSession], scope: SimulationVoiceScope,
    websocket: WebSocket, terminal_message: str,
) -> None:
    cleanup_failed = False
    async with sessions() as closing_session:
        try:
            matched = await close_simulation_from_engine(
                closing_session, scope=scope, engine_client=get_call_engine_client(),
            )
        except HTTPException as exc:
            if exc.status_code != status.HTTP_503_SERVICE_UNAVAILABLE:
                raise
            cleanup_failed = True
            matched = True  # closing is durable; only engine release remains unacknowledged.
    if not matched:
        raise _SimulationVoiceRevokedError
    if cleanup_failed:
        await websocket.send_json({
            "type": "error", "error": "simulation_cleanup_unavailable", "state": "closing",
            "simulation_id": scope.simulation_id,
        })
    await websocket.send_text(terminal_message)
    await websocket.close(
        code=1011 if cleanup_failed else 1000,
        reason="simulation cleanup unavailable" if cleanup_failed else "",
    )


async def _local_simulation_voice_contract(
    websocket: WebSocket,
    simulation: AgentSimulation,
    media_session_id: str | None,
) -> None:
    """Fail closed when fake mode has no native WebRTC media engine."""
    await websocket.send_json(
        {
            "type": "ready",
            "state": "unavailable",
            "media_available": False,
            "error": "simulation_voice_requires_http_engine",
            "simulation_id": simulation.id,
            "media_session_id": media_session_id,
        }
    )
    try:
        while True:
            message = await websocket.receive_json()
            if message.get("type") == "hangup":
                await websocket.send_json(
                    {
                        "type": "ack",
                        "ack": "hangup",
                        "state": "ended",
                    }
                )
                await websocket.close(code=1000)
                return
            await websocket.send_json(
                {
                    "type": "error",
                    "error": "simulation_voice_requires_http_engine",
                    "simulation_id": simulation.id,
                    "media_session_id": media_session_id,
                }
            )
    except WebSocketDisconnect:
        return


async def _load_simulation_voice_establishment(
    session: AsyncSession,
    simulation_id: str,
) -> str | None:
    async with asyncio.timeout(SIMULATION_VOICE_CHECK_TIMEOUT_SECONDS):
        establishment_id: str | None = await session.scalar(
            select(AgentSimulation.establishment_id).where(AgentSimulation.id == simulation_id)
        )
        await session.rollback()
        return establishment_id


async def _load_current_simulation_voice_scope(
    sessions: async_sessionmaker[AsyncSession],
    voice_ticket: SimulationVoiceTicket,
) -> SimulationVoiceScope | None:
    async with asyncio.timeout(SIMULATION_VOICE_CHECK_TIMEOUT_SECONDS):
        async with sessions() as fresh_session:
            return await load_simulation_voice_scope(fresh_session, voice_ticket)


class _SimulationVoiceRevokedError(Exception):
    """The consumed simulation voice ticket no longer owns current signaling scope."""


def _simulation_voice_engine_ws_url(
    simulation: AgentSimulation | SimulationVoiceScope,
) -> str | None:
    signaling_url = simulation.voice_signaling_url
    if not signaling_url and simulation.engine_simulation_id:
        signaling_url = f"/v1/simulations/{simulation.engine_simulation_id}/voice/signaling"
    if not signaling_url:
        return None

    return engine_signaling_ws_url(signaling_url, settings.call_engine_base_url)


async def _resolve_agent_and_active_version(
    session: AsyncSession,
    user: User,
    agent_id: str,
) -> tuple[Agent, AgentVersion]:
    agent = await _load_agent_for_simulation(session, user, agent_id)
    return agent, await _resolve_active_version(session, agent)


async def _load_agent_for_simulation(
    session: AsyncSession,
    user: User,
    agent_id: str,
) -> Agent:
    agent = await session.scalar(select(Agent).where(Agent.id == agent_id))
    if agent is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Agent not found")
    _require_operator_access(user, agent.establishment_id)
    return agent


async def _resolve_active_version(session: AsyncSession, agent: Agent) -> AgentVersion:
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
            detail={
                "code": "agent_version_not_published",
                "message": "Active version is not published",
            },
        )
    return version


async def _load_simulation(session: AsyncSession, simulation_id: str) -> AgentSimulation:
    simulation = await session.scalar(
        select(AgentSimulation).where(AgentSimulation.id == simulation_id)
    )
    if simulation is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Simulation not found")
    return simulation


def _require_operator_access(user: User, establishment_id: str) -> None:
    if user.is_superuser:
        return
    membership = next(
        (m for m in user.memberships if str(m.establishment_id) == str(establishment_id)),
        None,
    )
    if not membership or membership.role not in {"admin", "operator"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="Operator access required"
        )


def _enforce_provider_mode(request: SimulationCreateRequest) -> None:
    if request.provider_mode != "live":
        return
    if not request.allow_live_provider:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "live_provider_requires_explicit_guard",
                "message": "Live simulation must be explicit",
            },
        )
    if not bool(getattr(settings, "agent_simulation_live_provider_enabled", False)):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "live_provider_disabled",
                "message": "Live simulation provider is disabled",
            },
        )

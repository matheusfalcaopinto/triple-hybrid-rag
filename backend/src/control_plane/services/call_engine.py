"""Call engine command adapters.

The control-plane owns product identity and authorization. The call engine owns
provider/media operations. This module keeps that boundary explicit while tests
can exercise the same command shape through a deterministic fake.
"""

import asyncio
import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol, cast
from urllib.parse import quote
from uuid import UUID, uuid5

import httpx

from control_plane.config import settings
from control_plane.observability.metrics import metrics
from control_plane.services.turn_credentials import build_turn_credentials

CALL_ENGINE_NAMESPACE = UUID("9a91d8e3-d8c6-4824-94bc-72f721a2d8f9")
SIMULATION_ROUND_RECOVERY_SECONDS = 60.0


@dataclass(frozen=True)
class StartOutboundCallCommand:
    """Versioned command sent from product to call engine."""

    product_call_id: str
    tenant_id: str
    agent_id: str
    to_number: str
    from_number: str | None
    trace_id: str
    agent_version_id: str | None = None
    objective: str | None = None
    context: str | None = None
    greeting_text: str | None = None
    language: str | None = None
    metadata: dict[str, Any] | None = None
    service_timezone: str | None = None

    def to_payload(self) -> dict[str, Any]:
        """Serialize according to call-engine contract v1."""
        return {
            "schema_version": 1,
            "product_call_id": self.product_call_id,
            "tenant_id": self.tenant_id,
            "agent_id": self.agent_id,
            "agent_version_id": self.agent_version_id,
            "to_number": self.to_number,
            "from_number": self.from_number,
            "trace_id": self.trace_id,
            "objective": self.objective,
            "context": self.context,
            "greeting_text": self.greeting_text,
            "language": self.language,
            "service_timezone": self.service_timezone,
            "metadata": self.metadata or {},
        }


@dataclass(frozen=True)
class StartWarmHandoffCommand:
    """Versioned command requesting an engine-owned browser media bridge."""

    product_call_id: str
    engine_call_id: str
    handoff_id: str
    tenant_id: str
    operator_user_id: str
    trace_id: str
    intro_text: str
    fallback_mode: str
    handoff_e164: str | None = None
    metadata: dict[str, Any] | None = None

    def to_payload(self) -> dict[str, Any]:
        """Serialize according to the additive call-engine handoff contract."""
        return {
            "schema_version": 2,
            "product_call_id": self.product_call_id,
            "engine_call_id": self.engine_call_id,
            "handoff_id": self.handoff_id,
            "tenant_id": self.tenant_id,
            "operator_user_id": self.operator_user_id,
            "trace_id": self.trace_id,
            "intro_text": self.intro_text,
            "fallback_mode": self.fallback_mode,
            "handoff_e164": self.handoff_e164,
            "metadata": self.metadata or {},
        }


@dataclass(frozen=True)
class StartAgentSimulationCommand:
    """Create a fake/browser simulation session in the call engine."""

    simulation_id: str
    tenant_id: str
    agent_id: str
    agent_version_id: str
    call_id: str
    trace_id: str
    prompt: str
    model_config: dict[str, Any]
    tools_config: dict[str, Any]
    provider_mode: str = "fake"
    metadata: dict[str, Any] | None = None
    service_timezone: str | None = None

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "simulation_id": self.simulation_id,
            "tenant_id": self.tenant_id,
            "agent_id": self.agent_id,
            "agent_version_id": self.agent_version_id,
            "call_id": self.call_id,
            "trace_id": self.trace_id,
            "prompt": self.prompt,
            "model_config": self.model_config,
            "tools_config": self.tools_config,
            "provider_mode": self.provider_mode,
            "service_timezone": self.service_timezone,
            "metadata": self.metadata or {},
        }


@dataclass(frozen=True)
class SimulateTextTurnCommand:
    """Run one text turn through the simulation engine."""

    simulation_id: str
    engine_simulation_id: str
    call_id: str
    tenant_id: str
    message: str
    trace_id: str
    tool_results: list[dict[str, Any]]
    client_turn_id: str | None = None
    round_index: int = 0
    tool_execution_policy: str = "all"
    recovery_deadline_at: datetime | None = None

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "simulation_id": self.simulation_id,
            "engine_simulation_id": self.engine_simulation_id,
            "call_id": self.call_id,
            "tenant_id": self.tenant_id,
            "message": self.message,
            "trace_id": self.trace_id,
            "tool_results": self.tool_results,
            **({"client_turn_id": self.client_turn_id, "round_index": self.round_index,
                "tool_execution_policy": self.tool_execution_policy} if self.client_turn_id else {}),
        }


@dataclass(frozen=True)
class StartSimulationVoiceCommand:
    """Create a browser voice media session for a simulation."""

    simulation_id: str
    engine_simulation_id: str
    tenant_id: str
    call_id: str
    trace_id: str
    provider_mode: str = "fake"

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "simulation_id": self.simulation_id,
            "engine_simulation_id": self.engine_simulation_id,
            "tenant_id": self.tenant_id,
            "call_id": self.call_id,
            "trace_id": self.trace_id,
            "provider_mode": self.provider_mode,
        }


@dataclass(frozen=True)
class CallCommandResult:
    """Normalized command response from call engine."""

    product_call_id: str
    engine_call_id: str
    provider: str
    provider_call_sid: str | None
    direction: str
    status: str
    trace_id: str
    created_at: datetime
    accepted_pending: bool = False


@dataclass(frozen=True)
class WarmHandoffResult:
    """Normalized warm handoff acceptance from the call engine."""

    handoff_id: str
    engine_handoff_id: str
    media_session_id: str
    signaling_url: str
    status: str
    trace_id: str
    expires_at: datetime


@dataclass(frozen=True)
class AgentSimulationResult:
    """Normalized simulation session from the engine."""

    simulation_id: str
    engine_simulation_id: str
    status: str
    trace_id: str
    created_at: datetime
    runtime_mode: str | None = None
    effective_config: dict[str, Any] | None = None


@dataclass(frozen=True)
class SimulationToolCall:
    """Tool request emitted by the engine's model, never a browser instruction."""

    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class SimulationTurnResult:
    """Normalized simulation text turn from the engine."""

    simulation_id: str
    engine_turn_id: str
    response_text: str
    trace_id: str
    created_at: datetime
    tool_calls: tuple[SimulationToolCall, ...] = ()
    finish_reason: str = "stop"
    llm_suppressed: bool = False


@dataclass(frozen=True)
class SimulationVoiceResult:
    """Normalized browser voice simulation media session."""

    simulation_id: str
    media_session_id: str
    signaling_url: str
    trace_id: str
    expires_at: datetime
    turn: dict[str, Any] | None = None


@dataclass(frozen=True)
class RecordingContent:
    """Bounded recording artifact downloaded from the call engine."""

    content: bytes
    content_type: str
    content_length: int


@dataclass(frozen=True)
class HandoffCallCommand:
    """Command sent to the call engine to bridge a live call to an operator."""

    product_call_id: str
    engine_call_id: str
    tenant_id: str
    handoff_e164: str
    reason: str | None
    trace_id: str

    def to_payload(self) -> dict[str, Any]:
        """Serialize according to the additive call-engine handoff command."""
        return {
            "schema_version": 1,
            "product_call_id": self.product_call_id,
            "engine_call_id": self.engine_call_id,
            "tenant_id": self.tenant_id,
            "handoff_e164": self.handoff_e164,
            "reason": self.reason,
            "trace_id": self.trace_id,
        }


@dataclass(frozen=True)
class HandoffCommandResult:
    """Normalized handoff response from the call engine."""

    product_call_id: str
    engine_call_id: str
    status: str
    handoff_e164: str
    trace_id: str


class CallEngineClient(Protocol):
    """Minimal call-engine client contract used by the control-plane."""

    async def start_outbound_call(
        self,
        command: StartOutboundCallCommand,
        *,
        idempotency_key: str,
    ) -> CallCommandResult:
        """Start one outbound call through the engine."""

    async def fetch_recording_content(self, recording_id: str) -> RecordingContent:
        """Fetch one recording artifact by engine recording id."""

    async def start_warm_handoff(
        self,
        command: StartWarmHandoffCommand,
        *,
        idempotency_key: str,
    ) -> WarmHandoffResult:
        """Ask the engine to create a browser media bridge for an operator."""

    async def handoff_call(
        self,
        command: HandoffCallCommand,
        *,
        idempotency_key: str,
    ) -> HandoffCommandResult:
        """Bridge a live call to an operator through the engine."""

    async def start_agent_simulation(
        self,
        command: StartAgentSimulationCommand,
        *,
        idempotency_key: str,
    ) -> AgentSimulationResult:
        """Create an engine-side simulation session."""

    async def close_agent_simulation(self, engine_simulation_id: str, tenant_id: str) -> None:
        """Idempotently release one authorized engine simulation."""

    async def simulate_text_turn(
        self,
        command: SimulateTextTurnCommand,
        *,
        idempotency_key: str,
    ) -> SimulationTurnResult:
        """Run one text turn inside an existing simulation."""

    async def start_simulation_voice(
        self,
        command: StartSimulationVoiceCommand,
        *,
        idempotency_key: str,
    ) -> SimulationVoiceResult:
        """Create one browser voice simulation media session."""


class FakeCallEngineClient:
    """Deterministic local call-engine fake for P0/P1 verification."""

    async def close_agent_simulation(self, engine_simulation_id: str, tenant_id: str) -> None:
        """Fake sessions have no external resources to release."""

    async def start_outbound_call(
        self,
        command: StartOutboundCallCommand,
        *,
        idempotency_key: str,
    ) -> CallCommandResult:
        engine_call_id = str(uuid5(CALL_ENGINE_NAMESPACE, f"engine:{idempotency_key}"))
        metrics.record_call_engine_command("start_outbound_call", "accepted")
        return CallCommandResult(
            product_call_id=command.product_call_id,
            engine_call_id=engine_call_id,
            provider="fake",
            provider_call_sid=None,
            direction="outbound",
            status="dialing",
            trace_id=command.trace_id,
            created_at=datetime.now(UTC),
        )

    async def fetch_recording_content(self, recording_id: str) -> RecordingContent:
        raise CallEngineError("recording content is unavailable in fake call-engine mode")

    async def start_warm_handoff(
        self,
        command: StartWarmHandoffCommand,
        *,
        idempotency_key: str,
    ) -> WarmHandoffResult:
        media_session_id = str(uuid5(CALL_ENGINE_NAMESPACE, f"media:{idempotency_key}"))
        engine_handoff_id = str(uuid5(CALL_ENGINE_NAMESPACE, f"handoff:{idempotency_key}"))
        metrics.record_call_engine_command("start_warm_handoff", "accepted")
        return WarmHandoffResult(
            handoff_id=command.handoff_id,
            engine_handoff_id=engine_handoff_id,
            media_session_id=media_session_id,
            signaling_url=f"/v2/handoffs/{engine_handoff_id}/signaling",
            status="bridging",
            trace_id=command.trace_id,
            expires_at=datetime.now(UTC)
            + timedelta(seconds=int(getattr(settings, "handoff_claim_lease_seconds", 180))),
        )

    async def handoff_call(
        self,
        command: HandoffCallCommand,
        *,
        idempotency_key: str,
    ) -> HandoffCommandResult:
        metrics.record_call_engine_command("handoff_call", "accepted")
        return HandoffCommandResult(
            product_call_id=command.product_call_id,
            engine_call_id=command.engine_call_id,
            status="handoff",
            handoff_e164=command.handoff_e164,
            trace_id=command.trace_id,
        )

    async def start_agent_simulation(
        self,
        command: StartAgentSimulationCommand,
        *,
        idempotency_key: str,
    ) -> AgentSimulationResult:
        metrics.record_call_engine_command("start_agent_simulation", "accepted")
        return AgentSimulationResult(
            simulation_id=command.simulation_id,
            engine_simulation_id=str(uuid5(CALL_ENGINE_NAMESPACE, f"sim:{idempotency_key}")),
            status="active",
            trace_id=command.trace_id,
            created_at=datetime.now(UTC),
            runtime_mode="fake",
        )

    async def simulate_text_turn(
        self,
        command: SimulateTextTurnCommand,
        *,
        idempotency_key: str,
    ) -> SimulationTurnResult:
        metrics.record_call_engine_command("simulate_text_turn", "accepted")
        tool_summary = (
            f" Tool results: {len(command.tool_results)}."
            if command.tool_results
            else ""
        )
        return SimulationTurnResult(
            simulation_id=command.simulation_id,
            engine_turn_id=str(uuid5(CALL_ENGINE_NAMESPACE, f"turn:{idempotency_key}")),
            response_text=f"Simulated agent response to: {command.message[:240]}{tool_summary}",
            trace_id=command.trace_id,
            created_at=datetime.now(UTC),
        )

    async def start_simulation_voice(
        self,
        command: StartSimulationVoiceCommand,
        *,
        idempotency_key: str,
    ) -> SimulationVoiceResult:
        media_session_id = str(uuid5(CALL_ENGINE_NAMESPACE, f"sim-voice:{idempotency_key}"))
        metrics.record_call_engine_command("start_simulation_voice", "accepted")
        return SimulationVoiceResult(
            simulation_id=command.simulation_id,
            media_session_id=media_session_id,
            signaling_url=f"/api/v1/simulations/{command.simulation_id}/voice/signaling",
            trace_id=command.trace_id,
            expires_at=datetime.now(UTC)
            + timedelta(seconds=int(getattr(settings, "turn_credential_ttl_seconds", 300))),
            turn=_turn_credentials(command.simulation_id),
        )


class HttpCallEngineClient:
    """HTTP implementation of the call-engine contract without adding dependencies."""

    def __init__(
        self,
        base_url: str,
        bearer_token: str,
        *,
        connect_timeout_seconds: float = 2.0,
        read_timeout_seconds: float = 10.0,
        total_timeout_seconds: float = 15.0,
        max_attempts: int = 3,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._bearer_token = bearer_token
        self._timeout = httpx.Timeout(
            connect=connect_timeout_seconds,
            read=read_timeout_seconds,
            write=read_timeout_seconds,
            pool=connect_timeout_seconds,
        )
        self._total_timeout_seconds = total_timeout_seconds
        self._max_attempts = max_attempts
        self._transport = transport

    async def start_outbound_call(
        self,
        command: StartOutboundCallCommand,
        *,
        idempotency_key: str,
    ) -> CallCommandResult:
        payload = command.to_payload()
        try:
            response_status, data = await self._post_json(
                "/v1/calls/outbound", payload, idempotency_key
            )
            result = _result_from_payload(
                data,
                command,
                accepted_pending=response_status == 202,
            )
        except Exception:
            metrics.record_call_engine_command("start_outbound_call", "error")
            raise
        metrics.record_call_engine_command("start_outbound_call", "accepted")
        return result

    async def handoff_call(
        self,
        command: HandoffCallCommand,
        *,
        idempotency_key: str,
    ) -> HandoffCommandResult:
        payload = command.to_payload()
        try:
            _, data = await self._post_json(
                f"/v1/calls/{command.engine_call_id}/handoff",
                payload,
                idempotency_key,
                metric_command="handoff_call",
            )
            result = _handoff_result_from_payload(data, command)
        except Exception:
            metrics.record_call_engine_command("handoff_call", "error")
            raise
        metrics.record_call_engine_command("handoff_call", "accepted")
        return result

    async def fetch_recording_content(self, recording_id: str) -> RecordingContent:
        headers = {"Authorization": f"Bearer {self._bearer_token}"}
        async with httpx.AsyncClient(
            base_url=self._base_url,
            timeout=self._timeout,
            transport=self._transport,
        ) as client:
            try:
                async with asyncio.timeout(self._total_timeout_seconds):
                    async with client.stream(
                        "GET",
                        f"/v1/recordings/{recording_id}",
                        headers=headers,
                    ) as response:
                        if response.status_code == 404:
                            raise CallEngineError("recording artifact unavailable")
                        if response.status_code >= 400:
                            raise CallEngineError(
                                f"recording download returned HTTP {response.status_code}"
                            )
                        content_type = (
                            response.headers.get("content-type", "")
                            .split(";", 1)[0]
                            .strip()
                            .lower()
                        )
                        if not content_type.startswith("audio/"):
                            raise CallEngineError("recording download returned non-audio content")
                        content = await self._read_bounded_recording_response(response)
            except TimeoutError as exc:
                raise CallEngineError("recording download exceeded total timeout") from exc
            except httpx.RequestError as exc:
                raise CallEngineError("recording download request failed") from exc

        return RecordingContent(
            content=content,
            content_type=content_type,
            content_length=len(content),
        )

    async def start_warm_handoff(
        self,
        command: StartWarmHandoffCommand,
        *,
        idempotency_key: str,
    ) -> WarmHandoffResult:
        payload = command.to_payload()
        try:
            response_status, data = await self._post_json(
                "/v2/handoffs/warm",
                payload,
                idempotency_key,
            )
            if response_status not in {200, 201, 202}:
                raise CallEngineError(
                    f"call engine returned unexpected HTTP {response_status}"
                )
            result = _warm_handoff_result_from_payload(data, command)
        except Exception:
            metrics.record_call_engine_command("start_warm_handoff", "error")
            raise
        metrics.record_call_engine_command("start_warm_handoff", "accepted")
        return result

    async def start_agent_simulation(
        self,
        command: StartAgentSimulationCommand,
        *,
        idempotency_key: str,
    ) -> AgentSimulationResult:
        try:
            _, data = await self._post_json(
                "/v1/simulations",
                command.to_payload(),
                idempotency_key,
                metric_command="start_agent_simulation",
                max_attempts=1,
                success_statuses={200, 201},
            )
            result = _agent_simulation_result_from_payload(data, command)
        except Exception:
            metrics.record_call_engine_command("start_agent_simulation", "error")
            raise
        metrics.record_call_engine_command("start_agent_simulation", "accepted")
        return result

    async def close_agent_simulation(self, engine_simulation_id: str, tenant_id: str) -> None:
        try:
            async with asyncio.timeout(self._total_timeout_seconds):
                async with httpx.AsyncClient(
                    base_url=self._base_url, timeout=self._timeout,
                    transport=self._transport, trust_env=False,
                ) as client:
                    response = await client.delete(
                        f"/v1/simulations/{quote(engine_simulation_id, safe='')}",
                        params={"tenant_id": tenant_id},
                        headers={"Authorization": f"Bearer {self._bearer_token}"},
                    )
            if response.status_code != 204:
                raise CallEngineError(f"simulation cleanup returned HTTP {response.status_code}")
        except (httpx.HTTPError, TimeoutError) as exc:
            raise CallEngineError("simulation cleanup unavailable") from exc

    async def simulate_text_turn(
        self,
        command: SimulateTextTurnCommand,
        *,
        idempotency_key: str,
    ) -> SimulationTurnResult:
        loop = asyncio.get_running_loop()
        recovery_budget = SIMULATION_ROUND_RECOVERY_SECONDS
        if command.recovery_deadline_at is not None:
            deadline = command.recovery_deadline_at
            if deadline.tzinfo is None:
                deadline = deadline.replace(tzinfo=UTC)
            recovery_budget = min(recovery_budget, (deadline - datetime.now(UTC)).total_seconds())
        recovery_until = loop.time() + max(0.0, recovery_budget)
        try:
            if recovery_budget <= 0:
                raise CallEngineTimeoutError("simulation round deadline expired before dispatch")
            async with asyncio.timeout_at(recovery_until):
                try:
                    _, data = await self._post_json(
                        f"/v1/simulations/{command.engine_simulation_id}/turns",
                        command.to_payload(),
                        idempotency_key,
                        metric_command="simulate_text_turn",
                        max_attempts=1,
                        success_statuses={200, 201},
                    )
                except CallEngineTimeoutError:
                    if not command.client_turn_id:
                        raise
                    data = await self._recover_simulation_round(command, recovery_until)
                result = _simulation_turn_result_from_payload(data, command)
        except TimeoutError as exc:
            metrics.record_call_engine_command("simulate_text_turn", "error")
            raise CallEngineTimeoutError("simulation round deadline expired") from exc
        except Exception:
            metrics.record_call_engine_command("simulate_text_turn", "error")
            raise
        metrics.record_call_engine_command("simulate_text_turn", "accepted")
        return result

    async def _recover_simulation_round(
        self, command: SimulateTextTurnCommand, recovery_until: float,
    ) -> dict[str, Any]:
        """Read the already admitted round; never resubmit or trigger inference."""
        fingerprint = hashlib.sha256(json.dumps({
            "message": command.message, "tool_results": command.tool_results,
            "policy": command.tool_execution_policy,
        }, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()).hexdigest()
        path = (
            f"/v1/simulations/{quote(command.engine_simulation_id, safe='')}/turns/"
            f"{quote(command.client_turn_id or '', safe='')}/rounds/{command.round_index}"
        )
        remaining = recovery_until - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise CallEngineError("simulation round recovery deadline expired")
        try:
            async with asyncio.timeout(remaining):
                async with httpx.AsyncClient(
                    base_url=self._base_url, timeout=self._timeout,
                    transport=self._transport, trust_env=False,
                ) as client:
                    while True:
                        async with asyncio.timeout(self._total_timeout_seconds):
                            response = await client.get(
                                path, params={"tenant_id": command.tenant_id,
                                              "request_fingerprint": fingerprint},
                                headers={"Authorization": f"Bearer {self._bearer_token}"},
                            )
                        if response.status_code != 200:
                            raise CallEngineError(f"simulation round readback returned HTTP {response.status_code}")
                        data = response.json()
                        if not isinstance(data, dict) or data.get("request_fingerprint") != fingerprint:
                            raise CallEngineError("simulation round readback fingerprint mismatch")
                        if data.get("status") == "completed" and isinstance(data.get("result"), dict):
                            if data.get("error") is not None:
                                raise CallEngineError("simulation round readback returned inconsistent completion")
                            return cast(dict[str, Any], data["result"])
                        if data.get("status") != "pending" or data.get("result") is not None or data.get("error") is not None:
                            raise CallEngineError("simulation round readback did not complete")
                        await asyncio.sleep(0.25)
        except (httpx.HTTPError, TimeoutError, ValueError) as exc:
            raise CallEngineError("simulation round recovery unavailable") from exc

    async def start_simulation_voice(
        self,
        command: StartSimulationVoiceCommand,
        *,
        idempotency_key: str,
    ) -> SimulationVoiceResult:
        try:
            _, data = await self._post_json(
                f"/v1/simulations/{command.engine_simulation_id}/voice",
                command.to_payload(),
                idempotency_key,
                metric_command="start_simulation_voice",
            )
            result = _simulation_voice_result_from_payload(data, command)
        except Exception:
            metrics.record_call_engine_command("start_simulation_voice", "error")
            raise
        metrics.record_call_engine_command("start_simulation_voice", "accepted")
        return result

    async def _read_bounded_recording_response(self, response: httpx.Response) -> bytes:
        content_length_header = response.headers.get("content-length")
        if content_length_header is not None:
            try:
                declared_length = int(content_length_header)
            except ValueError as exc:
                raise CallEngineError("recording download returned invalid content length") from exc
            if declared_length < 0:
                raise CallEngineError("recording download returned invalid content length")
            if declared_length > settings.call_engine_recording_max_bytes:
                raise CallEngineError("recording download exceeded maximum size")

        chunks: list[bytes] = []
        total = 0
        async for chunk in response.aiter_bytes():
            total += len(chunk)
            if total > settings.call_engine_recording_max_bytes:
                raise CallEngineError("recording download exceeded maximum size")
            chunks.append(chunk)
        return b"".join(chunks)

    async def _post_json(
        self,
        path: str,
        payload: dict[str, Any],
        idempotency_key: str,
        *,
        metric_command: str = "start_outbound_call",
        max_attempts: int | None = None,
        success_statuses: set[int] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        headers = {
            "Authorization": f"Bearer {self._bearer_token}",
            "Content-Type": "application/json",
            "Idempotency-Key": idempotency_key,
        }
        async with httpx.AsyncClient(
            base_url=self._base_url,
            timeout=self._timeout,
            transport=self._transport,
        ) as client:
            try:
                async with asyncio.timeout(self._total_timeout_seconds):
                    return await self._post_json_with_retries(
                        client,
                        path,
                        payload,
                        headers,
                        metric_command=metric_command,
                        max_attempts=max_attempts,
                        success_statuses=success_statuses,
                    )
            except TimeoutError as exc:
                raise CallEngineTimeoutError("call engine request exceeded total timeout") from exc

    async def _post_json_with_retries(
        self,
        client: httpx.AsyncClient,
        path: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        *,
        metric_command: str,
        max_attempts: int | None = None,
        success_statuses: set[int] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        last_error: Exception | None = None
        attempts = max_attempts or self._max_attempts
        accepted_statuses = success_statuses or {200, 201, 202}
        for attempt in range(1, attempts + 1):
            try:
                response = await client.post(path, json=payload, headers=headers)
            except (httpx.TimeoutException, httpx.RequestError) as exc:
                last_error = exc
                if attempt == attempts:
                    break
                reason = "timeout" if isinstance(exc, httpx.TimeoutException) else "request_error"
                metrics.record_call_engine_retry(metric_command, reason)
                await asyncio.sleep(0.1 * attempt)
                continue

            if response.status_code in accepted_statuses:
                try:
                    return response.status_code, cast(dict[str, Any], response.json())
                except ValueError as exc:
                    raise CallEngineError("call engine returned invalid JSON") from exc
            if response.status_code == 202:
                raise CallEngineError("call engine accepted asynchronous simulator mutation")
            if response.status_code < 400:
                raise CallEngineError(
                    f"call engine returned unexpected HTTP {response.status_code}"
                )
            if response.status_code in {408, 429} or response.status_code >= 500:
                last_error = CallEngineError(
                    f"call engine returned retryable HTTP {response.status_code}"
                )
                if attempt == attempts:
                    break
                metrics.record_call_engine_retry(metric_command, "retryable_status")
                await asyncio.sleep(0.1 * attempt)
                continue

            raise CallEngineError(
                f"call engine returned HTTP {response.status_code}"
            )

        error_type = CallEngineTimeoutError if isinstance(last_error, httpx.TimeoutException) else CallEngineError
        raise error_type(f"call engine unavailable after retries: {last_error}") from last_error


class DisabledCallEngineClient:
    """Explicitly disabled call-engine adapter."""

    async def close_agent_simulation(self, engine_simulation_id: str, tenant_id: str) -> None:
        raise CallEngineError("call engine is disabled")

    async def start_outbound_call(
        self,
        command: StartOutboundCallCommand,
        *,
        idempotency_key: str,
    ) -> CallCommandResult:
        metrics.record_call_engine_command("start_outbound_call", "unavailable")
        raise CallEngineError("call engine is disabled")

    async def fetch_recording_content(self, recording_id: str) -> RecordingContent:
        raise CallEngineError("call engine is disabled")

    async def start_warm_handoff(
        self,
        command: StartWarmHandoffCommand,
        *,
        idempotency_key: str,
    ) -> WarmHandoffResult:
        metrics.record_call_engine_command("start_warm_handoff", "unavailable")
        raise CallEngineError("call engine is disabled")

    async def handoff_call(
        self,
        command: HandoffCallCommand,
        *,
        idempotency_key: str,
    ) -> HandoffCommandResult:
        metrics.record_call_engine_command("handoff_call", "unavailable")
        raise CallEngineError("call engine is disabled")

    async def start_agent_simulation(
        self,
        command: StartAgentSimulationCommand,
        *,
        idempotency_key: str,
    ) -> AgentSimulationResult:
        metrics.record_call_engine_command("start_agent_simulation", "unavailable")
        raise CallEngineError("call engine is disabled")

    async def simulate_text_turn(
        self,
        command: SimulateTextTurnCommand,
        *,
        idempotency_key: str,
    ) -> SimulationTurnResult:
        metrics.record_call_engine_command("simulate_text_turn", "unavailable")
        raise CallEngineError("call engine is disabled")

    async def start_simulation_voice(
        self,
        command: StartSimulationVoiceCommand,
        *,
        idempotency_key: str,
    ) -> SimulationVoiceResult:
        metrics.record_call_engine_command("start_simulation_voice", "unavailable")
        raise CallEngineError("call engine is disabled")


class CallEngineError(RuntimeError):
    """Command could not be accepted by the call engine."""


class CallEngineTimeoutError(CallEngineError):
    """The request may have been admitted; only readback can resolve it safely."""


async def check_call_engine_ready() -> list[str]:
    """Return readiness issues for the configured call-engine adapter."""
    if settings.call_engine_mode == "fake":
        return []
    if settings.call_engine_mode == "disabled":
        return ["call engine is disabled"]
    if not settings.call_engine_base_url:
        return ["CALL_ENGINE_BASE_URL is required in http mode"]

    token = settings.call_engine_service_bearer_token
    if not token:
        return ["CALL_ENGINE_SERVICE_BEARER_TOKEN is required in http mode"]

    timeout = httpx.Timeout(
        connect=settings.call_engine_connect_timeout_seconds,
        read=min(settings.call_engine_read_timeout_seconds, 5.0),
        write=settings.call_engine_connect_timeout_seconds,
        pool=settings.call_engine_connect_timeout_seconds,
    )
    try:
        async with httpx.AsyncClient(
            base_url=settings.call_engine_base_url.rstrip("/"),
            timeout=timeout,
        ) as client:
            async with asyncio.timeout(min(settings.call_engine_total_timeout_seconds, 5.0)):
                response = await client.get(
                    "/readyz",
                    headers={"Authorization": f"Bearer {token}"},
                )
    except Exception as exc:
        return [f"call engine readiness check failed: {exc}"]

    if response.status_code >= 400:
        return [f"call engine readiness returned HTTP {response.status_code}"]
    return []


def _result_from_payload(
    payload: dict[str, Any],
    command: StartOutboundCallCommand,
    *,
    accepted_pending: bool = False,
) -> CallCommandResult:
    if not isinstance(payload, dict):
        raise CallEngineError("call engine returned invalid command response payload")

    schema_version = payload.get("schema_version")
    if schema_version != 1:
        raise CallEngineError("call engine returned unsupported command response schema_version")

    product_call_id = _required_response_string(payload, "product_call_id")
    if product_call_id != command.product_call_id:
        raise CallEngineError("call engine returned mismatched product_call_id")

    trace_id = _required_response_string(payload, "trace_id")
    if trace_id != command.trace_id:
        raise CallEngineError("call engine returned mismatched trace_id")

    direction = _required_response_string(payload, "direction")
    if direction != "outbound":
        raise CallEngineError("call engine returned mismatched direction")

    provider_call_sid = payload.get("provider_call_sid")
    if provider_call_sid is not None and not isinstance(provider_call_sid, str):
        raise CallEngineError("call engine returned invalid provider_call_sid")

    created_at_raw = _required_response_string(payload, "created_at")
    try:
        created_at = datetime.fromisoformat(created_at_raw.replace("Z", "+00:00"))
    except ValueError as exc:
        raise CallEngineError("call engine returned invalid created_at") from exc

    engine_status = _required_response_string(payload, "status")
    if engine_status in {"failed", "canceled"}:
        raise CallEngineError(
            f"call engine returned terminal command status {engine_status}"
        )
    if accepted_pending and (engine_status != "created" or provider_call_sid is not None):
        raise CallEngineError("call engine returned invalid pending command state")

    return CallCommandResult(
        product_call_id=product_call_id,
        engine_call_id=_required_response_string(payload, "engine_call_id"),
        provider=_required_response_string(payload, "provider"),
        provider_call_sid=provider_call_sid,
        direction=direction,
        status=engine_status,
        trace_id=trace_id,
        created_at=created_at,
        accepted_pending=accepted_pending,
    )


def _handoff_result_from_payload(
    payload: dict[str, Any],
    command: HandoffCallCommand,
) -> HandoffCommandResult:
    if not isinstance(payload, dict):
        raise CallEngineError("call engine returned invalid handoff response payload")

    schema_version = payload.get("schema_version")
    if schema_version != 1:
        raise CallEngineError("call engine returned unsupported handoff schema_version")

    product_call_id = _required_response_string(payload, "product_call_id")
    if product_call_id != command.product_call_id:
        raise CallEngineError("call engine returned mismatched handoff product_call_id")

    engine_call_id = _required_response_string(payload, "engine_call_id")
    if engine_call_id != command.engine_call_id:
        raise CallEngineError("call engine returned mismatched handoff engine_call_id")

    trace_id = _required_response_string(payload, "trace_id")
    if trace_id != command.trace_id:
        raise CallEngineError("call engine returned mismatched handoff trace_id")

    handoff_e164 = _required_response_string(payload, "handoff_e164")
    if handoff_e164 != command.handoff_e164:
        raise CallEngineError("call engine returned mismatched handoff target")

    return HandoffCommandResult(
        product_call_id=product_call_id,
        engine_call_id=engine_call_id,
        status=_required_response_string(payload, "status"),
        handoff_e164=handoff_e164,
        trace_id=trace_id,
    )


def _agent_simulation_result_from_payload(
    payload: dict[str, Any],
    command: StartAgentSimulationCommand,
) -> AgentSimulationResult:
    if not isinstance(payload, dict):
        raise CallEngineError("call engine returned invalid simulation response payload")
    if payload.get("schema_version") != 1:
        raise CallEngineError("call engine returned unsupported simulation schema_version")
    simulation_id = _required_response_string(payload, "simulation_id")
    if simulation_id != command.simulation_id:
        raise CallEngineError("call engine returned mismatched simulation_id")
    trace_id = _required_response_string(payload, "trace_id")
    if trace_id != command.trace_id:
        raise CallEngineError("call engine returned mismatched simulation trace_id")
    return AgentSimulationResult(
        simulation_id=simulation_id,
        engine_simulation_id=_required_response_string(payload, "engine_simulation_id"),
        status=_required_response_string(payload, "status"),
        trace_id=trace_id,
        created_at=_parse_engine_datetime(payload, "created_at"),
        runtime_mode=payload.get("runtime_mode"),
        effective_config=payload.get("effective_config"),
    )


def _simulation_turn_result_from_payload(
    payload: dict[str, Any],
    command: SimulateTextTurnCommand,
) -> SimulationTurnResult:
    if not isinstance(payload, dict):
        raise CallEngineError("call engine returned invalid simulation turn payload")
    if payload.get("schema_version") != 1:
        raise CallEngineError("call engine returned unsupported simulation turn schema_version")
    simulation_id = _required_response_string(payload, "simulation_id")
    if simulation_id != command.simulation_id:
        raise CallEngineError("call engine returned mismatched simulation turn id")
    trace_id = _required_response_string(payload, "trace_id")
    if trace_id != command.trace_id:
        raise CallEngineError("call engine returned mismatched simulation turn trace_id")
    raw_calls = payload.get("tool_calls", [])
    if not isinstance(raw_calls, list) or len(raw_calls) > 32:
        raise CallEngineError("call engine returned invalid tool_calls")
    tool_calls = []
    seen_ids: set[str] = set()
    for item in raw_calls:
        if not isinstance(item, dict) or not isinstance(item.get("arguments"), dict):
            raise CallEngineError("call engine returned invalid tool arguments")
        tool_id = _required_response_string(item, "tool_call_id")
        tool_name = _required_response_string(item, "tool_name")
        if len(tool_id) > 256 or len(tool_name) > 100 or tool_id in seen_ids:
            raise CallEngineError("call engine returned invalid or duplicate tool call identity")
        seen_ids.add(tool_id)
        tool_calls.append(SimulationToolCall(tool_id, tool_name, item["arguments"]))
    finish_reason = payload.get("finish_reason", "stop")
    if finish_reason not in {"stop", "tool_calls"} or bool(tool_calls) != (finish_reason == "tool_calls"):
        raise CallEngineError("call engine returned inconsistent tool completion")
    response_text = payload.get("response_text")
    llm_suppressed = payload.get("llm_suppressed", False)
    if not isinstance(llm_suppressed, bool) or (llm_suppressed and tool_calls):
        raise CallEngineError("call engine returned invalid llm_suppressed flag")
    if not isinstance(response_text, str) or (
        not tool_calls and not response_text.strip() and not llm_suppressed
    ):
        raise CallEngineError("call engine returned invalid response_text")
    return SimulationTurnResult(
        simulation_id=simulation_id,
        engine_turn_id=_required_response_string(payload, "engine_turn_id"),
        response_text=response_text,
        trace_id=trace_id,
        created_at=_parse_engine_datetime(payload, "created_at"),
        tool_calls=tuple(tool_calls),
        finish_reason=finish_reason,
        llm_suppressed=llm_suppressed,
    )


def _simulation_voice_result_from_payload(
    payload: dict[str, Any],
    command: StartSimulationVoiceCommand,
) -> SimulationVoiceResult:
    if not isinstance(payload, dict):
        raise CallEngineError("call engine returned invalid simulation voice payload")
    if payload.get("schema_version") != 1:
        raise CallEngineError("call engine returned unsupported simulation voice schema_version")
    simulation_id = _required_response_string(payload, "simulation_id")
    if simulation_id != command.simulation_id:
        raise CallEngineError("call engine returned mismatched simulation voice id")
    trace_id = _required_response_string(payload, "trace_id")
    if trace_id != command.trace_id:
        raise CallEngineError("call engine returned mismatched simulation voice trace_id")
    turn = payload.get("turn")
    if turn is not None and not isinstance(turn, dict):
        raise CallEngineError("call engine returned invalid turn credentials")
    return SimulationVoiceResult(
        simulation_id=simulation_id,
        media_session_id=_required_response_string(payload, "media_session_id"),
        signaling_url=_required_response_string(payload, "signaling_url"),
        trace_id=trace_id,
        expires_at=_parse_engine_datetime(payload, "expires_at"),
        turn=cast(dict[str, Any] | None, turn),
    )


def _required_response_string(payload: dict[str, Any], field: str) -> str:
    value = payload.get(field)
    if not isinstance(value, str) or not value:
        raise CallEngineError(f"call engine returned invalid {field}")
    return value


def _parse_engine_datetime(payload: dict[str, Any], field: str) -> datetime:
    raw = _required_response_string(payload, field)
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError as exc:
        raise CallEngineError(f"call engine returned invalid {field}") from exc


def _turn_credentials(simulation_id: str) -> dict[str, object] | None:
    return build_turn_credentials(scope="simulation", subject_id=simulation_id)


def _warm_handoff_result_from_payload(
    payload: dict[str, Any],
    command: StartWarmHandoffCommand,
) -> WarmHandoffResult:
    if not isinstance(payload, dict):
        raise CallEngineError("call engine returned invalid handoff response payload")

    schema_version = payload.get("schema_version")
    if schema_version != 2:
        raise CallEngineError("call engine returned unsupported handoff schema_version")

    handoff_id = _required_response_string(payload, "handoff_id")
    if handoff_id != command.handoff_id:
        raise CallEngineError("call engine returned mismatched handoff_id")

    trace_id = _required_response_string(payload, "trace_id")
    if trace_id != command.trace_id:
        raise CallEngineError("call engine returned mismatched handoff trace_id")

    expires_at_raw = _required_response_string(payload, "expires_at")
    try:
        expires_at = datetime.fromisoformat(expires_at_raw.replace("Z", "+00:00"))
    except ValueError as exc:
        raise CallEngineError("call engine returned invalid handoff expires_at") from exc

    status = _required_response_string(payload, "status")
    if status == "accepted":
        status = "bridging"
    if status not in {"bridging", "claimed", "created"}:
        raise CallEngineError(f"call engine returned invalid handoff status {status}")

    return WarmHandoffResult(
        handoff_id=handoff_id,
        engine_handoff_id=_required_response_string(payload, "engine_handoff_id"),
        media_session_id=_required_response_string(payload, "media_session_id"),
        signaling_url=_required_response_string(payload, "signaling_url"),
        status=status,
        trace_id=trace_id,
        expires_at=expires_at,
    )


def get_call_engine_client() -> CallEngineClient:
    """Create a call-engine adapter from settings."""
    if settings.call_engine_mode == "fake":
        return FakeCallEngineClient()
    if settings.call_engine_mode == "http":
        if not settings.call_engine_base_url:
            raise CallEngineError("CALL_ENGINE_BASE_URL is required in http mode")
        token = settings.call_engine_service_bearer_token
        if not token:
            raise CallEngineError("CALL_ENGINE_SERVICE_BEARER_TOKEN is required in http mode")
        return HttpCallEngineClient(
            settings.call_engine_base_url,
            token,
            connect_timeout_seconds=settings.call_engine_connect_timeout_seconds,
            read_timeout_seconds=settings.call_engine_read_timeout_seconds,
            total_timeout_seconds=settings.call_engine_total_timeout_seconds,
            max_attempts=settings.call_engine_max_attempts,
        )
    return DisabledCallEngineClient()

"""Authenticated durable adversarial synthesis API router."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol, cast

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field, field_validator

from triple_hybrid_rag.agents.adversarial import AdversarialPhase, AdversarialPhaseOutput
from triple_hybrid_rag.agents.adversarial_runtime import (
    AdversarialPhaseCheckpoint,
    AdversarialRuntimeRequest,
)
from triple_hybrid_rag.agents.execution_binding import (
    configuration_fingerprint,
    interrupted_elapsed_ms,
)
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.tenant import TenantScopedPool
from triple_hybrid_rag.workflows import (
    AsyncDBWorkflowJobStore,
    LocalDBWorkflowRunner,
    WorkflowConflictError,
    WorkflowDefinition,
    WorkflowJobState,
    WorkflowStep,
)

ADVERSARIAL_WORKFLOW_NAME = "adversarial_synthesis"
ADVERSARIAL_PHASE_STEPS: tuple[str, ...] = tuple(phase.value for phase in AdversarialPhase)


class AdversarialPhaseExecutorProtocol(Protocol):
    """Executable one-phase seam used by the durable workflow runner."""

    async def run_phase(
        self,
        phase: AdversarialPhase,
        request: AdversarialRuntimeRequest,
        *,
        previous_checkpoints: Sequence[AdversarialPhaseCheckpoint] = (),
        run_id: str,
    ) -> AdversarialPhaseOutput: ...


AdversarialExecutorFactory = Callable[..., AdversarialPhaseExecutorProtocol]


@dataclass(frozen=True)
class AuthorizedAdversarialContext:
    """Server-resolved context for adversarial synthesis requests."""

    config: RAGConfig
    tenant_id: str
    subject_id: str
    pool: Any | None = None
    workflow_pool: Any | None = None
    collection: str = "general"
    executor: AdversarialPhaseExecutorProtocol | None = None
    executor_factory: AdversarialExecutorFactory | None = None
    runner: LocalDBWorkflowRunner | None = None
    policy_service: Any | None = None
    provider_metadata: Mapping[str, Any] | None = None


AuthorizeAdversarialRequest = Callable[
    [Request], AuthorizedAdversarialContext | Awaitable[AuthorizedAdversarialContext]
]


class AdversarialRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=8000)
    collection: str = Field(default="general", min_length=1, max_length=120)
    job_id: str | None = Field(default=None, min_length=1, max_length=160)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=240)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("job_id", "idempotency_key")
    @classmethod
    def _id_values_safe(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            return None
        if not all(char.isalnum() or char in "_.:-" for char in stripped):
            raise ValueError(
                "identifier may only contain letters, digits, underscore, dot, colon, or dash"
            )
        return stripped

    @field_validator("collection")
    @classmethod
    def _collection_safe(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("collection is required")
        return stripped

    @field_validator("query")
    @classmethod
    def _query_safe(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("query is required")
        return stripped


def build_adversarial_router(
    authorize_request: AuthorizeAdversarialRequest | None = None,
    *,
    executor_factory: AdversarialExecutorFactory | None = None,
) -> APIRouter:
    """Build the public ``/v1/agents/adversarial`` router."""

    api = APIRouter(prefix="/v1/agents/adversarial", tags=["agents", "adversarial"])

    async def context_dependency(request: Request) -> AuthorizedAdversarialContext:
        callback = authorize_request or getattr(
            request.app.state, "adversarial_authorize_request", None
        )
        if callback is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Adversarial API is not mounted with an authorization dependency",
            )
        raw = callback(request)
        context = await raw if inspect.isawaitable(raw) else raw
        if not isinstance(context, AuthorizedAdversarialContext):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Adversarial authorization dependency returned an invalid context",
            )
        _validate_context(context)
        return context

    @api.post("", status_code=status.HTTP_201_CREATED)
    async def run_adversarial_endpoint(
        body: AdversarialRunRequest, request: Request
    ) -> dict[str, Any]:
        context = _context_with_collection(await context_dependency(request), body.collection)
        _ensure_adversarial_enabled(context)
        payload = _workflow_payload(body, context)
        runner = _runner_for_context(context)
        job_id = body.job_id or _stable_job_id(context, payload)
        payload_hash = _payload_hash(payload)
        await _reject_conflicting_submission(
            runner,
            tenant_id=context.tenant_id,
            job_id=job_id,
            idempotency_key=body.idempotency_key,
            payload_hash=payload_hash,
        )
        try:
            result = await runner.run_workflow(
                ADVERSARIAL_WORKFLOW_NAME,
                payload,
                tenant_id=context.tenant_id,
                job_id=job_id,
                metadata={
                    "subject_id": context.subject_id,
                    "collection": context.collection,
                    "request_metadata": _json_safe(body.metadata),
                    "payload_hash": payload_hash,
                },
                handlers=_handlers_for_context(context, executor_factory, runner=runner),
                resume=True,
                idempotency_key=body.idempotency_key or _stable_idempotency_key(context, payload),
            )
        except WorkflowConflictError as exc:
            raise _workflow_conflict_http_exception(exc) from exc
        if result.success:
            return _response_from_state(result.state)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=_response_from_state(result.state, reason="adversarial_execution_failed"),
        )

    @api.get("/{job_id}")
    async def get_adversarial_job_endpoint(job_id: str, request: Request) -> dict[str, Any]:
        context = await context_dependency(request)
        _ensure_adversarial_enabled(context)
        state = await _load_adversarial_state(_runner_for_context(context), context, job_id)
        return _response_from_state(state)

    @api.post("/{job_id}/resume")
    async def resume_adversarial_job_endpoint(job_id: str, request: Request) -> dict[str, Any]:
        context = await context_dependency(request)
        _ensure_adversarial_enabled(context)
        runner = _runner_for_context(context)
        state = await _load_adversarial_state(runner, context, job_id)
        if state.status in {"completed", "cancelled"}:
            return _response_from_state(state)
        resumed_context = _context_with_collection(
            context, str(state.payload.get("collection") or context.collection)
        )
        try:
            result = await runner.run_workflow(
                ADVERSARIAL_WORKFLOW_NAME,
                state.payload,
                tenant_id=context.tenant_id,
                job_id=state.job_id,
                metadata=state.metadata,
                handlers=_handlers_for_context(resumed_context, executor_factory, runner=runner),
                resume=True,
                idempotency_key=None,
            )
        except WorkflowConflictError as exc:
            raise _workflow_conflict_http_exception(exc) from exc
        if result.success:
            return _response_from_state(result.state)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=_response_from_state(result.state, reason="adversarial_execution_failed"),
        )

    return api


router = build_adversarial_router()


def _validate_context(context: AuthorizedAdversarialContext) -> None:
    if not context.tenant_id.strip():
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Tenant is required")
    if not context.subject_id.strip():
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Subject is required")
    if context.pool is None and context.workflow_pool is None and context.runner is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Adversarial API requires a durable workflow store",
        )


def _ensure_adversarial_enabled(context: AuthorizedAdversarialContext) -> None:
    if not bool(getattr(context.config, "rag_adversarial_synthesis_enabled", False)):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Adversarial API requires rag_adversarial_synthesis_enabled",
        )


def _runner_for_context(context: AuthorizedAdversarialContext) -> LocalDBWorkflowRunner:
    if context.runner is not None:
        return context.runner
    workflow_pool = context.workflow_pool or context.pool
    if workflow_pool is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Adversarial API requires a durable workflow store",
        )
    if hasattr(workflow_pool, "acquire") and not hasattr(workflow_pool, "for_tenant"):
        workflow_pool = TenantScopedPool(workflow_pool, context.tenant_id)
    return LocalDBWorkflowRunner(
        job_store=AsyncDBWorkflowJobStore(workflow_pool),
        definitions=[_workflow_definition()],
    )


def _workflow_definition() -> WorkflowDefinition:
    return WorkflowDefinition(
        name=ADVERSARIAL_WORKFLOW_NAME,
        steps=tuple(WorkflowStep(step) for step in ADVERSARIAL_PHASE_STEPS),
        description="Durable tenant-scoped adversarial synthesis execution.",
    )


async def _load_adversarial_state(
    runner: LocalDBWorkflowRunner, context: AuthorizedAdversarialContext, job_id: str
) -> WorkflowJobState:
    state = await runner.get_status(job_id, tenant_id=context.tenant_id)
    if state is None or state.workflow_name != ADVERSARIAL_WORKFLOW_NAME:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Adversarial job not found"
        )
    return state


async def _reject_conflicting_submission(
    runner: LocalDBWorkflowRunner,
    *,
    tenant_id: str,
    job_id: str,
    idempotency_key: str | None,
    payload_hash: str,
) -> None:
    existing = await runner.get_status(job_id, tenant_id=tenant_id)
    if existing is not None and existing.workflow_name != ADVERSARIAL_WORKFLOW_NAME:
        raise _workflow_conflict_http_exception(
            WorkflowConflictError(
                reason="job_id_conflict",
                job_id=existing.job_id,
                existing_workflow_name=existing.workflow_name,
                requested_workflow_name=ADVERSARIAL_WORKFLOW_NAME,
            )
        )
    if existing is not None:
        _reject_if_payload_hash_differs(existing, payload_hash, conflict="job_id_conflict")
    if idempotency_key:
        existing_for_key = await runner.job_store.find_by_idempotency_key(
            tenant_id=tenant_id,
            workflow_name=ADVERSARIAL_WORKFLOW_NAME,
            idempotency_key=idempotency_key,
        )
        if existing_for_key is not None:
            _reject_if_payload_hash_differs(
                existing_for_key, payload_hash, conflict="idempotency_key_conflict"
            )


def _workflow_conflict_http_exception(exc: WorkflowConflictError) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail={
            "reason": exc.reason,
            "job_id": exc.job_id,
            "workflow_name": exc.existing_workflow_name,
        },
    )


def _reject_if_payload_hash_differs(
    state: WorkflowJobState, payload_hash: str, *, conflict: str
) -> None:
    existing_hash = state.metadata.get("payload_hash") or _payload_hash(state.payload)
    if existing_hash != payload_hash:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"reason": conflict, "job_id": state.job_id, "status": state.status},
        )


def _handlers_for_context(
    context: AuthorizedAdversarialContext,
    router_executor_factory: AdversarialExecutorFactory | None,
    *,
    runner: LocalDBWorkflowRunner,
) -> dict[str, Callable[[WorkflowJobState, str], Awaitable[Mapping[str, Any]]]]:
    return {
        phase.value: _handler_for_phase(
            phase, context, router_executor_factory=router_executor_factory, runner=runner
        )
        for phase in AdversarialPhase
    }


def _handler_for_phase(
    phase: AdversarialPhase,
    context: AuthorizedAdversarialContext,
    *,
    router_executor_factory: AdversarialExecutorFactory | None,
    runner: LocalDBWorkflowRunner,
) -> Callable[[WorkflowJobState, str], Awaitable[Mapping[str, Any]]]:
    async def execute(state: WorkflowJobState, _step: str) -> Mapping[str, Any]:
        if state.payload.get("subject_id") != context.subject_id:
            raise RuntimeError("adversarial resume subject does not match original execution")
        current_binding = configuration_fingerprint(context.config)
        stored_binding = state.metadata.get("configuration_fingerprint")
        if stored_binding is None and (
            sum(state.attempts.values()) > 1
            or state.completed_steps
            or state.metadata.get("adversarial_checkpoints")
        ):
            raise RuntimeError(
                "adversarial legacy execution has no configuration binding; submit a new execution"
            )
        if stored_binding is not None and stored_binding != current_binding:
            raise RuntimeError("adversarial configuration changed; submit a new execution")
        state.metadata["configuration_fingerprint"] = current_binding
        runtime_request = _runtime_request_from_state(state)
        previous_checkpoints = _checkpoints_from_state(state)
        sequence = list(AdversarialPhase).index(phase)
        if len(previous_checkpoints) > sequence:
            checkpoint = previous_checkpoints[sequence]
            _validate_checkpoint_phase(checkpoint, phase)
            if checkpoint.success is not True:
                raise RuntimeError("adversarial checkpoint is not a completed phase")
            return {"phase": phase.value, "checkpoint": checkpoint.to_dict()}
        resumed = bool(
            sum(state.attempts.values()) > 1
            or state.completed_steps
            or previous_checkpoints
            or state.metadata.get("adversarial_started_at")
        )
        if resumed and not {"adversarial_phase_calls", "adversarial_elapsed_ms"}.issubset(
            state.metadata
        ):
            raise RuntimeError("adversarial durable budget is incomplete; submit a new execution")
        calls = state.metadata.get("adversarial_phase_calls", 0)
        elapsed_ms = state.metadata.get("adversarial_elapsed_ms", 0)
        if type(calls) is not int or calls < 0 or type(elapsed_ms) is not int or elapsed_ms < 0:
            raise RuntimeError("adversarial durable budget is invalid")
        if state.metadata.get("adversarial_started_at") is not None:
            elapsed_ms = max(
                elapsed_ms,
                interrupted_elapsed_ms(
                    state.metadata["adversarial_started_at"],
                    state.metadata.get("adversarial_started_elapsed_ms"),
                ),
            )
        max_calls = min(
            context.config.rag_runtime_max_agent_steps, context.config.rag_runtime_max_llm_calls
        )
        if calls >= max_calls:
            raise RuntimeError("adversarial phase call budget exhausted")
        remaining_ms = context.config.rag_runtime_max_latency_ms - elapsed_ms
        if remaining_ms <= 0:
            raise RuntimeError("adversarial latency budget exhausted")
        executor = _executor_for_context(context, router_executor_factory)
        # Charge attempts before provider work so failure/restart cannot reset usage.
        state.metadata["adversarial_phase_calls"] = calls + 1
        state.metadata["adversarial_elapsed_ms"] = elapsed_ms
        state.metadata["adversarial_started_at"] = datetime.now(UTC).isoformat()
        state.metadata["adversarial_started_elapsed_ms"] = elapsed_ms
        await runner.job_store.save(state)
        started = time.monotonic()
        try:
            async with asyncio.timeout(remaining_ms / 1000):
                output = await executor.run_phase(
                    phase,
                    runtime_request,
                    previous_checkpoints=previous_checkpoints,
                    run_id=f"{state.job_id}:{phase.value}",
                )
        finally:
            state.metadata["adversarial_elapsed_ms"] = elapsed_ms + max(
                1, int((time.monotonic() - started) * 1000)
            )
            state.metadata.pop("adversarial_started_at", None)
            state.metadata.pop("adversarial_started_elapsed_ms", None)
            await runner.job_store.save(state)
        if not output.success:
            raise RuntimeError(
                f"adversarial phase {phase.value} failed: {output.metadata.get('source', 'unknown')}"
            )
        checkpoint = AdversarialPhaseCheckpoint.from_output(len(previous_checkpoints), output)
        _validate_checkpoint_phase(checkpoint, phase)
        checkpoints = [*previous_checkpoints, checkpoint]
        state.metadata["adversarial_checkpoints"] = [item.to_dict() for item in checkpoints]
        state.metadata["adversarial_phase_outputs"] = {
            item.phase.value: item.to_dict() for item in checkpoints
        }
        if phase is AdversarialPhase.SYNTHESIZE:
            state.metadata["adversarial_result"] = _result_from_checkpoints(state, checkpoints)
        await runner.job_store.save(state)
        return {"phase": phase.value, "checkpoint": checkpoint.to_dict()}

    return execute


def _executor_for_context(
    context: AuthorizedAdversarialContext,
    router_executor_factory: AdversarialExecutorFactory | None,
) -> AdversarialPhaseExecutorProtocol:
    if context.executor is not None:
        return context.executor
    factory = context.executor_factory or router_executor_factory
    if factory is None:
        raise RuntimeError("dependency_unavailable: adversarial executor is not configured")
    return factory(
        config=context.config,
        tenant_id=context.tenant_id,
        collection=context.collection,
        pool=context.pool,
        subject_id=context.subject_id,
        policy_service=context.policy_service,
        metadata=dict(context.provider_metadata or {}),
    )


def _validate_checkpoint_phase(
    checkpoint: AdversarialPhaseCheckpoint, phase: AdversarialPhase
) -> None:
    expected_sequence = list(AdversarialPhase).index(phase)
    if checkpoint.phase is not phase or checkpoint.sequence != expected_sequence:
        raise RuntimeError("adversarial executor returned a checkpoint for the wrong phase")


def _context_with_collection(
    context: AuthorizedAdversarialContext, collection: str
) -> AuthorizedAdversarialContext:
    if collection == context.collection:
        return context
    return AuthorizedAdversarialContext(
        config=context.config,
        tenant_id=context.tenant_id,
        subject_id=context.subject_id,
        pool=context.pool,
        workflow_pool=context.workflow_pool,
        collection=collection,
        executor=context.executor,
        executor_factory=context.executor_factory,
        runner=context.runner,
        policy_service=context.policy_service,
        provider_metadata=context.provider_metadata,
    )


def _workflow_payload(
    body: AdversarialRunRequest, context: AuthorizedAdversarialContext
) -> dict[str, Any]:
    return {
        "query": body.query,
        "tenant_id": context.tenant_id,
        "subject_id": context.subject_id,
        "collection": body.collection,
        "metadata": _json_safe(body.metadata),
    }


def _runtime_request_from_state(state: WorkflowJobState) -> AdversarialRuntimeRequest:
    return AdversarialRuntimeRequest(
        query=str(state.payload.get("query") or ""),
        tenant_id=state.tenant_id,
        collection=str(state.payload.get("collection") or "general"),
        metadata=dict(cast(Mapping[str, Any], state.payload.get("metadata") or {})),
        session_id=state.job_id,
    )


def _checkpoints_from_state(state: WorkflowJobState) -> tuple[AdversarialPhaseCheckpoint, ...]:
    raw = state.metadata.get("adversarial_checkpoints")
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ValueError("adversarial checkpoint list is malformed")
    checkpoints: list[AdversarialPhaseCheckpoint] = []
    for item in raw:
        if not isinstance(item, Mapping):
            raise ValueError("adversarial checkpoint list contains malformed entries")
        checkpoint = AdversarialPhaseCheckpoint.from_mapping(item)
        index = len(checkpoints)
        if index >= len(AdversarialPhase) or checkpoint.phase is not list(AdversarialPhase)[index]:
            raise ValueError("adversarial checkpoints must be a completed phase prefix")
        if (
            checkpoint.sequence != index
            or checkpoint.success is not True
            or not checkpoint.content.strip()
        ):
            raise ValueError("adversarial checkpoint is not a completed phase")
        checkpoints.append(checkpoint)
    return tuple(checkpoints)


def _result_from_checkpoints(
    state: WorkflowJobState, checkpoints: Sequence[AdversarialPhaseCheckpoint]
) -> dict[str, Any]:
    steps = [checkpoint.to_phase_output() for checkpoint in checkpoints]
    evidence = _dedupe_records(_records_from_steps(steps, "evidence"))
    uncertainty = list(_records_from_steps(steps, "uncertainty"))
    if not evidence:
        uncertainty.append(
            {
                "kind": "no_observations",
                "message": "No evidence observations were supplied or produced; claims are unverified.",
            }
        )
    return {
        "query": str(state.payload.get("query") or ""),
        "answer": steps[-1].content if steps and all(step.success for step in steps) else "",
        "steps": [step.to_dict() for step in steps],
        "checkpoints": [checkpoint.to_dict() for checkpoint in checkpoints],
        "claims": [dict(item) for item in _records_from_steps(steps, "claims")],
        "evidence": [dict(item) for item in evidence],
        "counterarguments": [dict(item) for item in _records_from_steps(steps, "counterarguments")],
        "uncertainty": [dict(item) for item in uncertainty],
        "metadata": {
            "protocol": "present_challenge_bridge_synthesize",
            "success": bool(steps) and all(step.success for step in steps),
            "tenant_id": state.tenant_id,
            "collection": state.payload.get("collection"),
            "verified": False,
            "observed_evidence_count": len(evidence),
            "phase_count": len(steps),
        },
    }


def _response_from_state(state: WorkflowJobState, *, reason: str | None = None) -> dict[str, Any]:
    checkpoints = _checkpoints_from_state(state)
    result = state.metadata.get("adversarial_result")
    if not isinstance(result, Mapping):
        result = {
            "query": str(state.payload.get("query") or ""),
            "answer": "",
            "checkpoints": [checkpoint.to_dict() for checkpoint in checkpoints],
            "metadata": {
                "protocol": "present_challenge_bridge_synthesize",
                "success": False,
                "tenant_id": state.tenant_id,
                "collection": state.payload.get("collection"),
                "verified": False,
                "phase_count": len(checkpoints),
            },
        }
    response: dict[str, Any] = {
        "api_version": "v1",
        "tenant_id": state.tenant_id,
        "job": {
            "job_id": state.job_id,
            "tenant_id": state.tenant_id,
            "workflow_name": state.workflow_name,
            "status": state.status,
            "active_step": state.active_step,
            "completed_steps": list(state.completed_steps),
        },
        "result": dict(result),
        "metadata": {
            "subject_id": state.metadata.get("subject_id") or state.payload.get("subject_id"),
            "collection": state.metadata.get("collection") or state.payload.get("collection"),
            "idempotency_key": state.metadata.get("idempotency_key"),
            "checkpoint_count": len(checkpoints),
        },
        "error": state.error,
    }
    if reason:
        response["reason"] = reason
    return response


def _payload_hash(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()


def _stable_idempotency_key(
    context: AuthorizedAdversarialContext, payload: Mapping[str, Any]
) -> str:
    digest = hashlib.sha256(
        json.dumps(
            {"tenant_id": context.tenant_id, "payload": payload},
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
    ).hexdigest()
    return f"adversarial:{digest}"


def _stable_job_id(context: AuthorizedAdversarialContext, payload: Mapping[str, Any]) -> str:
    return "adversarial-" + _stable_idempotency_key(context, payload).rsplit(":", 1)[-1][:24]


def _records_from_steps(
    steps: Sequence[AdversarialPhaseOutput], key: str
) -> tuple[Mapping[str, Any], ...]:
    records: list[Mapping[str, Any]] = []
    for step in steps:
        records.extend(_coerce_records(step.metadata.get(key), phase=step.phase))
    return tuple(records)


def _coerce_records(value: Any, *, phase: AdversarialPhase) -> tuple[Mapping[str, Any], ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return ({"phase": phase.value, "text": value},) if value.strip() else ()
    if isinstance(value, Mapping):
        record = dict(cast(Mapping[str, Any], value))
        record.setdefault("phase", phase.value)
        return (record,)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        records: list[Mapping[str, Any]] = []
        for item in value:
            records.extend(_coerce_records(item, phase=phase))
        return tuple(records)
    return ()


def _dedupe_records(records: Sequence[Mapping[str, Any]]) -> tuple[Mapping[str, Any], ...]:
    seen: set[tuple[tuple[str, str], ...]] = set()
    deduped: list[Mapping[str, Any]] = []
    for record in records:
        plain = dict(record)
        key = tuple(sorted((str(k), repr(v)) for k, v in plain.items()))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(plain)
    return tuple(deduped)


def _json_safe(value: Any) -> Any:
    return json.loads(json.dumps(value, sort_keys=True, default=str))


__all__ = [
    "ADVERSARIAL_PHASE_STEPS",
    "ADVERSARIAL_WORKFLOW_NAME",
    "AdversarialPhaseExecutorProtocol",
    "AdversarialRunRequest",
    "AuthorizedAdversarialContext",
    "build_adversarial_router",
    "router",
]

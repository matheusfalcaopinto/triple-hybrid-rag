"""Runtime wrapper for adversarial synthesis with real injected execution.

This module keeps the phase contract from ``adversarial.py`` and adds the
runtime pieces needed by API/job layers: feature gating, tenant metadata,
retrieval seam, budget checks, structured outcome fields, and serializable
phase checkpoints. It does not own persistence; callers can store the returned
checkpoints in the existing job/session stores and pass them back to resume.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, cast

from triple_hybrid_rag.agents.adversarial import (
    AdversarialAgentProtocol,
    AdversarialPhase,
    AdversarialPhaseOutput,
    AgentCallable,
    BridgerAgent,
    ChallengerAgent,
    PresenterAgent,
    SynthesizerAgent,
)
from triple_hybrid_rag.agents.execution_binding import configuration_fingerprint
from triple_hybrid_rag.agents.tool_registry import ToolRegistry
from triple_hybrid_rag.config import RAGConfig

type RetrievalCallable = Callable[["AdversarialRuntimeRequest"], Any | Awaitable[Any]]

_PHASE_ORDER: tuple[AdversarialPhase, ...] = (
    AdversarialPhase.PRESENT,
    AdversarialPhase.CHALLENGE,
    AdversarialPhase.BRIDGE,
    AdversarialPhase.SYNTHESIZE,
)


class AdversarialRuntimeError(RuntimeError):
    """Raised when adversarial synthesis cannot execute truthfully."""


@dataclass(frozen=True)
class AdversarialRuntimeRequest:
    """Input for one adversarial synthesis run."""

    query: str
    tenant_id: str
    context: str = ""
    collection: str | None = None
    evidence: Sequence[Mapping[str, Any]] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    session_id: str | None = None

    def cleaned_query(self) -> str:
        cleaned = self.query.strip()
        if not cleaned:
            raise ValueError("query is required")
        return cleaned

    def cleaned_tenant(self) -> str:
        cleaned = self.tenant_id.strip()
        if not cleaned:
            raise ValueError("tenant_id is required")
        return cleaned


@dataclass(frozen=True)
class AdversarialPhaseCheckpoint:
    """Serializable checkpoint for one completed adversarial phase."""

    sequence: int
    phase: AdversarialPhase
    role: str
    input: str
    content: str
    success: bool
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_output(
        cls, sequence: int, output: AdversarialPhaseOutput
    ) -> AdversarialPhaseCheckpoint:
        return cls(
            sequence=sequence,
            phase=output.phase,
            role=output.role,
            input=output.input,
            content=output.content,
            success=output.success,
            metadata=dict(output.metadata),
        )

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> AdversarialPhaseCheckpoint:
        if (
            type(payload.get("success")) is not bool
            or type(payload.get("sequence")) is not int
            or not isinstance(payload.get("content"), str)
        ):
            raise ValueError("adversarial checkpoint contains malformed fields")
        return cls(
            sequence=int(payload["sequence"]),
            phase=AdversarialPhase(str(payload["phase"])),
            role=str(payload["role"]),
            input=str(payload.get("input", "")),
            content=str(payload.get("content", "")),
            success=payload["success"],
            metadata=(
                dict(cast(Mapping[str, Any], payload.get("metadata", {})))
                if isinstance(payload.get("metadata", {}), Mapping)
                else {}
            ),
        )

    def to_phase_output(self) -> AdversarialPhaseOutput:
        return AdversarialPhaseOutput(
            phase=self.phase,
            role=self.role,
            input=self.input,
            content=self.content,
            success=self.success,
            metadata=dict(self.metadata),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "phase": self.phase.value,
            "role": self.role,
            "input": self.input,
            "content": self.content,
            "success": self.success,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class AdversarialRuntimeResult:
    """Structured adversarial synthesis outcome for API/job callers."""

    query: str
    answer: str
    steps: tuple[AdversarialPhaseOutput, ...]
    checkpoints: tuple[AdversarialPhaseCheckpoint, ...]
    claims: tuple[Mapping[str, Any], ...]
    evidence: tuple[Mapping[str, Any], ...]
    counterarguments: tuple[Mapping[str, Any], ...]
    uncertainty: tuple[Mapping[str, Any], ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "answer": self.answer,
            "steps": [step.to_dict() for step in self.steps],
            "checkpoints": [checkpoint.to_dict() for checkpoint in self.checkpoints],
            "claims": [dict(item) for item in self.claims],
            "evidence": [dict(item) for item in self.evidence],
            "counterarguments": [dict(item) for item in self.counterarguments],
            "uncertainty": [dict(item) for item in self.uncertainty],
            "metadata": dict(self.metadata),
        }


class AdversarialSynthesisRuntime:
    """Execute ID67 adversarial synthesis only through real injected callables."""

    def __init__(
        self,
        *,
        config: RAGConfig,
        phase_callable: AgentCallable | None = None,
        phase_callables: Mapping[AdversarialPhase | str, AgentCallable] | None = None,
        tool_registry: ToolRegistry | None = None,
        retrieval_tool_name: str | None = None,
        retrieval_callable: RetrievalCallable | None = None,
    ) -> None:
        self._config = config
        self._callables = _normalize_callables(
            phase_callable=phase_callable,
            phase_callables=phase_callables,
        )
        self._tool_registry = tool_registry
        self._retrieval_tool_name = retrieval_tool_name
        self._retrieval_callable = retrieval_callable

    async def run(
        self,
        request: AdversarialRuntimeRequest,
        *,
        resume_from: Sequence[AdversarialPhaseCheckpoint | Mapping[str, Any]] = (),
    ) -> AdversarialRuntimeResult:
        if not self._config.rag_adversarial_synthesis_enabled:
            raise AdversarialRuntimeError("adversarial_synthesis disabled by configuration")
        if set(self._callables) != set(_PHASE_ORDER):
            missing = [phase.value for phase in _PHASE_ORDER if phase not in self._callables]
            raise AdversarialRuntimeError(
                "adversarial_synthesis requires real callables for phases: " + ", ".join(missing)
            )

        query = request.cleaned_query()
        tenant_id = request.cleaned_tenant()
        restored = _restore_checkpoints(resume_from)
        _validate_resume_order(restored)

        request_binding = hashlib.sha256(
            json.dumps(
                {
                    "tenant_id": tenant_id,
                    "query": query,
                    "collection": request.collection,
                    "context": request.context,
                    "evidence": list(request.evidence),
                    "session_id": request.session_id,
                    "configuration": configuration_fingerprint(self._config),
                },
                sort_keys=True,
                default=str,
            ).encode()
        ).hexdigest()
        for checkpoint in restored:
            if checkpoint.metadata.get("request_binding") != request_binding:
                raise AdversarialRuntimeError(
                    "adversarial checkpoint request/configuration mismatch"
                )

        metadata = self._metadata_for_request(request, tenant_id=tenant_id)
        started = time.monotonic()
        timeout_seconds = self._config.rag_runtime_max_latency_ms / 1000
        current_content = restored[-1].content if restored else ""
        if not restored:
            async with asyncio.timeout(timeout_seconds):
                current_content = await self._initial_context(
                    request, query=query, metadata=metadata
                )
        steps = [checkpoint.to_phase_output() for checkpoint in restored]
        for previous_step in steps:
            if previous_step.success and previous_step.content:
                current_content = previous_step.content

        budget = _RuntimeBudget(
            self._config, session_id=request.session_id or f"{tenant_id}:{query}"
        )
        budget.consume_restored(len(steps))
        checkpoints = list(restored)
        agents = _build_agents(self._callables)

        for sequence, phase in enumerate(_PHASE_ORDER):
            if sequence < len(steps):
                continue
            budget.claim_phase_call(phase)
            agent = agents[phase]
            remaining = timeout_seconds - (time.monotonic() - started)
            async with asyncio.timeout(max(0.0, remaining)):
                step = await agent.run(
                    query=query,
                    content=current_content,
                    previous_steps=tuple(steps),
                    metadata=metadata,
                )
            if not step.success:
                raise AdversarialRuntimeError(
                    f"adversarial_synthesis phase failed: {phase.value} ({step.metadata.get('source', 'unknown')})"
                )
            step = replace(step, metadata={**step.metadata, "request_binding": request_binding})
            steps.append(step)
            checkpoints.append(AdversarialPhaseCheckpoint.from_output(sequence, step))
            if step.content:
                current_content = step.content

        evidence = _dedupe_records((*request.evidence, *_records_from_steps(steps, "evidence")))
        uncertainty = list(_records_from_steps(steps, "uncertainty"))
        if not evidence:
            uncertainty.append(
                {
                    "kind": "no_observations",
                    "message": "No evidence observations were supplied or produced; claims are unverified.",
                }
            )

        return AdversarialRuntimeResult(
            query=query,
            answer=steps[-1].content if steps else "",
            steps=tuple(steps),
            checkpoints=tuple(checkpoints),
            claims=tuple(_records_from_steps(steps, "claims")),
            evidence=tuple(evidence),
            counterarguments=tuple(_records_from_steps(steps, "counterarguments")),
            uncertainty=tuple(uncertainty),
            metadata={
                "protocol": "present_challenge_bridge_synthesize",
                "success": True,
                "tenant_id": tenant_id,
                "collection": request.collection,
                "verified": False,
                "observed_evidence_count": len(evidence),
                "phase_count": len(steps),
                "resumed_phase_count": len(restored),
                "budget": budget.to_dict(),
            },
        )

    def _metadata_for_request(
        self,
        request: AdversarialRuntimeRequest,
        *,
        tenant_id: str,
    ) -> dict[str, Any]:
        metadata = dict(request.metadata)
        metadata.update(
            {
                "tenant_id": tenant_id,
                "collection": request.collection,
                "evidence": [dict(item) for item in request.evidence],
                "session_id": request.session_id,
            }
        )
        return metadata

    async def _initial_context(
        self,
        request: AdversarialRuntimeRequest,
        *,
        query: str,
        metadata: Mapping[str, Any],
    ) -> str:
        if request.context.strip():
            return request.context.strip()
        if self._retrieval_callable is not None:
            retrieved = self._retrieval_callable(request)
            if inspect.isawaitable(retrieved):
                retrieved = await retrieved
            return _context_from_retrieval(retrieved, fallback=query)
        if self._tool_registry is not None and self._retrieval_tool_name:
            retrieved = await self._tool_registry.invoke(self._retrieval_tool_name, query)
            return _context_from_retrieval(retrieved, fallback=query)
        return query


@dataclass
class _RuntimeBudget:
    config: RAGConfig
    session_id: str
    phase_calls: int = 0

    def consume_restored(self, count: int) -> None:
        self.phase_calls = count
        self._check_limits()

    def claim_phase_call(self, phase: AdversarialPhase) -> None:
        self.phase_calls += 1
        try:
            self._check_limits()
        except AdversarialRuntimeError as exc:
            raise AdversarialRuntimeError(
                f"adversarial_synthesis budget exhausted before phase {phase.value}: {exc}"
            ) from exc

    def _check_limits(self) -> None:
        max_steps = int(getattr(self.config, "rag_runtime_max_agent_steps", 5))
        max_llm_calls = int(getattr(self.config, "rag_runtime_max_llm_calls", max_steps))
        if self.phase_calls > max_steps:
            raise AdversarialRuntimeError(
                f"phase calls {self.phase_calls} exceed rag_runtime_max_agent_steps {max_steps}"
            )
        if self.phase_calls > max_llm_calls:
            raise AdversarialRuntimeError(
                f"phase calls {self.phase_calls} exceed rag_runtime_max_llm_calls {max_llm_calls}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "phase_calls": self.phase_calls,
            "rag_runtime_max_agent_steps": int(
                getattr(self.config, "rag_runtime_max_agent_steps", 5)
            ),
            "rag_runtime_max_llm_calls": int(getattr(self.config, "rag_runtime_max_llm_calls", 0)),
        }


def _normalize_callables(
    *,
    phase_callable: AgentCallable | None,
    phase_callables: Mapping[AdversarialPhase | str, AgentCallable] | None,
) -> dict[AdversarialPhase, AgentCallable]:
    if phase_callable is not None and phase_callables:
        raise ValueError("Provide phase_callable or phase_callables, not both")
    if phase_callable is not None:
        return dict.fromkeys(_PHASE_ORDER, phase_callable)
    normalized: dict[AdversarialPhase, AgentCallable] = {}
    for phase, callable_agent in (phase_callables or {}).items():
        normalized[
            phase if isinstance(phase, AdversarialPhase) else AdversarialPhase(str(phase))
        ] = callable_agent
    return normalized


def _build_agents(
    callables: Mapping[AdversarialPhase, AgentCallable],
) -> dict[AdversarialPhase, AdversarialAgentProtocol]:
    return {
        AdversarialPhase.PRESENT: PresenterAgent(callables[AdversarialPhase.PRESENT]),
        AdversarialPhase.CHALLENGE: ChallengerAgent(callables[AdversarialPhase.CHALLENGE]),
        AdversarialPhase.BRIDGE: BridgerAgent(callables[AdversarialPhase.BRIDGE]),
        AdversarialPhase.SYNTHESIZE: SynthesizerAgent(callables[AdversarialPhase.SYNTHESIZE]),
    }


def _restore_checkpoints(
    checkpoints: Sequence[AdversarialPhaseCheckpoint | Mapping[str, Any]],
) -> tuple[AdversarialPhaseCheckpoint, ...]:
    restored: list[AdversarialPhaseCheckpoint] = []
    for checkpoint in checkpoints:
        if isinstance(checkpoint, AdversarialPhaseCheckpoint):
            restored.append(checkpoint)
        else:
            restored.append(AdversarialPhaseCheckpoint.from_mapping(checkpoint))
    return tuple(sorted(restored, key=lambda item: item.sequence))


def _validate_resume_order(checkpoints: Sequence[AdversarialPhaseCheckpoint]) -> None:
    expected = list(_PHASE_ORDER)
    for index, checkpoint in enumerate(checkpoints):
        if (
            index >= len(expected)
            or checkpoint.sequence != index
            or checkpoint.phase is not expected[index]
        ):
            raise AdversarialRuntimeError(
                "adversarial_synthesis checkpoints are not a phase prefix"
            )
        if checkpoint.success is not True or not checkpoint.content.strip():
            raise AdversarialRuntimeError(
                f"adversarial_synthesis cannot resume from failed phase {checkpoint.phase.value}"
            )


def _context_from_retrieval(value: Any, *, fallback: str) -> str:
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, Mapping):
        for key in ("context", "content", "answer", "text", "result"):
            candidate = value.get(key)
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip()
        documents = value.get("documents") or value.get("results")
        if isinstance(documents, Sequence) and not isinstance(documents, str):
            parts = [
                str(item.get("content", item.get("text", ""))).strip()
                for item in documents
                if isinstance(item, Mapping)
            ]
            joined = "\n\n".join(part for part in parts if part)
            if joined:
                return joined
    return fallback


def _records_from_steps(
    steps: Sequence[AdversarialPhaseOutput], key: str
) -> tuple[Mapping[str, Any], ...]:
    records: list[Mapping[str, Any]] = []
    for step in steps:
        value = step.metadata.get(key)
        records.extend(_coerce_records(value, phase=step.phase))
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


__all__ = [
    "AdversarialRuntimeError",
    "AdversarialRuntimeRequest",
    "AdversarialRuntimeResult",
    "AdversarialPhaseCheckpoint",
    "AdversarialSynthesisRuntime",
]

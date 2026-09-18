"""Dashboard assembly for the durable adversarial synthesis API."""

from __future__ import annotations

import hashlib
import inspect
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from triple_hybrid_rag.agents.adversarial import (
    AdversarialAgentProtocol,
    AdversarialPhase,
    AdversarialPhaseInput,
    AdversarialPhaseOutput,
    BridgerAgent,
    ChallengerAgent,
    PresenterAgent,
    SynthesizerAgent,
)
from triple_hybrid_rag.agents.adversarial_runtime import (
    AdversarialPhaseCheckpoint,
    AdversarialRuntimeRequest,
)
from triple_hybrid_rag.agents.bias_system import ContrarianAgent
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.policy import SubjectContext
from triple_hybrid_rag.providers import create_llm_provider
from triple_hybrid_rag.retrieval.service import CanonicalRetrievalService, RetrievalServiceRequest

ProviderFactory = Callable[..., Any]
RetrievalFactory = Callable[..., CanonicalRetrievalService]


@dataclass(frozen=True)
class DashboardAdversarialRuntimeDeps:
    """Dependencies supplied by the FastAPI layer without importing the app."""

    config: RAGConfig
    tenant_id: str
    subject_id: str
    db_pool: Any | None
    policy_service: Any | None = None
    collection: str = "general"
    provider_factory: ProviderFactory = create_llm_provider
    retrieval_factory: RetrievalFactory = CanonicalRetrievalService


class DashboardAdversarialExecutor:
    """Run one adversarial phase using canonical retrieval and configured LLM provider."""

    def __init__(self, deps: DashboardAdversarialRuntimeDeps) -> None:
        self._deps = deps

    async def run_phase(
        self,
        phase: AdversarialPhase,
        request: AdversarialRuntimeRequest,
        *,
        previous_checkpoints: Sequence[AdversarialPhaseCheckpoint] = (),
        run_id: str,
    ) -> AdversarialPhaseOutput:
        if not self._deps.config.rag_adversarial_synthesis_enabled:
            raise RuntimeError("adversarial_synthesis disabled by configuration")
        if request.cleaned_tenant() != self._deps.tenant_id:
            raise ValueError("adversarial request tenant does not match the runtime")
        if (request.collection or self._deps.collection) != self._deps.collection:
            raise ValueError("adversarial request collection does not match the runtime")
        previous_steps = tuple(checkpoint.to_phase_output() for checkpoint in previous_checkpoints)
        context = await self._content_for_phase(request, previous_steps=previous_steps)
        metadata = {
            **dict(request.metadata),
            "tenant_id": self._deps.tenant_id,
            "subject_id": self._deps.subject_id,
            "collection": request.collection or self._deps.collection,
            "run_id": run_id,
        }
        # Provenance is propagated exclusively from the canonical retrieval phase.
        for key in ("evidence", "citations", "trace_id"):
            metadata[key] = (
                previous_steps[0].metadata.get(key)
                if previous_steps
                else None
                if key == "trace_id"
                else []
            )
        if phase is AdversarialPhase.CHALLENGE:
            metadata["contrarian"] = _contrarian_metadata(query=request.query, context=context)
        if phase is AdversarialPhase.PRESENT and not previous_steps:
            retrieval = await self._retrieve_context(request)
            if retrieval["context"]:
                context = retrieval["context"]
            metadata.update(
                {
                    "retrieval_origin": retrieval["origin"],
                    "evidence": retrieval["evidence"],
                    "citations": retrieval["citations"],
                    "trace_id": retrieval.get("trace_id"),
                }
            )
        metadata["evidence"] = _evidence_records(metadata.get("evidence"))
        agent = _agent_for_phase(phase, self._provider_callable(phase))
        return await agent.run(
            query=request.query,
            content=context,
            previous_steps=previous_steps,
            metadata=metadata,
        )

    async def _content_for_phase(
        self,
        request: AdversarialRuntimeRequest,
        *,
        previous_steps: Sequence[AdversarialPhaseOutput],
    ) -> str:
        if previous_steps:
            previous_content: object = previous_steps[-1].content
            if previous_content:
                if not isinstance(previous_content, str):
                    raise ValueError("adversarial phase content must be a string")
                return previous_content

        request_context: object = request.context
        if not isinstance(request_context, str):
            raise ValueError("adversarial request context must be a string")
        cleaned_context = request_context.strip()
        if cleaned_context:
            return cleaned_context

        request_query: object = request.query
        if not isinstance(request_query, str):
            raise ValueError("adversarial request query must be a string")
        return request_query.strip()

    async def _retrieve_context(self, request: AdversarialRuntimeRequest) -> dict[str, Any]:
        service = self._deps.retrieval_factory(
            config=self._deps.config,
            pool=self._deps.db_pool,
            policy_service=self._deps.policy_service,
        )
        try:
            result = await service.retrieve(
                RetrievalServiceRequest(
                    query=request.query,
                    tenant_id=self._deps.tenant_id,
                    collection=request.collection or self._deps.collection,
                    subject=SubjectContext(
                        subject_id=self._deps.subject_id,
                        allowed_tenant_ids=(self._deps.tenant_id,),
                    ),
                    explain=True,
                )
            )
        finally:
            close = getattr(service, "close", None)
            if callable(close):
                closed = close()
                if inspect.isawaitable(closed):
                    await closed
        metadata = dict(getattr(result, "metadata", {}) or {})
        evidence = metadata.get("evidence") or []
        citations = metadata.get("citations") or []
        context = _context_from_results(getattr(result, "results", ()))
        return {
            "origin": "canonical_retrieval_service",
            "context": context,
            "evidence": evidence,
            "citations": citations,
            "trace_id": metadata.get("trace_id"),
        }

    def _provider_callable(
        self, phase: AdversarialPhase
    ) -> Callable[[AdversarialPhaseInput], Awaitable[Mapping[str, Any]]]:
        async def call(phase_input: AdversarialPhaseInput) -> Mapping[str, Any]:
            prompt = _phase_prompt(phase_input)
            prompt_bytes = len(prompt.encode("utf-8"))
            if prompt_bytes > self._deps.config.rag_adversarial_prompt_max_bytes:
                raise ValueError("adversarial prompt exceeds configured byte budget")
            provider = self._deps.provider_factory(
                config=self._deps.config,
                tenant_id=self._deps.tenant_id,
            )
            try:
                generated = await _generate_with_provider(
                    provider,
                    prompt=prompt,
                    tenant_id=self._deps.tenant_id,
                    context=(),
                    invocation_id=_phase_invocation_id(
                        phase=phase,
                        run_id=str(phase_input.metadata.get("run_id") or ""),
                        tenant_id=self._deps.tenant_id,
                        subject_id=self._deps.subject_id,
                        collection=str(
                            phase_input.metadata.get("collection") or self._deps.collection
                        ),
                    ),
                )
            finally:
                close = getattr(provider, "close", None)
                if callable(close):
                    closed = close()
                    if inspect.isawaitable(closed):
                        await closed
            parsed = _parse_provider_output(generated)
            parsed_metadata = dict(parsed.get("metadata", {}))
            claimed = {
                key: parsed_metadata.pop(key)
                for key in ("evidence", "citations", "trace_id", "contrarian")
                if key in parsed_metadata
            }
            if claimed:
                parsed_metadata["model_claimed_provenance"] = claimed
            parsed_metadata.update(
                {
                    "source": "configured_llm_provider",
                    "phase": phase.value,
                    "tenant_id": self._deps.tenant_id,
                    "prompt_bytes": prompt_bytes,
                    "prompt_limit_bytes": self._deps.config.rag_adversarial_prompt_max_bytes,
                }
            )
            for key in ("evidence", "citations", "trace_id"):
                parsed_metadata[key] = phase_input.metadata.get(key)
            if phase is AdversarialPhase.CHALLENGE:
                parsed_metadata["contrarian"] = phase_input.metadata.get("contrarian")
            _validate_claim_references(parsed_metadata)
            return {"content": str(parsed["content"]), "metadata": parsed_metadata}

        return call


def build_dashboard_adversarial_executor(
    *,
    config: RAGConfig,
    tenant_id: str,
    collection: str = "general",
    pool: Any | None = None,
    subject_id: str = "system",
    policy_service: Any | None = None,
    provider_factory: ProviderFactory = create_llm_provider,
    retrieval_factory: RetrievalFactory = CanonicalRetrievalService,
    metadata: Mapping[str, Any] | None = None,
) -> DashboardAdversarialExecutor:
    if metadata and metadata.get("llm_provider_factory") is not None:
        provider_factory = metadata["llm_provider_factory"]
    return DashboardAdversarialExecutor(
        DashboardAdversarialRuntimeDeps(
            config=config,
            tenant_id=tenant_id,
            subject_id=subject_id,
            db_pool=pool,
            policy_service=policy_service,
            collection=collection,
            provider_factory=provider_factory,
            retrieval_factory=retrieval_factory,
        )
    )


def _agent_for_phase(phase: AdversarialPhase, callable_agent: Any) -> AdversarialAgentProtocol:
    if phase is AdversarialPhase.PRESENT:
        return PresenterAgent(callable_agent)
    if phase is AdversarialPhase.CHALLENGE:
        return ChallengerAgent(callable_agent)
    if phase is AdversarialPhase.BRIDGE:
        return BridgerAgent(callable_agent)
    return SynthesizerAgent(callable_agent)


async def _generate_with_provider(
    provider: Any,
    *,
    prompt: str,
    tenant_id: str,
    context: Sequence[str],
    invocation_id: str | None = None,
) -> str:
    generate = getattr(provider, "generate", None)
    if callable(generate):
        kwargs: dict[str, Any] = {"tenant_id": tenant_id, "context": context}
        if invocation_id and _provider_accepts_invocation_id(provider, generate):
            kwargs["invocation_id"] = invocation_id
        response = generate(prompt, **kwargs)
        if inspect.isawaitable(response):
            response = await response
        if not isinstance(response, str) or not response.strip():
            raise ValueError("adversarial provider returned an empty or invalid response")
        return response
    stream_generate = getattr(provider, "stream_generate", None)
    if callable(stream_generate):
        stream = stream_generate(query=prompt, tenant_id=tenant_id)
        if inspect.isawaitable(stream):
            stream = await stream
        parts: list[str] = []
        async for token in stream:
            if not isinstance(token, str):
                raise ValueError("adversarial provider returned an invalid stream token")
            parts.append(token)
        return "".join(parts)
    raise RuntimeError("adversarial provider does not implement generate")


def _phase_invocation_id(
    *,
    phase: AdversarialPhase,
    run_id: str,
    tenant_id: str,
    subject_id: str,
    collection: str,
) -> str:
    payload = {
        "collection": collection,
        "phase": phase.value,
        "run_id": run_id,
        "subject_id": subject_id,
        "tenant_id": tenant_id,
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return f"adversarial:{digest}"


def _provider_accepts_invocation_id(provider: Any, generate: Callable[..., Any]) -> bool:
    if bool(getattr(provider, "__supports_budget_invocations__", False)):
        return True
    if bool(getattr(provider, "supports_budget_invocations", False)):
        return True
    try:
        signature = inspect.signature(generate)
    except (TypeError, ValueError):
        return False
    return any(
        parameter.name == "invocation_id" or parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )


def _parse_provider_output(generated: str) -> dict[str, Any]:
    text = generated.strip()
    if not text:
        raise RuntimeError("adversarial provider returned empty output")
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return {"content": text, "metadata": {}}
    if not isinstance(value, Mapping):
        raise RuntimeError("adversarial provider returned malformed JSON output")
    content = value.get("content") or value.get("answer") or value.get("text")
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("adversarial provider JSON output is missing content")
    metadata = value.get("metadata", {})
    return {
        "content": content.strip(),
        "metadata": dict(metadata) if isinstance(metadata, Mapping) else {},
    }


def _validate_claim_references(metadata: dict[str, Any]) -> None:
    evidence = _evidence_records(metadata.get("evidence"))
    known_ids = {
        str(item[key])
        for item in evidence
        if isinstance(item, Mapping)
        for key in ("evidence_id", "occurrence_id", "citation_id", "chunk_id", "document_id")
        if item.get(key)
    }
    claims = metadata.get("claims") or []
    if not isinstance(claims, list):
        raise ValueError("adversarial claims must be a list")
    for claim in claims:
        if not isinstance(claim, Mapping):
            continue
        references = claim.get("evidence_ids", [])
        if not isinstance(references, list) or any(
            not isinstance(ref, str) or ref not in known_ids for ref in references
        ):
            raise ValueError("adversarial claim references evidence outside retrieved context")


def _evidence_records(value: object) -> list[dict[str, Any]]:
    if value is None:
        return []
    if isinstance(value, Mapping):
        records = []
        for key, item in value.items():
            if not isinstance(item, Mapping):
                raise ValueError("adversarial evidence must contain evidence records")
            records.append({"evidence_id": str(key), **dict(item)})
        return records
    if isinstance(value, (list, tuple)) and all(isinstance(item, Mapping) for item in value):
        return [dict(item) for item in value]
    raise ValueError("adversarial evidence must be a mapping or list of records")


def _phase_prompt(phase_input: AdversarialPhaseInput) -> str:
    # The latest phase output is already the current content. Earlier phases
    # contribute only their output, never their recursively growing input/audit.
    previous = [
        {"phase": step.phase.value, "role": step.role, "content": step.content}
        for step in phase_input.previous_steps[:-1]
    ]
    evidence = [
        {
            key: record[key]
            for key in (
                "evidence_id",
                "document_id",
                "chunk_id",
                "occurrence_id",
                "citation_label",
                "span_offsets",
            )
            if record.get(key) is not None
        }
        for record in _evidence_records(phase_input.metadata.get("evidence"))
    ]
    citations = [
        {
            key: item[key]
            for key in ("label", "citation_id", "document_id", "chunk_id", "occurrence_id")
            if item.get(key) is not None
        }
        for item in (phase_input.metadata.get("citations") or [])
        if isinstance(item, Mapping)
    ]
    payload = {
        "protocol": "present_challenge_bridge_synthesize",
        "phase": phase_input.phase.value,
        "role": phase_input.role,
        "query": phase_input.query,
        "content": phase_input.content,
        "previous_steps": previous,
        "metadata": {
            "tenant_id": phase_input.metadata.get("tenant_id"),
            "collection": phase_input.metadata.get("collection"),
            "evidence": evidence,
            "citations": citations,
            "contrarian": phase_input.metadata.get("contrarian"),
        },
        "output_contract": {
            "content": "required natural language phase output",
            "metadata": {
                "claims": "optional list; only include claims grounded in supplied observations",
                "evidence": "optional list of evidence observations used",
                "counterarguments": "optional list for challenge output",
                "uncertainty": "optional list of explicit uncertainty notes",
            },
        },
    }
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def _contrarian_metadata(*, query: str, context: str) -> dict[str, Any]:
    contrarian = ContrarianAgent()
    weights = contrarian.weights()
    return {
        "agent_id": contrarian.agent_id,
        "weight": weights.agent_weight,
        "locked_weight": weights.locked,
        "always_shown": weights.always_show,
        "challenge_seed": contrarian.challenge(query, context=context),
    }


def _context_from_results(results: Sequence[Any]) -> str:
    parts: list[str] = []
    for item in results:
        content = getattr(item, "content", None) or getattr(item, "text", None)
        if content is None and isinstance(item, Mapping):
            content = item.get("content") or item.get("text")
        if isinstance(content, str) and content.strip():
            parts.append(content.strip())
    return "\n\n".join(parts)


__all__ = [
    "DashboardAdversarialExecutor",
    "DashboardAdversarialRuntimeDeps",
    "build_dashboard_adversarial_executor",
]

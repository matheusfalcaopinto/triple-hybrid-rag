from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import pytest

from triple_hybrid_rag.agents.adversarial import AdversarialPhase, AdversarialPhaseInput
from triple_hybrid_rag.agents.adversarial_runtime import (
    AdversarialRuntimeError,
    AdversarialRuntimeRequest,
    AdversarialSynthesisRuntime,
)
from triple_hybrid_rag.agents.tool_registry import ToolCategory, ToolRegistry
from triple_hybrid_rag.config import RAGConfig


def _enabled_config(**overrides: Any) -> RAGConfig:
    values = {
        "rag_adversarial_synthesis_enabled": True,
        "rag_runtime_max_agent_steps": 4,
        "rag_runtime_max_llm_calls": 4,
        **overrides,
    }
    return RAGConfig(_env_file=None, **values)


async def test_runtime_fails_explicitly_when_flag_disabled() -> None:
    calls: list[str] = []

    def fake_llm(phase_input: AdversarialPhaseInput) -> str:
        calls.append(phase_input.phase.value)
        return "unused"

    runtime = AdversarialSynthesisRuntime(
        config=RAGConfig(_env_file=None, rag_adversarial_synthesis_enabled=False),
        phase_callable=fake_llm,
    )

    with pytest.raises(AdversarialRuntimeError, match="disabled"):
        await runtime.run(AdversarialRuntimeRequest(query="Q", tenant_id="tenant-a"))

    assert calls == []


async def test_runtime_requires_real_callable_for_every_phase() -> None:
    runtime = AdversarialSynthesisRuntime(config=_enabled_config())

    with pytest.raises(AdversarialRuntimeError, match="requires real callables"):
        await runtime.run(AdversarialRuntimeRequest(query="Q", tenant_id="tenant-a"))


async def test_runtime_accepts_per_phase_callables_keyed_by_enum_or_value() -> None:
    def fake_llm(phase_input: AdversarialPhaseInput) -> str:
        return f"{phase_input.phase.value}:{phase_input.content}"

    runtime = AdversarialSynthesisRuntime(
        config=_enabled_config(),
        phase_callables={
            AdversarialPhase.PRESENT: fake_llm,
            "challenge": fake_llm,
            AdversarialPhase.BRIDGE: fake_llm,
            "synthesize": fake_llm,
        },
    )

    result = await runtime.run(AdversarialRuntimeRequest(query="Q", tenant_id="tenant-a"))

    assert [step.phase for step in result.steps] == list(AdversarialPhase)


async def test_runtime_preserves_tenant_context_evidence_and_separates_outcome_records() -> None:
    calls: list[tuple[str, str, str | None, int]] = []

    async def fake_llm(phase_input: AdversarialPhaseInput) -> Mapping[str, Any]:
        calls.append(
            (
                phase_input.phase.value,
                phase_input.metadata["tenant_id"],
                phase_input.metadata["collection"],
                len(phase_input.previous_steps),
            )
        )
        metadata: dict[str, Any] = {}
        if phase_input.phase is AdversarialPhase.PRESENT:
            metadata["claims"] = [{"text": "alpha is supported", "evidence_ids": ["ev-1"]}]
            metadata["evidence"] = [
                {"evidence_id": "ev-1", "document_id": "doc-1", "tenant_id": "tenant-a"}
            ]
        if phase_input.phase is AdversarialPhase.CHALLENGE:
            metadata["counterarguments"] = [
                {"text": "alpha may be incomplete", "evidence_ids": ["ev-1"]}
            ]
        if phase_input.phase is AdversarialPhase.SYNTHESIZE:
            metadata["uncertainty"] = [{"text": "confidence depends on ev-1 only"}]
        return {"content": f"{phase_input.phase.value}:{phase_input.content}", "metadata": metadata}

    runtime = AdversarialSynthesisRuntime(config=_enabled_config(), phase_callable=fake_llm)
    result = await runtime.run(
        AdversarialRuntimeRequest(
            query="Explain alpha",
            tenant_id="tenant-a",
            collection="general",
            context="retrieved context",
            evidence=[{"evidence_id": "ev-0", "document_id": "doc-0"}],
            metadata={"request_id": "req-1"},
            session_id="session-1",
        )
    )

    assert calls == [
        ("present", "tenant-a", "general", 0),
        ("challenge", "tenant-a", "general", 1),
        ("bridge", "tenant-a", "general", 2),
        ("synthesize", "tenant-a", "general", 3),
    ]
    assert result.answer.startswith("synthesize:")
    assert result.claims == (
        {"text": "alpha is supported", "evidence_ids": ["ev-1"], "phase": "present"},
    )
    assert {item["evidence_id"] for item in result.evidence} == {"ev-0", "ev-1"}
    assert result.counterarguments == (
        {"text": "alpha may be incomplete", "evidence_ids": ["ev-1"], "phase": "challenge"},
    )
    assert result.uncertainty == (
        {"text": "confidence depends on ev-1 only", "phase": "synthesize"},
    )
    assert result.metadata["tenant_id"] == "tenant-a"
    assert result.metadata["verified"] is False
    assert result.metadata["observed_evidence_count"] == 2
    assert [checkpoint.phase for checkpoint in result.checkpoints] == list(AdversarialPhase)
    json.dumps(result.to_dict())


async def test_runtime_adds_uncertainty_when_no_observations_exist() -> None:
    def fake_llm(phase_input: AdversarialPhaseInput) -> str:
        return f"{phase_input.phase.value}:{phase_input.content}"

    runtime = AdversarialSynthesisRuntime(config=_enabled_config(), phase_callable=fake_llm)

    result = await runtime.run(AdversarialRuntimeRequest(query="Q", tenant_id="tenant-a"))

    assert result.evidence == ()
    assert result.uncertainty == (
        {
            "kind": "no_observations",
            "message": "No evidence observations were supplied or produced; claims are unverified.",
        },
    )
    assert result.metadata["verified"] is False


async def test_runtime_resume_skips_completed_phase_without_repeating_effects() -> None:
    calls: list[str] = []

    def fake_llm(phase_input: AdversarialPhaseInput) -> str:
        calls.append(phase_input.phase.value)
        return f"{phase_input.phase.value}:{phase_input.content}"

    runtime = AdversarialSynthesisRuntime(config=_enabled_config(), phase_callable=fake_llm)
    first = await runtime.run(AdversarialRuntimeRequest(query="Q", tenant_id="tenant-a"))
    calls.clear()

    resumed = await runtime.run(
        AdversarialRuntimeRequest(query="Q", tenant_id="tenant-a"),
        resume_from=[first.checkpoints[0].to_dict()],
    )

    assert calls == ["challenge", "bridge", "synthesize"]
    assert resumed.metadata["resumed_phase_count"] == 1
    assert resumed.steps[0].content == first.steps[0].content


@pytest.mark.parametrize("changed", ["tenant", "query", "collection", "configuration"])
async def test_runtime_rejects_checkpoint_for_different_request(changed: str) -> None:
    calls: list[str] = []
    config = _enabled_config()

    def phase(phase_input: AdversarialPhaseInput) -> str:
        calls.append(phase_input.phase.value)
        return "completed"

    request = AdversarialRuntimeRequest(query="Alpha", tenant_id="tenant-a", collection="docs")
    first = await AdversarialSynthesisRuntime(config=config, phase_callable=phase).run(request)
    calls.clear()
    if changed == "configuration":
        config = config.model_copy(update={"rag_ollama_model": "changed"})
    else:
        request = AdversarialRuntimeRequest(
            query="Changed" if changed == "query" else "Alpha",
            tenant_id="tenant-b" if changed == "tenant" else "tenant-a",
            collection="private" if changed == "collection" else "docs",
        )
    with pytest.raises(AdversarialRuntimeError, match="checkpoint request/configuration mismatch"):
        await AdversarialSynthesisRuntime(config=config, phase_callable=phase).run(
            request, resume_from=first.checkpoints[:1]
        )
    assert calls == []


async def test_runtime_resume_does_not_repeat_retrieval() -> None:
    retrieval_calls: list[str] = []

    def retrieve(request: AdversarialRuntimeRequest) -> dict[str, str]:
        retrieval_calls.append(request.query)
        return {"context": "evidence"}

    runtime = AdversarialSynthesisRuntime(
        config=_enabled_config(), phase_callable=lambda _: "completed", retrieval_callable=retrieve
    )
    request = AdversarialRuntimeRequest(query="Alpha", tenant_id="tenant-a")
    first = await runtime.run(request)
    await runtime.run(request, resume_from=first.checkpoints[:1])
    assert retrieval_calls == ["Alpha"]


async def test_runtime_enforces_phase_budget_from_config() -> None:
    def fake_llm(phase_input: AdversarialPhaseInput) -> str:
        return f"{phase_input.phase.value}:{phase_input.content}"

    runtime = AdversarialSynthesisRuntime(
        config=_enabled_config(rag_runtime_max_llm_calls=2),
        phase_callable=fake_llm,
    )

    with pytest.raises(AdversarialRuntimeError, match="rag_runtime_max_llm_calls"):
        await runtime.run(AdversarialRuntimeRequest(query="Q", tenant_id="tenant-a"))


async def test_runtime_can_seed_context_from_tool_registry_retrieval_tool() -> None:
    registry = ToolRegistry()
    registry.register(
        name="retrieve_context",
        description="retrieve context",
        category=ToolCategory.RETRIEVAL,
        parameters_schema={"type": "object", "properties": {"query": {"type": "string"}}},
        handler=lambda query: {"context": f"retrieved:{query}"},
    )
    seen_inputs: list[str] = []

    def fake_llm(phase_input: AdversarialPhaseInput) -> str:
        if phase_input.phase is AdversarialPhase.PRESENT:
            seen_inputs.append(phase_input.content)
        return f"{phase_input.phase.value}:{phase_input.content}"

    runtime = AdversarialSynthesisRuntime(
        config=_enabled_config(),
        phase_callable=fake_llm,
        tool_registry=registry,
        retrieval_tool_name="retrieve_context",
    )

    await runtime.run(AdversarialRuntimeRequest(query="alpha", tenant_id="tenant-a"))

    assert seen_inputs == ["retrieved:alpha"]

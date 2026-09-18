from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from triple_hybrid_rag.agents.adversarial import (
    AdversarialPhase,
    AdversarialPhaseInput,
    AdversarialSynthesisProtocol,
    BridgerAgent,
    ChallengerAgent,
    PresenterAgent,
    SynthesizerAgent,
)
from triple_hybrid_rag.config import RAGConfig


async def test_protocol_runs_present_challenge_bridge_synthesize_trace_order() -> None:
    def fake_llm(phase_input: AdversarialPhaseInput) -> str:
        return f"{phase_input.phase.value}:{phase_input.content}"

    protocol = AdversarialSynthesisProtocol(
        presenter=PresenterAgent(fake_llm),
        challenger=ChallengerAgent(fake_llm),
        bridger=BridgerAgent(fake_llm),
        synthesizer=SynthesizerAgent(fake_llm),
    )

    result = await protocol.run("What is the safest answer?", "Use evidence first.")

    assert [step.phase for step in result.steps] == [
        AdversarialPhase.PRESENT,
        AdversarialPhase.CHALLENGE,
        AdversarialPhase.BRIDGE,
        AdversarialPhase.SYNTHESIZE,
    ]
    assert [step.role for step in result.steps] == [
        "presenter",
        "challenger",
        "bridger",
        "synthesizer",
    ]
    assert result.answer == result.steps[-1].content
    assert result.metadata == {
        "protocol": "present_challenge_bridge_synthesize",
        "phase_count": 4,
        "success": True,
        "failed_phases": [],
    }
    assert result.to_dict()["steps"][0]["phase"] == "present"


async def test_protocol_default_agents_fail_without_synthetic_template_content() -> None:
    protocol = AdversarialSynthesisProtocol()

    result = await protocol.run("What is the safest answer?", "Use evidence first.")

    assert [step.phase for step in result.steps] == [
        AdversarialPhase.PRESENT,
        AdversarialPhase.CHALLENGE,
        AdversarialPhase.BRIDGE,
        AdversarialPhase.SYNTHESIZE,
    ]
    assert result.answer == ""
    assert result.metadata["success"] is False
    assert result.metadata["failed_phases"] == [
        "present",
        "challenge",
        "bridge",
        "synthesize",
    ]
    assert all(step.content == "" for step in result.steps)
    assert all(step.success is False for step in result.steps)
    assert all(step.metadata["source"] == "missing_callable" for step in result.steps)


async def test_fake_phase_callables_produce_deterministic_outputs_without_network() -> None:
    calls: list[tuple[str, str, int]] = []

    async def fake_agent(phase_input: AdversarialPhaseInput) -> Mapping[str, Any]:
        calls.append(
            (phase_input.phase.value, phase_input.content, len(phase_input.previous_steps))
        )
        return {
            "content": f"{phase_input.phase.value}:{phase_input.query}:{len(phase_input.previous_steps)}",
            "metadata": {"fake": True},
        }

    protocol = AdversarialSynthesisProtocol(
        presenter=PresenterAgent(fake_agent),
        challenger=ChallengerAgent(fake_agent),
        bridger=BridgerAgent(fake_agent),
        synthesizer=SynthesizerAgent(fake_agent),
    )

    result = await protocol.run("Question", "Context")

    assert [step.content for step in result.steps] == [
        "present:Question:0",
        "challenge:Question:1",
        "bridge:Question:2",
        "synthesize:Question:3",
    ]
    assert calls == [
        ("present", "Context", 0),
        ("challenge", "present:Question:0", 1),
        ("bridge", "challenge:Question:1", 2),
        ("synthesize", "bridge:Question:2", 3),
    ]
    assert all(step.metadata["fake"] is True for step in result.steps)


async def test_callable_text_output_is_accepted_as_injected_llm_seam() -> None:
    def fake_llm(phase_input: AdversarialPhaseInput) -> str:
        return f"llm-{phase_input.role}-{phase_input.content}"

    protocol = AdversarialSynthesisProtocol(presenter=PresenterAgent(fake_llm))

    result = await protocol.run("Summarize", "facts")

    presenter_step = result.steps[0]

    assert presenter_step.content == "llm-presenter-facts"
    assert presenter_step.metadata == {"source": "callable_text"}


def test_adversarial_synthesis_config_is_disabled_by_default_and_overridable() -> None:
    default_config = RAGConfig(_env_file=None)
    enabled_config = RAGConfig(_env_file=None, rag_adversarial_synthesis_enabled=True)

    assert default_config.rag_adversarial_synthesis_enabled is False
    assert enabled_config.rag_adversarial_synthesis_enabled is True


async def test_malformed_phase_output_falls_back_with_audit_metadata() -> None:
    def malformed_output(phase_input: AdversarialPhaseInput) -> Mapping[str, Any]:
        return {"phase": phase_input.phase.value, "metadata": {"ignored": True}}

    protocol = AdversarialSynthesisProtocol(presenter=PresenterAgent(malformed_output))

    result = await protocol.run("What changed?", "Initial context")
    presenter_step = result.steps[0]

    assert presenter_step.phase is AdversarialPhase.PRESENT
    assert presenter_step.role == "presenter"
    assert presenter_step.input == "Initial context"
    assert presenter_step.success is False
    assert presenter_step.metadata["source"] == "malformed_callable_output"
    assert presenter_step.metadata["error"] == "missing content"
    assert presenter_step.content == ""

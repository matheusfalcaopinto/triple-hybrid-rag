"""Deterministic adversarial synthesis protocol for agent collaboration.

The protocol executes four auditable phases:

- PRESENT: make the strongest initial answer.
- CHALLENGE: identify weaknesses, missing evidence, or counterarguments.
- BRIDGE: reconcile the presentation and challenge into constraints.
- SYNTHESIZE: produce a final answer from the bridged constraints.

All provider access is optional and injected. Importing this module never imports
LLM SDKs or opens network connections.
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Protocol, cast, override


class AdversarialPhase(str, Enum):
    """Ordered phases in the adversarial synthesis protocol."""

    PRESENT = "present"
    CHALLENGE = "challenge"
    BRIDGE = "bridge"
    SYNTHESIZE = "synthesize"


@dataclass(frozen=True)
class AdversarialPhaseInput:
    """Input passed to one adversarial phase callable."""

    phase: AdversarialPhase
    role: str
    query: str
    content: str
    previous_steps: tuple[AdversarialPhaseOutput, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AdversarialPhaseOutput:
    """Structured, auditable output from one adversarial phase."""

    phase: AdversarialPhase
    role: str
    input: str
    content: str
    metadata: Mapping[str, Any] = field(default_factory=dict)
    success: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic JSON-compatible representation."""

        return {
            "phase": self.phase.value,
            "role": self.role,
            "input": self.input,
            "content": self.content,
            "metadata": dict(self.metadata),
            "success": self.success,
        }


@dataclass(frozen=True)
class AdversarialSynthesisResult:
    """Final adversarial synthesis result and complete protocol trace."""

    query: str
    answer: str
    steps: tuple[AdversarialPhaseOutput, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic JSON-compatible representation."""

        return {
            "query": self.query,
            "answer": self.answer,
            "steps": [step.to_dict() for step in self.steps],
            "metadata": dict(self.metadata),
        }


type AgentOutput = str | Mapping[str, Any] | AdversarialPhaseOutput | None
type AgentCallable = Callable[[AdversarialPhaseInput], AgentOutput | Awaitable[AgentOutput]]


class AdversarialAgentProtocol(Protocol):
    """Structural protocol for injectable adversarial phase agents."""

    role: str
    phase: AdversarialPhase

    async def run(
        self,
        *,
        query: str,
        content: str,
        previous_steps: Sequence[AdversarialPhaseOutput] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> AdversarialPhaseOutput:
        """Run one adversarial phase."""
        ...


class BaseAdversarialAgent:
    """Base class for deterministic adversarial protocol agents."""

    role: str = "adversarial_agent"
    phase: AdversarialPhase = AdversarialPhase.PRESENT

    def __init__(self, callable_agent: AgentCallable | None = None) -> None:
        self._callable_agent: AgentCallable | None = callable_agent

    async def run(
        self,
        *,
        query: str,
        content: str,
        previous_steps: Sequence[AdversarialPhaseOutput] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> AdversarialPhaseOutput:
        """Run the phase and coerce callable output into a stable shape."""

        phase_input = AdversarialPhaseInput(
            phase=self.phase,
            role=self.role,
            query=query,
            content=content,
            previous_steps=tuple(previous_steps),
            metadata=dict(metadata or {}),
        )
        if self._callable_agent is None:
            return self._fallback_output(phase_input, reason="deterministic_default")

        try:
            raw_output = self._callable_agent(phase_input)
            if inspect.isawaitable(raw_output):
                raw_output = await raw_output
        except Exception as exc:
            return self._fallback_output(phase_input, reason="callable_error", error=str(exc))

        return _coerce_phase_output(raw_output, phase_input, self._fallback_output)

    def _fallback_output(
        self,
        phase_input: AdversarialPhaseInput,
        *,
        reason: str,
        error: str | None = None,
    ) -> AdversarialPhaseOutput:
        metadata: dict[str, Any] = {
            "source": reason,
            "previous_step_count": len(phase_input.previous_steps),
        }
        if error is not None:
            metadata["error"] = error[:500]
        return AdversarialPhaseOutput(
            phase=self.phase,
            role=self.role,
            input=phase_input.content,
            content=self._default_content(phase_input),
            metadata=metadata,
            success=error is None,
        )

    def _default_content(self, phase_input: AdversarialPhaseInput) -> str:
        del phase_input
        raise NotImplementedError


class PresenterAgent(BaseAdversarialAgent):
    """PRESENT phase agent that drafts the strongest initial answer."""

    role: str = "presenter"
    phase: AdversarialPhase = AdversarialPhase.PRESENT

    @override
    def _default_content(self, phase_input: AdversarialPhaseInput) -> str:
        return f"Initial position for '{phase_input.query}': {phase_input.content}".strip()


class ChallengerAgent(BaseAdversarialAgent):
    """CHALLENGE phase agent that audits weaknesses in the presentation."""

    role: str = "challenger"
    phase: AdversarialPhase = AdversarialPhase.CHALLENGE

    @override
    def _default_content(self, phase_input: AdversarialPhaseInput) -> str:
        return (
            "Challenge: verify assumptions, missing evidence, and edge cases in "
            f"the presented answer to '{phase_input.query}'."
        )


class BridgerAgent(BaseAdversarialAgent):
    """BRIDGE phase agent that reconciles presentation and challenge."""

    role: str = "bridger"
    phase: AdversarialPhase = AdversarialPhase.BRIDGE

    @override
    def _default_content(self, phase_input: AdversarialPhaseInput) -> str:
        return (
            "Bridge: keep claims supported by the presentation while addressing "
            f"the challenge constraints for '{phase_input.query}'."
        )


class SynthesizerAgent(BaseAdversarialAgent):
    """SYNTHESIZE phase agent that emits the final answer."""

    role: str = "synthesizer"
    phase: AdversarialPhase = AdversarialPhase.SYNTHESIZE

    @override
    def _default_content(self, phase_input: AdversarialPhaseInput) -> str:
        return f"Synthesis for '{phase_input.query}': {phase_input.content}".strip()


class AdversarialSynthesisProtocol:
    """Run PRESENT -> CHALLENGE -> BRIDGE -> SYNTHESIZE with audit trace."""

    def __init__(
        self,
        *,
        presenter: AdversarialAgentProtocol | None = None,
        challenger: AdversarialAgentProtocol | None = None,
        bridger: AdversarialAgentProtocol | None = None,
        synthesizer: AdversarialAgentProtocol | None = None,
    ) -> None:
        self._agents: tuple[AdversarialAgentProtocol, ...] = (
            presenter or PresenterAgent(),
            challenger or ChallengerAgent(),
            bridger or BridgerAgent(),
            synthesizer or SynthesizerAgent(),
        )

    async def run(
        self,
        query: str,
        context: str = "",
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> AdversarialSynthesisResult:
        """Execute the full adversarial synthesis protocol.

        Args:
            query: User question or synthesis objective.
            context: Optional retrieved context or draft answer.
            metadata: Safe caller-provided metadata copied into each phase input.

        Returns:
            A structured result with final answer and all phase outputs.
        """

        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("query is required")

        trace: list[AdversarialPhaseOutput] = []
        current_content = context.strip() or cleaned_query
        for agent in self._agents:
            step = await agent.run(
                query=cleaned_query,
                content=current_content,
                previous_steps=tuple(trace),
                metadata=metadata,
            )
            trace.append(step)
            current_content = step.content

        return AdversarialSynthesisResult(
            query=cleaned_query,
            answer=trace[-1].content,
            steps=tuple(trace),
            metadata={
                "protocol": "present_challenge_bridge_synthesize",
                "phase_count": len(trace),
            },
        )


def _coerce_phase_output(
    raw_output: AgentOutput,
    phase_input: AdversarialPhaseInput,
    fallback_factory: Callable[..., AdversarialPhaseOutput],
) -> AdversarialPhaseOutput:
    if isinstance(raw_output, AdversarialPhaseOutput):
        return replace(
            raw_output,
            phase=phase_input.phase,
            role=phase_input.role,
            input=phase_input.content,
            metadata={**dict(raw_output.metadata), "coerced": True},
        )
    if isinstance(raw_output, str) and raw_output.strip():
        return AdversarialPhaseOutput(
            phase=phase_input.phase,
            role=phase_input.role,
            input=phase_input.content,
            content=raw_output.strip(),
            metadata={"source": "callable_text"},
        )
    if isinstance(raw_output, Mapping):
        content = raw_output.get("content", raw_output.get("output", raw_output.get("text")))
        if isinstance(content, str) and content.strip():
            metadata = raw_output.get("metadata", {})
            return AdversarialPhaseOutput(
                phase=phase_input.phase,
                role=phase_input.role,
                input=phase_input.content,
                content=content.strip(),
                metadata={
                    **(dict(cast(Mapping[str, Any], metadata)) if isinstance(metadata, Mapping) else {}),
                    "source": "callable_mapping",
                },
                success=bool(raw_output.get("success", True)),
            )
    return fallback_factory(phase_input, reason="malformed_callable_output", error="missing content")


__all__ = [
    "AdversarialAgentProtocol",
    "AdversarialPhase",
    "AdversarialPhaseInput",
    "AdversarialPhaseOutput",
    "AdversarialSynthesisProtocol",
    "AdversarialSynthesisResult",
    "BridgerAgent",
    "ChallengerAgent",
    "PresenterAgent",
    "SynthesizerAgent",
]

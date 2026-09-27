from __future__ import annotations

from typing import ClassVar, Literal, override

from pydantic import BaseModel, ConfigDict, Field

Kind = Literal[
    "vad_start", "vad_stop", "segment", "commit", "ack", "tool_start",
    "tool_result", "media", "mark", "mark_ack", "clear", "end",
]


class ReplayError(Exception):
    reason: str

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)

    @override
    def __str__(self) -> str:
        return f"behavior replay: {self.reason}"


class Step(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True, strict=True)

    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    at_ms: int = Field(ge=0)
    after: tuple[str, ...] = ()
    kind: Kind
    text: str = ""
    expected: str = Field(min_length=1)
    reference_action: str | None = None


def validate_schedule(schedule: tuple[Step, ...]) -> None:
    if not schedule:
        raise ReplayError("zero steps or missing assertions")
    seen: dict[str, Step] = {}
    ancestors: dict[str, frozenset[str]] = {}
    ended = False
    previous_ms = -1
    for step in schedule:
        if ended or step.id in seen or step.at_ms < previous_ms:
            raise ReplayError("schedule order or identity corrupted")
        if len(step.after) != len(set(step.after)) or any(
            parent not in seen or seen[parent].at_ms > step.at_ms for parent in step.after
        ):
            raise ReplayError("happens-before dependency missing or out of order")
        required = {
            "vad_stop": "vad_start", "commit": "segment", "ack": "vad_stop",
            "tool_result": "tool_start", "mark": "media", "mark_ack": "mark",
            "clear": "mark", "end": "vad_start",
        }
        predecessor = required.get(step.kind)
        dependencies = frozenset(step.after).union(
            *(ancestors[parent] for parent in step.after)
        )
        if predecessor is not None and not any(
            seen[parent].kind == predecessor for parent in dependencies
        ):
            raise ReplayError(f"{step.kind} lacks causal predecessor")
        if seen and step.kind != "end" and not any(
            seen[parent].kind == "vad_start" for parent in dependencies
        ):
            raise ReplayError(f"{step.kind} lacks causal voice origin")
        if step.kind == "end" and dependencies != frozenset(seen):
            raise ReplayError("terminal event lacks causal predecessors")
        ancestors[step.id] = dependencies
        seen[step.id] = step
        previous_ms = step.at_ms
        ended = step.kind == "end"
    if not ended:
        raise ReplayError("schedule lacks termination")

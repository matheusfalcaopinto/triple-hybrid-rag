"""Local voice-call controls exposed as LLM tools."""

from __future__ import annotations

from typing import Any

from voice_agent.call_interaction import wait_for_user as _wait_for_user


async def wait_for_user(duration_seconds: int) -> dict[str, Any]:
    """Pause idle handling while keeping the call open for user input."""

    return _wait_for_user(duration_seconds)


TOOL_DEFINITION = {
    "name": "wait_for_user",
    "description": (
        "Wait silently for the caller for a bounded period while continuing to listen. "
        "Use only when the caller asks for time or needs to enter information."
    ),
    "parameters": {
        "duration_seconds": {
            "type": "integer",
            "description": (
                "Explicit wait duration from 1 to 120 seconds. "
                "Bounds are enforced by the handler."
            ),
        },
    },
    "required": ["duration_seconds"],
    "handler": wait_for_user,
}

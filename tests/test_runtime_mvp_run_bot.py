from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Literal, TypedDict, final
from unittest.mock import AsyncMock, Mock

import pytest
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.task import PipelineTask
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.websocket_service import WebsocketService
from runtime_turn_pipeline_providers import InertTransport
from runtime_turn_pipeline_twilio import create_observed_twilio_boundary

from voice_agent import bot as bot_module
from voice_agent.call_validation.scope import CallTestScope
from voice_agent.processors.call_continuation import CallContinuationCoordinator
from voice_agent.processors.output_lease_frames import (
    OutputLeaseGate,
    TTSInputLeaseGate,
    TTSOutputLeaseStamper,
)
from voice_agent.processors.runtime_frames import CallId, CallScope, RunId, StreamId
from voice_agent.processors.source_audio_cycles import SourceAudioCycleProcessor
from voice_agent.runtime_mvp_session import RuntimeMvpSession
from voice_agent.runtime_profiles import load_runtime_profile
from voice_agent.services.cycle_bound_cartesia_stt import CycleBoundCartesiaSTTService
from voice_agent.tools._crm_scope import ResolvedCrmScope
from voice_agent.tools._execution import ToolExecutionSession, bind_handler_provenance

type JsonValue = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]


class ToolFunction(TypedDict):
    name: str
    description: str
    parameters: dict[str, JsonValue]


class ToolDefinition(TypedDict):
    type: Literal["function"]
    function: ToolFunction


@pytest.mark.asyncio
async def test_run_bot_builds_candidate_only_for_explicit_session(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured_processors: list[list[FrameProcessor]] = []
    socket_connect = AsyncMock()

    @final
    class InertRunner:
        def __init__(self, *, handle_sigint: bool) -> None:
            self.handle_sigint: bool = handle_sigint

        async def run(self, _task: PipelineTask) -> None:
            return None

    def tool_definitions(
        *,
        crm_scope: ResolvedCrmScope | None,
        call_test_scope: CallTestScope | None = None,
        execution_session: ToolExecutionSession | None = None,
        allowlist: list[str] | None = None,
    ) -> list[ToolDefinition]:
        del crm_scope, call_test_scope, execution_session
        names = tuple(allowlist) if allowlist is not None else ("calculate",)
        return [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": "Offline tool boundary",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "required": [],
                    },
                },
            }
            for name in names
        ]

    def tool_handlers(
        *,
        crm_scope: ResolvedCrmScope | None,
        call_test_scope: CallTestScope | None,
        execution_session: ToolExecutionSession,
        continuation_coordinator: CallContinuationCoordinator,
        allowlist: list[str] | None,
    ) -> dict[str, Callable[[FunctionCallParams], Awaitable[None]]]:
        del crm_scope, call_test_scope, continuation_coordinator
        names = tuple(allowlist) if allowlist is not None else ("calculate",)

        async def inert_handler(_params: FunctionCallParams) -> None:
            return None

        bound_handler = bind_handler_provenance(inert_handler, execution_session)
        return {name: bound_handler for name in names}

    monkeypatch.setattr(bot_module, "PipelineRunner", InertRunner)
    monkeypatch.setattr(bot_module.SETTINGS, "recording_enabled", False)
    monkeypatch.setattr(bot_module.SETTINGS, "auto_save_call_summary", False)
    monkeypatch.setattr(bot_module.SETTINGS, "greeting_audio_enabled", False)
    monkeypatch.setattr(bot_module.SETTINGS, "parallel_context_prefetch", False)
    monkeypatch.setattr(bot_module.SETTINGS, "enable_latency_viz", False)
    monkeypatch.setattr(bot_module.SETTINGS, "call_events_dir", tmp_path)
    monkeypatch.setattr(OpenAILLMService, "create_client", Mock(return_value=None))
    monkeypatch.setattr(WebsocketService, "_websocket_connect", socket_connect)
    monkeypatch.setattr("voice_agent.tools.get_all_tools", tool_definitions)
    monkeypatch.setattr("voice_agent.tools.get_tool_handlers", tool_handlers)
    native_pipeline = bot_module.Pipeline

    def capture_pipeline(processors: Sequence[FrameProcessor]) -> Pipeline:
        captured_processors.append(list(processors))
        return native_pipeline(processors)

    monkeypatch.setattr(bot_module, "Pipeline", capture_pipeline)

    assert load_runtime_profile().profile_id == "baseline"
    await bot_module.run_bot(
        InertTransport(),
        call_sid="CA-TASK16-RUNBOT-BASELINE",
    )
    assert len(captured_processors) == 1
    assert not any(
        isinstance(processor, (
            CycleBoundCartesiaSTTService,
            SourceAudioCycleProcessor,
            TTSInputLeaseGate,
            TTSOutputLeaseStamper,
            OutputLeaseGate,
        ))
        for processor in captured_processors[0]
    )
    call_sid = "CA-TASK16-RUNBOT-CANDIDATE"
    session = RuntimeMvpSession(
        load_runtime_profile("mvp-core"),
        CallScope(RunId("offline"), CallId(call_sid), StreamId("MZ-RUNBOT-CANDIDATE")),
    )
    boundary = await create_observed_twilio_boundary(session)
    try:
        await bot_module.run_bot(
            boundary.transport,
            call_sid=call_sid,
            mvp_session=session,
        )
        assert len(captured_processors) == 2
        assert any(
            isinstance(processor, CycleBoundCartesiaSTTService)
            for processor in captured_processors[1]
        ), [type(processor).__name__ for processor in captured_processors[1]]
        assert any(
            isinstance(processor, SourceAudioCycleProcessor)
            for processor in captured_processors[1]
        )
        assert all(
            any(isinstance(processor, processor_type) for processor in captured_processors[1])
            for processor_type in (
                TTSInputLeaseGate,
                TTSOutputLeaseStamper,
                OutputLeaseGate,
            )
        )
        assert session.coordinator is None
        socket_connect.assert_not_awaited()
    finally:
        await boundary.transport.cleanup()

"""Exercise the actual latency pipeline factory with only network boundaries faked."""

from __future__ import annotations

import asyncio
import json
from copy import deepcopy

import httpx
import pytest
from pipecat.adapters.schemas.tools_schema import AdapterType
from pipecat.frames.frames import EndFrame, Frame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.websocket_service import WebsocketService
from websockets.protocol import State

from voice_agent import bot
from voice_agent.config import Settings
from voice_agent.processors.call_continuation import CallAwareLLMUserAggregator
from voice_agent.processors.latency_turn_stop import CorrelatedTurnStopStrategy
from voice_agent.services.cartesia_stt import CartesiaSTTService
from voice_agent.services.voice_startup import StartupCartesiaTTSService, VoiceStartupOverlap
from voice_agent.tools._execution import ToolExecutionSession, bind_handler_provenance
from voice_agent.tools.policy import ToolRuntimeContext


class _IsolatedSettings(Settings):
    @classmethod
    def settings_customise_sources(cls, settings_cls, init_settings, *args, **kwargs):
        return (init_settings,)


class _Endpoint(FrameProcessor):
    def __init__(self):
        super().__init__()
        self.cleaned = False

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)

    async def cleanup(self):
        await super().cleanup()
        self.cleaned = True


class _Transport:
    def __init__(self):
        self.incoming, self.outgoing = _Endpoint(), _Endpoint()

    def input(self):
        return self.incoming

    def output(self):
        return self.outgoing


class _CartesiaSocket:
    def __init__(self):
        self.state = State.OPEN
        self.messages: asyncio.Queue[str | None] = asyncio.Queue()
        self.close_count = 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        message = await self.messages.get()
        if message is None:
            raise StopAsyncIteration
        return message

    async def send(self, message):
        if message == "close":
            await self.messages.put(json.dumps({"type": "done"}))

    async def close(self):
        self.close_count += 1
        self.state = State.CLOSED
        await self.messages.put(None)


def _processors(pipeline):
    for processor in pipeline.processors:
        if isinstance(processor, Pipeline):
            yield from _processors(processor)
        else:
            yield processor


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("parallel", "correlated", "aggregation", "buffer_ms", "service_tier"),
    [
        (False, False, "token", 100, "auto"),
        (True, True, "token", 50, "fast"),
        (False, True, "sentence", 100, "default"),
        (True, False, "token", 0, "fast"),
    ],
)
async def test_real_factory_preserves_contract_and_applies_independent_latency_flags(
    monkeypatch, tmp_path, parallel, correlated, aggregation, buffer_ms, service_tier,
):
    prompt = tmp_path / "selected-prompt.md"
    prompt.write_text("Keep this explicitly selected instruction.", encoding="utf-8")
    settings = _IsolatedSettings(
        _env_file=None,
        openai_api_key="offline-only",
        openai_base_url="https://api.openai.com/v1",
        openai_model="gpt-6-luna",
        openai_max_output_tokens=4096,
        llm_service_tier=service_tier,
        cartesia_api_key="offline-only",
        cartesia_voice_id="selected-voice",
        cartesia_stt_model="ink-whisper",
        cartesia_tts_model="sonic-3.5",
        tts_provider="cartesia",
        custom_prompt_file=str(prompt),
        latency_parallel_startup=parallel,
        latency_correlated_turns=correlated,
        latency_playback_telemetry=True,
        vad_min_silence_ms=250,
        cartesia_stt_ttfs_p99_latency=1.5,
        cartesia_text_aggregation_mode=aggregation,
        cartesia_max_buffer_delay_ms=buffer_ms,
        recording_enabled=False,
        enable_latency_viz=False,
        call_events_dir=str(tmp_path / "calls"),
        latency_metrics_jsonl=str(tmp_path / "latency.jsonl"),
        stt_diagnostic_capture_dir="",
    )
    monkeypatch.setattr(bot, "SETTINGS", settings)
    sockets = {"stt": _CartesiaSocket(), "tts": _CartesiaSocket()}
    entered = {"stt": asyncio.Event(), "tts": asyncio.Event()}
    connection_order = []

    async def connect(_service, uri, **_kwargs):
        name = "stt" if "/stt/" in uri else "tts"
        connection_order.append(f"{name}:start")
        entered[name].set()
        if parallel:
            other = "tts" if name == "stt" else "stt"
            await asyncio.wait_for(entered[other].wait(), 2)
        connection_order.append(f"{name}:ready")
        return sockets[name]

    async def forbid_http(*_args, **_kwargs):
        raise AssertionError("Startup must not call the LLM or another HTTP provider")

    monkeypatch.setattr(WebsocketService, "_websocket_connect", connect)
    monkeypatch.setattr(httpx.AsyncClient, "send", forbid_http)
    tools = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": f"Preserve {name} exactly.",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        }
        for name in ("get_customer_facts", "get_pending_tasks")
    ]
    original_tools = deepcopy(tools)
    call_sid = "CA-OFFLINE-LATENCY-WIRING"
    session = ToolExecutionSession.from_runtime_context(ToolRuntimeContext(), call_sid=call_sid)

    async def tool_handler(_params):
        raise AssertionError("Startup must not invoke a tool")

    handler = bind_handler_provenance(tool_handler, session)
    transport = _Transport()
    task = None
    runner = None
    try:
        task, audio_buffer, context = await bot.create_bot_pipeline(
            transport,
            call_sid=call_sid,
            tools=tools,
            tool_handlers={
                "get_customer_facts": handler,
                "get_pending_tasks": handler,
                "not_exposed": handler,
            },
            execution_session=session,
            enable_prefetch=False,
            crm_scope=None,
        )
        processors = list(_processors(task.pipeline))
        stt = next(item for item in processors if isinstance(item, CartesiaSTTService))
        tts = next(item for item in processors if isinstance(item, CartesiaTTSService))
        llm = next(item for item in processors if isinstance(item, bot.OpenAILLMService))
        user = next(item for item in processors if isinstance(item, CallAwareLLMUserAggregator))
        overlap = [item for item in processors if isinstance(item, VoiceStartupOverlap)]
        assert isinstance(tts, StartupCartesiaTTSService) is parallel
        assert len(overlap) == int(parallel)
        if parallel:
            assert processors.index(overlap[0]) + 1 == processors.index(stt)
        assert any(
            isinstance(strategy, CorrelatedTurnStopStrategy)
            for strategy in user._user_turn_controller.user_turn_strategies.stop
        ) is correlated
        assert llm._settings.model == settings.openai_model
        if service_tier == "auto":
            assert "service_tier" not in llm._settings.extra
        else:
            assert llm._settings.extra["service_tier"] == service_tier
        assert stt._settings.model == settings.cartesia_stt_model
        assert tts._settings.model == settings.cartesia_tts_model
        assert tts._settings.voice == settings.cartesia_voice_id
        assert tts._max_buffer_delay_ms == (buffer_ms if aggregation == "token" else 0)
        assert context.tools.custom_tools[AdapterType.OPENAI] == original_tools
        assert tools == original_tools
        assert all(llm.has_function(name) for name in ("get_customer_facts", "get_pending_tasks"))
        assert not llm.has_function("not_exposed")
        assert "Keep this explicitly selected instruction." in context.messages[0]["content"]
        assert audio_buffer is None

        log_path = tmp_path / "calls" / f"{call_sid}.jsonl"
        rows = [json.loads(line) for line in log_path.read_text().splitlines()]
        config = next(row for row in rows if row["event"] == "latency_config")
        assert config["parallel_startup"] is parallel
        assert config["correlated_turns"] is correlated
        # A configured flag cannot claim playback evidence for this inert
        # transport; only the active instrumented Twilio transport provides it.
        assert config["playback_telemetry"] is False
        assert config["vad_stop_ms"] == 250
        assert config["stt_ttfs_p99_seconds"] == 1.5
        assert config["tts_buffer_ms"] == (buffer_ms if aggregation == "token" else None)
        assert config["prompt_file"] == prompt.name
        assert config["llm_model"] == settings.openai_model

        started = asyncio.Event()

        @task.event_handler("on_pipeline_started")
        async def on_started(_task, _frame):
            started.set()

        errors = []

        @task.event_handler("on_pipeline_error")
        async def on_error(_task, frame):
            errors.append(frame)

        runner = asyncio.create_task(PipelineRunner(handle_sigint=False).run(task))
        await asyncio.wait_for(started.wait(), 5)
        assert connection_order.count("stt:start") == 1
        assert connection_order.count("tts:start") == 1
        assert stt._receive_task is not None and tts._receive_task is not None
        if parallel:
            assert connection_order.index("tts:start") < connection_order.index("stt:ready")
        else:
            assert connection_order == ["stt:start", "stt:ready", "tts:start", "tts:ready"]
        await task.queue_frame(EndFrame())
        await asyncio.wait_for(runner, 5)
        assert errors == []
        assert all(socket.close_count == 1 for socket in sockets.values())
        assert transport.incoming.cleaned and transport.outgoing.cleaned
        assert not getattr(task, bot.INTERACTION_ATTR).is_active
        assert stt._receive_task is None and tts._receive_task is None
    finally:
        if runner is not None and not runner.done():
            await task.cancel()
            await asyncio.wait_for(runner, 5)
        elif task is not None and runner is None:
            await task.cleanup()
        if task is not None:
            getattr(task, bot.CALL_EVENTS_ATTR).close("offline_test_finished")
        session.close()

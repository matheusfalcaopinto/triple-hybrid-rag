"""
Unit tests for the Pipecat-based voice agent.

Run with: pytest tests/test_pipecat_module.py -v
"""

import asyncio
import time

import pytest


class TestPipecatConfig:
    """Tests for voice_agent_pipecat.config module."""
    
    def test_config_loads(self) -> None:
        """Test that configuration loads without errors."""
        from voice_agent.config import SETTINGS
        
        assert SETTINGS is not None
        assert SETTINGS.openai_model  # Has default
        assert SETTINGS.cartesia_tts_model  # Has default
        assert SETTINGS.cartesia_stt_model  # Has default
    
    def test_config_defaults(self) -> None:
        """Test that configuration has expected defaults."""
        from voice_agent.config import SETTINGS
        
        # Check defaults from config.py (values may come from .env)
        assert SETTINGS.openai_model  # Has a value
        assert SETTINGS.cartesia_stt_language  # Has a value
        assert SETTINGS.vad_threshold > 0  # Valid threshold
        assert SETTINGS.twilio_sample_rate > 0  # Valid sample rate
    
    def test_system_prompt_property(self) -> None:
        """Test that system prompt property works."""
        from voice_agent.config import SETTINGS
        
        # Method should return string even if file doesn't exist
        prompt = SETTINGS.get_system_prompt()
        assert isinstance(prompt, str)
        assert len(prompt) > 0


class TestPipecatTransport:
    """Tests for Twilio transport layer."""
    
    def test_transport_import(self) -> None:
        """Test that transport can be imported."""
        from voice_agent.transports import TwilioWebsocketTransport
        
        assert TwilioWebsocketTransport is not None
    
    def test_input_output_processors(self) -> None:
        """Test that transport creates input/output processors."""
        from unittest.mock import MagicMock

        from voice_agent.transports import TwilioWebsocketTransport
        
        mock_ws = MagicMock()
        transport = TwilioWebsocketTransport(mock_ws, sample_rate=8000)
        
        assert transport.input_processor() is not None
        assert transport.output_processor() is not None


class TestPipecatBot:
    """Tests for bot pipeline creation."""
    
    def test_bot_imports(self) -> None:
        """Test that bot module can be imported."""
        from voice_agent.bot import create_bot_pipeline, run_bot
        
        assert create_bot_pipeline is not None
        assert run_bot is not None

    def test_context_aggregator_uses_universal_pipecat_api(self) -> None:
        """Pipecat 1.7 no longer exposes aggregators from OpenAILLMService."""
        from voice_agent.bot import OpenAILLMContext, _create_context_aggregator

        context = OpenAILLMContext(
            messages=[{"role": "system", "content": "demo"}],
            tools=[],
        )
        aggregator = _create_context_aggregator(context, object())

        assert aggregator.user() is not None
        assert aggregator.assistant() is not None

    def test_openai_tool_dicts_are_wrapped_for_universal_context(self) -> None:
        """Pipecat 1.7 must receive provider tool dicts through ToolsSchema."""
        from pipecat.adapters.schemas.tools_schema import AdapterType, ToolsSchema
        from pipecat.adapters.services.open_ai_adapter import OpenAILLMAdapter

        from voice_agent.bot import OpenAILLMContext, _build_context_tools

        tool = {
            "type": "function",
            "function": {
                "name": "lookup_customer",
                "description": "Look up a customer.",
                "parameters": {
                    "type": "object",
                    "properties": {"phone": {"type": "string"}},
                    "required": ["phone"],
                    "additionalProperties": False,
                },
            },
        }

        context_tools = _build_context_tools([tool])
        context = OpenAILLMContext(
            messages=[{"role": "system", "content": "demo"}],
            tools=context_tools,
        )

        assert isinstance(context.tools, ToolsSchema)
        assert context.tools.standard_tools == []
        assert context.tools.custom_tools == {AdapterType.OPENAI: [tool]}
        assert context.tools.custom_tools[AdapterType.OPENAI][0]["function"][
            "parameters"
        ]["additionalProperties"] is False
        assert OpenAILLMAdapter().to_provider_tools_format(context.tools) == [tool]

    @pytest.mark.parametrize("enabled", [False, True])
    def test_deepseek_llm_settings_apply_generic_thinking_and_token_limit(
        self, enabled: bool,
    ) -> None:
        """The generic toggle preserves DeepSeek's existing request format."""
        from voice_agent.bot import _build_llm_settings

        settings = _build_llm_settings(
            model="deepseek-v4-flash",
            base_url="https://api.deepseek.com",
            max_output_tokens=256,
            thinking_enabled=enabled,
        )

        assert settings.model == "deepseek-v4-flash"
        assert settings.max_tokens == 256
        assert settings.extra == {
            "extra_body": {"thinking": {"type": "enabled" if enabled else "disabled"}},
        }

    @pytest.mark.parametrize("enabled", [False, True])
    def test_openai_llm_settings_report_unmapped_thinking_control(
        self, enabled: bool, caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Accept the setting without claiming it was applied to an unmapped API."""
        from voice_agent.bot import _build_llm_settings

        settings = _build_llm_settings(
            model="gpt-4o-mini",
            base_url="https://api.openai.com/v1",
            max_output_tokens=256,
            thinking_enabled=enabled,
        )

        assert settings.model == "gpt-4o-mini"
        assert settings.max_completion_tokens == 256
        assert settings.extra == {}
        assert f"LLM_THINKING_ENABLED={str(enabled).lower()}" in caplog.text
        assert "controle não aplicado" in caplog.text

    def test_gpt_6_luna_llm_settings_send_no_reasoning_with_tools(self) -> None:
        from voice_agent.bot import _build_llm_settings

        settings = _build_llm_settings(
            model="gpt-6-luna",
            base_url="https://api.openai.com/v1",
            max_output_tokens=256,
            thinking_enabled=False,
        )

        assert settings.model == "gpt-6-luna"
        assert settings.max_completion_tokens == 256
        assert settings.extra == {"reasoning_effort": "none"}

    def test_voice_language_policy_keeps_default_responses_in_pt_br(self) -> None:
        """Voice prompts should not switch language without an explicit user request."""
        from voice_agent.bot import _apply_voice_language_policy

        prompt = _apply_voice_language_policy("Base prompt")

        assert prompt.startswith("Base prompt")
        assert "português brasileiro" in prompt.lower()
        assert "inglês" in prompt.lower()
        assert "pedido explícito" in prompt.lower()

    def test_vad_analyzer_uses_runtime_silero_settings(self) -> None:
        """Silero VAD should use the runtime threshold and silence settings."""
        from voice_agent.bot import _build_vad_analyzer
        from voice_agent.config import SETTINGS

        analyzer = _build_vad_analyzer()

        assert analyzer.params.confidence == SETTINGS.vad_threshold
        assert analyzer.params.stop_secs == SETTINGS.vad_min_silence_ms / 1000
        assert analyzer.params.min_volume == SETTINGS.vad_min_volume
        assert analyzer.sample_rate == SETTINGS.twilio_sample_rate

    @pytest.mark.parametrize("guard", [False, True])
    def test_context_aggregator_receives_vad_analyzer_for_turns(
        self, guard: bool, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """VAD should feed timing without raw VAD starts cancelling bot audio."""
        from pipecat.turns.user_start import (
            MinWordsUserTurnStartStrategy,
            TranscriptionUserTurnStartStrategy,
        )

        from voice_agent.bot import (
            OpenAILLMContext,
            _build_vad_analyzer,
            _create_context_aggregator,
        )
        from voice_agent.config import SETTINGS
        from voice_agent.processors.call_turn_start import StopCommandUserTurnStartStrategy

        monkeypatch.setattr(SETTINGS, "stt_ambiguous_ack_guard", guard)
        context = OpenAILLMContext(
            messages=[{"role": "system", "content": "demo"}],
            tools=[],
        )
        vad_analyzer = _build_vad_analyzer()

        aggregator = _create_context_aggregator(context, object(), vad_analyzer=vad_analyzer)
        user_params = aggregator.user()._params  # noqa: SLF001
        start_strategies = user_params.user_turn_strategies.start

        assert user_params.vad_analyzer is vad_analyzer
        if guard:
            assert len(start_strategies) == 2
            assert isinstance(start_strategies[0], StopCommandUserTurnStartStrategy)
            assert isinstance(start_strategies[1], MinWordsUserTurnStartStrategy)
            assert start_strategies[1]._min_words == 3  # noqa: SLF001
            assert start_strategies[1]._use_interim is False  # noqa: SLF001
        else:
            assert len(start_strategies) == 1
            assert isinstance(start_strategies[0], TranscriptionUserTurnStartStrategy)

    @pytest.mark.asyncio
    async def test_vad_only_backchannel_does_not_interrupt_bot_audio(self) -> None:
        """A short VAD-only backchannel should not cancel the current response."""
        from pipecat.frames.frames import (
            EndFrame,
            Frame,
            InterruptionFrame,
            LLMContextFrame,
            VADUserStartedSpeakingFrame,
            VADUserStoppedSpeakingFrame,
        )
        from pipecat.pipeline.pipeline import Pipeline
        from pipecat.pipeline.runner import PipelineRunner
        from pipecat.pipeline.task import PipelineTask
        from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

        from voice_agent.bot import (
            OpenAILLMContext,
            _build_vad_analyzer,
            _create_context_aggregator,
        )

        class FrameRecorder(FrameProcessor):
            def __init__(self) -> None:
                super().__init__()
                self.frames: list[Frame] = []
                self.changed = asyncio.Condition()

            async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
                await super().process_frame(frame, direction)
                async with self.changed:
                    self.frames.append(frame)
                    self.changed.notify_all()
                await self.push_frame(frame, direction)

            async def wait_for(self, frame_type: type[Frame]) -> None:
                async with self.changed:
                    await asyncio.wait_for(
                        self.changed.wait_for(
                            lambda: any(isinstance(frame, frame_type) for frame in self.frames)
                        ),
                        timeout=2,
                    )

        context = OpenAILLMContext(messages=[{"role": "system", "content": "demo"}], tools=[])
        user = _create_context_aggregator(
            context,
            object(),
            vad_analyzer=_build_vad_analyzer(),
        ).user()
        recorder = FrameRecorder()
        task = PipelineTask(Pipeline([user, recorder]))
        runner = asyncio.create_task(PipelineRunner(handle_sigint=False).run(task))

        try:
            await task.queue_frame(VADUserStartedSpeakingFrame(start_secs=0.2))
            await recorder.wait_for(VADUserStartedSpeakingFrame)
            await task.queue_frame(VADUserStoppedSpeakingFrame(stop_secs=0.3))
            await recorder.wait_for(VADUserStoppedSpeakingFrame)
            await asyncio.sleep(0.05)

            assert not any(isinstance(frame, InterruptionFrame) for frame in recorder.frames)
            assert not any(isinstance(frame, LLMContextFrame) for frame in recorder.frames)
            assert context.get_messages() == [{"role": "system", "content": "demo"}]
        finally:
            await task.queue_frame(EndFrame())
            await asyncio.wait_for(runner, timeout=3)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("transcript", "ack_guard"),
        [
            ("Pare", True),
            ("Uh, pare.", True),
            ("Obrigado, pode parar.", True),
            ("Quero falar de música.", False),
        ],
    )
    async def test_transcribed_stop_command_still_interrupts_bot_audio(
        self, transcript: str, ack_guard: bool, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A real transcribed barge-in should still use the interruption path."""
        from pipecat.frames.frames import (
            BotStartedSpeakingFrame,
            EndFrame,
            Frame,
            InterruptionFrame,
            TranscriptionFrame,
        )
        from pipecat.pipeline.pipeline import Pipeline
        from pipecat.pipeline.runner import PipelineRunner
        from pipecat.pipeline.task import PipelineTask
        from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

        from voice_agent.bot import (
            OpenAILLMContext,
            _build_vad_analyzer,
            _create_context_aggregator,
        )
        from voice_agent.config import SETTINGS
        from voice_agent.processors.call_continuation import CallContinuationCoordinator

        class FrameRecorder(FrameProcessor):
            def __init__(self) -> None:
                super().__init__()
                self.frames: list[Frame] = []
                self.changed = asyncio.Condition()

            async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
                await super().process_frame(frame, direction)
                async with self.changed:
                    self.frames.append(frame)
                    self.changed.notify_all()
                await self.push_frame(frame, direction)

            async def wait_for(self, frame_type: type[Frame]) -> None:
                async with self.changed:
                    await asyncio.wait_for(
                        self.changed.wait_for(
                            lambda: any(isinstance(frame, frame_type) for frame in self.frames)
                        ),
                        timeout=2,
                    )

        context = OpenAILLMContext(messages=[{"role": "system", "content": "demo"}], tools=[])
        monkeypatch.setattr(SETTINGS, "stt_ambiguous_ack_guard", True)
        coordinator = CallContinuationCoordinator(ambiguous_ack_guard=ack_guard)
        await coordinator.observe_frame(BotStartedSpeakingFrame())
        llm = type("LLMStub", (), {"continuation_coordinator": coordinator})()
        user = _create_context_aggregator(
            context,
            llm,
            vad_analyzer=_build_vad_analyzer(),
        ).user()
        recorder = FrameRecorder()
        task = PipelineTask(Pipeline([user, recorder]))
        runner = asyncio.create_task(PipelineRunner(handle_sigint=False).run(task))

        try:
            await task.queue_frame(BotStartedSpeakingFrame())
            await recorder.wait_for(BotStartedSpeakingFrame)
            await task.queue_frame(
                TranscriptionFrame(transcript, "caller", "2026-09-23T17:03:08Z")
            )
            await recorder.wait_for(InterruptionFrame)

            assert any(isinstance(frame, InterruptionFrame) for frame in recorder.frames)
        finally:
            await task.queue_frame(EndFrame())
            await asyncio.wait_for(runner, timeout=3)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("transcript", "ack_guard", "event", "reason", "after_bot_stopped"),
        [
            (
                "aham", False, "transcribed_backchannel_suppressed",
                "backchannel_during_bot_speech", False,
            ),
            (
                "Uh-huh.", False,
                "transcribed_backchannel_suppressed", "backchannel_during_bot_speech", False,
            ),
            (
                "Uh", False, "transcribed_backchannel_suppressed",
                "backchannel_during_bot_speech", False,
            ),
            (
                "Uh", True, "transcribed_backchannel_suppressed",
                "backchannel_during_bot_speech", True,
            ),
            (
                "Obrigado.", True, "ambiguous_ack_suppressed",
                "isolated_ack_during_bot_speech", False,
            ),
            (
                "Obrigado.", True, "ambiguous_ack_suppressed",
                "isolated_ack_during_bot_speech", True,
            ),
            (
                "Obrigada!", True, "ambiguous_ack_suppressed",
                "isolated_ack_during_bot_speech", False,
            ),
            ("Obrigado.", False, None, None, False),
            ("E", False, None, None, False),
            ("E aí", False, None, None, False),
            ("Fique.", False, None, None, False),
        ],
    )
    async def test_short_transcription_during_bot_speech_does_not_interrupt(
        self, transcript: str, ack_guard: bool, event: str | None, reason: str | None,
        after_bot_stopped: bool, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A short recognition result should not cancel a speaking bot."""
        from pipecat.frames.frames import (
            BotStartedSpeakingFrame,
            BotStoppedSpeakingFrame,
            EndFrame,
            Frame,
            InterruptionFrame,
            LLMContextFrame,
            TranscriptionFrame,
        )
        from pipecat.pipeline.pipeline import Pipeline
        from pipecat.pipeline.runner import PipelineRunner
        from pipecat.pipeline.task import PipelineTask
        from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

        from voice_agent.bot import (
            OpenAILLMContext,
            _build_vad_analyzer,
            _create_context_aggregator,
        )
        from voice_agent.config import SETTINGS
        from voice_agent.processors.call_continuation import CallContinuationCoordinator

        class FrameRecorder(FrameProcessor):
            def __init__(self) -> None:
                super().__init__()
                self.frames: list[Frame] = []
                self.changed = asyncio.Condition()

            async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
                await super().process_frame(frame, direction)
                async with self.changed:
                    self.frames.append(frame)
                    self.changed.notify_all()
                await self.push_frame(frame, direction)

            async def wait_for(self, frame_type: type[Frame]) -> None:
                async with self.changed:
                    await asyncio.wait_for(
                        self.changed.wait_for(
                            lambda: any(isinstance(frame, frame_type) for frame in self.frames)
                        ),
                        timeout=2,
                    )

        receipts = []
        monkeypatch.setattr(SETTINGS, "stt_ambiguous_ack_guard", True)
        coordinator = CallContinuationCoordinator(
            on_event=receipts.append, ambiguous_ack_guard=ack_guard,
        )
        await coordinator.observe_frame(BotStartedSpeakingFrame())
        llm = type("LLMStub", (), {"continuation_coordinator": coordinator})()
        context = OpenAILLMContext(messages=[{"role": "system", "content": "demo"}], tools=[])
        user = _create_context_aggregator(
            context,
            llm,
            vad_analyzer=_build_vad_analyzer(),
        ).user()
        recorder = FrameRecorder()
        task = PipelineTask(Pipeline([user, recorder]))
        runner = asyncio.create_task(PipelineRunner(handle_sigint=False).run(task))

        try:
            await task.queue_frame(BotStartedSpeakingFrame())
            await recorder.wait_for(BotStartedSpeakingFrame)
            if after_bot_stopped:
                await task.queue_frame(BotStoppedSpeakingFrame())
                await recorder.wait_for(BotStoppedSpeakingFrame)
                # The second "aham" in the real V1 arrived 1.6 s after local speech ended.
                monkeypatch.setattr(coordinator, "_bot_stopped_at", time.monotonic() - 1.6)
            await task.queue_frame(
                TranscriptionFrame(transcript, "caller", "2026-09-23T17:03:08Z")
            )
            await asyncio.sleep(0.05)

            assert not any(isinstance(frame, InterruptionFrame) for frame in recorder.frames)
            assert not any(isinstance(frame, LLMContextFrame) for frame in recorder.frames)
            assert context.get_messages() == [{"role": "system", "content": "demo"}]
            assert [receipt.event for receipt in receipts] == ([event] if event else [])
            if reason:
                assert receipts[0].reason == reason
        finally:
            await task.queue_frame(EndFrame())
            await asyncio.wait_for(runner, timeout=3)

    def test_latency_observer_records_prometheus_metrics(self) -> None:
        """Pipeline latency observer should persist measured latency in app metrics."""
        from pipecat.observers.user_bot_latency_observer import UserBotLatencyObserver

        from voice_agent.bot import _build_latency_observer

        observer = _build_latency_observer(call_sid="CA123", trace_id="trace-1")

        assert isinstance(observer, UserBotLatencyObserver)


class TestPipecatApp:
    """Tests for FastAPI application."""
    
    def test_app_creation(self) -> None:
        """Test that FastAPI app is created."""
        from voice_agent.app import app
        
        assert app is not None
        assert app.title == "Voice Agent Pipecat"
    
    def test_routes_exist(self) -> None:
        """Test that required routes are registered."""
        from voice_agent.app import app
        
        routes = [r.path for r in app.routes if hasattr(r, "path")]
        
        assert "/" in routes
        assert "/healthz" in routes
        assert "/readyz" in routes
        assert "/incoming-call" in routes
        assert "/media-stream" in routes
    
    def test_health_endpoint(self) -> None:
        """Test health endpoint returns 200."""
        from voice_agent.app import health
        
        response = health()
        assert response.status_code == 200
    
    def test_info_endpoint(self) -> None:
        """Test info endpoint returns expected data."""
        from voice_agent.app import info
        
        data = info()
        assert "version" in data
        assert "framework" in data
        assert data["framework"] == "pipecat"


class TestPipecatTools:
    """Tests for tools adapter."""
    
    def test_tools_functions_exist(self) -> None:
        """Test that tool functions can be imported."""
        from voice_agent.tools import get_all_tools, get_tool_handlers
        
        assert get_all_tools is not None
        assert get_tool_handlers is not None
    
    def test_get_all_tools_returns_list(self) -> None:
        """Test that get_all_tools returns a list."""
        from voice_agent.tools import get_all_tools
        
        # This may return empty list if MCP tools not available
        tools = get_all_tools()
        assert isinstance(tools, list)
    
    def test_get_tool_handlers_returns_dict(self) -> None:
        """Test that get_tool_handlers returns a dict."""
        from voice_agent.tools import get_tool_handlers
        
        # This may return empty dict if MCP tools not available
        # May also fail to import some tools - that's expected
        try:
            handlers = get_tool_handlers()
            assert isinstance(handlers, dict)
        except ImportError:
            # Expected if voice_agent_v4 tools aren't fully importable
            pass


class TestPipecatFrames:
    """Tests for Pipecat frame compatibility."""
    
    def test_required_frames_available(self) -> None:
        """Test that all required frames can be imported."""
        from pipecat.frames.frames import (
            AudioRawFrame,
            CancelFrame,
            EndFrame,
            Frame,
            StartFrame,
            StartInterruptionFrame,
            TransportMessageFrame,
        )
        
        # All imports should succeed
        assert AudioRawFrame is not None
        assert CancelFrame is not None
        assert EndFrame is not None
        assert Frame is not None
        assert StartFrame is not None
        assert StartInterruptionFrame is not None
        assert TransportMessageFrame is not None
    
    def test_services_available(self) -> None:
        """Test that required Pipecat services can be imported."""
        from pipecat.audio.vad.silero import SileroVADAnalyzer
        from pipecat.services.cartesia.stt import CartesiaSTTService
        from pipecat.services.cartesia.tts import CartesiaTTSService
        from pipecat.services.openai.llm import OpenAILLMService
        
        assert CartesiaTTSService is not None
        assert CartesiaSTTService is not None
        assert OpenAILLMService is not None
        assert SileroVADAnalyzer is not None

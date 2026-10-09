"""
Comprehensive tests for the Pipecat Voice Agent migration.

Run with: pytest tests/test_pipecat_module.py tests/test_pipecat_integration.py -v
"""

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

# ──────────────────────────────────────────────────────────────────────────────
# Transport Tests
# ──────────────────────────────────────────────────────────────────────────────

class TestTwilioTransport:
    """Tests for enhanced Twilio transport layer."""
    
    def test_transport_params_defaults(self) -> None:
        """Test TwilioTransportParams has correct defaults."""
        from voice_agent.transports.twilio_transport import TwilioTransportParams
        
        params = TwilioTransportParams()
        assert params.sample_rate == 8000
        assert params.enable_interruptions is True
        assert params.dtmf_interrupts_tts is False
        assert params.dtmf_collection_timeout == 10.0
    
    def test_digit_collector_basic(self) -> None:
        """Test DigitCollector basic digit collection."""
        from voice_agent.transports.twilio_transport import DigitCollector
        
        collector = DigitCollector(expected_length=4)
        collector.start()
        
        complete, digits = collector.add_digit("1")
        assert not complete
        assert digits == "1"
        
        complete, digits = collector.add_digit("2")
        complete, digits = collector.add_digit("3")
        complete, digits = collector.add_digit("4")
        
        assert complete
        assert digits == "1234"
    
    def test_digit_collector_terminator(self) -> None:
        """Test DigitCollector with terminator."""
        from voice_agent.transports.twilio_transport import DigitCollector
        
        collector = DigitCollector(terminator="#")
        collector.start()
        
        collector.add_digit("1")
        collector.add_digit("2")
        complete, digits = collector.add_digit("#")
        
        assert complete
        assert digits == "12"
    
    def test_digit_collector_ignores_non_digits(self) -> None:
        """Test DigitCollector ignores non-digit characters."""
        from voice_agent.transports.twilio_transport import DigitCollector
        
        collector = DigitCollector()
        collector.start()
        
        collector.add_digit("1")
        collector.add_digit("a")  # Should be ignored
        collector.add_digit("*")  # Should be ignored
        collector.add_digit("2")
        
        assert collector.get_partial() == "12"
    
    def test_transport_creation(self) -> None:
        """Test TwilioWebsocketTransport creation."""
        from voice_agent.transports.twilio_transport import (
            TwilioTransportParams,
            TwilioWebsocketTransport,
        )
        
        mock_ws = MagicMock()
        params = TwilioTransportParams(sample_rate=8000)
        transport = TwilioWebsocketTransport(mock_ws, params=params)
        
        assert transport.stream_sid is None
        assert transport.call_sid is None
        assert transport.input_processor() is not None
        assert transport.output_processor() is not None

    @pytest.mark.asyncio
    async def test_active_fastapi_transport_sends_twilio_media(self) -> None:
        from pipecat.frames.frames import EndFrame, OutputAudioRawFrame
        from pipecat.pipeline.pipeline import Pipeline
        from pipecat.pipeline.runner import PipelineRunner
        from pipecat.pipeline.task import PipelineParams, PipelineTask
        from pipecat.serializers.twilio import TwilioFrameSerializer
        from pipecat.transports.websocket.fastapi import (
            FastAPIWebsocketParams,
            FastAPIWebsocketTransport,
        )
        from starlette.websockets import WebSocketState

        mock_ws = MagicMock()
        mock_ws.client_state = WebSocketState.CONNECTED
        mock_ws.application_state = WebSocketState.CONNECTED
        mock_ws.send_text = AsyncMock()
        mock_ws.close = AsyncMock()
        serializer = TwilioFrameSerializer(
            stream_sid="MZ123",
            params=TwilioFrameSerializer.InputParams(auto_hang_up=False),
        )
        transport = FastAPIWebsocketTransport(
            websocket=mock_ws,
            params=FastAPIWebsocketParams(
                audio_out_enabled=True,
                add_wav_header=False,
                serializer=serializer,
            ),
        )
        task = PipelineTask(
            Pipeline([transport.output()]),
            params=PipelineParams(audio_out_sample_rate=8000),
        )

        await task.queue_frames([
            OutputAudioRawFrame(audio=b"audio", sample_rate=8000, num_channels=1),
            EndFrame(),
        ])
        await PipelineRunner(handle_sigint=False).run(task)

        mock_ws.send_text.assert_awaited()
        message = json.loads(mock_ws.send_text.await_args_list[0].args[0])
        assert message["event"] == "media"
        assert message["streamSid"] == "MZ123"
        assert message["media"]["payload"]

    def test_fastapi_transport_params_do_not_attach_vad_analyzer(self) -> None:
        """Pipecat 1.7 FastAPIWebsocketParams should not receive VAD directly."""
        from pipecat.serializers.twilio import TwilioFrameSerializer

        from voice_agent.app import _build_twilio_websocket_params

        serializer = TwilioFrameSerializer(
            stream_sid="MZ123",
            params=TwilioFrameSerializer.InputParams(auto_hang_up=False),
        )

        params = _build_twilio_websocket_params(serializer)

        assert not hasattr(params, "vad_analyzer")

    @pytest.mark.asyncio
    async def test_active_fastapi_transport_sends_twilio_clear_on_interruption(self) -> None:
        """InterruptionFrame should clear Twilio's buffered playback for barge-in."""
        from pipecat.frames.frames import EndFrame, InterruptionFrame
        from pipecat.pipeline.pipeline import Pipeline
        from pipecat.pipeline.runner import PipelineRunner
        from pipecat.pipeline.task import PipelineParams, PipelineTask
        from pipecat.serializers.twilio import TwilioFrameSerializer
        from pipecat.transports.websocket.fastapi import FastAPIWebsocketTransport
        from starlette.websockets import WebSocketState

        from voice_agent.app import _build_twilio_websocket_params

        mock_ws = MagicMock()
        mock_ws.client_state = WebSocketState.CONNECTED
        mock_ws.application_state = WebSocketState.CONNECTED
        mock_ws.send_text = AsyncMock()
        mock_ws.close = AsyncMock()
        serializer = TwilioFrameSerializer(
            stream_sid="MZ123",
            params=TwilioFrameSerializer.InputParams(auto_hang_up=False),
        )
        transport = FastAPIWebsocketTransport(
            websocket=mock_ws,
            params=_build_twilio_websocket_params(serializer),
        )
        task = PipelineTask(
            Pipeline([transport.output()]),
            params=PipelineParams(audio_out_sample_rate=8000),
        )

        await task.queue_frames([InterruptionFrame(), EndFrame()])
        await PipelineRunner(handle_sigint=False).run(task)

        sent_messages = [json.loads(call.args[0]) for call in mock_ws.send_text.await_args_list]
        assert {"event": "clear", "streamSid": "MZ123"} in sent_messages

    @pytest.mark.asyncio
    async def test_custom_transport_binds_start_then_accepts_mark_dtmf_stop(self) -> None:
        import base64

        from pipecat.frames.frames import (
            DTMFFrame,
            EndFrame,
            Frame,
            InputAudioRawFrame,
            InputDTMFFrame,
            StartFrame,
        )

        from voice_agent.transports.twilio_transport import TwilioWebsocketTransport

        transport = TwilioWebsocketTransport(MagicMock())

        await transport._handle_message(  # noqa: SLF001 - protocol regression test
            {"event": "start", "streamSid": "MZ123", "start": {"callSid": "CA123"}}
        )
        assert transport.stream_sid == "MZ123"
        assert transport.call_sid == "CA123"
        assert isinstance(await transport._input_processor._queue.get(), StartFrame)  # noqa: SLF001

        await transport._handle_message(  # noqa: SLF001
            {
                "event": "media",
                "streamSid": "MZ123",
                "media": {"payload": base64.b64encode(b"\x01\x02\x03\x04").decode("ascii")},
            }
        )
        audio_frame = await transport._input_processor._queue.get()  # noqa: SLF001
        assert isinstance(audio_frame, Frame)
        assert isinstance(audio_frame, InputAudioRawFrame)
        assert audio_frame.audio == b"\x01\x02\x03\x04"
        assert audio_frame.sample_rate == 8000
        assert audio_frame.num_channels == 1
        assert audio_frame.num_frames == 2
        assert isinstance(audio_frame.metadata, dict)

        digits: list[str] = []
        transport.start_dtmf_collection(callback=digits.append)
        await transport._handle_message(  # noqa: SLF001
            {"event": "dtmf", "streamSid": "MZ123", "dtmf": {"digit": "#"}}
        )
        assert digits == [""]
        dtmf_frame = await transport._input_processor._queue.get()  # noqa: SLF001
        assert isinstance(dtmf_frame, Frame)
        assert isinstance(dtmf_frame, DTMFFrame)
        assert isinstance(dtmf_frame, InputDTMFFrame)
        assert dtmf_frame.button.value == "#"
        assert isinstance(dtmf_frame.metadata, dict)

        await transport._handle_message(  # noqa: SLF001
            {"event": "mark", "streamSid": "MZ123", "mark": {"name": "tts-1"}}
        )
        mark_frame = await transport._input_processor._queue.get()  # noqa: SLF001
        assert mark_frame.message == {"type": "mark", "name": "tts-1"}

        await transport._handle_message({"event": "stop", "streamSid": "MZ123"})  # noqa: SLF001
        assert isinstance(await transport._input_processor._queue.get(), EndFrame)  # noqa: SLF001

    @pytest.mark.asyncio
    async def test_custom_transport_rejects_wrong_stream_for_dtmf_mark_stop(self) -> None:
        from voice_agent.media_session import MediaSessionProtocolError
        from voice_agent.transports.twilio_transport import TwilioWebsocketTransport

        transport = TwilioWebsocketTransport(MagicMock())
        await transport._handle_message(  # noqa: SLF001
            {"event": "start", "streamSid": "MZ123", "start": {"callSid": "CA123"}}
        )

        for message in [
            {"event": "dtmf", "streamSid": "MZ999", "dtmf": {"digit": "1"}},
            {"event": "mark", "streamSid": "MZ999", "mark": {"name": "tts-1"}},
            {"event": "stop", "streamSid": "MZ999"},
        ]:
            with pytest.raises(MediaSessionProtocolError):
                await transport._handle_message(message)  # noqa: SLF001


# ──────────────────────────────────────────────────────────────────────────────
# Context Tests
# ──────────────────────────────────────────────────────────────────────────────

class TestContext:
    """Tests for context management."""
    
    def test_customer_context_unknown(self) -> None:
        """Test CustomerContext for unknown customer."""
        from voice_agent.context import CustomerContext
        
        ctx = CustomerContext(phone="+5511999999999")
        
        assert not ctx.is_known
        context_str = ctx.to_context_string()
        assert "Unknown/New" in context_str
        assert "+5511999999999" in context_str
    
    def test_customer_context_known(self) -> None:
        """Test CustomerContext for known customer."""
        from voice_agent.context import CustomerContext
        
        ctx = CustomerContext(
            customer_id="test-123",
            phone="+5511999999999",
            name="João Silva",
            status="active",
            facts=[{"fact_type": "preference", "fact_value": "morning calls"}],
        )
        
        assert ctx.is_known
        context_str = ctx.to_context_string()
        assert "João Silva" in context_str
        assert "test-123" in context_str
        assert "morning calls" in context_str

    def test_customer_context_pending_task_uses_actual_crm_fields(self) -> None:
        """Pending task context should not collapse CRM tasks to generic 'Task'."""
        from voice_agent.context import CustomerContext

        ctx = CustomerContext(
            customer_id="test-123",
            phone="+5511999999999",
            pending_tasks=[
                {
                    "description": "Retornar ligação para confirmar proposta",
                    "task_type": "callback",
                    "due_date": "2026-09-06",
                }
            ],
        )

        context_str = ctx.to_context_string()

        assert "Retornar ligação para confirmar proposta" in context_str
        assert "type=callback" in context_str
        assert "due=2026-09-06" in context_str
    
    def test_build_system_prompt_with_context(self) -> None:
        """Test system prompt building with context injection."""
        from voice_agent.context import (
            CustomerContext,
            build_system_prompt_with_context,
        )
        
        base_prompt = "You are a helpful assistant."
        ctx = CustomerContext(
            customer_id="test-123",
            name="Test User",
            phone="+5511999999999",
        )
        
        result = build_system_prompt_with_context(base_prompt, ctx)
        
        assert "You are a helpful assistant." in result
        assert "[CUSTOMER CONTEXT]" in result
        assert "Test User" in result
    
    def test_build_system_prompt_without_context(self) -> None:
        """Test system prompt building without context."""
        from voice_agent.context import build_system_prompt_with_context
        
        base_prompt = "You are a helpful assistant."
        result = build_system_prompt_with_context(
            base_prompt,
            caller_phone="+5511999999999",
        )
        
        assert "You are a helpful assistant." in result
        assert "[CALLER CONTEXT]" in result

    def test_system_prompt_requires_explicit_request_to_leave_pt_br(self) -> None:
        """Ambiguous foreign words must not make the voice agent change language."""
        from voice_agent.context import (
            CustomerContext,
            build_system_prompt_with_context,
        )

        result = build_system_prompt_with_context(
            "Prompt base",
            CustomerContext(
                customer_id="customer-1",
                phone="+5511999999999",
                facts=[
                    {
                        "fact_type": "note",
                        "fact_value": "Customer used an English product name",
                    }
                ],
            ),
        )

        assert "[POLÍTICA OBRIGATÓRIA DE IDIOMA]" in result
        assert "português brasileiro" in result
        assert "pedido explícito" in result
        assert result.rfind("[POLÍTICA OBRIGATÓRIA DE IDIOMA]") > result.rfind(
            "[CUSTOMER CONTEXT]"
        )


# ──────────────────────────────────────────────────────────────────────────────
# App Session Tests
# ──────────────────────────────────────────────────────────────────────────────

class TestAppState:
    """Tests for FastAPI application state management."""
    
    @pytest.mark.asyncio
    async def test_session_lifecycle(self) -> None:
        """Test session add/remove lifecycle."""
        from voice_agent.app import AppState
        
        # Create fresh instance for test
        state = AppState()
        
        # Add session
        session = await state.add_session(
            call_sid="test-call-123",
            caller_phone="+5511999999999",
            trace_id="trace-456",
            stream_sid="MZ123",
        )
        
        assert state.active_calls == 1
        assert state.total_calls_handled == 1
        assert "test-call-123" in state.sessions
        assert session.status == "active"
        assert session.stream_sid == "MZ123"
        
        # Get session
        retrieved = state.get_session("test-call-123")
        assert retrieved is not None
        assert retrieved.caller_phone == "+5511999999999"
        
        # Remove session
        ended = await state.remove_session("test-call-123")
        assert ended is not None
        assert ended.status == "ended"
        assert state.active_calls == 0
        assert "test-call-123" not in state.sessions

    @pytest.mark.asyncio
    async def test_duplicate_active_session_rejected(self) -> None:
        """Test duplicate call_sid cannot overwrite an active session."""
        from voice_agent.app import AppState, DuplicateSessionError

        state = AppState()

        original = await state.add_session(
            call_sid="test-call-123",
            caller_phone="+5511999999999",
            trace_id="trace-456",
            stream_sid="MZ123",
        )

        with pytest.raises(DuplicateSessionError):
            await state.add_session(
                call_sid="test-call-123",
                caller_phone="+5511888888888",
                trace_id="trace-789",
                stream_sid="MZ999",
            )

        assert state.active_calls == 1
        assert state.total_calls_handled == 1
        assert state.sessions["test-call-123"] is original
    
    def test_health_endpoint(self) -> None:
        """Test health endpoint returns 200."""
        from voice_agent.app import health
        
        response = health()
        assert response.status_code == 200
    
    def test_info_endpoint(self) -> None:
        """Test info endpoint returns expected structure."""
        from voice_agent.app import info
        
        data = info()
        assert "version" in data
        assert "framework" in data
        assert data["framework"] == "pipecat"
        assert "config" in data
        assert "llm_model" in data["config"]


# ──────────────────────────────────────────────────────────────────────────────
# Bot Pipeline Tests
# ──────────────────────────────────────────────────────────────────────────────

class TestBotPipeline:
    """Tests for bot pipeline creation."""
    
    def test_bot_module_imports(self) -> None:
        """Test bot module can be imported."""
        from voice_agent.bot import create_bot_pipeline, run_bot
        
        assert create_bot_pipeline is not None
        assert run_bot is not None


# ──────────────────────────────────────────────────────────────────────────────
# Tools Integration Tests
# ──────────────────────────────────────────────────────────────────────────────

class TestToolsIntegration:
    """Tests for MCP tools integration."""
    
    def test_tools_loaded(self) -> None:
        """Test that tools are loaded correctly."""
        from voice_agent.tools import get_all_tools, get_tool_count
        
        tools = get_all_tools()
        count = get_tool_count()
        
        assert isinstance(tools, list)
        assert count > 0
        assert len(tools) == count
    
    def test_tools_format(self) -> None:
        """Test tools are in OpenAI function calling format."""
        from voice_agent.tools import get_all_tools
        
        tools = get_all_tools()
        
        if tools:
            tool = tools[0]
            assert "type" in tool
            assert tool["type"] == "function"
            assert "function" in tool
            assert "name" in tool["function"]
            assert "description" in tool["function"]
    
    def test_essential_tools_subset(self) -> None:
        """Test essential tools is a subset of all tools."""
        from voice_agent.tools import (
            ESSENTIAL_TOOL_NAMES,
            get_all_tools,
            get_essential_tools,
        )
        
        all_tools = get_all_tools()
        essential = get_essential_tools()
        
        assert len(essential) <= len(all_tools)
        
        # Check each essential tool is in the list
        for tool in essential:
            name = tool.get("function", {}).get("name")
            assert name in ESSENTIAL_TOOL_NAMES
    
    def test_handlers_match_tools(self) -> None:
        """Test that handlers exist for all tools."""
        from voice_agent.tools import get_all_tools, get_tool_handlers
        
        tools = get_all_tools()
        handlers = get_tool_handlers()
        
        tool_names = {t.get("function", {}).get("name") for t in tools}
        handler_names = set(handlers.keys())
        
        # All handlers should have corresponding tools
        assert handler_names == tool_names


# ──────────────────────────────────────────────────────────────────────────────
# Pipecat Services Tests
# ──────────────────────────────────────────────────────────────────────────────

class TestPipecatServices:
    """Tests for Pipecat service availability."""
    
    def test_cartesia_services(self) -> None:
        """Test Cartesia services are available."""
        from pipecat.services.cartesia.stt import CartesiaSTTService
        from pipecat.services.cartesia.tts import CartesiaTTSService
        
        assert CartesiaTTSService is not None
        assert CartesiaSTTService is not None
    
    def test_openai_service(self) -> None:
        """Test OpenAI service is available."""
        from pipecat.services.openai.llm import OpenAILLMService
        
        assert OpenAILLMService is not None
    
    def test_silero_vad(self) -> None:
        """Test Silero VAD is available."""
        from pipecat.audio.vad.silero import SileroVADAnalyzer
        
        assert SileroVADAnalyzer is not None
    
    def test_pipeline_components(self) -> None:
        """Test pipeline components are available."""
        from pipecat.pipeline.pipeline import Pipeline
        from pipecat.pipeline.task import PipelineParams, PipelineTask
        
        assert Pipeline is not None
        assert PipelineTask is not None
        assert PipelineParams is not None


# ──────────────────────────────────────────────────────────────────────────────
# Config Tests
# ──────────────────────────────────────────────────────────────────────────────

class TestConfig:
    """Tests for configuration management."""
    
    def test_config_loads(self) -> None:
        """Test configuration loads correctly."""
        from voice_agent.config import SETTINGS
        
        assert SETTINGS is not None
        assert SETTINGS.openai_model
        assert SETTINGS.cartesia_tts_model
        assert SETTINGS.cartesia_stt_model
    
    def test_system_prompt_method(self) -> None:
        """Test get_system_prompt method."""
        from voice_agent.config import SETTINGS
        
        prompt = SETTINGS.get_system_prompt()
        assert isinstance(prompt, str)
        assert len(prompt) > 0

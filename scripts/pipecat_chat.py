#!/usr/bin/env python3
"""Interactive text-based chat with the Pipecat agent.

This script replaces Twilio audio with terminal text input, allowing you
to chat through the direct text CLI and configured generated tool catalog.

Usage:
    source .venv/bin/activate
    python scripts/pipecat_chat.py
    python scripts/pipecat_chat.py --caller-phone +5511999999999
    python scripts/pipecat_chat.py --log-file chat_session.log

Commands:
    /quit, /exit    - Exit the chat
    /history        - Show conversation history
    /tools          - List available tools
    /context        - Show current context
    /clear          - Clear conversation history
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, TextIO, TypedDict, cast

# Setup path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rich.console import Console  # noqa: E402
from rich.markdown import Markdown  # noqa: E402
from rich.panel import Panel  # noqa: E402
from rich.prompt import Prompt  # noqa: E402

from scripts._callback_bridge import (  # noqa: E402
    ToolInvocationRejected,
    ToolProtocolFault,
    invoke_generated_tool,
    not_started_payload,
    parse_json_object,
)

if TYPE_CHECKING:
    from openai import AsyncOpenAI
    from openai.types.chat import (
        ChatCompletionAssistantMessageParam,
        ChatCompletionMessageParam,
        ChatCompletionMessageToolCallParam,
        ChatCompletionSystemMessageParam,
        ChatCompletionToolMessageParam,
        ChatCompletionToolParam,
        ChatCompletionUserMessageParam,
    )

    from voice_agent.context import CustomerContext
    from voice_agent.tools._execution import ToolExecutionSession

console = Console()
logger = logging.getLogger("pipecat_chat")
_TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class _PlannedToolCall(TypedDict):
    id: str
    name: str
    raw_arguments: str
    arguments: dict[str, Any]
    rejected_payload: dict[str, object] | None


def _system_message(content: str) -> "ChatCompletionSystemMessageParam":
    return {"role": "system", "content": content}


def _user_message(content: str) -> "ChatCompletionUserMessageParam":
    return {"role": "user", "content": content}


def _assistant_text_message(
    content: str, reasoning_content: str | None = None,
) -> "ChatCompletionAssistantMessageParam":
    message: ChatCompletionAssistantMessageParam = {"role": "assistant", "content": content}
    if reasoning_content is not None:
        # Provider extension required by DeepSeek when continuing with tools.
        cast(dict[str, Any], message)["reasoning_content"] = reasoning_content
    return message


def _assistant_tool_call_message(
    planned_calls: list[_PlannedToolCall],
    content: str | None = None,
    reasoning_content: str | None = None,
) -> "ChatCompletionAssistantMessageParam":
    tool_calls: list[ChatCompletionMessageToolCallParam] = []
    for planned in planned_calls:
        tool_calls.append(
            {
                "id": planned["id"],
                "type": "function",
                "function": {
                    "name": planned["name"],
                    "arguments": planned["raw_arguments"],
                },
            }
        )
    message: ChatCompletionAssistantMessageParam = {
        "role": "assistant", "content": content, "tool_calls": tool_calls,
    }
    if reasoning_content is not None:
        cast(dict[str, Any], message)["reasoning_content"] = reasoning_content
    return message


def _tool_message(tool_call_id: str, content: str) -> "ChatCompletionToolMessageParam":
    return {"role": "tool", "tool_call_id": tool_call_id, "content": content}


def _chat_completion_tools(raw_tools: list[dict[str, Any]]) -> list["ChatCompletionToolParam"]:
    tools: list[ChatCompletionToolParam] = []
    for raw_tool in raw_tools:
        function = raw_tool.get("function")
        if raw_tool.get("type") != "function" or not isinstance(function, dict):
            continue
        name = function.get("name")
        if not isinstance(name, str) or not _TOOL_NAME_RE.fullmatch(name):
            continue
        description = function.get("description")
        parameters = function.get("parameters")
        tool_parameters = parameters if isinstance(parameters, dict) else {"type": "object"}
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description if isinstance(description, str) else "",
                    "parameters": tool_parameters,
                },
            }
        )
    return tools


def _load_env() -> None:
    # Match run_local's project-source precedence, including inherited aliases.
    from scripts.manual_call_config import load_project_env

    load_project_env(REPO_ROOT)


def _tool_log_metadata(
    *,
    tool_name: str,
    tool_call_id: str,
    payload: Any,
) -> str:
    fields: list[str] = [
        f"tool={tool_name}",
        f"tool_call_id={tool_call_id}",
    ]
    if isinstance(payload, dict):
        for key in (
            "attempt_id",
            "operation_status",
            "effect_status",
            "uncertain",
            "retryable",
        ):
            value = payload.get(key)
            if isinstance(value, (str, bool, int)) or value is None:
                fields.append(f"{key}={value}")
    return " ".join(fields)


class PipecatChatAgent:
    """Interactive text CLI using AsyncOpenAI and configured generated tools."""
    
    def __init__(
        self,
        caller_phone: str = "",
        log_file: Optional[Path] = None,
    ) -> None:
        self.caller_phone = caller_phone
        self.call_sid = f"chat-{uuid.uuid4().hex[:8]}"
        self.log_file = log_file
        self.log_handle: Optional[TextIO] = None

        self.messages: list[ChatCompletionMessageParam] = []
        self.client: AsyncOpenAI | None = None
        self.execution_session: ToolExecutionSession | None = None
        self.tools: list[ChatCompletionToolParam] = []
        self.handlers: Dict[str, Any] = {}
        self.customer_context: CustomerContext | None = None
        self._openai_model = ""
        self._openai_api_key = ""
        self._openai_base_url = ""
        self._completion_options: dict[str, Any] = {}
        self._last_response_reasoning: str | None = None
        
        self._initialized = False
        self._closed = False
    
    async def initialize(self) -> None:
        """Initialize the agent with LLM, tools, and customer context."""
        if self._closed:
            raise RuntimeError("PipecatChatAgent is closed")
        if self._initialized:
            return
        
        console.print("[dim]Initializing Pipecat agent...[/dim]")

        try:
            # Open log file
            if self.log_file:
                self.log_file.parent.mkdir(parents=True, exist_ok=True)
                self.log_handle = self.log_file.open("a", encoding="utf-8")
                self.log_handle.write(f"\n=== Session {self.call_sid} ===\n")

            import openai

            from voice_agent.config import SETTINGS
            from voice_agent.context import (
                build_system_prompt_with_context,
                prefetch_customer_context,
            )
            from voice_agent.llm_config import completion_options
            from voice_agent.tools import get_all_tools, get_tool_handlers
            from voice_agent.tools._crm_scope import CrmScopeError, resolve_standalone_crm_scope
            from voice_agent.tools._execution import ToolExecutionSession
            from voice_agent.tools.policy import build_runtime_context

            self._openai_model = SETTINGS.openai_model
            self._openai_api_key = SETTINGS.openai_api_key
            self._openai_base_url = SETTINGS.openai_base_url
            self._completion_options = completion_options(
                model=self._openai_model,
                base_url=self._openai_base_url,
                max_output_tokens=SETTINGS.openai_max_output_tokens,
                thinking_enabled=SETTINGS.llm_thinking_enabled,
                service_tier=SETTINGS.llm_service_tier,
            )

            try:
                crm_scope = resolve_standalone_crm_scope(SETTINGS)
            except CrmScopeError:
                crm_scope = None

            runtime_context = build_runtime_context(crm_scope=crm_scope)
            self.execution_session = ToolExecutionSession.from_runtime_context(
                runtime_context,
                call_sid=self.call_sid,
            )

            self.tools = _chat_completion_tools(
                get_all_tools(
                    crm_scope=crm_scope,
                    execution_session=self.execution_session,
                )
            )
            self.handlers = get_tool_handlers(
                crm_scope=crm_scope,
                execution_session=self.execution_session,
            )
            console.print(f"[green]✓ Loaded {len(self.tools)} tools[/green]")

            if self.caller_phone:
                try:
                    self.customer_context = await asyncio.wait_for(
                        prefetch_customer_context(self.caller_phone, crm_scope=crm_scope),
                        timeout=5.0,
                    )
                    if self.customer_context.is_known:
                        console.print(f"[green]✓ Customer: {self.customer_context.name}[/green]")
                    else:
                        console.print("[yellow]⚠ Unknown customer[/yellow]")
                except Exception as e:
                    console.print("[yellow]⚠ Prefetch failed[/yellow]")
                    logger.warning("Prefetch failed for caller context: %s", type(e).__name__)

            base_prompt = SETTINGS.get_system_prompt()
            system_prompt = build_system_prompt_with_context(
                base_prompt,
                customer_context=self.customer_context,
                caller_phone=self.caller_phone,
                service_timezone=SETTINGS.timezone,
            )

            self.client = openai.AsyncOpenAI(
                api_key=self._openai_api_key or "missing-api-key-for-local-cli",
                base_url=self._openai_base_url or None,
            )
            self.messages = [_system_message(system_prompt)]

            console.print(f"[green]✓ LLM: {SETTINGS.openai_model}[/green]")
            console.print(f"[dim]Call SID: {self.call_sid}[/dim]")

            self._initialized = True
        except BaseException as exc:
            await self._cleanup_after_failure(exc)
            raise
    
    async def chat(self, user_message: str) -> str:
        """Send a message and get the agent's response."""
        if not self._initialized:
            await self.initialize()
        if self._closed:
            raise RuntimeError("PipecatChatAgent is closed")
        
        # Log user message
        if self.log_handle:
            try:
                self.log_handle.write(f"[user] {user_message}\n")
                self.log_handle.flush()
            except Exception as exc:
                await self._cleanup_after_failure(exc)
                raise
        
        self.messages.append(_user_message(user_message))
        self._last_response_reasoning = None

        try:
            response_text = await self._process_with_tools()

            # Add assistant response to context
            if response_text or self._last_response_reasoning is not None:
                self.messages.append(
                    _assistant_text_message(response_text, self._last_response_reasoning)
                )
                if self.log_handle and response_text:
                    self.log_handle.write(f"[assistant] {response_text}\n")
                    self.log_handle.flush()

            return response_text
        except BaseException as exc:
            await self._cleanup_after_failure(exc)
            raise
    
    async def _process_with_tools(self) -> str:
        """Process LLM response, handling any tool calls."""
        if self.client is None or self.execution_session is None:
            raise RuntimeError("PipecatChatAgent is not initialized")

        tool_rounds = 0
        force_final = False

        while True:
            try:
                if self.tools and force_final:
                    response = await self.client.chat.completions.create(
                        model=self._openai_model,
                        messages=self.messages,
                        tools=self.tools,
                        tool_choice="none",
                        **self._completion_options,
                    )
                elif self.tools:
                    response = await self.client.chat.completions.create(
                        model=self._openai_model,
                        messages=self.messages,
                        tools=self.tools,
                        tool_choice="auto",
                        **self._completion_options,
                    )
                else:
                    response = await self.client.chat.completions.create(
                        model=self._openai_model,
                        messages=self.messages,
                        **self._completion_options,
                    )
            except BaseException as exc:
                await self._cleanup_after_failure(exc)
                raise
            
            choice = response.choices[0]
            message = choice.message
            raw_reasoning = getattr(message, "reasoning_content", None)
            reasoning = raw_reasoning if isinstance(raw_reasoning, str) else None
            
            # Check for tool calls
            if message.tool_calls:
                if force_final:
                    fault = ToolProtocolFault("tool_calls_after_final_request")
                    await self._cleanup_after_failure(fault)
                    raise fault
                if tool_rounds >= 8:
                    force_final = True
                    continue
                try:
                    planned_calls = self._preflight_tool_calls(message.tool_calls)
                except ToolProtocolFault as exc:
                    await self._cleanup_after_failure(exc)
                    raise

                self.messages.append(
                    _assistant_tool_call_message(
                        planned_calls,
                        message.content if isinstance(message.content, str) else None,
                        reasoning,
                    )
                )

                # Execute each tool call
                for planned in planned_calls:
                    tool_name = planned["name"]
                    tool_call_id = planned["id"]
                    rejected_payload = planned["rejected_payload"]
                    console.print(f"[dim]→ Calling {tool_name}[/dim]")

                    if rejected_payload is None:
                        try:
                            result = await self._invoke_or_reject_tool(
                                tool_name=tool_name,
                                arguments=planned["arguments"],
                                tool_call_id=tool_call_id,
                            )
                        except ToolProtocolFault as exc:
                            await self._cleanup_after_failure(exc)
                            raise
                    else:
                        result = rejected_payload

                    result_str = json.dumps(
                        result,
                        ensure_ascii=False,
                        default=str,
                        allow_nan=False,
                    )

                    self.messages.append(_tool_message(tool_call_id, result_str))

                    if self.log_handle:
                        self.log_handle.write(
                            f"[tool:{tool_name}] "
                            f"{_tool_log_metadata(
                                tool_name=tool_name,
                                tool_call_id=tool_call_id,
                                payload=result,
                            )}\n"
                        )
                        self.log_handle.flush()

                tool_rounds += 1
                if tool_rounds >= 8:
                    force_final = True
                # Continue loop to get final response
                continue
            
            # No tool calls - return content
            self._last_response_reasoning = reasoning
            if isinstance(message.content, str):
                return message.content
            return ""

    def _preflight_tool_calls(self, tool_calls: list[Any]) -> list[_PlannedToolCall]:
        if len(tool_calls) > 32:
            raise ToolProtocolFault("tool_call_batch_exceeds_32")
        seen_ids: set[str] = set()
        planned: list[_PlannedToolCall] = []
        for tool_call in tool_calls:
            if not hasattr(tool_call, "type") or tool_call.type != "function":
                raise ToolProtocolFault("unsupported_tool_call_type")
            raw_id = getattr(tool_call, "id", None)
            if not isinstance(raw_id, str) or not raw_id or raw_id.strip() != raw_id:
                raise ToolProtocolFault("invalid_tool_call_id")
            if raw_id in seen_ids:
                raise ToolProtocolFault("duplicate_tool_call_id")
            seen_ids.add(raw_id)

            function = getattr(tool_call, "function", None)
            tool_name = getattr(function, "name", None)
            if not isinstance(tool_name, str) or not _TOOL_NAME_RE.fullmatch(tool_name):
                raise ToolProtocolFault("invalid_tool_name")
            raw_arguments = getattr(function, "arguments", None)
            if not isinstance(raw_arguments, str):
                raise ToolProtocolFault("tool_arguments_invalid_json")
            rejected_payload: dict[str, object] | None = None
            try:
                arguments = parse_json_object(raw_arguments)
            except ToolInvocationRejected as exc:
                arguments = {}
                rejected_payload = exc.payload
            except ValueError:
                arguments = {}
                rejected_payload = not_started_payload("tool_arguments_invalid_json")
            planned.append(
                {
                    "id": raw_id,
                    "name": tool_name,
                    "raw_arguments": raw_arguments,
                    "arguments": arguments,
                    "rejected_payload": rejected_payload,
                }
            )
        return planned

    async def _invoke_or_reject_tool(
        self,
        *,
        tool_name: str,
        arguments: dict[str, Any],
        tool_call_id: str,
    ) -> Any:
        if tool_name not in self.handlers:
            return not_started_payload(f"Unknown tool: {tool_name}")
        if self.execution_session is None:
            raise RuntimeError("PipecatChatAgent is not initialized")
        return await invoke_generated_tool(
            handler=self.handlers[tool_name],
            execution_session=self.execution_session,
            tool_name=tool_name,
            arguments=arguments,
            invocation_id=tool_call_id,
        )

    def show_history(self) -> None:
        """Display conversation history."""
        console.print("\n[bold]Conversation History[/bold]")
        console.print("─" * 40)
        for msg in self.messages:
            role = msg.get("role", "")
            raw_content = msg.get("content", "")
            content = raw_content if isinstance(raw_content, str) else json.dumps(raw_content)
            if role == "system":
                console.print(f"[dim]system: {content[:100]}...[/dim]")
            elif role == "user":
                console.print(f"[cyan]you:[/cyan] {content}")
            elif role == "assistant":
                console.print(f"[green]agent:[/green] {content}")
        console.print("─" * 40 + "\n")
    
    def show_tools(self) -> None:
        """Display available tools."""
        console.print("\n[bold]Available Tools[/bold]")
        console.print("─" * 40)
        for i, tool in enumerate(self.tools[:30], 1):
            name = tool.get("function", {}).get("name", "?")
            desc = tool.get("function", {}).get("description", "")[:50]
            console.print(f"  {i:2}. [cyan]{name}[/cyan] - {desc}")
        if len(self.tools) > 30:
            console.print(f"  ... and {len(self.tools) - 30} more")
        console.print("─" * 40 + "\n")
    
    def show_context(self) -> None:
        """Display current context info."""
        console.print("\n[bold]Current Context[/bold]")
        console.print("─" * 40)
        console.print(f"Call SID: {self.call_sid}")
        console.print(f"Caller: {self.caller_phone or 'Not set'}")
        if self.customer_context:
            console.print(f"Customer: {self.customer_context.name or 'Unknown'}")
            console.print(f"Customer ID: {self.customer_context.customer_id or 'N/A'}")
        console.print(f"Messages: {len(self.messages)}")
        console.print(f"Tools: {len(self.tools)}")
        console.print("─" * 40 + "\n")
    
    def clear_history(self) -> None:
        """Clear conversation history (keep system message)."""
        if self.messages:
            system_msg = self.messages[0]
            self.messages.clear()
            self.messages.append(system_msg)
        console.print("[yellow]Conversation cleared.[/yellow]")
    
    async def close(self) -> None:
        """Close the agent asynchronously."""
        await self.aclose()

    async def aclose(self) -> None:
        """Close owned session, OpenAI client, and transcript resources."""
        if self.execution_session is not None:
            self.execution_session.close()
        self._closed = True
        close_error: BaseException | None = None
        if self.client is not None:
            client = self.client
            self.client = None
            try:
                await client.close()
            except BaseException as exc:
                close_error = exc
        if self.log_handle and not self.log_handle.closed:
            log_handle = self.log_handle
            try:
                log_handle.close()
            except BaseException as exc:
                if close_error is None:
                    close_error = exc
        if close_error is not None:
            raise close_error

    async def _cleanup_after_failure(self, original: BaseException) -> None:
        try:
            await self.aclose()
        except BaseException as cleanup_error:
            logger.warning(
                "Cleanup after %s failed: %s",
                type(original).__name__,
                type(cleanup_error).__name__,
            )


async def run_chat(args: argparse.Namespace) -> None:
    """Run the interactive chat loop."""
    
    log_path = Path(args.log_file) if args.log_file else None
    agent = PipecatChatAgent(
        caller_phone=args.caller_phone or "",
        log_file=log_path,
    )
    
    try:
        await agent.initialize()
        
        console.print()
        console.print(Panel(
            "[bold]Pipecat Interactive Chat[/bold]\n"
            "Type your message and press Enter.\n"
            "Commands: /quit, /history, /tools, /context, /clear",
            title="Ready",
            border_style="green",
        ))
        console.print()
        
        while True:
            try:
                user_input = Prompt.ask("[cyan]you[/cyan]")
            except EOFError:
                break
            except KeyboardInterrupt:
                console.print("\n[yellow]Use /quit to exit[/yellow]")
                continue
            
            user_input = user_input.strip()
            if not user_input:
                continue
            
            # Handle commands
            if user_input.lower() in {"/quit", "/exit", ":q", ":quit"}:
                console.print("[dim]Goodbye![/dim]")
                break
            
            if user_input.lower() == "/history":
                agent.show_history()
                continue
            
            if user_input.lower() == "/tools":
                agent.show_tools()
                continue
            
            if user_input.lower() == "/context":
                agent.show_context()
                continue
            
            if user_input.lower() == "/clear":
                agent.clear_history()
                continue
            
            if user_input.startswith("/"):
                console.print(f"[yellow]Unknown command: {user_input}[/yellow]")
                continue
            
            # Get agent response
            console.print("[dim]Thinking...[/dim]", end="\r")
            start = time.time()
            try:
                response = await agent.chat(user_input)
            except ToolProtocolFault as exc:
                console.print(f"[red]Tool protocol fault: {exc}[/red]")
                raise
            duration = time.time() - start
            
            # Display response
            console.print(" " * 20, end="\r")  # Clear "Thinking..."
            console.print(f"[green]agent[/green] ({duration:.1f}s):")
            console.print(Markdown(response))
            console.print()
    
    finally:
        await agent.aclose()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive Pipecat chat")
    parser.add_argument(
        "--prompt",
        help="Prompt filename in prompts/ or absolute path; loaded in full",
    )
    parser.add_argument(
        "--caller-phone",
        help="Caller phone number for CRM context (E.164 format)",
    )
    parser.add_argument(
        "--log-file",
        help="Path to save conversation transcript",
    )
    parser.add_argument(
        "--log-level",
        default="WARNING",
        help="Python log level",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _load_env()
    if args.prompt:
        os.environ["CUSTOM_PROMPT_FILE"] = args.prompt
    
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.WARNING),
        format="%(levelname)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
    
    try:
        asyncio.run(run_chat(args))
    except KeyboardInterrupt:
        console.print("\n[dim]Interrupted.[/dim]")


if __name__ == "__main__":
    main()

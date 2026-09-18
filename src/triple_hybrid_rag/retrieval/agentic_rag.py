"""
Agentic RAG Implementation

Tool-using RAG that can decide which tools to use, when to retrieve,
and how to combine multiple information sources.

Reference:
- ReAct: "ReAct: Synergizing Reasoning and Acting in Language Models"
- Toolformer patterns
"""

from __future__ import annotations

import asyncio
import importlib.util
import logging
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any
from typing import Protocol as TypingProtocol

from triple_hybrid_rag.policy import ToolPolicy, ToolPolicyContext

logger = logging.getLogger(__name__)


class AgentGenerationError(RuntimeError):
    """The configured LLM failed to produce an executable action or answer."""


class ToolType(Enum):
    """Types of tools available to the agent."""

    SEARCH = "search"
    RETRIEVE = "retrieve"
    CALCULATE = "calculate"
    LOOKUP = "lookup"
    SUMMARIZE = "summarize"
    COMPARE = "compare"
    EXTRACT = "extract"


@dataclass
class ToolResult:
    """Result from tool execution."""

    tool_name: str
    success: bool
    result: Any
    error: str | None = None
    execution_time_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentAction:
    """An action the agent decides to take."""

    thought: str
    action: str
    action_input: str


@dataclass
class AgentStep:
    """A step in the agent's reasoning."""

    action: AgentAction
    observation: str
    tool_result: ToolResult | None = None


class CheckpointStore(TypingProtocol):
    """Protocol for checkpoint storage backends."""

    async def load(self, *args: Any, **kwargs: Any) -> Any | None: ...
    async def save(self, *args: Any, **kwargs: Any) -> Any: ...


@dataclass
class AgentEvent:
    """Event emitted during agent execution."""

    event_type: str
    message: str = ""
    payload: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgenticRAGConfig:
    """Configuration for Agentic RAG."""

    # Agent settings
    max_iterations: int = 5
    max_tool_calls: int = 10

    # Reasoning
    enable_chain_of_thought: bool = True
    enable_self_reflection: bool = True

    # Tool settings
    parallel_tools: bool = False
    tool_timeout_seconds: float = 30.0
    require_tool_observation: bool = False

    # Generation
    max_tokens: int = 1000
    temperature: float = 0.7

    # Sandbox & safety (Task 5)
    allowed_tools: tuple[str, ...] = ("search", "calculate")

    # LangGraph checkpointing (Task 5)
    langgraph_checkpointing_enabled: bool = False
    require_langgraph_checkpoint_dependency: bool = False


@dataclass
class AgenticRAGResult:
    """Result from agentic RAG."""

    query: str
    answer: str
    steps: list[AgentStep] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)
    total_iterations: int = 0
    success: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def tool_audit(self) -> list[dict[str, Any]]:
        """Return the tool-level audit trail from metadata."""
        audit = self.metadata.get("tool_audit")
        if not isinstance(audit, list):
            return []
        return [entry for entry in audit if isinstance(entry, dict)]


class Tool(ABC):
    """Base class for agent tools."""

    name: str
    description: str

    @abstractmethod
    async def execute(self, input_text: str) -> ToolResult:
        """Execute the tool with given input."""
        pass


class SearchTool(Tool):
    """Tool for semantic/vector search."""

    name = "search"
    description = "Search the knowledge base for relevant documents"

    def __init__(self, search_fn: Callable):
        self.search_fn = search_fn

    async def execute(self, input_text: str) -> ToolResult:
        import time

        start = time.time()
        try:
            results = await self.search_fn(input_text)
            return ToolResult(
                tool_name=self.name,
                success=True,
                result=results,
                execution_time_ms=(time.time() - start) * 1000,
            )
        except Exception as e:
            return ToolResult(
                tool_name=self.name,
                success=False,
                result=None,
                error=str(e),
                execution_time_ms=(time.time() - start) * 1000,
            )


class CalculateTool(Tool):
    """Tool for mathematical calculations."""

    name = "calculate"
    description = "Perform mathematical calculations"

    async def execute(self, input_text: str) -> ToolResult:
        import time

        start = time.time()
        try:
            # Safe evaluation (limited operations)
            result = self._safe_eval(input_text)
            return ToolResult(
                tool_name=self.name,
                success=True,
                result=result,
                execution_time_ms=(time.time() - start) * 1000,
            )
        except Exception as e:
            return ToolResult(
                tool_name=self.name,
                success=False,
                result=None,
                error=str(e),
                execution_time_ms=(time.time() - start) * 1000,
            )

    def _safe_eval(self, expr: str) -> float:
        """Safely evaluate a mathematical expression."""
        import re

        # Only allow numbers and basic operators
        if not re.match(r"^[\d\s\+\-\*\/\.\(\)]+$", expr):
            raise ValueError("Invalid expression")
        return float(eval(expr))  # noqa: S307


class SummarizeTool(Tool):
    """Tool for text summarization."""

    name = "summarize"
    description = "Summarize text content"

    def __init__(self, llm_fn: Callable):
        self.llm_fn = llm_fn

    async def execute(self, input_text: str) -> ToolResult:
        import time

        start = time.time()
        try:
            prompt = f"Summarize the following text concisely:\n\n{input_text[:2000]}"
            result = await self.llm_fn(prompt)
            return ToolResult(
                tool_name=self.name,
                success=True,
                result=result,
                execution_time_ms=(time.time() - start) * 1000,
            )
        except Exception as e:
            return ToolResult(
                tool_name=self.name,
                success=False,
                result=None,
                error=str(e),
                execution_time_ms=(time.time() - start) * 1000,
            )


class AgenticRAG:
    """
    Agentic RAG with tool-using capabilities.

    Uses ReAct-style reasoning to:
    1. Think about what information is needed
    2. Decide which tool to use
    3. Execute the tool
    4. Observe the result
    5. Continue or provide final answer

    Usage:
        agent = AgenticRAG(
            llm_fn=generate_fn,
            tools=[SearchTool(search_fn), CalculateTool()],
        )
        result = await agent.run("What is the revenue growth rate?")
    """

    def __init__(
        self,
        llm_fn: Callable,
        tools: list[Tool] | None = None,
        config: AgenticRAGConfig | None = None,
        tool_policy: ToolPolicy | None = None,
        checkpoint_store: CheckpointStore | None = None,
    ):
        """Initialize Agentic RAG."""
        self.llm_fn = llm_fn
        self.tools = {t.name: t for t in (tools or [])}
        self.config = config or AgenticRAGConfig()

        if tool_policy is not None:
            self._tool_policy = tool_policy
        elif self.config.allowed_tools:
            self._tool_policy = ToolPolicy(allowed_tools=self.config.allowed_tools)
        else:
            self._tool_policy = ToolPolicy()

        self._checkpoint_store = checkpoint_store

    def add_tool(self, tool: Tool):
        """Add a tool to the agent."""
        self.tools[tool.name] = tool

    async def run(
        self,
        query: str,
        *,
        tenant_id: str = "default",
        collection: str = "general",
        subject_id: str | None = None,
        on_event: Callable[[AgentEvent], None] | None = None,
        thread_id: str | None = None,
        collection_is_sensitive: bool = False,
    ) -> AgenticRAGResult:
        """
        Run the agent to answer a query.

        Args:
            query: User query
            tenant_id: Tenant identifier for policy evaluation
            collection: Collection name for policy evaluation
            subject_id: Subject identifier resolved by the server for policy evaluation
            on_event: Optional callback for streaming events
            thread_id: Optional thread identifier for checkpointing
            collection_is_sensitive: Whether the collection is classified sensitive

        Returns:
            AgenticRAGResult with answer and reasoning steps
        """
        result = AgenticRAGResult(query=query, answer="")
        resolved_subject_id = (
            subject_id.strip() if subject_id and subject_id.strip() else "anonymous"
        )
        result.metadata["tenant_id"] = tenant_id
        result.metadata["collection"] = collection
        result.metadata["subject_id"] = resolved_subject_id
        result.metadata["collection_is_sensitive"] = collection_is_sensitive
        result.metadata["tool_audit"] = []
        result.metadata["tool_sandbox"] = {
            "allowed_tools": sorted(self._tool_policy.allowed_tools),
        }

        # ------------------------------------------------------------------
        # Checkpointing setup
        # ------------------------------------------------------------------
        store_configured = self._checkpoint_store is not None

        langgraph_available = True
        try:
            langgraph_available = importlib.util.find_spec("langgraph") is not None
        except Exception:
            langgraph_available = False

        checkpointing_enabled = (
            self.config.langgraph_checkpointing_enabled and thread_id is not None
        )

        result.metadata["langgraph_checkpointing"] = {
            "enabled": checkpointing_enabled,
            "store_configured": store_configured,
            "langgraph_dependency_available": langgraph_available,
            "resumed": False,
        }

        checkpoint_error = None
        if self.config.langgraph_checkpointing_enabled:
            if self.config.require_langgraph_checkpoint_dependency and not langgraph_available:
                checkpoint_error = "langgraph_dependency_unavailable"
            elif not store_configured:
                checkpoint_error = "checkpoint_store_unavailable"
            elif not thread_id or not thread_id.strip():
                checkpoint_error = "checkpoint_thread_required"
        if checkpoint_error:
            result.success = False
            result.metadata["error_code"] = checkpoint_error
            result.metadata["langgraph_checkpointing"]["enabled"] = False
            return result

        steps: list[AgentStep] = []
        iteration = 0
        tool_calls = 0

        # ------------------------------------------------------------------
        # Load checkpoint if enabled
        # ------------------------------------------------------------------
        if checkpointing_enabled and self._checkpoint_store and thread_id:
            checkpoint = None
            try:
                checkpoint = await self._checkpoint_store.load(
                    tenant_id=tenant_id,
                    namespace="agentic_rag",
                    owner_type="thread",
                    owner_id=thread_id,
                )
            except TypeError:
                try:
                    checkpoint = await self._checkpoint_store.load(thread_id)
                except Exception:
                    checkpoint = None

            state: dict[str, Any] | None = None
            if checkpoint is not None:
                if hasattr(checkpoint, "state"):
                    state = checkpoint.state
                elif isinstance(checkpoint, dict):
                    state = checkpoint

            if state:
                scope_matches = (
                    state.get("tenant_id") == tenant_id
                    and state.get("collection") == collection
                    and state.get("subject_id") == resolved_subject_id
                    and state.get("collection_is_sensitive") is collection_is_sensitive
                )
                if not scope_matches:
                    result.success = False
                    result.metadata["error_code"] = "checkpoint_scope_mismatch"
                    return result
                saved_tools = state.get("allowed_tools")
                if saved_tools is not None and saved_tools != sorted(
                    self._tool_policy.allowed_tools
                ):
                    result.success = False
                    result.metadata["error_code"] = "checkpoint_tool_policy_changed"
                    return result
                if state.get("query") != query:
                    # A new conversational turn starts fresh; observations from
                    # a previous question are not execution results for this one.
                    state = None
                    result.metadata["langgraph_checkpointing"]["new_query"] = True

            if state and state.get("steps"):
                result.metadata["langgraph_checkpointing"]["resumed"] = True
                for step_data in state["steps"]:
                    action = AgentAction(
                        thought=step_data["action"]["thought"],
                        action=step_data["action"]["action"],
                        action_input=step_data["action"]["action_input"],
                    )
                    tr_data = step_data.get("tool_result")
                    tool_result = None
                    if tr_data:
                        tool_result = ToolResult(
                            tool_name=tr_data["tool_name"],
                            success=tr_data["success"],
                            result=tr_data.get("result"),
                            error=tr_data.get("error"),
                            execution_time_ms=tr_data.get("execution_time_ms", 0.0),
                            metadata=tr_data.get("metadata", {}),
                        )
                    step = AgentStep(
                        action=action,
                        observation=step_data.get("observation", ""),
                        tool_result=tool_result,
                    )
                    steps.append(step)

                iteration = len(steps)
                tool_calls = len([s for s in steps if s.tool_result])
                result.tools_used = [s.action.action for s in steps if s.tool_result]

        # ------------------------------------------------------------------
        # Main ReAct loop
        # ------------------------------------------------------------------
        while iteration < self.config.max_iterations:
            iteration += 1

            # Generate next action
            try:
                next_action = await self._generate_action(query, steps)
            except AgentGenerationError:
                result.success = False
                result.metadata["error_code"] = "agent_action_generation_failed"
                break

            if next_action is None:
                break
            action = next_action

            # Check if agent wants to finish
            if action.action.lower() in ["finish", "final answer", "answer"]:
                if self.config.require_tool_observation and not any(
                    step.tool_result is not None and step.tool_result.success for step in steps
                ):
                    steps.append(
                        AgentStep(
                            action=action,
                            observation="Finish rejected: this task requires a successful tool observation. "
                            "Choose an available tool and supply its input before answering.",
                        )
                    )
                    continue
                result.answer = action.action_input
                break

            # Evaluate tool policy
            context = ToolPolicyContext(
                tenant_id=tenant_id,
                collection=collection,
                subject_id=resolved_subject_id,
                collection_is_sensitive=collection_is_sensitive,
            )
            decision = self._tool_policy.evaluate(
                tool_name=action.action,
                context=context,
                input_text=action.action_input,
                prior_tool_calls=tool_calls,
            )

            if action.action.lower() in self.tools:
                if tool_calls >= self.config.max_tool_calls:
                    observation = "Maximum tool calls reached"
                    tool_result = None
                elif not decision.allowed:
                    # Denied tool — fail closed before execution
                    tool_result = ToolResult(
                        tool_name=action.action,
                        success=False,
                        result=None,
                        error=decision.reason,
                    )
                    observation = f"Tool error: {decision.reason}"
                    result.metadata["tool_audit"].append(
                        {
                            "outcome": "denied",
                            "policy_decision": decision.to_dict(),
                        }
                    )
                else:
                    tool = self.tools[action.action.lower()]
                    tool_result = None
                    try:
                        tool_result = await asyncio.wait_for(
                            tool.execute(action.action_input),
                            timeout=decision.limits.timeout_seconds,
                        )
                        tool_calls += 1
                        result.tools_used.append(action.action)

                        # Output size truncation
                        if tool_result.success:
                            result_str = (
                                str(tool_result.result) if tool_result.result is not None else ""
                            )
                            max_chars = decision.limits.max_output_chars
                            if len(result_str) > max_chars:
                                truncated = result_str[:max_chars] + "...[truncated]"
                                observation = truncated
                                tool_result.metadata["output_truncated"] = True
                            else:
                                observation = self._format_result(tool_result.result)
                        else:
                            observation = f"Tool error: {tool_result.error}"

                        result.metadata["tool_audit"].append(
                            {
                                "outcome": "executed",
                                "policy_decision": decision.to_dict(),
                                "output_truncated": tool_result.metadata.get(
                                    "output_truncated", False
                                ),
                            }
                        )

                    except TimeoutError:
                        tool_calls += 1
                        tool_result = ToolResult(
                            tool_name=action.action,
                            success=False,
                            result=None,
                            error="tool_timeout_exceeded",
                        )
                        observation = "Tool error: tool_timeout_exceeded"
                        result.tools_used.append(action.action)
                        result.metadata["tool_audit"].append(
                            {
                                "outcome": "timeout",
                                "policy_decision": decision.to_dict(),
                            }
                        )

                        # Save checkpoint on timeout
                        step = AgentStep(
                            action=action,
                            observation=observation,
                            tool_result=tool_result,
                        )
                        steps.append(step)
                        if checkpointing_enabled and self._checkpoint_store and thread_id:
                            await self._save_checkpoint(thread_id, tenant_id, steps, result, query)
                        continue
            else:
                observation = f"Unknown action: {action.action}"
                tool_result = None

            step = AgentStep(
                action=action,
                observation=observation,
                tool_result=tool_result,
            )
            steps.append(step)

            # on_event callback (best-effort)
            if on_event:
                try:
                    on_event(
                        AgentEvent(
                            event_type="observation",
                            message=observation,
                            payload={"step_index": len(steps) - 1},
                        )
                    )
                except Exception:
                    pass

            # Save checkpoint after tool execution
            if (
                checkpointing_enabled
                and self._checkpoint_store
                and thread_id
                and tool_result is not None
            ):
                await self._save_checkpoint(thread_id, tenant_id, steps, result, query)

        result.steps = steps
        result.total_iterations = iteration
        if self.config.require_tool_observation and not any(
            step.tool_result is not None and step.tool_result.success for step in steps
        ):
            result.success = False
            result.metadata["error_code"] = "required_tool_observation_missing"

        # If no explicit answer, generate one from observations
        if not result.answer and result.success:
            try:
                result.answer = await self._generate_final_answer(query, steps)
            except AgentGenerationError:
                result.success = False
                result.metadata["error_code"] = "agent_answer_generation_failed"

        # Final on_event
        if on_event:
            try:
                on_event(
                    AgentEvent(
                        event_type="final_answer",
                        message=result.answer,
                        payload={"answer": result.answer},
                    )
                )
            except Exception:
                pass

        # Final checkpoint save
        if checkpointing_enabled and self._checkpoint_store and thread_id:
            await self._save_checkpoint(thread_id, tenant_id, steps, result, query, reason="final")

        return result

    async def _save_checkpoint(
        self,
        thread_id: str,
        tenant_id: str,
        steps: list[AgentStep],
        result: AgenticRAGResult,
        query: str,
        *,
        reason: str = "after_tool_execution",
    ) -> None:
        """Persist current agent state to the configured checkpoint store."""
        serialized_steps: list[dict[str, Any]] = []
        for step in steps:
            step_dict: dict[str, Any] = {
                "action": {
                    "thought": step.action.thought,
                    "action": step.action.action,
                    "action_input": step.action.action_input,
                },
                "observation": step.observation,
            }
            if step.tool_result:
                step_dict["tool_result"] = {
                    "tool_name": step.tool_result.tool_name,
                    "success": step.tool_result.success,
                    "result": step.tool_result.result,
                    "error": step.tool_result.error,
                    "execution_time_ms": step.tool_result.execution_time_ms,
                    "metadata": step.tool_result.metadata,
                }
            else:
                step_dict["tool_result"] = None
            serialized_steps.append(step_dict)

        state = {
            "thread_id": thread_id,
            "tenant_id": tenant_id,
            "collection": result.metadata.get("collection", "general"),
            "subject_id": result.metadata.get("subject_id", "anonymous"),
            "collection_is_sensitive": bool(result.metadata.get("collection_is_sensitive", False)),
            "allowed_tools": sorted(self._tool_policy.allowed_tools),
            "steps": serialized_steps,
            "answer": result.answer,
            "query": query,
        }

        try:
            await self._checkpoint_store.save(  # type: ignore[union-attr]
                tenant_id=tenant_id,
                namespace="agentic_rag",
                owner_type="thread",
                owner_id=thread_id,
                state=state,
                metadata={
                    "checkpoint_reason": reason,
                    "table": "rag_checkpoint_state",
                },
            )
        except TypeError:
            try:
                await self._checkpoint_store.save(  # type: ignore[union-attr]
                    thread_id, state
                )
            except Exception:
                raise RuntimeError("checkpoint persistence failed") from None

    async def chat(
        self,
        messages: list[dict[str, str]],
        **kwargs: Any,
    ) -> AgenticRAGResult:
        """
        Conversational entry-point that preserves run() result shape.

        Args:
            messages: List of role/content dicts (e.g. system, user).
            **kwargs: Forwarded to run().

        Returns:
            AgenticRAGResult with chat_mode metadata set.
        """
        user_messages = [m for m in messages if m.get("role") == "user"]
        query = user_messages[-1]["content"] if user_messages else ""

        history_lines = []
        for msg in messages:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            history_lines.append(f"{role}: {content}")
        self._chat_history = "\n".join(history_lines)

        result = await self.run(query, **kwargs)

        result.metadata["chat_mode"] = True
        result.metadata["chat_messages"] = len(messages)

        self._chat_history = ""  # type: ignore[assignment]
        return result

    async def run_events(self, query: str, **kwargs: Any) -> AsyncGenerator[AgentEvent, None]:
        """
        Stream AgentEvents as an async generator.

        Args:
            query: User query.
            **kwargs: Forwarded to run().

        Yields:
            AgentEvent instances (observation, final_answer, complete).
        """
        events: list[AgentEvent] = []

        def capture(event: AgentEvent) -> None:
            events.append(event)

        result = await self.run(query, on_event=capture, **kwargs)
        for event in events:
            yield event
        yield AgentEvent(
            event_type="complete",
            message=result.answer,
            metadata=result.metadata,
            payload={"answer": result.answer},
        )

    async def _generate_action(
        self,
        query: str,
        steps: list[AgentStep],
    ) -> AgentAction | None:
        """Generate next action using LLM."""
        # Build prompt
        tool_descriptions = "\n".join(
            [f"- {name}: {tool.description}" for name, tool in self.tools.items()]
        )

        history = ""
        for step in steps:
            history += f"\nThought: {step.action.thought}"
            history += f"\nAction: {step.action.action}"
            history += f"\nAction Input: {step.action.action_input}"
            history += f"\nObservation: {step.observation}\n"

        chat_context = ""
        if hasattr(self, "_chat_history") and self._chat_history:
            chat_context = f"\n\nConversation History:\n{self._chat_history}\n"
            self._chat_history = ""

        prompt = f"""Answer the following question using the available tools.

Available Tools:
{tool_descriptions}
- finish: Provide the final answer
{chat_context}
Question: {query}
{history}
Think step by step. Use this format:
Thought: [your reasoning about what to do next]
Action: [the tool to use or 'finish']
Action Input: [input to the tool or final answer]

"""

        try:
            response = await self.llm_fn(prompt)
            if not isinstance(response, str) or not response.strip():
                raise ValueError("Empty or invalid LLM action response")
            return self._parse_action(response)
        except Exception as e:
            logger.error("Action generation failed: %s", type(e).__name__)
            raise AgentGenerationError("Action generation failed") from e

    def _parse_action(self, response: str) -> AgentAction | None:
        """Parse LLM response into action (text, JSON, or XML)."""
        import json
        import re

        stripped = response.strip()

        # --- JSON format ---
        if stripped.startswith("{"):
            try:
                data = json.loads(stripped)
                thought = str(data.get("thought", ""))
                if "final_answer" in data:
                    return AgentAction(
                        thought=thought,
                        action="finish",
                        action_input=str(data["final_answer"]),
                    )
                action = str(data.get("action", "finish"))
                action_input = str(data.get("action_input", ""))
                return AgentAction(
                    thought=thought,
                    action=action,
                    action_input=action_input,
                )
            except (json.JSONDecodeError, Exception):
                pass

        # --- XML format ---
        if stripped.startswith("<"):
            thought_xml = re.search(r"<thought>(.*?)</thought>", response, re.DOTALL)
            final_answer_xml = re.search(r"<final_answer>(.*?)</final_answer>", response, re.DOTALL)
            action_xml = re.search(r"<action>(.*?)</action>", response, re.DOTALL)
            input_xml = re.search(r"<action_input>(.*?)</action_input>", response, re.DOTALL)

            thought = thought_xml.group(1).strip() if thought_xml else ""
            if final_answer_xml:
                return AgentAction(
                    thought=thought,
                    action="finish",
                    action_input=final_answer_xml.group(1).strip(),
                )
            if action_xml:
                return AgentAction(
                    thought=thought,
                    action=action_xml.group(1).strip(),
                    action_input=(input_xml.group(1).strip() if input_xml else ""),
                )

        # --- Text format ---
        # Final Answer detection (before generic Action)
        final_match = re.search(r"Final Answer:\s*(.+?)$", response, re.DOTALL)
        if final_match:
            thought_match = re.search(r"Thought:\s*(.+?)(?=Action:|$)", response, re.DOTALL)
            thought = thought_match.group(1).strip() if thought_match else ""
            return AgentAction(
                thought=thought,
                action="finish",
                action_input=final_match.group(1).strip(),
            )

        thought_match = re.search(r"Thought:\s*(.+?)(?=Action:|$)", response, re.DOTALL)
        action_match = re.search(r"Action:\s*(.+?)(?=Action Input:|$)", response, re.DOTALL)
        input_match = re.search(r"Action Input:\s*(.+?)$", response, re.DOTALL)

        thought = thought_match.group(1).strip() if thought_match else ""
        action = action_match.group(1).strip() if action_match else "finish"
        action_input = input_match.group(1).strip() if input_match else response

        return AgentAction(
            thought=thought,
            action=action,
            action_input=action_input,
        )

    def _format_result(self, result: Any) -> str:
        """Format tool result for observation."""
        if isinstance(result, list):
            if len(result) == 0:
                return "No results found"
            # Format list of results
            formatted = []
            for i, item in enumerate(result[:5]):  # Limit to 5
                if hasattr(item, "text"):
                    formatted.append(f"[{i + 1}] {item.text[:200]}")
                else:
                    formatted.append(f"[{i + 1}] {str(item)[:200]}")
            return "\n".join(formatted)
        return str(result)[:500]

    async def _generate_final_answer(
        self,
        query: str,
        steps: list[AgentStep],
    ) -> str:
        """Generate final answer from observations."""
        observations = "\n".join([f"- {step.observation}" for step in steps if step.observation])

        prompt = f"""Based on the following observations, provide a comprehensive answer to the question.

Question: {query}

Observations:
{observations}

Answer:"""

        try:
            answer = await self.llm_fn(prompt)
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("Empty or invalid LLM answer response")
            return answer
        except Exception as e:
            logger.error("Final answer generation failed: %s", type(e).__name__)
            raise AgentGenerationError("Answer generation failed") from e


class StreamingRAG:
    """
    Streaming RAG with token-by-token output.

    Supports:
    - Streaming retrieval results
    - Progressive answer generation
    - Real-time context updates

    Usage:
        streaming_rag = StreamingRAG(
            retrieve_fn=retriever.retrieve,
            generate_fn=llm.generate_stream,
        )

        async for chunk in streaming_rag.stream("What is Python?"):
            print(chunk, end="")
    """

    def __init__(
        self,
        retrieve_fn: Callable,
        generate_fn: Callable,
        stream_fn: Callable | None = None,
    ):
        """Initialize Streaming RAG."""
        self.retrieve = retrieve_fn
        self.generate = generate_fn
        self.stream = stream_fn

    async def stream_response(
        self,
        query: str,
        top_k: int = 5,
    ):
        """
        Stream response token by token.

        Args:
            query: User query
            top_k: Number of documents to retrieve

        Yields:
            Response chunks
        """
        # First, retrieve context
        try:
            documents = await self.retrieve(query, top_k=top_k)
        except Exception as e:
            yield f"[Error retrieving context: {e}]"
            return

        # Build context
        context = self._build_context(documents)

        # Build prompt
        prompt = f"""Answer the question based on the provided context.

Context:
{context}

Question: {query}

Answer:"""

        # Stream generation
        if self.stream:
            try:
                async for chunk in self.stream(prompt):
                    yield chunk
            except Exception as e:
                yield f"[Error streaming response: {e}]"
        else:
            # Fallback to non-streaming
            try:
                response = await self.generate(prompt)
                yield response
            except Exception as e:
                yield f"[Error generating response: {e}]"

    def _build_context(self, documents: list[Any]) -> str:
        """Build context from documents."""
        if not documents:
            return "No relevant documents found."

        parts = []
        for i, doc in enumerate(documents[:5]):
            text = getattr(doc, "text", str(doc))
            parts.append(f"[{i + 1}] {text[:400]}")

        return "\n\n".join(parts)

    async def retrieve_and_generate(
        self,
        query: str,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """
        Non-streaming retrieve and generate.

        Args:
            query: User query
            top_k: Number of documents

        Returns:
            Dict with response and metadata
        """
        documents = await self.retrieve(query, top_k=top_k)
        context = self._build_context(documents)

        prompt = f"""Answer the question based on the provided context.

Context:
{context}

Question: {query}

Answer:"""

        response = await self.generate(prompt)

        return {
            "query": query,
            "response": response,
            "documents": documents,
            "context": context,
        }


class RAGOrchestrator:
    """
    Orchestrator for complex RAG workflows.

    Coordinates multiple RAG strategies:
    - Simple retrieval
    - Multi-hop reasoning
    - Agentic exploration
    - Streaming responses

    Selects strategy based on query complexity.
    """

    def __init__(
        self,
        simple_rag: Callable | None = None,
        agentic_rag: AgenticRAG | None = None,
        streaming_rag: StreamingRAG | None = None,
        classify_fn: Callable | None = None,
    ):
        """Initialize orchestrator."""
        self.simple_rag = simple_rag
        self.agentic_rag = agentic_rag
        self.streaming_rag = streaming_rag
        self.classify = classify_fn

    async def run(
        self,
        query: str,
        strategy: str | None = None,
        stream: bool = False,
    ):
        """
        Run appropriate RAG strategy.

        Args:
            query: User query
            strategy: Force specific strategy (simple, agentic, streaming)
            stream: Enable streaming output

        Returns:
            Response from selected strategy
        """
        # Auto-select strategy if not specified
        if strategy is None:
            strategy = await self._select_strategy(query)

        if strategy == "agentic" and self.agentic_rag:
            return await self.agentic_rag.run(query)

        elif strategy == "streaming" and self.streaming_rag and stream:
            return self.streaming_rag.stream_response(query)

        elif self.simple_rag:
            return await self.simple_rag(query)

        else:
            raise ValueError("No RAG strategy available")

    async def _select_strategy(self, query: str) -> str:
        """Select strategy based on query complexity."""
        if self.classify:
            strategy = await self.classify(query)
            return str(strategy)

        # Simple heuristics
        query_lower = query.lower()

        # Complex queries benefit from agentic
        if any(w in query_lower for w in ["compare", "analyze", "calculate", "find all"]):
            return "agentic"

        # Simple queries use basic retrieval
        if any(w in query_lower for w in ["what is", "who is", "define"]):
            return "simple"

        return "simple"

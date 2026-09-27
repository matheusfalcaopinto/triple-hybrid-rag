"""Run individual tool tests for the Pipecat voice agent.

This script allows testing individual MCP tools or groups of tools
using the Pipecat tools adapter.

Usage:
    source venv/bin/activate
    python scripts/pipecat_tool_tests.py --tool get_current_time
    python scripts/pipecat_tool_tests.py --tool get_customer_by_phone \
        --args '{"phone": "+5511999999999"}'
    python scripts/pipecat_tool_tests.py --category crm
    python scripts/pipecat_tool_tests.py --list
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional
from uuid import uuid4 as _uuid4


def _ensure_repo_on_path() -> Path:
    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    return repo_root


_ensure_repo_on_path()

from scripts._callback_bridge import (  # noqa: E402
    OMITTED_ARGUMENTS,
    ToolInvocationRejected,
    ToolProtocolFault,
    invoke_generated_tool,
    parse_json_object,
    result_is_success,
    validate_invocation_id,
)

if TYPE_CHECKING:
    from voice_agent.tools._execution import ToolExecutionSession


class _UuidFactory:
    @staticmethod
    def uuid4() -> object:
        return _uuid4()


uuid = _UuidFactory()


def _load_env(repo_root: Path) -> None:
    try:
        from dotenv import load_dotenv
    except Exception:
        return
    env_path = repo_root / ".env"
    load_dotenv(dotenv_path=str(env_path), override=False)

logger = logging.getLogger("pipecat_tool_tests")


def _tool_result_metadata(
    *,
    tool_name: str,
    invocation_id: str,
    payload: Any,
    success: bool,
) -> dict[str, object]:
    metadata: dict[str, object] = {
        "tool": tool_name,
        "invocation_id": invocation_id,
        "success": success,
    }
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
                metadata[key] = value
    return metadata


# ──────────────────────────────────────────────────────────────────────────────
# Tool Categories
# ──────────────────────────────────────────────────────────────────────────────

TOOL_CATEGORIES = {
    "crm": [
        "get_customer_by_phone",
        "create_customer",
        "update_customer_info",
        "update_customer_status",
        "get_customer_facts",
        "add_customer_fact",
        "get_facts_by_type",
        "delete_customer_fact",
    ],
    "calendar": [
        "list_calendar_attendees",
        "get_calendar_availability_for_attendee",
        "check_calendar_availability",
        "book_appointment",
        "create_calendar_event",
        "list_upcoming_calendar_events",
        "search_calendar_events",
        "get_calendar_event",
        "update_calendar_event",
        "cancel_calendar_event",
    ],
    "whatsapp": [
        "send_whatsapp_message",
        "send_whatsapp_image",
        "send_whatsapp_video",
        "send_whatsapp_audio",
        "send_whatsapp_document",
        "send_whatsapp_location",
        "send_whatsapp_template",
    ],
    "email": [
        "send_email",
        "send_bulk_email",
    ],
    "utility": [
        "get_current_time",
        "calculate",
        "get_system_info",
        "format_date",
        "get_weather",
    ],
    "calls": [
        "get_call_history",
        "get_last_call",
        "save_call_summary",
        "update_call_transcript",
        "get_calls_by_outcome",
    ],
    "tasks": [
        "create_task",
        "get_pending_tasks",
        "get_all_pending_tasks",
        "complete_task",
        "delete_task",
    ],
}


# ──────────────────────────────────────────────────────────────────────────────
# Test Result
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ToolTestResult:
    tool_name: str
    success: bool
    duration_ms: float
    result: Any
    error: Optional[str] = None


# ──────────────────────────────────────────────────────────────────────────────
# Tool Tester
# ──────────────────────────────────────────────────────────────────────────────

class PipecatToolTester:
    """Test harness for Pipecat tools."""
    
    def __init__(self) -> None:
        self.tools: Dict[str, Any] = {}
        self.handlers: Dict[str, Any] = {}
        self.execution_session: ToolExecutionSession | None = None
        self._initialized = False
        self._closed = False
    
    def initialize(self) -> None:
        """Load tools from Pipecat adapter."""
        if self._closed:
            raise RuntimeError("Tool tester is closed")
        if self._initialized:
            return
        
        from voice_agent.config import SETTINGS
        from voice_agent.tools import get_all_tools, get_tool_handlers
        from voice_agent.tools._crm_scope import CrmScopeError, resolve_standalone_crm_scope
        from voice_agent.tools._execution import ToolExecutionSession
        from voice_agent.tools.policy import build_runtime_context

        try:
            crm_scope = resolve_standalone_crm_scope(SETTINGS)
        except CrmScopeError:
            crm_scope = None
        
        try:
            runtime_context = build_runtime_context(crm_scope=crm_scope)
            self.execution_session = ToolExecutionSession.from_runtime_context(
                runtime_context,
                call_sid="tool-tester",
            )
            tools_list = get_all_tools(
                crm_scope=crm_scope,
                execution_session=self.execution_session,
            )
            self.handlers = get_tool_handlers(
                crm_scope=crm_scope,
                execution_session=self.execution_session,
            )

            for tool in tools_list:
                name = tool.get("function", {}).get("name")
                if name:
                    self.tools[name] = tool

            self._initialized = True
            logger.info("Loaded %d tools", len(self.tools))
        except BaseException:
            self.close()
            raise
    
    def list_tools(self) -> List[str]:
        """Get list of available tool names."""
        self.initialize()
        return sorted(self.tools.keys())
    
    def list_tools_by_category(self) -> Dict[str, List[str]]:
        """Get tools grouped by category."""
        self.initialize()
        result = {}
        for category, tool_names in TOOL_CATEGORIES.items():
            available = [t for t in tool_names if t in self.tools]
            if available:
                result[category] = available
        
        # Add uncategorized
        all_categorized = set()
        for tools in TOOL_CATEGORIES.values():
            all_categorized.update(tools)
        
        uncategorized = [t for t in self.tools if t not in all_categorized]
        if uncategorized:
            result["other"] = sorted(uncategorized)
        
        return result
    
    async def test_tool(
        self,
        tool_name: str,
        arguments: object = OMITTED_ARGUMENTS,
        *,
        invocation_id: str | None = None,
    ) -> ToolTestResult:
        """Test a single tool."""
        self.initialize()
        if self.execution_session is None:
            raise RuntimeError("Tool tester session was not initialized")
        
        if tool_name not in self.handlers:
            return ToolTestResult(
                tool_name=tool_name,
                success=False,
                duration_ms=0,
                result={
                    "success": False,
                    "error": f"Tool not found: {tool_name}",
                    "operation_status": "failed",
                    "effect_status": "not_started",
                    "uncertain": False,
                    "retryable": False,
                },
                error=f"Tool not found: {tool_name}",
            )
        
        handler = self.handlers[tool_name]
        try:
            args = parse_json_object(arguments)
        except (ToolInvocationRejected, ValueError) as exc:
            payload = exc.payload if isinstance(exc, ToolInvocationRejected) else {
                "success": False,
                "error": "tool_arguments_invalid_json",
                "operation_status": "failed",
                "effect_status": "not_started",
                "uncertain": False,
                "retryable": False,
            }
            return ToolTestResult(
                tool_name=tool_name,
                success=False,
                duration_ms=0,
                result=payload,
                error=str(payload.get("error", "tool_arguments_invalid_json")),
            )
        if invocation_id is None:
            call_id = str(uuid.uuid4())
        else:
            try:
                call_id = validate_invocation_id(invocation_id)
            except ToolInvocationRejected as exc:
                return ToolTestResult(
                    tool_name=tool_name,
                    success=False,
                    duration_ms=0,
                    result=exc.payload,
                    error=str(exc.payload.get("error", "tool_invocation_id_required")),
                )
        
        start = time.perf_counter()
        try:
            result = await invoke_generated_tool(
                handler=handler,
                execution_session=self.execution_session,
                tool_name=tool_name,
                arguments=args,
                invocation_id=call_id,
            )
            duration = (time.perf_counter() - start) * 1000
            success = result_is_success(result)
            logger.info(
                "Tool test outcome: %s",
                _tool_result_metadata(
                    tool_name=tool_name,
                    invocation_id=call_id,
                    payload=result,
                    success=success,
                ),
            )
            if not success:
                return ToolTestResult(
                    tool_name=tool_name,
                    success=False,
                    duration_ms=duration,
                    result=result,
                    error=str(result.get("error", "tool_execution_failed"))
                    if isinstance(result, dict)
                    else "tool_execution_failed",
                )

            return ToolTestResult(
                tool_name=tool_name,
                success=True,
                duration_ms=duration,
                result=result,
            )
            
        except asyncio.CancelledError:
            if self.execution_session is not None:
                self.execution_session.close()
            self._closed = True
            raise
        except ToolProtocolFault as exc:
            if self.execution_session is not None:
                self.execution_session.close()
            self._closed = True
            duration = (time.perf_counter() - start) * 1000
            return ToolTestResult(
                tool_name=tool_name,
                success=False,
                duration_ms=duration,
                result=exc.payload,
                error=str(exc),
            )
        except Exception as e:
            if self.execution_session is not None:
                self.execution_session.close()
            self._closed = True
            duration = (time.perf_counter() - start) * 1000
            return ToolTestResult(
                tool_name=tool_name,
                success=False,
                duration_ms=duration,
                result=None,
                error=str(e),
            )
    
    async def test_category(self, category: str) -> List[ToolTestResult]:
        """Test all tools in a category."""
        self.initialize()
        
        tool_names = TOOL_CATEGORIES.get(category, [])
        if not tool_names:
            logger.warning("Unknown category: %s", category)
            return []
        
        results = []
        for name in tool_names:
            if name in self.handlers:
                result = await self.test_tool(name)
                results.append(result)
        
        return results

    def close(self) -> None:
        """Close the owned tool execution session."""
        if self.execution_session is not None:
            self.execution_session.close()
        self._closed = True


# ──────────────────────────────────────────────────────────────────────────────
# Output Formatting
# ──────────────────────────────────────────────────────────────────────────────

def print_result(result: ToolTestResult, verbose: bool = False) -> None:
    """Print a test result."""
    icon = "✅" if result.success else "❌"
    status = "PASS" if result.success else "FAIL"
    
    print(f"{icon} {result.tool_name} [{status}] ({result.duration_ms:.1f}ms)")
    
    if result.error:
        print(f"   Error: {result.error}")
    
    if verbose and result.result:
        result_str = json.dumps(result.result, indent=2, default=str)[:500]
        print(f"   Result: {result_str}")


def print_summary(results: List[ToolTestResult]) -> None:
    """Print test summary."""
    passed = sum(1 for r in results if r.success)
    failed = len(results) - passed
    total_time = sum(r.duration_ms for r in results)
    
    print()
    print("=" * 50)
    print(f"Summary: {passed}/{len(results)} passed, {failed} failed")
    print(f"Total time: {total_time:.1f}ms")
    print("=" * 50)


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pipecat tool tester")
    parser.add_argument(
        "--tool",
        help="Specific tool to test",
    )
    parser.add_argument(
        "--args",
        help="JSON string of arguments for the tool",
    )
    parser.add_argument(
        "--category",
        choices=list(TOOL_CATEGORIES.keys()),
        help="Test all tools in a category",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all available tools",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Show detailed results",
    )
    parser.add_argument(
        "--log-level",
        default="WARNING",
        help="Python log level",
    )
    return parser.parse_args()


async def main_async(args: argparse.Namespace) -> int:
    tester = PipecatToolTester()
    try:
        if args.list:
            categories = tester.list_tools_by_category()
            print("\nAvailable Tools by Category:\n")
            for category, tools in categories.items():
                print(f"  {category.upper()}:")
                for tool in tools:
                    print(f"    - {tool}")
                print()
            return 0

        if args.tool:
            tool_args: object = OMITTED_ARGUMENTS
            if args.args is not None:
                try:
                    tool_args = parse_json_object(args.args)
                except (ToolInvocationRejected, ValueError) as e:
                    print(f"Error parsing --args: {e}")
                    return 1

            print(f"\nTesting tool: {args.tool}")
            print("-" * 40)

            result = await tester.test_tool(args.tool, tool_args)
            print_result(result, verbose=args.verbose)

            return 0 if result.success else 1

        if args.category:
            print(f"\nTesting category: {args.category}")
            print("-" * 40)

            results = await tester.test_category(args.category)
            for result in results:
                print_result(result, verbose=args.verbose)

            print_summary(results)

            failed = sum(1 for r in results if not r.success)
            return 1 if failed > 0 or not results else 0

        print("\nNo tool/category specified. Testing utility tools...")
        print("-" * 40)

        results = await tester.test_category("utility")
        for result in results:
            print_result(result, verbose=args.verbose)

        print_summary(results)
        failed = sum(1 for r in results if not r.success)
        return 1 if failed > 0 or not results else 0
    finally:
        tester.close()


def main() -> int:
    repo_root = _ensure_repo_on_path()
    _load_env(repo_root)
    
    args = _parse_args()
    
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.WARNING))
    
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())

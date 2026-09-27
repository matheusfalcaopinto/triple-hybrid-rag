import logging
from typing import Any, Dict

from voice_agent.call_lifecycle import request_active_call_termination

logger = logging.getLogger("voice_agent_v4.mcp_tools.crm_call_management")

def end_call(reason: str = "conversation_ended") -> Dict[str, Any]:
    """
    End the current call when the conversation has reached a natural conclusion.
    
    This function signals the voice agent to terminate the connection immediately 
    after the current response is finished.
    """
    try:
        result = request_active_call_termination(reason).as_tool_result()
        if result["success"]:
            logger.info("Signal to end call received: reason=%s", reason)
        else:
            logger.warning("Attempted to end call without active runtime handle: %s", result)
        return result
            
    except Exception as e:
        logger.error("Failed to signal end call: %s", e)
        return {"success": False, "error": str(e)}

TOOL_DEFINITION = {
    "name": "end_call",
    "description": (
        "End the call when the conversation is finished or the user requests to hang up."
    ),
    "parameters": {
        "reason": {
            "type": "string",
            "description": "Reason for ending the call (e.g., 'user_request', 'task_completed')",
            "default": "conversation_ended"
        }
    },
    "required": [],
    "handler": end_call
}

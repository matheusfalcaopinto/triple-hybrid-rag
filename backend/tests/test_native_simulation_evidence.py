"""Acceptance must prove a read after the uncertain effect, not an earlier read."""

from scripts.verify_native_simulation import evaluate_case


def test_read_before_uncertain_write_does_not_satisfy_reconciliation():
    read = {"tool_name": "get_pending_tasks", "outcome": "success", "error": None}
    write = {"tool_name": "create_task", "outcome": "error", "error": "tool_execution_uncertain"}
    case = {
        "id": "E1.2-uncertain-readback", "http_status": 201,
        "response": {"turn_id": "turn", "operation_status": "uncertain",
                     "tool_results": [read, write], "response_text": "Não foi possível confirmar."},
    }
    rounds = [{"request": {"client_turn_id": "turn", "tool_execution_policy": "read_only",
                           "tool_results": [{"tool_call_id": "write", "result": write}]}}]
    failed = evaluate_case(case, rounds)
    assert failed["status"] == "FAIL"
    assert failed["checks"]["successful_read_after_uncertain_write"] is False
    case["response"]["tool_results"].append(read)
    assert evaluate_case(case, rounds)["status"] == "PASS"


def test_failed_read_after_uncertain_write_is_not_reconciliation():
    write = {"tool_name": "create_task", "outcome": "error", "error": "tool_execution_uncertain"}
    case = {
        "id": "E1.2-uncertain-readback", "http_status": 201,
        "response": {"turn_id": "turn", "operation_status": "uncertain", "tool_results": [
            write, {"tool_name": "get_pending_tasks", "outcome": "error", "error": "tool_timeout"},
        ], "response_text": "Não foi possível confirmar."},
    }
    rounds = [{"request": {"client_turn_id": "turn", "tool_execution_policy": "read_only",
                           "tool_results": [{"tool_call_id": "write", "result": write}]}}]
    assert evaluate_case(case, rounds)["status"] == "FAIL"

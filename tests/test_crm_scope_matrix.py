from __future__ import annotations

import json
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from typing import Any
from unittest.mock import patch
from uuid import UUID

import pytest

from voice_agent.tools._crm_scope import ResolvedCrmScope
from voice_agent.utils.db import _StubSupabaseClient, _StubTable


@dataclass(frozen=True)
class CrmOperation:
    family: str
    name: str
    module: str
    args: tuple[Any, ...] = ()
    kwargs: dict[str, Any] | None = None
    missing_scope_error: str = "crm_scope_unconfigured"

    @property
    def id(self) -> str:
        return f"{self.family}.{self.name}"


CUSTOMER_ID_A = "customer-a"
FACT_ID_A = "fact-a"
CALL_ID_A = "call-a"
TASK_ID_A = "task-a"
KB_ID_A = "kb-a"
SHARED_PHONE = "+5511999990001"
ORG_A = "11111111-1111-4111-8111-111111111111"
ORG_B = "22222222-2222-4222-8222-222222222222"
LEAK_SENTINEL = "org-a-secret"


CRM_OPERATIONS = (
    CrmOperation("customer", "get_customer_by_phone", "crm_customer", args=(SHARED_PHONE,)),
    CrmOperation("customer", "get_customer_by_id", "crm_customer", args=(CUSTOMER_ID_A,)),
    CrmOperation(
        "customer",
        "create_customer",
        "crm_customer",
        kwargs={"phone": "+5511999990002", "name": "Created Customer"},
    ),
    CrmOperation(
        "customer",
        "update_customer_status",
        "crm_customer",
        args=(CUSTOMER_ID_A, "contacted"),
    ),
    CrmOperation(
        "customer",
        "update_customer_info",
        "crm_customer",
        kwargs={"customer_id": CUSTOMER_ID_A, "name": "Updated"},
    ),
    CrmOperation("customer", "search_customers", "crm_customer", args=("Alice",)),
    CrmOperation("facts", "get_customer_facts", "crm_facts", kwargs={"customer_id": CUSTOMER_ID_A}),
    CrmOperation(
        "facts",
        "add_customer_fact",
        "crm_facts",
        kwargs={
            "customer_id": CUSTOMER_ID_A,
            "fact_type": "preference",
            "content": "Prefers morning calls",
        },
    ),
    CrmOperation(
        "facts",
        "get_facts_by_type",
        "crm_facts",
        args=(CUSTOMER_ID_A, "preference"),
    ),
    CrmOperation("facts", "search_customers_by_fact", "crm_facts", args=("morning",)),
    CrmOperation("facts", "delete_customer_fact", "crm_facts", args=(FACT_ID_A,)),
    CrmOperation("calls", "get_call_history", "crm_calls", args=(CUSTOMER_ID_A,)),
    CrmOperation("calls", "get_last_call", "crm_calls", args=(CUSTOMER_ID_A,)),
    CrmOperation(
        "calls",
        "save_call_summary",
        "crm_calls",
        kwargs={"customer_id": CUSTOMER_ID_A, "summary": "Customer asked for follow up"},
    ),
    CrmOperation("calls", "update_call_transcript", "crm_calls", args=(CALL_ID_A, "transcript")),
    CrmOperation("calls", "get_calls_by_outcome", "crm_calls", args=("interested",)),
    CrmOperation(
        "calls",
        "create_call_record",
        "crm_calls",
        kwargs={"call_id": "call-new", "customer_id": CUSTOMER_ID_A},
    ),
    CrmOperation("calls", "get_transcript", "crm_calls", args=(CALL_ID_A,)),
    CrmOperation("tasks", "get_pending_tasks", "crm_tasks", args=(CUSTOMER_ID_A,)),
    CrmOperation("tasks", "get_all_pending_tasks", "crm_tasks"),
    CrmOperation(
        "tasks",
        "create_task",
        "crm_tasks",
        kwargs={"customer_id": CUSTOMER_ID_A, "description": "Send proposal"},
    ),
    CrmOperation("tasks", "complete_task", "crm_tasks", args=(TASK_ID_A,)),
    CrmOperation(
        "tasks",
        "update_task",
        "crm_tasks",
        kwargs={"task_id": TASK_ID_A, "priority": "urgent"},
    ),
    CrmOperation("tasks", "get_overdue_tasks", "crm_tasks"),
    CrmOperation("tasks", "delete_task", "crm_tasks", args=(TASK_ID_A,)),
    CrmOperation("knowledge", "search_knowledge_base", "crm_knowledge", args=("pricing",)),
    CrmOperation("knowledge", "get_knowledge_by_category", "crm_knowledge", args=("faq",)),
    CrmOperation("knowledge", "get_knowledge_by_id", "crm_knowledge", args=(KB_ID_A,)),
    CrmOperation(
        "knowledge",
        "add_knowledge_item",
        "crm_knowledge",
        kwargs={"category": "faq", "content": "Pricing answer"},
    ),
    CrmOperation(
        "knowledge",
        "update_knowledge_item",
        "crm_knowledge",
        kwargs={"kb_id": KB_ID_A, "title": "Updated pricing"},
    ),
    CrmOperation("knowledge", "delete_knowledge_item", "crm_knowledge", args=(KB_ID_A,)),
    CrmOperation("knowledge", "list_categories", "crm_knowledge"),
    CrmOperation("scripts", "get_call_script", "crm_scripts", args=("inbound_support",)),
    CrmOperation("scripts", "get_all_call_scripts", "crm_scripts"),
    CrmOperation(
        "scripts",
        "get_objection_handler",
        "crm_scripts",
        args=("inbound_support", "price"),
    ),
    CrmOperation("scripts", "list_objections", "crm_scripts", args=("inbound_support",)),
)

INVALID_SCOPE_CARRIERS = (
    "not-a-scope",
    ResolvedCrmScope(org_id=UUID(ORG_A), source="forged"),  # type: ignore[arg-type]
    ResolvedCrmScope(org_id="not-a-uuid"),  # type: ignore[arg-type]
)


def _import_tool_module(module_name: str):
    return __import__(f"voice_agent.tools.{module_name}", fromlist=["*"])


def _call_operation(operation: CrmOperation) -> dict[str, Any]:
    handler: Callable[..., dict[str, Any]] = getattr(
        _import_tool_module(operation.module),
        operation.name,
    )
    return handler(*(operation.args or ()), **(operation.kwargs or {}))


def _call_operation_scoped(operation: CrmOperation, org_id: str) -> dict[str, Any]:
    return _call_operation_with_scope(operation, ResolvedCrmScope(org_id=UUID(org_id)))


def _call_operation_with_scope(operation: CrmOperation, scope: object) -> dict[str, Any]:
    handler: Callable[..., dict[str, Any]] = getattr(
        _import_tool_module(operation.module),
        operation.name,
    )
    return handler(
        *(operation.args or ()),
        **(operation.kwargs or {}),
        _crm_scope=scope,
    )


def _assert_scope_unconfigured(result: dict[str, Any]) -> None:
    assert result.get("error") == "crm_scope_unconfigured" or (
        result.get("success") is True
        and result.get("provider_available") is False
        and result.get("results") == []
        and result.get("message") == "Knowledge search is not configured yet."
    )


class _MatrixStubTable(_StubTable):
    def insert(self, data: Any) -> "_MatrixStubTable":
        if isinstance(data, dict):
            data = dict(data)
            data.setdefault("id", f"{self.name}-generated")
        elif isinstance(data, list):
            data = [
                {**row, "id": row.get("id", f"{self.name}-generated-{index}")}
                for index, row in enumerate(data)
                if isinstance(row, dict)
            ]
        return super().insert(data)


class _MatrixSupabaseClient(_StubSupabaseClient):
    def _seed(self) -> None:
        self.store["organizations"] = [{"id": ORG_A, "name": "Scoped Org"}]
        self.store["customers"] = [
            {
                "id": CUSTOMER_ID_A,
                "org_id": ORG_A,
                "phone": SHARED_PHONE,
                "name": f"Alice {LEAK_SENTINEL}",
                "email": "alice@example.com",
                "company": f"Acme {LEAK_SENTINEL}",
                "role": "buyer",
                "status": "active",
                "has_whatsapp": True,
                "whatsapp_number": SHARED_PHONE,
                "updated_at": "2025-01-01T10:00:00Z",
            }
        ]
        self.store["customer_facts"] = [
            {
                "id": FACT_ID_A,
                "org_id": ORG_A,
                "customer_id": CUSTOMER_ID_A,
                "fact_type": "preference",
                "content": f"Prefers morning calls {LEAK_SENTINEL}",
                "confidence": 0.9,
                "learned_from_call": CALL_ID_A,
                "created_at": "2025-01-02T12:00:00Z",
                "customers": {
                    "id": CUSTOMER_ID_A,
                    "org_id": ORG_A,
                    "name": f"Alice {LEAK_SENTINEL}",
                    "company": f"Acme {LEAK_SENTINEL}",
                    "phone": SHARED_PHONE,
                    "updated_at": "2025-01-01T10:00:00Z",
                },
                "customers.org_id": ORG_A,
            }
        ]
        self.store["calls"] = [
            {
                "id": CALL_ID_A,
                "call_id": CALL_ID_A,
                "org_id": ORG_A,
                "customer_id": CUSTOMER_ID_A,
                "call_date": "2025-01-05T15:30:00Z",
                "duration_seconds": 300,
                "call_type": "outbound_followup",
                "outcome": "interested",
                "summary": f"Discussed product demo {LEAK_SENTINEL}",
                "sentiment": "positive",
                "next_action": "Send proposal",
                "next_action_date": "2025-01-07",
                "transcript": f"Transcript {LEAK_SENTINEL}",
                "customers": {
                    "org_id": ORG_A,
                    "name": f"Alice {LEAK_SENTINEL}",
                    "company": f"Acme {LEAK_SENTINEL}",
                    "phone": SHARED_PHONE,
                },
                "customers.org_id": ORG_A,
            }
        ]
        self.store["action_items"] = [
            {
                "id": TASK_ID_A,
                "org_id": ORG_A,
                "customer_id": CUSTOMER_ID_A,
                "created_in_call": CALL_ID_A,
                "task_type": "follow_up",
                "description": f"Send proposal {LEAK_SENTINEL}",
                "due_date": "2025-01-08",
                "status": "pending",
                "priority": "high",
                "assigned_to": "agent_007",
                "completed_at": None,
                "customers": {
                    "org_id": ORG_A,
                    "name": f"Alice {LEAK_SENTINEL}",
                    "company": f"Acme {LEAK_SENTINEL}",
                    "phone": SHARED_PHONE,
                },
                "customers.org_id": ORG_A,
            }
        ]
        self.store["knowledge_base"] = [
            {
                "id": KB_ID_A,
                "org_id": ORG_A,
                "category": "faq",
                "title": f"Pricing overview {LEAK_SENTINEL}",
                "content": f"Pricing answer {LEAK_SENTINEL}",
                "keywords": "pricing faq",
                "source_document": None,
                "created_at": "2025-01-03T09:00:00Z",
                "updated_at": "2025-01-03T09:00:00Z",
                "access_count": 1,
            }
        ]
        self.store["call_scripts"] = [
            {
                "id": "script-a",
                "org_id": ORG_A,
                "name": f"Inbound script {LEAK_SENTINEL}",
                "call_type": "inbound_support",
                "industry": None,
                "greeting": f"Olá {LEAK_SENTINEL}",
                "qualification_questions": ["Need help?"],
                "objection_handlers": {"price": f"Value response {LEAK_SENTINEL}"},
                "call_goals": ["Resolve"],
                "closing_statements": "Obrigado",
                "active": True,
                "created_at": "2025-01-04T10:00:00Z",
            }
        ]

    def table(self, name: str) -> _MatrixStubTable:
        return _MatrixStubTable(name, self.store)


def _row_by_id(rows: list[dict[str, Any]], row_id: str) -> dict[str, Any] | None:
    return next((row for row in rows if row.get("id") == row_id), None)


def _assert_own_result_shape(operation: CrmOperation, result: dict[str, Any]) -> None:
    if operation.name in {"get_customer_by_phone", "get_customer_by_id"}:
        assert result["found"] is True
        assert result["id"] == CUSTOMER_ID_A
        assert result["org_id"] == ORG_A
    elif operation.name == "create_customer":
        assert result["success"] is True
        assert result["phone"] == "+5511999990002"
    elif operation.name == "update_customer_status":
        assert result["success"] is True
        assert result["customer_id"] == CUSTOMER_ID_A
        assert result["new_status"] == "contacted"
    elif operation.name == "update_customer_info":
        assert result["success"] is True
        assert result["customer_id"] == CUSTOMER_ID_A
        assert result["updated_fields"]["name"] == "Updated"
    elif operation.name == "search_customers":
        assert result["success"] is True
        assert result["count"] == 1
        assert result["customers"][0]["customer_id"] == CUSTOMER_ID_A
    elif operation.name == "get_customer_facts":
        assert result["customer_id"] == CUSTOMER_ID_A
        assert result["facts"][0]["fact_id"] == FACT_ID_A
    elif operation.name == "add_customer_fact":
        assert result["success"] is True
        assert result["customer_id"] == CUSTOMER_ID_A
        assert result["fact_type"] == "preference"
    elif operation.name == "get_facts_by_type":
        assert result["success"] is True
        assert result["count"] == 1
        assert result["facts"][0]["fact_id"] == FACT_ID_A
    elif operation.name == "search_customers_by_fact":
        assert result["success"] is True
        assert result["count"] == 1
        assert result["customers"][0]["customer_id"] == CUSTOMER_ID_A
    elif operation.name == "delete_customer_fact":
        assert result["success"] is True
        assert result["fact_id"] == FACT_ID_A
    elif operation.name == "get_call_history":
        assert result["customer_id"] == CUSTOMER_ID_A
        assert result["call_count"] == 1
        assert result["calls"][0]["call_id"] == CALL_ID_A
    elif operation.name == "get_last_call":
        assert result["found"] is True
        assert result["call_id"] == CALL_ID_A
    elif operation.name == "save_call_summary":
        assert result["success"] is True
        assert result["customer_id"] == CUSTOMER_ID_A
    elif operation.name == "update_call_transcript":
        assert result["success"] is True
        assert result["call_id"] == CALL_ID_A
    elif operation.name == "get_calls_by_outcome":
        assert result["success"] is True
        assert result["count"] == 1
        assert result["calls"][0]["call_id"] == CALL_ID_A
    elif operation.name == "create_call_record":
        assert result["success"] is True
        assert result["call_id"] == "call-new"
    elif operation.name == "get_transcript":
        assert result["success"] is True
        assert result["call_id"] == CALL_ID_A
        assert LEAK_SENTINEL in result["transcript"]
    elif operation.name == "get_pending_tasks":
        assert result["success"] is True
        assert result["task_count"] == 1
        assert result["tasks"][0]["task_id"] == TASK_ID_A
    elif operation.name in {"get_all_pending_tasks", "get_overdue_tasks"}:
        assert result["success"] is True
        count_key = "task_count" if operation.name == "get_all_pending_tasks" else "overdue_count"
        assert result[count_key] == 1
        assert result["tasks"][0]["task_id"] == TASK_ID_A
    elif operation.name == "create_task":
        assert result["success"] is True
        assert result["customer_id"] == CUSTOMER_ID_A
        assert result["description"] == "Send proposal"
    elif operation.name in {"complete_task", "update_task", "delete_task"}:
        assert result["success"] is True
        assert result["task_id"] == TASK_ID_A
    elif operation.name == "search_knowledge_base":
        assert result["success"] is True
        assert result["result_count"] == 1
        assert result["results"][0]["kb_id"] == KB_ID_A
    elif operation.name == "get_knowledge_by_category":
        assert result["success"] is True
        assert result["result_count"] == 1
        assert result["results"][0]["kb_id"] == KB_ID_A
    elif operation.name == "get_knowledge_by_id":
        assert result["found"] is True
        assert result["kb_id"] == KB_ID_A
    elif operation.name == "add_knowledge_item":
        assert result["success"] is True
        assert result["category"] == "faq"
    elif operation.name in {"update_knowledge_item", "delete_knowledge_item"}:
        assert result["success"] is True
        assert result["kb_id"] == KB_ID_A
    elif operation.name == "list_categories":
        assert result["success"] is True
        assert result["categories"] == [{"category": "faq", "entry_count": 1}]
    elif operation.name == "get_call_script":
        assert result["found"] is True
        assert result["script_id"] == "script-a"
    elif operation.name == "get_all_call_scripts":
        assert result["success"] is True
        assert result["script_count"] == 1
        assert result["scripts"][0]["script_id"] == "script-a"
    elif operation.name == "get_objection_handler":
        assert result["found"] is True
        assert result["response"] == f"Value response {LEAK_SENTINEL}"
    elif operation.name == "list_objections":
        assert result["found"] is True
        assert result["objection_count"] == 1
    else:  # pragma: no cover - inventory guard should make this unreachable.
        raise AssertionError(f"Missing own-shape assertion for {operation.id}")


def _assert_own_store_after_mutation(
    operation: CrmOperation,
    client: _MatrixSupabaseClient,
    result: dict[str, Any],
) -> None:
    if operation.name == "create_customer":
        row = _row_by_id(client.store["customers"], result["customer_id"])
        assert row is not None
        assert row["org_id"] == ORG_A
        assert row["phone"] == "+5511999990002"
    elif operation.name == "update_customer_status":
        assert _row_by_id(client.store["customers"], CUSTOMER_ID_A)["status"] == "contacted"
    elif operation.name == "update_customer_info":
        assert _row_by_id(client.store["customers"], CUSTOMER_ID_A)["name"] == "Updated"
    elif operation.name == "add_customer_fact":
        row = _row_by_id(client.store["customer_facts"], result["fact_id"])
        assert row is not None
        assert row["org_id"] == ORG_A
        assert row["customer_id"] == CUSTOMER_ID_A
    elif operation.name == "delete_customer_fact":
        assert _row_by_id(client.store["customer_facts"], FACT_ID_A) is None
    elif operation.name == "save_call_summary":
        row = _row_by_id(client.store["calls"], result["call_id"])
        assert row is not None
        assert row["org_id"] == ORG_A
        assert row["summary"] == "Customer asked for follow up"
    elif operation.name == "update_call_transcript":
        assert _row_by_id(client.store["calls"], CALL_ID_A)["transcript"] == "transcript"
    elif operation.name == "create_call_record":
        row = _row_by_id(client.store["calls"], "call-new")
        assert row is not None
        assert row["org_id"] == ORG_A
        assert row["customer_id"] == CUSTOMER_ID_A
    elif operation.name == "create_task":
        row = _row_by_id(client.store["action_items"], result["task_id"])
        assert row is not None
        assert row["org_id"] == ORG_A
        assert row["description"] == "Send proposal"
    elif operation.name == "complete_task":
        row = _row_by_id(client.store["action_items"], TASK_ID_A)
        assert row["status"] == "completed"
        assert row["completed_at"] is not None
    elif operation.name == "update_task":
        assert _row_by_id(client.store["action_items"], TASK_ID_A)["priority"] == "urgent"
    elif operation.name == "delete_task":
        assert _row_by_id(client.store["action_items"], TASK_ID_A) is None
    elif operation.name == "add_knowledge_item":
        row = _row_by_id(client.store["knowledge_base"], result["kb_id"])
        assert row is not None
        assert row["org_id"] == ORG_A
        assert row["content"] == "Pricing answer"
    elif operation.name == "update_knowledge_item":
        assert _row_by_id(client.store["knowledge_base"], KB_ID_A)["title"] == "Updated pricing"
    elif operation.name == "delete_knowledge_item":
        assert _row_by_id(client.store["knowledge_base"], KB_ID_A) is None


def _assert_foreign_result_shape(operation: CrmOperation, result: dict[str, Any]) -> None:
    if operation.name in {"get_customer_by_phone", "get_customer_by_id"}:
        assert result["found"] is False
    elif operation.name == "create_customer":
        assert result["success"] is True
        assert result["phone"] == "+5511999990002"
    elif operation.name in {"search_customers", "search_customers_by_fact"}:
        assert result["success"] is True
        assert result["count"] == 0
    elif operation.name in {"get_all_pending_tasks", "get_overdue_tasks"}:
        assert result["success"] is True
        assert result["tasks"] == []
    elif operation.name == "get_calls_by_outcome":
        assert result["success"] is True
        assert result["count"] == 0
    elif operation.name == "search_knowledge_base":
        assert result["success"] is True
        assert result["result_count"] == 0
        assert result["results"] == []
    elif operation.name == "get_knowledge_by_category":
        assert result["success"] is True
        assert result["result_count"] == 0
        assert result["results"] == []
    elif operation.name == "add_knowledge_item":
        assert result["success"] is True
        assert result["category"] == "faq"
    elif operation.name == "list_categories":
        assert result["success"] is True
        assert result["categories"] == []
    elif operation.name == "get_call_script":
        assert result["found"] is False
        assert result["call_type"] == "inbound_support"
    elif operation.name == "get_all_call_scripts":
        assert result["success"] is True
        assert result["script_count"] == 0
        assert result["scripts"] == []
    elif operation.name in {"get_objection_handler", "list_objections"}:
        assert result["found"] is False
    elif operation.name in {"complete_task", "update_task", "delete_task"}:
        assert result["success"] is False
    elif operation.name == "get_knowledge_by_id":
        assert result["found"] is False
    elif operation.name in {"update_knowledge_item", "delete_knowledge_item"}:
        assert result["success"] is False
        assert result["kb_id"] == KB_ID_A
        assert "No knowledge base entry found" in result["message"]
    else:
        assert "not found" in json.dumps(result, sort_keys=True, default=str).lower()


def _assert_foreign_store_after_operation(
    operation: CrmOperation,
    before: dict[str, list[dict[str, Any]]],
    client: _MatrixSupabaseClient,
    result: dict[str, Any],
) -> None:
    assert _row_by_id(client.store["customers"], CUSTOMER_ID_A) == _row_by_id(
        before["customers"],
        CUSTOMER_ID_A,
    )
    assert _row_by_id(client.store["customer_facts"], FACT_ID_A) == _row_by_id(
        before["customer_facts"],
        FACT_ID_A,
    )
    assert _row_by_id(client.store["calls"], CALL_ID_A) == _row_by_id(before["calls"], CALL_ID_A)
    assert _row_by_id(client.store["action_items"], TASK_ID_A) == _row_by_id(
        before["action_items"],
        TASK_ID_A,
    )
    assert _row_by_id(client.store["knowledge_base"], KB_ID_A) == _row_by_id(
        before["knowledge_base"],
        KB_ID_A,
    )

    if operation.name == "create_customer":
        created = _row_by_id(client.store["customers"], result["customer_id"])
        assert created is not None
        assert created["org_id"] == ORG_B
    elif operation.name == "add_knowledge_item":
        created = _row_by_id(client.store["knowledge_base"], result["kb_id"])
        assert created is not None
        assert created["org_id"] == ORG_B


def _without_target_rows() -> _MatrixSupabaseClient:
    client = _MatrixSupabaseClient()
    for table_name in (
        "customers",
        "customer_facts",
        "calls",
        "action_items",
        "knowledge_base",
        "call_scripts",
    ):
        client.store[table_name] = []
    return client


def _normalized_foreign_result(result: dict[str, Any]) -> dict[str, Any]:
    normalized = deepcopy(result)
    if normalized.get("success") is True:
        normalized["customer_id"] = "<generated>" if "customer_id" in normalized else None
        normalized["fact_id"] = "<generated>" if "fact_id" in normalized else None
        normalized["call_id"] = "<generated>" if "call_id" in normalized else None
        normalized["task_id"] = "<generated>" if "task_id" in normalized else None
        normalized["kb_id"] = "<generated>" if "kb_id" in normalized else None
    return {key: value for key, value in normalized.items() if value is not None}


@pytest.mark.parametrize("operation", CRM_OPERATIONS, ids=lambda op: op.id)
def test_crm_operation_missing_scope_fails_before_client_query(operation: CrmOperation):
    """Every CRM operation denies missing scope before acquiring a CRM client."""
    patch_target = f"voice_agent.tools.{operation.module}.get_supabase_client"
    with patch(
        patch_target,
        side_effect=AssertionError("CRM query must not run without scope"),
    ) as get_client:
        result = _call_operation(operation)

    _assert_scope_unconfigured(result)
    get_client.assert_not_called()


@pytest.mark.parametrize("operation", CRM_OPERATIONS, ids=lambda op: op.id)
@pytest.mark.parametrize("invalid_scope", INVALID_SCOPE_CARRIERS)
def test_crm_operation_invalid_scope_fails_before_client_query(
    operation: CrmOperation,
    invalid_scope: object,
):
    """Every CRM operation denies malformed private scope before acquiring a CRM client."""
    patch_target = f"voice_agent.tools.{operation.module}.get_supabase_client"
    with patch(
        patch_target,
        side_effect=AssertionError("CRM query must not run with invalid scope"),
    ) as get_client:
        result = _call_operation_with_scope(operation, invalid_scope)

    assert result == {"success": False, "error": "crm_scope_invalid"}
    get_client.assert_not_called()


def test_crm_operation_inventory_covers_expected_36_operations():
    """Document the complete operation inventory required by the R02 matrix."""
    assert len(CRM_OPERATIONS) == 36
    assert {operation.family for operation in CRM_OPERATIONS} == {
        "customer",
        "facts",
        "calls",
        "tasks",
        "knowledge",
        "scripts",
    }


@pytest.mark.parametrize("operation", CRM_OPERATIONS, ids=lambda op: op.id)
def test_crm_operation_with_own_scope_can_execute_against_scoped_store(operation: CrmOperation):
    """Every CRM operation accepts an explicit trusted scope for scoped CRM access."""
    patch_target = f"voice_agent.tools.{operation.module}.get_supabase_client"
    client = _MatrixSupabaseClient()
    with patch(patch_target, return_value=client):
        result = _call_operation_scoped(operation, ORG_A)

    _assert_own_result_shape(operation, result)
    _assert_own_store_after_mutation(operation, client, result)


@pytest.mark.parametrize("operation", CRM_OPERATIONS, ids=lambda op: op.id)
def test_crm_operation_with_foreign_scope_does_not_return_own_org_rows(operation: CrmOperation):
    """Every CRM operation avoids leaking ORG_A rows when invoked under ORG_B scope."""
    patch_target = f"voice_agent.tools.{operation.module}.get_supabase_client"
    client = _MatrixSupabaseClient()
    before = deepcopy(client.store)
    with patch(patch_target, return_value=client):
        result = _call_operation_scoped(operation, ORG_B)

    _assert_foreign_result_shape(operation, result)
    _assert_foreign_store_after_operation(operation, before, client, result)
    assert LEAK_SENTINEL not in json.dumps(result, sort_keys=True, default=str)


@pytest.mark.parametrize("operation", CRM_OPERATIONS, ids=lambda op: op.id)
def test_crm_operation_foreign_existing_matches_absent_target_shape(operation: CrmOperation):
    """Foreign-scope access to an existing ORG_A ref is indistinguishable from absent data."""
    patch_target = f"voice_agent.tools.{operation.module}.get_supabase_client"
    client_with_foreign_target = _MatrixSupabaseClient()
    client_without_target = _without_target_rows()

    with patch(patch_target, return_value=client_with_foreign_target):
        foreign_existing = _call_operation_scoped(operation, ORG_B)
    with patch(patch_target, return_value=client_without_target):
        absent = _call_operation_scoped(operation, ORG_B)

    assert _normalized_foreign_result(foreign_existing) == _normalized_foreign_result(absent)

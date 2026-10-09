"""Regressions for CRM PostgREST raw OR grammar quoting.

Stub-backed cases prove local parser scoping/result-shape behavior only; they
are not proof of real SQL/PostgREST wildcard semantics.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch
from uuid import UUID

import pytest

from voice_agent.tools._crm_scope import ResolvedCrmScope
from voice_agent.tools.crm_calls import create_call_record
from voice_agent.tools.crm_customer import get_customer_by_phone, search_customers
from voice_agent.utils.db import _StubSupabaseClient, _StubTable

ORG_A = "11111111-1111-4111-8111-111111111111"
ORG_B = "22222222-2222-4222-8222-222222222222"


def _trusted_scope(org_id: str = ORG_A) -> ResolvedCrmScope:
    return ResolvedCrmScope(org_id=UUID(org_id), source="standalone_setting")


def _logic_literal(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _phone_filter(*aliases: str) -> str:
    return ",".join(f"phone.eq.{_logic_literal(alias)}" for alias in aliases)


def _phone_aliases(phone: str) -> tuple[str, str, str]:
    clean_phone = phone.replace(" ", "").replace("-", "").replace("(", "").replace(")", "")
    return phone, clean_phone, clean_phone.replace("+", "")


def _search_filter(query: str) -> str:
    pattern = _logic_literal(f"%{query}%")
    return f"name.ilike.{pattern},company.ilike.{pattern},email.ilike.{pattern}"


@pytest.mark.parametrize(
    ("phone", "aliases"),
    [
        (
            "+55 11 99999-0001",
            ("+55 11 99999-0001", "+5511999990001", "5511999990001"),
        ),
        ("+5511999990001", ("+5511999990001", "+5511999990001", "5511999990001")),
        ("5511999990001", ("5511999990001", "5511999990001", "5511999990001")),
        (
            '+55 "9,9\\9(9).:0001',
            ('+55 "9,9\\9(9).:0001', '+55"9,9\\99.:0001', '55"9,9\\99.:0001'),
        ),
    ],
    ids=["formatted", "clean", "no_plus", "quoted_comma_backslash_parens_period_colon"],
)
def test_get_customer_by_phone_quotes_each_raw_or_alias(
    phone: str,
    aliases: tuple[str, ...],
) -> None:
    response = MagicMock()
    response.data = []
    client = MagicMock()
    query = client.table.return_value.select.return_value.eq.return_value
    query.or_.return_value.execute.return_value = response

    with patch("voice_agent.tools.crm_customer.get_supabase_client", return_value=client):
        result = get_customer_by_phone(phone, _crm_scope=_trusted_scope())

    assert result == {
        "found": False,
        "message": f"No customer found with phone number: {phone}",
        "phone": phone,
    }
    client.table.assert_called_once_with("customers")
    client.table.return_value.select.assert_called_once_with("*")
    client.table.return_value.select.return_value.eq.assert_called_once_with("org_id", ORG_A)
    query.or_.assert_called_once_with(_phone_filter(*aliases))


@pytest.mark.parametrize(
    "query_text",
    [
        "Silva",
        "ACME%,_*/Foo",
        f'Silva",org_id.eq.{ORG_B}\\(.):*_%',
    ],
    ids=["plain", "wildcards_preserved", "quoted_comma_backslash_parens_period_colon"],
)
def test_search_customers_quotes_wildcard_preserving_raw_or_patterns(query_text: str) -> None:
    response = MagicMock()
    response.data = []
    client = MagicMock()
    scoped_query = client.table.return_value.select.return_value.eq.return_value
    limited_query = scoped_query.or_.return_value.order.return_value.limit.return_value
    limited_query.execute.return_value = response

    with patch("voice_agent.tools.crm_customer.get_supabase_client", return_value=client):
        result = search_customers(query_text, limit=7, _crm_scope=_trusted_scope())

    assert result == {"success": True, "count": 0, "query": query_text, "customers": []}
    client.table.assert_called_once_with("customers")
    client.table.return_value.select.assert_called_once_with(
        "id, phone, name, email, company, role, status, has_whatsapp, whatsapp_number"
    )
    client.table.return_value.select.return_value.eq.assert_called_once_with("org_id", ORG_A)
    scoped_query.or_.assert_called_once_with(_search_filter(query_text))
    scoped_query.or_.return_value.order.assert_called_once_with("updated_at", desc=True)
    scoped_query.or_.return_value.order.return_value.limit.assert_called_once_with(7)


@pytest.mark.parametrize(
    ("stored_phone", "expected_customer_id"),
    [
        ("+55 11 99999-0001", "customer-formatted"),
        ("+5511999990001", "customer-clean"),
        ("5511999990001", "customer-no-plus"),
    ],
    ids=["formatted", "clean", "no_plus"],
)
def test_get_customer_by_phone_keeps_existing_alias_matches_with_stub(
    stored_phone: str,
    expected_customer_id: str,
) -> None:
    client = _StubSupabaseClient()
    client.store["customers"] = [
        {
            "id": expected_customer_id,
            "org_id": ORG_A,
            "phone": stored_phone,
            "name": "Own alias",
        }
    ]

    with patch("voice_agent.tools.crm_customer.get_supabase_client", return_value=client):
        result = get_customer_by_phone("+55 11 99999-0001", _crm_scope=_trusted_scope())

    assert result["found"] is True
    assert result["id"] == expected_customer_id
    assert result["org_id"] == ORG_A


def test_get_customer_by_phone_quoted_malicious_alias_matches_only_scoped_stub_row() -> None:
    phone = f'+55 "9,9\\9(9).:{ORG_B}'
    client = _StubSupabaseClient()
    client.store["customers"] = [
        {"id": "foreign-first", "org_id": ORG_B, "phone": phone, "name": "Foreign"},
        {"id": "own-exact", "org_id": ORG_A, "phone": phone, "name": "Own"},
    ]

    with patch("voice_agent.tools.crm_customer.get_supabase_client", return_value=client):
        result = get_customer_by_phone(phone, _crm_scope=_trusted_scope())

    assert result["found"] is True
    assert result["id"] == "own-exact"
    assert result["org_id"] == ORG_A


def test_search_customers_quoted_malicious_query_matches_only_scoped_stub_row() -> None:
    # The stub locates .eq. before .ilike. even inside values; the exact .eq.
    # payload is covered by raw-query assertions above, not by that parser.
    query_text = f'Silva",org_id.neq.{ORG_B}\\(.):'
    client = _StubSupabaseClient()
    client.store["customers"] = [
        {
            "id": "foreign-first",
            "org_id": ORG_B,
            "phone": "+15550000002",
            "name": f"Foreign {query_text}",
        },
        {
            "id": "own-match",
            "org_id": ORG_A,
            "phone": "+15550000001",
            "name": f"Own {query_text}",
        },
    ]

    with patch("voice_agent.tools.crm_customer.get_supabase_client", return_value=client):
        result = search_customers(query_text, _crm_scope=_trusted_scope())

    assert result["success"] is True
    assert result["count"] == 1
    assert result["customers"][0]["customer_id"] == "own-match"
    assert result["customers"][0]["org_id"] == ORG_A


class _CountingStubSupabaseClient(_StubSupabaseClient):
    def __init__(self) -> None:
        super().__init__()
        self.table_names: list[str] = []

    def table(self, name: str) -> _StubTable:
        self.table_names.append(name)
        return super().table(name)


def test_create_call_record_quotes_phone_resolution_and_keeps_query_count_and_shape() -> None:
    phone = f'+55 "9,9\\9(9).:{ORG_B}'
    call_id = "call-filter-grammar"
    client = _CountingStubSupabaseClient()
    client.store["calls"] = []
    client.store["customers"] = [
        {"id": "foreign-first", "org_id": ORG_B, "phone": phone, "name": "Foreign"},
        {"id": "own-customer", "org_id": ORG_A, "phone": phone, "name": "Own"},
    ]

    with patch("voice_agent.tools.crm_calls.get_supabase_client", return_value=client):
        result = create_call_record(
            call_id=call_id,
            customer_id="unknown",
            customer_phone=phone,
            summary="grammar regression",
            _crm_scope=_trusted_scope(),
        )

    assert result == {
        "success": True,
        "call_id": call_id,
        "message": "Call record created successfully",
    }
    assert client.table_names == ["calls", "customers", "customers", "calls"]
    inserted = [row for row in client.store["calls"] if row["id"] == call_id]
    assert len(inserted) == 1
    assert inserted[0]["org_id"] == ORG_A
    assert inserted[0]["customer_id"] == "own-customer"


def test_create_call_record_quotes_phone_resolution_raw_or_with_two_existing_aliases() -> None:
    phone = f'+55 "9,9\\9(9).:{ORG_B}'
    response = MagicMock()
    response.data = []
    client = MagicMock()
    calls_query = (
        client.table.return_value.select.return_value.eq.return_value.eq.return_value
    )
    calls_query.execute.return_value = response
    customer_query = client.table.return_value.select.return_value.eq.return_value
    customer_query.or_.return_value.execute.return_value = response
    client.table.return_value.insert.return_value.execute.return_value = response

    with patch("voice_agent.tools.crm_calls.get_supabase_client", return_value=client):
        result = create_call_record(
            call_id="call-filter-grammar-unmatched",
            customer_id="unknown",
            customer_phone=phone,
            _crm_scope=_trusted_scope(),
        )

    assert result == {"error": "Valid customer_id required and could not be resolved from phone."}
    customer_query.or_.assert_called_once_with(_phone_filter(*_phone_aliases(phone)[:2]))

"""Tests for the non-RAG knowledge facade."""

import importlib
from unittest.mock import MagicMock, patch
from uuid import UUID

import pytest

from voice_agent.tools._crm_scope import ResolvedCrmScope

ORG_A = "11111111-1111-4111-8111-111111111111"


def _scope() -> ResolvedCrmScope:
    return ResolvedCrmScope(org_id=UUID(ORG_A), source="standalone_setting")


INVALID_SCOPE_CARRIERS = (
    "not-a-scope",
    ResolvedCrmScope(org_id=UUID(ORG_A), source="forged"),  # type: ignore[arg-type]
    ResolvedCrmScope(org_id="not-a-uuid"),  # type: ignore[arg-type]
)


def _crm_knowledge_module():
    return importlib.import_module("voice_agent.tools.crm_knowledge")


def _db_module():
    return importlib.import_module("voice_agent.utils.db")


def _mcp_server_class():
    return importlib.import_module("voice_agent.tools.server").MCPToolsServer


def test_tool_discovery_includes_search_knowledge_base():
    server = _mcp_server_class()()

    tool_names = {tool["name"] for tool in server.list_tools()}

    assert "search_knowledge_base" in tool_names


def test_search_knowledge_base_returns_disabled_response_when_provider_missing():
    search_knowledge_base = _crm_knowledge_module().search_knowledge_base

    with patch(
        "voice_agent.tools.crm_knowledge.get_supabase_client",
        side_effect=RuntimeError("missing config"),
    ):
        result = search_knowledge_base(query="pricing", category="faq", _crm_scope=_scope())

    assert result == {
        "success": True,
        "query": "pricing",
        "category": "faq",
        "result_count": 0,
        "search_type": "direct_lookup",
        "provider_available": False,
        "message": "Knowledge search is not configured yet.",
        "error": "crm_scope_unconfigured",
        "results": [],
    }


@pytest.mark.parametrize("invalid_scope", INVALID_SCOPE_CARRIERS)
def test_search_knowledge_base_invalid_scope_returns_stable_error_before_client(
    invalid_scope: object,
):
    search_knowledge_base = _crm_knowledge_module().search_knowledge_base

    with patch(
        "voice_agent.tools.crm_knowledge.get_supabase_client",
        side_effect=AssertionError("invalid CRM scope must fail before provider lookup"),
    ) as get_client:
        result = search_knowledge_base(query="pricing", _crm_scope=invalid_scope)

    assert result == {"success": False, "error": "crm_scope_invalid"}
    get_client.assert_not_called()


def test_search_knowledge_base_accepts_use_hybrid_and_still_disables_when_provider_missing():
    search_knowledge_base = _crm_knowledge_module().search_knowledge_base

    with patch(
        "voice_agent.tools.crm_knowledge.get_supabase_client",
        side_effect=RuntimeError("missing config"),
    ):
        result = search_knowledge_base(query="pricing", use_hybrid=True, _crm_scope=_scope())

    assert result["success"] is True
    assert result["provider_available"] is False
    assert result["results"] == []


def test_search_knowledge_base_quotes_postgrest_or_literals_with_reserved_chars():
    search_knowledge_base = _crm_knowledge_module().search_knowledge_base

    search_query = MagicMock()
    search_query.eq.return_value = search_query
    search_query.or_.return_value = search_query
    search_query.order.return_value = search_query
    search_query.limit.return_value = search_query
    search_query.execute.return_value = MagicMock(data=[])

    selected_table = MagicMock()
    selected_table.select.return_value = search_query
    mock_client = MagicMock()
    mock_client.table.return_value = selected_table

    with patch("voice_agent.tools.crm_knowledge.get_supabase_client", return_value=mock_client):
        result = search_knowledge_base(query='pricing, (enterprise) "plus"', _crm_scope=_scope())

    assert result["provider_available"] is True
    assert result["result_count"] == 0
    assert search_query.eq.call_args.args == ("org_id", ORG_A)
    assert search_query.or_.call_args.args[0] == (
        'title.ilike."%pricing, (enterprise) \\"plus\\"%",'
        'content.ilike."%pricing, (enterprise) \\"plus\\"%",'
        'keywords.ilike."%pricing, (enterprise) \\"plus\\"%"'
    )


def test_search_knowledge_base_reports_failed_backend_as_error():
    search_knowledge_base = _crm_knowledge_module().search_knowledge_base

    search_query = MagicMock()
    search_query.eq.return_value = search_query
    search_query.or_.return_value = search_query
    search_query.order.return_value = search_query
    search_query.limit.return_value = search_query
    search_query.execute.side_effect = ConnectionError("connection refused")

    selected_table = MagicMock()
    selected_table.select.return_value = search_query
    mock_client = MagicMock()
    mock_client.table.return_value = selected_table

    with patch("voice_agent.tools.crm_knowledge.get_supabase_client", return_value=mock_client):
        result = search_knowledge_base(query="pricing", _crm_scope=_scope())

    assert result["success"] is False
    assert result["provider_available"] is False
    assert result["result_count"] == 0
    assert result["results"] == []
    assert result["error"] == "Database error: connection refused"


def test_missing_supabase_config_does_not_return_synthetic_records(monkeypatch):
    db = _db_module()
    search_knowledge_base = _crm_knowledge_module().search_knowledge_base

    db.reset_supabase_client_for_tests()
    monkeypatch.delenv("SUPABASE_USE_STUB", raising=False)
    monkeypatch.setattr(db.SETTINGS, "supabase_url", "", raising=False)
    monkeypatch.setattr(db.SETTINGS, "supabase_service_role_key", "", raising=False)

    result = search_knowledge_base(query="pricing")

    assert result["success"] is True
    assert result["provider_available"] is False
    assert result["result_count"] == 0
    assert result["results"] == []
    assert "Pricing overview" not in str(result)


def test_explicit_stub_preserves_write_across_reads(monkeypatch):
    db = _db_module()
    crm_knowledge = _crm_knowledge_module()

    db.reset_supabase_client_for_tests()
    monkeypatch.setenv("SUPABASE_USE_STUB", "true")

    add_result = crm_knowledge.add_knowledge_item(
        category="faq",
        title="Persistent fixture",
        content="Persistent fixture answer survives cached stub reads",
        keywords="persistent fixture",
        _crm_scope=_scope(),
    )
    search_result = crm_knowledge.search_knowledge_base(
        query="persistent fixture",
        category="faq",
        _crm_scope=_scope(),
    )

    assert add_result["success"] is True
    assert search_result["success"] is True
    assert search_result["provider_available"] is True
    assert [item["title"] for item in search_result["results"]] == ["Persistent fixture"]


def test_stub_or_ilike_handles_quoted_commas_and_nonmatches(monkeypatch):
    db = _db_module()
    crm_knowledge = _crm_knowledge_module()

    db.reset_supabase_client_for_tests()
    monkeypatch.setenv("SUPABASE_USE_STUB", "true")

    crm_knowledge.add_knowledge_item(
        category="faq",
        title='Enterprise, "Plus" plan',
        content='The Enterprise, "Plus" plan includes priority support.',
        keywords='enterprise "plus"',
        _crm_scope=_scope(),
    )

    match_result = crm_knowledge.search_knowledge_base(
        query='Enterprise, "Plus"',
        category="faq",
        _crm_scope=_scope(),
    )
    miss_result = crm_knowledge.search_knowledge_base(
        query="definitely-not-present",
        category="faq",
        _crm_scope=_scope(),
    )

    assert [item["title"] for item in match_result["results"]] == ['Enterprise, "Plus" plan']
    assert miss_result["success"] is True
    assert miss_result["result_count"] == 0
    assert miss_result["results"] == []


def test_stub_or_ilike_respects_category_filter(monkeypatch):
    db = _db_module()
    crm_knowledge = _crm_knowledge_module()

    db.reset_supabase_client_for_tests()
    monkeypatch.setenv("SUPABASE_USE_STUB", "true")

    crm_knowledge.add_knowledge_item(
        category="general",
        title="General pricing",
        content="General pricing answer",
        keywords="pricing",
        _crm_scope=_scope(),
    )
    crm_knowledge.add_knowledge_item(
        category="faq",
        title="Pricing FAQ",
        content="Pricing FAQ answer",
        keywords="pricing",
        _crm_scope=_scope(),
    )

    general_result = crm_knowledge.search_knowledge_base(
        query="pricing",
        category="general",
        _crm_scope=_scope(),
    )
    faq_result = crm_knowledge.search_knowledge_base(
        query="pricing",
        category="faq",
        _crm_scope=_scope(),
    )

    assert {item["category"] for item in general_result["results"]} == {"general"}
    assert [item["title"] for item in faq_result["results"]] == ["Pricing FAQ"]


def test_stub_or_rejects_unsupported_filters(monkeypatch):
    db = _db_module()

    db.reset_supabase_client_for_tests()
    monkeypatch.setenv("SUPABASE_USE_STUB", "true")

    with pytest.raises(ValueError, match="Unsupported Supabase stub or_ expression"):
        (
            db.get_supabase_client()
            .table("knowledge_base")
            .select("*")
            .or_("title.cs.{pricing}")
            .execute()
        )


def test_add_knowledge_item_derives_title_when_omitted():
    add_knowledge_item = _crm_knowledge_module().add_knowledge_item

    mock_client = MagicMock()
    mock_client.table.return_value.insert.return_value.execute.return_value = MagicMock(data=[{}])

    with patch("voice_agent.tools.crm_knowledge.get_supabase_client", return_value=mock_client):
        result = add_knowledge_item(
            category="faq",
            content="First line\nSecond line",
            keywords="alpha beta",
            _crm_scope=_scope(),
        )

    assert result["success"] is True
    inserted_data = mock_client.table.return_value.insert.call_args.args[0]
    assert inserted_data["title"] == "First line"


def test_search_tool_definition_exposes_compatible_parameters():
    tool_definitions = _crm_knowledge_module().TOOL_DEFINITIONS

    search_definition = next(
        tool for tool in tool_definitions if tool["name"] == "search_knowledge_base"
    )
    add_definition = next(tool for tool in tool_definitions if tool["name"] == "add_knowledge_item")

    assert "use_hybrid" in search_definition["parameters"]
    assert search_definition["required"] == ["query"]
    assert "title" in add_definition["parameters"]
    assert add_definition["required"] == ["category", "content"]

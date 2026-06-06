"""
Tests for GDELT Event Ingestion Module

Tests 15-min polling, CAMEO event code parsing, entity/relation mapping.
All tests use deterministic JSON fixture data — no real network calls.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from triple_hybrid_rag.types import EntityType, RelationType

# ── Deterministic GDELT fixture data ──────────────────────────────────────────


def _make_doc_api_article(
    url: str = "https://example.com/article1",
    title: str = "Test Article",
    seendate: str = "20240101T120000Z",
    tone: float = 2.5,
    domain: str = "example.com",
    sourcecountry: str = "US",
    lang: str = "eng",
) -> dict[str, Any]:
    """Create a single GDELT doc API article dict for deterministic tests."""
    return {
        "url": url,
        "url_mobile": url,
        "title": title or "Untitled",
        "seendate": seendate,
        "socialimage": "",
        "domain": domain,
        "language": lang,
        "sourcecountry": sourcecountry,
        "tone": tone,
    }


def _make_doc_api_response(
    articles: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Create a GDELT doc API v2 response with mode=artlist format."""
    return {
        "articles": articles
        or [
            _make_doc_api_article(
                url="https://reuters.com/world/article1",
                title="World leaders meet for peace talks",
                seendate="20240101T120000Z",
                tone=-2.1,
                domain="reuters.com",
                sourcecountry="US",
            ),
            _make_doc_api_article(
                url="https://bbc.co.uk/news/article2",
                title="Protests erupt in capital city",
                seendate="20240101T120500Z",
                tone=-5.3,
                domain="bbc.co.uk",
                sourcecountry="GB",
            ),
            _make_doc_api_article(
                url="https://aljazeera.com/article3",
                title="Ceasefire agreement signed between factions",
                seendate="20240101T120800Z",
                tone=1.2,
                domain="aljazeera.com",
                sourcecountry="QA",
            ),
        ],
    }


# CAMEO event data fixtures (GDELT 1.0 / 2.0 Event API style)
def _make_cameo_event(
    global_event_id: int = 912345678,
    event_date: str = "20240101",
    actor1_name: str = "United States",
    actor1_country: str = "USA",
    actor2_name: str = "Russia",
    actor2_country: str = "RUS",
    event_code: str = "025",
    goldstein_scale: float = 3.5,
    avg_tone: float = 2.1,
    source_url: str = "https://example.com/event1",
    article_text: str = "Diplomatic appeal issued.",
) -> dict[str, Any]:
    """Create a single CAMEO event dict for deterministic tests."""
    return {
        "GlobalEventID": global_event_id,
        "EventDate": event_date,
        "Actor1Name": actor1_name,
        "Actor1CountryCode": actor1_country,
        "Actor2Name": actor2_name,
        "Actor2CountryCode": actor2_country,
        "EventCode": event_code,
        "GoldsteinScale": goldstein_scale,
        "AvgTone": avg_tone,
        "NumMentions": 15,
        "NumSources": 3,
        "NumArticles": 8,
        "SOURCEURL": source_url,
        "ArticleText": article_text,
    }


def _make_cameo_events_response(
    events: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Create a GDELT event API v2 response with events array format."""
    if events is None:
        events = [
            _make_cameo_event(
                global_event_id=912345678,
                event_date="20240101",
                actor1_name="United States",
                actor1_country="USA",
                actor2_name="Russia",
                actor2_country="RUS",
                event_code="025",
                goldstein_scale=3.5,
                avg_tone=2.1,
                source_url="https://reuters.com/event1",
                article_text="The United States appealed to Russia for diplomatic cooperation on trade.",
            ),
            _make_cameo_event(
                global_event_id=912345679,
                event_date="20240101",
                actor1_name="Protesters",
                actor1_country="FRA",
                actor2_name="Police",
                actor2_country="FRA",
                event_code="170",
                goldstein_scale=-10.0,
                avg_tone=-7.3,
                source_url="https://bbc.co.uk/event2",
                article_text="Protesters clashed with police forces near the parliament building in Paris.",
            ),
            _make_cameo_event(
                global_event_id=912345680,
                event_date="20240101",
                actor1_name="United Nations",
                actor1_country="UNO",
                actor2_name="Syria",
                actor2_country="SYR",
                event_code="030",
                goldstein_scale=7.0,
                avg_tone=4.5,
                source_url="https://aljazeera.com/event3",
                article_text="UN expresses intent to provide humanitarian aid to Syrian refugees.",
            ),
            _make_cameo_event(
                global_event_id=912345681,
                event_date="20240101",
                actor1_name="China",
                actor1_country="CHN",
                actor2_name="Japan",
                actor2_country="JPN",
                event_code="040",
                goldstein_scale=2.0,
                avg_tone=1.5,
                source_url="https://ap.org/event4",
                article_text="China and Japan begin consultations on trade agreement.",
            ),
        ]
    return {"events": events}


# ── Load gdelt module by file path (avoids optional package deps) ────────────


def _load_gdelt_module() -> Any:
    """Load the gdelt ingestion module by file path.

    Uses file path to avoid importing through the ingestion package which
    may trigger optional provider dependencies.
    """
    import importlib
    import sys
    from pathlib import Path

    gdelt_path = (
        Path(__file__).resolve().parent.parent
        / "src"
        / "triple_hybrid_rag"
        / "ingestion"
        / "gdelt.py"
    )
    spec = importlib.util.spec_from_file_location(
        "triple_hybrid_rag.ingestion.gdelt", str(gdelt_path)
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["triple_hybrid_rag.ingestion.gdelt"] = module
    spec.loader.exec_module(module)
    return module


# ── Tests ────────────────────────────────────────────────────────────────────


class TestCAMEOEventParsing:
    """Test parsing of CAMEO-coded event data from GDELT responses."""

    def test_parse_single_event_assigns_all_fields(self) -> None:
        """A well-formed CAMEO event dict maps every field to an internal event."""
        mod = _load_gdelt_module()
        raw = _make_cameo_event(event_code="025", goldstein_scale=3.5)
        events = mod.parse_events({"events": [raw]})
        assert len(events) == 1
        evt = events[0]
        assert evt.global_event_id == "912345678"
        assert evt.event_date == "20240101"
        assert evt.actor1_name == "United States"
        assert evt.actor1_country == "USA"
        assert evt.actor2_name == "Russia"
        assert evt.actor2_country == "RUS"
        assert evt.cameo_code == "025"
        assert evt.goldstein_scale == 3.5
        assert evt.avg_tone == 2.1
        assert evt.source_url == "https://example.com/event1"
        assert evt.article_text == "Diplomatic appeal issued."

    def test_parse_multiple_events_returns_all(self) -> None:
        """Parsing multiple events from a response returns one object per event."""
        mod = _load_gdelt_module()
        raw_events = _make_cameo_events_response()
        events = mod.parse_events(raw_events)
        assert len(events) == 4

    def test_parse_empty_events_array_returns_empty(self) -> None:
        """An empty events array produces an empty result list."""
        mod = _load_gdelt_module()
        events = mod.parse_events({"events": []})
        assert events == []

    def test_parse_missing_fields_defaults_safely(self) -> None:
        """Missing optional fields default to empty strings or 0.0 without raising."""
        mod = _load_gdelt_module()
        raw = {
            "GlobalEventID": 1,
            "EventDate": "20240101",
        }
        events = mod.parse_events({"events": [raw]})
        assert len(events) == 1
        evt = events[0]
        assert evt.actor1_name == ""
        assert evt.actor2_name == ""
        assert evt.cameo_code == ""
        assert evt.goldstein_scale == 0.0
        assert evt.avg_tone == 0.0
        assert evt.source_url == ""
        assert evt.article_text == ""

    def test_parse_non_dict_events_list_returns_empty(self) -> None:
        """Non-dict entries in the events list are safely skipped."""
        mod = _load_gdelt_module()
        # Valid event plus a non-dict
        raw_data = {
            "events": [
                _make_cameo_event(global_event_id=1),
                "not-a-dict",
                42,
                None,
            ]
        }
        events = mod.parse_events(raw_data)
        assert len(events) == 1
        assert events[0].global_event_id == "1"

    def test_parse_malformed_response_returns_empty(self) -> None:
        """A response without an 'events' key returns an empty list."""
        mod = _load_gdelt_module()
        events = mod.parse_events({})
        assert events == []
        events = mod.parse_events({"not_events": [1, 2, 3]})
        assert events == []


class TestCAMEOEventCodeDescriptions:
    """Test CAMEO event code → description mapping."""

    def test_appeal_code_025_has_description(self) -> None:
        """CAMEO 025 maps to 'Appeal' description."""
        mod = _load_gdelt_module()
        assert "025" in mod.CAMEO_CODES
        assert mod.CAMEO_CODES["025"] == "Appeal"

    def test_fight_code_170_has_description(self) -> None:
        """CAMEO 170 maps to 'Fight' description."""
        mod = _load_gdelt_module()
        assert "170" in mod.CAMEO_CODES
        assert mod.CAMEO_CODES["170"] == "Fight"

    def test_express_intent_code_030_has_description(self) -> None:
        """CAMEO 030 maps to 'Express intent to cooperate' description."""
        mod = _load_gdelt_module()
        assert "030" in mod.CAMEO_CODES
        assert "Express intent" in mod.CAMEO_CODES["030"]

    def test_consult_code_040_has_description(self) -> None:
        """CAMEO 040 maps to 'Consult' description."""
        mod = _load_gdelt_module()
        assert "040" in mod.CAMEO_CODES
        assert "Consult" in mod.CAMEO_CODES["040"]

    def test_unknown_code_falls_back_to_unknown(self) -> None:
        """An unmapped CAMEO code returns 'Unknown event'."""
        mod = _load_gdelt_module()
        result = mod.resolve_cameo_description("999")
        assert result == "Unknown event"
        result = mod.resolve_cameo_description("")
        assert result == "Unknown event"
        result = mod.resolve_cameo_description(None)
        assert result == "Unknown event"

    def test_all_defined_codes_are_three_digit_strings(self) -> None:
        """Every key in CAMEO_CODES is a 3-digit string."""
        mod = _load_gdelt_module()
        for code in mod.CAMEO_CODES:
            assert isinstance(code, str), f"code {code!r} is not str"
            assert len(code) == 3, f"code {code!r} is not 3 chars"
            assert code.isdigit(), f"code {code!r} is not all digits"


class TestEntityMapping:
    """Test mapping of CAMEO events to entity/relation tuples."""

    def test_actor_country_maps_to_location_entity(self) -> None:
        """Both actors with country codes map to LOCATION entities."""
        mod = _load_gdelt_module()
        event = mod.GDELTEvent(
            global_event_id="123",
            event_date="20240101",
            actor1_name="United States",
            actor1_country="USA",
            actor2_name="Russia",
            actor2_country="RUS",
            cameo_code="025",
            cameo_description="Appeal",
            goldstein_scale=3.5,
            avg_tone=2.1,
            source_url="https://example.com/event",
            article_text="Test article.",
        )
        entities, relations = mod.map_to_entities(event)
        entity_names = {e["name"] for e in entities}
        assert "Actor1: United States (USA)" in entity_names
        assert "Actor2: Russia (RUS)" in entity_names

    def test_actors_map_to_organization_person_entities(self) -> None:
        """Actor names map to EntityType.ORGANIZATION by default, PERSON for individuals."""
        mod = _load_gdelt_module()
        event = mod.GDELTEvent(
            global_event_id="124",
            event_date="20240101",
            actor1_name="Barack Obama",
            actor1_country="USA",
            actor2_name="United Nations",
            actor2_country="UNO",
            cameo_code="030",
            cameo_description="Express intent to cooperate",
            goldstein_scale=5.0,
            avg_tone=3.0,
            source_url="https://example.com/event2",
            article_text="Speech at UN.",
        )
        entities, _relations = mod.map_to_entities(event)
        entity_type_map = {e["name"]: e["entity_type"] for e in entities}
        assert entity_type_map["Actor1: Barack Obama (USA)"] == EntityType.PERSON
        assert entity_type_map["Actor2: United Nations (UNO)"] == EntityType.ORGANIZATION

    def test_cameo_event_creates_event_entity(self) -> None:
        """Each parsed CAMEO event creates an EVENT entity."""
        mod = _load_gdelt_module()
        event = mod.GDELTEvent(
            global_event_id="125",
            event_date="20240101",
            actor1_name="France",
            actor1_country="FRA",
            actor2_name="Germany",
            actor2_country="DEU",
            cameo_code="040",
            cameo_description="Consult",
            goldstein_scale=2.0,
            avg_tone=1.0,
            source_url="https://example.com/event3",
            article_text="Consultations held.",
        )
        entities, _relations = mod.map_to_entities(event)
        event_entities = [e for e in entities if e["entity_type"] == EntityType.EVENT]
        assert len(event_entities) == 1
        assert event_entities[0]["name"].startswith("GDELT Event")

    def test_relations_link_actors_to_event(self) -> None:
        """Relations link actors to the event via RELATED_TO."""
        mod = _load_gdelt_module()
        event = mod.GDELTEvent(
            global_event_id="126",
            event_date="20240101",
            actor1_name="China",
            actor1_country="CHN",
            actor2_name="Japan",
            actor2_country="JPN",
            cameo_code="040",
            cameo_description="Consult",
            goldstein_scale=2.0,
            avg_tone=1.5,
            source_url="https://example.com/event4",
            article_text="Trade consultations.",
        )
        entities, relations = mod.map_to_entities(event)
        event_entity_name = next(
            e["name"] for e in entities if e["entity_type"] == EntityType.EVENT
        )
        actor1_name = "Actor1: China (CHN)"
        actor2_name = "Actor2: Japan (JPN)"
        relation_pairs = {(r["source"], r["target"], r["relation_type"]) for r in relations}
        assert (actor1_name, event_entity_name, RelationType.RELATED_TO) in relation_pairs
        assert (actor2_name, event_entity_name, RelationType.RELATED_TO) in relation_pairs

    def test_actor_relation_created_between_actors(self) -> None:
        """A relation is also created directly between the two actors."""
        mod = _load_gdelt_module()
        event = mod.GDELTEvent(
            global_event_id="127",
            event_date="20240101",
            actor1_name="NATO",
            actor1_country="NAT",
            actor2_name="Russia",
            actor2_country="RUS",
            cameo_code="025",
            cameo_description="Appeal",
            goldstein_scale=3.0,
            avg_tone=2.0,
            source_url="https://example.com/event5",
            article_text="NATO appealed to Russia.",
        )
        _entities, relations = mod.map_to_entities(event)
        actor1_name = "Actor1: NATO (NAT)"
        actor2_name = "Actor2: Russia (RUS)"
        relation_pairs = {(r["source"], r["target"]) for r in relations}
        assert (actor1_name, actor2_name) in relation_pairs

    def test_empty_actor_names_handled_gracefully(self) -> None:
        """Events with empty actor names produce minimal entities without crashing."""
        mod = _load_gdelt_module()
        event = mod.GDELTEvent(
            global_event_id="128",
            event_date="20240101",
            actor1_name="",
            actor1_country="",
            actor2_name="",
            actor2_country="",
            cameo_code="000",
            cameo_description="Unknown event",
            goldstein_scale=0.0,
            avg_tone=0.0,
            source_url="",
            article_text="",
        )
        entities, relations = mod.map_to_entities(event)
        # Should still produce the event entity, and possibly unknown actor entities
        assert len(entities) >= 1
        assert len(relations) >= 0

    def test_source_url_becomes_resource_entity(self) -> None:
        """The source URL of the event is mapped to a RESOURCE entity."""
        mod = _load_gdelt_module()
        event = mod.GDELTEvent(
            global_event_id="129",
            event_date="20240101",
            actor1_name="BBC",
            actor1_country="GBR",
            actor2_name="Government",
            actor2_country="GBR",
            cameo_code="025",
            cameo_description="Appeal",
            goldstein_scale=1.0,
            avg_tone=0.5,
            source_url="https://bbc.co.uk/news/123",
            article_text="BBC reported on government appeal.",
        )
        entities, _relations = mod.map_to_entities(event)
        resource_entities = [e for e in entities if e["entity_type"] == EntityType.RESOURCE]
        assert len(resource_entities) == 1
        assert resource_entities[0]["name"] == "https://bbc.co.uk/news/123"


class TestGdeltIngestor:
    """Test the GdeltIngestor class with deterministic fake HTTP transport."""

    def test_ingestor_disabled_returns_empty_poll(self) -> None:
        """When disabled via config, poll() returns empty result immediately."""
        mod = _load_gdelt_module()
        config = mod.RAGConfig(
            _env_file=None,
            rag_gdelt_enabled=False,
        )
        ingestor = mod.GdeltIngestor(config=config)
        import asyncio

        result = asyncio.run(ingestor.poll())
        assert result.count == 0
        assert result.events == []

    def test_ingestor_poll_with_doc_api_fixture(self) -> None:
        """Polling with a fake HTTP transport parses articles correctly."""
        mod = _load_gdelt_module()

        fixture_response = _make_doc_api_response()
        fake_client = _make_fake_httpx_client(json_data=fixture_response)

        config = mod.RAGConfig(
            _env_file=None,
            rag_gdelt_enabled=True,
            rag_gdelt_poll_interval_seconds=900,
            rag_gdelt_query="*",
        )
        ingestor = mod.GdeltIngestor(config=config, http_client=fake_client)

        import asyncio

        result = asyncio.run(ingestor.poll())

        assert result.count == 3
        assert result.polled_at is not None

    def test_ingestor_poll_with_event_api_fixture(self) -> None:
        """Polling the event API endpoint parses CAMEO events."""
        mod = _load_gdelt_module()

        fixture_response = _make_cameo_events_response()
        fake_client = _make_fake_httpx_client(json_data=fixture_response)

        config = mod.RAGConfig(
            _env_file=None,
            rag_gdelt_enabled=True,
            rag_gdelt_poll_interval_seconds=900,
            rag_gdelt_query="*",
        )
        ingestor = mod.GdeltIngestor(config=config, http_client=fake_client)

        import asyncio

        result = asyncio.run(ingestor.poll())

        assert result.count == 4
        # Events should have CAMEO codes populated
        for event in result.events:
            assert event.cameo_code
            assert event.cameo_description

    def test_ingestor_http_error_returns_empty(self) -> None:
        """HTTP errors during polling return empty result gracefully."""
        mod = _load_gdelt_module()

        fake_client = _make_fake_httpx_client(status_code=500, json_data={})

        config = mod.RAGConfig(
            _env_file=None,
            rag_gdelt_enabled=True,
        )
        ingestor = mod.GdeltIngestor(config=config, http_client=fake_client)

        import asyncio

        result = asyncio.run(ingestor.poll())

        assert result.count == 0
        assert result.events == []

    def test_ingestor_network_timeout_returns_empty(self) -> None:
        """Network timeouts during polling return empty result gracefully."""
        mod = _load_gdelt_module()

        import httpx

        fake_client = _make_fake_httpx_client(exc=httpx.TimeoutException("timeout"))

        config = mod.RAGConfig(
            _env_file=None,
            rag_gdelt_enabled=True,
        )
        ingestor = mod.GdeltIngestor(config=config, http_client=fake_client)

        import asyncio

        result = asyncio.run(ingestor.poll())

        assert result.count == 0
        assert result.events == []

    def test_ingestor_malformed_json_returns_empty(self) -> None:
        """Malformed JSON response returns empty result gracefully."""
        mod = _load_gdelt_module()

        class MalformedResponse:
            status_code = 200

            async def aread(self) -> bytes:
                return b"not-valid-json{{{"

            def raise_for_status(self) -> None:
                pass

        fake_client = MagicMock()
        fake_async_client = MagicMock()
        fake_async_client.get = AsyncMock(return_value=MalformedResponse())
        fake_client.__aenter__ = AsyncMock(return_value=fake_async_client)
        fake_client.__aexit__ = AsyncMock(return_value=None)

        config = mod.RAGConfig(
            _env_file=None,
            rag_gdelt_enabled=True,
        )
        ingestor = mod.GdeltIngestor(config=config, http_client=fake_client)

        import asyncio

        result = asyncio.run(ingestor.poll())

        assert result.count == 0

    def test_poll_backoff_respected(self) -> None:
        """Rapid successive polls respect the configured interval."""
        mod = _load_gdelt_module()

        fixture_response = _make_doc_api_response()
        fake_client = _make_fake_httpx_client(json_data=fixture_response)

        config = mod.RAGConfig(
            _env_file=None,
            rag_gdelt_enabled=True,
            rag_gdelt_poll_interval_seconds=60,  # 60 seconds
        )
        ingestor = mod.GdeltIngestor(config=config, http_client=fake_client)

        import asyncio

        # First poll should succeed
        result1 = asyncio.run(ingestor.poll())
        assert result1.count == 3

        # Second immediate poll should be skipped (backoff)
        result2 = asyncio.run(ingestor.poll())
        assert result2.count == 0
        assert "backoff" in result2.message.lower() or "skipped" in result2.message.lower()

    def test_poll_updates_last_polled_timestamp(self) -> None:
        """After a successful poll, the last_polled_at timestamp is updated."""
        mod = _load_gdelt_module()

        fixture_response = _make_cameo_events_response()
        fake_client = _make_fake_httpx_client(json_data=fixture_response)

        config = mod.RAGConfig(
            _env_file=None,
            rag_gdelt_enabled=True,
            rag_gdelt_poll_interval_seconds=1,
        )
        ingestor = mod.GdeltIngestor(config=config, http_client=fake_client)

        import asyncio

        before = ingestor.last_polled_at
        asyncio.run(ingestor.poll())
        assert ingestor.last_polled_at is not None
        if before is not None:
            assert ingestor.last_polled_at >= before

    def test_parse_and_map_full_pipeline(self) -> None:
        """End-to-end: parse events from fixture, map all to entities/relations."""
        mod = _load_gdelt_module()

        raw_data = _make_cameo_events_response()
        events = mod.parse_events(raw_data)
        assert len(events) == 4

        for event in events:
            assert event.cameo_code
            # Resolve CAMEO description
            desc = mod.resolve_cameo_description(event.cameo_code)
            assert desc
            event.cameo_description = desc

            # Map to entities
            entities, relations = mod.map_to_entities(event)
            assert len(entities) >= 1
            # Every entity should have required fields
            for entity in entities:
                assert "name" in entity
                assert "entity_type" in entity
                assert isinstance(entity["entity_type"], EntityType)


# ── Helpers ───────────────────────────────────────────────────────────────────


def _make_fake_httpx_client(
    json_data: dict[str, Any] | None = None,
    status_code: int = 200,
    exc: Exception | None = None,
) -> Any:
    """Create a fake httpx.AsyncClient that returns deterministic JSON or raises.

    Args:
        json_data: The JSON payload to return (wrapped in a FakeResponse).
        status_code: HTTP status code for the response.
        exc: If provided, the get() call raises this exception instead.

    Returns:
        A MagicMock that looks like httpx.AsyncClient to the GdeltIngestor.
    """

    class FakeResponse:
        def __init__(self) -> None:
            self.status_code = status_code

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                import httpx

                raise httpx.HTTPStatusError(
                    "error",
                    request=MagicMock(),
                    response=MagicMock(status_code=self.status_code),
                )

        async def aread(self) -> bytes:
            return json.dumps(json_data or {}).encode("utf-8")

        async def aclose(self) -> None:
            pass

    fake_response = FakeResponse()
    if exc:
        get_mock: Any = AsyncMock(side_effect=exc)
    else:
        get_mock = AsyncMock(return_value=fake_response)

    fake_async_client = MagicMock()
    fake_async_client.get = get_mock
    fake_async_client.__aenter__ = AsyncMock(return_value=fake_async_client)
    fake_async_client.__aexit__ = AsyncMock(return_value=None)

    return fake_async_client

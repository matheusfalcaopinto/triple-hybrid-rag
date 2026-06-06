"""Focused tests for prediction market odds extraction with fake HTTP responses."""

from __future__ import annotations

import importlib.util
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import pytest


def _load_prediction_markets_module() -> ModuleType:
    module_path = (
        Path(__file__).parents[1]
        / "src"
        / "triple_hybrid_rag"
        / "web"
        / "prediction_markets.py"
    )
    spec = importlib.util.spec_from_file_location(
        "test_prediction_markets_module", module_path
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_pm_module = _load_prediction_markets_module()
MarketOdds = vars(_pm_module)["MarketOdds"]
MarketSource = vars(_pm_module)["MarketSource"]
OutcomeOdds = vars(_pm_module)["OutcomeOdds"]
PredictionMarketClient = vars(_pm_module)["PredictionMarketClient"]


def _fake_config(**overrides: Any) -> Any:
    from triple_hybrid_rag.config import RAGConfig

    return RAGConfig(_env_file=None, **overrides)


def _make_json_response(request: httpx.Request, data: Any) -> httpx.Response:
    return httpx.Response(200, request=request, json=data)


def _make_polymarket_market(resp_id: str, question: str, prices: list[float]) -> dict[str, Any]:
    return {
        "id": resp_id,
        "question": question,
        "title": question,
        "clob_token_ids": [str(p) for p in prices],
        "outcomes": ["Yes", "No"],
        "volume": "1000000",
        "liquidity": "50000",
        "end_date": "2026-12-31",
    }


def _make_kalshi_market(
    ticker: str, title: str, yes_bid: float, yes_ask: float, last_price: float
) -> dict[str, Any]:
    return {
        "ticker": ticker,
        "title": title,
        "yes_bid": yes_bid,
        "yes_ask": yes_ask,
        "last_price": last_price,
        "volume": "500000",
        "category": "politics",
        "close_time": "2026-12-31T00:00:00Z",
    }


# ── Polymarket handler ──────────────────────────────────────────────────────────


def _polymarket_handler(request: httpx.Request) -> httpx.Response:
    markets = [
        _make_polymarket_market("m1", "Will AI surpass humans by 2030?", [0.65, 0.35]),
        _make_polymarket_market("m2", "Will BTC reach 1M in 2026?", [0.25, 0.75]),
        _make_polymarket_market("m3", "Election winner 2028?", [0.48, 0.52]),
    ]
    return _make_json_response(request, markets)


# ── Kalshi handler ─────────────────────────────────────────────────────────────


def _kalshi_handler(request: httpx.Request) -> httpx.Response:
    raw_markets = [
        _make_kalshi_market("ELEC-2028", "Which party wins 2028?", 0.52, 0.54, 0.53),
        _make_kalshi_market("GDP-2026", "US GDP growth > 3% in 2026?", 0.30, 0.32, 0.31),
        _make_kalshi_market("FED-2026", "Fed rate cut in 2026?", 0.70, 0.72, 0.71),
    ]
    return _make_json_response(request, {"markets": raw_markets})


# ── Combined handler ───────────────────────────────────────────────────────────


def _combined_handler(request: httpx.Request) -> httpx.Response:
    if "polymarket.com" in str(request.url):
        return _polymarket_handler(request)
    if "kalshi.com" in str(request.url):
        return _kalshi_handler(request)
    return httpx.Response(404, request=request)


# ── Empty handler ──────────────────────────────────────────────────────────────


def _empty_polymarket_handler(request: httpx.Request) -> httpx.Response:
    return _make_json_response(request, [])


def _empty_kalshi_handler(request: httpx.Request) -> httpx.Response:
    return _make_json_response(request, {"markets": []})


def _combined_empty_handler(request: httpx.Request) -> httpx.Response:
    if "polymarket.com" in str(request.url):
        return _empty_polymarket_handler(request)
    return _empty_kalshi_handler(request)


# ── Tests ──────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
class TestPolymarketFetch:
    async def test_fetch_markets_returns_normalized_odds(self) -> None:
        config = _fake_config(rag_prediction_markets_enabled=True)
        transport = httpx.MockTransport(_polymarket_handler)
        client = PredictionMarketClient(
            config=config, polymarket_api_base="https://gamma-api.polymarket.com", transport=transport
        )

        results = await client.fetch_markets(query="AI", source="polymarket", limit=5)
        await client.aclose()

        assert len(results) > 0
        for market in results:
            assert market.source == MarketSource.POLYMARKET
            assert isinstance(market.market_id, str) and market.market_id
            assert isinstance(market.title, str) and market.title
            assert len(market.outcomes) >= 1
            assert isinstance(market.timestamp, datetime)
            assert abs(sum(o.probability for o in market.outcomes) - 1.0) < 0.01

    async def test_probabilities_sum_to_one(self) -> None:
        config = _fake_config(rag_prediction_markets_enabled=True)
        transport = httpx.MockTransport(_polymarket_handler)
        client = PredictionMarketClient(
            config=config, polymarket_api_base="https://gamma-api.polymarket.com", transport=transport
        )

        results = await client.fetch_markets(source="polymarket")
        await client.aclose()

        for market in results:
            total = sum(o.probability for o in market.outcomes)
            assert abs(total - 1.0) < 0.01, f"Probabilities sum to {total} for {market.title}"

    async def test_empty_response_yields_empty_list(self) -> None:
        config = _fake_config(rag_prediction_markets_enabled=True)
        transport = httpx.MockTransport(_empty_polymarket_handler)
        client = PredictionMarketClient(
            config=config, polymarket_api_base="https://gamma-api.polymarket.com", transport=transport
        )

        results = await client.fetch_markets(source="polymarket")
        await client.aclose()

        assert results == []


@pytest.mark.asyncio
class TestKalshiFetch:
    async def test_fetch_markets_returns_normalized_odds(self) -> None:
        config = _fake_config(rag_prediction_markets_enabled=True)
        transport = httpx.MockTransport(_kalshi_handler)
        client = PredictionMarketClient(
            config=config, kalshi_api_base="https://trading-api.kalshi.com", transport=transport
        )

        results = await client.fetch_markets(query="election", source="kalshi", limit=5)
        await client.aclose()

        assert len(results) > 0
        for market in results:
            assert market.source == MarketSource.KALSHI
            assert isinstance(market.market_id, str) and market.market_id
            assert isinstance(market.title, str) and market.title
            assert len(market.outcomes) == 2
            assert abs(sum(o.probability for o in market.outcomes) - 1.0) < 0.01

    async def test_kalshi_yes_no_outcomes_are_present(self) -> None:
        config = _fake_config(rag_prediction_markets_enabled=True)
        transport = httpx.MockTransport(_kalshi_handler)
        client = PredictionMarketClient(
            config=config, kalshi_api_base="https://trading-api.kalshi.com", transport=transport
        )

        results = await client.fetch_markets(source="kalshi")
        await client.aclose()

        for market in results:
            labels = {o.label for o in market.outcomes}
            assert "Yes" in labels
            assert "No" in labels

    async def test_empty_kalshi_response(self) -> None:
        config = _fake_config(rag_prediction_markets_enabled=True)
        transport = httpx.MockTransport(_empty_kalshi_handler)
        client = PredictionMarketClient(
            config=config, kalshi_api_base="https://trading-api.kalshi.com", transport=transport
        )

        results = await client.fetch_markets(source="kalshi")
        await client.aclose()

        assert results == []


@pytest.mark.asyncio
class TestCombinedFetch:
    async def test_all_source_combines_both_providers(self) -> None:
        config = _fake_config(rag_prediction_markets_enabled=True)
        transport = httpx.MockTransport(_combined_handler)
        client = PredictionMarketClient(
            config=config,
            polymarket_api_base="https://gamma-api.polymarket.com",
            kalshi_api_base="https://trading-api.kalshi.com",
            transport=transport,
        )

        results = await client.fetch_markets(source="all")
        await client.aclose()

        sources = {m.source for m in results}
        assert MarketSource.POLYMARKET in sources
        assert MarketSource.KALSHI in sources
        assert len(results) >= 2

    async def test_empty_both_returns_empty(self) -> None:
        config = _fake_config(rag_prediction_markets_enabled=True)
        transport = httpx.MockTransport(_combined_empty_handler)
        client = PredictionMarketClient(
            config=config,
            polymarket_api_base="https://gamma-api.polymarket.com",
            kalshi_api_base="https://trading-api.kalshi.com",
            transport=transport,
        )

        results = await client.fetch_markets(source="all")
        await client.aclose()

        assert results == []


@pytest.mark.asyncio
class TestDisabledBehavior:
    async def test_fetch_raises_when_disabled(self) -> None:
        config = _fake_config(rag_prediction_markets_enabled=False)
        client = PredictionMarketClient(config=config)

        with pytest.raises(ValueError, match="disabled"):
            await client.fetch_markets()

        await client.aclose()

    async def test_enabled_flag_is_readable(self) -> None:
        config_enabled = _fake_config(rag_prediction_markets_enabled=True)
        config_disabled = _fake_config(rag_prediction_markets_enabled=False)

        client_enabled = PredictionMarketClient(config=config_enabled)
        client_disabled = PredictionMarketClient(config=config_disabled)

        assert client_enabled.enabled is True
        assert client_disabled.enabled is False

        await client_enabled.aclose()
        await client_disabled.aclose()


@pytest.mark.asyncio
class TestHttpErrorGraceful:
    async def test_polymarket_http_error_returns_empty(self) -> None:
        def error_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, request=request)

        config = _fake_config(rag_prediction_markets_enabled=True)
        transport = httpx.MockTransport(error_handler)
        client = PredictionMarketClient(
            config=config, polymarket_api_base="https://gamma-api.polymarket.com", transport=transport
        )

        results = await client.fetch_markets(source="polymarket")
        await client.aclose()

        assert results == []

    async def test_kalshi_http_error_returns_empty(self) -> None:
        def error_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(503, request=request)

        config = _fake_config(rag_prediction_markets_enabled=True)
        transport = httpx.MockTransport(error_handler)
        client = PredictionMarketClient(
            config=config, kalshi_api_base="https://trading-api.kalshi.com", transport=transport
        )

        results = await client.fetch_markets(source="kalshi")
        await client.aclose()

        assert results == []


class TestSSRFValidation:
    def test_https_allowed(self) -> None:
        from triple_hybrid_rag.web.prediction_markets import _validate_ssrf_safe_url

        url = _validate_ssrf_safe_url("https://gamma-api.polymarket.com")
        assert url == "https://gamma-api.polymarket.com"

    def test_http_rejected(self) -> None:
        from triple_hybrid_rag.web.prediction_markets import _validate_ssrf_safe_url

        with pytest.raises(ValueError, match="scheme"):
            _validate_ssrf_safe_url("http://gamma-api.polymarket.com")

    def test_loopback_rejected(self) -> None:
        from triple_hybrid_rag.web.prediction_markets import _validate_ssrf_safe_url

        with pytest.raises(ValueError, match="blocked address"):
            _validate_ssrf_safe_url("https://127.0.0.1")

    def test_private_ip_rejected(self) -> None:
        from triple_hybrid_rag.web.prediction_markets import _validate_ssrf_safe_url

        with pytest.raises(ValueError, match="blocked address"):
            _validate_ssrf_safe_url("https://10.0.0.1")

    def test_no_hostname_rejected(self) -> None:
        from triple_hybrid_rag.web.prediction_markets import _validate_ssrf_safe_url

        with pytest.raises(ValueError, match="hostname"):
            _validate_ssrf_safe_url("https://")


class TestMarketOddsDataclass:
    def test_outcome_probability_bounds(self) -> None:
        OutcomeOdds(label="Yes", probability=0.0)
        OutcomeOdds(label="Yes", probability=1.0)
        OutcomeOdds(label="Yes", probability=0.5)

        with pytest.raises(ValueError, match="between 0.0 and 1.0"):
            OutcomeOdds(label="Bad", probability=-0.1)

        with pytest.raises(ValueError, match="between 0.0 and 1.0"):
            OutcomeOdds(label="Bad", probability=1.1)

    def test_market_odds_construction(self) -> None:
        now = datetime.now(UTC)
        outcomes = (OutcomeOdds(label="Yes", probability=0.65), OutcomeOdds(label="No", probability=0.35))
        market = MarketOdds(
            market_id="m1",
            title="Will this work?",
            outcomes=outcomes,
            source=MarketSource.POLYMARKET,
            timestamp=now,
        )

        assert market.market_id == "m1"
        assert market.title == "Will this work?"
        assert len(market.outcomes) == 2
        assert market.source == MarketSource.POLYMARKET
        assert market.timestamp == now
        assert market.metadata == {}

    def test_market_odds_with_metadata(self) -> None:
        now = datetime.now(UTC)
        outcomes = (OutcomeOdds(label="Yes", probability=0.65),)
        market = MarketOdds(
            market_id="m1",
            title="Test",
            outcomes=outcomes,
            source=MarketSource.KALSHI,
            timestamp=now,
            metadata={"volume": "1000"},
        )

        assert market.metadata["volume"] == "1000"

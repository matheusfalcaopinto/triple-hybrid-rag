"""Prediction market odds extraction from Polymarket and Kalshi APIs.

Supports:
- Polymarket Gamma Markets CLOB API
- Kalshi event/trading API
- SSRF-safe URL validation on configured endpoints
- Implied probability normalization to standard format
"""

from __future__ import annotations

import asyncio
import json
import math
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from typing import Any
from urllib.parse import urlparse

import httpx

from triple_hybrid_rag.config import RAGConfig, get_settings
from triple_hybrid_rag.web.fetcher import _validate_fetch_dns, _validate_fetch_url

_POLYMARKET_API_BASE = "https://gamma-api.polymarket.com"
_KALSHI_API_BASE = "https://external-api.kalshi.com/trade-api/v2"
_MAX_RESPONSE_BYTES = 2 * 1024 * 1024

_ALLOWED_SCHEMES = frozenset({"https"})
_SSRF_SAFE_HOST_PATTERN = re.compile(
    r"^[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?"
    r"(?:\.[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?)*$"
)


class MarketSource(str, Enum):
    """Prediction market data sources."""

    POLYMARKET = "polymarket"
    KALSHI = "kalshi"


@dataclass(frozen=True)
class OutcomeOdds:
    """A single market outcome with its implied probability."""

    label: str
    probability: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.probability <= 1.0:
            raise ValueError(
                f"Outcome probability must be between 0.0 and 1.0, got {self.probability}"
            )


@dataclass(frozen=True)
class MarketOdds:
    """Normalized prediction market data from any supported source.

    Args:
        market_id: Provider-specific market identifier.
        title: Human-readable market question or title.
        outcomes: Possible outcomes with implied probabilities.
        source: Which prediction market provider this came from.
        timestamp: When the odds were fetched.
        metadata: Additional provider-specific data.
    """

    market_id: str
    title: str
    outcomes: tuple[OutcomeOdds, ...]
    source: MarketSource
    timestamp: datetime
    metadata: dict[str, str] = field(default_factory=dict)


def _validate_ssrf_safe_url(url: str) -> str:
    """Validate a URL is safe against SSRF attacks.

    Only allows HTTPS URLs with safe-looking hostnames to known prediction
    market API endpoints. Rejects loopback, private, link-local, and other
    unsafe targets.

    Args:
        url: The URL to validate.

    Returns:
        The validated and normalized URL.

    Raises:
        ValueError: If the URL targets an unsafe host or uses a disallowed scheme.
    """
    parsed = urlparse(url)
    if parsed.scheme not in _ALLOWED_SCHEMES:
        raise ValueError(f"Prediction market API scheme must be https, got {parsed.scheme!r}")
    hostname = parsed.hostname
    if not hostname:
        raise ValueError(f"Prediction market URL must include a hostname: {url}")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError(
            "Prediction market endpoint must not contain credentials, query or fragment"
        )
    host = hostname.rstrip(".").lower()
    if not _SSRF_SAFE_HOST_PATTERN.fullmatch(host):
        raise ValueError(f"Prediction market hostname looks unsafe: {host!r}")
    import ipaddress

    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        if address.is_loopback or address.is_private or address.is_link_local:
            raise ValueError(f"Prediction market hostname resolves to a blocked address: {host!r}")
    _validate_fetch_url(url)
    return url.rstrip("/")


class PredictionMarketClient:
    """Async client for fetching prediction market odds.

    Supports Polymarket (Gamma Markets CLOB API) and Kalshi (event API).
    Normalizes raw market data into a consistent ``MarketOdds`` format with
    implied probabilities.

    Args:
        config: Optional RAGConfig instance. Uses ``get_settings()`` when None.
        polymarket_api_base: Override the Polymarket Gamma API base URL.
        kalshi_api_base: Override the Kalshi API base URL.
        transport: Optional httpx transport for deterministic tests.
    """

    def __init__(
        self,
        config: RAGConfig | None = None,
        *,
        polymarket_api_base: str | None = None,
        kalshi_api_base: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._config = config or get_settings()
        self._polymarket_api_base = _validate_ssrf_safe_url(
            polymarket_api_base or _POLYMARKET_API_BASE
        )
        self._kalshi_api_base = _validate_ssrf_safe_url(kalshi_api_base or _KALSHI_API_BASE)
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    @property
    def enabled(self) -> bool:
        """Return whether prediction market fetching is enabled by config."""
        return self._config.rag_prediction_markets_enabled

    async def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                transport=self._transport, timeout=15.0, follow_redirects=False, trust_env=False
            )
        return self._client

    async def _request_json(self, url: str, params: dict[str, str | int]) -> Any:
        """Bound response size and retries; an unavailable feed must not look empty."""
        _validate_fetch_url(url)
        client = await self._ensure_client()
        for attempt in range(3):
            if self._transport is None:
                await _validate_fetch_dns(url)
            try:
                async with client.stream("GET", url, params=params) as response:
                    response.raise_for_status()
                    chunks = bytearray()
                    async for chunk in response.aiter_bytes():
                        if len(chunks) + len(chunk) > _MAX_RESPONSE_BYTES:
                            raise ValueError("Prediction market response exceeds size limit")
                        chunks.extend(chunk)
                    return json.loads(chunks)
            except (httpx.TransportError, httpx.HTTPStatusError) as error:
                retryable = not isinstance(error, httpx.HTTPStatusError) or (
                    error.response.status_code in {408, 429, 500, 502, 503, 504}
                )
                if not retryable or attempt == 2:
                    raise
                await asyncio.sleep(0.1 * 2**attempt)
        raise RuntimeError("Prediction market request exhausted retries")

    async def aclose(self) -> None:
        """Close the underlying HTTP client."""
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    async def fetch_markets(
        self,
        query: str = "",
        *,
        source: str = "all",
        limit: int = 20,
    ) -> list[MarketOdds]:
        """Fetch prediction market odds matching a query.

        Args:
            query: Free-text search query for market titles.
            source: Source filter: ``"polymarket"``, ``"kalshi"``, or ``"all"``.
            limit: Maximum results per source.

        Returns:
            List of normalized market odds from matching markets.

        Raises:
            ValueError: If prediction markets are disabled in config.
        """
        if not self.enabled:
            raise ValueError("Prediction market fetching is disabled in configuration")
        if source not in {"all", "polymarket", "kalshi"}:
            raise ValueError("Prediction market source must be all, polymarket or kalshi")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError("Prediction market limit must be an integer between 1 and 100")

        results: list[MarketOdds] = []
        now = datetime.now(UTC)

        if source in ("polymarket", "all"):
            polymarket_results = await self._fetch_polymarket(query, limit, now)
            results.extend(polymarket_results)

        if source in ("kalshi", "all"):
            kalshi_results = await self._fetch_kalshi(query, limit, now)
            results.extend(kalshi_results)

        return results

    async def _fetch_polymarket(
        self,
        query: str,
        limit: int,
        timestamp: datetime,
    ) -> list[MarketOdds]:
        if query.strip():
            payload = await self._request_json(
                f"{self._polymarket_api_base}/public-search",
                {"q": query.strip(), "limit_per_type": limit, "events_status": "active"},
            )
            if not isinstance(payload, dict) or not isinstance(payload.get("events", []), list):
                raise ValueError("Polymarket search response must contain an events list")
            raw_markets = []
            for event in payload.get("events", []):
                if isinstance(event, dict) and isinstance(event.get("markets", []), list):
                    raw_markets.extend(event.get("markets", []))
        else:
            raw_markets = await self._request_json(
                f"{self._polymarket_api_base}/markets", {"limit": limit, "closed": "false"}
            )
            if not isinstance(raw_markets, list):
                raise ValueError("Polymarket markets response must be a list")

        results: list[MarketOdds] = []
        seen: set[str] = set()
        for raw in raw_markets:
            if not isinstance(raw, dict) or not raw.get("id") or raw.get("closed") is True:
                continue
            if str(raw["id"]) in seen:
                continue
            seen.add(str(raw["id"]))
            outcomes = self._extract_polymarket_outcomes(raw)
            if not outcomes:
                continue
            market = MarketOdds(
                market_id=str(raw.get("id", "")),
                title=str(raw.get("question") or raw.get("title", "")),
                outcomes=tuple(outcomes),
                source=MarketSource.POLYMARKET,
                timestamp=timestamp,
                metadata={
                    "volume": str(raw.get("volume", "")),
                    "liquidity": str(raw.get("liquidity", "")),
                    "end_date": str(raw.get("endDate") or raw.get("end_date", "")),
                    "source_url": f"{self._polymarket_api_base}/markets/{raw['id']}",
                },
            )
            results.append(market)
        return results[:limit]

    async def _fetch_kalshi(
        self,
        query: str,
        limit: int,
        timestamp: datetime,
    ) -> list[MarketOdds]:
        base = self._kalshi_api_base
        if not urlparse(base).path.rstrip("/"):
            # Keep existing callers that configured only the service origin working.
            base += "/trade-api/v2"
        payload = await self._request_json(
            f"{base}/markets", {"limit": 100 if query.strip() else limit, "status": "open"}
        )
        if not isinstance(payload, dict) or not isinstance(payload.get("markets"), list):
            raise ValueError("Kalshi response must contain a markets list")
        raw_markets = payload["markets"]

        results: list[MarketOdds] = []
        for raw in raw_markets:
            if not isinstance(raw, dict) or not raw.get("ticker"):
                continue
            if query.strip() and query.casefold() not in str(raw.get("title", "")).casefold():
                continue
            outcomes = self._extract_kalshi_outcomes(raw)
            if not outcomes:
                continue
            market = MarketOdds(
                market_id=str(raw.get("ticker", "")),
                title=str(raw.get("title", "")),
                outcomes=tuple(outcomes),
                source=MarketSource.KALSHI,
                timestamp=timestamp,
                metadata={
                    "volume": str(raw.get("volume_fp", raw.get("volume", ""))),
                    "category": str(raw.get("category", "")),
                    "close_time": str(raw.get("close_time", "")),
                    "source_url": f"{base}/markets/{raw['ticker']}",
                    "next_cursor": str(payload.get("cursor") or ""),
                    "query_scope": "current_page_title_filter" if query.strip() else "current_page",
                },
            )
            results.append(market)
        return results[:limit]

    @staticmethod
    def _extract_polymarket_outcomes(
        raw: dict[str, Any],
    ) -> list[OutcomeOdds]:
        labels = _json_array(raw.get("outcomes"))
        prices = _json_array(raw.get("outcomePrices", raw.get("outcome_prices")))
        # clobTokenIds identify outcome tokens; they are never market prices.
        if not labels or len(labels) != len(prices):
            return []
        values = [_safe_float(price) for price in prices]
        if any(price is None or not 0 <= price <= 1 for price in values):
            return []
        valid = [
            (str(label), price)
            for label, price in zip(labels, values, strict=True)
            if price is not None
        ]
        total = sum(price for _, price in valid)
        if total <= 0:
            return []
        return [
            OutcomeOdds(label=label, probability=price / total)
            for label, price in sorted(valid, key=lambda pair: pair[1], reverse=True)
        ]

    @staticmethod
    def _extract_kalshi_outcomes(raw: dict[str, Any]) -> list[OutcomeOdds]:
        def price_value(name: str) -> float | None:
            dollars = _safe_float(raw.get(f"{name}_dollars"))
            if f"{name}_dollars" in raw:
                return dollars if dollars is not None and 0 <= dollars <= 1 else None
            cents = _safe_float(raw.get(name))
            return cents / 100 if cents is not None and 0 <= cents <= 100 else None

        bid, ask, last = (price_value(name) for name in ("yes_bid", "yes_ask", "last_price"))
        mid = (bid + ask) / 2 if bid is not None and ask is not None and bid <= ask else None
        price = mid if mid is not None else last
        if price is None:
            return []
        return [
            OutcomeOdds(label="Yes", probability=price),
            OutcomeOdds(label="No", probability=1 - price),
        ]


def _json_array(value: Any) -> list[Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return []
    return value if isinstance(value, list) else []


def _safe_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (ValueError, TypeError):
        return None
    return result if math.isfinite(result) else None

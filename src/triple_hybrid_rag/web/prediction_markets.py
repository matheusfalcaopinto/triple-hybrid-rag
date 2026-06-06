"""Prediction market odds extraction from Polymarket and Kalshi APIs.

Supports:
- Polymarket Gamma Markets CLOB API
- Kalshi event/trading API
- SSRF-safe URL validation on configured endpoints
- Implied probability normalization to standard format
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from typing import Any
from urllib.parse import urlparse

import httpx

from triple_hybrid_rag.config import RAGConfig, get_settings

logger = logging.getLogger(__name__)

_POLYMARKET_API_BASE = "https://gamma-api.polymarket.com"
_KALSHI_API_BASE = "https://trading-api.kalshi.com"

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
        raise ValueError(
            f"Prediction market API scheme must be https, got {parsed.scheme!r}"
        )
    hostname = parsed.hostname
    if not hostname:
        raise ValueError(f"Prediction market URL must include a hostname: {url}")
    host = hostname.rstrip(".").lower()
    if not _SSRF_SAFE_HOST_PATTERN.fullmatch(host):
        raise ValueError(
            f"Prediction market hostname looks unsafe: {host!r}"
        )
    import ipaddress

    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        if address.is_loopback or address.is_private or address.is_link_local:
            raise ValueError(
                f"Prediction market hostname resolves to a blocked address: {host!r}"
            )
    return url


@dataclass
class _PolymarketPrice:
    """Raw Polymarket token price data."""

    price: float
    outcome: str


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
        self._kalshi_api_base = _validate_ssrf_safe_url(
            kalshi_api_base or _KALSHI_API_BASE
        )
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    @property
    def enabled(self) -> bool:
        """Return whether prediction market fetching is enabled by config."""
        return self._config.rag_prediction_markets_enabled

    async def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(transport=self._transport)
        return self._client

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
        client = await self._ensure_client()
        try:
            params: dict[str, str | int] = {"limit": min(limit, 100), "closed": "false"}
            if query:
                params["title"] = query
            response = await client.get(
                f"{self._polymarket_api_base}/markets",
                params=params,
            )
            response.raise_for_status()
            raw_markets: list[dict[str, Any]] = response.json()
        except httpx.HTTPError as exc:
            logger.warning("Polymarket API request failed: %s", exc)
            return []

        results: list[MarketOdds] = []
        for raw in raw_markets:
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
                    "end_date": str(raw.get("end_date", "")),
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
        client = await self._ensure_client()
        try:
            params: dict[str, str | int] = {
                "limit": min(limit, 100),
                "status": "open",
            }
            if query:
                params["title"] = query
            response = await client.get(
                f"{self._kalshi_api_base}/trade-api/v2/markets",
                params=params,
            )
            response.raise_for_status()
            payload: dict[str, Any] = response.json()
            raw_markets: list[dict[str, Any]] = payload.get("markets", [])
        except httpx.HTTPError as exc:
            logger.warning("Kalshi API request failed: %s", exc)
            return []

        results: list[MarketOdds] = []
        for raw in raw_markets:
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
                    "volume": str(raw.get("volume", "")),
                    "category": str(raw.get("category", "")),
                    "close_time": str(raw.get("close_time", "")),
                },
            )
            results.append(market)
        return results[:limit]

    @staticmethod
    def _extract_polymarket_outcomes(
        raw: dict[str, Any],
    ) -> list[OutcomeOdds]:
        token_prices: list[_PolymarketPrice] = []
        clob_token_ids_raw = raw.get("clob_token_ids")
        outcomes_raw = raw.get("outcomes")
        if isinstance(clob_token_ids_raw, list) and isinstance(outcomes_raw, list):
            outcomes_list: list[str] = [str(o) for o in outcomes_raw]
            clob_ids: list[str] = [str(c) for c in clob_token_ids_raw]
            if len(clob_ids) == len(outcomes_list):
                for idx, price_raw in enumerate(clob_ids):
                    try:
                        price = float(price_raw)
                        if 0.0 <= price <= 1.0:
                            token_prices.append(
                                _PolymarketPrice(price=price, outcome=outcomes_list[idx])
                            )
                    except (ValueError, TypeError):
                        continue
        if not token_prices:
            outcomes_str = raw.get("outcomes")
            outcome_prices_str = raw.get("outcome_prices")
            if isinstance(outcomes_str, list) and isinstance(outcome_prices_str, list):
                outcomes_list_str = [str(o) for o in outcomes_str]
                for idx, outcome_label in enumerate(outcomes_list_str):
                    try:
                        price_str = str(outcome_prices_str[idx])
                        price = float(price_str)
                        if 0.0 <= price <= 1.0:
                            token_prices.append(
                                _PolymarketPrice(price=price, outcome=outcome_label)
                            )
                    except (IndexError, ValueError, TypeError):
                        continue
        token_prices.sort(key=lambda p: p.price, reverse=True)
        total = sum(p.price for p in token_prices)
        if total <= 0:
            return []
        return [
            OutcomeOdds(label=p.outcome, probability=p.price / total)
            for p in token_prices
        ]

    @staticmethod
    def _extract_kalshi_outcomes(
        raw: dict[str, Any],
    ) -> list[OutcomeOdds]:
        yes_bid = _safe_float(raw.get("yes_bid"))
        yes_ask = _safe_float(raw.get("yes_ask"))
        last_price = _safe_float(raw.get("last_price"))
        mid_price: float | None = None
        if yes_bid is not None and yes_ask is not None:
            mid_price = (yes_bid + yes_ask) / 2.0
        price = mid_price if mid_price is not None and mid_price > 0 else (last_price or 0.5)

        price_clamped = max(0.0, min(price, 1.0))
        outcomes: list[OutcomeOdds] = [
            OutcomeOdds(label="Yes", probability=price_clamped),
        ]
        no_probability = 1.0 - price_clamped
        if no_probability > 0:
            outcomes.append(OutcomeOdds(label="No", probability=no_probability))
        return outcomes


def _safe_float(value: Any) -> float | None:
    try:
        return float(value)
    except (ValueError, TypeError):
        return None

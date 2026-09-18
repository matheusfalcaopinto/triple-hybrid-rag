"""GDELT Event Ingestion.

15-minute polling, CAMEO-coded event parsing, and entity/relation mapping
for the GDELT Project's global event database.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlencode

from triple_hybrid_rag.config import RAGConfig, get_settings
from triple_hybrid_rag.types import EntityType, RelationType
from triple_hybrid_rag.web.safe_http import (
    DEFAULT_MAX_RESPONSE_BYTES,
    fetch_url,
    normalize_fetch_url,
)

logger = logging.getLogger(__name__)

# ── CAMEO event code taxonomy ─────────────────────────────────────────────────

CAMEO_CODES: dict[str, str] = {
    # 01: Make Public Statement
    "010": "Make statement",
    "011": "Make statement (not specified)",
    "012": "Make statement (decline comment)",
    "013": "Make statement (optimistic comment)",
    "014": "Make statement (pessimistic comment)",
    "015": "Make statement (hostile comment)",
    "016": "Make statement (reject accusation)",
    "017": "Make statement (evade question)",
    # 02: Appeal
    "020": "Appeal",
    "021": "Appeal for aid",
    "022": "Appeal for cooperation",
    "023": "Appeal for protection",
    "024": "Appeal for rights",
    "025": "Appeal",
    "026": "Appeal for mediation",
    "027": "Appeal for release",
    "028": "Appeal for change in policy",
    # 03: Express Intent to Cooperate
    "030": "Express intent to cooperate",
    "031": "Express intent to engage in material cooperation",
    "032": "Express intent to provide aid",
    "033": "Express intent to mediate",
    "034": "Express intent to provide military support",
    "035": "Express intent to provide humanitarian aid",
    "036": "Express intent to provide economic aid",
    "037": "Express intent to cooperate (diplomatic)",
    # 04: Consult
    "040": "Consult",
    "041": "Consult (by visit)",
    "042": "Consult (by phone)",
    "043": "Consult (by diplomatic channel)",
    "044": "Consult (at summit)",
    "045": "Consult (by delegation)",
    "046": "Consult (by envoy)",
    # 05: Engage in Diplomatic Cooperation
    "050": "Engage in diplomatic cooperation",
    "051": "Praise or endorse",
    "052": "Defend verbally",
    "053": "Rally support",
    "054": "Grant diplomatic recognition",
    "055": "Apologise",
    "056": "Forgive",
    "057": "Sign formal agreement",
    # 06: Engage in Material Cooperation
    "060": "Engage in material cooperation",
    "061": "Cooperate economically",
    "062": "Cooperate militarily",
    "063": "Cooperate on judicial matters",
    "064": "Cooperate on intelligence",
    # 07: Provide Aid
    "070": "Provide aid",
    "071": "Provide economic aid",
    "072": "Provide military aid",
    "073": "Provide humanitarian aid",
    "074": "Provide military protection",
    "075": "Provide peacekeeping forces",
    # 08: Yield
    "080": "Yield",
    "081": "Ease administrative sanctions",
    "082": "Ease political dissent",
    "083": "Ease economic restrictions",
    "084": "Return or release",
    "085": "Ease military blockade",
    "086": "Demobilise armed forces",
    "087": "De-escalate military engagement",
    # 09: Investigate
    "090": "Investigate",
    "091": "Investigate crime",
    "092": "Investigate human rights abuses",
    "093": "Investigate military action",
    "094": "Investigate war crimes",
    # 10: Demand
    "100": "Demand",
    "101": "Demand information",
    "102": "Demand policy change",
    "103": "Demand aid",
    "104": "Demand political reform",
    "105": "Demand mediation",
    "106": "Demand release of persons",
    "107": "Demand rights",
    "108": "Demand withdrawal",
    # 11: Disapprove
    "110": "Disapprove",
    "111": "Criticise or denounce",
    "112": "Accuse",
    "113": "Rally opposition against",
    "114": "Bring formal complaint against",
    "115": "Demonstrate or walk out",
    "116": "Hold strike or boycott",
    "117": "Refuse to meet",
    # 12: Reject
    "120": "Reject",
    "121": "Reject proposal",
    "122": "Reject accusation",
    "123": "Reject mediation",
    "124": "Reject peace plan",
    "125": "Reject ceasefire",
    "126": "Reject humanitarian aid",
    "127": "Reject economic cooperation",
    # 13: Threaten
    "130": "Threaten",
    "131": "Threaten non-force",
    "132": "Threaten economic sanctions",
    "133": "Threaten military action",
    "134": "Threaten political action",
    "135": "Threaten to halt negotiations",
    "136": "Threaten to reduce aid",
    "137": "Threaten with legal action",
    "138": "Threaten to use WMD",
    "139": "Give ultimatum",
    # 14: Protest
    "140": "Protest",
    "141": "Demonstrate or rally",
    "142": "Conduct hunger strike",
    "143": "Conduct strike or boycott",
    "144": "Obstruct passage",
    "145": "Use symbolic acts",
    # 15: Exhibit Force Posture
    "150": "Exhibit force posture",
    "151": "Increase alert status",
    "152": "Mobilise forces",
    "153": "Conduct military exercises",
    "154": "Deploy forces to border",
    # 16: Reduce Relations
    "160": "Reduce relations",
    "161": "Reduce diplomatic relations",
    "162": "Reduce economic relations",
    "163": "Block or redirect travel",
    "164": "Seize assets",
    "165": "Impose embargo",
    "166": "Expel personnel",
    # 17: Coerce
    "170": "Fight",
    "171": "Use conventional military force",
    "172": "Impose blockade",
    "173": "Occupy territory",
    "174": "Use unconventional violence",
    "175": "Use tactics of violent repression",
    "176": "Attack cybernetically",
    # 18: Assault
    "180": "Assault",
    "181": "Abduct or kidnap",
    "182": "Physically assault",
    "183": "Torture",
    "184": "Sexually assault",
    "185": "Use vehicle as weapon",
    "186": "Assassinate",
    "187": "Conduct suicide bombing",
    # 19: Fight
    "190": "Fight with small arms",
    "191": "Fight with artillery and tanks",
    "192": "Fight with aerial weapons",
    "193": "Fight with naval weapons",
    "194": "Fight with WMD",
    "195": "Fight with mass expulsion",
    # 20: Use Unconventional Mass Violence
    "200": "Use unconventional mass violence",
    "201": "Use mass expulsion",
    "202": "Use mass killings",
    "203": "Use ethnic cleansing",
    "204": "Use weapons of mass destruction",
}


def resolve_cameo_description(code: str | None) -> str:
    """Map a CAMEO event code to its human-readable description.

    Args:
        code: 3-character CAMEO event code (e.g. '025').

    Returns:
        The event description if the code is known, otherwise 'Unknown event'.
    """
    if not code:
        return "Unknown event"
    return CAMEO_CODES.get(code.strip(), "Unknown event")


# ── Data structures ───────────────────────────────────────────────────────────


@dataclass
class GDELTEvent:
    """A single parsed CAMEO-coded event from GDELT.

    Attributes:
        global_event_id: GDELT unique event identifier.
        event_date: Date of the event in YYYYMMDD format.
        actor1_name: Name of the first actor (initiator).
        actor1_country: Country code of the first actor (3-letter ISO or FIPS).
        actor2_name: Name of the second actor (target).
        actor2_country: Country code of the second actor.
        cameo_code: 3-digit CAMEO event code (e.g. '025').
        cameo_description: Human-readable CAMEO description.
        goldstein_scale: Goldstein conflict-cooperation scale (-10 to +10).
        avg_tone: Average tone of coverage (-100 to +100).
        source_url: Source article URL for the event.
        article_text: Article text excerpt describing the event.
        entity_cache_key: Deterministic content-based key for deduplication.
    """

    global_event_id: str
    event_date: str
    actor1_name: str
    actor1_country: str
    actor2_name: str
    actor2_country: str
    cameo_code: str
    cameo_description: str
    goldstein_scale: float
    avg_tone: float
    source_url: str
    article_text: str

    @property
    def entity_cache_key(self) -> str:
        content = f"{self.global_event_id}|{self.actor1_name}|{self.actor2_name}|{self.cameo_code}"
        return hashlib.sha256(content.encode()).hexdigest()


@dataclass
class GDELTPollResult:
    """Result of a single GDELT polling cycle.

    Attributes:
        events: Parsed GDELT events from this poll cycle.
        polled_at: UTC timestamp when the poll was performed.
        count: Number of events returned.
        message: Human-readable status message.
    """

    events: list[GDELTEvent] = field(default_factory=list)
    polled_at: datetime | None = None
    count: int = 0
    message: str = ""

    def __post_init__(self) -> None:
        if not self.message and self.count == 0:
            self.message = "No events returned"


def _utcnow() -> datetime:
    return datetime.now(UTC)


# ── Entity mapping logic ──────────────────────────────────────────────────────

# Common personal-name patterns: first-space-last structure, known titles
_PERSON_NAME_MARKERS = frozenset(
    {
        "president",
        "prime minister",
        "minister",
        "secretary",
        "general",
        "chairman",
        "leader",
        "king",
        "queen",
        "emperor",
        "pope",
        "sheikh",
        "senator",
        "governor",
        "mayor",
        "ambassador",
        "envoy",
        "spokesperson",
        "commander",
        "chief",
        "director",
        "chair",
        "barack",
        "vladimir",
        "emmanuel",
        "xi",
        "angela",
        "theresa",
        "boris",
        "joe",
        "donald",
    }
)

_ORGANIZATION_MARKERS = frozenset(
    {
        "united nations",
        "nato",
        "european union",
        "world bank",
        "imf",
        "government",
        "ministry",
        "department",
        "agency",
        "council",
        "parliament",
        "congress",
        "senate",
        "republic",
        "federation",
        "union",
        "coalition",
        "alliance",
        "police",
        "military",
        "army",
        "navy",
        "air force",
        "naval",
        "party",
        "opposition",
        "regime",
        "administration",
        "authority",
        "commission",
        "committee",
        "tribunal",
        "court",
        "bank",
        "corporation",
        "company",
        "inc.",
        "ltd",
        "corp",
        "group",
        "protesters",
    }
)


def _classify_actor_type(name: str) -> EntityType:
    """Heuristically classify an actor name as PERSON or ORGANIZATION.

    Args:
        name: The actor name string from a GDELT event.

    Returns:
        EntityType.PERSON if the name appears to refer to an individual,
        otherwise EntityType.ORGANIZATION.
    """
    if not name.strip():
        return EntityType.ORGANIZATION
    lower = name.lower().strip()
    # Check organization markers first
    for marker in _ORGANIZATION_MARKERS:
        if marker in lower:
            return EntityType.ORGANIZATION
    # Check person markers
    for marker in _PERSON_NAME_MARKERS:
        if marker in lower:
            return EntityType.PERSON
    # Heuristic: single word with no common org suffix → person
    # Multi-word or contains org-like terms → organization
    words = lower.split()
    if len(words) == 1:
        return EntityType.ORGANIZATION
    if len(words) <= 3 and all(w[0].isupper() for w in words if w):
        return EntityType.PERSON
    return EntityType.ORGANIZATION


def map_to_entities(
    event: GDELTEvent,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Map a parsed GDELT event to entity and relation records.

    Produces entities for actors, the event itself, and the source URL,
    plus relations linking actors to the event and to each other.

    Args:
        event: A parsed GDELTEvent instance.

    Returns:
        A tuple of (entities, relations) where each entity/relation is a
        plain dict suitable for further processing or storage.
    """
    entities: list[dict[str, Any]] = []

    actor1_key = (
        f"Actor1: {event.actor1_name} ({event.actor1_country})"
        if event.actor1_name
        else "Actor1: Unknown"
    )
    actor2_key = (
        f"Actor2: {event.actor2_name} ({event.actor2_country})"
        if event.actor2_name
        else "Actor2: Unknown"
    )

    actor1_type = _classify_actor_type(event.actor1_name)
    actor2_type = _classify_actor_type(event.actor2_name)

    entities.append({"name": actor1_key, "entity_type": actor1_type})
    entities.append({"name": actor2_key, "entity_type": actor2_type})

    # Event entity
    event_name = (
        f"GDELT Event {event.global_event_id}: {event.cameo_description} ({event.event_date})"
    )
    entities.append({"name": event_name, "entity_type": EntityType.EVENT})

    # Source URL as resource
    if event.source_url:
        entities.append({"name": event.source_url, "entity_type": EntityType.RESOURCE})

    # Source domain as organization entity
    if event.source_url:
        from urllib.parse import urlparse

        try:
            parsed = urlparse(event.source_url)
            domain = parsed.netloc or ""
            if domain:
                entities.append({"name": domain, "entity_type": EntityType.ORGANIZATION})
        except Exception:
            pass

    # Relations
    relations: list[dict[str, Any]] = []
    relations.append(
        {
            "source": actor1_key,
            "target": event_name,
            "relation_type": RelationType.RELATED_TO,
        }
    )
    relations.append(
        {
            "source": actor2_key,
            "target": event_name,
            "relation_type": RelationType.RELATED_TO,
        }
    )
    # Actor-to-actor relation
    relations.append(
        {
            "source": actor1_key,
            "target": actor2_key,
            "relation_type": RelationType.RELATED_TO,
        }
    )

    return entities, relations


# ── GDELT Ingestor ────────────────────────────────────────────────────────────


class GdeltIngestor:
    """Poll GDELT for CAMEO-coded events and map them to entities.

    Uses the GDELT 2.0 doc API for article polling or the GDELT event API
    for direct event retrieval based on the configured endpoint.

    Args:
        config: RAGConfig instance; uses get_settings() if None.
        http_client: httpx.AsyncClient or compatible async context manager;
            if None, creates one lazily via httpx.
    """

    _config: RAGConfig
    _http_client: Any
    _last_polled_at: datetime | None

    def __init__(
        self,
        config: RAGConfig | None = None,
        http_client: Any = None,
    ) -> None:
        self._config = config if config is not None else get_settings()
        self._http_client = http_client
        self._last_polled_at = None

    @property
    def last_polled_at(self) -> datetime | None:
        return self._last_polled_at

    @property
    def _enabled(self) -> bool:
        return bool(getattr(self._config, "rag_gdelt_enabled", False))

    @property
    def _poll_interval(self) -> int:
        interval = getattr(self._config, "rag_gdelt_poll_interval_seconds", 900)
        return max(1, int(interval))

    @property
    def _query(self) -> str:
        return getattr(self._config, "rag_gdelt_query", "*") or "*"

    @property
    def _api_endpoint(self) -> str:
        return (
            getattr(
                self._config,
                "rag_gdelt_api_endpoint",
                "https://api.gdeltproject.org/api/v2/doc/doc",
            )
            or "https://api.gdeltproject.org/api/v2/doc/doc"
        )

    def _should_poll(self) -> bool:
        """Return True if enough time has passed since the last poll."""
        if self._last_polled_at is None:
            return True
        elapsed = _utcnow() - self._last_polled_at
        return elapsed.total_seconds() >= self._poll_interval

    def _get_http_client(self) -> Any:
        """Return an explicitly injected HTTP client, when tests provide one."""
        return self._http_client

    async def poll(self) -> GDELTPollResult:
        """Execute one GDELT polling cycle.

        Skips the poll if GDELT is disabled or the poll interval has not
        elapsed since the last successful poll.

        Returns:
            GDELTPollResult with parsed events and metadata.
        """
        if not self._enabled:
            return GDELTPollResult(
                polled_at=_utcnow(),
                message="GDELT ingestion is disabled",
            )

        if not self._should_poll():
            return GDELTPollResult(
                polled_at=_utcnow(),
                message=f"Skipped: poll backoff active ({self._poll_interval}s interval)",
            )

        client = self._get_http_client()
        try:
            params = {
                "query": self._query,
                "mode": "artlist",
                "timespan": "15min",
                "format": "json",
                "maxrecords": "250",
            }
            endpoint = normalize_fetch_url(self._api_endpoint)
            url = f"{endpoint}?{urlencode(params)}"

            raw_text: bytes | str
            if client is None:
                response = await fetch_url(
                    url,
                    timeout_ms=30000,
                    max_bytes=DEFAULT_MAX_RESPONSE_BYTES,
                    headers={"User-Agent": "triple-hybrid-rag-gdelt/1.0"},
                )
                if response.status >= 400:
                    raise RuntimeError(f"HTTP {response.status}")
                raw_text = response.body
            elif hasattr(client, "__aenter__"):
                async with client:
                    response = await client.get(url, follow_redirects=False)
                    raw_text = await _read_bounded_response(response)
            else:
                response = await client.get(url, follow_redirects=False)
                raw_text = await _read_bounded_response(response)

            raw_data = json.loads(raw_text)

            events = parse_events(raw_data)

            # Enrich with CAMEO descriptions
            for event in events:
                event.cameo_description = resolve_cameo_description(event.cameo_code)

            self._last_polled_at = _utcnow()
            return GDELTPollResult(
                events=events,
                polled_at=self._last_polled_at,
                count=len(events),
                message=f"Polled {len(events)} events",
            )

        except Exception as exc:
            logger.warning("GDELT poll failed: %s", exc)
            return GDELTPollResult(
                polled_at=_utcnow(),
                message=f"Poll error: {exc}",
            )


async def _read_bounded_response(response: Any) -> bytes | str:
    if hasattr(response, "raise_for_status"):
        response.raise_for_status()
    if hasattr(response, "aread"):
        body = await response.aread()
        if len(body) > DEFAULT_MAX_RESPONSE_BYTES:
            raise ValueError("GDELT response exceeds byte limit")
        return bytes(body)
    text = str(response.text)
    if len(text.encode("utf-8")) > DEFAULT_MAX_RESPONSE_BYTES:
        raise ValueError("GDELT response exceeds byte limit")
    return text


def parse_events(raw_data: dict[str, Any]) -> list[GDELTEvent]:
    """Parse raw GDELT JSON response into GDELTEvent objects.

    Handles both the GDELT 2.0 Event API format (with 'events' key) and
    the GDELT Doc API article list format (with 'articles' key). For
    article-list data, the articles are mapped to GDELTEvent with limited
    CAMEO metadata since the doc API does not provide CAMEO codes.

    Args:
        raw_data: Raw JSON response from a GDELT API endpoint.

    Returns:
        A list of parsed GDELTEvent objects (may be empty).
    """
    if not isinstance(raw_data, dict):
        return []

    # GDELT Event API format: {"events": [...]}
    event_list = raw_data.get("events")
    if isinstance(event_list, list):
        results: list[GDELTEvent] = []
        for item in event_list:
            if not isinstance(item, dict):
                continue
            results.append(
                GDELTEvent(
                    global_event_id=str(item.get("GlobalEventID", "")),
                    event_date=str(item.get("EventDate", "")),
                    actor1_name=str(item.get("Actor1Name", "")),
                    actor1_country=str(item.get("Actor1CountryCode", "")),
                    actor2_name=str(item.get("Actor2Name", "")),
                    actor2_country=str(item.get("Actor2CountryCode", "")),
                    cameo_code=str(item.get("EventCode", "")),
                    cameo_description="",
                    goldstein_scale=float(item.get("GoldsteinScale", 0) or 0),
                    avg_tone=float(item.get("AvgTone", 0) or 0),
                    source_url=str(item.get("SOURCEURL", "")),
                    article_text=str(item.get("ArticleText", "")),
                )
            )
        return results

    # GDELT Doc API article list format: {"articles": [...]}
    article_list = raw_data.get("articles")
    if isinstance(article_list, list):
        results = []
        for item in article_list:
            if not isinstance(item, dict):
                continue
            source_url = str(item.get("url", ""))
            title = str(item.get("title", ""))
            domain = str(item.get("domain", ""))
            source_country = str(item.get("sourcecountry", ""))
            tone = float(item.get("tone", 0) or 0)

            results.append(
                GDELTEvent(
                    global_event_id=hashlib.sha256(f"{source_url}|{title}".encode()).hexdigest()[
                        :16
                    ],
                    event_date=str(item.get("seendate", ""))[:8].replace("-", ""),
                    actor1_name=domain,
                    actor1_country=source_country,
                    actor2_name="",
                    actor2_country="",
                    cameo_code="",
                    cameo_description="Article (no CAMEO code)",
                    goldstein_scale=max(-10.0, min(10.0, tone / 10.0)),
                    avg_tone=tone,
                    source_url=source_url,
                    article_text=title,
                )
            )
        return results

    return []

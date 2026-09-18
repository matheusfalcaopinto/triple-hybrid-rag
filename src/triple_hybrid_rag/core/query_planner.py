"""
Query Planner for Triple-Hybrid-RAG

Uses the configured LLM provider to decompose queries into optimized components for each search channel:
- Lexical: Extract keywords for BM25/FTS
- Semantic: Rephrase for embedding similarity
- Graph: Generate Cypher query for entity relationships
"""

import json
import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, cast

import httpx

from triple_hybrid_rag.config import RAGConfig, get_settings
from triple_hybrid_rag.core.ollama_adapter import _normalize_ollama_api_base
from triple_hybrid_rag.types import QueryPlan

logger = logging.getLogger(__name__)

QUERY_PLANNER_PROMPT = """You are a query planner for a triple-hybrid RAG system. Analyze the user's query and decompose it for three search channels.

**Channels:**
1. **Lexical (BM25)**: Full-text search with keywords
2. **Semantic (Vector)**: Dense embedding similarity
3. **Graph (Cypher)**: Knowledge graph traversal for entity relationships

**Output JSON:**
```json
{
  "keywords": ["keyword1", "keyword2"],
  "semantic_query_text": "Rephrased query optimized for embedding similarity",
  "requires_graph": false,
  "cypher_query": "MATCH (e:Entity)-[r]->(related) WHERE ... RETURN ...",
  "intent": "factual",
  "weights": {
    "lexical": 0.7,
    "semantic": 0.8,
    "graph": 1.0
  }
}
```

**Intent Types:** Choose exactly one of: `general`, `factual`, `procedural`, `comparative`, `entity_lookup`, or `relational`.
- `factual`: Looking for specific facts ("What is X?")
- `procedural`: Looking for how-to information ("How do I...?")
- `comparative`: Comparing entities ("What's the difference between...?")
- `entity_lookup`: Finding information about a specific entity
- `relational`: Understanding relationships between entities (use graph!)

**Cypher Guidelines:**
- Use `Entity` nodes with properties: `id`, `name`, `canonical_name`, `entity_type`
- Use `MENTIONED_IN` edges to connect entities to `Chunk` nodes
- Use `RELATED_TO` edges between entities
- Return chunk IDs for retrieval

**User Query:** {query}

Return ONLY valid JSON, no explanations."""


class AdvancedQueryIntent(Enum):
    """Bounded route taxonomy for local advanced planning."""

    DISCOVERY = "discovery"
    MEMORY = "memory"
    MULTIMODAL = "multimodal"
    TROUBLESHOOTING = "troubleshooting"
    GENERAL = "general"


@dataclass
class AdvancedRoutePlan:
    """Route budget for advanced retrieval planning."""

    enabled: bool = False
    max_depth: int = 0
    max_paths: int = 0
    candidate_cap: int = 0
    rerank_cap: int = 0
    timeout_ms: int = 0
    cost_budget: float = 0.0

    def to_dict(self) -> dict[str, int | float | bool]:
        return {
            "enabled": self.enabled,
            "max_depth": self.max_depth,
            "max_paths": self.max_paths,
            "candidate_cap": self.candidate_cap,
            "rerank_cap": self.rerank_cap,
            "timeout_ms": self.timeout_ms,
            "cost_budget": self.cost_budget,
        }


@dataclass
class AdvancedQueryPlan:
    """Offline-safe advanced route plan with explicit caps."""

    intent: AdvancedQueryIntent
    routes: dict[str, AdvancedRoutePlan] = field(default_factory=dict)
    max_latency_ms: int = 1200
    max_total_candidates: int = 100
    max_total_rerank: int = 40
    max_cost: float = 0.05

    def enabled_routes(self) -> list[str]:
        return [name for name, route in self.routes.items() if route.enabled]

    def to_dict(self) -> dict[str, object]:
        return {
            "intent": self.intent.value,
            "routes": {name: route.to_dict() for name, route in self.routes.items()},
            "max_latency_ms": self.max_latency_ms,
            "max_total_candidates": self.max_total_candidates,
            "max_total_rerank": self.max_total_rerank,
            "max_cost": self.max_cost,
        }


class QueryPlanner:
    """
    Query planner using the configured LLM for query decomposition.

    Analyzes user queries and creates optimized search strategies
    for each retrieval channel (lexical, semantic, graph).
    """

    def __init__(self, config: RAGConfig | None = None):
        """Initialize the query planner."""
        self.config = config or get_settings()
        if self._uses_ollama_llm_provider():
            self.api_key = "ollama"
            self.api_base = self._ollama_openai_base_url(self.config.rag_ollama_base_url)
            self.model = self.config.rag_ollama_model
        elif self._uses_local_vrag_llm_provider():
            self.api_key = ""
            self.api_base = self.config.openai_base_url.rstrip("/")
            self.model = self._local_vrag_query_planner_model()
        else:
            self.api_key = self.config.openai_api_key
            self.api_base = self.config.openai_base_url.rstrip("/")
            self.model = self.config.rag_query_planner_model
        self.temperature = self.config.rag_query_planner_temperature
        self.enabled = self.config.rag_query_planner_enabled

        self._client: httpx.AsyncClient | None = None

    def _uses_ollama_llm_provider(self) -> bool:
        """Return whether query planning should use the configured Ollama LLM."""

        return str(self.config.rag_llm_provider).strip().lower() == "ollama"

    def _uses_local_vrag_llm_provider(self) -> bool:
        """Return whether query planning should use the configured local VRAG LLM."""

        return str(self.config.rag_llm_provider).strip().lower() == "local_vrag"

    def _local_vrag_query_planner_model(self) -> str:
        """Return the local VRAG planner model, preserving explicit planner overrides."""

        fields_set: set[str] = self.config.model_fields_set
        if "rag_query_planner_model" in fields_set:
            return self.config.rag_query_planner_model
        return self.config.local_vrag_llm_model

    def _chat_headers(self) -> dict[str, str]:
        """Return OpenAI-compatible headers for the planner request."""

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _ollama_openai_base_url(self, base_url: str) -> str:
        """Return Ollama's OpenAI-compatible base URL for chat completions."""

        root = _normalize_ollama_api_base(
            str(base_url).strip().rstrip("/").removesuffix("/chat/completions")
        )
        if not root:
            raise ValueError("Ollama base URL must not be empty")
        return f"{root}/v1"

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=30.0)
        return self._client

    async def close(self):
        """Close HTTP client."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    async def plan(self, query: str) -> QueryPlan:
        """
        Create a query plan for the given user query.

        Args:
            query: User's search query

        Returns:
            QueryPlan with optimized components for each channel
        """
        if not self.enabled:
            return self._simple_plan(query)

        try:
            return await self._gpt_plan(query)
        except Exception as e:
            logger.warning(f"Query planner failed, using simple plan: {e}")
            return self._simple_plan(query)

    def plan_advanced(self, query: str) -> AdvancedQueryPlan:
        """Create a bounded, no-network advanced routing plan."""

        query_lower = query.lower()
        intent = self._advanced_intent(query_lower)
        max_depth = int(getattr(self.config, "rag_runtime_max_graph_depth", 2))
        max_paths = int(getattr(self.config, "rag_runtime_max_graph_paths", 25))
        route_cap = int(getattr(self.config, "rag_runtime_max_candidates_per_route", 50))
        rerank_cap = int(getattr(self.config, "rag_runtime_max_rerank_candidates", 40))
        total_cap = int(getattr(self.config, "rag_runtime_max_total_candidates", 120))
        routes = {
            "dense": AdvancedRoutePlan(
                enabled=True,
                candidate_cap=min(50, route_cap),
                rerank_cap=min(20, rerank_cap),
                timeout_ms=400,
            ),
            "sparse": AdvancedRoutePlan(
                enabled=True,
                candidate_cap=min(40, route_cap),
                rerank_cap=min(15, rerank_cap),
                timeout_ms=300,
            ),
            "graph": AdvancedRoutePlan(
                enabled=False,
                max_depth=1,
                max_paths=min(10, max_paths),
                candidate_cap=min(20, route_cap),
                rerank_cap=min(10, rerank_cap),
                timeout_ms=500,
            ),
            "memory": AdvancedRoutePlan(
                enabled=False,
                candidate_cap=min(10, route_cap),
                rerank_cap=min(5, rerank_cap),
                timeout_ms=250,
            ),
            "web": AdvancedRoutePlan(
                enabled=False,
                candidate_cap=0,
                rerank_cap=0,
                timeout_ms=0,
                cost_budget=0.0,
            ),
        }

        if intent == AdvancedQueryIntent.DISCOVERY:
            routes["graph"] = AdvancedRoutePlan(
                enabled=True,
                max_depth=min(2, max_depth),
                max_paths=min(20, max_paths),
                candidate_cap=min(35, route_cap),
                rerank_cap=min(20, rerank_cap),
                timeout_ms=700,
                cost_budget=0.0,
            )
        elif intent == AdvancedQueryIntent.MEMORY:
            routes["memory"].enabled = True
            routes["dense"].candidate_cap = min(30, route_cap)
        elif intent == AdvancedQueryIntent.MULTIMODAL:
            routes["graph"].enabled = True
            routes["graph"].max_depth = 1
            routes["graph"].max_paths = min(routes["graph"].max_paths, max_paths)
            routes["graph"].candidate_cap = min(20, route_cap)
            routes["dense"].candidate_cap = min(50, route_cap)
        elif intent == AdvancedQueryIntent.TROUBLESHOOTING and bool(
            getattr(self.config, "rag_web_search_enabled", False)
        ):
            routes["web"] = AdvancedRoutePlan(
                enabled=True,
                candidate_cap=min(5, route_cap),
                rerank_cap=3,
                timeout_ms=800,
                cost_budget=0.01,
            )

        return AdvancedQueryPlan(
            intent=intent,
            routes=routes,
            max_latency_ms=1200,
            max_total_candidates=min(
                total_cap,
                sum(route.candidate_cap for route in routes.values() if route.enabled),
            ),
            max_total_rerank=min(
                40,
                sum(route.rerank_cap for route in routes.values() if route.enabled),
            ),
            max_cost=min(0.05, sum(route.cost_budget for route in routes.values())),
        )

    def _advanced_intent(self, query_lower: str) -> AdvancedQueryIntent:
        if any(term in query_lower for term in ("last time", "did i ask", "my previous", "memory")):
            return AdvancedQueryIntent.MEMORY
        if any(term in query_lower for term in ("table", "page", "image", "figure", "chart")):
            return AdvancedQueryIntent.MULTIMODAL
        if any(
            term in query_lower for term in ("discover", "relationship", "relationships", "between")
        ):
            return AdvancedQueryIntent.DISCOVERY
        if any(term in query_lower for term in ("latest", "timeout", "error", "troubleshoot")):
            return AdvancedQueryIntent.TROUBLESHOOTING
        return AdvancedQueryIntent.GENERAL

    async def _gpt_plan(self, query: str) -> QueryPlan:
        """Use GPT to create an intelligent query plan."""
        client = await self._get_client()

        prompt = QUERY_PLANNER_PROMPT.replace("{query}", query)

        response = await client.post(
            f"{self.api_base}/chat/completions",
            json={
                "model": self.model,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a query planning assistant. Output only valid JSON.",
                    },
                    {"role": "user", "content": prompt},
                ],
                "temperature": self.temperature,
                "max_tokens": 500,
                "response_format": {"type": "json_object"},
            },
            headers=self._chat_headers(),
        )
        response.raise_for_status()

        data = response.json()
        content = data["choices"][0]["message"]["content"]

        # Parse JSON from response
        plan_data = self._parse_json(content)
        if not plan_data:
            raise ValueError("query planner returned invalid JSON")
        plan_data = self._validate_plan_data(plan_data)

        return QueryPlan(
            original_query=query,
            keywords=cast(list[str], plan_data.get("keywords", self._extract_keywords(query))),
            semantic_query_text=cast(str, plan_data.get("semantic_query_text", query)),
            cypher_query=cast(str | None, plan_data.get("cypher_query")),
            requires_graph=cast(bool, plan_data.get("requires_graph", False)),
            intent=cast(str, plan_data.get("intent", "general")),
            weights=cast(dict[str, float], plan_data.get("weights", self._default_weights())),
            lexical_top_k=self.config.rag_lexical_top_k,
            semantic_top_k=self.config.rag_semantic_top_k,
            graph_top_k=self.config.rag_graph_top_k,
        )

    def _simple_plan(self, query: str) -> QueryPlan:
        """Create a simple query plan without GPT."""
        keywords = self._extract_keywords(query)

        # Detect if graph search might be useful
        requires_graph = any(
            indicator in query.lower()
            for indicator in [
                "relationship",
                "related",
                "connected",
                "between",
                "who",
                "what company",
                "which organization",
                "works for",
                "belongs to",
                "part of",
            ]
        )

        # Detect intent
        intent = "general"
        if query.lower().startswith(("what is", "what are", "define")):
            intent = "factual"
        elif query.lower().startswith(("how do", "how to", "how can")):
            intent = "procedural"
        elif "difference" in query.lower() or "compare" in query.lower():
            intent = "comparative"
        elif requires_graph:
            intent = "relational"

        return QueryPlan(
            original_query=query,
            keywords=keywords,
            semantic_query_text=query,
            cypher_query=None,
            requires_graph=requires_graph,
            intent=intent,
            weights={
                "lexical": self.config.rag_lexical_weight,
                "semantic": self.config.rag_semantic_weight,
                "graph": self.config.rag_graph_weight if requires_graph else 0.5,
            },
            lexical_top_k=self.config.rag_lexical_top_k,
            semantic_top_k=self.config.rag_semantic_top_k,
            graph_top_k=self.config.rag_graph_top_k,
        )

    def _extract_keywords(self, query: str) -> list[str]:
        """Extract keywords from query for lexical search."""
        # Remove common stop words
        stop_words = {
            "a",
            "an",
            "the",
            "is",
            "are",
            "was",
            "were",
            "be",
            "been",
            "being",
            "have",
            "has",
            "had",
            "do",
            "does",
            "did",
            "will",
            "would",
            "could",
            "should",
            "may",
            "might",
            "must",
            "shall",
            "can",
            "need",
            "dare",
            "ought",
            "used",
            "to",
            "of",
            "in",
            "for",
            "on",
            "with",
            "at",
            "by",
            "from",
            "as",
            "into",
            "through",
            "during",
            "before",
            "after",
            "above",
            "below",
            "between",
            "under",
            "again",
            "further",
            "then",
            "once",
            "here",
            "there",
            "when",
            "where",
            "why",
            "how",
            "all",
            "each",
            "few",
            "more",
            "most",
            "other",
            "some",
            "such",
            "no",
            "nor",
            "not",
            "only",
            "own",
            "same",
            "so",
            "than",
            "too",
            "very",
            "just",
            "and",
            "but",
            "if",
            "or",
            "because",
            "until",
            "while",
            "what",
            "which",
            "who",
            "whom",
            "this",
            "that",
            "these",
            "those",
            "am",
            "i",
            "me",
            "my",
            "myself",
            "we",
            "our",
            "ours",
            "ourselves",
            "you",
            "your",
            "yours",
        }

        # Tokenize and filter
        words = query.lower().split()
        keywords = [
            word.strip(".,!?;:'\"()[]{}")
            for word in words
            if word.lower() not in stop_words and len(word) > 2
        ]

        return list(dict.fromkeys(keywords))  # Remove duplicates, preserve order

    def _parse_json(self, content: str) -> dict[Any, Any]:
        """Parse the first complete top-level JSON object from a model response."""
        content = content.strip()
        if content.startswith("```"):
            lines = content.split("\n")
            content = "\n".join(lines[1:-1] if lines[-1] == "```" else lines[1:]).strip()

        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            start = content.find("{")
            if start < 0:
                return {}
            try:
                parsed, _end = json.JSONDecoder().raw_decode(content[start:])
            except json.JSONDecodeError:
                return {}

        if not isinstance(parsed, dict):
            return {}
        return cast(dict[Any, Any], parsed)

    def _validate_plan_data(self, plan_data: Mapping[str, Any]) -> dict[str, Any]:
        """Validate model-produced plan fields before building the public QueryPlan."""
        validated: dict[str, Any] = {}

        if "keywords" in plan_data:
            keywords = plan_data["keywords"]
            if not isinstance(keywords, list) or not all(
                isinstance(item, str) for item in keywords
            ):
                raise ValueError("query planner returned invalid keywords")
            validated["keywords"] = keywords

        if "semantic_query_text" in plan_data:
            semantic_query_text = plan_data["semantic_query_text"]
            if not isinstance(semantic_query_text, str) or not semantic_query_text.strip():
                raise ValueError("query planner returned invalid semantic_query_text")
            validated["semantic_query_text"] = semantic_query_text

        if "requires_graph" in plan_data:
            requires_graph = plan_data["requires_graph"]
            if type(requires_graph) is not bool:
                raise ValueError("query planner returned invalid requires_graph")
            validated["requires_graph"] = requires_graph

        if "cypher_query" in plan_data:
            cypher_query = plan_data["cypher_query"]
            if cypher_query is not None and not isinstance(cypher_query, str):
                raise ValueError("query planner returned invalid cypher_query")
            validated["cypher_query"] = cypher_query

        if "intent" in plan_data:
            intent = plan_data["intent"]
            if not isinstance(intent, str) or intent not in {
                "general",
                "factual",
                "procedural",
                "comparative",
                "entity_lookup",
                "relational",
            }:
                raise ValueError("query planner returned invalid intent")
            validated["intent"] = intent

        if "weights" in plan_data:
            weights = plan_data["weights"]
            if not isinstance(weights, Mapping):
                raise ValueError("query planner returned invalid weights")
            expected = ("lexical", "semantic", "graph")
            if set(weights.keys()) != set(expected):
                raise ValueError("query planner returned invalid weights")
            validated_weights: dict[str, float] = {}
            for key in expected:
                value = weights[key]
                if type(value) not in (int, float):
                    raise ValueError("query planner returned invalid weights")
                weight = float(value)
                if not math.isfinite(weight) or weight < 0:
                    raise ValueError("query planner returned invalid weights")
                validated_weights[key] = weight
            validated["weights"] = validated_weights

        if not validated:
            raise ValueError("query planner returned no plan fields")
        return validated

    def _default_weights(self) -> dict[str, float]:
        return {
            "lexical": self.config.rag_lexical_weight,
            "semantic": self.config.rag_semantic_weight,
            "graph": self.config.rag_graph_weight,
        }

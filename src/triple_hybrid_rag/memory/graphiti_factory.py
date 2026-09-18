"""Serializable local Graphiti SDK factory.

The Graphiti SDK can construct cloud-backed defaults when clients are omitted.
This module only builds explicit local clients from JSON/TOML-safe settings and
keeps existing object injection available through ``memory.base``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

from triple_hybrid_rag.memory.types import MemoryStoreError

_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "host.docker.internal"})
_LOCAL_CROSS_ENCODERS = frozenset({"local_keyword", "keyword", "none"})
_LOCAL_OPENAI_COMPATIBLE_PROVIDERS = frozenset({"ollama", "ollama_openai", "openai_compatible"})
THR_OWNED_CLOSEABLES_KEY = "_thr_owned_closeables"


class LocalKeywordCrossEncoder:
    """Small deterministic local cross-encoder for Graphiti search ranking."""

    async def rank(self, query: str, passages: list[str]) -> list[tuple[str, float]]:
        tokens = {token for token in query.lower().split() if token}
        return [
            (passage, 1.0 if tokens.intersection(passage.lower().split()) else 0.1)
            for passage in passages
        ]


def build_local_graphiti_sdk_kwargs(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return Graphiti constructor kwargs from serializable local settings."""

    graph = _mapping(config.get("graph_driver") or config.get("graph") or {})
    llm = _mapping(config.get("llm") or {})
    embedder = _mapping(config.get("embedder") or {})
    cross_encoder = _mapping(config.get("cross_encoder") or {"provider": "local_keyword"})
    if not graph or not llm or not embedder:
        raise MemoryStoreError(
            "graphiti serializable SDK config requires graph_driver, llm, and embedder sections"
        )
    _assert_neo4j_graph_driver_section(graph)
    _assert_openai_compatible_section(llm, component="llm", require_dimension=False)
    _assert_openai_compatible_section(embedder, component="embedder", require_dimension=True)
    _assert_local_cross_encoder_section(cross_encoder)
    llm_client, llm_closeables = _build_openai_compatible_llm(llm)
    embedder_client, embedder_closeables = _build_openai_compatible_embedder(embedder)
    return {
        "graph_driver": _build_neo4j_driver(graph),
        "llm_client": llm_client,
        "embedder": embedder_client,
        "cross_encoder": _build_local_cross_encoder(cross_encoder),
        THR_OWNED_CLOSEABLES_KEY: [*llm_closeables, *embedder_closeables],
    }


def is_serializable_graphiti_sdk_config(config: Mapping[str, object]) -> bool:
    """Return true when config uses the serializable native Graphiti factory contract.

    Existing callers may inject real SDK objects with keys such as ``llm_client``,
    ``embedder`` and ``cross_encoder``.  A plain ``embedder`` object is not enough
    to identify the declarative JSON/TOML contract, so only the explicit graph or
    LLM sections switch into this factory path.
    """

    return any(isinstance(config.get(key), Mapping) for key in ("graph_driver", "graph", "llm"))


def _build_neo4j_driver(section: Mapping[str, Any]) -> Any:
    _assert_neo4j_graph_driver_section(section)
    uri = str(section.get("uri") or "").strip()
    user = str(section.get("user") or section.get("username") or "").strip()
    password = str(section.get("password") or "").strip()
    database = str(section.get("database") or "neo4j").strip() or "neo4j"
    try:
        module = __import__("graphiti_core.driver.neo4j_driver", fromlist=["Neo4jDriver"])
    except ImportError as exc:
        raise MemoryStoreError(
            "graphiti-core Neo4j driver is not installed; install graphiti-core or inject graph_driver"
        ) from exc
    return module.Neo4jDriver(uri=uri, user=user, password=password, database=database)


def _build_openai_compatible_llm(section: Mapping[str, Any]) -> tuple[Any, list[Any]]:
    _assert_openai_compatible_section(section, component="llm", require_dimension=False)
    base_url = _local_base_url(section, component="llm")
    model = str(section.get("model") or "").strip()
    api_key = str(section.get("api_key") or "ollama-local").strip()
    small_model = str(section.get("small_model") or model).strip()
    temperature = float(section.get("temperature", 0.0))
    timeout = float(section.get("timeout", 60.0))
    max_tokens = int(section.get("max_tokens", 2048))
    structured_output_mode = str(section.get("structured_output_mode") or "json_schema")
    try:
        openai_module = __import__("openai", fromlist=["AsyncOpenAI"])
        client_module = __import__(
            "graphiti_core.llm_client.openai_generic_client",
            fromlist=["OpenAIGenericClient"],
        )
        config_module = __import__("graphiti_core.llm_client.config", fromlist=["LLMConfig"])
    except ImportError as exc:
        raise MemoryStoreError(
            "graphiti local SDK LLM requires graphiti-core OpenAI-compatible client and openai"
        ) from exc
    llm_config = config_module.LLMConfig(
        api_key=api_key,
        base_url=base_url,
        model=model,
        small_model=small_model,
        temperature=temperature,
    )
    openai_client = openai_module.AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
    return (
        client_module.OpenAIGenericClient(
            config=llm_config,
            client=openai_client,
            max_tokens=max_tokens,
            structured_output_mode=structured_output_mode,
        ),
        [openai_client],
    )


def _build_openai_compatible_embedder(section: Mapping[str, Any]) -> tuple[Any, list[Any]]:
    _assert_openai_compatible_section(section, component="embedder", require_dimension=True)
    base_url = _local_base_url(section, component="embedder")
    model = str(
        section.get("embedding_model") or section.get("model") or section.get("embed_model") or ""
    ).strip()
    if not model:
        raise MemoryStoreError("graphiti local SDK mode requires embedder.model")
    dimension = int(section.get("embedding_dim") or section.get("dimension") or 0)
    api_key = str(section.get("api_key") or "ollama-local").strip()
    timeout = float(section.get("timeout", 60.0))
    try:
        openai_module = __import__("openai", fromlist=["AsyncOpenAI"])
        embedder_module = __import__("graphiti_core.embedder.openai", fromlist=["OpenAIEmbedder"])
    except ImportError as exc:
        raise MemoryStoreError(
            "graphiti local SDK embedder requires graphiti-core OpenAI embedder and openai"
        ) from exc
    embedder_config = embedder_module.OpenAIEmbedderConfig(
        api_key=api_key,
        base_url=base_url,
        embedding_model=model,
        embedding_dim=dimension,
    )
    openai_client = openai_module.AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
    return (
        embedder_module.OpenAIEmbedder(config=embedder_config, client=openai_client),
        [openai_client],
    )


def _build_local_cross_encoder(section: Mapping[str, Any]) -> Any:
    _assert_local_cross_encoder_section(section)
    try:
        module = __import__("graphiti_core.cross_encoder.client", fromlist=["CrossEncoderClient"])
    except ImportError:
        return LocalKeywordCrossEncoder()
    base: Any = module.CrossEncoderClient

    class GraphitiLocalKeywordCrossEncoder(base):  # type: ignore[misc, valid-type]
        async def rank(self, query: str, passages: list[str]) -> list[tuple[str, float]]:
            return await LocalKeywordCrossEncoder().rank(query, passages)

    return GraphitiLocalKeywordCrossEncoder()


def _assert_neo4j_graph_driver_section(section: Mapping[str, Any]) -> None:
    provider = str(section.get("provider") or "neo4j").strip().lower()
    if provider != "neo4j":
        raise MemoryStoreError("graphiti local SDK mode only supports a neo4j graph_driver")
    uri = str(section.get("uri") or "").strip()
    if not _is_local_url(uri, allowed_schemes={"bolt", "neo4j"}):
        raise MemoryStoreError("graphiti local SDK mode requires a local Neo4j uri")
    user = str(section.get("user") or section.get("username") or "").strip()
    password = str(section.get("password") or "").strip()
    if not user or not password:
        raise MemoryStoreError("graphiti local SDK mode requires Neo4j user and password")


def _assert_openai_compatible_section(
    section: Mapping[str, Any], *, component: str, require_dimension: bool
) -> None:
    provider = _provider(section)
    if provider not in _LOCAL_OPENAI_COMPATIBLE_PROVIDERS:
        raise MemoryStoreError(
            f"graphiti local SDK mode rejects remote {component} provider {provider!r}"
        )
    _local_base_url(section, component=component)
    model = str(
        section.get("embedding_model") or section.get("model") or section.get("embed_model") or ""
    ).strip()
    if not model:
        raise MemoryStoreError(f"graphiti local SDK mode requires {component}.model")
    if require_dimension:
        dimension = int(section.get("embedding_dim") or section.get("dimension") or 0)
        if dimension <= 0:
            raise MemoryStoreError("graphiti local SDK mode requires positive embedder.dimension")


def _assert_local_cross_encoder_section(section: Mapping[str, Any]) -> None:
    provider = _provider(section)
    if provider not in _LOCAL_CROSS_ENCODERS:
        raise MemoryStoreError(
            f"graphiti local SDK mode rejects remote cross_encoder provider {provider!r}"
        )


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _provider(section: Mapping[str, Any]) -> str:
    return str(section.get("provider") or "").strip().lower()


def _local_base_url(section: Mapping[str, Any], *, component: str) -> str:
    base_url = str(section.get("base_url") or section.get("openai_base_url") or "").strip()
    if not _is_local_url(base_url, allowed_schemes={"http", "https"}):
        raise MemoryStoreError(f"graphiti local SDK mode requires local {component}.base_url")
    return base_url.rstrip("/")


def _is_local_url(url: str, *, allowed_schemes: set[str]) -> bool:
    parsed = urlsplit(url.strip())
    host = (parsed.hostname or "").lower()
    if parsed.username or parsed.password:
        return False
    if parsed.scheme not in allowed_schemes or not host:
        return False
    return host in _LOCAL_HOSTS or host.endswith(".local")


__all__ = [
    "LocalKeywordCrossEncoder",
    "THR_OWNED_CLOSEABLES_KEY",
    "build_local_graphiti_sdk_kwargs",
    "is_serializable_graphiti_sdk_config",
]

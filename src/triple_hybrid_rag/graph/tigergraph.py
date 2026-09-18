"""Optional async TigerGraph REST client.

The client uses TigerGraph REST++ endpoints through an injected async HTTP
client or a lazily-created ``httpx.AsyncClient``. It has no TigerGraph SDK
dependency and rejects unscoped graph mutations or queries before any network
call.
"""

from __future__ import annotations

import inspect
import logging
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, cast
from urllib.parse import quote

from triple_hybrid_rag.config import RAGConfig, get_settings
from triple_hybrid_rag.graph.schema import GRAPH_LAYERS, validate_graph_layer

logger = logging.getLogger(__name__)


class TigerGraphError(RuntimeError):
    """Raised when TigerGraph cannot complete a tenant-scoped operation."""


class _AsyncResponseLike(Protocol):
    status_code: int

    def json(self) -> Any: ...


class _AsyncHttpClientLike(Protocol):
    async def request(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        json: Mapping[str, Any] | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> _AsyncResponseLike: ...

    async def close(self) -> None: ...


@dataclass(frozen=True)
class TigerGraphVertex:
    """Tenant-scoped TigerGraph vertex with optional five-layer metadata."""

    vertex_type: str
    vertex_id: str
    tenant_id: str
    attributes: Mapping[str, Any] = field(default_factory=dict)
    graph_layer: str | None = None

    def __post_init__(self) -> None:
        _require_safe_name(self.vertex_type, "vertex_type")
        _require_non_empty(self.vertex_id, "vertex_id")
        _require_non_empty(self.tenant_id, "tenant_id")
        if self.graph_layer is not None:
            validate_graph_layer(self.graph_layer)

    def to_attributes(self) -> dict[str, Any]:
        """Return REST++ attributes with mandatory tenant and layer metadata."""

        attributes = dict(self.attributes)
        attributes["tenant_id"] = self.tenant_id
        if self.graph_layer is not None:
            attributes["graph_layer"] = self.graph_layer
        return attributes


@dataclass(frozen=True)
class TigerGraphEdge:
    """Tenant-scoped TigerGraph edge with optional cross-layer metadata."""

    edge_type: str
    from_vertex_type: str
    from_vertex_id: str
    to_vertex_type: str
    to_vertex_id: str
    tenant_id: str
    attributes: Mapping[str, Any] = field(default_factory=dict)
    source_layer: str | None = None
    target_layer: str | None = None

    def __post_init__(self) -> None:
        _require_safe_name(self.edge_type, "edge_type")
        _require_safe_name(self.from_vertex_type, "from_vertex_type")
        _require_safe_name(self.to_vertex_type, "to_vertex_type")
        _require_non_empty(self.from_vertex_id, "from_vertex_id")
        _require_non_empty(self.to_vertex_id, "to_vertex_id")
        _require_non_empty(self.tenant_id, "tenant_id")
        if self.source_layer is not None:
            validate_graph_layer(self.source_layer)
        if self.target_layer is not None:
            validate_graph_layer(self.target_layer)

    def to_attributes(self) -> dict[str, Any]:
        """Return REST++ attributes with mandatory tenant and layer metadata."""

        attributes = dict(self.attributes)
        attributes["tenant_id"] = self.tenant_id
        if self.source_layer is not None:
            attributes["source_layer"] = self.source_layer
        if self.target_layer is not None:
            attributes["target_layer"] = self.target_layer
        return attributes


@dataclass(frozen=True)
class TigerGraphQueryResult:
    """Normalized GSQL query response."""

    query_name: str
    tenant_id: str
    data: Any
    raw: Mapping[str, Any]


@dataclass(frozen=True)
class TigerGraphHealth:
    """Side-effect-light TigerGraph status."""

    ok: bool
    status_code: int | None
    message: str


class TigerGraphClient:
    """Async REST++ client for optional TigerGraph graph storage."""

    def __init__(
        self,
        config: RAGConfig | None = None,
        *,
        http_client: _AsyncHttpClientLike | None = None,
        client_factory: Any | None = None,
    ) -> None:
        """Initialize a lazy TigerGraph client.

        Args:
            config: Runtime configuration.
            http_client: Optional injected async HTTP client for tests or managed pools.
            client_factory: Optional callable returning an async HTTP client.
        """

        self.config = config or get_settings()
        self.base_url = _strip_trailing_slash(
            self.config.tigergraph_base_url or os.getenv("TIGERGRAPH_BASE_URL", "")
        )
        self.graph_name = self.config.tigergraph_graph_name or os.getenv(
            "TIGERGRAPH_GRAPH_NAME", ""
        )
        self.username = self.config.tigergraph_username or os.getenv("TIGERGRAPH_USERNAME", "")
        self.password = self.config.tigergraph_password or os.getenv("TIGERGRAPH_PASSWORD", "")
        self.secret = self.config.tigergraph_secret or os.getenv("TIGERGRAPH_SECRET", "")
        self.token = self.config.tigergraph_token or os.getenv("TIGERGRAPH_TOKEN", "")
        self.timeout = float(
            self.config.tigergraph_timeout or os.getenv("TIGERGRAPH_TIMEOUT", "10")
        )
        retry_attempts = self.config.tigergraph_retry_attempts or int(
            os.getenv("TIGERGRAPH_RETRY_ATTEMPTS", "3")
        )
        self.max_attempts = max(
            1,
            retry_attempts,
        )
        self.enabled = (
            self.config.rag_graph_enabled and self.config.rag_graph_store_provider == "tigergraph"
        )

        self._http_client = http_client
        self._client_factory = client_factory
        self._owns_client = http_client is None
        self._connected = http_client is not None or client_factory is not None

    async def __aenter__(self) -> TigerGraphClient:
        """Open the client for use in an async context manager."""

        await self.connect()
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        """Close the owned HTTP client when leaving an async context manager."""

        await self.close()

    @property
    def is_connected(self) -> bool:
        """Return whether an HTTP client or factory is ready for operations."""

        return self._connected and (
            self._http_client is not None or self._client_factory is not None
        )

    async def connect(self) -> bool:
        """Validate opt-in configuration and authenticate lazily when needed."""

        if not self.enabled:
            logger.info("TigerGraph is not selected, skipping connection")
            return False
        if not self.base_url or not self.graph_name:
            logger.error("TigerGraph requires TIGERGRAPH_BASE_URL and TIGERGRAPH_GRAPH_NAME")
            return False
        try:
            await self._open_client()
            if not self.token and self.secret:
                await self.authenticate()
            self._connected = True
            return True
        except Exception as exc:
            logger.error("Failed to connect to TigerGraph: %s", _safe_error(exc))
            await self.close()
            return False

    async def close(self) -> None:
        """Close an owned HTTP client idempotently."""

        client = self._http_client
        self._http_client = None
        self._connected = False
        if client is not None and self._owns_client:
            await _maybe_await(client.close())

    async def authenticate(self) -> str:
        """Request and store a TigerGraph token from a configured secret."""

        if not self.secret:
            raise TigerGraphError("TigerGraph authentication requires a secret or token")
        response = await self._request(
            "GET",
            "/requesttoken",
            params={"secret": self.secret},
            authenticated=False,
        )
        token = _extract_token(response)
        if not token:
            raise TigerGraphError("TigerGraph token response did not contain a token")
        self.token = token
        return token

    async def health(self) -> TigerGraphHealth:
        """Return REST++ health without mutating graph data."""

        try:
            response = await self._raw_request("GET", "/echo", authenticated=True)
            return TigerGraphHealth(
                ok=response.status_code < 400, status_code=response.status_code, message="ok"
            )
        except Exception as exc:
            return TigerGraphHealth(ok=False, status_code=None, message=_safe_error(exc))

    async def create_vertex(self, vertex: TigerGraphVertex) -> dict[str, Any]:
        """Create or replace one tenant-scoped vertex."""

        return await self._upsert_vertices([vertex])

    async def get_vertex(
        self, vertex_type: str, vertex_id: str, *, tenant_id: str
    ) -> dict[str, Any] | None:
        """Read one vertex and return it only when tenant metadata matches."""

        _require_safe_name(vertex_type, "vertex_type")
        _require_non_empty(vertex_id, "vertex_id")
        _require_non_empty(tenant_id, "tenant_id")
        payload = await self._request(
            "GET",
            f"/graph/{_path(self.graph_name)}/vertices/{_path(vertex_type)}/{_path(vertex_id)}",
        )
        vertices = _first_list(payload, "vertices", "results")
        for raw_vertex in vertices:
            vertex_data = _graph_record(raw_vertex)
            attributes = dict(vertex_data.get("attributes") or vertex_data)
            if attributes.get("tenant_id") == tenant_id:
                return vertex_data
        return None

    async def update_vertex(
        self,
        vertex_type: str,
        vertex_id: str,
        *,
        tenant_id: str,
        attributes: Mapping[str, Any],
        graph_layer: str | None = None,
    ) -> dict[str, Any]:
        """Patch safe attributes on one tenant-scoped vertex."""

        return await self.create_vertex(
            TigerGraphVertex(vertex_type, vertex_id, tenant_id, attributes, graph_layer)
        )

    async def delete_vertex(self, vertex_type: str, vertex_id: str, *, tenant_id: str) -> bool:
        """Delete one vertex after verifying tenant ownership."""

        existing = await self.get_vertex(vertex_type, vertex_id, tenant_id=tenant_id)
        if existing is None:
            return False
        await self._request(
            "DELETE",
            f"/graph/{_path(self.graph_name)}/vertices/{_path(vertex_type)}/{_path(vertex_id)}",
        )
        return True

    async def create_edge(self, edge: TigerGraphEdge) -> dict[str, Any]:
        """Create or replace one tenant-scoped edge."""

        return await self._upsert_edges([edge])

    async def get_edge(self, edge: TigerGraphEdge) -> dict[str, Any] | None:
        """Read one edge and return it only when tenant metadata matches."""

        payload = await self._request("GET", self._edge_path(edge))
        edges = _first_list(payload, "edges", "results")
        for raw_edge in edges:
            edge_data = _graph_record(raw_edge)
            attributes = dict(edge_data.get("attributes") or edge_data)
            if attributes.get("tenant_id") == edge.tenant_id:
                return edge_data
        return None

    async def update_edge(self, edge: TigerGraphEdge) -> dict[str, Any]:
        """Patch safe attributes on one tenant-scoped edge."""

        return await self.create_edge(edge)

    async def delete_edge(self, edge: TigerGraphEdge) -> bool:
        """Delete one edge after verifying tenant ownership."""

        existing = await self.get_edge(edge)
        if existing is None:
            return False
        await self._request("DELETE", self._edge_path(edge))
        return True

    async def execute_gsql(
        self,
        query_name: str,
        *,
        tenant_id: str,
        params: Mapping[str, Any] | None = None,
    ) -> TigerGraphQueryResult:
        """Execute an installed GSQL query with mandatory tenant scope."""

        _require_safe_name(query_name, "query_name")
        _require_non_empty(tenant_id, "tenant_id")
        query_params = dict(params or {})
        supplied_tenant = query_params.get("tenant_id")
        if supplied_tenant is not None and supplied_tenant != tenant_id:
            raise TigerGraphError("GSQL query tenant_id does not match explicit tenant scope")
        query_params["tenant_id"] = tenant_id
        payload = await self._request(
            "POST",
            f"/query/{_path(self.graph_name)}/{_path(query_name)}",
            json=query_params,
        )
        return TigerGraphQueryResult(
            query_name=query_name,
            tenant_id=tenant_id,
            data=payload.get("results", payload.get("data", payload)),
            raw=payload,
        )

    async def _upsert_vertices(self, vertices: list[TigerGraphVertex]) -> dict[str, Any]:
        graph_payload: dict[str, Any] = {"vertices": {}}
        for vertex in vertices:
            graph_payload["vertices"].setdefault(vertex.vertex_type, {})[vertex.vertex_id] = {
                "attributes": vertex.to_attributes()
            }
        return await self._request(
            "POST",
            f"/graph/{_path(self.graph_name)}",
            json=graph_payload,
        )

    async def _upsert_edges(self, edges: list[TigerGraphEdge]) -> dict[str, Any]:
        graph_payload: dict[str, Any] = {"edges": {}}
        for edge in edges:
            source_edges = (
                graph_payload["edges"]
                .setdefault(edge.from_vertex_type, {})
                .setdefault(edge.from_vertex_id, {})
            )
            edge_bucket = source_edges.setdefault(edge.edge_type, {}).setdefault(
                edge.to_vertex_type, {}
            )
            edge_bucket[edge.to_vertex_id] = {"attributes": edge.to_attributes()}
        return await self._request(
            "POST",
            f"/graph/{_path(self.graph_name)}",
            json=graph_payload,
        )

    def _edge_path(self, edge: TigerGraphEdge) -> str:
        return (
            f"/graph/{_path(self.graph_name)}/edges/{_path(edge.from_vertex_type)}"
            f"/{_path(edge.from_vertex_id)}/{_path(edge.edge_type)}"
            f"/{_path(edge.to_vertex_type)}/{_path(edge.to_vertex_id)}"
        )

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json: Mapping[str, Any] | None = None,
        params: Mapping[str, Any] | None = None,
        authenticated: bool = True,
    ) -> dict[str, Any]:
        response = await self._raw_request(
            method,
            path,
            json=json,
            params=params,
            authenticated=authenticated,
        )
        payload = response.json()
        if not isinstance(payload, Mapping):
            raise TigerGraphError("TigerGraph response JSON must be an object")
        return dict(payload)

    async def _raw_request(
        self,
        method: str,
        path: str,
        *,
        json: Mapping[str, Any] | None = None,
        params: Mapping[str, Any] | None = None,
        authenticated: bool = True,
    ) -> _AsyncResponseLike:
        if not self.base_url:
            raise TigerGraphError("TigerGraph requires configured base_url")
        client = await self._open_client()
        headers = self._headers(authenticated=authenticated)
        url = f"{self.base_url}/restpp{path}"
        last_error: BaseException | None = None
        for attempt in range(1, self.max_attempts + 1):
            try:
                response = await client.request(
                    method.upper(),
                    url,
                    headers=headers,
                    json=json,
                    params=params,
                )
                if response.status_code < 400:
                    return response
                if (
                    response.status_code not in {408, 429, 500, 502, 503, 504}
                    or attempt == self.max_attempts
                ):
                    raise TigerGraphError(
                        f"TigerGraph HTTP {response.status_code} for {method.upper()} {path}"
                    )
            except Exception as exc:
                last_error = exc
                if attempt == self.max_attempts or not _is_retryable(exc):
                    logger.error("TigerGraph request failed: %s", _safe_error(exc))
                    raise TigerGraphError(f"TigerGraph request failed: {_safe_error(exc)}") from exc
        raise TigerGraphError(f"TigerGraph request failed: {_safe_error(last_error)}")

    async def _open_client(self) -> _AsyncHttpClientLike:
        if self._http_client is not None:
            return self._http_client
        if self._client_factory is not None:
            self._http_client = cast(
                _AsyncHttpClientLike, await _maybe_await(self._client_factory())
            )
            return self._http_client
        try:
            import httpx
        except Exception as exc:
            raise TigerGraphError("httpx is required for TigerGraph HTTP access") from exc
        self._http_client = cast(
            _AsyncHttpClientLike, cast(object, httpx.AsyncClient(timeout=self.timeout))
        )
        return self._http_client

    def _headers(self, *, authenticated: bool) -> dict[str, str]:
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if authenticated and self.token:
            headers["Authorization"] = f"Bearer {self.token}"
            headers["X-Token"] = self.token
        return headers


def _extract_token(payload: Mapping[str, Any]) -> str:
    token = payload.get("token") or payload.get("Token")
    if token is None and isinstance(payload.get("results"), Mapping):
        results = cast(Mapping[str, Any], payload["results"])
        token = results.get("token") or results.get("Token")
    return str(token or "")


def _first_list(payload: Mapping[str, Any], *keys: str) -> list[Any]:
    for key in keys:
        value = payload.get(key)
        if isinstance(value, list):
            return value
        if isinstance(value, Mapping):
            return list(value.values())
    return []


def _graph_record(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    return {key: getattr(value, key) for key in dir(value) if _safe_public_attr(value, key)}


def _safe_public_attr(value: Any, key: str) -> bool:
    if key.startswith("_"):
        return False
    try:
        return not callable(getattr(value, key))
    except Exception:
        return False


def _path(value: str) -> str:
    return quote(value, safe="")


def _strip_trailing_slash(value: str) -> str:
    return value.rstrip("/")


def _require_non_empty(value: str, field_name: str) -> None:
    if not str(value).strip():
        raise TigerGraphError(f"{field_name} is required")


def _require_safe_name(value: str, field_name: str) -> None:
    _require_non_empty(value, field_name)
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", value):
        raise TigerGraphError(f"{field_name} must be a safe TigerGraph identifier")


def _is_retryable(exc: BaseException) -> bool:
    return not isinstance(exc, TigerGraphError) or "HTTP 4" not in str(exc)


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


def _safe_error(exc: BaseException | None) -> str:
    if exc is None:
        return "unknown error"
    text = str(exc) or exc.__class__.__name__
    for secret in (
        os.getenv("TIGERGRAPH_TOKEN", ""),
        os.getenv("TIGERGRAPH_SECRET", ""),
        os.getenv("TIGERGRAPH_PASSWORD", ""),
    ):
        if secret:
            text = text.replace(secret, "[redacted]")
    text = re.sub(r"(Bearer\s+)(\S+)", r"\1[redacted]", text, flags=re.IGNORECASE)
    return re.sub(
        r"(token|secret|password)(=|\s+)\S+", r"\1\2[redacted]", text, flags=re.IGNORECASE
    )


__all__ = [
    "GRAPH_LAYERS",
    "TigerGraphClient",
    "TigerGraphEdge",
    "TigerGraphError",
    "TigerGraphHealth",
    "TigerGraphQueryResult",
    "TigerGraphVertex",
]

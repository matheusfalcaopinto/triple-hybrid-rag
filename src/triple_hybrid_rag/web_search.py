"""Safe web-search provider adapters.

The adapters in this module are disabled-by-default building blocks. They return
contract records, validate configured and returned URLs before use, and keep
query observability to hashes and counts rather than raw query text.
"""

from __future__ import annotations

import ipaddress
import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, cast
from urllib.parse import urljoin, urlparse, urlunparse

import httpx

from triple_hybrid_rag.config import RAGConfig, get_settings
from triple_hybrid_rag.contracts import ProviderCapabilities, ProviderKind, WebSearchResult
from triple_hybrid_rag.observability import stable_hash
from triple_hybrid_rag.policy import RuntimeBudget

logger = logging.getLogger(__name__)

DEFAULT_WEB_SEARCH_TIMEOUT_SECONDS = 3.0
DEFAULT_WEB_SEARCH_RESULT_CAP = 5
MAX_WEB_SEARCH_RESULT_CAP = 10
BRAVE_SEARCH_RATE_LIMIT_RETRIES = 1
BRAVE_SEARCH_BASE_URL = "https://api.search.brave.com/res/v1/web/search"
EXA_SEARCH_BASE_URL = "https://api.exa.ai/search"
UNSAFE_HOSTNAMES = {
    "localhost",
    "metadata",
    "metadata.google.internal",
    "169.254.169.254",
    "instance-data",
}


class WebSearchConfigurationError(ValueError):
    """Raised when web-search configuration is unsafe or incomplete."""


class WebSearchSecurityError(ValueError):
    """Raised when a configured or returned URL violates web-search policy."""


class WebSearchHTTPClient(Protocol):
    """Minimal async HTTP client seam used by web-search providers."""

    async def get(self, url: str, **kwargs: Any) -> httpx.Response: ...

    async def post(self, url: str, **kwargs: Any) -> httpx.Response: ...

    async def aclose(self) -> None: ...


class WebSearchProviderError(RuntimeError):
    """Raised when a web-search provider request fails safely."""


class WebSearchRateLimitError(WebSearchProviderError):
    """Raised when a web-search provider reports rate limiting."""


@dataclass(frozen=True)
class WebSearchURLPolicy:
    """Allow/block policy applied before requests and before result exposure."""

    allowed_hosts: tuple[str, ...] = ()
    blocked_hosts: tuple[str, ...] = ()
    allow_http: bool = False

    def validate_base_url(self, url: str) -> str:
        """Validate and normalize a provider base URL before any request."""

        parsed = self._validated_parse(url, purpose="base_url")
        normalized_path = parsed.path.rstrip("/")
        return cast(str, urlunparse((parsed.scheme, parsed.netloc, normalized_path, "", "", "")))

    def validate_result_url(self, url: str) -> str:
        """Validate a provider-returned result URL before exposing it."""

        parsed = self._validated_parse(url, purpose="result_url")
        return cast(
            str,
            urlunparse((parsed.scheme, parsed.netloc, parsed.path or "/", "", parsed.query, "")),
        )

    def _validated_parse(self, url: str, *, purpose: str) -> Any:
        parsed = urlparse(url.strip())
        if parsed.scheme not in {"https", "http"}:
            raise WebSearchSecurityError(f"{purpose} must use http or https")
        if parsed.scheme == "http" and not self.allow_http:
            raise WebSearchSecurityError(
                f"{purpose} must use https unless HTTP is explicitly allowed"
            )
        if not parsed.hostname:
            raise WebSearchSecurityError(f"{purpose} must include a hostname")
        if parsed.username is not None or parsed.password is not None:
            raise WebSearchSecurityError(f"{purpose} must not contain credentials")

        host = parsed.hostname.rstrip(".").lower()
        self._validate_host(host, purpose=purpose)
        return parsed

    def _validate_host(self, host: str, *, purpose: str) -> None:
        if host in UNSAFE_HOSTNAMES or host.endswith(".localhost"):
            raise WebSearchSecurityError(f"{purpose} host is blocked by SSRF policy")
        if any(_host_matches(host, blocked) for blocked in self.blocked_hosts):
            raise WebSearchSecurityError(f"{purpose} host is blocklisted")
        if self.allowed_hosts and not any(
            _host_matches(host, allowed) for allowed in self.allowed_hosts
        ):
            raise WebSearchSecurityError(f"{purpose} host is not allowlisted")

        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            return

        if _is_unsafe_ip(address):
            raise WebSearchSecurityError(f"{purpose} host resolves to a blocked address range")


@dataclass
class WebSearchAudit:
    """Redacted web-search trace metadata."""

    provider: str
    query_hash: str
    result_count: int
    duration_ms: float
    cache_hit: bool = False
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible redacted audit metadata."""

        return {
            "provider": self.provider,
            "query_hash": self.query_hash,
            "result_count": self.result_count,
            "duration_ms": round(self.duration_ms, 3),
            "cache_hit": self.cache_hit,
            "error": self.error,
        }


class DisabledWebSearchProvider:
    """Explicit disabled provider used by default configuration."""

    def __init__(self) -> None:
        self.capabilities = _capabilities("disabled", requires_network=False)
        self.last_audit: WebSearchAudit | None = None

    async def search(self, query: str, *, tenant_id: str, top_k: int = 3) -> list[WebSearchResult]:
        start = time.perf_counter()
        self.last_audit = WebSearchAudit(
            provider=self.capabilities.provider_name,
            query_hash=stable_hash(query),
            result_count=0,
            duration_ms=(time.perf_counter() - start) * 1000,
        )
        return []

    async def close(self) -> None:
        return None


class FakeWebSearchProvider:
    """Deterministic no-network provider for tests and explicit fakes."""

    def __init__(
        self,
        *,
        result_cap: int = DEFAULT_WEB_SEARCH_RESULT_CAP,
        runtime_budget: RuntimeBudget | None = None,
    ) -> None:
        self.runtime_budget = runtime_budget or RuntimeBudget()
        self.result_cap = min(_bounded_top_k(result_cap), self.runtime_budget.max_web_results)
        self.capabilities = _capabilities("fake", requires_network=False)
        self.last_audit: WebSearchAudit | None = None

    async def search(self, query: str, *, tenant_id: str, top_k: int = 3) -> list[WebSearchResult]:
        start = time.perf_counter()
        bounded_top_k = min(_bounded_top_k(top_k), self.result_cap)
        query_hash = stable_hash(query)
        results = [
            WebSearchResult(
                result_id=f"web-{stable_hash([tenant_id, query_hash, index])[-12:]}",
                title=f"Fake result {index + 1}",
                url=f"https://example.test/{tenant_id}/{index}",
                snippet=f"Deterministic web snippet {index + 1}",
                provider=self.capabilities.provider_name,
                score=round(1.0 - index / max(bounded_top_k, 1), 6),
                tenant_id=tenant_id,
                metadata={"query_hash": query_hash, "cache_policy": "no-store"},
            )
            for index in range(bounded_top_k)
        ]
        self.last_audit = WebSearchAudit(
            provider=self.capabilities.provider_name,
            query_hash=query_hash,
            result_count=len(results),
            duration_ms=(time.perf_counter() - start) * 1000,
        )
        return results

    async def close(self) -> None:
        return None


class SafeSearXNGWebSearchProvider:
    """SearXNG JSON adapter with SSRF-safe base and result URL validation."""

    def __init__(
        self,
        *,
        base_url: str,
        timeout_seconds: float = DEFAULT_WEB_SEARCH_TIMEOUT_SECONDS,
        result_cap: int = DEFAULT_WEB_SEARCH_RESULT_CAP,
        policy: WebSearchURLPolicy | None = None,
        http_client: WebSearchHTTPClient | None = None,
        runtime_budget: RuntimeBudget | None = None,
        allowed_tenant_ids: Sequence[str] = (),
    ) -> None:
        self.runtime_budget = runtime_budget or RuntimeBudget()
        self.policy = policy or WebSearchURLPolicy()
        self.base_url = self.policy.validate_base_url(base_url)
        self.timeout_seconds = min(
            max(0.1, float(timeout_seconds)), self.runtime_budget.provider_timeout_ms / 1000
        )
        self.result_cap = min(_bounded_top_k(result_cap), self.runtime_budget.max_web_results)
        self._client = http_client
        self._owns_client = http_client is None
        self.capabilities = _capabilities("searxng", requires_network=True)
        self.last_audit: WebSearchAudit | None = None
        self.allowed_tenant_ids = frozenset(
            tenant_id for tenant_id in allowed_tenant_ids if tenant_id
        )

    async def search(self, query: str, *, tenant_id: str, top_k: int = 3) -> list[WebSearchResult]:
        start = time.perf_counter()
        query_hash = stable_hash(query)
        bounded_top_k = min(_bounded_top_k(top_k), self.result_cap)
        if self.allowed_tenant_ids and tenant_id not in self.allowed_tenant_ids:
            self.last_audit = WebSearchAudit(
                provider=self.capabilities.provider_name,
                query_hash=query_hash,
                result_count=0,
                duration_ms=(time.perf_counter() - start) * 1000,
                error="TenantNotEnabled",
            )
            logger.warning(
                "web_search_tenant_denied provider=%s query_hash=%s tenant_hash=%s",
                self.capabilities.provider_name,
                query_hash,
                stable_hash(tenant_id),
            )
            return []
        try:
            client = self._client
            if client is None:
                client = cast(
                    WebSearchHTTPClient,
                    cast(object, httpx.AsyncClient(timeout=self.timeout_seconds)),
                )
                self._client = client
            response = await client.get(
                urljoin(f"{self.base_url}/", "search"),
                params={"q": query, "format": "json", "categories": "general"},
            )
            response.raise_for_status()
            results = self._parse_results(
                _json_mapping(response),
                tenant_id=tenant_id,
                top_k=bounded_top_k,
                query_hash=query_hash,
            )
            self.last_audit = WebSearchAudit(
                provider=self.capabilities.provider_name,
                query_hash=query_hash,
                result_count=len(results),
                duration_ms=(time.perf_counter() - start) * 1000,
            )
            logger.info(
                "web_search_completed provider=%s query_hash=%s result_count=%s",
                self.capabilities.provider_name,
                query_hash,
                len(results),
            )
            return results
        except Exception as exc:
            self.last_audit = WebSearchAudit(
                provider=self.capabilities.provider_name,
                query_hash=query_hash,
                result_count=0,
                duration_ms=(time.perf_counter() - start) * 1000,
                error=exc.__class__.__name__,
            )
            logger.warning(
                "web_search_failed provider=%s query_hash=%s error_type=%s",
                self.capabilities.provider_name,
                query_hash,
                exc.__class__.__name__,
            )
            raise

    async def close(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()

    def _parse_results(
        self,
        payload: Mapping[str, Any],
        *,
        tenant_id: str,
        top_k: int,
        query_hash: str,
    ) -> list[WebSearchResult]:
        raw_results = payload.get("results", [])
        if not isinstance(raw_results, Sequence) or isinstance(
            raw_results, (str, bytes, bytearray)
        ):
            return []
        results: list[WebSearchResult] = []
        for index, item in enumerate(raw_results):
            if len(results) >= top_k or not isinstance(item, Mapping):
                continue
            raw_url = str(item.get("url", ""))
            validated_url = _safe_result_url(self.policy, raw_url, self.capabilities.provider_name)
            if validated_url is None:
                continue
            title = _trim(str(item.get("title", "")), 200)
            snippet = _trim(str(item.get("content", item.get("snippet", ""))), 500)
            results.append(
                WebSearchResult(
                    result_id=f"searxng-{stable_hash([validated_url, index])[-12:]}",
                    title=title,
                    url=validated_url,
                    snippet=snippet,
                    provider=self.capabilities.provider_name,
                    score=_score_from_item(item, index),
                    tenant_id=tenant_id,
                    metadata=_result_metadata(
                        provider=self.capabilities.provider_name,
                        url=validated_url,
                        index=index,
                        query_hash=query_hash,
                    ),
                )
            )
        return results


class BraveWebSearchProvider:
    """Brave Search API adapter with injectable HTTP client seam."""

    def __init__(
        self,
        *,
        api_key: str = "",
        base_url: str = BRAVE_SEARCH_BASE_URL,
        timeout_seconds: float = DEFAULT_WEB_SEARCH_TIMEOUT_SECONDS,
        result_cap: int = DEFAULT_WEB_SEARCH_RESULT_CAP,
        policy: WebSearchURLPolicy | None = None,
        http_client: WebSearchHTTPClient | None = None,
        runtime_budget: RuntimeBudget | None = None,
        allowed_tenant_ids: Sequence[str] = (),
    ) -> None:
        if not api_key and http_client is None:
            raise WebSearchConfigurationError(
                "Brave web search requires an API key or injected client"
            )
        self.runtime_budget = runtime_budget or RuntimeBudget()
        self.policy = policy or WebSearchURLPolicy()
        self.base_url = self.policy.validate_base_url(base_url)
        self.timeout_seconds = min(
            max(0.1, float(timeout_seconds)), self.runtime_budget.provider_timeout_ms / 1000
        )
        self.result_cap = min(_bounded_top_k(result_cap), self.runtime_budget.max_web_results)
        self._client = http_client
        self._owns_client = http_client is None
        self.api_key = api_key
        self.capabilities = _capabilities("brave", requires_network=True)
        self.last_audit: WebSearchAudit | None = None
        self.allowed_tenant_ids = frozenset(
            tenant_id for tenant_id in allowed_tenant_ids if tenant_id
        )

    async def search(self, query: str, *, tenant_id: str, top_k: int = 3) -> list[WebSearchResult]:
        start = time.perf_counter()
        query_hash = stable_hash(query)
        bounded_top_k = min(_bounded_top_k(top_k), self.result_cap)
        if self.allowed_tenant_ids and tenant_id not in self.allowed_tenant_ids:
            self.last_audit = WebSearchAudit(
                provider=self.capabilities.provider_name,
                query_hash=query_hash,
                result_count=0,
                duration_ms=(time.perf_counter() - start) * 1000,
                error="TenantNotEnabled",
            )
            logger.warning(
                "web_search_tenant_denied provider=%s query_hash=%s tenant_hash=%s",
                self.capabilities.provider_name,
                query_hash,
                stable_hash(tenant_id),
            )
            return []
        try:
            client = self._client
            if client is None:
                client = cast(
                    WebSearchHTTPClient,
                    cast(object, httpx.AsyncClient(timeout=self.timeout_seconds)),
                )
                self._client = client
            response = await self._get_with_rate_limit_retry(
                client,
                query=query,
                top_k=bounded_top_k,
                query_hash=query_hash,
            )
            payload = _json_mapping(response)
            raw_web = payload.get("web", {})
            raw_results = raw_web.get("results", []) if isinstance(raw_web, Mapping) else []
            results = self._parse_results(
                raw_results,
                tenant_id=tenant_id,
                top_k=bounded_top_k,
                query_hash=query_hash,
            )
            self.last_audit = WebSearchAudit(
                provider=self.capabilities.provider_name,
                query_hash=query_hash,
                result_count=len(results),
                duration_ms=(time.perf_counter() - start) * 1000,
            )
            return results
        except Exception as exc:
            self.last_audit = WebSearchAudit(
                provider=self.capabilities.provider_name,
                query_hash=query_hash,
                result_count=0,
                duration_ms=(time.perf_counter() - start) * 1000,
                error=exc.__class__.__name__,
            )
            logger.warning(
                "web_search_failed provider=%s query_hash=%s error_type=%s",
                self.capabilities.provider_name,
                query_hash,
                exc.__class__.__name__,
            )
            raise

    async def close(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()

    async def _get_with_rate_limit_retry(
        self,
        client: WebSearchHTTPClient,
        *,
        query: str,
        top_k: int,
        query_hash: str,
    ) -> httpx.Response:
        for attempt in range(BRAVE_SEARCH_RATE_LIMIT_RETRIES + 1):
            response = await client.get(
                self.base_url,
                params={"q": query, "count": top_k},
                headers={"Accept": "application/json", "X-Subscription-Token": self.api_key},
            )
            try:
                _raise_for_provider_status(response, provider=self.capabilities.provider_name)
            except WebSearchRateLimitError:
                if attempt >= BRAVE_SEARCH_RATE_LIMIT_RETRIES:
                    raise
                logger.warning(
                    "web_search_rate_limited_retry provider=%s query_hash=%s retry=%s max_retries=%s",
                    self.capabilities.provider_name,
                    query_hash,
                    attempt + 1,
                    BRAVE_SEARCH_RATE_LIMIT_RETRIES,
                )
                continue
            return response
        raise WebSearchRateLimitError(
            f"{self.capabilities.provider_name} web search rate limit exceeded"
        )

    def _parse_results(
        self,
        raw_results: object,
        *,
        tenant_id: str,
        top_k: int,
        query_hash: str,
    ) -> list[WebSearchResult]:
        if not isinstance(raw_results, Sequence) or isinstance(
            raw_results, (str, bytes, bytearray)
        ):
            return []
        results: list[WebSearchResult] = []
        for index, item in enumerate(raw_results):
            if len(results) >= top_k or not isinstance(item, Mapping):
                continue
            raw_url = str(item.get("url", ""))
            validated_url = _safe_result_url(self.policy, raw_url, self.capabilities.provider_name)
            if validated_url is None:
                continue
            title = _trim(str(item.get("title", "")), 200)
            snippet = _trim(str(item.get("description", item.get("snippet", ""))), 500)
            results.append(
                WebSearchResult(
                    result_id=f"brave-{stable_hash([validated_url, index])[-12:]}",
                    title=title,
                    url=validated_url,
                    snippet=snippet,
                    provider=self.capabilities.provider_name,
                    score=_score_from_item(item, index),
                    tenant_id=tenant_id,
                    metadata=_result_metadata(
                        provider=self.capabilities.provider_name,
                        url=validated_url,
                        index=index,
                        query_hash=query_hash,
                    ),
                )
            )
        return results


class ExaWebSearchProvider(BraveWebSearchProvider):
    """Exa web-search API adapter with injectable HTTP client seam."""

    def __init__(
        self,
        *,
        api_key: str = "",
        base_url: str = EXA_SEARCH_BASE_URL,
        timeout_seconds: float = DEFAULT_WEB_SEARCH_TIMEOUT_SECONDS,
        result_cap: int = DEFAULT_WEB_SEARCH_RESULT_CAP,
        policy: WebSearchURLPolicy | None = None,
        http_client: WebSearchHTTPClient | None = None,
        runtime_budget: RuntimeBudget | None = None,
        allowed_tenant_ids: Sequence[str] = (),
    ) -> None:
        if not api_key and http_client is None:
            raise WebSearchConfigurationError(
                "Exa web search requires an API key or injected client"
            )
        BraveWebSearchProvider.__init__(
            self,
            api_key=api_key,
            base_url=base_url,
            timeout_seconds=timeout_seconds,
            result_cap=result_cap,
            policy=policy,
            http_client=http_client,
            runtime_budget=runtime_budget,
            allowed_tenant_ids=allowed_tenant_ids,
        )
        self.capabilities = _capabilities("exa", requires_network=True)

    async def search(self, query: str, *, tenant_id: str, top_k: int = 3) -> list[WebSearchResult]:
        start = time.perf_counter()
        query_hash = stable_hash(query)
        bounded_top_k = min(_bounded_top_k(top_k), self.result_cap)
        if self._tenant_denied(tenant_id, query_hash=query_hash, start=start):
            return []
        try:
            client = self._client
            if client is None:
                client = cast(
                    WebSearchHTTPClient,
                    cast(object, httpx.AsyncClient(timeout=self.timeout_seconds)),
                )
                self._client = client
            response = await client.post(
                self.base_url,
                json={"query": query, "numResults": bounded_top_k},
                headers={"Accept": "application/json", "Authorization": f"Bearer {self.api_key}"},
            )
            _raise_for_provider_status(response, provider=self.capabilities.provider_name)
            payload = _json_mapping(response)
            results = self._parse_results(
                payload.get("results", []),
                tenant_id=tenant_id,
                top_k=bounded_top_k,
                query_hash=query_hash,
            )
            self.last_audit = WebSearchAudit(
                provider=self.capabilities.provider_name,
                query_hash=query_hash,
                result_count=len(results),
                duration_ms=(time.perf_counter() - start) * 1000,
            )
            return results
        except Exception as exc:
            self.last_audit = WebSearchAudit(
                provider=self.capabilities.provider_name,
                query_hash=query_hash,
                result_count=0,
                duration_ms=(time.perf_counter() - start) * 1000,
                error=exc.__class__.__name__,
            )
            logger.warning(
                "web_search_failed provider=%s query_hash=%s error_type=%s",
                self.capabilities.provider_name,
                query_hash,
                exc.__class__.__name__,
            )
            raise

    async def get_contents(
        self,
        urls: Sequence[str],
        *,
        tenant_id: str,
    ) -> list[dict[str, Any]]:
        """Return Exa page contents for SSRF-safe URLs only."""

        start = time.perf_counter()
        query_hash = stable_hash(["contents", tenant_id, list(urls)])
        if self._tenant_denied(tenant_id, query_hash=query_hash, start=start):
            return []
        safe_urls = [
            validated_url
            for url in urls
            if (
                validated_url := _safe_result_url(
                    self.policy, str(url), self.capabilities.provider_name
                )
            )
            is not None
        ]
        bounded_urls = safe_urls[: self.result_cap]
        if not bounded_urls:
            self.last_audit = WebSearchAudit(
                provider=self.capabilities.provider_name,
                query_hash=query_hash,
                result_count=0,
                duration_ms=(time.perf_counter() - start) * 1000,
            )
            return []
        try:
            client = self._client
            if client is None:
                client = cast(
                    WebSearchHTTPClient,
                    cast(object, httpx.AsyncClient(timeout=self.timeout_seconds)),
                )
                self._client = client
            response = await client.post(
                _exa_companion_endpoint(self.base_url, "contents"),
                json={"urls": bounded_urls},
                headers={"Accept": "application/json", "Authorization": f"Bearer {self.api_key}"},
            )
            _raise_for_provider_status(response, provider=self.capabilities.provider_name)
            records = self._parse_content_results(
                _json_mapping(response).get("results", []), tenant_id
            )
            self.last_audit = WebSearchAudit(
                provider=self.capabilities.provider_name,
                query_hash=query_hash,
                result_count=len(records),
                duration_ms=(time.perf_counter() - start) * 1000,
            )
            return records
        except Exception as exc:
            self.last_audit = WebSearchAudit(
                provider=self.capabilities.provider_name,
                query_hash=query_hash,
                result_count=0,
                duration_ms=(time.perf_counter() - start) * 1000,
                error=exc.__class__.__name__,
            )
            logger.warning(
                "web_search_contents_failed provider=%s query_hash=%s error_type=%s",
                self.capabilities.provider_name,
                query_hash,
                exc.__class__.__name__,
            )
            raise

    def _parse_results(
        self,
        raw_results: object,
        *,
        tenant_id: str,
        top_k: int,
        query_hash: str,
    ) -> list[WebSearchResult]:
        if not isinstance(raw_results, Sequence) or isinstance(
            raw_results, (str, bytes, bytearray)
        ):
            return []
        results: list[WebSearchResult] = []
        for index, item in enumerate(raw_results):
            if len(results) >= top_k or not isinstance(item, Mapping):
                continue
            raw_url = str(item.get("url", ""))
            validated_url = _safe_result_url(self.policy, raw_url, self.capabilities.provider_name)
            if validated_url is None:
                continue
            title = _trim(str(item.get("title", "")), 200)
            snippet = _trim(str(item.get("text", item.get("snippet", ""))), 500)
            results.append(
                WebSearchResult(
                    result_id=f"exa-{stable_hash([validated_url, index])[-12:]}",
                    title=title,
                    url=validated_url,
                    snippet=snippet,
                    provider=self.capabilities.provider_name,
                    score=_score_from_item(item, index),
                    tenant_id=tenant_id,
                    metadata=_result_metadata(
                        provider=self.capabilities.provider_name,
                        url=validated_url,
                        index=index,
                        query_hash=query_hash,
                    ),
                )
            )
        return results

    def _parse_content_results(
        self,
        raw_results: object,
        tenant_id: str,
    ) -> list[dict[str, Any]]:
        if not isinstance(raw_results, Sequence) or isinstance(
            raw_results, (str, bytes, bytearray)
        ):
            return []
        records: list[dict[str, Any]] = []
        for index, item in enumerate(raw_results):
            if len(records) >= self.result_cap or not isinstance(item, Mapping):
                continue
            raw_url = str(item.get("url") or item.get("sourceUrl") or "")
            validated_url = _safe_result_url(self.policy, raw_url, self.capabilities.provider_name)
            if validated_url is None:
                continue
            records.append(
                {
                    "content_id": f"exa-content-{stable_hash([validated_url, index])[-12:]}",
                    "url": validated_url,
                    "title": _trim(str(item.get("title", "")), 200),
                    "text": _trim(str(item.get("text", item.get("content", ""))), 20_000),
                    "summary": _trim(str(item.get("summary", "")), 2_000),
                    "provider": self.capabilities.provider_name,
                    "tenant_id": tenant_id,
                    "metadata": {
                        "cache_policy": "no-store",
                        "source_uri": validated_url,
                        "policy": {
                            "provider": self.capabilities.provider_name,
                            "url_validated": True,
                            "source_host": (urlparse(validated_url).hostname or "")
                            .rstrip(".")
                            .lower(),
                        },
                    },
                }
            )
        return records

    def _tenant_denied(self, tenant_id: str, *, query_hash: str, start: float) -> bool:
        if not self.allowed_tenant_ids or tenant_id in self.allowed_tenant_ids:
            return False
        self.last_audit = WebSearchAudit(
            provider=self.capabilities.provider_name,
            query_hash=query_hash,
            result_count=0,
            duration_ms=(time.perf_counter() - start) * 1000,
            error="TenantNotEnabled",
        )
        logger.warning(
            "web_search_tenant_denied provider=%s query_hash=%s tenant_hash=%s",
            self.capabilities.provider_name,
            query_hash,
            stable_hash(tenant_id),
        )
        return True


def build_web_search_policy(
    *,
    allowed_hosts: Sequence[str] = (),
    blocked_hosts: Sequence[str] = (),
    allow_http: bool = False,
) -> WebSearchURLPolicy:
    """Create a normalized URL policy from config or factory metadata."""

    return WebSearchURLPolicy(
        allowed_hosts=tuple(_normalize_host(host) for host in allowed_hosts if host),
        blocked_hosts=tuple(_normalize_host(host) for host in blocked_hosts if host),
        allow_http=allow_http,
    )


def query_hash(query: str) -> str:
    """Return the stable query hash used by web-search traces."""

    return stable_hash(query)


def _capabilities(provider_name: str, *, requires_network: bool) -> ProviderCapabilities:
    return ProviderCapabilities(
        provider_name=provider_name,
        provider_kind=ProviderKind.WEB_SEARCH,
        version="web-search-v1",
        input_modalities=["text"],
        output_modalities=["web_search_result"],
        max_batch_size=1,
        requires_network=requires_network,
        metadata={"cache_policy": "no-store", "query_logging": "hash_only"},
    )


def _bounded_top_k(top_k: int) -> int:
    return max(0, min(int(top_k), MAX_WEB_SEARCH_RESULT_CAP))


def _host_matches(host: str, pattern: str) -> bool:
    normalized = _normalize_host(pattern)
    if normalized.startswith("*."):
        suffix = normalized[1:]
        return host.endswith(suffix) and host != normalized[2:]
    return host == normalized


def _normalize_host(host: str) -> str:
    return host.strip().rstrip(".").lower()


def _is_unsafe_ip(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return (
        address.is_loopback
        or address.is_private
        or address.is_link_local
        or address.is_multicast
        or address.is_reserved
        or address.is_unspecified
    )


def _trim(value: str, max_chars: int) -> str:
    return value.strip()[:max_chars]


def _score_from_item(item: Mapping[str, Any], index: int) -> float:
    score = item.get("score")
    if isinstance(score, int | float):
        return float(score)
    return round(1.0 / (index + 1), 6)


def _safe_result_url(policy: WebSearchURLPolicy, raw_url: str, provider: str) -> str | None:
    try:
        return policy.validate_result_url(raw_url)
    except WebSearchSecurityError as exc:
        logger.warning(
            "web_search_result_denied provider=%s reason=%s",
            provider,
            exc.__class__.__name__,
        )
        return None


def _exa_companion_endpoint(base_url: str, operation: str) -> str:
    parsed = urlparse(base_url)
    path_parts = [part for part in parsed.path.split("/") if part]
    if path_parts and path_parts[-1] in {"search", "contents"}:
        path_parts[-1] = operation
    else:
        path_parts.append(operation)
    return cast(
        str,
        urlunparse((parsed.scheme, parsed.netloc, "/" + "/".join(path_parts), "", "", "")),
    )


def _json_mapping(response: httpx.Response) -> Mapping[str, Any]:
    try:
        payload = response.json()
    except ValueError:
        return {}
    if isinstance(payload, Mapping):
        return payload
    return {}


def _raise_for_provider_status(response: httpx.Response, *, provider: str) -> None:
    status_code = response.status_code
    if status_code in {401, 403}:
        raise WebSearchConfigurationError(f"{provider} web search rejected configured credentials")
    if status_code == 429:
        raise WebSearchRateLimitError(f"{provider} web search rate limit exceeded")
    try:
        response.raise_for_status()
    except httpx.TimeoutException:
        raise
    except httpx.HTTPStatusError as exc:
        raise WebSearchProviderError(f"{provider} web search returned HTTP {status_code}") from exc


def _result_metadata(*, provider: str, url: str, index: int, query_hash: str) -> dict[str, Any]:
    host = urlparse(url).hostname or ""
    return {
        "cache_policy": "no-store",
        "query_hash": query_hash,
        "source_uri": url,
        "citation": {"label": f"[W{index + 1}]", "source_uri": url},
        "policy": {
            "provider": provider,
            "url_validated": True,
            "source_host": host.rstrip(".").lower(),
        },
    }


class WebSearcher:
    """High-level web search orchestrator with provider selection and fallback.

    Accepts ``RAGConfig`` for provider selection. Factory method selects the
    appropriate provider based on ``config.rag_web_search_provider``. Each
    provider instantiation is wrapped with try/except — failure falls back to
    the next available provider. SSRF validation is active for all providers
    via ``WebSearchURLPolicy`` derived from config.

    Provider options:
        ``"auto"`` — tries brave → exa → searxng based on available API keys.
        ``"brave"`` — Brave Search API (requires ``brave_api_key`` config).
        ``"exa"`` — Exa Search API (requires ``exa_api_key`` config).
        ``"searxng"`` — Self-hosted SearXNG (requires
            ``rag_web_search_searxng_base_url`` config).
    """

    def __init__(self, *, config: RAGConfig | None = None) -> None:
        self._config = config or get_settings()
        self._provider: (
            BraveWebSearchProvider
            | ExaWebSearchProvider
            | SafeSearXNGWebSearchProvider
            | DisabledWebSearchProvider
            | None
        ) = None

    async def search(self, query: str, *, tenant_id: str, top_k: int = 3) -> list[WebSearchResult]:
        """Execute a web search through the resolved provider.

        Args:
            query: The search query string.
            tenant_id: Tenant identifier for isolation.
            top_k: Maximum number of results to return.

        Returns:
            List of validated WebSearchResult objects.
        """
        provider = self._resolve_provider()
        return await provider.search(query, tenant_id=tenant_id, top_k=top_k)

    async def close(self) -> None:
        """Close the underlying provider and release resources."""
        if self._provider is not None:
            await self._provider.close()
            self._provider = None

    @property
    def provider_name(self) -> str:
        """Return the name of the currently resolved provider."""
        provider = self._resolve_provider()
        return provider.capabilities.provider_name

    def _resolve_provider(
        self,
    ) -> (
        BraveWebSearchProvider
        | ExaWebSearchProvider
        | SafeSearXNGWebSearchProvider
        | DisabledWebSearchProvider
    ):
        """Lazy-resolve the web search provider with fallback logic.

        Returns:
            The selected provider instance, falling back to
            DisabledWebSearchProvider when no usable provider is available.
        """
        if self._provider is not None:
            return self._provider

        policy = build_web_search_policy(
            allowed_hosts=_csv_split(self._config.rag_web_search_allowed_hosts),
            blocked_hosts=_csv_split(self._config.rag_web_search_blocked_hosts),
            allow_http=self._config.rag_web_search_allow_http,
        )

        if not self._config.rag_web_search_enabled:
            self._provider = DisabledWebSearchProvider()
            logger.info("web_search provider_selected=disabled reason=rag_web_search_enabled_false")
            return self._provider

        provider_choice = self._config.rag_web_search_provider.strip().lower()

        if provider_choice == "auto":
            self._provider = self._auto_select(policy)
        elif provider_choice == "brave":
            self._provider = self._try_init_brave(policy) or DisabledWebSearchProvider()
        elif provider_choice == "exa":
            self._provider = self._try_init_exa(policy) or DisabledWebSearchProvider()
        elif provider_choice == "searxng":
            self._provider = self._try_init_searxng(policy) or DisabledWebSearchProvider()
        else:
            logger.warning(
                "web_search unknown_provider=%s falling back to disabled", provider_choice
            )
            self._provider = DisabledWebSearchProvider()

        logger.info(
            "web_search provider_selected=%s",
            self._provider.capabilities.provider_name,
        )
        return self._provider

    def _auto_select(
        self, policy: WebSearchURLPolicy
    ) -> (
        BraveWebSearchProvider
        | ExaWebSearchProvider
        | SafeSearXNGWebSearchProvider
        | DisabledWebSearchProvider
    ):
        """Auto-select provider: brave → exa → searxng based on available credentials."""
        for init_fn, key_attr, key_label in [
            (self._try_init_brave, "brave_api_key", "brave"),
            (self._try_init_exa, "exa_api_key", "exa"),
            (self._try_init_searxng, "rag_web_search_searxng_base_url", "searxng"),
        ]:
            if getattr(self._config, key_attr):
                provider = init_fn(policy)
                if provider is not None:
                    return provider
                logger.info("web_search auto_skip provider=%s reason=init_failed", key_label)
        logger.info("web_search auto_select no_configured_provider; using disabled")
        return DisabledWebSearchProvider()

    def _try_init_brave(self, policy: WebSearchURLPolicy) -> BraveWebSearchProvider | None:
        """Attempt to initialise Brave provider. Returns None on failure."""
        try:
            return BraveWebSearchProvider(
                api_key=self._config.brave_api_key,
                timeout_seconds=self._config.rag_web_search_timeout,
                result_cap=self._config.rag_web_search_result_cap,
                policy=policy,
            )
        except Exception as exc:
            logger.warning("web_search brave_init_failed error=%s", exc)
            return None

    def _try_init_exa(self, policy: WebSearchURLPolicy) -> ExaWebSearchProvider | None:
        """Attempt to initialise Exa provider. Returns None on failure."""
        try:
            return ExaWebSearchProvider(
                api_key=self._config.exa_api_key,
                timeout_seconds=self._config.rag_web_search_timeout,
                result_cap=self._config.rag_web_search_result_cap,
                policy=policy,
            )
        except Exception as exc:
            logger.warning("web_search exa_init_failed error=%s", exc)
            return None

    def _try_init_searxng(self, policy: WebSearchURLPolicy) -> SafeSearXNGWebSearchProvider | None:
        """Attempt to initialise SearXNG provider. Returns None on failure."""
        try:
            return SafeSearXNGWebSearchProvider(
                base_url=self._config.rag_web_search_searxng_base_url,
                timeout_seconds=self._config.rag_web_search_timeout,
                result_cap=self._config.rag_web_search_result_cap,
                policy=policy,
            )
        except Exception as exc:
            logger.warning("web_search searxng_init_failed error=%s", exc)
            return None


def _csv_split(value: str) -> list[str]:
    """Split a comma-separated config value into a cleaned list of strings."""
    return [item.strip() for item in value.split(",") if item.strip()]


__all__ = [
    "BraveWebSearchProvider",
    "DisabledWebSearchProvider",
    "ExaWebSearchProvider",
    "FakeWebSearchProvider",
    "SafeSearXNGWebSearchProvider",
    "WebSearchAudit",
    "WebSearchConfigurationError",
    "WebSearchProviderError",
    "WebSearchRateLimitError",
    "WebSearchSecurityError",
    "WebSearchURLPolicy",
    "WebSearcher",
    "build_web_search_policy",
    "query_hash",
]

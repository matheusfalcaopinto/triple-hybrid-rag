from __future__ import annotations

import socket
from typing import Any

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.providers import (
    FACTORY_WEB_SEARCH,
    ProviderConfigurationError,
    create_provider,
)
from triple_hybrid_rag.web_search import (
    SafeSearXNGWebSearchProvider,
    WebSearchSecurityError,
    WebSearchURLPolicy,
)


class NetworkCallBlockedError(RuntimeError):
    """Raised if a disabled/default web-search path attempts a socket call."""


def _install_no_network_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    def blocked_create_connection(
        address: object, *args: object, **kwargs: object
    ) -> socket.socket:
        raise NetworkCallBlockedError(f"network call blocked: {address!r}")

    def blocked_connect(_socket: socket.socket, address: object) -> None:
        raise NetworkCallBlockedError(f"network call blocked: {address!r}")

    monkeypatch.setattr(socket, "create_connection", blocked_create_connection)
    monkeypatch.setattr(socket.socket, "connect", blocked_connect)


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:8080",
        "http://127.0.0.1:8888",
        "http://10.0.0.5:8888",
        "http://172.16.1.2:8888",
        "http://192.168.1.10:8888",
        "http://169.254.169.254/latest/meta-data",
        "http://[::1]:8888",
        "http://[fe80::1]:8888",
        "http://metadata.google.internal/computeMetadata/v1",
    ],
)
def test_private_metadata_loopback_urls_blocked(url: str) -> None:
    policy = WebSearchURLPolicy(allow_http=True)

    with pytest.raises(WebSearchSecurityError):
        SafeSearXNGWebSearchProvider(base_url=url, policy=policy)


def test_allowlist_and_blocklist_validate_base_and_result_urls() -> None:
    allow_policy = WebSearchURLPolicy(allowed_hosts=("search.example", "docs.example"))
    block_policy = WebSearchURLPolicy(blocked_hosts=("blocked.example",))

    assert (
        allow_policy.validate_base_url("https://search.example/searxng")
        == "https://search.example/searxng"
    )
    assert (
        allow_policy.validate_result_url("https://docs.example/result?q=1")
        == "https://docs.example/result?q=1"
    )
    with pytest.raises(WebSearchSecurityError):
        allow_policy.validate_result_url("https://other.example/result")
    with pytest.raises(WebSearchSecurityError):
        block_policy.validate_base_url("https://blocked.example/search")


def test_result_url_ssrf_targets_are_rejected() -> None:
    policy = WebSearchURLPolicy(allow_http=True)

    with pytest.raises(WebSearchSecurityError):
        policy.validate_result_url("http://169.254.169.254/latest/meta-data")


@pytest.mark.asyncio
async def test_web_search_disabled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_no_network_guard(monkeypatch)
    monkeypatch.setenv("NO_NETWORK", "1")

    provider: Any = create_provider(FACTORY_WEB_SEARCH, config=RAGConfig())
    results = await provider.search(
        "query that must not leave process", tenant_id="tenant-a", top_k=5
    )

    assert provider.capabilities.provider_name == "disabled"
    assert provider.capabilities.requires_network is False
    assert results == []
    assert "query that must not leave process" not in str(provider.last_audit)


def test_no_network_blocks_real_web_search_before_adapter_activation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_no_network_guard(monkeypatch)
    monkeypatch.setenv("NO_NETWORK", "1")
    config = RAGConfig(
        rag_web_search_enabled=True,
        rag_web_search_provider="searxng",
        rag_web_search_searxng_base_url="https://search.example",
    )

    with pytest.raises(ProviderConfigurationError) as exc_info:
        create_provider(FACTORY_WEB_SEARCH, config=config)

    assert "NO_NETWORK" in str(exc_info.value)


def test_network_providers_require_explicit_enablement() -> None:
    config = RAGConfig(
        rag_web_search_enabled=False,
        rag_web_search_provider="searxng",
        rag_web_search_searxng_base_url="https://search.example",
    )

    with pytest.raises(ProviderConfigurationError) as exc_info:
        create_provider(FACTORY_WEB_SEARCH, config=config, no_network=False)

    assert "disabled by default" in str(exc_info.value)

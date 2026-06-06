"""Tests for WebSearcher: provider selection, fallback, SSRF validation."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.web_search import (
    BraveWebSearchProvider,
    DisabledWebSearchProvider,
    ExaWebSearchProvider,
    SafeSearXNGWebSearchProvider,
    WebSearcher,
    WebSearchSecurityError,
)


class TestWebSearcherProviderSelection:
    """Provider selection based on config.rag_web_search_provider."""

    def test_selects_brave_when_configured(self) -> None:
        config = RAGConfig(
            rag_web_search_enabled=True,
            rag_web_search_provider="brave",
            brave_api_key="test-brave-key",
        )
        searcher = WebSearcher(config=config)
        provider = searcher._resolve_provider()
        assert isinstance(provider, BraveWebSearchProvider)
        assert provider.capabilities.provider_name == "brave"

    def test_selects_exa_when_configured(self) -> None:
        config = RAGConfig(
            rag_web_search_enabled=True,
            rag_web_search_provider="exa",
            exa_api_key="test-exa-key",
        )
        searcher = WebSearcher(config=config)
        provider = searcher._resolve_provider()
        assert isinstance(provider, ExaWebSearchProvider)
        assert provider.capabilities.provider_name == "exa"

    def test_selects_searxng_when_configured(self) -> None:
        config = RAGConfig(
            rag_web_search_enabled=True,
            rag_web_search_provider="searxng",
            rag_web_search_searxng_base_url="https://search.example.com",
        )
        searcher = WebSearcher(config=config)
        provider = searcher._resolve_provider()
        assert isinstance(provider, SafeSearXNGWebSearchProvider)
        assert provider.capabilities.provider_name == "searxng"

    def test_disabled_when_web_search_not_enabled(self) -> None:
        config = RAGConfig(
            rag_web_search_enabled=False,
            rag_web_search_provider="brave",
            brave_api_key="test-key",
        )
        searcher = WebSearcher(config=config)
        provider = searcher._resolve_provider()
        assert isinstance(provider, DisabledWebSearchProvider)
        assert provider.capabilities.provider_name == "disabled"

    def test_unknown_provider_falls_back_to_disabled(self) -> None:
        config = RAGConfig(
            rag_web_search_enabled=True,
            rag_web_search_provider="nonexistent",
        )
        searcher = WebSearcher(config=config)
        provider = searcher._resolve_provider()
        assert isinstance(provider, DisabledWebSearchProvider)

    def test_brave_falls_back_when_no_api_key(self) -> None:
        config = RAGConfig(
            rag_web_search_enabled=True,
            rag_web_search_provider="brave",
            brave_api_key="",
        )
        searcher = WebSearcher(config=config)
        provider = searcher._resolve_provider()
        assert isinstance(provider, DisabledWebSearchProvider)

    def test_searxng_falls_back_when_no_base_url(self) -> None:
        config = RAGConfig(
            rag_web_search_enabled=True,
            rag_web_search_provider="searxng",
            rag_web_search_searxng_base_url="",
        )
        searcher = WebSearcher(config=config)
        provider = searcher._resolve_provider()
        assert isinstance(provider, DisabledWebSearchProvider)

    def test_provider_is_cached_after_first_resolve(self) -> None:
        config = RAGConfig(
            rag_web_search_enabled=True,
            rag_web_search_provider="brave",
            brave_api_key="test-brave-key",
        )
        searcher = WebSearcher(config=config)
        first = searcher._resolve_provider()
        second = searcher._resolve_provider()
        assert first is second


class TestWebSearcherAutoMode:
    """Auto mode provider selection based on available credentials."""

    def test_auto_selects_brave_when_key_available(self) -> None:
        config = RAGConfig(
            rag_web_search_enabled=True,
            rag_web_search_provider="auto",
            brave_api_key="test-brave-key",
        )
        searcher = WebSearcher(config=config)
        provider = searcher._resolve_provider()
        assert isinstance(provider, BraveWebSearchProvider)

    def test_auto_falls_to_exa_when_brave_unavailable(self) -> None:
        config = RAGConfig(
            rag_web_search_enabled=True,
            rag_web_search_provider="auto",
            brave_api_key="",
            exa_api_key="test-exa-key",
        )
        searcher = WebSearcher(config=config)
        provider = searcher._resolve_provider()
        assert isinstance(provider, ExaWebSearchProvider)

    def test_auto_falls_to_searxng_when_brave_exa_unavailable(self) -> None:
        config = RAGConfig(
            rag_web_search_enabled=True,
            rag_web_search_provider="auto",
            brave_api_key="",
            exa_api_key="",
            rag_web_search_searxng_base_url="https://search.example.com",
        )
        searcher = WebSearcher(config=config)
        provider = searcher._resolve_provider()
        assert isinstance(provider, SafeSearXNGWebSearchProvider)

    def test_auto_falls_to_disabled_when_no_providers_available(self) -> None:
        config = RAGConfig(
            rag_web_search_enabled=True,
            rag_web_search_provider="auto",
            brave_api_key="",
            exa_api_key="",
            rag_web_search_searxng_base_url="",
        )
        searcher = WebSearcher(config=config)
        provider = searcher._resolve_provider()
        assert isinstance(provider, DisabledWebSearchProvider)

    def test_auto_brave_skipped_when_policy_blocks_the_api_host(self) -> None:
        """When allowed_hosts blocks Brave's API host, auto falls to exa."""
        config = RAGConfig(
            rag_web_search_enabled=True,
            rag_web_search_provider="auto",
            brave_api_key="brave-key",
            exa_api_key="test-exa-key",
            rag_web_search_allowed_hosts="api.exa.ai",
        )
        searcher = WebSearcher(config=config)
        provider = searcher._resolve_provider()
        assert isinstance(provider, ExaWebSearchProvider)


class TestWebSearcherSSRFValidation:
    """SSRF validation is active for all WebSearcher providers."""

    def test_policy_blocks_localhost_searxng_base_url(self) -> None:
        config = RAGConfig(
            rag_web_search_enabled=True,
            rag_web_search_provider="searxng",
            rag_web_search_searxng_base_url="https://localhost:8080",
        )
        searcher = WebSearcher(config=config)
        provider = searcher._resolve_provider()
        assert isinstance(provider, DisabledWebSearchProvider)

    def test_policy_blocks_metadata_endpoint_searxng_base_url(self) -> None:
        config = RAGConfig(
            rag_web_search_enabled=True,
            rag_web_search_provider="searxng",
            rag_web_search_searxng_base_url="https://169.254.169.254/",
        )
        searcher = WebSearcher(config=config)
        provider = searcher._resolve_provider()
        assert isinstance(provider, DisabledWebSearchProvider)

    def test_policy_blocks_private_ip_searxng_base_url(self) -> None:
        config = RAGConfig(
            rag_web_search_enabled=True,
            rag_web_search_provider="searxng",
            rag_web_search_searxng_base_url="https://10.0.0.1/",
        )
        searcher = WebSearcher(config=config)
        provider = searcher._resolve_provider()
        assert isinstance(provider, DisabledWebSearchProvider)

    def test_policy_allows_safe_https_url(self) -> None:
        config = RAGConfig(
            rag_web_search_enabled=True,
            rag_web_search_provider="searxng",
            rag_web_search_searxng_base_url="https://search.example.com",
        )
        searcher = WebSearcher(config=config)
        provider = searcher._resolve_provider()
        assert isinstance(provider, SafeSearXNGWebSearchProvider)
        assert provider.base_url == "https://search.example.com"

    def test_brave_policy_validates_result_urls(self) -> None:
        config = RAGConfig(
            rag_web_search_enabled=True,
            rag_web_search_provider="brave",
            brave_api_key="test-brave-key",
        )
        searcher = WebSearcher(config=config)
        provider = searcher._resolve_provider()
        assert isinstance(provider, BraveWebSearchProvider)
        with pytest.raises(WebSearchSecurityError):
            provider.policy.validate_result_url("http://localhost:8080/result")

    def test_brave_policy_blocks_metadata_result_urls(self) -> None:
        config = RAGConfig(
            rag_web_search_enabled=True,
            rag_web_search_provider="brave",
            brave_api_key="test-brave-key",
        )
        searcher = WebSearcher(config=config)
        provider = searcher._resolve_provider()
        with pytest.raises(WebSearchSecurityError):
            provider.policy.validate_result_url("http://169.254.169.254/latest/meta-data/")

    def test_exa_policy_validates_result_urls(self) -> None:
        config = RAGConfig(
            rag_web_search_enabled=True,
            rag_web_search_provider="exa",
            exa_api_key="test-exa-key",
        )
        searcher = WebSearcher(config=config)
        provider = searcher._resolve_provider()
        assert isinstance(provider, ExaWebSearchProvider)
        with pytest.raises(WebSearchSecurityError):
            provider.policy.validate_result_url("http://localhost/resource")

    def test_searxng_policy_validates_result_urls(self) -> None:
        config = RAGConfig(
            rag_web_search_enabled=True,
            rag_web_search_provider="searxng",
            rag_web_search_searxng_base_url="https://search.example.com",
        )
        searcher = WebSearcher(config=config)
        provider = searcher._resolve_provider()
        assert isinstance(provider, SafeSearXNGWebSearchProvider)
        with pytest.raises(WebSearchSecurityError):
            provider.policy.validate_result_url("http://10.0.0.1/admin")

    def test_config_derives_policy_from_settings(self) -> None:
        """SSRF policy is derived from config fields."""
        config = RAGConfig(
            rag_web_search_enabled=True,
            rag_web_search_provider="brave",
            brave_api_key="test-brave-key",
            rag_web_search_allowed_hosts="api.search.brave.com,trusted.org",
            rag_web_search_blocked_hosts="evil.com",
            rag_web_search_allow_http=False,
        )
        searcher = WebSearcher(config=config)
        provider = searcher._resolve_provider()
        assert provider.policy.allowed_hosts == ("api.search.brave.com", "trusted.org")
        assert provider.policy.blocked_hosts == ("evil.com",)
        assert provider.policy.allow_http is False


class TestWebSearcherSearch:
    """Search and close delegation."""

    @pytest.mark.asyncio
    async def test_search_delegates_to_provider(self) -> None:
        config = RAGConfig(
            rag_web_search_enabled=True,
            rag_web_search_provider="brave",
            brave_api_key="test-brave-key",
        )
        searcher = WebSearcher(config=config)
        provider = searcher._resolve_provider()
        mock_result = MagicMock()
        provider.search = AsyncMock(return_value=[mock_result])

        results = await searcher.search("test query", tenant_id="t1", top_k=5)

        provider.search.assert_awaited_once_with("test query", tenant_id="t1", top_k=5)
        assert results == [mock_result]

    @pytest.mark.asyncio
    async def test_search_works_with_disabled_provider(self) -> None:
        config = RAGConfig(rag_web_search_enabled=False)
        searcher = WebSearcher(config=config)
        results = await searcher.search("query", tenant_id="t1")
        assert results == []

    @pytest.mark.asyncio
    async def test_close_delegates_to_provider_and_clears(self) -> None:
        config = RAGConfig(
            rag_web_search_enabled=True,
            rag_web_search_provider="brave",
            brave_api_key="test-brave-key",
        )
        searcher = WebSearcher(config=config)
        provider = searcher._resolve_provider()
        provider.close = AsyncMock()

        await searcher.close()

        provider.close.assert_awaited_once()
        assert searcher._provider is None

    @pytest.mark.asyncio
    async def test_close_safe_when_no_provider(self) -> None:
        config = RAGConfig(rag_web_search_enabled=False)
        searcher = WebSearcher(config=config)
        await searcher.close()


class TestWebSearcherConfigIntegration:
    """Configuration-driven behavior integration tests."""

    def test_provider_name_returns_capability_name(self) -> None:
        config = RAGConfig(
            rag_web_search_enabled=True,
            rag_web_search_provider="brave",
            brave_api_key="test-brave-key",
        )
        searcher = WebSearcher(config=config)
        assert searcher.provider_name == "brave"

    def test_provider_name_disabled(self) -> None:
        config = RAGConfig(rag_web_search_enabled=False)
        searcher = WebSearcher(config=config)
        assert searcher.provider_name == "disabled"

    def test_config_timeout_propagates_to_provider(self) -> None:
        config = RAGConfig(
            rag_web_search_enabled=True,
            rag_web_search_provider="brave",
            brave_api_key="test-brave-key",
            rag_web_search_timeout=1.5,
        )
        searcher = WebSearcher(config=config)
        provider = searcher._resolve_provider()
        assert provider.timeout_seconds == pytest.approx(1.5)

    def test_config_result_cap_propagates_to_provider(self) -> None:
        config = RAGConfig(
            rag_web_search_enabled=True,
            rag_web_search_provider="brave",
            brave_api_key="test-brave-key",
            rag_web_search_result_cap=7,
        )
        searcher = WebSearcher(config=config)
        provider = searcher._resolve_provider()
        assert provider.result_cap <= 7

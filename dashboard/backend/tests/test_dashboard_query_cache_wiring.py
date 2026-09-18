"""Cache lifetime at the public dashboard retrieval factory."""

from __future__ import annotations

from typing import Any

import pytest

from dashboard.backend.tests.test_api_contracts import _load_dashboard_main


def _capture_factory(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, list[dict[str, Any]]]:
    main = _load_dashboard_main()
    created: list[dict[str, Any]] = []

    class Service:
        def __init__(self, **kwargs: Any) -> None:
            created.append(kwargs)

    monkeypatch.setattr(main.retrieval_service, "CanonicalRetrievalService", Service)
    return main, created


def test_dashboard_reuses_cache_across_service_instances(monkeypatch: pytest.MonkeyPatch) -> None:
    main, created = _capture_factory(monkeypatch)
    config = main.RAGConfig(_env_file=None, rag_config_toml_path="", rag_query_cache_ttl_seconds=37)
    main.create_retrieval_service(config=config)
    main.create_retrieval_service(config=config)
    assert len(created) == 2
    assert isinstance(created[0]["cache"], main.QueryCache)
    assert created[0]["cache"] is created[1]["cache"]
    assert created[0]["cache"].config.default_ttl_seconds == 37


def test_dashboard_can_disable_cache_after_it_was_used(monkeypatch: pytest.MonkeyPatch) -> None:
    main, created = _capture_factory(monkeypatch)
    config = main.RAGConfig(_env_file=None, rag_config_toml_path="")
    main.create_retrieval_service(config=config)
    main.create_retrieval_service(
        config=config.model_copy(update={"rag_query_cache_enabled": False})
    )
    assert "cache" in created[0]
    assert "cache" not in created[1]


@pytest.mark.parametrize("explicit", [None, object()])
def test_dashboard_preserves_explicit_cache(
    monkeypatch: pytest.MonkeyPatch, explicit: object
) -> None:
    main, created = _capture_factory(monkeypatch)
    config = main.RAGConfig(_env_file=None, rag_config_toml_path="")
    main.create_retrieval_service(config=config, cache=explicit)
    assert created == [{"config": config, "cache": explicit}]
    assert main._dashboard_query_cache is None

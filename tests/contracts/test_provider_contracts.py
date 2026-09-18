from __future__ import annotations

import importlib.util
import sys
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType

from triple_hybrid_rag.config import RAGConfig


def _load_providers_module() -> ModuleType:
    module_path = Path(__file__).parents[2] / "src" / "triple_hybrid_rag" / "providers.py"
    spec = importlib.util.spec_from_file_location("test_provider_contract_module", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_providers = _load_providers_module()
ProviderCategory = _providers.ProviderCategory
ProviderRegistry = _providers.ProviderRegistry
ProviderRegistryEntry = _providers.ProviderRegistryEntry
detect_available_providers = _providers.detect_available_providers
get_provider_report = _providers.get_provider_report


def test_raw_config_defaults_match_the_local_provider_baseline() -> None:
    fields = RAGConfig.model_fields

    assert fields["rag_embed_provider"].default == "local_vrag"
    assert fields["rag_rerank_provider"].default == "local_vrag"
    assert fields["rag_graph_backend"].default == "sql_fallback"
    assert fields["rag_graph_store_provider"].default == "postgres"


class ReadyFakeProvider:
    def validate(self) -> list[str]:
        return []

    def is_ready(self) -> bool:
        return True

    def health_check(self) -> Mapping[str, object]:
        return {"status": "ok"}

    def capabilities(self) -> Mapping[str, object]:
        return {"features": ["fake"]}


class InvalidFakeProvider:
    def validate(self) -> list[str]:
        return ["missing endpoint"]

    def is_ready(self) -> bool:
        return False

    def health_check(self) -> Mapping[str, object]:
        return {"status": "error"}

    def capabilities(self) -> Mapping[str, object]:
        return {}


def _config_without_external_keys(**overrides: object) -> RAGConfig:
    defaults: dict[str, object] = {
        "jina_api_key": "",
        "openai_api_key": "",
        "qdrant_url": "",
        "neo4j_uri": "",
        "neo4j_username": "",
        "neo4j_password": "",
        "rag_embed_provider": "local_vrag",
        "rag_rerank_provider": "local_vrag",
        "rag_llm_provider": "local_vrag",
        "rag_ocr_provider": "local_vrag",
        "rag_vector_store_provider": "postgres",
        "rag_graph_store_provider": "postgres",
        "rag_parser_provider": "document_loader",
    }
    defaults.update(overrides)
    return RAGConfig(**defaults)


def test_provider_category_values_are_stable() -> None:
    assert [category.value for category in ProviderCategory] == [
        "required",
        "optional_local",
        "optional_external",
        "scaffold_only",
    ]


def test_provider_registry_validates_contract_like_providers() -> None:
    registry = ProviderRegistry()

    assert registry.validate_contract(ReadyFakeProvider()) == []
    assert registry.validate_contract(InvalidFakeProvider()) == ["missing endpoint"]


def test_detect_available_providers_covers_all_categories_without_external_keys() -> None:
    providers = detect_available_providers(config=_config_without_external_keys())
    categories = {report["category"] for report in providers.values()}

    assert categories == {"required", "optional_local", "optional_external", "scaffold_only"}
    assert providers["embedding.jina"]["status"] == "not_configured"
    assert providers["reranker.jina"]["status"] == "not_configured"
    assert providers["llm.openai"]["status"] == "not_configured"
    assert providers["graph_store.neo4j"]["status"] == "scaffold_only"
    assert providers["vector_store.qdrant"]["status"] == "scaffold_only"


def test_optional_dependency_absence_is_reported_without_importing_adapter(
    monkeypatch,
) -> None:
    imported_before = set(sys.modules)
    registry = ProviderRegistry(
        [
            ProviderRegistryEntry(
                provider_id="lexical_store.bm25_missing",
                provider_kind="lexical_store",
                provider_name="bm25",
                category=ProviderCategory.OPTIONAL_LOCAL,
                capabilities=("lexical_search",),
                config_field="rag_lexical_store_provider",
                package_specs=("rank_bm25",),
            )
        ]
    )

    def missing_spec(package_name: str) -> object | None:
        if package_name == "rank_bm25":
            return None
        return importlib.util.find_spec(package_name)

    monkeypatch.setattr(_providers.importlib.util, "find_spec", missing_spec)

    providers = detect_available_providers(
        config=_config_without_external_keys(rag_lexical_store_provider="bm25"),
        registry=registry,
    )

    assert providers["lexical_store.bm25_missing"]["status"] == "missing_dependency"
    assert "triple_hybrid_rag.retrieval.stores" not in set(sys.modules) - imported_before


def test_get_provider_report_shape_is_json_ready_and_deterministic() -> None:
    report = get_provider_report(config=_config_without_external_keys())

    assert report["schema_version"] == 1
    assert report["network_checked"] is False
    assert list(report["providers"]) == sorted(report["providers"])
    assert report["summary"]["total"] == len(report["providers"])
    assert report["providers"]["parser.document_loader"] == {
        "provider_id": "parser.document_loader",
        "provider_kind": "parser",
        "provider_name": "document_loader",
        "category": "required",
        "status": "ready",
        "configured": True,
        "configured_value": "document_loader",
        "capabilities": ["document_parse"],
        "package_checks": {},
        "env_checks": {},
        "notes": "Built-in document loader parser baseline.",
    }

from __future__ import annotations

from typing import Any

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.config_runtime import (
    RuntimeConfigOverrideError,
    effective_tenant_runtime_config,
)


class _Tx:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class _Acquire:
    def __init__(self, connection: _Connection) -> None:
        self.connection = connection

    async def __aenter__(self) -> _Connection:
        return self.connection

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class _Connection:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows
        self.fetch_calls: list[tuple[str, tuple[Any, ...]]] = []
        self.execute_calls: list[tuple[str, tuple[Any, ...]]] = []

    def transaction(self) -> _Tx:
        return _Tx()

    async def execute(self, query: str, *args: Any) -> str:
        self.execute_calls.append((query, args))
        return "SELECT 1"

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        self.fetch_calls.append((query, args))
        return list(self.rows)


class _Pool:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.connection = _Connection(rows)

    def acquire(self) -> _Acquire:
        return _Acquire(self.connection)


@pytest.mark.asyncio
async def test_effective_runtime_config_preserves_override_fields_set_for_default_value() -> None:
    base = RAGConfig(_env_file=None, rag_config_toml_path="")
    base.__pydantic_fields_set__.clear()
    pool = _Pool(
        [
            {
                "tenant_id": "tenant-a",
                "config_key": "rag_ocr_backend",
                "value_json": '"local_vrag"',
                "metadata": {},
            }
        ]
    )

    effective = await effective_tenant_runtime_config(pool, tenant_id="tenant-a", base_config=base)

    assert effective.rag_ocr_backend == "local_vrag"
    assert effective.model_fields_set == {"rag_ocr_backend"}
    assert pool.connection.fetch_calls


@pytest.mark.asyncio
async def test_effective_runtime_config_preserves_base_and_override_fields_set() -> None:
    base = RAGConfig(_env_file=None, rag_config_toml_path="", rag_ocr_mode="deepseek")
    assert "rag_ocr_mode" in base.model_fields_set
    pool = _Pool(
        [
            {
                "tenant_id": "tenant-a",
                "config_key": "rag_ocr_backend",
                "value_json": '"lighton"',
                "metadata": {},
            }
        ]
    )

    effective = await effective_tenant_runtime_config(pool, tenant_id="tenant-a", base_config=base)

    assert effective.rag_ocr_mode == "deepseek"
    assert effective.rag_ocr_backend == "lighton"
    assert "rag_ocr_mode" in effective.model_fields_set
    assert "rag_ocr_backend" in effective.model_fields_set
    assert len(effective.model_fields_set) < len(RAGConfig.model_fields) / 2


@pytest.mark.asyncio
async def test_effective_runtime_config_still_rejects_invalid_override() -> None:
    base = RAGConfig(_env_file=None, rag_config_toml_path="")
    pool = _Pool(
        [
            {
                "tenant_id": "tenant-a",
                "config_key": "rag_ocr_backend",
                "value_json": '"not-a-backend"',
                "metadata": {},
            }
        ]
    )

    with pytest.raises(RuntimeConfigOverrideError, match="invalid_runtime_config_overrides"):
        await effective_tenant_runtime_config(pool, tenant_id="tenant-a", base_config=base)


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"rag_image_ingestion_mode": "ocr"}, "qwen"),
        ({"rag_image_ingestion_mode": "auto"}, "auto"),
        ({"rag_image_ingestion_mode": "ocr", "rag_ocr_mode": "off"}, "off"),
        ({"rag_ocr_mode": "off", "rag_image_ingestion_mode": "ocr"}, "off"),
    ],
)
@pytest.mark.asyncio
async def test_persisted_deprecated_image_mode_resolves_to_canonical_override(
    overrides: dict[str, str], expected: str
) -> None:
    import json

    from triple_hybrid_rag.config_runtime import load_tenant_runtime_config_overrides

    base = RAGConfig(_env_file=None, rag_config_toml_path="", rag_ocr_mode="deepseek")
    pool = _Pool(
        [
            {
                "tenant_id": "tenant-a",
                "config_key": key,
                "value_json": json.dumps(value),
                "metadata": {},
            }
            for key, value in overrides.items()
        ]
    )
    loaded = await load_tenant_runtime_config_overrides(
        pool, tenant_id="tenant-a", base_config=base
    )
    effective = await effective_tenant_runtime_config(pool, tenant_id="tenant-a", base_config=base)
    assert loaded == {"rag_ocr_mode": expected}
    assert effective.rag_ocr_mode == expected
    assert "rag_ocr_mode" in effective.model_fields_set


@pytest.mark.parametrize(
    "values",
    [
        {"rag_image_ingestion_mode": "ocr", "rag_ocr_mode": "off"},
        {"rag_ocr_mode": "off", "rag_image_ingestion_mode": "ocr"},
    ],
)
def test_explicit_ocr_mode_wins_over_deprecated_constructor_alias(values: dict[str, str]) -> None:
    config = RAGConfig(_env_file=None, rag_config_toml_path="", **values)
    assert config.rag_ocr_mode == "off"

"""Secret-free accepted-job configuration snapshots for deterministic resumption."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from triple_hybrid_rag.config import RAGConfig, _is_secret_like_config_key


def _safe_values(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _safe_values(item)
            for key, item in value.items()
            if not _is_secret_like_config_key(key)
            and key.lower()
            not in {
                "database_url",
                "auth_database_url",
                "rag_config_toml_path",
                "api_key",
                "authorization",
                "secret_ciphertext",
                "password",
                "token",
            }
        }
    if isinstance(value, list):
        return [_safe_values(item) for item in value]
    return value


def ingestion_config_snapshot(config: RAGConfig) -> dict[str, Any]:
    values = _safe_values(config.model_dump(mode="json"))
    fingerprint = hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()
    return {"version": 1, "values": values, "fingerprint": fingerprint}


def restore_ingestion_config(base: RAGConfig, snapshot: dict[str, Any]) -> RAGConfig:
    values = snapshot.get("values")
    if (
        snapshot.get("version") != 1
        or not isinstance(values, dict)
        or _safe_values(values) != values
    ):
        raise ValueError("invalid_ingestion_config_snapshot")
    fingerprint = hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()
    if fingerprint != snapshot.get("fingerprint"):
        raise ValueError("ingestion_config_snapshot_checksum_mismatch")
    return RAGConfig.model_validate({**base.model_dump(mode="python"), **values})

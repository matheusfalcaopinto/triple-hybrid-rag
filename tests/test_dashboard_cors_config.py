from __future__ import annotations

from typing import Any, cast

import pytest
from pydantic import ValidationError

from triple_hybrid_rag.config import RAGConfig


@pytest.mark.parametrize(
    "origin",
    [
        "*",
        "null",
        "https://*.example.com",
        "https://example.com/path",
        "https://user:password@example.com",
        "https://example.com?query=1",
        "https://example.com#fragment",
        "https://example.com:wrong",
        "https://bad host",
    ],
)
def test_dashboard_rejects_invalid_credentialed_origins(origin: str) -> None:
    with pytest.raises(ValidationError):
        cast(Any, RAGConfig)(_env_file=None, rag_dashboard_allowed_origins=(origin,))


def test_dashboard_origins_can_be_configured_for_a_local_network() -> None:
    origin = "https://192.168.20.10:5173"
    config = cast(Any, RAGConfig)(_env_file=None, rag_dashboard_allowed_origins=(origin, origin))
    assert config.rag_dashboard_allowed_origins == (origin,)

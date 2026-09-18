"""Pytest marker taxonomy for Triple-Hybrid-RAG tests."""

from __future__ import annotations

import socket
import sys
from pathlib import Path
from typing import Protocol

import pytest


class _OptionRegistrar(Protocol):
    def addoption(self, *_args: str, **_kwargs: object) -> None: ...


class _ParserLike(Protocol):
    def getgroup(self, name: str) -> _OptionRegistrar: ...


def _add_marker(item: pytest.Item, marker_name: str) -> None:
    item.add_marker(marker_name)


def _path_parts(item: pytest.Item) -> tuple[str, ...]:
    return Path(str(item.path)).parts


def _register_option(parser: _OptionRegistrar, *args: str, **kwargs: object) -> None:
    try:
        parser.addoption(*args, **kwargs)
    except Exception as exc:  # pragma: no cover - only hit when pytest-recording owns the option
        message = str(exc)
        if "option names already added" not in message and "already added" not in message:
            raise


def pytest_addoption(parser: _ParserLike) -> None:
    """Register compatible VCR options when pytest-recording is unavailable."""

    vcr_group = parser.getgroup("vcr")
    _register_option(
        vcr_group,
        "--record-mode",
        action="store",
        choices=("none", "once", "rewrite"),
        default="none",
        help="VCR record mode used by cassette replay tests.",
    )
    _register_option(
        vcr_group,
        "--block-network",
        action="store_true",
        default=False,
        help="Block live network access for cassette and replay tests.",
    )


def _install_no_network_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    def blocked_create_connection(
        address: object, *_args: object, **_kwargs: object
    ) -> socket.socket:
        raise RuntimeError(f"network call blocked: {address!r}")

    def blocked_connect(_socket: socket.socket, address: object) -> None:
        raise RuntimeError(f"network call blocked: {address!r}")

    def blocked_getaddrinfo(*_args: object, **_kwargs: object) -> list[tuple[object, ...]]:
        raise RuntimeError("network call blocked: DNS resolution attempted")

    def blocked_gethostbyname(hostname: str) -> str:
        raise RuntimeError(f"network call blocked: {hostname!r}")

    def blocked_gethostbyname_ex(hostname: str) -> tuple[str, list[str], list[str]]:
        raise RuntimeError(f"network call blocked: {hostname!r}")

    monkeypatch.setattr(socket, "create_connection", blocked_create_connection)
    monkeypatch.setattr(socket.socket, "connect", blocked_connect)
    monkeypatch.setattr(socket, "getaddrinfo", blocked_getaddrinfo)
    monkeypatch.setattr(socket, "gethostbyname", blocked_gethostbyname)
    monkeypatch.setattr(socket, "gethostbyname_ex", blocked_gethostbyname_ex)


@pytest.fixture(autouse=True)
def _block_network_if_requested(  # pyright: ignore[reportUnusedFunction]
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not request.config.getoption("block_network"):
        return

    _install_no_network_guard(monkeypatch)


@pytest.fixture
def local_tiktoken_encoding(monkeypatch: pytest.MonkeyPatch):
    """Use a local byte-level tiktoken Encoding for offline tokenizer tests.

    This is intentionally not the production cl100k_base vocabulary. Tests opt
    into it when they need deterministic encode/decode behavior without relying
    on a host cache or tiktoken's network-backed BPE download path.
    """

    import tiktoken

    encoding = tiktoken.Encoding(
        name="test_local_bytes",
        pat_str=r"(?s).",
        mergeable_ranks={bytes([index]): index for index in range(256)},
        special_tokens={},
    )

    def get_encoding(_encoding_name: str):
        return encoding

    def encoding_for_model(_model_name: str):
        return encoding

    monkeypatch.setattr(tiktoken, "get_encoding", get_encoding)
    monkeypatch.setattr(tiktoken, "encoding_for_model", encoding_for_model)

    chunker_module = sys.modules.get("triple_hybrid_rag.core.chunker")
    if chunker_module is not None:
        monkeypatch.setattr(chunker_module.tiktoken, "get_encoding", get_encoding)

    return encoding


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Attach stable markers based on file path and test name."""

    for item in items:
        parts = _path_parts(item)
        path_name = Path(str(item.path)).name
        stem = Path(str(item.path)).stem
        test_name = item.name

        if (
            "contracts" in parts or stem.endswith("_contract") or stem.endswith("_contracts")
        ) and item.get_closest_marker("slow") is None:
            _add_marker(item, "contract")
        if "mcp" in parts and path_name == "test_mcp_smoke.py":
            _add_marker(item, "slow")
        if "mcp" in parts and path_name != "test_mcp_smoke.py":
            _add_marker(item, "contract")
        if "integration" in parts:
            _add_marker(item, "integration")
        if "security" in parts or "security" in stem or "safety" in stem:
            _add_marker(item, "security")
        if stem.endswith("_e2e") or "e2e" in stem:
            _add_marker(item, "e2e")
            _add_marker(item, "slow")
        if "jina_e2e" in stem:
            _add_marker(item, "requires_api_key")
        if "live" in stem or "live" in test_name:
            _add_marker(item, "requires_api_key")
        if "vector_stores_live" in stem or "live_provider_harness" in stem:
            _add_marker(item, "requires_docker")

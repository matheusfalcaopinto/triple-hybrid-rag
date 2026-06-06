"""Dashboard backend test support."""

# pyright: reportAny=false, reportExplicitAny=false, reportUnknownLambdaType=false, reportUnusedFunction=false

from __future__ import annotations

import socket
import sys
from types import ModuleType
from typing import Any, Protocol, cast

import pytest


class _OptionRegistrar(Protocol):
    def addoption(self, *_args: str, **_kwargs: object) -> None: ...


class _ParserLike(Protocol):
    def getgroup(self, name: str) -> _OptionRegistrar: ...


def _register_option(parser: _OptionRegistrar, *args: str, **kwargs: object) -> None:
    try:
        parser.addoption(*args, **kwargs)
    except Exception as exc:  # pragma: no cover - only hit when pytest owns the option
        message = str(exc)
        if (
            "option names already added" not in message
            and "already added" not in message
            and "conflicting option string" not in message
        ):
            raise


def pytest_addoption(parser: _ParserLike) -> None:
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


def _install_optional_dependency_stubs() -> None:
    if "tiktoken" not in sys.modules:
        fake_tiktoken = ModuleType("tiktoken")
        fake_tiktoken_any = cast(Any, fake_tiktoken)
        fake_tiktoken_any.encoding_for_model = lambda _model: None
        fake_tiktoken_any.get_encoding = lambda _encoding: None
        sys.modules["tiktoken"] = fake_tiktoken

    if "python_multipart" not in sys.modules:
        fake_python_multipart = ModuleType("python_multipart")
        cast(Any, fake_python_multipart).__version__ = "0.0.13"
        sys.modules["python_multipart"] = fake_python_multipart

    if "python_multipart.multipart" not in sys.modules:
        fake_multipart = ModuleType("python_multipart.multipart")
        cast(Any, fake_multipart).parse_options_header = lambda value: (value, {})
        sys.modules["python_multipart.multipart"] = fake_multipart

    if "openai" not in sys.modules:
        fake_openai = ModuleType("openai")
        cast(Any, fake_openai).AsyncOpenAI = object
        cast(Any, fake_openai).APIStatusError = Exception
        sys.modules["openai"] = fake_openai

    if "tenacity" not in sys.modules:
        fake_tenacity = ModuleType("tenacity")
        fake_tenacity_any = cast(Any, fake_tenacity)
        fake_tenacity_any.AsyncRetrying = object
        fake_tenacity_any.retry = lambda *args, **kwargs: (lambda func: func)
        fake_tenacity_any.retry_if_exception_type = lambda *_args, **_kwargs: None
        fake_tenacity_any.stop_after_attempt = lambda *_args, **_kwargs: None
        fake_tenacity_any.wait_exponential = lambda *_args, **_kwargs: None
        sys.modules["tenacity"] = fake_tenacity


_install_optional_dependency_stubs()


@pytest.fixture(autouse=True)
def _dashboard_optional_dependency_stubs() -> None:
    _install_optional_dependency_stubs()


@pytest.fixture(autouse=True)
def _block_network_if_requested(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if not request.config.getoption("block_network"):
        return

    _install_no_network_guard(monkeypatch)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        parts = item.path.parts
        if "dashboard" not in parts or "backend" not in parts:
            continue

        stem = item.path.stem
        if "contract" in stem:
            item.add_marker("contract")
        else:
            item.add_marker("integration")

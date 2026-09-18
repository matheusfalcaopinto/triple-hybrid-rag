"""Provider endpoint SSRF-safety tests."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest


class _FakeEncoding:
    def encode(self, text: str) -> list[str]:
        return text.split()

    def decode(self, tokens: list[str]) -> str:
        return " ".join(tokens)


def _install_optional_dependency_stubs() -> None:
    if "tiktoken" not in sys.modules:
        fake_tiktoken = ModuleType("tiktoken")
        fake_tiktoken_any = cast(Any, fake_tiktoken)
        fake_tiktoken_any.encoding_for_model = lambda _model: _FakeEncoding()
        fake_tiktoken_any.get_encoding = lambda _encoding: _FakeEncoding()
        sys.modules["tiktoken"] = fake_tiktoken
    if "python_multipart" not in sys.modules:
        fake_python_multipart = ModuleType("python_multipart")
        cast(Any, fake_python_multipart).__version__ = "0.0.13"
        sys.modules["python_multipart"] = fake_python_multipart


def _load_dashboard_main() -> ModuleType:
    _install_optional_dependency_stubs()
    module_path = Path(__file__).resolve().parents[1] / "dashboard" / "backend" / "main.py"
    spec = importlib.util.spec_from_file_location(
        "dashboard_provider_endpoint_under_test", module_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "url",
    [
        "http://169.254.169.254/latest/meta-data",
        "https://localhost:9443/v1",
        "https://127.0.0.1:9443/v1",
        "https://10.0.0.12/v1",
        "https://172.16.0.1/v1",
        "https://192.168.1.10/v1",
        "https://0.0.0.0/v1",
        "https://224.0.0.1/v1",
        "https://metadata.google.internal/computeMetadata/v1",
    ],
)
def test_provider_endpoint_blocks_unsafe_addresses(url: str) -> None:
    main = _load_dashboard_main()

    with pytest.raises(ValueError):
        main.validate_provider_endpoint_url(url, allow_http=True)


def test_provider_endpoint_blocks_metadata_address() -> None:
    main = _load_dashboard_main()

    with pytest.raises(ValueError, match="blocked"):
        main.validate_provider_endpoint_url(
            "http://169.254.169.254/latest/meta-data",
            allow_http=True,
        )


def test_provider_endpoint_allows_public_https_without_connecting() -> None:
    main = _load_dashboard_main()

    normalized = main.validate_provider_endpoint_url("https://api.jina.ai/v1/")

    assert normalized == "https://api.jina.ai/v1"


def test_provider_endpoint_rejects_url_credentials() -> None:
    main = _load_dashboard_main()

    with pytest.raises(ValueError, match="credentials"):
        main.validate_provider_endpoint_url("https://user:pass@api.jina.ai/v1/")


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://localhost:9443/v1/", "https://localhost:9443/v1"),
        ("https://127.0.0.1:9443/v1/", "https://127.0.0.1:9443/v1"),
    ],
)
def test_provider_endpoint_allows_loopback_only_when_explicit(url: str, expected: str) -> None:
    main = _load_dashboard_main()

    normalized = main.validate_provider_endpoint_url(url, allow_local_loopback=True)

    assert normalized == expected


def test_provider_endpoint_still_blocks_private_non_loopback_when_local_allowed() -> None:
    main = _load_dashboard_main()

    with pytest.raises(ValueError):
        main.validate_provider_endpoint_url(
            "https://192.168.1.10:9443/v1", allow_local_loopback=True
        )


def test_provider_endpoint_requires_loopback_for_local_provider() -> None:
    main = _load_dashboard_main()

    with pytest.raises(ValueError, match="loopback"):
        main.validate_provider_endpoint_url(
            "https://api.example.test/v1",
            allow_local_loopback=True,
            require_local_loopback=True,
        )


def test_provider_endpoint_blocks_hostname_resolving_to_private_address(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    monkeypatch.setattr(
        main.socket,
        "getaddrinfo",
        lambda *_args, **_kwargs: [(main.socket.AF_INET, 0, 0, "", ("169.254.169.254", 0))],
    )

    with pytest.raises(ValueError, match="blocked address"):
        main.validate_provider_endpoint_url(
            "https://public-looking.example/v1",
            resolve_hostname=True,
        )

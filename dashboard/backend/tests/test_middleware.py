"""Dashboard middleware tests."""

from __future__ import annotations

import importlib.util
import sys
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import Any, cast
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest
from fastapi import Request, Response
from fastapi.testclient import TestClient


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


def _load_dashboard_main() -> ModuleType:
    _install_optional_dependency_stubs()
    module_path = Path(__file__).resolve().parents[1] / "main.py"
    module_name = f"dashboard_backend_middleware_under_test_{uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _register_test_route(main: ModuleType) -> None:
    if any(getattr(route, "path", None) == "/__test__/echo" for route in main.app.routes):
        return

    @main.app.post("/__test__/echo")
    async def _echo(request: Request) -> Response:
        body = await request.body()
        return Response(content=str(len(body)), media_type="text/plain")


def _response_headers(response: Any) -> dict[str, str]:
    return {str(key).lower(): value for key, value in response.headers.items()}


def test_request_id_and_security_headers_are_added_and_preserved() -> None:
    main = _load_dashboard_main()
    _register_test_route(main)
    request_id = str(uuid4())

    with patch.object(main.logger, "info") as info_mock:
        response = TestClient(main.app).get(
            "/api/health",
            headers={
                "X-Request-ID": request_id,
                "X-Tenant-ID": "tenant-a",
                "User-Agent": "dashboard-tests/1.0",
            },
        )

    headers = _response_headers(response)
    assert response.status_code == 200
    assert headers["x-request-id"] == request_id
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["x-frame-options"] == "DENY"
    assert "default-src 'self'" in headers["content-security-policy"]

    assert info_mock.call_count == 1
    log_kwargs = info_mock.call_args.kwargs
    extra = log_kwargs["extra"]
    assert extra["method"] == "GET"
    assert extra["path"] == "/api/health"
    assert extra["status"] == 200
    assert extra["tenant_id"] == "tenant-a"
    assert extra["request_id"] == request_id
    assert extra["user_agent"] == "dashboard-tests/1.0"
    assert UUID(extra["request_id"])
    assert UUID(headers["x-request-id"])
    assert UUID(request_id)
    assert extra["duration_ms"] >= 0
    datetime.fromisoformat(extra["timestamp"])


def test_cors_preflight_receives_request_id_and_security_headers() -> None:
    main = _load_dashboard_main()

    with patch.object(main.logger, "info") as info_mock:
        response = TestClient(main.app).options(
            "/api/health",
            headers={
                "Origin": "https://example.invalid",
                "Access-Control-Request-Method": "GET",
            },
        )

    headers = _response_headers(response)
    assert response.status_code in {200, 204}
    assert headers["x-request-id"]
    UUID(headers["x-request-id"])
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["x-frame-options"] == "DENY"
    assert "default-src 'self'" in headers["content-security-policy"]
    assert "access-control-allow-origin" in headers
    assert info_mock.call_count == 1


def test_request_id_is_generated_and_sensitive_text_is_redacted_from_access_log() -> None:
    main = _load_dashboard_main()
    _register_test_route(main)

    secret_body = "secret document content with api_key=shh"

    with patch.object(main.logger, "info") as info_mock:
        response = TestClient(main.app).post(
            "/__test__/echo",
            content=secret_body.encode("utf-8"),
            headers={
                "X-Request-ID": "not-a-valid-request-id",
                "X-Tenant-ID": "tenant-b",
                "User-Agent": "Bearer dashboard-secret-token",
            },
        )

    headers = _response_headers(response)
    assert response.status_code == 200
    assert response.text == str(len(secret_body))
    generated_request_id = headers["x-request-id"]
    assert UUID(generated_request_id).version == 4

    extra = info_mock.call_args.kwargs["extra"]
    assert extra["request_id"] == generated_request_id
    assert extra["tenant_id"] == "tenant-b"
    assert extra["user_agent"] == "<redacted>"
    assert secret_body not in str(info_mock.call_args)
    assert "dashboard-secret-token" not in str(info_mock.call_args)
    assert response.text == str(len(secret_body))


def test_request_body_over_limit_returns_413(monkeypatch: pytest.MonkeyPatch) -> None:
    main = _load_dashboard_main()
    _register_test_route(main)
    oversized_body = b"a" * 33
    monkeypatch.setattr(main, "MAX_REQUEST_BODY_BYTES", 32)

    with patch.object(main.logger, "info") as info_mock:
        response = TestClient(main.app).post(
            "/__test__/echo",
            content=oversized_body,
            headers={
                "X-Tenant-ID": "tenant-c",
                "User-Agent": "dashboard-tests/1.0",
            },
        )

    headers = _response_headers(response)
    assert response.status_code == 413
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["x-frame-options"] == "DENY"
    assert "default-src 'self'" in headers["content-security-policy"]
    assert UUID(headers["x-request-id"]).version == 4

    extra = info_mock.call_args.kwargs["extra"]
    assert extra["status"] == 413
    assert extra["path"] == "/__test__/echo"
    assert extra["tenant_id"] == "tenant-c"
    assert extra["user_agent"] == "dashboard-tests/1.0"

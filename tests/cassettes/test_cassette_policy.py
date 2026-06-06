from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Protocol, cast


class _CassettePolicyModule(Protocol):
    def build_vcr_config(self, cassette_dir: Path | None = None) -> dict[str, object]: ...

    def before_record_request(self, request: object) -> object: ...

    def before_record_response(
        self, response: dict[str, object]
    ) -> dict[str, object]: ...


def _load_cassette_policy() -> _CassettePolicyModule:
    module_path = Path(__file__).with_name("cassette_policy.py")
    spec = importlib.util.spec_from_file_location("tests_cassette_policy_for_test", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return cast(_CassettePolicyModule, cast(object, module))


def test_vcr_config_points_at_repository_local_cassettes(vcr_config: dict[str, object]) -> None:
    cassette_dir = Path(str(vcr_config["cassette_library_dir"]))
    filter_headers = cast(list[str], vcr_config["filter_headers"])
    filter_query_parameters = cast(list[str], vcr_config["filter_query_parameters"])
    filter_post_data_parameters = cast(list[str], vcr_config["filter_post_data_parameters"])

    assert cassette_dir.name == "cassettes"
    assert cassette_dir.parent.name == "tests"
    assert "authorization" in filter_headers
    assert "api_key" in filter_query_parameters
    assert "password" in filter_post_data_parameters


def test_cassette_policy_redacts_sensitive_request_and_response_payloads() -> None:
    policy = _load_cassette_policy()

    class _Request:
        uri: str
        headers: dict[str, str]
        body: str

        def __init__(self) -> None:
            self.uri = (
                "https://api.example.test/search?api_key=raw-key&query=normal&password=raw-pass"
            )
            self.headers = {
                "Authorization": "Bearer secret-token-123",
                "Cookie": "sessionid=abc123; token=hidden",
                "X-Trace": "safe-value",
            }
            self.body = (
                '{"prompt":"Bearer secret-token-123",'
                '"api_key":"raw-key","nested":{"password":"raw-pass"}}'
            )

    request = _Request()
    _ = policy.before_record_request(request)

    assert "raw-key" not in request.uri
    assert "raw-pass" not in request.uri
    assert "%3Credacted%3E" in request.uri
    assert request.headers["Authorization"] == "Bearer <redacted>"
    assert request.headers["Cookie"] == "<redacted>"
    assert "secret-token-123" not in request.body
    assert "raw-key" not in request.body
    assert "raw-pass" not in request.body

    response: dict[str, object] = {
        "headers": {
            "Set-Cookie": ["sessionid=abc123; HttpOnly"],
            "Authorization": ["Bearer response-token"],
        },
        "body": {
            "string": b'{"token":"response-token","password":"top-secret"}',
        },
    }

    _ = policy.before_record_response(response)

    headers_after = cast(dict[str, object], response["headers"])
    body_after = cast(dict[str, object], response["body"])

    assert headers_after["Set-Cookie"] == ["<redacted>"]
    assert headers_after["Authorization"] == ["Bearer <redacted>"]
    assert b"response-token" not in cast(bytes, body_after["string"])
    assert b"top-secret" not in cast(bytes, body_after["string"])

# ruff: noqa: E402

"""Focused doctor endpoint probe tests."""

from __future__ import annotations

import json
from typing import Any

import pytest

from triple_hybrid_rag import cli
from triple_hybrid_rag.governance import doctor
from triple_hybrid_rag.governance.doctor import DoctorOptions, run_doctor


def test_doctor_default_is_passive_and_network_free(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden_client(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("doctor must not open network clients without --probe")

    monkeypatch.setattr(doctor.httpx, "Client", forbidden_client)

    report = run_doctor(tenant="tenant-a", collection=None, options=DoctorOptions(no_db=True))

    assert report.status == "pass"
    assert report.metadata["probe_enabled"] is False
    assert all(dependency.get("type") != "endpoint_probe" for dependency in report.dependencies)


def test_doctor_probe_adds_endpoint_readiness_dependencies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def successful_probe(url: str) -> dict[str, Any]:
        return {
            "endpoint_url": url,
            "status": "pass",
            "latency_ms": 1.25,
            "diagnostics": {"http_status": 200, "reason": "ok"},
        }

    monkeypatch.setattr(doctor, "probe_chat_endpoint", successful_probe)
    monkeypatch.setattr(doctor, "probe_embed_endpoint", successful_probe)
    monkeypatch.setattr(doctor, "probe_rerank_endpoint", successful_probe)
    monkeypatch.setattr(doctor, "probe_ocr_endpoint", successful_probe)

    report = run_doctor(
        tenant="tenant-a",
        collection="docs",
        options=DoctorOptions(no_db=True, probe=True),
    )

    endpoint_dependencies = [
        dependency
        for dependency in report.dependencies
        if dependency.get("type") == "endpoint_probe"
    ]
    assert report.status == "pass"
    assert report.metadata["probe_enabled"] is True
    assert {dependency["name"] for dependency in endpoint_dependencies} == {
        "chat",
        "embed",
        "rerank",
        "ocr",
    }
    assert all(dependency["probe_status"] == "pass" for dependency in endpoint_dependencies)
    assert all(isinstance(dependency["latency_ms"], float) for dependency in endpoint_dependencies)
    assert all(dependency["provider"] for dependency in endpoint_dependencies)
    assert all(dependency["model"] for dependency in endpoint_dependencies)
    assert endpoint_dependencies[0]["endpoint_url"].startswith("https://")


def test_doctor_probe_cli_json_no_db_is_deterministic(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def successful_probe(url: str) -> dict[str, Any]:
        return {
            "endpoint_url": url,
            "status": "pass",
            "latency_ms": 0.5,
            "diagnostics": {"http_status": 204, "reason": "accepted"},
        }

    monkeypatch.setattr(doctor, "probe_chat_endpoint", successful_probe)
    monkeypatch.setattr(doctor, "probe_embed_endpoint", successful_probe)
    monkeypatch.setattr(doctor, "probe_rerank_endpoint", successful_probe)
    monkeypatch.setattr(doctor, "probe_ocr_endpoint", successful_probe)
    args = cli._build_parser().parse_args(["doctor", "--probe", "--json", "--no-db"])

    with pytest.raises(SystemExit) as exc_info:
        cli._run_governance(args)

    payload = json.loads(capsys.readouterr().out)
    endpoint_dependencies = [
        dependency
        for dependency in payload["dependencies"]
        if dependency.get("type") == "endpoint_probe"
    ]
    assert exc_info.value.code == 0
    assert payload["command"] == "doctor"
    assert payload["metadata"]["probe_enabled"] is True
    assert len(endpoint_dependencies) == 4
    assert all(dependency["probe_status"] == "pass" for dependency in endpoint_dependencies)


def test_probe_helper_posts_minimal_payload_without_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    class FakeResponse:
        status_code = 200

    class FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            calls.append({"init": kwargs})

        def __enter__(self) -> FakeClient:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def post(self, url: str, json: dict[str, Any]) -> FakeResponse:
            calls.append({"url": url, "json": json})
            return FakeResponse()

    monkeypatch.setattr(doctor.httpx, "Client", FakeClient)

    result = doctor.probe_chat_endpoint("https://localhost:9443/v1/chat/completions")

    assert result["status"] == "pass"
    assert calls[0]["init"]["timeout"] == 2.0
    assert calls[1]["url"] == "https://localhost:9443/v1/chat/completions"
    assert calls[1]["json"]["messages"] == [{"role": "user", "content": "ping"}]
    rendered_payload = json.dumps(calls[1]["json"])
    assert "secret" not in rendered_payload.lower()
    assert "api" not in rendered_payload.lower()

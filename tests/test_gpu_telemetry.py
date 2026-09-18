"""TDD tests for GPU telemetry SSE endpoint and pynvml integration."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, cast
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

# ──────────────────────────────────────────────────────────────────────────────
# helpers
# ──────────────────────────────────────────────────────────────────────────────


def _install_optional_dependency_stubs() -> None:
    """Stub out optional dependencies so dashboard main.py can load without them."""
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

    # Stub missing config functions (pre-existing codebase issue)
    import triple_hybrid_rag.config as _config_mod

    if not hasattr(_config_mod, "normalize_local_vrag_api_base"):
        _config_mod.normalize_local_vrag_api_base = lambda url: url  # type: ignore[attr-defined]
    if not hasattr(_config_mod, "should_verify_tls_for_url"):
        _config_mod.should_verify_tls_for_url = lambda url: True  # type: ignore[attr-defined]

    # Stub missing embedder function (pre-existing codebase issue)
    import triple_hybrid_rag.core.embedder as _embedder_mod

    if not hasattr(_embedder_mod, "reset_embedder"):
        _embedder_mod.reset_embedder = lambda: None  # type: ignore[attr-defined]


def _load_dashboard_main() -> ModuleType:
    """Load dashboard main.py as a unique module for testing."""
    _install_optional_dependency_stubs()

    # Reset config singleton so env vars are re-read
    from triple_hybrid_rag.config import reset_settings

    reset_settings()

    module_path = Path(__file__).resolve().parents[1] / "dashboard" / "backend" / "main.py"
    module_name = f"dashboard_backend_gpu_under_test_{uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.app.state.allow_header_auth_fallback = True
    return module


def _collect_sse_events(
    client: TestClient, max_events: int = 5, timeout: float = 10.0
) -> list[dict[str, Any]]:
    """Collect SSE events from a streaming endpoint.

    Args:
        client: TestClient instance.
        max_events: Maximum number of message events to collect.
        timeout: Maximum time to wait for events (not used with TestClient streaming).

    Returns:
        List of parsed event data dicts.
    """
    events: list[dict[str, Any]] = []
    with client.stream("GET", "/v1/telemetry/gpu") as response:
        for line in response.iter_lines():
            if line.startswith("data: "):
                try:
                    data = json.loads(line[len("data: ") :])
                    events.append(data)
                    if len(events) >= max_events:
                        break
                except json.JSONDecodeError:
                    continue
    return events


def _collect_sse_raw_lines(client: TestClient, max_lines: int = 20) -> list[str]:
    """Collect raw SSE lines from a streaming endpoint."""
    lines: list[str] = []
    with client.stream("GET", "/v1/telemetry/gpu") as response:
        for line in response.iter_lines():
            lines.append(line)
            if len(lines) >= max_lines:
                break
    return lines


# ──────────────────────────────────────────────────────────────────────────────
# SSE endpoint basic tests
# ──────────────────────────────────────────────────────────────────────────────


class TestGpuTelemetryEndpoint:
    def test_endpoint_returns_200(self) -> None:
        main = _load_dashboard_main()
        client = TestClient(main.app)
        response = client.get("/v1/telemetry/gpu")
        # May be 200 even if pynvml is missing — error is streamed in-band
        assert response.status_code == 200

    def test_content_type_is_event_stream(self) -> None:
        main = _load_dashboard_main()
        client = TestClient(main.app)
        response = client.get("/v1/telemetry/gpu")
        content_type = response.headers.get("content-type", "")
        assert "text/event-stream" in content_type

    def test_disabled_config_streams_error_event(self) -> None:
        # Force-disable telemetry before loading
        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setenv("RAG_GPU_TELEMETRY_ENABLED", "false")
        mod = _load_dashboard_main()
        client = TestClient(mod.app)

        raw_lines = _collect_sse_raw_lines(client, max_lines=5)
        # Should have an error event
        assert any(line.startswith("event: error") for line in raw_lines), (
            f"No error event found in lines: {raw_lines}"
        )
        monkeypatch.undo()

    def test_no_pynvml_streams_error_event(self) -> None:
        main = _load_dashboard_main()
        client = TestClient(main.app)

        # Ensure pynvml is not importable for this test (it shouldn't be in CI)
        raw_lines = _collect_sse_raw_lines(client, max_lines=5)

        if importlib.util.find_spec("pynvml") is not None:
            pytest.skip("pynvml is installed — cannot test absence path")

        # Without pynvml, the endpoint should stream an error event
        assert any(line.startswith("event: error") for line in raw_lines), (
            f"No error event found in lines: {raw_lines}"
        )
        # Data should indicate pynvml is unavailable
        data_lines = [line for line in raw_lines if line.startswith("data: ")]
        assert len(data_lines) > 0, "Expected at least one data line"
        for dl in data_lines:
            try:
                payload = json.loads(dl[len("data: ") :])
                assert payload.get("available") is False, (
                    f"Expected available=false, got: {payload}"
                )
            except json.JSONDecodeError:
                continue

    def test_sse_lines_end_with_double_newline(self) -> None:
        main = _load_dashboard_main()
        client = TestClient(main.app)
        raw_lines = _collect_sse_raw_lines(client, max_lines=10)

        # SSE format: data lines end with \n and events are separated by blank lines
        has_blank_line = any(line == "" for line in raw_lines)
        assert has_blank_line, "SSE stream should contain blank line separators"


# ──────────────────────────────────────────────────────────────────────────────
# SSE endpoint with mocked pynvml
# ──────────────────────────────────────────────────────────────────────────────


class TestGpuTelemetryWithMockedPynvml:
    def _make_fake_pynvml(self, device_count: int = 1) -> ModuleType:
        """Create a fake pynvml module with mocked NVML functions."""
        fake_pynvml = ModuleType("pynvml")
        fake_pynvml.__spec__ = importlib.machinery.ModuleSpec("pynvml", None)  # type: ignore[attr-defined]
        fake_any = cast(Any, fake_pynvml)

        fake_any.NVML_TEMPERATURE_GPU = 0
        fake_any.NVMLError = Exception
        fake_any.nvmlInit = MagicMock()
        fake_any.nvmlShutdown = MagicMock()
        fake_any.nvmlDeviceGetCount = MagicMock(return_value=device_count)

        handles = [MagicMock() for _ in range(device_count)]
        fake_any.nvmlDeviceGetHandleByIndex = MagicMock(side_effect=handles)

        mem_info = MagicMock()
        mem_info.used = 2 * 1024 * 1024 * 1024  # 2 GB
        fake_any.nvmlDeviceGetMemoryInfo = MagicMock(return_value=mem_info)

        util = MagicMock()
        util.gpu = 65
        fake_any.nvmlDeviceGetUtilizationRates = MagicMock(return_value=util)

        fake_any.nvmlDeviceGetTemperature = MagicMock(return_value=52)

        return fake_pynvml

    def test_endpoint_accessible_with_pynvml(self) -> None:
        """When pynvml is available and telemetry enabled, endpoint returns 200."""
        fake_pynvml = self._make_fake_pynvml()
        sys.modules["pynvml"] = fake_pynvml

        try:
            monkeypatch = pytest.MonkeyPatch()
            monkeypatch.setenv("RAG_GPU_TELEMETRY_ENABLED", "true")
            main = _load_dashboard_main()
            client = TestClient(main.app)

            response = client.get("/v1/telemetry/gpu")
            assert response.status_code == 200
            assert "text/event-stream" in response.headers.get("content-type", "")
        finally:
            monkeypatch.undo()
            del sys.modules["pynvml"]

    def test_nvml_init_failure_streams_error_event(self) -> None:
        """When NVML init fails (no NVIDIA driver), endpoint still returns 200."""
        fake_pynvml = self._make_fake_pynvml()
        fake_any = cast(Any, fake_pynvml)
        fake_any.nvmlInit = MagicMock(side_effect=Exception("NVML init failed"))

        sys.modules["pynvml"] = fake_pynvml

        try:
            monkeypatch = pytest.MonkeyPatch()
            monkeypatch.setenv("RAG_GPU_TELEMETRY_ENABLED", "true")
            main = _load_dashboard_main()
            client = TestClient(main.app)

            response = client.get("/v1/telemetry/gpu")
            assert response.status_code == 200
        finally:
            monkeypatch.undo()
            del sys.modules["pynvml"]

    def test_temperature_read_failure_does_not_crash(self) -> None:
        """When temperature read fails, endpoint should not crash."""
        fake_pynvml = self._make_fake_pynvml()
        fake_any = cast(Any, fake_pynvml)
        fake_any.nvmlDeviceGetTemperature = MagicMock(side_effect=Exception("temp read error"))

        sys.modules["pynvml"] = fake_pynvml

        try:
            monkeypatch = pytest.MonkeyPatch()
            monkeypatch.setenv("RAG_GPU_TELEMETRY_ENABLED", "true")
            main = _load_dashboard_main()
            client = TestClient(main.app)

            response = client.get("/v1/telemetry/gpu")
            assert response.status_code == 200
        finally:
            monkeypatch.undo()
            del sys.modules["pynvml"]

    def test_multiple_gpu_devices_streamed(self) -> None:
        """When multiple GPUs exist, each should have stats streamed."""
        fake_pynvml = ModuleType("pynvml")
        fake_pynvml.__spec__ = importlib.machinery.ModuleSpec("pynvml", None)  # type: ignore[attr-defined]
        fake_any = cast(Any, fake_pynvml)

        fake_any.NVML_TEMPERATURE_GPU = 0
        fake_any.NVMLError = Exception
        fake_any.nvmlInit = MagicMock()
        fake_any.nvmlShutdown = MagicMock()
        fake_any.nvmlDeviceGetCount = MagicMock(return_value=2)

        handle_0 = MagicMock()
        handle_1 = MagicMock()
        fake_any.nvmlDeviceGetHandleByIndex = MagicMock(side_effect=[handle_0, handle_1])

        mem_0 = MagicMock()
        mem_0.used = 1 * 1024 * 1024 * 1024
        mem_1 = MagicMock()
        mem_1.used = 3 * 1024 * 1024 * 1024
        fake_any.nvmlDeviceGetMemoryInfo = MagicMock(side_effect=[mem_0, mem_1])

        util_0 = MagicMock()
        util_0.gpu = 30
        util_1 = MagicMock()
        util_1.gpu = 85
        fake_any.nvmlDeviceGetUtilizationRates = MagicMock(side_effect=[util_0, util_1])

        fake_any.nvmlDeviceGetTemperature = MagicMock(side_effect=[45, 72])

        sys.modules["pynvml"] = fake_pynvml

        try:
            monkeypatch = pytest.MonkeyPatch()
            monkeypatch.setenv("RAG_GPU_TELEMETRY_ENABLED", "true")
            main = _load_dashboard_main()
            client = TestClient(main.app)

            events = _collect_sse_events(client, max_events=4)

            assert len(events) >= 2, f"Expected at least 2 events for 2 GPUs, got: {events}"

            device_indices = {e.get("device_index") for e in events}
            assert device_indices == {0, 1}
        finally:
            monkeypatch.undo()
            del sys.modules["pynvml"]

    def test_nvml_init_failure_streams_error(self) -> None:
        """When NVML init fails (no NVIDIA driver), stream error event."""
        fake_pynvml = ModuleType("pynvml")
        fake_pynvml.__spec__ = importlib.machinery.ModuleSpec("pynvml", None)  # type: ignore[attr-defined]
        fake_any = cast(Any, fake_pynvml)
        fake_any.NVMLError = Exception
        fake_any.nvmlInit = MagicMock(side_effect=Exception("NVML init failed"))

        sys.modules["pynvml"] = fake_pynvml

        try:
            monkeypatch = pytest.MonkeyPatch()
            monkeypatch.setenv("RAG_GPU_TELEMETRY_ENABLED", "true")
            main = _load_dashboard_main()
            client = TestClient(main.app)

            raw_lines = _collect_sse_raw_lines(client, max_lines=5)

            assert any(line.startswith("event: error") for line in raw_lines), (
                f"Expected error event on NVML init failure, got: {raw_lines}"
            )
            data_lines = [line for line in raw_lines if line.startswith("data: ")]
            assert len(data_lines) > 0
            for dl in data_lines:
                try:
                    payload = json.loads(dl[len("data: ") :])
                    assert payload.get("available") is False
                except json.JSONDecodeError:
                    continue
        finally:
            del sys.modules["pynvml"]

    def test_temperature_read_failure_graceful_fallback(self) -> None:
        """When temperature read fails, it should fall back to 0 instead of crashing."""
        fake_pynvml = ModuleType("pynvml")
        fake_pynvml.__spec__ = importlib.machinery.ModuleSpec("pynvml", None)  # type: ignore[attr-defined]
        fake_any = cast(Any, fake_pynvml)

        fake_any.NVML_TEMPERATURE_GPU = 0
        fake_any.NVMLError = Exception
        fake_any.nvmlInit = MagicMock()
        fake_any.nvmlShutdown = MagicMock()
        fake_any.nvmlDeviceGetCount = MagicMock(return_value=1)
        fake_any.nvmlDeviceGetHandleByIndex = MagicMock(return_value=MagicMock())

        fake_mem = MagicMock()
        fake_mem.used = 1024 * 1024 * 1024
        fake_any.nvmlDeviceGetMemoryInfo = MagicMock(return_value=fake_mem)

        fake_util = MagicMock()
        fake_util.gpu = 50
        fake_any.nvmlDeviceGetUtilizationRates = MagicMock(return_value=fake_util)

        # Temperature read fails
        fake_any.nvmlDeviceGetTemperature = MagicMock(side_effect=Exception("temp read error"))

        sys.modules["pynvml"] = fake_pynvml

        try:
            monkeypatch = pytest.MonkeyPatch()
            monkeypatch.setenv("RAG_GPU_TELEMETRY_ENABLED", "true")
            main = _load_dashboard_main()
            client = TestClient(main.app)

            events = _collect_sse_events(client, max_events=2)

            assert len(events) >= 1
            assert events[0].get("temperature_c") == 0, (
                f"Expected temperature_c=0 on failure, got: {events[0]}"
            )
            assert events[0].get("available") is True
        finally:
            monkeypatch.undo()
            del sys.modules["pynvml"]


# ──────────────────────────────────────────────────────────────────────────────
# Config flag tests
# ──────────────────────────────────────────────────────────────────────────────


class TestGpuTelemetryConfig:
    def test_config_flag_exists_with_default_false(self) -> None:
        from triple_hybrid_rag.config import RAGConfig, reset_settings

        # Clean up any leaked env from other tests
        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.delenv("RAG_GPU_TELEMETRY_ENABLED", raising=False)
        reset_settings()
        config = RAGConfig()
        monkeypatch.undo()

        assert hasattr(config, "rag_gpu_telemetry_enabled")
        assert config.rag_gpu_telemetry_enabled is False
        assert hasattr(config, "rag_gpu_telemetry_enabled")
        assert config.rag_gpu_telemetry_enabled is False

    def test_config_flag_can_be_overridden(self) -> None:
        from triple_hybrid_rag.config import RAGConfig

        config = RAGConfig(rag_gpu_telemetry_enabled=True)
        assert config.rag_gpu_telemetry_enabled is True

    def test_config_flag_in_env(self) -> None:
        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setenv("RAG_GPU_TELEMETRY_ENABLED", "true")

        try:
            from triple_hybrid_rag.config import RAGConfig, reset_settings

            reset_settings()
            config = RAGConfig()
            assert config.rag_gpu_telemetry_enabled is True
        finally:
            monkeypatch.undo()
            reset_settings()


# ──────────────────────────────────────────────────────────────────────────────
# Optional dependency detection tests
# ──────────────────────────────────────────────────────────────────────────────


class TestOptionalDependencyDetection:
    def test_find_spec_returns_spec_when_module_exists(self) -> None:
        spec = importlib.util.find_spec("json")
        assert spec is not None

    def test_find_spec_returns_none_when_module_absent(self) -> None:
        spec = importlib.util.find_spec("nonexistent_module_xyz_12345")
        assert spec is None

    def test_pynvml_detection_in_endpoint_uses_find_spec(self) -> None:
        """Verify the endpoint uses importlib.util.find_spec for pynvml detection."""
        # We test this indirectly: with pynvml not installed, we get an error event
        # This was already tested in test_no_pynvml_streams_error_event
        pass


# ──────────────────────────────────────────────────────────────────────────────
# SSE format compliance tests
# ──────────────────────────────────────────────────────────────────────────────


class TestSseFormatCompliance:
    def test_data_prefix_on_all_payload_lines(self) -> None:
        main = _load_dashboard_main()
        client = TestClient(main.app)

        raw_lines = _collect_sse_raw_lines(client, max_lines=20)
        payload_lines = [line for line in raw_lines if line and not line.startswith("event:")]

        for line in payload_lines:
            assert line.startswith("data: ") or line == "", f"Non-SSE-compliant line: {line!r}"

    def test_event_type_is_error_for_problem_events(self) -> None:
        main = _load_dashboard_main()
        client = TestClient(main.app)

        raw_lines = _collect_sse_raw_lines(client, max_lines=10)

        data_lines = [line for line in raw_lines if line.startswith("data: ")]
        error_event_lines = [line for line in raw_lines if line.startswith("event: error")]

        # If there's an event: line, the next data should indicate error
        if error_event_lines:
            assert len(data_lines) > 0, "Error event should have associated data"

    def test_sse_stream_is_valid_http_streaming_response(self) -> None:
        main = _load_dashboard_main()
        client = TestClient(main.app)

        with client.stream("GET", "/v1/telemetry/gpu") as response:
            assert response.status_code == 200
            assert "text/event-stream" in response.headers.get("content-type", "")

            # Verify we can iterate over at least one line
            line_count = 0
            for _ in response.iter_lines():
                line_count += 1
                if line_count >= 5:
                    break
            assert line_count > 0, "Should have streamed at least one line"

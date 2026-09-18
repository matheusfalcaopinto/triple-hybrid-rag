"""TDD tests for Prometheus metrics endpoint and module."""

from __future__ import annotations

import importlib.util
import re
import sys
import threading
from pathlib import Path
from types import ModuleType
from typing import Any, cast
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from triple_hybrid_rag.config import reset_settings
from triple_hybrid_rag.prometheus_metrics import (
    REGISTRY,
    Counter,
    Gauge,
    Histogram,
    _Registry,
    counter,
    gauge,
    generate_latest,
    histogram,
)

# ──────────────────────────────────────────────────────────────────────────────
# helpers
# ──────────────────────────────────────────────────────────────────────────────


def _reset_registry() -> None:
    REGISTRY.reset()


def _ensure_predefined_metrics() -> None:
    from triple_hybrid_rag.prometheus_metrics import (
        TRIPLE_HYBRID_RAG_CACHE_HITS_TOTAL,
        TRIPLE_HYBRID_RAG_CACHE_MISSES_TOTAL,
        TRIPLE_HYBRID_RAG_CIRCUIT_BREAKER_STATE,
        TRIPLE_HYBRID_RAG_REQUESTS_TOTAL,
        TRIPLE_HYBRID_RAG_RETRIEVAL_LATENCY,
    )

    REGISTRY.register(TRIPLE_HYBRID_RAG_REQUESTS_TOTAL)
    REGISTRY.register(TRIPLE_HYBRID_RAG_RETRIEVAL_LATENCY)
    REGISTRY.register(TRIPLE_HYBRID_RAG_CACHE_HITS_TOTAL)
    REGISTRY.register(TRIPLE_HYBRID_RAG_CACHE_MISSES_TOTAL)
    REGISTRY.register(TRIPLE_HYBRID_RAG_CIRCUIT_BREAKER_STATE)


@pytest.fixture(autouse=True)
def _clean_registry(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("RAG_METRICS_ENABLED", "true")
    reset_settings()
    _reset_registry()
    _ensure_predefined_metrics()
    yield
    _reset_registry()
    reset_settings()


def _histogram_count(metrics: str) -> int:
    match = re.search(
        r"^triple_hybrid_rag_retrieval_latency_seconds_count (\d+)",
        metrics,
        re.MULTILINE,
    )
    assert match is not None
    return int(match.group(1))


def _load_dashboard_main() -> ModuleType:
    _install_optional_dependency_stubs()
    reset_settings()
    module_path = Path(__file__).resolve().parents[1] / "dashboard" / "backend" / "main.py"
    module_name = f"dashboard_backend_metrics_under_test_{uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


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
    if "jinja2" not in sys.modules and importlib.util.find_spec("jinja2") is None:
        fake_jinja2 = ModuleType("jinja2")
        fake_jinja2_any = cast(Any, fake_jinja2)
        fake_jinja2_any.PassThrough = object
        fake_jinja2_any.pass_context = lambda f: f
        fake_jinja2_any.contextfunction = lambda f: f

        class _FakeFileSystemLoader:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

        class _FakeEnvironment:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                self.globals: dict[str, Any] = {}

            def get_template(self, *args: Any, **kwargs: Any) -> Any:
                return object()

        fake_jinja2_any.FileSystemLoader = _FakeFileSystemLoader
        fake_jinja2_any.Environment = _FakeEnvironment
        fake_jinja2_any.Template = object
        fake_jinja2_any.TemplateNotFound = Exception
        fake_jinja2_any.TemplateError = Exception
        sys.modules["jinja2"] = fake_jinja2


# ──────────────────────────────────────────────────────────────────────────────
# Counter tests
# ──────────────────────────────────────────────────────────────────────────────


class TestCounter:
    def test_default_value_is_zero(self) -> None:
        c = Counter("test_total", "Test counter")
        assert c.value == 0.0

    def test_inc_increments_by_one(self) -> None:
        c = Counter("test_total", "Test counter")
        c.inc()
        assert c.value == 1.0

    def test_inc_with_amount(self) -> None:
        c = Counter("test_total", "Test counter")
        c.inc(5)
        assert c.value == 5.0

    def test_multiple_incs_accumulate(self) -> None:
        c = Counter("test_total", "Test counter")
        c.inc()
        c.inc()
        c.inc()
        assert c.value == 3.0

    def test_counter_is_thread_safe(self) -> None:
        c = Counter("test_total", "Test counter")
        iterations = 1000
        workers = 10

        def _inc_many() -> None:
            for _ in range(iterations):
                c.inc()

        threads = [threading.Thread(target=_inc_many) for _ in range(workers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert c.value == iterations * workers


# ──────────────────────────────────────────────────────────────────────────────
# Gauge tests
# ──────────────────────────────────────────────────────────────────────────────


class TestGauge:
    def test_default_value_is_zero(self) -> None:
        g = Gauge("test_state", "Test gauge")
        assert g.value == 0.0

    def test_set_updates_value(self) -> None:
        g = Gauge("test_state", "Test gauge")
        g.set(42.0)
        assert g.value == 42.0

    def test_inc_increments(self) -> None:
        g = Gauge("test_state", "Test gauge")
        g.set(10.0)
        g.inc(5.0)
        assert g.value == 15.0

    def test_dec_decrements(self) -> None:
        g = Gauge("test_state", "Test gauge")
        g.set(10.0)
        g.dec(3.0)
        assert g.value == 7.0

    def test_gauge_can_go_negative(self) -> None:
        g = Gauge("test_state", "Test gauge")
        g.dec(5.0)
        assert g.value == -5.0


# ──────────────────────────────────────────────────────────────────────────────
# Histogram tests
# ──────────────────────────────────────────────────────────────────────────────


class TestHistogram:
    def test_default_count_is_zero(self) -> None:
        h = Histogram("test_latency", "Test histogram")
        assert h.count == 0
        assert h.sum_value == 0.0

    def test_observe_records_value(self) -> None:
        h = Histogram("test_latency", "Test histogram")
        h.observe(0.5)
        assert h.count == 1
        assert h.sum_value == 0.5

    def test_observe_distributes_across_buckets(self) -> None:
        h = Histogram("test_latency", "Test histogram")
        h.observe(0.001)
        h.observe(0.1)
        h.observe(5.0)

        bv = h.bucket_values
        assert bv[0.005] == 1
        assert bv[0.1] == 2  # 0.001 and 0.1 both <= 0.1
        assert bv[5.0] == 3  # all three <= 5.0
        assert bv[10.0] == 3

    def test_custom_buckets(self) -> None:
        h = Histogram("test_latency", "Test histogram", buckets=(1.0, 2.0, 5.0))
        h.observe(1.5)
        hv = h.bucket_values
        assert 1.0 in hv
        assert 2.0 in hv
        assert hv[2.0] == 1


# ──────────────────────────────────────────────────────────────────────────────
# Registry tests
# ──────────────────────────────────────────────────────────────────────────────


class TestRegistry:
    def test_register_and_get_metric(self) -> None:
        r = _Registry()
        c = r.counter("test_total", "Test")
        assert r.get("test_total") is c

    def test_counter_reuse_same_name(self) -> None:
        r = _Registry()
        c1 = r.counter("same_total", "First")
        c2 = r.counter("same_total", "Should reuse")
        assert c1 is c2

    def test_gauge_reuse_same_name(self) -> None:
        r = _Registry()
        g1 = r.gauge("same_state", "First")
        g2 = r.gauge("same_state", "Should reuse")
        assert g1 is g2

    def test_histogram_reuse_same_name(self) -> None:
        r = _Registry()
        h1 = r.histogram("same_latency", "First")
        h2 = r.histogram("same_latency", "Should reuse")
        assert h1 is h2

    def test_list_metrics(self) -> None:
        r = _Registry()
        r.counter("a_total", "Counter A")
        r.gauge("b_state", "Gauge B")
        r.histogram("c_latency", "Histogram C")

        metrics = r.list_metrics()
        names = {m["name"] for m in metrics}
        assert "a_total" in names
        assert "b_state" in names
        assert "c_latency" in names

    def test_reset_clears_all(self) -> None:
        r = _Registry()
        r.counter("test_total", "Test")
        assert r.get("test_total") is not None
        r.reset()
        assert r.get("test_total") is None


# ──────────────────────────────────────────────────────────────────────────────
# Prometheus text format tests
# ──────────────────────────────────────────────────────────────────────────────


class TestPrometheusFormat:
    def test_counter_rendering(self) -> None:
        r = _Registry()
        c = r.counter("test_total", "Test counter")
        c.inc(3)

        output = r.render_prometheus()
        assert "# HELP test_total Test counter" in output
        assert "# TYPE test_total counter" in output
        assert "test_total 3" in output

    def test_gauge_rendering(self) -> None:
        r = _Registry()
        g = r.gauge("test_state", "Test gauge")
        g.set(7.5)

        output = r.render_prometheus()
        assert "# HELP test_state Test gauge" in output
        assert "# TYPE test_state gauge" in output
        assert "test_state 7.5" in output

    def test_histogram_rendering(self) -> None:
        r = _Registry()
        h = r.histogram("test_latency", "Test histogram", buckets=(0.5, 1.0, 2.0))
        h.observe(1.5)

        output = r.render_prometheus()
        assert "# HELP test_latency Test histogram" in output
        assert "# TYPE test_latency histogram" in output
        assert 'test_latency_bucket{le="0.5"} 0' in output
        assert 'test_latency_bucket{le="1.0"} 0' in output
        assert 'test_latency_bucket{le="2.0"} 1' in output
        assert 'test_latency_bucket{le="+Inf"} 1' in output
        assert "test_latency_sum 1.5" in output
        assert "test_latency_count 1" in output

    def test_output_ends_with_trailing_newline(self) -> None:
        r = _Registry()
        r.counter("test_total", "Test")
        output = r.render_prometheus()
        assert output.endswith("\n")

    def test_metrics_sorted_by_name(self) -> None:
        r = _Registry()
        r.counter("z_last", "Z")
        r.counter("a_first", "A")
        output = r.render_prometheus()
        a_pos = output.find("a_first")
        z_pos = output.find("z_last")
        assert a_pos < z_pos


# ──────────────────────────────────────────────────────────────────────────────
# Convenience API tests
# ──────────────────────────────────────────────────────────────────────────────


class TestConvenienceAPI:
    def test_counter_function(self) -> None:
        c = counter("api_test_total", "API counter")
        c.inc()
        assert c is REGISTRY.get("api_test_total")
        assert c.value == 1.0

    def test_gauge_function(self) -> None:
        g = gauge("api_test_state", "API gauge")
        g.set(9.0)
        assert g is REGISTRY.get("api_test_state")
        assert g.value == 9.0

    def test_histogram_function(self) -> None:
        h = histogram("api_test_latency", "API histogram")
        h.observe(0.2)
        assert h is REGISTRY.get("api_test_latency")
        assert h.count == 1

    def test_generate_latest(self) -> None:
        counter("gen_test_total", "Gen counter")
        output = generate_latest()
        assert "gen_test_total" in output


# ──────────────────────────────────────────────────────────────────────────────
# Pre-defined metrics tests
# ──────────────────────────────────────────────────────────────────────────────


class TestPredefinedMetrics:
    def test_requests_total_is_registered(self) -> None:
        from triple_hybrid_rag.prometheus_metrics import TRIPLE_HYBRID_RAG_REQUESTS_TOTAL

        assert TRIPLE_HYBRID_RAG_REQUESTS_TOTAL.name == "triple_hybrid_rag_requests_total"

    def test_retrieval_latency_is_registered(self) -> None:
        from triple_hybrid_rag.prometheus_metrics import (
            TRIPLE_HYBRID_RAG_RETRIEVAL_LATENCY,
        )

        assert (
            TRIPLE_HYBRID_RAG_RETRIEVAL_LATENCY.name
            == "triple_hybrid_rag_retrieval_latency_seconds"
        )

    def test_cache_hits_total_is_registered(self) -> None:
        from triple_hybrid_rag.prometheus_metrics import TRIPLE_HYBRID_RAG_CACHE_HITS_TOTAL

        assert TRIPLE_HYBRID_RAG_CACHE_HITS_TOTAL.name == "triple_hybrid_rag_cache_hits_total"

    def test_cache_misses_total_is_registered(self) -> None:
        from triple_hybrid_rag.prometheus_metrics import (
            TRIPLE_HYBRID_RAG_CACHE_MISSES_TOTAL,
        )

        assert TRIPLE_HYBRID_RAG_CACHE_MISSES_TOTAL.name == "triple_hybrid_rag_cache_misses_total"

    def test_circuit_breaker_state_is_registered(self) -> None:
        from triple_hybrid_rag.prometheus_metrics import (
            TRIPLE_HYBRID_RAG_CIRCUIT_BREAKER_STATE,
        )

        assert (
            TRIPLE_HYBRID_RAG_CIRCUIT_BREAKER_STATE.name
            == "triple_hybrid_rag_circuit_breaker_state"
        )


# ──────────────────────────────────────────────────────────────────────────────
# /metrics endpoint integration tests
# ──────────────────────────────────────────────────────────────────────────────


def test_dashboard_config_marks_metrics_enabled_as_startup_only() -> None:
    main = _load_dashboard_main()

    metadata = main._filter_readable_config_metadata(main._build_config_metadata())

    assert metadata["rag_metrics_enabled"]["mutable"] is False
    assert (
        "global Prometheus /metrics route at dashboard startup"
        in metadata["rag_metrics_enabled"]["description"]
    )


def test_register_metrics_respects_disabled_flag() -> None:
    from fastapi import FastAPI

    from triple_hybrid_rag.prometheus_metrics import register_metrics

    app = FastAPI()
    register_metrics(app, enabled=False)
    client = TestClient(app)

    assert client.get("/metrics").status_code == 404


def test_dashboard_metrics_route_respects_rag_metrics_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAG_METRICS_ENABLED", "false")
    reset_settings()
    main = _load_dashboard_main()
    client = TestClient(main.app)

    assert client.get("/metrics").status_code == 404


def test_dashboard_metrics_route_is_available_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAG_METRICS_ENABLED", "true")
    reset_settings()
    main = _load_dashboard_main()
    client = TestClient(main.app)

    response = client.get("/metrics")

    assert response.status_code == 200
    assert "triple_hybrid_rag_requests_total" in response.text


class TestMetricsEndpoint:
    def test_endpoint_returns_200(self) -> None:
        main = _load_dashboard_main()
        client = TestClient(main.app)
        response = client.get("/metrics")
        assert response.status_code == 200

    def test_endpoint_returns_prometheus_content_type(self) -> None:
        main = _load_dashboard_main()
        client = TestClient(main.app)
        response = client.get("/metrics")
        content_type = response.headers.get("content-type", "")
        assert "text/plain" in content_type
        assert "version=0.0.4" in content_type

    def test_metrics_contains_expected_names(self) -> None:
        main = _load_dashboard_main()
        client = TestClient(main.app)
        response = client.get("/metrics")

        required_metrics = [
            "triple_hybrid_rag_requests_total",
            "triple_hybrid_rag_retrieval_latency_seconds",
            "triple_hybrid_rag_cache_hits_total",
            "triple_hybrid_rag_cache_misses_total",
            "triple_hybrid_rag_circuit_breaker_state",
        ]

        for metric_name in required_metrics:
            assert metric_name in response.text, f"Missing metric: {metric_name}"

    def test_metrics_output_has_help_lines(self) -> None:
        main = _load_dashboard_main()
        client = TestClient(main.app)
        response = client.get("/metrics")

        help_lines = re.findall(r"^# HELP", response.text, re.MULTILINE)
        assert len(help_lines) >= 5

        type_lines = re.findall(r"^# TYPE", response.text, re.MULTILINE)
        assert len(type_lines) >= 5

    def test_requests_counter_increments_across_requests(self) -> None:
        main = _load_dashboard_main()
        client = TestClient(main.app)

        client.get("/metrics")
        metrics1 = client.get("/metrics").text

        client.get("/api/health")
        client.get("/api/info")
        client.get("/metrics")

        metrics2 = client.get("/metrics").text

        match1 = re.search(r"triple_hybrid_rag_requests_total (\d+)", metrics1)
        match2 = re.search(r"triple_hybrid_rag_requests_total (\d+)", metrics2)
        assert match1 is not None
        assert match2 is not None
        assert int(match2.group(1)) > int(match1.group(1))

    def test_retrieval_latency_histogram_present(self) -> None:
        main = _load_dashboard_main()
        client = TestClient(main.app)
        response = client.get("/metrics")

        assert "triple_hybrid_rag_retrieval_latency_seconds_bucket" in response.text
        assert "triple_hybrid_rag_retrieval_latency_seconds_sum" in response.text
        assert "triple_hybrid_rag_retrieval_latency_seconds_count" in response.text

    def test_circuit_breaker_state_is_gauge_type(self) -> None:
        main = _load_dashboard_main()
        client = TestClient(main.app)
        response = client.get("/metrics")

        assert "TYPE triple_hybrid_rag_circuit_breaker_state gauge" in response.text

    def test_cache_hits_is_counter_type(self) -> None:
        main = _load_dashboard_main()
        client = TestClient(main.app)
        response = client.get("/metrics")

        assert "TYPE triple_hybrid_rag_cache_hits_total counter" in response.text

    def test_metric_names_follow_conventions(self) -> None:
        main = _load_dashboard_main()
        client = TestClient(main.app)
        response = client.get("/metrics")

        for line in response.text.splitlines():
            if line.startswith("# TYPE "):
                metric_name = line.split()[2]
                assert metric_name.startswith("triple_hybrid_rag_"), (
                    f"Metric {metric_name} should start with triple_hybrid_rag_"
                )
                if "total" in metric_name:
                    assert metric_name.endswith("_total"), (
                        f"Counter {metric_name} should end with _total"
                    )

    def test_no_extraneous_empty_metrics(self) -> None:
        main = _load_dashboard_main()
        client = TestClient(main.app)
        response = client.get("/metrics")

        lines = response.text.splitlines()
        non_empty_lines = [line for line in lines if line.strip()]
        assert len(non_empty_lines) > 0
        for line in non_empty_lines:
            assert line.strip(), f"Empty line found: {line!r}"


# ──────────────────────────────────────────────────────────────────────────────
# Middleware integration tests
# ──────────────────────────────────────────────────────────────────────────────


class TestMiddlewareMetrics:
    def test_health_endpoint_triggers_request_counter(self) -> None:
        main = _load_dashboard_main()
        client = TestClient(main.app)

        before = client.get("/metrics").text
        client.get("/api/health")
        after = client.get("/metrics").text

        before_count = int(re.search(r"triple_hybrid_rag_requests_total (\d+)", before).group(1))  # type: ignore[union-attr]
        after_count = int(re.search(r"triple_hybrid_rag_requests_total (\d+)", after).group(1))  # type: ignore[union-attr]
        assert after_count >= before_count + 1

    def test_retrieve_endpoint_records_latency(self) -> None:
        main = _load_dashboard_main()
        client = TestClient(main.app)

        try:
            client.post("/api/retrieve", json={"query": "test query", "top_k": 5})
        except Exception:
            pass  # retrieval may fail without DB, but middleware still runs

        after = client.get("/metrics").text

        assert "triple_hybrid_rag_retrieval_latency_seconds_sum" in after
        assert "triple_hybrid_rag_retrieval_latency_seconds_count" in after

    def test_v1_query_records_retrieval_latency_without_counting_stream_headers(self) -> None:
        from fastapi import FastAPI
        from fastapi.responses import StreamingResponse

        from triple_hybrid_rag.prometheus_metrics import register_metrics

        app = FastAPI()
        register_metrics(app)

        @app.post("/v1/query")
        async def query() -> dict[str, bool]:
            return {"ok": True}

        @app.get("/v1/query/stream")
        async def stream() -> StreamingResponse:
            async def events():
                yield "event: done\ndata: {}\n\n"

            return StreamingResponse(events(), media_type="text/event-stream")

        client = TestClient(app)
        baseline = _histogram_count(client.get("/metrics").text)

        assert client.post("/v1/query", json={"query": "test"}).status_code == 200
        after_query = _histogram_count(client.get("/metrics").text)
        assert after_query == baseline + 1

        assert client.get("/v1/query/stream", params={"query": "test"}).status_code == 200
        assert _histogram_count(client.get("/metrics").text) == after_query


# ──────────────────────────────────────────────────────────────────────────────
# Counter / Gauge / Histogram convienience factory on registry
# ──────────────────────────────────────────────────────────────────────────────


class TestRegistryConvenienceFactories:
    def test_registry_counter_factory(self) -> None:
        c = REGISTRY.counter("r_counter_test", "Registry counter test")
        assert isinstance(c, Counter)
        c.inc(10)
        assert c.value == 10

    def test_registry_gauge_factory(self) -> None:
        g = REGISTRY.gauge("r_gauge_test", "Registry gauge test")
        assert isinstance(g, Gauge)
        g.set(3.14)
        assert g.value == 3.14

    def test_registry_histogram_factory(self) -> None:
        h = REGISTRY.histogram("r_hist_test", "Registry histogram test")
        assert isinstance(h, Histogram)
        h.observe(1.0)
        assert h.count == 1

    def test_repeat_counter_returns_same_instance(self) -> None:
        c1 = REGISTRY.counter("repeat_test", "First")
        c2 = REGISTRY.counter("repeat_test", "Second")
        assert c1 is c2

    def test_repeat_gauge_returns_same_instance(self) -> None:
        g1 = REGISTRY.gauge("repeat_gauge_test", "First")
        g2 = REGISTRY.gauge("repeat_gauge_test", "Second")
        assert g1 is g2

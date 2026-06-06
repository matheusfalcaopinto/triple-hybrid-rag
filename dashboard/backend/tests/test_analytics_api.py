from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, cast

from fastapi.testclient import TestClient


class _FakeEncoding:
    def encode(self, text: str) -> list[str]:
        return text.split()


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
    module_path = Path(__file__).resolve().parents[1] / "main.py"
    spec = importlib.util.spec_from_file_location("dashboard_analytics_under_test", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


HAPPY_PAYLOADS: dict[str, dict[str, Any]] = {
    "/v1/analytics/monte-carlo": {
        "initial_value": 1.0,
        "drift": 0.05,
        "volatility": 0.2,
        "time_horizon": 1.0,
        "steps": 12,
        "path_count": 50,
        "seed": 42,
        "confidence_level": 0.95,
        "histogram_bins": 10,
    },
    "/v1/analytics/causal": {
        "nodes": [
            {"name": "Smoking", "states": ["Yes", "No"], "parents": [], "cpt": {"": {"Yes": 0.3, "No": 0.7}}},
            {
                "name": "Cancer",
                "states": ["Yes", "No"],
                "parents": ["Smoking"],
                "cpt": {"Yes": {"Yes": 0.1, "No": 0.9}, "No": {"Yes": 0.01, "No": 0.99}},
            },
        ],
        "query": "P(Cancer | Smoking=Yes)",
        "evidence": {},
        "interventions": {},
        "treatment": "Smoking",
        "outcome": "Cancer",
        "adjustment_set": [],
    },
    "/v1/analytics/centrality": {
        "nodes": ["A", "B", "C", "D", "E"],
        "edges": [
            {"source": "A", "target": "B"},
            {"source": "A", "target": "C"},
            {"source": "B", "target": "D"},
            {"source": "C", "target": "D"},
            {"source": "C", "target": "E"},
            {"source": "D", "target": "E"},
        ],
        "directed": True,
        "damping": 0.85,
        "max_iterations": 100,
        "tolerance": 0.0001,
        "infection_probability": 0.3,
        "recovery_probability": 0.1,
        "initial_infected_count": 1,
        "sir_max_steps": 50,
        "seed": 42,
    },
    "/v1/analytics/tail-risk": {
        "samples": [-2.1, -1.8, 0.3, 0.5, 1.2, 1.5, 1.8, 2.0, 2.1, 2.4, 2.7, 3.1, 3.5, 3.8, 4.2],
        "threshold": 1.5,
        "return_periods": [10, 25, 50, 100],
        "min_exceedances": 3,
    },
    "/v1/analytics/regime": {
        "series": [0.1, 0.3, 0.2, 0.5, 0.4, 0.8, 0.6, 1.1, 0.9, 1.3, 1.1, -0.2, -0.5, -0.3, 0.1],
        "stay_probability": 0.95,
    },
    "/v1/analytics/info-metrics": {
        "observations": ["A", "B", "A", "C", "B", "A", "A", "C", "B", "A"],
        "paired_observations": ["X", "Y", "X", "Z", "Y", "X", "X", "Z", "Y", "X"],
        "reference_distribution": {"A": 0.4, "B": 0.3, "C": 0.3},
    },
    "/v1/analytics/time-series": {
        "series": {
            "X": [0.1, 0.3, 0.2, 0.5, 0.4, 0.8, 0.6, 1.1, 0.9, 1.3],
            "Y": [0.2, 0.1, 0.4, 0.3, 0.6, 0.5, 0.9, 0.7, 1.0, 0.8],
        },
        "lag_order": 2,
        "forecast_steps": 5,
        "impulse_steps": 10,
        "cause_variable": "X",
        "target_variable": "Y",
    },
    "/v1/analytics/copula": {
        "left_samples": [0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 1.9],
        "right_samples": [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0],
        "family": "gaussian",
        "tail": "upper",
        "quantile": 0.95,
        "rolling_window": 5,
    },
    "/v1/analytics/game-theory": {
        "payoff_matrix_row": [[3, 0], [5, 1]],
        "payoff_matrix_col": [[3, 5], [0, 1]],
    },
}


DEGRADED_PAYLOADS: dict[str, dict[str, Any]] = {
    "/v1/analytics/causal": {"nodes": [], "query": "P(Cancer)", "evidence": {}, "interventions": {}},
    "/v1/analytics/centrality": {"nodes": [], "edges": []},
    "/v1/analytics/tail-risk": {"samples": [], "threshold": 1.5, "return_periods": [10], "min_exceedances": 3},
    "/v1/analytics/regime": {"series": [], "stay_probability": 0.95},
    "/v1/analytics/info-metrics": {"observations": []},
    "/v1/analytics/time-series": {"series": {}, "lag_order": 1},
    "/v1/analytics/copula": {"left_samples": [], "right_samples": [], "family": "gaussian", "tail": "upper"},
    "/v1/analytics/game-theory": {"payoff_matrix_row": [], "payoff_matrix_col": []},
}


def test_visible_analytics_endpoints_return_contract_envelope() -> None:
    main = _load_dashboard_main()
    client = TestClient(main.app)

    for endpoint, payload in HAPPY_PAYLOADS.items():
        response = client.post(endpoint, json=payload)
        assert response.status_code == 200, (endpoint, response.text)
        body = response.json()
        assert body["engine"] == endpoint.rsplit("/", 1)[-1]
        assert body["status"] in {"ok", "degraded"}
        assert isinstance(body["degraded"], bool)
        assert body["source"]
        assert body["inputs"]
        assert isinstance(body["result"], dict)
        assert isinstance(body["warnings"], list)


def test_current_frontend_analytics_aliases_are_available() -> None:
    main = _load_dashboard_main()
    client = TestClient(main.app)

    for endpoint, payload in HAPPY_PAYLOADS.items():
        alias = endpoint.removeprefix("/v1")
        response = client.post(alias, json=payload)
        assert response.status_code == 200, (alias, response.text)
        assert response.json()["engine"] == endpoint.rsplit("/", 1)[-1]


def test_analytics_routes_return_422_for_malformed_fields() -> None:
    main = _load_dashboard_main()
    client = TestClient(main.app)

    response = client.post("/v1/analytics/monte-carlo", json={"initial_value": "not-a-number"})

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert any(item["loc"][-1] == "initial_value" for item in detail)


def test_analytics_routes_return_degraded_empty_results_for_no_data_inputs() -> None:
    main = _load_dashboard_main()
    client = TestClient(main.app)

    for endpoint, payload in DEGRADED_PAYLOADS.items():
        response = client.post(endpoint, json=payload)
        assert response.status_code == 200, (endpoint, response.text)
        body = response.json()
        assert body["status"] == "degraded"
        assert body["degraded"] is True
        assert body["result"]["empty"] is True
        assert body["warnings"]

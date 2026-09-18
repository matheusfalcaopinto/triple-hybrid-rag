from __future__ import annotations

import importlib.util
import sys
from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any, cast

from fastapi.testclient import TestClient

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.policy import TenantPolicyService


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
    module.app.state.allow_header_auth_fallback = True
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
            {
                "name": "Smoking",
                "states": ["Yes", "No"],
                "parents": [],
                "cpt": {"": {"Yes": 0.3, "No": 0.7}},
            },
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


INVALID_NO_DATA_PAYLOADS: dict[str, dict[str, Any]] = {
    "/v1/analytics/causal": {
        "nodes": [],
        "query": "P(Cancer)",
        "evidence": {},
        "interventions": {},
    },
    "/v1/analytics/centrality": {"nodes": [], "edges": []},
    "/v1/analytics/tail-risk": {
        "samples": [],
        "threshold": 1.5,
        "return_periods": [10],
        "min_exceedances": 3,
    },
    "/v1/analytics/regime": {"series": [], "stay_probability": 0.95},
    "/v1/analytics/info-metrics": {"observations": []},
    "/v1/analytics/time-series": {"series": {}, "lag_order": 1},
    "/v1/analytics/copula": {
        "left_samples": [],
        "right_samples": [],
        "family": "gaussian",
        "tail": "upper",
    },
    "/v1/analytics/game-theory": {"payoff_matrix_row": [], "payoff_matrix_col": []},
}


class FakeAnalyticsRunConn:
    def __init__(self) -> None:
        self.rows: dict[tuple[str, str], dict[str, Any]] = {}

    async def execute(self, _query: str, *_args: Any) -> None:
        return None

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        normalized = " ".join(query.lower().split())
        if normalized.startswith("insert into rag_analytics_runs"):
            tenant_id, run_id, function_name, function_version = map(str, args[:4])
            if (tenant_id, run_id) in self.rows:
                return None
            row = {
                "tenant_id": tenant_id,
                "run_id": run_id,
                "function_name": function_name,
                "function_version": function_version,
                "input_payload": args[4],
                "result_payload": "{}",
                "status": args[5],
                "error": None,
                "metadata": args[6],
                "created_at": datetime.now(UTC),
                "completed_at": None,
            }
            self.rows[(tenant_id, run_id)] = row
            return dict(row)
        if normalized.startswith("update rag_analytics_runs"):
            tenant_id, run_id = map(str, args[:2])
            stored_row = self.rows.get((tenant_id, run_id))
            if stored_row is None or stored_row["status"] != "running":
                return None
            active_row = stored_row
            active_row.update(
                {
                    "result_payload": args[2],
                    "status": args[3],
                    "error": args[4],
                    "metadata": args[5],
                    "completed_at": datetime.now(UTC),
                }
            )
            return dict(active_row)
        if normalized.startswith("select") and "from rag_analytics_runs" in normalized:
            selected_row = self.rows.get((str(args[0]), str(args[1])))
            return dict(selected_row) if selected_row else None
        return None

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        if "rag_runtime_config_overrides" in query:
            return []
        rows = [dict(row) for (tenant, _), row in self.rows.items() if tenant == str(args[0])]
        if "function_name = $2" in query:
            rows = [row for row in rows if row["function_name"] == args[1]]
        return rows[: int(args[-1])]


class FakeAnalyticsRunPool:
    def __init__(self) -> None:
        self.conn = FakeAnalyticsRunConn()

    @asynccontextmanager
    async def acquire(self):
        yield self.conn


@contextmanager
def _fake_analytics_db(main: ModuleType):
    pool = FakeAnalyticsRunPool()
    cast(Any, main)._db_pool = pool
    try:
        yield pool
    finally:
        cast(Any, main)._db_pool = None


def test_legacy_analytics_endpoints_return_truthful_non_durable_contract_without_db() -> None:
    main = _load_dashboard_main()
    client = TestClient(main.app)

    for endpoint, payload in HAPPY_PAYLOADS.items():
        legacy_endpoint = endpoint.replace("/v1/analytics/", "/analytics/")
        response = client.post(legacy_endpoint, json=payload)
        assert response.status_code == 200, (legacy_endpoint, response.text)
        body = response.json()
        assert body["engine"] == endpoint.rsplit("/", 1)[-1]
        assert body["status"] in {"ok", "degraded"}
        assert isinstance(body["degraded"], bool)
        assert body["source"]
        assert body["inputs"]
        assert isinstance(body["result"], dict)
        assert isinstance(body["warnings"], list)
        assert body["function_version"] == "v1"
        assert body["analytics_run"]["status"] == "not_persisted"
        assert body["analytics_run"]["persisted"] is False


def test_v1_analytics_requires_durable_store_before_executing_engine(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    client = TestClient(main.app, raise_server_exceptions=False)
    called = False

    async def forbidden_engine(_body: Any) -> dict[str, Any]:
        nonlocal called
        called = True
        raise AssertionError("engine must not run when /v1 analytics persistence is unavailable")

    monkeypatch.setattr(main, "_analytics_monte_carlo", forbidden_engine)
    response = client.post(
        "/v1/analytics/monte-carlo",
        json=HAPPY_PAYLOADS["/v1/analytics/monte-carlo"],
        headers={"X-Tenant-ID": "tenant-a", "X-Subject-Tenants": "tenant-a"},
    )

    assert response.status_code == 503
    assert response.json()["detail"]["reason"] == "analytics_persistence_unavailable"
    assert called is False


def test_visible_analytics_endpoint_persists_durable_run_when_db_pool_is_available() -> None:
    main = _load_dashboard_main()
    pool = FakeAnalyticsRunPool()
    cast(Any, main)._db_pool = pool
    client = TestClient(main.app)

    try:
        response = client.post(
            "/v1/analytics/monte-carlo",
            json=HAPPY_PAYLOADS["/v1/analytics/monte-carlo"],
            headers={"X-Tenant-ID": "analytics-api-tenant", "X-Analytics-Run-ID": "api-run-1"},
        )
    finally:
        cast(Any, main)._db_pool = None

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["analytics_run"] == {
        "run_id": "api-run-1",
        "function_name": "monte-carlo",
        "function_version": "v1",
        "status": "completed",
        "persisted": True,
    }
    persisted = pool.conn.rows[("analytics-api-tenant", "api-run-1")]
    assert persisted["function_version"] == "v1"
    assert persisted["status"] == "completed"
    assert persisted["completed_at"] is not None


def test_configured_analytics_uses_flag_only_tenant_config_without_provider_hydration(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = FakeAnalyticsRunPool()
    cast(Any, main)._db_pool = pool
    main.app.state.allow_header_auth_fallback = True
    seen_provider_kinds: list[tuple[str, ...] | None] = []

    async def fake_effective_config(
        _pool: Any, _tenant_id: str, *, provider_kinds: tuple[str, ...] | None = None
    ) -> RAGConfig:
        seen_provider_kinds.append(provider_kinds)
        if provider_kinds != ():
            raise AssertionError(
                "pure analytics routes must explicitly avoid unrelated provider profile hydration"
            )
        return RAGConfig(  # type: ignore[call-arg]  # BaseSettings accepts _env_file at runtime.
            _env_file=None,
            rag_config_toml_path="",
            rag_brier_calibration_enabled=True,
            rag_evidence_chain_confidence_enabled=True,
            rag_llm_provider="stale-unrelated-provider",
        )

    monkeypatch.setattr(main, "_effective_tenant_config", fake_effective_config)
    client = TestClient(main.app, raise_server_exceptions=False)

    try:
        brier = client.post(
            "/v1/analytics/brier-calibration",
            json={"agent_predictions": {"agent-a": [0.8, 0.2]}, "outcomes": [1, 0]},
            headers={
                "X-Tenant-ID": "tenant-a",
                "X-Subject-Tenants": "tenant-a",
                "X-Analytics-Run-ID": "brier-flag-only-config",
            },
        )
        chain = client.post(
            "/v1/analytics/evidence-chain-confidence",
            json={
                "root_id": "claim-a",
                "target_id": "claim-b",
                "hops": [
                    {
                        "source_id": "claim-a",
                        "target_id": "claim-b",
                        "confidence": 0.9,
                        "sequence": 0,
                    }
                ],
            },
            headers={
                "X-Tenant-ID": "tenant-a",
                "X-Subject-Tenants": "tenant-a",
                "X-Analytics-Run-ID": "chain-flag-only-config",
            },
        )
    finally:
        cast(Any, main)._db_pool = None
        main.app.state.allow_header_auth_fallback = False

    assert brier.status_code == 200, brier.text
    assert chain.status_code == 200, chain.text
    assert seen_provider_kinds == [(), ()]
    assert brier.json()["analytics_run"]["persisted"] is True
    assert chain.json()["analytics_run"]["persisted"] is True


def test_evidence_chain_confidence_endpoint_uses_tenant_config_and_persists() -> None:
    main = _load_dashboard_main()
    pool = FakeAnalyticsRunPool()
    cast(Any, main)._db_pool = pool
    main.app.state.allow_header_auth_fallback = True
    cast(Any, main).get_settings = lambda: cast(Any, RAGConfig)(
        _env_file=None,
        rag_config_toml_path="",
        default_tenant_id="default",
        rag_evidence_chain_confidence_enabled=True,
    )
    client = TestClient(main.app)

    try:
        response = client.post(
            "/v1/analytics/evidence-chain-confidence",
            headers={
                "X-Tenant-ID": "analytics-api-tenant",
                "X-Subject-Tenants": "analytics-api-tenant",
                "X-Subject-ID": "alice",
                "X-Analytics-Run-ID": "chain-run-1",
            },
            json={
                "root_id": "claim-a",
                "target_id": "claim-c",
                "hops": [
                    {
                        "source_id": "claim-a",
                        "target_id": "claim-b",
                        "relation_type": "supports",
                        "confidence": 0.9,
                        "evidence_id": "ev-1",
                        "sequence": 0,
                    },
                    {
                        "source_id": "claim-b",
                        "target_id": "claim-c",
                        "relation_type": "supports",
                        "confidence": 0.8,
                        "evidence_id": "ev-2",
                        "sequence": 1,
                    },
                ],
                "per_hop_decay": 0.85,
            },
        )
    finally:
        cast(Any, main)._db_pool = None
        main.app.state.allow_header_auth_fallback = False

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["engine"] == "evidence-chain-confidence"
    assert body["inputs"]["tenant_id"] == "analytics-api-tenant"
    assert body["result"]["final_confidence"] == 0.5202
    assert body["result"]["evidence_chain_contract"] == "evidence-chain-confidence/v1"
    assert body["analytics_run"]["persisted"] is True
    persisted = pool.conn.rows[("analytics-api-tenant", "chain-run-1")]
    assert persisted["status"] == "completed"


def test_brier_calibration_endpoint_uses_effective_config_and_reports_422() -> None:
    main = _load_dashboard_main()
    main.app.state.allow_header_auth_fallback = True
    cast(Any, main).get_settings = lambda: cast(Any, RAGConfig)(
        _env_file=None,
        rag_config_toml_path="",
        default_tenant_id="default",
        rag_brier_calibration_enabled=True,
    )
    client = TestClient(main.app)

    try:
        with _fake_analytics_db(main):
            valid = client.post(
                "/v1/analytics/brier-calibration",
                headers={"X-Tenant-ID": "tenant-a", "X-Subject-Tenants": "tenant-a"},
                json={
                    "agent_predictions": {"agent-a": [0.8, 0.2], "agent-b": [0.6, 0.4]},
                    "outcomes": [1, 0],
                    "historical_data": {
                        "2026-01": {"agent-a": [0.8, 0.2], "agent-b": [0.6, 0.4]},
                        "2026-02": {"agent-a": [0.9, 0.1], "agent-b": [0.55, 0.45]},
                    },
                    "monthly_outcomes": {"2026-01": [1, 0], "2026-02": [1, 0]},
                },
            )
            invalid = client.post(
                "/v1/analytics/brier-calibration",
                headers={"X-Tenant-ID": "tenant-a", "X-Subject-Tenants": "tenant-a"},
                json={"agent_predictions": {"agent-a": [1.2]}, "outcomes": [1]},
            )
    finally:
        main.app.state.allow_header_auth_fallback = False

    assert valid.status_code == 200, valid.text
    body = valid.json()
    assert body["engine"] == "brier-calibration"
    assert round(body["result"]["agent_scores"]["agent-a"], 2) == 0.04
    assert body["result"]["guardrails"]["threshold"] == 0.2
    assert body["result"]["correction_multipliers"]["agent-a"]["agent_id"] == "agent-a"
    assert body["result"]["monthly_evolution"]["windows"][0]["window_label"] == "2026-01"
    reports = body["result"]["bias_system"]["reports"]
    assert reports[0]["agent_id"] == "agent-a"
    assert reports[-1]["agent_id"] == "contrarian"
    assert reports[-1]["weights"]["locked"] is True
    assert reports[-1]["shown"] is True
    assert invalid.status_code == 422
    assert invalid.json()["detail"]["reason"] == "invalid_brier_calibration_input"


def test_analytics_history_preserves_run_and_uses_authorized_tenant() -> None:
    main = _load_dashboard_main()
    pool = FakeAnalyticsRunPool()
    cast(Any, main)._db_pool = pool
    main.app.state.allow_header_auth_fallback = True
    client = TestClient(main.app)
    headers = {
        "X-Tenant-ID": "tenant-a",
        "X-Subject-Tenants": "tenant-a",
        "X-Analytics-Run-ID": "history-run",
    }
    cast(Any, main)._policy_service = TenantPolicyService()
    try:
        result = client.post(
            "/v1/analytics/monte-carlo",
            json=HAPPY_PAYLOADS["/v1/analytics/monte-carlo"],
            headers=headers,
        )
        assert result.status_code == 200
        stored = client.get("/v1/analytics/runs/history-run", headers=headers)
        assert stored.status_code == 200
        assert stored.json()["response"]["result"] == result.json()["result"]
        duplicate = client.post(
            "/v1/analytics/monte-carlo",
            json={**HAPPY_PAYLOADS["/v1/analytics/monte-carlo"], "seed": 999},
            headers=headers,
        )
        assert duplicate.status_code == 409
        assert duplicate.json()["detail"]["reason"] == "analytics_run_id_conflict"
        assert client.get("/v1/analytics/runs/history-run", headers=headers).json() == stored.json()
        listing = client.get("/v1/analytics/runs?function_name=monte-carlo", headers=headers)
        assert listing.status_code == 200
        assert [run["run_id"] for run in listing.json()["runs"]] == ["history-run"]
        other = {"X-Tenant-ID": "tenant-b", "X-Subject-Tenants": "tenant-b"}
        assert client.get("/v1/analytics/runs/history-run", headers=other).status_code == 404
        assert client.get("/v1/analytics/runs", headers=other).json()["runs"] == []
        denied = {"X-Tenant-ID": "tenant-b", "X-Subject-Tenants": "tenant-a"}
        assert client.get("/v1/analytics/runs", headers=denied).status_code == 403
    finally:
        cast(Any, main)._db_pool = None
        main.app.state.allow_header_auth_fallback = False


def test_new_analytics_capabilities_fail_closed_when_flag_disabled() -> None:
    main = _load_dashboard_main()
    main.app.state.allow_header_auth_fallback = True
    cast(Any, main).get_settings = lambda: cast(Any, RAGConfig)(
        _env_file=None, rag_config_toml_path="", default_tenant_id="default"
    )
    client = TestClient(main.app)

    try:
        with _fake_analytics_db(main):
            chain = client.post(
                "/v1/analytics/evidence-chain-confidence",
                headers={"X-Tenant-ID": "tenant-a", "X-Subject-Tenants": "tenant-a"},
                json={"root_id": "a", "target_id": "a", "hops": []},
            )
            brier = client.post(
                "/v1/analytics/brier-calibration",
                headers={"X-Tenant-ID": "tenant-a", "X-Subject-Tenants": "tenant-a"},
                json={"agent_predictions": {"agent-a": [0.8]}, "outcomes": [1]},
            )
    finally:
        main.app.state.allow_header_auth_fallback = False

    assert chain.status_code == 409
    assert chain.json()["detail"]["flag"] == "rag_evidence_chain_confidence_enabled"
    assert brier.status_code == 409
    assert brier.json()["detail"]["flag"] == "rag_brier_calibration_enabled"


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


def test_analytics_routes_return_422_for_no_data_inputs() -> None:
    main = _load_dashboard_main()
    client = TestClient(main.app)

    with _fake_analytics_db(main):
        for endpoint, payload in INVALID_NO_DATA_PAYLOADS.items():
            response = client.post(endpoint, json=payload)
            assert response.status_code == 422, (endpoint, response.text)
            detail = response.json()["detail"]
            assert detail["reason"].startswith("invalid_")
            assert detail["reason"].endswith("_input")
            assert detail["message"]


def test_invalid_analytics_input_persists_failed_run_without_outputs() -> None:
    main = _load_dashboard_main()
    pool = FakeAnalyticsRunPool()
    cast(Any, main)._db_pool = pool
    main.app.state.allow_header_auth_fallback = True
    client = TestClient(main.app)

    try:
        response = client.post(
            "/v1/analytics/tail-risk",
            headers={
                "X-Tenant-ID": "analytics-api-tenant",
                "X-Subject-Tenants": "analytics-api-tenant",
                "X-Analytics-Run-ID": "invalid-tail-risk-run",
            },
            json=INVALID_NO_DATA_PAYLOADS["/v1/analytics/tail-risk"],
        )
    finally:
        cast(Any, main)._db_pool = None
        main.app.state.allow_header_auth_fallback = False

    assert response.status_code == 422, response.text
    assert response.json()["detail"]["reason"] == "invalid_tail_risk_input"
    persisted = pool.conn.rows[("analytics-api-tenant", "invalid-tail-risk-run")]
    assert persisted["status"] == "failed"
    assert persisted["result_payload"] == "{}"
    assert persisted["completed_at"] is not None
    assert "invalid_tail_risk_input" in persisted["error"]


def test_copula_tail_both_is_valid_and_not_degraded() -> None:
    main = _load_dashboard_main()
    client = TestClient(main.app)
    payload = {**HAPPY_PAYLOADS["/v1/analytics/copula"], "tail": "both"}

    with _fake_analytics_db(main):
        response = client.post("/v1/analytics/copula", json=payload)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "ok"
    assert body["degraded"] is False
    assert set(body["result"]) == {"upper", "lower", "external_services_used"}


def test_causal_query_rejects_malformed_or_conflicting_inline_evidence() -> None:
    main = _load_dashboard_main()
    client = TestClient(main.app)
    endpoint = "/v1/analytics/causal"
    with _fake_analytics_db(main):
        for query in (
            "P(Cancer | Smoking)",
            "P(Cancer | Smoking=)",
            "P(Cancer | =Yes)",
            "P(Cancer | Smoking=Yes=No)",
            "P(Cancer | Smoking=Yes, Smoking=No)",
            "P(Cancer | Smoking=Yes,)",
            "P(Cancer |)",
            "P(Cancer | Smoking=Yes",
            "P()",
        ):
            response = client.post(endpoint, json={**HAPPY_PAYLOADS[endpoint], "query": query})
            assert response.status_code == 422, (query, response.text)
            assert response.json()["detail"]["reason"] == "invalid_causal_input"


def test_causal_query_preserves_valid_conditional_and_bare_variable_forms() -> None:
    main = _load_dashboard_main()
    client = TestClient(main.app)
    endpoint = "/v1/analytics/causal"
    with _fake_analytics_db(main):
        for query in ("Cancer", "P(Cancer)", "P(Cancer | Smoking=Yes)"):
            response = client.post(endpoint, json={**HAPPY_PAYLOADS[endpoint], "query": query})
            assert response.status_code == 200, (query, response.text)
            assert response.json()["status"] == "ok"


def test_game_theory_api_rejects_non_finite_json_number_without_success_output() -> None:
    main = _load_dashboard_main()
    pool = FakeAnalyticsRunPool()
    cast(Any, main)._db_pool = pool
    main.app.state.allow_header_auth_fallback = True
    client = TestClient(main.app)

    try:
        response = client.post(
            "/v1/analytics/game-theory",
            content=b'{"payoff_matrix_row":[[1e999]],"payoff_matrix_col":[[1.0]]}',
            headers={
                "content-type": "application/json",
                "X-Tenant-ID": "tenant-a",
                "X-Subject-Tenants": "tenant-a",
                "X-Analytics-Run-ID": "game-nonfinite-json",
            },
        )
    finally:
        cast(Any, main)._db_pool = None
        main.app.state.allow_header_auth_fallback = False

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["reason"] == "invalid_game_theory_input"
    persisted = pool.conn.rows[("tenant-a", "game-nonfinite-json")]
    assert persisted["function_name"] == "game-theory"
    assert persisted["status"] == "failed"
    assert persisted["result_payload"] == "{}"


def test_brier_flag_disabled_still_fails_closed_with_durable_failed_run() -> None:
    main = _load_dashboard_main()
    pool = FakeAnalyticsRunPool()
    cast(Any, main)._db_pool = pool
    main.app.state.allow_header_auth_fallback = True
    cast(Any, main).get_settings = lambda: cast(Any, RAGConfig)(
        _env_file=None,
        rag_config_toml_path="",
        default_tenant_id="default",
        rag_brier_calibration_enabled=False,
    )
    client = TestClient(main.app)

    try:
        response = client.post(
            "/v1/analytics/brier-calibration",
            json={"agent_predictions": {"agent-a": [0.8]}, "outcomes": [1]},
            headers={
                "X-Tenant-ID": "tenant-a",
                "X-Subject-Tenants": "tenant-a",
                "X-Analytics-Run-ID": "brier-disabled-json",
            },
        )
    finally:
        cast(Any, main)._db_pool = None
        main.app.state.allow_header_auth_fallback = False

    assert response.status_code == 409
    assert response.json()["detail"]["flag"] == "rag_brier_calibration_enabled"
    persisted = pool.conn.rows[("tenant-a", "brier-disabled-json")]
    assert persisted["function_name"] == "brier-calibration"
    assert persisted["status"] == "failed"
    assert persisted["result_payload"] == "{}"


def test_monte_carlo_api_rejects_boolean_integer_fields() -> None:
    main = _load_dashboard_main()
    client = TestClient(main.app, raise_server_exceptions=False)
    base_payload: dict[str, object] = {
        "initial_value": 1.0,
        "drift": 0.05,
        "volatility": 0.2,
        "time_horizon": 1.0,
        "steps": 2,
        "path_count": 5,
        "seed": 42,
        "confidence_level": 0.95,
        "histogram_bins": 5,
    }
    for field in ("steps", "path_count", "histogram_bins", "seed"):
        payload = dict(base_payload)
        payload[field] = True
        response = client.post(
            "/v1/analytics/monte-carlo",
            json=payload,
            headers={"x-tenant-id": "tenant-a", "x-user-id": "user-a"},
        )
        assert response.status_code == 422


def test_monte_carlo_api_rejects_negative_seed_as_validation_error() -> None:
    main = _load_dashboard_main()
    client = TestClient(main.app, raise_server_exceptions=False)
    response = client.post(
        "/v1/analytics/monte-carlo",
        json={
            "initial_value": 1.0,
            "drift": 0.05,
            "volatility": 0.2,
            "time_horizon": 1.0,
            "steps": 2,
            "path_count": 5,
            "seed": -1,
            "confidence_level": 0.95,
            "histogram_bins": 5,
        },
        headers={"x-tenant-id": "tenant-a", "x-user-id": "user-a"},
    )
    assert response.status_code == 422


def test_game_theory_api_rejects_boolean_payoff_values() -> None:
    main = _load_dashboard_main()
    client = TestClient(main.app, raise_server_exceptions=False)
    response = client.post(
        "/v1/analytics/game-theory",
        json={"payoff_matrix_row": [[True]], "payoff_matrix_col": [[1.0]]},
        headers={"x-tenant-id": "tenant-a", "x-user-id": "user-a"},
    )
    assert response.status_code == 422

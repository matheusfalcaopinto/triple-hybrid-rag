from __future__ import annotations

import copy
from dataclasses import replace
from typing import Any
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from triple_hybrid_rag.api.web_monitoring import (
    WEB_MONITORING_WORKFLOW,
    AuthorizedWebMonitoringContext,
    ChangedetectionProfile,
    build_web_monitoring_router,
    configured_changedetection_profiles,
)
from triple_hybrid_rag.config import RAGConfig, validate_runtime_config_overrides
from triple_hybrid_rag.ingestion.feed_coordinator import InMemoryFeedStateRepository
from triple_hybrid_rag.web.institutional_monitor import InstitutionalMonitor
from triple_hybrid_rag.workflows import (
    LocalDBWorkflowRunner,
    WorkflowDefinition,
    WorkflowJobState,
    WorkflowJobStore,
    WorkflowStep,
)


class Store(WorkflowJobStore):
    def __init__(self) -> None:
        self.states: dict[tuple[str, str], WorkflowJobState] = {}

    async def get(self, job_id: str, *, tenant_id: str | None = None) -> WorkflowJobState | None:
        return copy.deepcopy(self.states.get((tenant_id or "", job_id)))

    async def save(self, state: WorkflowJobState) -> None:
        self.states[(state.tenant_id, state.job_id)] = copy.deepcopy(state)

    async def find_by_idempotency_key(
        self, *, tenant_id: str, workflow_name: str, idempotency_key: str
    ) -> WorkflowJobState | None:
        for (tenant, _job_id), state in self.states.items():
            if (
                tenant == tenant_id
                and state.workflow_name == workflow_name
                and state.metadata.get("idempotency_key") == idempotency_key
            ):
                found = copy.deepcopy(state)
                found.claimed_existing = True
                return found
        return None

    async def list_by_workflow(
        self, *, tenant_id: str, workflow_name: str, limit: int
    ) -> list[WorkflowJobState]:
        states = [
            copy.deepcopy(state)
            for (tenant, _job_id), state in self.states.items()
            if tenant == tenant_id and state.workflow_name == workflow_name
        ]
        return states[:limit]


class FakeChangedetectionClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.fail = False

    async def get(self, url: str, **kwargs: Any) -> httpx.Response:
        self.calls.append({"url": url, **kwargs})
        if self.fail:
            raise RuntimeError("provider secret-token failed")
        return httpx.Response(
            200,
            json={
                "watch": {
                    "watch-1": {
                        "url": "https://example.com/page",
                        "title": "Example",
                        "last_changed": "2026-09-07T10:00:00Z",
                        "content_hash": "hash-1",
                    }
                }
            },
            request=httpx.Request("GET", url),
        )

    async def aclose(self) -> None:
        return None


def _config(**overrides: Any) -> RAGConfig:
    values = {"rag_institutional_monitor_enabled": True, **overrides}
    return RAGConfig.model_validate(values)


def _context(
    store: Store,
    state: InMemoryFeedStateRepository,
    client: FakeChangedetectionClient,
    *,
    tenant_id: str = "tenant-a",
    subject_id: str = "user-a",
    config: RAGConfig | None = None,
) -> AuthorizedWebMonitoringContext:
    def monitor_factory(**kwargs: Any) -> InstitutionalMonitor:
        return InstitutionalMonitor(
            config=kwargs["config"],
            http_client=client,
            state_repository=kwargs["state_repository"],
            tenant_id=kwargs["tenant_id"],
            allowed_netlocs=kwargs["allowed_netlocs"],
        )

    return AuthorizedWebMonitoringContext(
        config=config or _config(),
        tenant_id=tenant_id,
        subject_id=subject_id,
        runner=LocalDBWorkflowRunner(
            job_store=store,
            definitions=[WorkflowDefinition(WEB_MONITORING_WORKFLOW, (WorkflowStep("poll"),))],
        ),
        state_repository=state,
        monitor_factory=monitor_factory,
        changedetection_profiles={
            "local-cd": ChangedetectionProfile(
                profile_id="local-cd",
                base_url="https://changedetection.example",
                api_key="secret-token-value",
            )
        },
    )


def _client(context: AuthorizedWebMonitoringContext) -> TestClient:
    app = FastAPI()
    app.include_router(build_web_monitoring_router(lambda request: context))
    return TestClient(app)


def test_changedetection_create_read_list_status_persists_and_redacts_profile_secret() -> None:
    store, state, http_client = Store(), InMemoryFeedStateRepository(), FakeChangedetectionClient()
    ctx = _context(store, state, http_client)
    run_id = str(uuid4())
    client = _client(ctx)

    status = client.get("/v1/web/monitoring/changedetection/status")
    assert status.status_code == 200
    assert status.json()["enabled"] is True
    assert status.json()["profiles"] == ["local-cd"]

    response = client.post(
        "/v1/web/monitoring/changedetection",
        json={"profile_id": "local-cd", "limit": 5, "run_id": run_id},
    )
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["status"] == "completed"
    result = body["result"]
    assert result["tenant_id"] == "tenant-a"
    assert result["subject_id"] == "user-a"
    assert result["source"] == "changedetection"
    assert result["profile_id"] == "local-cd"
    assert result["accepted"] == 1
    assert result["cursor"] == "2026-09-07T10:00:00Z"
    assert result["watches"] == [
        {
            "watch_id": "watch-1",
            "url": "https://example.com/page",
            "title": "Example",
            "last_changed": "2026-09-07T10:00:00Z",
            "last_checked": "",
            "content_hash": "hash-1",
        }
    ]
    assert "secret-token-value" not in response.text
    assert http_client.calls[0]["headers"]["x-api-key"] == "secret-token-value"

    stored = store.states[("tenant-a", run_id)]
    assert "secret-token-value" not in str(stored.payload)
    assert client.get(f"/v1/web/monitoring/changedetection/{run_id}").json() == body
    listed = client.get("/v1/web/monitoring/changedetection").json()
    assert listed["runs"] == [body]

    replay = client.post(
        "/v1/web/monitoring/changedetection",
        json={"profile_id": "local-cd", "limit": 5, "run_id": run_id},
    )
    assert replay.status_code == 201
    assert replay.json() == body
    assert len(http_client.calls) == 1


def test_changedetection_rejects_foreign_workflow_run_id_without_provider() -> None:
    store, state, http_client = Store(), InMemoryFeedStateRepository(), FakeChangedetectionClient()
    run_id = str(uuid4())
    store.states[("tenant-a", run_id)] = WorkflowJobState(
        job_id=run_id,
        tenant_id="tenant-a",
        workflow_name="other_workflow",
        payload={"foreign": True},
        metadata={},
    )

    response = _client(_context(store, state, http_client)).post(
        "/v1/web/monitoring/changedetection",
        json={"profile_id": "local-cd", "limit": 5, "run_id": run_id},
    )

    assert response.status_code == 409
    assert response.json()["detail"] == {
        "reason": "job_id_conflict",
        "job_id": run_id,
        "workflow_name": "other_workflow",
    }
    assert http_client.calls == []
    assert store.states[("tenant-a", run_id)].workflow_name == "other_workflow"


def test_changedetection_new_run_reuses_persisted_cursor_and_deduplicates() -> None:
    store, state, http_client = Store(), InMemoryFeedStateRepository(), FakeChangedetectionClient()
    ctx = _context(store, state, http_client)
    client = _client(ctx)

    first = client.post(
        "/v1/web/monitoring/changedetection",
        json={"profile_id": "local-cd", "run_id": str(uuid4())},
    )
    second = client.post(
        "/v1/web/monitoring/changedetection",
        json={"profile_id": "local-cd", "run_id": str(uuid4())},
    )

    assert first.status_code == 201
    assert second.status_code == 201
    assert first.json()["result"]["accepted"] == 1
    assert second.json()["result"]["accepted"] == 0
    assert second.json()["result"]["duplicate"] == 1
    assert http_client.calls[1]["params"]["since"] == "2026-09-07T10:00:00Z"


def test_configured_profiles_are_tenant_bound_and_server_only() -> None:
    config = _config(
        rag_changedetection_profiles_secret={
            "local-a": {
                "tenant_id": "tenant-a",
                "base_url": "http://127.0.0.1:5055",
                "api_key": "synthetic-credential",
                "allow_private_endpoint": True,
            },
            "remote-b": {"tenant_id": "tenant-b", "base_url": "https://example.org"},
        }
    )
    profiles = configured_changedetection_profiles(config, tenant_id="tenant-a")
    assert set(profiles) == {"local-a"}
    assert profiles["local-a"].allowed_netlocs == ("127.0.0.1:5055",)
    assert configured_changedetection_profiles(config, tenant_id="tenant-c") == {}
    updates, validation = validate_runtime_config_overrides(
        config, {"rag_changedetection_profiles_secret": {}}
    )
    assert not updates
    assert validation.rejected_keys == ("rag_changedetection_profiles_secret",)


def test_failed_monitoring_run_resumes_after_provider_recovers() -> None:
    store, state, http_client = Store(), InMemoryFeedStateRepository(), FakeChangedetectionClient()
    context = _context(store, state, http_client)
    run_id = str(uuid4())
    http_client.fail = True
    first = _client(context).post(
        "/v1/web/monitoring/changedetection",
        json={"profile_id": "local-cd", "run_id": run_id},
    )
    assert first.status_code == 503
    http_client.fail = False
    resumed = _client(context).post(f"/v1/web/monitoring/changedetection/{run_id}/resume")
    assert resumed.status_code == 200, resumed.text
    assert resumed.json()["result"]["accepted"] == 1
    assert len(http_client.calls) == 2
    foreign = _client(replace(context, subject_id="other-user"))
    assert foreign.post(f"/v1/web/monitoring/changedetection/{run_id}/resume").status_code == 404


def test_monitoring_resume_rejects_changed_configuration_before_http() -> None:
    store, state, http_client = Store(), InMemoryFeedStateRepository(), FakeChangedetectionClient()
    context = _context(store, state, http_client)
    run_id = str(uuid4())
    _client(context).post(
        "/v1/web/monitoring/changedetection",
        json={"profile_id": "local-cd", "run_id": run_id},
    )
    changed = replace(context, config=_config(rag_institutional_monitor_check_interval_seconds=42))
    response = _client(changed).post(f"/v1/web/monitoring/changedetection/{run_id}/resume")
    assert response.status_code == 409
    assert len(http_client.calls) == 1


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"base_url": "ftp://changedetection.example"},
        {"base_url": "https://user:secret@changedetection.example"},
        {"base_url": "https://example.org", "profile_id": "local-cd"},
        {"profile_id": "missing"},
        {"profile_id": "local-cd", "api_key": "client-secret"},
    ],
)
def test_changedetection_invalid_input_and_unknown_profile_fail_before_http(
    payload: dict[str, Any],
) -> None:
    store, state, http_client = Store(), InMemoryFeedStateRepository(), FakeChangedetectionClient()
    ctx = _context(store, state, http_client)

    response = _client(ctx).post("/v1/web/monitoring/changedetection", json=payload)

    assert response.status_code in {404, 422}
    assert not http_client.calls
    assert "client-secret" not in response.text


def test_changedetection_disabled_flag_blocks_before_http() -> None:
    store, state, http_client = Store(), InMemoryFeedStateRepository(), FakeChangedetectionClient()
    ctx = _context(
        store,
        state,
        http_client,
        config=_config(rag_institutional_monitor_enabled=False),
    )

    response = _client(ctx).post(
        "/v1/web/monitoring/changedetection",
        json={"profile_id": "local-cd"},
    )

    assert response.status_code == 403
    assert not http_client.calls


def test_changedetection_run_isolated_by_tenant_and_subject() -> None:
    store, state, http_client = Store(), InMemoryFeedStateRepository(), FakeChangedetectionClient()
    ctx = _context(store, state, http_client)
    run_id = str(uuid4())
    created = _client(ctx).post(
        "/v1/web/monitoring/changedetection",
        json={"profile_id": "local-cd", "run_id": run_id},
    )
    assert created.status_code == 201

    assert (
        _client(replace(ctx, subject_id="user-b"))
        .get(f"/v1/web/monitoring/changedetection/{run_id}")
        .status_code
        == 404
    )
    assert (
        _client(replace(ctx, tenant_id="tenant-b"))
        .get(f"/v1/web/monitoring/changedetection/{run_id}")
        .status_code
        == 404
    )
    assert (
        _client(replace(ctx, subject_id="user-b"))
        .get("/v1/web/monitoring/changedetection")
        .json()["runs"]
        == []
    )


def test_changedetection_provider_failure_is_terminal_and_redacted() -> None:
    store, state, http_client = Store(), InMemoryFeedStateRepository(), FakeChangedetectionClient()
    http_client.fail = True
    ctx = _context(store, state, http_client)

    response = _client(ctx).post(
        "/v1/web/monitoring/changedetection",
        json={"profile_id": "local-cd"},
    )

    assert response.status_code == 503
    assert response.json()["detail"]["status"] == "failed"
    assert response.json()["detail"]["error"] == "redacted_error"
    assert "secret-token" not in response.text

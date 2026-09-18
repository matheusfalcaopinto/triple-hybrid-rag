from __future__ import annotations

import copy
from dataclasses import replace
from typing import Any, cast
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from triple_hybrid_rag.api.web import WEB_WORKFLOW, AuthorizedWebContext, build_web_router
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.contracts import WebSearchResult
from triple_hybrid_rag.web.fetcher import WebPageResult
from triple_hybrid_rag.web_search import DisabledWebSearchProvider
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
                return copy.deepcopy(state)
        return None


class Search:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.closed = 0
        self.fail = False
        self.url = "https://example.test/source"

    async def search(self, query: str, *, tenant_id: str, top_k: int) -> list[WebSearchResult]:
        self.calls.append(tenant_id)
        if self.fail:
            raise RuntimeError("provider unavailable")
        return [
            WebSearchResult(
                "result",
                "title",
                self.url,
                query,
                "synthetic",
                tenant_id=tenant_id,
            )
        ]

    async def close(self) -> None:
        self.closed += 1


def context(store: Store, provider: Search) -> AuthorizedWebContext:
    config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_config_toml_path="",
        rag_web_search_enabled=True,
        rag_web_fetch_enabled=True,
    )
    return AuthorizedWebContext(
        config=config,
        tenant_id="tenant-a",
        subject_id="user-a",
        runner=LocalDBWorkflowRunner(
            job_store=store,
            definitions=[WorkflowDefinition(WEB_WORKFLOW, (WorkflowStep("execute"),))],
        ),
        search_factory=lambda **kwargs: provider,
    )


def client(context: AuthorizedWebContext) -> TestClient:
    app = FastAPI()
    app.include_router(build_web_router(lambda request: context))
    return TestClient(app)


def test_search_persists_results_reopens_without_network_and_isolates_subjects() -> None:
    store, provider = Store(), Search()
    ctx = context(store, provider)
    run_id = str(uuid4())
    body = {"query": "alpha", "run_id": run_id}
    response = client(ctx).post("/v1/web/search", json=body)
    assert response.status_code == 201, response.text
    assert response.json()["result"]["results"][0]["url"] == "https://example.test/source"
    assert provider.calls == ["tenant-a"] and provider.closed == 1
    assert client(ctx).post("/v1/web/search", json=body).json()["status"] == "completed"
    assert client(ctx).get(f"/v1/web/runs/{run_id}").json()["result"] == response.json()["result"]
    assert provider.calls == ["tenant-a"]
    assert (
        client(replace(ctx, subject_id="user-b")).get(f"/v1/web/runs/{run_id}").status_code == 404
    )
    assert (
        client(replace(ctx, tenant_id="tenant-b")).get(f"/v1/web/runs/{run_id}").status_code == 404
    )
    assert client(ctx).post("/v1/web/search", json={**body, "query": "other"}).status_code == 409


def test_search_rejects_foreign_workflow_run_id_without_provider() -> None:
    store, provider = Store(), Search()
    run_id = str(uuid4())
    store.states[("tenant-a", run_id)] = WorkflowJobState(
        job_id=run_id,
        tenant_id="tenant-a",
        workflow_name="other_workflow",
        payload={"foreign": True},
        metadata={},
    )

    response = client(context(store, provider)).post(
        "/v1/web/search", json={"query": "alpha", "run_id": run_id}
    )

    assert response.status_code == 409
    assert response.json()["detail"] == {
        "reason": "job_id_conflict",
        "job_id": run_id,
        "workflow_name": "other_workflow",
    }
    assert provider.calls == []
    assert store.states[("tenant-a", run_id)].workflow_name == "other_workflow"


def test_invalid_input_disabled_feature_and_client_authority_fail_before_provider() -> None:
    provider = Search()
    ctx = context(Store(), provider)
    for body in (
        {"query": ""},
        {"query": "alpha", "tenant_id": "tenant-b"},
        {"query": "alpha", "top_k": 11},
    ):
        assert client(ctx).post("/v1/web/search", json=body).status_code == 422
    disabled = replace(ctx, config=ctx.config.model_copy(update={"rag_web_search_enabled": False}))
    assert client(disabled).post("/v1/web/search", json={"query": "alpha"}).status_code == 403
    assert not provider.calls


def test_failed_provider_closes_and_resumes_from_durable_request() -> None:
    provider = Search()
    provider.fail = True
    ctx = context(Store(), provider)
    run_id = str(uuid4())
    failed = client(ctx).post("/v1/web/search", json={"query": "alpha", "run_id": run_id})
    assert failed.status_code == 503
    assert provider.closed == 1
    provider.fail = False
    resumed = client(ctx).post(f"/v1/web/runs/{run_id}/resume")
    assert resumed.status_code == 200, resumed.text
    assert resumed.json()["status"] == "completed"
    changed = replace(ctx, config=ctx.config.model_copy(update={"rag_web_search_result_cap": 3}))
    assert client(changed).post(f"/v1/web/runs/{run_id}/resume").status_code == 409


def test_fetch_preserves_source_and_text_and_does_not_expose_raw_html() -> None:
    class Fetcher:
        async def fetch(self, url: str) -> WebPageResult:
            return WebPageResult(url, "Title", "Extracted text", "<script>html</script>", "test")

    ctx = replace(context(Store(), Search()), fetcher_factory=lambda **kwargs: Fetcher())
    response = client(ctx).post("/v1/web/fetch", json={"url": "https://example.test/source"})
    assert response.status_code == 201, response.text
    output = response.json()["result"]
    assert output["url"] == "https://example.test/source"
    assert output["text_content"] == "Extracted text"
    assert "html_content" not in output


@pytest.mark.parametrize(
    ("settings", "url", "expected_status"),
    [
        ({"rag_web_search_blocked_hosts": "example.test"}, "https://example.test/source", 503),
        ({"rag_web_search_allowed_hosts": "allowed.test"}, "https://example.test/source", 503),
        ({"rag_web_search_allow_http": False}, "http://example.test/source", 503),
        ({"rag_web_search_allow_http": True}, "http://example.test/source", 201),
    ],
)
def test_search_revalidates_provider_results_with_effective_url_policy(
    settings: dict[str, Any], url: str, expected_status: int
) -> None:
    provider = Search()
    provider.url = url
    ctx = context(Store(), provider)
    configured = replace(ctx, config=ctx.config.model_copy(update=settings))

    response = client(configured).post("/v1/web/search", json={"query": "Alpha"})

    assert response.status_code == expected_status
    assert provider.closed == 1
    if expected_status == 503:
        assert "example.test" not in response.text


def test_enabled_search_without_a_provider_is_an_explicit_dependency_error() -> None:
    ctx = replace(
        context(Store(), Search()), search_factory=lambda **kwargs: DisabledWebSearchProvider()
    )
    response = client(ctx).post("/v1/web/search", json={"query": "Alpha"})
    assert response.status_code == 503
    assert "dependency_unavailable" in response.text


@pytest.mark.parametrize("violation", ["tenant", "url", "size", "count"])
def test_provider_contract_violations_fail_and_close_provider(violation: str) -> None:
    class InvalidSearch(Search):
        async def search(self, query: str, *, tenant_id: str, top_k: int) -> list[WebSearchResult]:
            values = await super().search(query, tenant_id=tenant_id, top_k=top_k)
            if violation == "count":
                return values * (top_k + 1)
            changes: dict[str, Any] = {
                "tenant": {"tenant_id": "other"},
                "url": {"url": "https://user:secret@example.test/source"},
                "size": {"snippet": "x" * 100001},
            }[violation]
            return [replace(values[0], **changes)]

    provider = InvalidSearch()
    response = client(context(Store(), provider)).post("/v1/web/search", json={"query": "Alpha"})
    assert response.status_code == 503
    assert provider.closed == 1
    assert "secret" not in response.text

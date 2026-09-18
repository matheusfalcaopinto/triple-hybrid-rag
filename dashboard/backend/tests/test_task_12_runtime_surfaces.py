"""Task 12 dashboard runtime surface contracts."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import uuid
from datetime import datetime
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from triple_hybrid_rag.config import RAGConfig

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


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
    spec = importlib.util.spec_from_file_location("task_12_dashboard_main", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.app.state.allow_header_auth_fallback = True
    return module


class Task12Connection:
    def __init__(self, tenant_id: str = "tenant-a") -> None:
        self.tenant_id = tenant_id
        self.fetch_calls: list[tuple[Any, ...]] = []
        self.fetchrow_calls: list[tuple[Any, ...]] = []
        self.execute_calls: list[tuple[Any, ...]] = []
        self.closed = False

    async def fetchrow(self, *args: Any) -> dict[str, Any] | None:
        self.fetchrow_calls.append(args)
        sql = str(args[0]).lower()
        if "from rag_documents" in sql:
            return {
                "id": args[1],
                "tenant_id": self.tenant_id,
                "file_name": "contract.txt",
                "file_path": None,
                "collection": "general",
                "title": "Contract Doc",
                "ingestion_status": "completed",
                "created_at": datetime(2026, 6, 3, 12, 0, 0),
                "updated_at": datetime(2026, 6, 3, 12, 1, 0),
            }
        if "from rag_entities" in sql:
            return {
                "id": args[1],
                "name": "Entity A",
                "entity_type": "ORG",
                "tenant_id": self.tenant_id,
            }
        return None

    async def fetch(self, *args: Any) -> list[dict[str, Any]]:
        self.fetch_calls.append(args)
        sql = str(args[0]).lower()
        if "select id from rag_child_chunks" in sql:
            return []
        if "from rag_parent_chunks" in sql or "from rag_child_chunks" in sql:
            return []
        if "from rag_entities e" in sql and "join rag_entity_mentions" not in sql:
            return [
                {
                    "id": uuid.UUID("00000000-0000-0000-0000-000000000011"),
                    "name": "Entity A",
                    "entity_type": "ORG",
                    "mention_count": 1,
                }
            ]
        if "from rag_relations" in sql:
            return []
        return []

    async def execute(self, *args: Any) -> str:
        self.execute_calls.append(args)
        return "DELETE 0"

    async def close(self) -> None:
        self.closed = True


def _install_asyncpg(monkeypatch: Any, connection: Task12Connection) -> None:
    fake_asyncpg = ModuleType("asyncpg")

    async def connect(_database_url: str) -> Task12Connection:
        return connection

    cast(Any, fake_asyncpg).connect = connect
    monkeypatch.setitem(sys.modules, "asyncpg", fake_asyncpg)


@pytest.mark.filterwarnings(
    "error:The `name` is not the first parameter anymore:DeprecationWarning"
)
def test_htmx_search_returns_fragment_for_hx_request_without_nested_page(monkeypatch: Any) -> None:
    from dashboard.htmx import routes

    async def fake_retrieve(
        _request: Any, _query: str, _tenant_id: str
    ) -> tuple[list[dict[str, Any]], str, int]:
        return [], "Search backend unavailable: fixture", 200

    monkeypatch.setattr(routes, "_retrieve_results", fake_retrieve)
    app = FastAPI()
    app.include_router(routes.htmx_router)
    response = TestClient(app).get(
        "/htmx/search?q=smoke&tenant_id=tenant-a", headers={"HX-Request": "true"}
    )

    assert response.status_code == 200
    assert "Search backend unavailable: fixture" in response.text
    assert "<form" not in response.text
    assert "<!DOCTYPE" not in response.text
    assert "<html" not in response.text


@pytest.mark.filterwarnings(
    "error:The `name` is not the first parameter anymore:DeprecationWarning"
)
def test_htmx_direct_search_preserves_fallback_form_and_tenant(monkeypatch: Any) -> None:
    from dashboard.htmx import routes

    async def fake_retrieve(
        _request: Any, _query: str, _tenant_id: str
    ) -> tuple[list[dict[str, Any]], str, int]:
        return [], "Search backend unavailable: fixture", 200

    monkeypatch.setattr(routes, "_retrieve_results", fake_retrieve)
    app = FastAPI()
    app.include_router(routes.htmx_router)
    response = TestClient(app).get("/htmx/search?q=smoke&tenant_id=tenant-a")

    assert response.status_code == 200
    assert "Search backend unavailable: fixture" in response.text
    assert '<form class="search-form"' in response.text
    assert 'name="tenant_id" value="tenant-a"' in response.text
    assert 'hx-include="closest form"' in response.text


@pytest.mark.filterwarnings(
    "error:The `name` is not the first parameter anymore:DeprecationWarning"
)
def test_htmx_page_uses_packaged_same_origin_script() -> None:
    from dashboard.htmx import routes

    app = FastAPI()
    app.include_router(routes.htmx_router)
    client = TestClient(app)

    page_response = client.get("/htmx/?tenant_id=tenant-a")
    script_response = client.get("/htmx/static/htmx.min.js")
    search_script_response = client.get("/htmx/static/search.js")

    assert page_response.status_code == 200
    assert 'src="/htmx/static/htmx.min.js"' in page_response.text
    assert 'src="/htmx/static/search.js"' in page_response.text
    assert "unpkg.com" not in page_response.text
    assert script_response.status_code == 200
    assert "htmx" in script_response.text.lower()
    assert search_script_response.status_code == 200


def test_htmx_search_script_loads_in_head_and_swaps_only_results_errors() -> None:
    script_path = PROJECT_ROOT / "dashboard" / "htmx" / "static" / "search.js"
    harness = f"""
const fs = require("fs");
const vm = require("vm");

let listener;
const sandbox = {{
  URL,
  window: {{
    location: {{
      href: "https://dashboard.example.test/htmx/",
      origin: "https://dashboard.example.test",
    }},
  }},
  document: {{
    body: null,
    addEventListener: (name, callback) => {{
      if (name === "htmx:beforeSwap") {{
        listener = callback;
      }}
    }},
  }},
}};

vm.runInNewContext(fs.readFileSync({str(script_path)!r}, "utf8"), sandbox);
if (typeof listener !== "function") {{
  throw new Error("search script did not register a document-level beforeSwap listener");
}}

function allowsSwap(status, targetId, responseURL) {{
  const event = {{
    detail: {{
      shouldSwap: false,
      xhr: {{ status, responseURL }},
      target: {{ id: targetId }},
      requestConfig: {{ path: responseURL }},
    }},
  }};
  listener(event);
  return event.detail.shouldSwap;
}}

const checks = [
  ["same-origin search 401", allowsSwap(401, "results", "https://dashboard.example.test/htmx/search?q=expired") === true],
  ["same-origin search 403", allowsSwap(403, "results", "https://dashboard.example.test/htmx/search?q=forbidden") === true],
  ["success response", allowsSwap(200, "results", "https://dashboard.example.test/htmx/search?q=ok") === false],
  ["other target", allowsSwap(403, "other", "https://dashboard.example.test/htmx/search?q=forbidden") === false],
  ["other path", allowsSwap(403, "results", "https://dashboard.example.test/api/auth/login") === false],
  ["cross origin", allowsSwap(403, "results", "https://evil.example.test/htmx/search?q=forbidden") === false],
];

for (const [name, passed] of checks) {{
  if (!passed) {{
    throw new Error(`failed check: ${{name}}`);
  }}
}}
"""
    subprocess.run(["node", "-e", harness], check=True)


def test_htmx_search_preserves_backend_auth_http_exception_status_as_fragment(
    monkeypatch: Any,
) -> None:
    from dashboard.htmx import routes

    class FakeRetrievalRequest:
        def __init__(self, *, query: str, tenant_id: str, top_k: int, explain: bool) -> None:
            del query, tenant_id, top_k, explain

    async def fake_pool(_request: Any) -> object:
        return object()

    def make_fake_run_canonical_query(status_code: int, detail: str) -> Any:
        async def fake_run_canonical_query(
            _request_payload: FakeRetrievalRequest, _request: Any, _pool: object
        ) -> dict[str, Any]:
            raise HTTPException(status_code=status_code, detail=detail)

        return fake_run_canonical_query

    for status_code, detail, expected_message in (
        (
            401,
            "Not authenticated — missing session cookie",
            "Search request rejected: Authentication is required",
        ),
        (
            403,
            "Access denied to this tenant",
            "Search request rejected: Access denied",
        ),
    ):
        fake_backend = SimpleNamespace(
            DashboardRetrievalRequest=FakeRetrievalRequest,
            _run_canonical_query=make_fake_run_canonical_query(status_code, detail),
            get_optional_db_pool=fake_pool,
        )
        monkeypatch.setitem(sys.modules, "dashboard.backend.main", fake_backend)
        app = FastAPI()
        app.include_router(routes.htmx_router)
        response = TestClient(app).get(
            "/htmx/search?q=smoke&tenant_id=tenant-b", headers={"HX-Request": "true"}
        )

        assert response.status_code == status_code
        assert expected_message in response.text
        assert detail not in response.text
        assert "Search backend unavailable" not in response.text
        assert "<form" not in response.text


def test_htmx_search_preserves_actionable_validation_http_exception_message(
    monkeypatch: Any,
) -> None:
    from dashboard.htmx import routes

    class FakeRetrievalRequest:
        def __init__(self, *, query: str, tenant_id: str, top_k: int, explain: bool) -> None:
            del query, tenant_id, top_k, explain

    async def fake_pool(_request: Any) -> object:
        return object()

    async def fake_run_canonical_query(
        _request_payload: FakeRetrievalRequest, _request: Any, _pool: object
    ) -> dict[str, Any]:
        raise HTTPException(status_code=400, detail="Query must not be empty")

    fake_backend = SimpleNamespace(
        DashboardRetrievalRequest=FakeRetrievalRequest,
        _run_canonical_query=fake_run_canonical_query,
        get_optional_db_pool=fake_pool,
    )
    monkeypatch.setitem(sys.modules, "dashboard.backend.main", fake_backend)
    app = FastAPI()
    app.include_router(routes.htmx_router)
    response = TestClient(app).get(
        "/htmx/search?q=smoke&tenant_id=tenant-a", headers={"HX-Request": "true"}
    )

    assert response.status_code == 400
    assert "Search request rejected: Query must not be empty" in response.text
    assert "<form" not in response.text


def test_htmx_search_unexpected_backend_error_returns_generic_fragment(
    monkeypatch: Any,
) -> None:
    from dashboard.htmx import routes

    class FakeRetrievalRequest:
        def __init__(self, *, query: str, tenant_id: str, top_k: int, explain: bool) -> None:
            del query, tenant_id, top_k, explain

    async def fake_run_canonical_query(
        _request_payload: FakeRetrievalRequest, _request: Any, _pool: object
    ) -> dict[str, Any]:
        raise RuntimeError("database password=super-secret connection failed")

    async def fake_pool(_request: Any) -> object:
        return object()

    fake_backend = SimpleNamespace(
        DashboardRetrievalRequest=FakeRetrievalRequest,
        _run_canonical_query=fake_run_canonical_query,
        get_optional_db_pool=fake_pool,
    )
    monkeypatch.setitem(sys.modules, "dashboard.backend.main", fake_backend)
    app = FastAPI()
    app.include_router(routes.htmx_router)
    response = TestClient(app).get(
        "/htmx/search?q=smoke&tenant_id=tenant-a", headers={"HX-Request": "true"}
    )

    assert response.status_code == 503
    assert "Search backend unavailable." in response.text
    assert "super-secret" not in response.text
    assert "password" not in response.text
    assert "<form" not in response.text


def test_htmx_search_passes_requested_tenant_to_canonical_query(
    monkeypatch: Any,
) -> None:
    from dashboard.htmx import routes

    captured_tenants: list[str] = []

    class FakeRetrievalRequest:
        def __init__(self, *, query: str, tenant_id: str, top_k: int, explain: bool) -> None:
            self.query = query
            self.tenant_id = tenant_id
            self.top_k = top_k
            self.explain = explain

    async def fake_run_canonical_query(
        request_payload: FakeRetrievalRequest, _request: Any, _pool: object
    ) -> dict[str, Any]:
        captured_tenants.append(request_payload.tenant_id)
        return {
            "search_results": [
                {
                    "chunk_id": f"{request_payload.tenant_id}-chunk",
                    "document_id": f"{request_payload.tenant_id}-document",
                    "parent_id": f"{request_payload.tenant_id}-parent",
                    "occurrence_id": f"{request_payload.tenant_id}-occurrence",
                    "text": f"{request_payload.tenant_id} result",
                    "scores": {"final": 0.75},
                }
            ]
        }

    async def fake_pool(_request: Any) -> object:
        return object()

    fake_backend = SimpleNamespace(
        DashboardRetrievalRequest=FakeRetrievalRequest,
        _run_canonical_query=fake_run_canonical_query,
        get_optional_db_pool=fake_pool,
    )
    monkeypatch.setitem(sys.modules, "dashboard.backend.main", fake_backend)
    app = FastAPI()
    app.include_router(routes.htmx_router)
    client = TestClient(app)

    tenant_a_response = client.get(
        "/htmx/search?q=smoke&tenant_id=tenant-a", headers={"HX-Request": "true"}
    )
    tenant_b_response = client.get(
        "/htmx/search?q=smoke&tenant_id=tenant-b", headers={"HX-Request": "true"}
    )

    assert tenant_a_response.status_code == 200
    assert tenant_b_response.status_code == 200
    assert "tenant-a result" in tenant_a_response.text
    assert "tenant-b result" in tenant_b_response.text
    assert 'data-occurrence-id="tenant-a-occurrence"' in tenant_a_response.text
    assert 'data-document-id="tenant-a-document"' in tenant_a_response.text
    assert 'data-parent-id="tenant-a-parent"' in tenant_a_response.text
    assert 'data-chunk-id="tenant-a-chunk"' in tenant_a_response.text
    assert "Occurrence: tenant-a" in tenant_a_response.text
    assert captured_tenants == ["tenant-a", "tenant-b"]


def test_htmx_search_legacy_result_without_occurrence_still_renders(
    monkeypatch: Any,
) -> None:
    from dashboard.htmx import routes

    class FakeRetrievalRequest:
        def __init__(self, *, query: str, tenant_id: str, top_k: int, explain: bool) -> None:
            del query, tenant_id, top_k, explain

    async def fake_run_canonical_query(
        _request_payload: FakeRetrievalRequest, _request: Any, _pool: object
    ) -> dict[str, Any]:
        return {"search_results": [{"chunk_id": "legacy-chunk", "text": "legacy result"}]}

    async def fake_pool(_request: Any) -> object:
        return object()

    fake_backend = SimpleNamespace(
        DashboardRetrievalRequest=FakeRetrievalRequest,
        _run_canonical_query=fake_run_canonical_query,
        get_optional_db_pool=fake_pool,
    )
    monkeypatch.setitem(sys.modules, "dashboard.backend.main", fake_backend)
    app = FastAPI()
    app.include_router(routes.htmx_router)
    response = TestClient(app).get(
        "/htmx/search?q=smoke&tenant_id=tenant-a", headers={"HX-Request": "true"}
    )

    assert response.status_code == 200
    assert "legacy result" in response.text
    assert 'data-chunk-id="legacy-chunk"' in response.text
    assert "data-occurrence-id" not in response.text


def test_htmx_search_missing_tenant_fails_closed_without_default(
    monkeypatch: Any,
) -> None:
    from dashboard.htmx import routes

    captured_tenants: list[str] = []

    class FakeRetrievalRequest:
        def __init__(self, *, query: str, tenant_id: str, top_k: int, explain: bool) -> None:
            del query, top_k, explain
            captured_tenants.append(tenant_id)

    fake_backend = SimpleNamespace(
        DashboardRetrievalRequest=FakeRetrievalRequest,
        _run_canonical_query=lambda *_args: {},
        get_optional_db_pool=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "dashboard.backend.main", fake_backend)
    app = FastAPI()
    app.include_router(routes.htmx_router)
    response = TestClient(app).get("/htmx/search?q=smoke", headers={"HX-Request": "true"})

    assert response.status_code == 400
    assert "Tenant is required before running HTMX search." in response.text
    assert captured_tenants == []
    assert "default" not in response.text


def test_document_detail_delete_and_download_reject_wrong_tenant(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    connection = Task12Connection(tenant_id="tenant-a")
    _install_asyncpg(monkeypatch, connection)
    monkeypatch.setattr(
        main, "get_settings", lambda: SimpleNamespace(database_url="postgresql://fixture")
    )
    client = TestClient(main.app)
    doc_id = "00000000-0000-0000-0000-000000000001"

    detail_response = client.get(
        f"/api/database/documents/{doc_id}/details",
        headers={"X-Tenant-ID": "tenant-b"},
    )
    delete_response = client.delete(
        f"/api/database/documents/{doc_id}",
        headers={"X-Tenant-ID": "tenant-b"},
    )
    download_response = client.get(
        f"/api/documents/{doc_id}/download",
        headers={"X-Tenant-ID": "tenant-b"},
    )

    assert detail_response.status_code == 404
    assert detail_response.json()["detail"]["reason"] == "document_not_found_for_tenant"
    assert delete_response.status_code == 404
    assert delete_response.json()["detail"]["reason"] == "document_not_found_for_tenant"
    assert download_response.status_code == 404
    assert download_response.json()["detail"]["reason"] == "document_not_found_for_tenant"
    assert connection.execute_calls == []


def test_graph_data_and_entity_detail_are_tenant_scoped(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    connection = Task12Connection(tenant_id="tenant-a")
    _install_asyncpg(monkeypatch, connection)
    monkeypatch.setattr(
        main, "get_settings", lambda: SimpleNamespace(database_url="postgresql://fixture")
    )
    client = TestClient(main.app)

    graph_response = client.get("/api/graph/data", headers={"X-Tenant-ID": "tenant-a"})
    entity_response = client.get(
        "/api/graph/entity/00000000-0000-0000-0000-000000000011",
        headers={"X-Tenant-ID": "tenant-b"},
    )

    assert graph_response.status_code == 200
    assert graph_response.json()["nodes"][0]["id"] == "00000000-0000-0000-0000-000000000011"
    assert any("tenant-a" in {str(arg) for arg in call[1:]} for call in connection.fetch_calls)
    assert entity_response.status_code == 404
    assert entity_response.json()["detail"]["reason"] == "entity_not_found_for_tenant"


def test_gpu_telemetry_stream_reports_unavailable_without_gpu(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    monkeypatch.setattr(
        main,
        "get_settings",
        lambda: RAGConfig(_env_file=None, rag_gpu_telemetry_enabled=False),  # type: ignore[call-arg]
    )
    client = TestClient(main.app)

    with client.stream("GET", "/v1/telemetry/gpu") as response:
        body = next(response.iter_text())

    assert response.status_code == 200
    assert '"available": false' in body
    assert "GPU telemetry disabled in config" in body

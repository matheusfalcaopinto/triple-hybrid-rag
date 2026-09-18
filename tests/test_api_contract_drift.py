"""API contract drift checks for the dashboard OpenAPI export."""

# pyright: reportAny=false, reportExplicitAny=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportUnknownLambdaType=false, reportUnannotatedClassAttribute=false

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONTRACTS_DIR = PROJECT_ROOT / "tests" / "contracts"
HELPERS_PATH = CONTRACTS_DIR / "api_helpers.py"
EXPORT_OPENAPI_PATH = PROJECT_ROOT / "scripts" / "export_openapi.py"


def _load_module(module_name: str, module_path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module at {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class FakeResponse:
    def __init__(self, payload: Any, status_code: int = 200, text: str | None = None) -> None:
        self._payload = payload
        self.status_code = status_code
        self.text = text if text is not None else json.dumps(payload, sort_keys=True)

    def json(self) -> Any:
        return self._payload


helpers = _load_module("tests_contracts_api_helpers", HELPERS_PATH)
export_openapi = _load_module("scripts_export_openapi_for_contract_test", EXPORT_OPENAPI_PATH)


def _iter_refs(value: Any) -> Iterator[str]:
    if isinstance(value, dict):
        ref = value.get("$ref")
        if isinstance(ref, str):
            yield ref
        for nested in value.values():
            yield from _iter_refs(nested)
    elif isinstance(value, list):
        for item in value:
            yield from _iter_refs(item)


def _resolve_json_pointer(document: dict[str, Any], ref: str) -> Any:
    assert ref.startswith("#/"), f"external OpenAPI ref is not supported in projection: {ref}"
    current: Any = document
    for raw_part in ref[2:].split("/"):
        part = raw_part.replace("~1", "/").replace("~0", "~")
        assert isinstance(current, dict), f"OpenAPI ref crosses non-object segment {part}: {ref}"
        assert part in current, f"OpenAPI ref does not resolve: {ref}"
        current = current[part]
    return current


def test_assert_status_and_json_shape_helpers() -> None:
    response = FakeResponse(
        {
            "api_version": "v1",
            "documents": [{"id": "doc-1", "tenant_id": "tenant-a", "title": "Doc"}],
            "pagination": {"limit": 10, "offset": 0, "returned": 1},
        }
    )

    helpers.assert_status(response, 200)
    helpers.assert_json_shape(
        response,
        {
            "api_version": str,
            "documents": [{"id": str, "tenant_id": str, "title": str}],
            "pagination": {"limit": int, "offset": int, "returned": int},
        },
    )


def test_assert_status_failure_includes_response_body() -> None:
    response = FakeResponse({"detail": "boom"}, status_code=500)

    with pytest.raises(AssertionError, match="Expected status 200, got 500"):
        helpers.assert_status(response, 200)


def test_assert_json_shape_reports_precise_missing_path() -> None:
    response = FakeResponse({"documents": [{"id": "doc-1"}]})

    with pytest.raises(AssertionError, match=r"\$\.documents\[0\]\.tenant_id"):
        helpers.assert_json_shape(response, {"documents": [{"id": str, "tenant_id": str}]})


def test_assert_tenant_scoped_accepts_matching_tenant_ids() -> None:
    response = FakeResponse(
        {
            "tenant_id": "tenant-a",
            "documents": [
                {"tenant_id": "tenant-a", "metadata": {"allowed_tenant_ids": ["tenant-a"]}},
                {"tenant_id": "tenant-a", "nested": {"subject_tenants": ["tenant-a"]}},
            ],
        }
    )

    helpers.assert_tenant_scoped(response, "tenant-a")


def test_assert_tenant_scoped_reports_cross_tenant_payloads() -> None:
    response = FakeResponse({"tenant_id": "tenant-b", "documents": [{"tenant_id": "tenant-b"}]})

    with pytest.raises(AssertionError, match=r"\$\.tenant_id.*tenant-b.*tenant-a"):
        helpers.assert_tenant_scoped(response, "tenant-a")


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ({"client_secret": "not-redacted"}, r"\$\.client_secret"),
        ({"authorization": "Bearer sk-1234567890abcdef"}, r"Bearer"),
        ({"api_key": "sk-proj-1234567890abcdef1234567890abcdef"}, r"sk-proj"),
    ],
)
def test_assert_no_secrets_flags_common_secret_shapes(payload: dict[str, Any], match: str) -> None:
    response = FakeResponse(payload)

    with pytest.raises(AssertionError, match=match):
        helpers.assert_no_secrets(response)


def test_openapi_export_check_passes_and_detects_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["export_openapi.py", "--check"])

    assert export_openapi.main() == 0

    monkeypatch.setattr(export_openapi, "_v1_route_projection", lambda _app: {"/v1/ghost": {"get"}})
    monkeypatch.setattr(sys, "argv", ["export_openapi.py", "--check"])

    assert export_openapi.main() == 1


def test_v1_projection_matches_app_routes() -> None:
    dashboard_main = export_openapi._load_dashboard_main()
    projection = export_openapi._v1_projection(cast(dict[str, Any], dashboard_main.app.openapi()))
    route_projection = export_openapi._v1_route_projection(dashboard_main.app)
    spec_projection = {path: set(paths) for path, paths in projection["paths"].items()}

    assert spec_projection == route_projection


def test_v1_projection_preserves_components_for_internal_refs() -> None:
    dashboard_main = export_openapi._load_dashboard_main()
    projection = export_openapi._v1_projection(cast(dict[str, Any], dashboard_main.app.openapi()))
    refs = sorted(set(_iter_refs(projection)))

    assert refs
    assert "components" in projection
    for ref in refs:
        _resolve_json_pointer(projection, ref)

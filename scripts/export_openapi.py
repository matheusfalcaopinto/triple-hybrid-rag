"""Export or check the dashboard OpenAPI contract projection."""

# pyright: reportAny=false, reportExplicitAny=false, reportUnknownArgumentType=false, reportUnknownLambdaType=false, reportUnusedCallResult=false, reportUnknownVariableType=false

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, cast

REQUIRED_V1_PATHS: dict[str, set[str]] = {
    "/v1/documents": {"get"},
    "/v1/evals": {"get"},
    "/v1/feedback": {"post"},
    "/v1/graphs": {"get"},
    "/v1/providers": {"get"},
    "/v1/providers/config": {"get"},
    "/v1/providers/readiness": {"post"},
    "/v1/query": {"post"},
    "/v1/traces": {"get"},
    "/v1/traces/{trace_id}": {"get"},
}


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
    if "openai" not in sys.modules and importlib.util.find_spec("openai") is None:
        fake_openai = ModuleType("openai")

        class APIStatusError(Exception):
            pass

        class AsyncOpenAI:
            pass

        fake_openai_any = cast(Any, fake_openai)
        fake_openai_any.APIStatusError = APIStatusError
        fake_openai_any.AsyncOpenAI = AsyncOpenAI
        sys.modules["openai"] = fake_openai
    if "tenacity" not in sys.modules and importlib.util.find_spec("tenacity") is None:
        fake_tenacity = ModuleType("tenacity")

        def retry(*args: object, **kwargs: object) -> object:
            _ = (args, kwargs)

            def decorator(func: object) -> object:
                return func

            return decorator

        def stop_after_attempt(*args: object, **kwargs: object) -> object:
            _ = (args, kwargs)
            return object()

        def wait_exponential(*args: object, **kwargs: object) -> object:
            _ = (args, kwargs)
            return object()

        def retry_if_exception_type(*args: object, **kwargs: object) -> object:
            _ = (args, kwargs)
            return object()

        class AsyncRetrying:
            def __init__(self, *args: object, **kwargs: object) -> None:
                _ = (args, kwargs)

            def __aiter__(self) -> AsyncRetrying:
                return self

            async def __anext__(self) -> object:
                raise StopAsyncIteration

        fake_tenacity_any = cast(Any, fake_tenacity)
        fake_tenacity_any.AsyncRetrying = AsyncRetrying
        fake_tenacity_any.retry = retry
        fake_tenacity_any.retry_if_exception_type = retry_if_exception_type
        fake_tenacity_any.stop_after_attempt = stop_after_attempt
        fake_tenacity_any.wait_exponential = wait_exponential
        sys.modules["tenacity"] = fake_tenacity
    if "python_multipart" not in sys.modules and importlib.util.find_spec("multipart") is None:
        fake_python_multipart = ModuleType("python_multipart")
        cast(Any, fake_python_multipart).__version__ = "0.0.13"
        cast(Any, fake_python_multipart).__all__ = ["__version__"]
        cast(Any, fake_python_multipart).__path__ = []
        sys.modules["python_multipart"] = fake_python_multipart
        fake_multipart_module = ModuleType("python_multipart.multipart")
        cast(Any, fake_multipart_module).parse_options_header = lambda value: (value, {})
        cast(Any, fake_python_multipart).multipart = fake_multipart_module
        sys.modules["python_multipart.multipart"] = fake_multipart_module


def _load_dashboard_main() -> ModuleType:
    _install_optional_dependency_stubs()
    repo_root = Path(__file__).resolve().parents[1]
    module_path = repo_root / "dashboard" / "backend" / "main.py"
    spec = importlib.util.spec_from_file_location("dashboard_backend_openapi_export", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _v1_projection(schema: dict[str, Any]) -> dict[str, Any]:
    projection: dict[str, Any] = {
        "openapi": schema.get("openapi"),
        "info": schema.get("info", {}),
        "paths": {
            path: schema.get("paths", {})[path]
            for path in sorted(schema.get("paths", {}))
            if path.startswith("/v1/")
        },
    }
    for key in ("components", "security", "tags"):
        value = schema.get(key)
        if value:
            projection[key] = value
    return projection


def _normalize_route_path(path: str) -> str:
    return re.sub(r"\{([^}:]+):[^}]+\}", r"{\1}", path)


def _v1_route_projection(app: Any) -> dict[str, set[str]]:
    paths: dict[str, set[str]] = {}
    for route in getattr(app, "routes", []):
        path = getattr(route, "path", "")
        if not isinstance(path, str) or not path.startswith("/v1/"):
            continue
        if not getattr(route, "include_in_schema", True):
            continue
        methods = {str(method).lower() for method in getattr(route, "methods", set())}
        methods.difference_update({"head", "options"})
        if not methods:
            continue
        normalized_path = _normalize_route_path(path)
        paths.setdefault(normalized_path, set()).update(methods)
    return {path: set(methods) for path, methods in sorted(paths.items())}


def _check_projection(app: Any, projection: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    projected_paths = cast(dict[str, Any], projection["paths"])
    route_paths = _v1_route_projection(app)

    for path in sorted(route_paths):
        if path not in projected_paths:
            errors.append(f"Missing OpenAPI path: {path}")
            continue
        available = set(projected_paths[path])
        missing_methods = route_paths[path] - available
        if missing_methods:
            errors.append(
                f"Missing OpenAPI methods for {path}: {', '.join(sorted(missing_methods))}"
            )

    for path in sorted(projected_paths):
        if path not in route_paths:
            errors.append(f"Unexpected OpenAPI path: {path}")
            continue
        extra_methods = set(projected_paths[path]) - route_paths[path]
        if extra_methods:
            errors.append(
                f"Unexpected OpenAPI methods for {path}: {', '.join(sorted(extra_methods))}"
            )
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Validate required /v1 paths and methods"
    )
    parser.add_argument(
        "--output", type=Path, help="Optional output path for the deterministic projection"
    )
    args = parser.parse_args()

    dashboard_main = _load_dashboard_main()
    projection = _v1_projection(dashboard_main.app.openapi())
    payload = json.dumps(projection, sort_keys=True, indent=2) + "\n"

    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    elif not args.check:
        print(payload, end="")

    if args.check:
        errors = _check_projection(dashboard_main.app, projection)
        if errors:
            for error in errors:
                print(error, file=sys.stderr)
            return 1
        print("OpenAPI v1 contract check passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

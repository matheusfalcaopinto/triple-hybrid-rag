"""Read-only operational CLI commands for governance/runtime evidence.

This module is intentionally separate from ``cli.py`` so the top-level dispatch can
be integrated without coupling operational checks to the existing CLI parser.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

from triple_hybrid_rag.config import RAGConfig, migrate_legacy_config_keys
from triple_hybrid_rag.core.rate_limiter import RateLimiter, RateLimitPolicy, RateLimitScope
from triple_hybrid_rag.observability import (
    RedactedObservabilityService,
    RequestIdMiddleware,
    get_request_id,
    query_trace_to_dict,
    redact_payload,
    stable_hash,
)
from triple_hybrid_rag.policy import SubjectContext, TenantPolicyError, TenantPolicyService
from triple_hybrid_rag.retrieval.observability import RetrievalObservabilityConfig

_OPERATION_COMMANDS = (
    "e2e-status",
    "tenant-context",
    "redact",
    "observability-status",
    "trace-export",
    "rate-limit-check",
    "request-id",
    "config-migrate",
    "toml-check",
    "openapi-export",
)
_SECRET_KEY_RE = ("secret", "token", "api_key", "apikey", "password", "credential")


def register_operations_commands(subparsers: argparse._SubParsersAction[Any]) -> None:
    """Register read-only operations subcommands on an existing CLI parser."""

    operations = subparsers.add_parser(
        "operations",
        help="Read-only operational, governance, and runtime contract checks",
    )
    operations.set_defaults(command="operations")
    operations_subparsers = operations.add_subparsers(
        dest="operation_command",
        required=True,
    )

    e2e = operations_subparsers.add_parser(
        "e2e-status",
        help="Show curated local/backend verification groups without executing them",
    )
    e2e.add_argument(
        "--group",
        choices=("unit", "contract", "integration", "dashboard", "all-safe", "ci"),
        default="ci",
    )
    e2e.add_argument("--block-network", action="store_true")

    tenant = operations_subparsers.add_parser(
        "tenant-context",
        help="Validate CLI tenant/subject context for server-side authorization flows",
    )
    _tenant_subject_args(tenant)
    tenant.add_argument("--allowed-tenants", default=None)
    tenant.add_argument("--roles", default=None)
    tenant.add_argument("--collection", default="general")

    redact = operations_subparsers.add_parser(
        "redact",
        help="Redact one JSON payload using the runtime redaction policy",
    )
    redact.add_argument("--payload-json", required=True)

    observability = operations_subparsers.add_parser(
        "observability-status",
        help="Report retrieval observability sink configuration and dependency availability",
    )
    _tenant_subject_args(observability)
    observability.add_argument(
        "--sink",
        action="append",
        choices=("local", "otel", "langfuse", "prometheus"),
        default=None,
    )
    observability.add_argument("--enabled", action="store_true")

    trace = operations_subparsers.add_parser(
        "trace-export",
        help="Build and optionally write a redacted query trace artifact",
    )
    _tenant_subject_args(trace)
    trace.add_argument("--trace-id", default=None)
    trace.add_argument("--query", required=True)
    trace.add_argument("--stage", action="append", default=None)
    trace.add_argument("--output", default=None)

    rate = operations_subparsers.add_parser(
        "rate-limit-check",
        help="Run a deterministic scoped rate-limit decision without sleeping",
    )
    _tenant_subject_args(rate)
    rate.add_argument("--endpoint", default="/v1/query")
    rate.add_argument("--provider", default="default")
    rate.add_argument("--tokens", type=int, default=0)
    rate.add_argument("--rpm-limit", type=int, default=100)
    rate.add_argument("--tpm-limit", type=int, default=100_000)
    rate.add_argument("--window-seconds", type=int, default=60)
    rate.add_argument("--requests", type=int, default=1)

    request_id = operations_subparsers.add_parser(
        "request-id",
        help="Generate or bind a request ID for non-ASGI callers",
    )
    request_id.add_argument("--request-id", default=None)

    config = operations_subparsers.add_parser(
        "config-migrate",
        help="Map legacy configuration keys to current keys without leaking values",
    )
    config.add_argument("--values-json", required=True)

    toml = operations_subparsers.add_parser(
        "toml-check",
        help="Load a RAG TOML config path and report safe effective settings",
    )
    toml.add_argument("--path", required=True)

    openapi = operations_subparsers.add_parser(
        "openapi-export",
        help="Export the FastAPI OpenAPI schema without starting dashboard services",
    )
    openapi.add_argument("--output", default=None)


def run_operations_command(
    args: argparse.Namespace,
    *,
    output_stream: TextIO | None = None,
) -> int:
    """Execute one registered operations command and emit one JSON object."""

    stream = output_stream or sys.stdout
    command = str(getattr(args, "operation_command", ""))
    try:
        payload, exit_code = _run_operations_payload(command, args)
    except ValueError as exc:
        payload = _base_payload(command, "invalid", error=str(exc))
        exit_code = 2
    except Exception as exc:  # pragma: no cover - defense for CLI users.
        payload = _base_payload(
            command,
            "error",
            error_type=type(exc).__name__,
            error=stable_hash(str(exc)),
        )
        exit_code = 1
    _dump_json(payload, stream)
    return exit_code


def _run_operations_payload(
    command: str,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], int]:
    if command == "e2e-status":
        return _operation_e2e_status(args), 0
    if command == "tenant-context":
        payload = _operation_tenant_context(args)
        return payload, 0 if payload.get("status") == "pass" else 2
    if command == "redact":
        return _operation_redact(args), 0
    if command == "observability-status":
        return _operation_observability_status(args), 0
    if command == "trace-export":
        return _operation_trace_export(args), 0
    if command == "rate-limit-check":
        return _operation_rate_limit_check(args), 0
    if command == "request-id":
        return _operation_request_id(args), 0
    if command == "config-migrate":
        return _operation_config_migrate(args), 0
    if command == "toml-check":
        return _operation_toml_check(args), 0
    if command == "openapi-export":
        return _operation_openapi_export(args), 0
    return _base_payload(command or "unknown", "invalid", error="unknown operations command"), 2


def _operation_e2e_status(args: argparse.Namespace) -> dict[str, Any]:
    group = str(args.group)
    try:
        run_test_group = _load_run_test_group_module()
    except ModuleNotFoundError as exc:
        missing_path = str(exc)
        return _base_payload(
            "e2e-status",
            "pending",
            group=group,
            pytest_command=[],
            marker_expression="",
            test_paths=[],
            available_groups=[],
            executes_tests=False,
            execution_state="not_run",
            runner_ready=False,
            block_network=bool(args.block_network),
            executable_available=False,
            missing_paths=[missing_path],
            dependency_unavailable={
                "name": "run_test_group",
                "path": missing_path,
                "reason": "scripts/run_test_group.py is not packaged with this installation",
            },
        )

    group_expressions = run_test_group.GROUP_EXPRESSIONS
    group_paths = run_test_group.GROUP_PATHS

    command = run_test_group.build_pytest_command(group, block_network=bool(args.block_network))
    missing_paths = [str(path) for path in group_paths[group] if not Path(path).exists()]
    executable_available = bool(command) and Path(command[0]).exists()
    return _base_payload(
        "e2e-status",
        "pending",
        group=group,
        pytest_command=command,
        marker_expression=group_expressions[group],
        test_paths=[str(path) for path in group_paths[group]],
        available_groups=sorted(group_expressions),
        executes_tests=False,
        execution_state="not_run",
        runner_ready=executable_available and not missing_paths,
        block_network=bool(args.block_network),
        executable_available=executable_available,
        missing_paths=missing_paths,
    )


def _operation_tenant_context(args: argparse.Namespace) -> dict[str, Any]:
    tenant_id = _required_identifier(args.tenant, "tenant")
    subject_id = _required_identifier(args.subject, "subject")
    config = RAGConfig(_env_file=None)  # type: ignore[call-arg]
    subject = SubjectContext.from_headers(
        subject_id=subject_id,
        allowed_tenants=getattr(args, "allowed_tenants", None),
        roles=getattr(args, "roles", None),
        default_tenant_id=config.default_tenant_id,
    )
    service = TenantPolicyService(config=config)
    try:
        context = asyncio.run(
            service.resolve_context(
                requested_tenant_id=tenant_id,
                subject=subject,
                collection=getattr(args, "collection", None),
            )
        )
    except TenantPolicyError as exc:
        return _base_payload(
            "tenant-context",
            "denied",
            tenant_id=tenant_id,
            subject_id=subject_id,
            error_code=exc.reason,
            membership_validation="server-side",
            header_selects_tenant_not_authorization=True,
        )
    return _base_payload(
        "tenant-context",
        "pass",
        tenant_id=context.tenant_id,
        subject_id=context.subject.subject_id,
        allowed_tenant_ids=list(context.subject.allowed_tenant_ids),
        collection=context.collection_policy.collection,
        store_namespace=context.store_namespace,
        request_headers={"X-Tenant-ID": tenant_id, "X-Subject-ID": subject_id},
        server_authority_required=True,
        header_selects_tenant_not_authorization=True,
        membership_validation="server-side",
    )


def _operation_redact(args: argparse.Namespace) -> dict[str, Any]:
    payload = _loads_object(args.payload_json, "payload-json")
    redacted = redact_payload(payload)
    return _base_payload("redact", "pass", redacted=redacted, leaked_secret=False)


def _operation_observability_status(args: argparse.Namespace) -> dict[str, Any]:
    tenant_id = _required_identifier(args.tenant, "tenant")
    subject_id = _required_identifier(args.subject, "subject")
    sinks = tuple(args.sink or ("local",))
    config = RAGConfig(  # type: ignore[call-arg]
        _env_file=None,
        rag_retrieval_observability_export_enabled=bool(args.enabled),
        rag_retrieval_observability_export_sinks=",".join(sinks),
    )
    obs_config = RetrievalObservabilityConfig.from_rag_config(config)
    return _base_payload(
        "observability-status",
        "pass",
        tenant_id=tenant_id,
        subject_hash=stable_hash(subject_id),
        enabled=obs_config.enabled,
        configured_sinks=list(obs_config.sinks),
        active_sinks=list(obs_config.active_sinks),
        dependencies={sink: _observability_dependency_status(sink) for sink in sinks},
        network_attempted=False,
        external_export_attempted=False,
    )


def _operation_trace_export(args: argparse.Namespace) -> dict[str, Any]:
    tenant_id = _required_identifier(args.tenant, "tenant")
    subject_id = _required_identifier(args.subject, "subject")
    trace_id = str(args.trace_id or stable_hash(f"{tenant_id}:{subject_id}:{args.query}")).replace(
        "sha256:", "trace-", 1
    )
    stages = tuple(args.stage or ("planning", "lexical", "semantic", "fusion"))
    trace_metadata = {
        "stages": stages,
        "timings_ms": dict.fromkeys(stages, 0.0),
        "tenant_id": tenant_id,
        "subject_id": subject_id,
    }
    service = RedactedObservabilityService()
    query_trace = service.build_retrieval_query_trace(
        trace_id=trace_id,
        tenant_id=tenant_id,
        query=str(args.query),
        trace_metadata=trace_metadata,
        metadata={"subject_id": subject_id, "source": "cli_operations"},
    )
    asyncio.run(service.record_query_trace(query_trace))
    trace_payload = query_trace_to_dict(query_trace)
    output = getattr(args, "output", None)
    if output:
        _write_json_file(Path(output), trace_payload)
    return _base_payload(
        "trace-export",
        "pass",
        tenant_id=tenant_id,
        subject_hash=stable_hash(subject_id),
        trace_id=trace_payload["trace_id"],
        query_hash=trace_payload["query"],
        stage_count=len(trace_payload["steps"]),
        event_count=len(service.events),
        output=str(output) if output else None,
        raw_query_exported=False,
    )


def _operation_rate_limit_check(args: argparse.Namespace) -> dict[str, Any]:
    tenant_id = _required_identifier(args.tenant, "tenant")
    subject_id = _required_identifier(args.subject, "subject")
    if int(args.requests) <= 0:
        raise ValueError("requests must be greater than zero")
    policy = RateLimitPolicy(
        name="cli",
        rpm_limit=int(args.rpm_limit),
        tpm_limit=int(args.tpm_limit),
        window_seconds=int(args.window_seconds),
    )
    scope = RateLimitScope(
        tenant_id=tenant_id,
        subject_id=subject_id,
        endpoint=str(args.endpoint),
        provider=str(args.provider),
    )

    async def _check() -> list[dict[str, Any]]:
        limiter = RateLimiter(default_policy=policy)
        decisions = []
        for _ in range(int(args.requests)):
            decision = await limiter.check_rate_limit(
                tokens=int(args.tokens),
                scope=scope,
                policy=policy,
            )
            decisions.append(decision.to_response_metadata())
        return decisions

    decisions = asyncio.run(_check())
    final_decision = decisions[-1]
    return _base_payload(
        "rate-limit-check",
        "pass" if final_decision["status_code"] == 200 else "limited",
        tenant_id=tenant_id,
        subject_hash=stable_hash(subject_id),
        endpoint=str(args.endpoint),
        provider=str(args.provider),
        request_count=int(args.requests),
        decisions=decisions,
        final_decision=final_decision,
    )


def _operation_request_id(args: argparse.Namespace) -> dict[str, Any]:
    emitted_headers: list[tuple[bytes, bytes]] = []
    state: dict[str, Any] = {}

    async def app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        _ = receive
        state.update(scope.get("state") or {})
        state["context_request_id"] = get_request_id()
        await send({"type": "http.response.start", "status": 204, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict[str, Any]) -> None:
        if message.get("type") == "http.response.start":
            emitted_headers.extend(message.get("headers") or [])

    header_value = getattr(args, "request_id", None)
    headers = [(b"x-request-id", str(header_value).encode("ascii"))] if header_value else []
    middleware = RequestIdMiddleware(app)
    asyncio.run(middleware({"type": "http", "headers": headers, "state": {}}, receive, send))
    request_id = str(state["request_id"])
    response_headers = {
        name.decode("ascii"): value.decode("ascii") for name, value in emitted_headers
    }
    return _base_payload(
        "request-id",
        "pass",
        request_id=request_id,
        context_request_id=state["context_request_id"],
        request_headers={"X-Request-ID": request_id},
        response_headers=response_headers,
        uuid_like=_uuid_like(request_id),
        middleware_bound=True,
    )


def _operation_config_migrate(args: argparse.Namespace) -> dict[str, Any]:
    values = _loads_object(args.values_json, "values-json")
    migrated, warnings = migrate_legacy_config_keys(dict(values))
    return _base_payload(
        "config-migrate",
        "pass",
        migrated_keys=sorted(migrated),
        warning_count=len(warnings),
        warnings=[
            {
                "legacy_key": warning.legacy_key,
                "current_key": warning.current_key,
                "message": warning.message,
            }
            for warning in warnings
        ],
        values_redacted=True,
    )


def _operation_toml_check(args: argparse.Namespace) -> dict[str, Any]:
    path = Path(args.path)
    if not path.exists():
        raise ValueError(f"TOML config path does not exist: {path}")
    config = RAGConfig(  # type: ignore[call-arg]
        _env_file=None, rag_config_toml_path=str(path)
    )
    return _base_payload(
        "toml-check",
        "pass",
        path=str(path),
        loaded=True,
        field_count=len(RAGConfig.model_fields),
        safe_values={
            "rag_llm_provider": config.rag_llm_provider,
            "rag_web_search_enabled": config.rag_web_search_enabled,
            "rag_retrieval_observability_export_enabled": config.rag_retrieval_observability_export_enabled,
        },
    )


def _operation_openapi_export(args: argparse.Namespace) -> dict[str, Any]:
    try:
        from dashboard.backend.main import app
    except ImportError as exc:
        return _base_payload(
            "openapi-export",
            "dependency_unavailable",
            error_type=type(exc).__name__,
            error=stable_hash(str(exc)),
        )
    schema = app.openapi()
    output = getattr(args, "output", None)
    if output:
        _write_json_file(Path(output), schema)
    paths = sorted(schema.get("paths", {}))
    required_paths = ("/v1/query", "/v1/web/search", "/v1/llm-profiles")
    return _base_payload(
        "openapi-export",
        "pass",
        title=schema.get("info", {}).get("title"),
        version=schema.get("openapi"),
        path_count=len(paths),
        required_paths={path: path in paths for path in required_paths},
        output=str(output) if output else None,
    )


def _load_run_test_group_module() -> Any:
    path = Path(__file__).resolve().parents[2] / "scripts" / "run_test_group.py"
    if not path.is_file():
        raise ModuleNotFoundError(str(path))
    spec = importlib.util.spec_from_file_location("triple_hybrid_rag_run_test_group", path)
    if spec is None or spec.loader is None:
        raise ModuleNotFoundError(str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tenant_subject_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--tenant", required=True)
    parser.add_argument("--subject", default="cli")


def _base_payload(command: str, status: str, **extra: Any) -> dict[str, Any]:
    return {"command": command, "status": status, **extra}


def _loads_object(raw: str, name: str) -> dict[str, Any]:
    try:
        loaded = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{name} must be valid JSON") from exc
    if not isinstance(loaded, dict):
        raise ValueError(f"{name} must be a JSON object")
    return loaded


def _required_identifier(value: Any, name: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"{name} is required")
    return text


def _observability_dependency_status(sink: str) -> dict[str, Any]:
    modules: tuple[str, ...]
    if sink == "otel":
        modules = ("opentelemetry", "opentelemetry.sdk")
    elif sink == "langfuse":
        modules = ("langfuse",)
    else:
        modules = ()
    available = all(importlib.util.find_spec(module) is not None for module in modules)
    return {
        "available": available,
        "modules": list(modules),
        "network_required": sink == "langfuse",
    }


def _write_json_file(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_safe_json(payload), indent=2, sort_keys=True) + "\n")


def _dump_json(payload: Mapping[str, Any], stream: TextIO) -> None:
    stream.write(json.dumps(_safe_json(payload), sort_keys=True) + "\n")


def _safe_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _safe_json(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_safe_json(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _uuid_like(value: str) -> bool:
    parts = value.split("-")
    return len(parts) == 5 and all(parts) and len(parts[0]) == 8 and len(parts[-1]) == 12


def secret_values(payload: Any) -> list[str]:
    """Return literal sensitive values for tests that need leak assertions."""

    values: list[str] = []
    if isinstance(payload, Mapping):
        for key, item in payload.items():
            if any(marker in str(key).lower() for marker in _SECRET_KEY_RE):
                values.append(str(item))
            values.extend(secret_values(item))
    elif isinstance(payload, Sequence) and not isinstance(payload, str | bytes | bytearray):
        for item in payload:
            values.extend(secret_values(item))
    return values


__all__ = [
    "register_operations_commands",
    "run_operations_command",
    "secret_values",
]
